# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Post stage of the design task: format designed structures as mmCIF and optionally write to disk."""

from __future__ import annotations

import io
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field, model_validator

from bionemo_ir._extras import pipeline_extra

if TYPE_CHECKING:
    from biotite.structure import AtomArray
from bionemo_ir.data.columns import CANDIDATES_COLUMN, CONSIDERED_COLUMN, STAGE_TIMING_COLUMN
from bionemo_ir.data.schemas.amino_acid_components import STANDARD_AMINO_ACIDS, dictionary_component
from bionemo_ir.data.schemas.design import AnnotatedStructure, is_annotated_or_atom_array
from bionemo_ir.data.writers.design_cif import design_cif_text, legacy_design_annotations, write_cif_text_atomic
from bionemo_ir.experimental.workflows.stage import StageConfigBase, StatefulStage, StatefulStageUDF

_FORMAT_SUFFIX = {
    "cif": ".cif",
    "cif.zst": ".cif.zst",
    "cif.gz": ".cif.gz",
}


class DesignWriterStageConfig(StageConfigBase):
    """Settings for :class:`DesignWriterStage`."""

    output_dir: str | None = Field(
        default=None,
        description="Optional directory where designed mmCIF artifacts are written.",
    )
    format: Literal["cif", "cif.zst", "cif.gz"] = Field(
        default="cif",
        description="Output structure format when writing to disk.",
    )
    author: str = Field(default="unknown_user", description="Value written to _entry.author.")
    date: str | None = Field(default=None, description="Optional _entry.date stamp.")
    time: str | None = Field(default=None, description="Optional _entry.time stamp.")
    include_entities: bool = Field(default=True, description="Write the mmCIF entity categories.")
    legacy_annotations: bool = Field(default=False, description="Use legacy per-atom annotations and mask defaults.")

    @model_validator(mode="before")
    @classmethod
    def _legacy_layout(cls, data: object) -> object:
        """Read configurations from callers that still pass the combined writer preset."""
        if not isinstance(data, Mapping) or data.get("layout") not in ("bioir", "rfd4_nim"):
            return data
        options = dict(data)
        if options.pop("layout") == "rfd4_nim":
            options.setdefault("include_entities", False)
            options.setdefault("legacy_annotations", True)
        return options


def _supports_annotated_cif_writer(structure: AnnotatedStructure) -> bool:
    """Return whether the annotated writer covers this structure; anything else falls back to the generic one.

    The annotated writer covers a chain of any residue whose chemistry it can read: one of the twenty, or a residue
    the chemical component dictionary names, such as a ligand, a nucleotide or a modified amino acid. A structure
    holding a residue none of those name goes to the generic writer, which drops the condition columns.
    """
    if structure.n_atoms == 0:
        return False
    names = {str(n) for n in structure.res_name.tolist()}
    stated = {str(comp) for comp in structure.categories.get("chem_comp_atom", {}).get("comp_id", [])}
    return all(
        name in STANDARD_AMINO_ACIDS or name in stated or dictionary_component(name) is not None for name in names
    )


def _generic_cif_text(array: AtomArray, entry_id: str) -> str:
    with pipeline_extra():
        from biotite.structure.io.pdbx import CIFFile, set_structure

    cif_file = CIFFile()
    set_structure(cif_file, array, data_block=entry_id)
    buf = io.StringIO()
    cif_file.write(buf)
    return buf.getvalue()


def _output_name(record_id: str) -> str:
    """Return the directory a record writes into, refusing an id that would leave the output directory.

    Raises:
        ValueError: ``record_id`` is absolute, holds a path separator, or is a relative step such as ``..``.
    """
    if not record_id or record_id in (".", "..") or os.path.isabs(record_id):
        raise ValueError(f"a record id names one output directory, got {record_id!r}")
    if any(separator in record_id for separator in ("/", "\\", os.sep)):
        raise ValueError(f"a record id must hold no path separator, got {record_id!r}")
    return record_id


class DesignWriterUDF(StatefulStageUDF):
    """Render and optionally persist designed structures after the model slot."""

    def __init__(
        self,
        output_dir: str | None = None,
        format: Literal["cif", "cif.zst", "cif.gz"] = "cif",
        author: str = "unknown_user",
        date: str | None = None,
        time: str | None = None,
        include_entities: bool = True,
        legacy_annotations: bool = False,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("compute_by_rows", True)
        kwargs.setdefault("update_row", False)
        super().__init__(**kwargs)
        if format not in _FORMAT_SUFFIX:
            raise ValueError(f"unsupported design writer format {format!r}; expected {sorted(_FORMAT_SUFFIX)}")
        self.output_dir = None if output_dir is None else Path(output_dir)
        self.format = format
        self.author = author
        self.date = date
        self.time = time
        self.include_entities = include_entities
        self.legacy_annotations = legacy_annotations

    def _render_candidate(self, payload: Mapping[str, Any], record_id: str, file_stem: str) -> tuple[str, str | None]:
        structure = payload.get("structure")
        if not is_annotated_or_atom_array(structure):
            raise TypeError(
                f"design writer expects an AnnotatedStructure or AtomArray on 'structure', got {type(structure)}"
            )
        entry_id = f"{file_stem}.cif"
        suffix = _FORMAT_SUFFIX[self.format]
        target = (
            None
            if self.output_dir is None
            else (self.output_dir / _output_name(record_id) / f"{_output_name(file_stem)}_generated{suffix}")
        )
        if isinstance(structure, AnnotatedStructure) and _supports_annotated_cif_writer(structure):
            if self.legacy_annotations:
                reference = payload.get("input_structure")
                structure = legacy_design_annotations(
                    structure, reference if isinstance(reference, AnnotatedStructure) else None
                )
            cif_text = design_cif_text(
                structure,
                entry_id=entry_id,
                author=self.author,
                date=self.date,
                time=self.time,
                include_entities=self.include_entities,
            )
        else:
            with pipeline_extra():
                from biotite.structure import AtomArray

            from bionemo_ir.experimental.workflows.tasks.design.metrics import to_atom_array

            array = structure if isinstance(structure, AtomArray) else to_atom_array(structure)
            cif_text = _generic_cif_text(array, entry_id=entry_id)
        written_path = None if target is None else str(write_cif_text_atomic(cif_text, target))
        return cif_text, written_path

    def _output_row(
        self,
        row: Mapping[str, Any],
        source: Mapping[str, Any],
        metrics: Mapping[str, Any],
        provenance: Mapping[str, Any],
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the row a design write produces: the kept structure, its metrics, and what was written."""
        return {
            "structure": source.get("structure"),
            "input_structure": source.get("input_structure"),
            "sequence": source.get("sequence"),
            "coords_ca": source.get("coords_ca"),
            "metrics": dict(metrics or {}),
            "provenance": dict(provenance or {}),
            "time_taken": row.get("time_taken"),
            STAGE_TIMING_COLUMN: dict(row.get(STAGE_TIMING_COLUMN) or {}),
            "cif_text": source.get("cif_text"),
            "designed_structure_path": source.get("designed_structure_path"),
            **(extra or {}),
        }

    async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
        raw_id = row.get(self.RECORD_ID_IN_BATCH_COLUMN) or row.get("example_id") or "design"
        record_id = str(raw_id)

        entries = row.get(CANDIDATES_COLUMN)
        if entries is None:
            raise ValueError(f"the design writer writes the candidates a program stage lists in {CANDIDATES_COLUMN}")
        written_entries: list[dict[str, Any]] = []
        used_stems: set[str] = set()
        from bionemo_ir.experimental.workflows.tasks.design.batch_adapters import (
            DEFERRED_RESTORE_KEY,
            materialize_deferred_restore,
        )

        for idx, entry in enumerate(entries):
            payload = dict(entry.get("payload") or {})
            entry_metrics = dict(entry.get("metrics") or {})
            if DEFERRED_RESTORE_KEY in payload:
                payload = materialize_deferred_restore(payload)
                struct = payload.get("structure")
                ref = payload.get("input_structure")
                if isinstance(struct, AnnotatedStructure):
                    from bionemo_ir.experimental.workflows.tasks.design.metrics import compute_design_metrics

                    computed_metrics = compute_design_metrics(
                        struct, ref if isinstance(ref, AnnotatedStructure) else None
                    )
                    entry_metrics = {**computed_metrics, **entry_metrics}
            # A program names its candidates uniquely; this keeps two that sanitize alike from overwriting. A lone
            # candidate is named after its request.
            base_stem = (
                record_id if len(entries) == 1 else _output_name(str(entry.get("candidate_id") or f"{record_id}_{idx}"))
            )
            file_stem = base_stem
            suffix_idx = 1
            while file_stem in used_stems:
                file_stem = f"{base_stem}_{suffix_idx}"
                suffix_idx += 1
            used_stems.add(file_stem)
            cif_text, written_path = self._render_candidate(payload, record_id, file_stem)
            payload["cif_text"] = cif_text
            payload["designed_structure_path"] = written_path
            written_entries.append({**entry, "payload": payload, "metrics": entry_metrics})

        primary = written_entries[0] if written_entries else {}
        extra = {
            CANDIDATES_COLUMN: written_entries,
            CONSIDERED_COLUMN: row.get(CONSIDERED_COLUMN, len(written_entries)),
        }
        return self._output_row(
            row,
            primary.get("payload") or {},
            primary.get("metrics") or row.get("metrics") or {},
            primary.get("provenance") or row.get("provenance") or {},
            extra,
        )

    def on_row_error(self, row: dict[str, Any], error: Exception) -> dict[str, Any]:
        del row, error
        return {"cif_text": None, "designed_structure_path": None}


class DesignWriterStage(StatefulStage):
    """Post stage writing designed structures as annotated or generic mmCIF."""

    fn: type[StatefulStageUDF] = DesignWriterUDF
    update_row: bool = False

    @classmethod
    def create(
        cls,
        *,
        output_dir: str | None = None,
        format: Literal["cif", "cif.zst", "cif.gz"] = "cif",
        author: str = "unknown_user",
        date: str | None = None,
        time: str | None = None,
        include_entities: bool = True,
        legacy_annotations: bool = False,
        map_batches_kwargs: Mapping[str, Any] | None = None,
        drop_keys: list[str] | None = None,
    ) -> DesignWriterStage:
        return cls(
            fn_constructor_kwargs={
                "output_dir": output_dir,
                "format": format,
                "author": author,
                "date": date,
                "time": time,
                "include_entities": include_entities,
                "legacy_annotations": legacy_annotations,
            },
            map_batches_kwargs=dict(map_batches_kwargs or {}),
            drop_keys=drop_keys,
        )


__all__ = ["DesignWriterStage", "DesignWriterStageConfig", "DesignWriterUDF"]
