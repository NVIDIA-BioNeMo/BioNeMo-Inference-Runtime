# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import json
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import numpy as np

from bionemo_ir.data.columns import CANDIDATES_COLUMN, CONSIDERED_COLUMN, WRITER_FORMAT_COLUMN
from bionemo_ir.data.schemas import FoldingOutput
from bionemo_ir.data.writers import CIFWriter, PDBWriter, _text
from bionemo_ir.experimental.workflows.candidates import PROVENANCE_COLUMNS, TIMING_COLUMNS
from bionemo_ir.experimental.workflows.stage import StatefulStage, StatefulStageUDF
from bionemo_ir.experimental.workflows.tasks.folding.extras import EXTRAS_COLUMN, extras_json
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import FoldingFileNames

_SUPPORTED_FORMATS = {"pdb", "cif"}
_RUN_COLUMNS = frozenset((*TIMING_COLUMNS, *PROVENANCE_COLUMNS.values()))


def normalize_writer_formats(raw: Any, *, label: str = "writer_format") -> list[str]:
    """Return validated, deduplicated writer formats (preserving order) from a string or sequence of strings."""
    if isinstance(raw, str):
        formats = [raw]
    elif isinstance(raw, Sequence) and not isinstance(raw, bytes | bytearray):
        formats = list(raw)
    else:
        raise ValueError(
            f"Unsupported writer format: {label} must name one or more of {sorted(_SUPPORTED_FORMATS)}, got {raw!r}"
        )
    unsupported = [fmt for fmt in formats if not isinstance(fmt, str) or fmt not in _SUPPORTED_FORMATS]
    if not formats or unsupported:
        raise ValueError(
            f"Unsupported writer format: {label} must name one or more of {sorted(_SUPPORTED_FORMATS)}, got {raw!r}"
        )
    return list(dict.fromkeys(formats))


_SCORE_PRECISION = 4
_SCORE_SCALE = 10**_SCORE_PRECISION
# Rounded scores in [0, _SCORE_GRID_MAX], which covers PAE in angstroms, are spelled from one shared token table.
_SCORE_GRID_MAX = 32
# Score sets with at least this many values encode on a helper thread; smaller ones take less than the handoff.
_SCORE_THREAD_MIN_VALUES = 65536


def _encode_float_array(values: np.ndarray) -> str:
    """Return ``json.dumps(values.tolist())`` for a float64 array.

    Rounded scores repeat few distinct values: an ``N x N`` PAE matrix rounded
    to 0.001 within ``[0, 32)`` has at most 32,000. Each distinct value is
    encoded once and the text is joined from that table, which avoids encoding
    every element separately.
    """
    if values.size == 0:
        return json.dumps(values.tolist())
    # Bit patterns keep -0.0 distinct from 0.0, which ``json`` encodes differently.
    bits, inverse = np.unique(np.ascontiguousarray(values).view(np.int64), return_inverse=True)
    # One encoder call for the whole table; a float token never contains ", ".
    table = np.array(json.dumps(bits.view(np.float64).tolist())[1:-1].split(", "), dtype=object)
    return _join_json_tokens(table[inverse.reshape(values.shape)])


def _encode_rounded_float32_array(values: np.ndarray) -> str:
    """Return :func:`_encode_float_array` of ``np.round(values.astype(np.float64), _SCORE_PRECISION)``.

    ``np.round`` multiplies by ``10**_SCORE_PRECISION``, rounds to an integer and
    divides. For values in ``[0, _SCORE_GRID_MAX]`` those integers index the token
    table of :func:`_text.grid_tokens`, which spells the same text without the
    division or a per-value encoding.
    """
    scaled = values.astype(np.float64)
    scaled *= _SCORE_SCALE
    np.rint(scaled, out=scaled)
    # ``signbit`` rejects negatives and -0.0; NaN fails the upper bound.
    if (
        _SCORE_PRECISION == _text.GRID_DECIMALS
        and scaled.ndim
        and scaled.size
        and not np.signbit(scaled).any()
        and scaled.max() <= _SCORE_GRID_MAX * _SCORE_SCALE
    ):
        text = _text.json_grid_text(scaled.astype(np.int32), _text.grid_tokens(_SCORE_GRID_MAX))
        if text is not None:
            return text
    scaled /= _SCORE_SCALE
    return _encode_float_array(scaled)


def _finite_metrics(metrics: Mapping[str, Any] | None) -> dict[str, float]:
    return {
        str(key): float(value)
        for key, value in (metrics or {}).items()
        if isinstance(value, int | float | np.integer | np.floating)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    }


def _confidence_values(values: Mapping[str, object]) -> dict[str, object]:
    """Keep finite scores and nonempty numeric tables, omitting arrays and missing values."""
    result: dict[str, object] = dict(_finite_metrics(values))
    for key, value in values.items():
        if isinstance(value, Mapping) and (table := _confidence_values(value)):
            result[str(key)] = table
    return result


def program_metrics_json(metrics: Mapping[str, Any] | None) -> str | None:
    """Return the finite scalar ``metrics`` a program added to a candidate as JSON, or ``None`` when it added none.

    This is the ``__program_metrics__`` column of a flat row: a string, so Arrow types it the same for every row.
    """
    finite = _finite_metrics(metrics)
    return json.dumps(finite) if finite else None


def _join_json_tokens(tokens: np.ndarray) -> str:
    if tokens.ndim == 1:
        return "[" + ", ".join(tokens.tolist()) + "]"
    return "[" + ", ".join(_join_json_tokens(row) for row in tokens) + "]"


class _PendingScores:
    """Score JSON, encoded on a helper thread when the score arrays are large.

    The array encoders spend most of their time in NumPy, which releases the
    GIL, so a helper thread overlaps them with the structure text that the
    caller builds meanwhile. Small score sets encode when :meth:`result` runs,
    because a thread handoff would cost more than it hides.
    """

    def __init__(self, encode: Callable[[FoldingOutput], str], record: FoldingOutput) -> None:
        self._encode = encode
        self._record = record
        self._future: Future[str] | None = None
        values = sum(value.size for value in record.get_score_values().values() if isinstance(value, np.ndarray))
        if values >= _SCORE_THREAD_MIN_VALUES:
            self._future = Future()
            threading.Thread(target=self._run, name="bioir-writer-scores", daemon=True).start()

    def _run(self) -> None:
        try:
            self._future.set_result(self._encode(self._record))
        except BaseException as error:
            self._future.set_exception(error)

    def result(self) -> str:
        """Return the score JSON, raising any error from encoding it."""
        if self._future is None:
            return self._encode(self._record)
        return self._future.result()

    def settle(self) -> None:
        """Wait for a helper thread without raising, before another error propagates."""
        if self._future is not None:
            self._future.exception()


class WriterUDF(StatefulStageUDF):
    """Terminal pipeline stage that writes predicted structures to disk.

    ``pack_output`` is ``False`` so the returned row is a flat Arrow-friendly
    dict rather than the packed ``DATA_COLUMN`` format used between earlier
    stages.

    Supports writing **multiple formats** in a single pass when ``format``
    is a list (e.g. ``["pdb", "cif"]``).  Both files are produced from the
    same ``FoldingOutput``, so atom coordinates are guaranteed identical.

    Output row schema
    -----------------
    Each call to :meth:`udf_for_item` returns a dict with these keys:

    * ``output_path`` (*str | None*) - filesystem path of the first (or
      only) written structure file.
    * ``output_paths`` (*str*) - **JSON-encoded** dict mapping each
      format to its filesystem path, e.g.
      ``'{"pdb": "/out/id.pdb", "cif": "/out/id.cif"}'``.
    * ``format`` (*str*) - the primary format written (first element when
      a list was configured).
    * ``output_raw`` (*str*) - the raw file content of the primary format.
    * ``scores`` (*str*) - **JSON-encoded** string of prediction quality
      metrics (pLDDT, pTM, ipTM, ...).  Encoded as a JSON string (rather
      than a raw dict) so the column has a uniform ``string`` type in
      PyArrow, avoiding schema-inference errors when score dicts have
      varying structures across rows.  To access the scores dict::

          import json
          scores = json.loads(row["scores"])
          plddt = scores.get("plddt")

    * ``__extras__`` (*str*, only with ``extras=True`` on workflow/program rows carrying ``__candidates__``) -
      **JSON-encoded** extras of the candidate's output: its keys beyond the ``FoldingOutput`` fields, such as a
      model's own scores (:mod:`~bionemo_ir.experimental.workflows.tasks.folding.extras`). Left out when the output
      has none.
    * ``__record_id`` (*str | None*) - propagated record identifier.
    """

    pack_output = False
    # Flat rows feed Arrow under Ray, which holds a count and the first candidate's metrics and seed columns, not the
    # candidates or their conditioning.
    carried_columns = (CONSIDERED_COLUMN, "__program_metrics__", *PROVENANCE_COLUMNS.values())

    def __init__(
        self,
        compute_by_rows: bool,
        drop_keys: list[str],
        expected_input_keys: list[str],
        update_row: bool,
        mappings: dict[str, Any],
        format: str | list[str] | None = "pdb",
        output_path: str | None = None,
        extras: bool = False,
        write_full_pae: bool = False,
        write_full_pde: bool = False,
        inline_pair_matrices: bool = True,
        write_confidence_summary: bool = False,
        file_names: FoldingFileNames | dict[str, object] | None = None,
        confidence_fields: list[str] | dict[str, str] | None = None,
        cif_atom_order: str = "slot",
    ):
        super().__init__(compute_by_rows, drop_keys, expected_input_keys, update_row)
        if cif_atom_order not in ("slot", "token"):
            raise ValueError(f"unknown cif_atom_order {cif_atom_order!r}")
        self.file_names = FoldingFileNames.model_validate(file_names if file_names is not None else {})
        self.confidence_fields = (
            {key: key for key in confidence_fields} if isinstance(confidence_fields, list) else confidence_fields
        )
        self.cif_atom_order = cif_atom_order
        self.matrix_files: dict[str, str] = {}
        if write_full_pae:
            self.matrix_files["pae"] = self.file_names.pae
        if write_full_pde:
            self.matrix_files["pde"] = self.file_names.pde
        self.inline_pair_matrices = inline_pair_matrices
        self.write_confidence_summary = write_confidence_summary
        self.formats: list[str] = normalize_writer_formats(format or "pdb", label="format")
        self.mappings = mappings
        self.output_path = output_path
        self.extras = extras

    @property
    def format(self) -> str:
        """Primary (first) format — kept for backward compatibility."""
        return self.formats[0]

    def round_floats(self, o: Any, precision: int = _SCORE_PRECISION) -> Any:
        if isinstance(o, float):
            return round(o, precision)
        if isinstance(o, dict):
            return {k: self.round_floats(v, precision) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [self.round_floats(x, precision) for x in o]
        return o

    def _encode_scores(self, record: FoldingOutput) -> str:
        """Round the scores to :data:`_SCORE_PRECISION` decimals and encode them once.

        float32 arrays are rounded in NumPy. Their product with ``10**4`` is exact
        in float64 (a 24-bit significand times 625 fits in 34 bits), and both
        ``np.round`` and Python ``round`` break ties to even and divide with
        correct rounding, so the result is bit-identical to :meth:`round_floats`
        without the per-element Python loop; :func:`_encode_rounded_float32_array`
        encodes them without converting them to lists. Every other value keeps
        :meth:`round_floats`. The text is joined once, since a PAE field alone can
        run to tens of megabytes.
        """
        parts = ["{"]
        for key, value in record.get_score_values().items():
            if isinstance(value, np.ndarray) and value.dtype == np.float32:
                encoded = _encode_rounded_float32_array(value)
            elif isinstance(value, np.ndarray):
                encoded = json.dumps(self.round_floats(value.tolist()))
            else:
                encoded = json.dumps(self.round_floats(value))
            if len(parts) > 1:
                parts.append(", ")
            parts += (json.dumps(key), ": ", encoded)
        parts.append("}")
        return "".join(parts)

    def _create_writer(self, fmt: str):
        res_type_mapping = self.mappings.get("res_type_mapping", None)
        atom_type_mapping = self.mappings.get("atom_type_mapping", None)
        if res_type_mapping is None or atom_type_mapping is None:
            raise ValueError(
                "WriterUDF requires both 'res_type_mapping' and "
                "'atom_type_mapping' to write PDB or CIF. "
                "Ensure WriterStage is configured with proper mappings."
            )
        if fmt == "pdb":
            return PDBWriter(res_type_mapping=res_type_mapping, atom_type_mapping=atom_type_mapping)
        if fmt == "cif":
            return CIFWriter(res_type_mapping=res_type_mapping, atom_type_mapping=atom_type_mapping)
        raise ValueError(f"Invalid format: {fmt}")

    def _row_formats(self, row: Mapping[str, Any]) -> list[str]:
        """Return the formats to write for ``row``: its per-request ``writer_format`` override, else the configured ones."""
        raw = row.get(WRITER_FORMAT_COLUMN)
        if raw is None:
            return self.formats
        decoded = json.loads(raw) if isinstance(raw, str) else raw
        return normalize_writer_formats(decoded)

    def _output_paths(self, request: str, candidates: Sequence[str], formats: Sequence[str]) -> list[dict[str, str]]:
        """Plan and check all destinations before writing the first candidate, including optional files."""
        if not self.output_path:
            return [{} for _ in candidates]

        root = Path(self.output_path)
        templates = self.file_names
        input_id = Path(request).name
        several = len(candidates) > 1
        directory = root / (request if templates.request_subdir or several else Path(request).parent)
        resolved = directory.resolve()
        if not input_id or input_id == ".." or not resolved.is_relative_to(root.resolve()):
            raise ValueError("Output path escapes output directory")

        outputs = []
        seen: set[Path] = set()
        for rank, candidate in enumerate(candidates):
            if several and (candidate in ("", ".", "..") or "/" in candidate or "\\" in candidate):
                raise ValueError(f"Output path escapes output directory: invalid candidate id {candidate!r}")
            stem = candidate if several else input_id
            if templates.structure is not None:
                stem = templates.structure.format(input_id=input_id, candidate_id=candidate, rank=rank)
            if stem in ("", ".", "..") or "/" in stem or "\\" in stem:
                raise ValueError(f"Output path escapes output directory: invalid file stem {stem!r}")
            names = {fmt: f"{stem}.{fmt}" for fmt in formats}
            if templates.scores is not None:
                names["scores"] = templates.scores.format(stem=stem) + ".json"
            if self.write_confidence_summary:
                names["confidence"] = templates.confidence.format(stem=stem) + ".json"
            for key, template in self.matrix_files.items():
                names[key] = template.format(stem=stem) + ".npz"

            paths = {key: directory / name for key, name in names.items()}
            for path in paths.values():
                target = path.resolve()
                if target.parent != resolved:
                    raise ValueError("Output path escapes output directory")
                if target in seen:
                    raise ValueError(f"Duplicate output path: {path}")
                seen.add(target)
            outputs.append({key: str(path) for key, path in paths.items()})
        directory.mkdir(parents=True, exist_ok=True)
        return outputs

    async def udf_for_item(self, row: dict[str, Any]) -> dict[str, Any]:
        """Write every kept structure in every configured format, plus its scores.

        By default one kept structure is named after its request (``<id>.<ext>``, ``<id>_scores.json``), whatever the id
        of its candidate. Several are named by candidate, best first, in a directory of the request
        (``<id>/<candidate id>.<ext>``, ``<id>/<candidate id>_scores.json``), and each file equals what a lone write
        of that candidate produces. The row keeps the first candidate's columns at the top level, and a request that
        kept several adds ``__candidates__``, a JSON string with one ``{candidate_id, provenance, payload}`` entry per
        candidate, whose payload holds the columns of a lone row.

        Args:
            row: Folding outputs for a single record: the first kept candidate's payload, and for a row of a program
                stage the list of every kept candidate.

        Returns:
            The written paths, the primary serialized structure, the scores and any timing fields carried on the input
            row. The stage also carries the row's ``__considered__``, the first candidate's metrics and its seed
            columns (``random_seed``, ``rng_mode``, ``sampling_seed``).
        """
        kept = row.get(CANDIDATES_COLUMN)  # a program stage lists what it kept; a row of the stable pipeline lists none
        if kept is not None and not kept:
            raise ValueError("the folding writer has no structure to write: the program kept none")
        row_id = row.get(self.RECORD_ID_IN_BATCH_COLUMN)
        formats = self._row_formats(row)
        request = str(row_id or row.get(self.IDX_IN_BATCH_COLUMN, "0"))
        entries: list[dict[str, Any]] = []
        if kept is None or len(kept) == 1:
            entry = kept[0] if kept else None
            candidate = str(entry.get("candidate_id", request)) if entry else request
            [paths] = self._output_paths(request, [candidate], formats)
            result = self._write_one(entry["payload"] if entry else row, formats, paths, entry)
            if entry:
                extra_provenance = {
                    key: value
                    for key, value in (entry.get("provenance") or {}).items()
                    if key not in PROVENANCE_COLUMNS
                }
                if extra_provenance:
                    result["__provenance__"] = json.dumps(extra_provenance)
        else:
            candidate_ids = [str(entry["candidate_id"]) for entry in kept]
            if len(set(candidate_ids)) != len(candidate_ids):
                raise ValueError(
                    f"the folding writer requires unique candidate IDs, the program repeated one: {candidate_ids}"
                )
            destinations = self._output_paths(request, candidate_ids, formats)
            for entry, paths in zip(kept, destinations, strict=True):
                written = self._write_one(entry["payload"], formats, paths, entry)
                if metrics := program_metrics_json(entry["metrics"]):
                    written["__program_metrics__"] = metrics
                entries.append(
                    {"candidate_id": entry["candidate_id"], "provenance": entry["provenance"], "payload": written}
                )
            result = dict(entries[0]["payload"])
        result[self.RECORD_ID_IN_BATCH_COLUMN] = row_id
        for timing_key in TIMING_COLUMNS:
            if timing_key in row:
                result[timing_key] = row[timing_key]
        if entries:
            result[CANDIDATES_COLUMN] = json.dumps(entries)
        return result

    def _write_one(
        self,
        source: Mapping[str, Any],
        formats: Sequence[str],
        paths: Mapping[str, str],
        entry: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Serialize one prediction using the paths planned for its request."""
        file_only = self.matrix_files if paths and not self.inline_pair_matrices else ()
        chain_indices = source.get("chain_indices")
        if chain_indices is None:
            residue_indices = source.get("residue_indices")
            if residue_indices is not None:
                chain_indices = np.zeros_like(residue_indices, dtype=np.int64)

        b_factors = source.get("b_factors")
        if b_factors is None:
            atom_mask = source.get("atom_mask")
            if atom_mask is not None:
                b_factors = np.zeros_like(atom_mask, dtype=np.float32)

        record = FoldingOutput(
            atom_positions=source.get("atom_positions"),
            residue_types=source.get("residue_types"),
            atom_mask=source.get("atom_mask"),
            residue_indices=source.get("residue_indices"),
            b_factors=b_factors,
            chain_indices=chain_indices,
            plddt=source.get("plddt"),
            ptm=source.get("ptm"),
            iptm=source.get("iptm"),
            pae=None if "pae" in file_only else source.get("pae"),
            max_pae=source.get("max_pae"),
            residue_names=source.get("residue_names"),
            mol_types=source.get("mol_types"),
            atom_names=source.get("atom_names"),
            atom_elements=source.get("atom_elements"),
            atom_token_rank=source.get("atom_token_rank"),
        )
        output_paths: dict[str, str | None] = {}
        primary_raw: str | None = None

        scores = _PendingScores(self._encode_scores, record)
        try:
            for fmt in formats:
                out_path = paths.get(fmt)
                writer = self._create_writer(fmt)
                writer.set_output_path(out_path)
                if fmt == "cif" and self.cif_atom_order == "token":
                    raw = writer.write(record, token_order=True)
                else:
                    raw = writer.write(record)

                output_paths[fmt] = out_path
                if primary_raw is None:
                    primary_raw = raw
        except BaseException:
            scores.settle()
            raise

        scores_json = scores.result()

        if score_path := paths.get("scores"):
            with open(score_path, "w") as f:
                f.write(scores_json)

        primary_path = output_paths.get(formats[0])
        written = {
            "output_path": primary_path,
            "output_paths": json.dumps(output_paths),
            "format": formats[0],
            "output_raw": primary_raw,
            "scores": scores_json,
        }
        if artifacts := self._write_artifacts(source, paths, entry.get("metrics") if entry else None):
            written["artifact_paths"] = json.dumps(artifacts)
        if self.extras and entry is not None and (extras := extras_json(source, exclude=file_only)):
            written[EXTRAS_COLUMN] = extras
        return written

    def _write_artifacts(
        self, source: Mapping[str, Any], paths: Mapping[str, str], metrics: Mapping[str, Any] | None
    ) -> dict[str, str]:
        """Save requested matrices without compression and report only files actually written."""
        artifacts = {}
        for key in self.matrix_files:
            if key in paths and source.get(key) is not None:
                np.savez(paths[key], **{key: np.asarray(source[key], dtype=np.float32)})
                artifacts[key] = paths[key]
        if path := paths.get("confidence"):
            summary = self._confidence_summary(source, metrics)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(summary, fh, indent=4, allow_nan=False)
            artifacts["confidence"] = path
        return artifacts

    def _confidence_summary(
        self, source: Mapping[str, object], metrics: Mapping[str, object] | None
    ) -> dict[str, object]:
        """Use the model's finite values first and fill missing scores from the program's metrics."""
        fields = self.confidence_fields
        if fields is None:
            scores = {k: v for k, v in source.items() if not k.startswith("__") and k not in _RUN_COLUMNS}
        else:
            scores = {key: source.get(key) for key in fields}
        summary = {**_finite_metrics(metrics), **_confidence_values(scores)}
        if fields is None:
            return summary
        return {name: summary[key] for key, name in fields.items() if key in summary}

    def on_row_error(self, row: dict[str, Any], error: Exception) -> dict[str, Any]:
        return {
            "output_path": None,
            "output_paths": json.dumps({}),
            "format": self.format,
            "output_raw": None,
        }


class WriterStage(StatefulStage):
    """Pipeline stage configuration for :class:`WriterUDF`.

    This is a terminal stage (``update_row=False``): its output replaces the
    input row entirely.  The output schema is flat and Arrow-friendly —
    see :class:`WriterUDF` for the exact column definitions.

    .. note::
       The ``scores`` column is a **JSON string**, not a dict.  Consumers
       must call ``json.loads(row["scores"])`` to obtain the scores dict.
       This ensures uniform PyArrow typing across rows with heterogeneous
       score structures.
    """

    fn: type[StatefulStageUDF] = WriterUDF
    update_row: bool = False

    def get_required_input_keys(self) -> dict[str, str]:
        return {
            "atom_positions": "The atom positions of the output. ",
            "residue_types": "The residue types of the output. ",
            "atom_mask": "The atom mask of the output. ",
            "residue_indices": "The residue indices of the output. ",
        }
