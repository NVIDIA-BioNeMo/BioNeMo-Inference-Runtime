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

import asyncio
import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from bionemo_ir.experimental.workflows.tasks.folding.stages.writer_stage import WriterStage, WriterUDF


@pytest.fixture
def sample_row():
    n_res = 64
    return {
        "atom_positions": np.random.randn(n_res, 37, 3),
        "residue_types": np.random.randint(0, 20, n_res),
        "atom_mask": np.ones((n_res, 37)),
        "residue_indices": np.arange(1, n_res + 1),
        "b_factors": np.random.rand(n_res, 37) * 100,
        "chain_indices": np.zeros(n_res, dtype=np.int64),
        "__record_id": "test_protein",
        "__idx_in_batch": 0,
    }


@pytest.fixture
def writer_udf():
    return WriterUDF(
        compute_by_rows=True,
        drop_keys=[],
        expected_input_keys=["atom_positions", "residue_types", "atom_mask", "residue_indices"],
        update_row=False,
        mappings={},
        format="pdb",
        output_path=None,
    )


class TestWriterUDFInit:
    def test_init_with_defaults(self):
        udf = WriterUDF(
            compute_by_rows=True,
            drop_keys=[],
            expected_input_keys=[],
            update_row=False,
            mappings={},
        )
        assert udf.format == "pdb"
        assert udf.output_path is None
        assert udf.mappings == {}

    def test_init_with_custom_format_pdb(self):
        udf = WriterUDF(
            compute_by_rows=True,
            drop_keys=[],
            expected_input_keys=[],
            update_row=False,
            mappings={},
            format="pdb",
        )
        assert udf.format == "pdb"
        assert udf.formats == ["pdb"]

    def test_init_with_custom_format_cif(self):
        udf = WriterUDF(
            compute_by_rows=True,
            drop_keys=[],
            expected_input_keys=[],
            update_row=False,
            mappings={},
            format="cif",
        )
        assert udf.format == "cif"
        assert udf.formats == ["cif"]

    def test_init_with_multi_format(self):
        udf = WriterUDF(
            compute_by_rows=True,
            drop_keys=[],
            expected_input_keys=[],
            update_row=False,
            mappings={},
            format=["pdb", "cif"],
        )
        assert udf.format == "pdb"
        assert udf.formats == ["pdb", "cif"]

    def test_init_with_output_path(self):
        udf = WriterUDF(
            compute_by_rows=True,
            drop_keys=[],
            expected_input_keys=[],
            update_row=False,
            mappings={},
            output_path="/tmp/output",
        )
        assert udf.output_path == "/tmp/output"

    def test_init_with_mappings(self):
        mappings = {"res_type_mapping": {0: "ALA"}}
        udf = WriterUDF(
            compute_by_rows=True,
            drop_keys=[],
            expected_input_keys=[],
            update_row=False,
            mappings=mappings,
        )
        assert udf.mappings == mappings


class TestWriterUDFCreateWriter:
    def test_create_writer_pdb_format(self):
        from bionemo_ir.data.schemas.basic import AtomTypes, ResTypes
        from bionemo_ir.data.writers import PDBWriter

        basic_20 = ResTypes.basic_20_residue_types()
        res_type_mapping = {i: basic_20[i] for i in range(len(basic_20))}
        all_atom_types = AtomTypes.all_types()
        atom_type_mapping = {i: all_atom_types[i] for i in range(len(all_atom_types))}
        udf = WriterUDF(
            compute_by_rows=True,
            drop_keys=[],
            expected_input_keys=[],
            update_row=False,
            mappings={"res_type_mapping": res_type_mapping, "atom_type_mapping": atom_type_mapping},
            format="pdb",
        )
        writer = udf._create_writer("pdb")
        assert isinstance(writer, PDBWriter)

    def test_pdb_writer_uses_canonical_protein_residue_names(self):
        from bionemo_ir.data.schemas import FoldingOutput
        from bionemo_ir.data.schemas.basic import AtomTypes, ResTypes
        from bionemo_ir.data.writers import PDBWriter

        output = PDBWriter(
            res_type_mapping={0: ResTypes.A},
            atom_type_mapping={0: AtomTypes.CA},
            output_path=None,
        ).write(
            FoldingOutput(
                atom_positions=np.zeros((1, 1, 3), dtype=np.float32),
                residue_types=np.array([0], dtype=np.int64),
                atom_mask=np.ones((1, 1), dtype=np.float32),
                residue_indices=np.array([1], dtype=np.int64),
                b_factors=np.zeros((1, 1), dtype=np.float32),
                chain_indices=np.array([0], dtype=np.int64),
            )
        )

        atom_line = next(line for line in output.splitlines() if line.startswith("ATOM"))
        assert atom_line[17:20] == "ALA"

    def test_create_writer_cif_format(self):
        from bionemo_ir.data.schemas.basic import AtomTypes, ResTypes
        from bionemo_ir.data.writers import CIFWriter

        basic_20 = ResTypes.basic_20_residue_types()
        res_type_mapping = {i: basic_20[i] for i in range(len(basic_20))}
        all_atom_types = AtomTypes.all_types()
        atom_type_mapping = {i: all_atom_types[i] for i in range(len(all_atom_types))}
        udf = WriterUDF(
            compute_by_rows=True,
            drop_keys=[],
            expected_input_keys=[],
            update_row=False,
            mappings={"res_type_mapping": res_type_mapping, "atom_type_mapping": atom_type_mapping},
            format="cif",
        )
        writer = udf._create_writer("cif")
        assert isinstance(writer, CIFWriter)

    def test_create_writer_invalid_format_raises(self):
        from bionemo_ir.data.schemas.basic import AtomTypes, ResTypes

        basic_20 = ResTypes.basic_20_residue_types()
        res_type_mapping = {i: basic_20[i] for i in range(len(basic_20))}
        all_atom_types = AtomTypes.all_types()
        atom_type_mapping = {i: all_atom_types[i] for i in range(len(all_atom_types))}
        udf = WriterUDF(
            compute_by_rows=True,
            drop_keys=[],
            expected_input_keys=[],
            update_row=False,
            mappings={"res_type_mapping": res_type_mapping, "atom_type_mapping": atom_type_mapping},
            format="pdb",
        )
        with pytest.raises(ValueError, match=r"Invalid format.*"):
            udf._create_writer("invalid")

    def test_init_invalid_format_raises(self):
        with pytest.raises(ValueError, match=r"Unsupported writer format"):
            WriterUDF(
                compute_by_rows=True,
                drop_keys=[],
                expected_input_keys=[],
                update_row=False,
                mappings={},
                format="invalid",
            )


class TestWriterUDFProcessing:
    def test_udf_for_item_returns_output_dict(self, writer_udf, sample_row):
        with patch.object(writer_udf, "_create_writer") as mock_create:
            mock_writer = MagicMock()
            mock_writer.write.return_value = "ATOM..."
            mock_create.return_value = mock_writer

            result = asyncio.run(writer_udf.udf_for_item(sample_row))

            assert "output_path" in result
            assert "format" in result
            assert "output_raw" in result
            assert "output_paths" in result
            assert "scores" in result

    def test_udf_for_item_format_in_output(self, writer_udf, sample_row):
        with patch.object(writer_udf, "_create_writer") as mock_create:
            mock_writer = MagicMock()
            mock_writer.write.return_value = "ATOM..."
            mock_create.return_value = mock_writer

            result = asyncio.run(writer_udf.udf_for_item(sample_row))

            assert result["format"] == "pdb"

    def test_udf_for_item_with_output_path(self, sample_row):
        with tempfile.TemporaryDirectory() as tmpdir:
            udf = WriterUDF(
                compute_by_rows=True,
                drop_keys=[],
                expected_input_keys=[],
                update_row=False,
                mappings={},
                format="pdb",
                output_path=tmpdir,
            )

            with patch.object(udf, "_create_writer") as mock_create:
                mock_writer = MagicMock()
                mock_writer.write.return_value = "ATOM..."
                mock_create.return_value = mock_writer

                result = asyncio.run(udf.udf_for_item(sample_row))

                expected_path = os.path.join(tmpdir, "test_protein.pdb")
                assert result["output_path"] == expected_path

    def test_udf_for_item_without_record_id(self, sample_row):
        del sample_row["__record_id"]

        with tempfile.TemporaryDirectory() as tmpdir:
            udf = WriterUDF(
                compute_by_rows=True,
                drop_keys=[],
                expected_input_keys=[],
                update_row=False,
                mappings={},
                format="pdb",
                output_path=tmpdir,
            )

            with patch.object(udf, "_create_writer") as mock_create:
                mock_writer = MagicMock()
                mock_writer.write.return_value = "ATOM..."
                mock_create.return_value = mock_writer

                result = asyncio.run(udf.udf_for_item(sample_row))

                expected_path = os.path.join(tmpdir, "0.pdb")
                assert result["output_path"] == expected_path

    @pytest.mark.parametrize("record_id", ["../escape", "/tmp/escape"])
    def test_udf_for_item_rejects_traversal(self, sample_row, record_id):
        """A record id that escapes the output directory is refused, not written."""
        sample_row["__record_id"] = record_id

        with tempfile.TemporaryDirectory() as tmpdir:
            udf = WriterUDF(
                compute_by_rows=True,
                drop_keys=[],
                expected_input_keys=[],
                update_row=False,
                mappings={},
                output_path=tmpdir,
            )

            with pytest.raises(ValueError, match="escapes output directory"):
                asyncio.run(udf.udf_for_item(sample_row))

    def test_udf_for_item_cif_format(self, sample_row):
        """Test that CIF format produces correct output."""
        with tempfile.TemporaryDirectory() as tmpdir:
            udf = WriterUDF(
                compute_by_rows=True,
                drop_keys=[],
                expected_input_keys=[],
                update_row=False,
                mappings={},
                format="cif",
                output_path=tmpdir,
            )

            with patch.object(udf, "_create_writer") as mock_create:
                mock_writer = MagicMock()
                mock_writer.write.return_value = "data_structure\n#..."
                mock_create.return_value = mock_writer

                result = asyncio.run(udf.udf_for_item(sample_row))

                expected_path = os.path.join(tmpdir, "test_protein.cif")
                assert result["output_path"] == expected_path
                assert result["format"] == "cif"


class TestWriterUDFErrorHandling:
    def test_on_row_error_returns_none_values(self, writer_udf, sample_row):
        error = ValueError("Test error")
        result = writer_udf.on_row_error(sample_row, error)

        assert result["output_path"] is None
        assert result["output_raw"] is None
        assert result["format"] == "pdb"
        assert result["output_paths"] == json.dumps({})


class TestWriterStage:
    def test_stage_fn_is_writer_udf(self):
        stage = WriterStage()
        assert stage.fn == WriterUDF

    def test_stage_update_row_is_false(self):
        stage = WriterStage()
        assert stage.update_row is False

    def test_get_required_input_keys(self):
        stage = WriterStage()
        required_keys = stage.get_required_input_keys()

        assert "atom_positions" in required_keys
        assert "residue_types" in required_keys
        assert "atom_mask" in required_keys
        assert "residue_indices" in required_keys


class TestWriterUDFLigandAtomIdentity:
    """Regression for the nvbug 6932678 follow-up.

    The shared scatter places ligand atoms whose names fall outside the
    ``AtomTypes`` vocabulary into overflow slots, where the slot's canonical
    name says nothing about the atom. ``WriterUDF`` rebuilds a
    ``FoldingOutput`` from the row and used to leave ``atom_names`` and
    ``atom_elements`` behind, so every overflow atom inherited its slot name.
    Inside one ligand residue that collides, and ``modelcif`` rejected it with
    "Multiple atoms with same atom_id". Direct writer calls were unaffected,
    which is why this only showed up in the full pipeline.
    """

    @staticmethod
    def _ligand_row():
        from bionemo_ir.data.features.atom import scatter_flat_atoms_to_folding_layout

        # Names as the Boltz2 SMILES builder emits them for NAG.
        names = ["C24", "C22", "O16", "N23", "C29"]
        elements = ["C", "C", "O", "N", "C"]
        n = len(names)
        positions = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
        scattered = scatter_flat_atoms_to_folding_layout(
            positions,
            np.arange(n),
            names,
            np.ones(n, dtype=bool),
            n,
            atom_elements=elements,
        )
        assert int(scattered.mask.sum()) == n
        return names, {
            "atom_positions": scattered.positions,
            "residue_types": np.full(n, 20, dtype=np.int64),
            "atom_mask": scattered.mask,
            "residue_indices": np.ones(n, dtype=np.int64),
            "chain_indices": np.full(n, 2, dtype=np.int64),
            "residue_names": ["NAG"] * n,
            "mol_types": np.full(n, 3, dtype=np.int64),
            "atom_names": scattered.names,
            "atom_elements": scattered.elements,
            "__record_id": "nag",
            "__idx_in_batch": 0,
        }

    def test_overflow_atom_names_reach_the_written_cif(self):
        from bionemo_ir.data.utils import get_all_atom_types, get_all_residue_types

        names, row = self._ligand_row()
        udf = WriterUDF(
            compute_by_rows=True,
            drop_keys=[],
            expected_input_keys=["atom_positions", "residue_types", "atom_mask", "residue_indices"],
            update_row=False,
            mappings={
                "res_type_mapping": dict(enumerate(get_all_residue_types("boltz2"))),
                "atom_type_mapping": dict(enumerate(get_all_atom_types("boltz2"))),
            },
            format="cif",
            output_path=None,
        )

        result = asyncio.run(udf.udf_for_item(row))

        atom_rows = [line for line in result["output_raw"].splitlines() if line.startswith(("ATOM", "HETATM"))]
        assert len(atom_rows) == len(names)
        written = sorted(line.split()[3] for line in atom_rows)
        assert written == sorted(names)
        # Every atom in one residue must keep a distinct id, or modelcif rejects it.
        assert len(set(written)) == len(written)

    def test_atom_identity_survives_the_arrow_tensor_roundtrip(self):
        """Ray moves rows between stages as Arrow blocks.

        ``atom_names``/``atom_elements`` are fixed-width unicode arrays, a
        different Arrow type from every other field on the row, so their
        transport is worth pinning rather than assuming. This goes through the
        tensor extension directly: ``ArrowBlockBuilder`` would start a local
        Ray instance, which breaks later tests that call ``ray.init``.
        """
        import pyarrow as pa
        from ray.data.extensions.tensor_extension import ArrowTensorArray

        _, row = self._ligand_row()
        table = pa.table({field: ArrowTensorArray.from_numpy(row[field]) for field in ("atom_names", "atom_elements")})

        for field in ("atom_names", "atom_elements"):
            restored = table.column(field).chunk(0).to_numpy()
            assert restored.dtype == row[field].dtype
            assert np.array_equal(restored, row[field])
