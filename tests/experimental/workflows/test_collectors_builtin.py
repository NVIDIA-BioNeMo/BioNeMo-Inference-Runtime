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

"""Unit tests for built-in ``msa`` and ``templates`` collectors and Level-2 source registries."""

from __future__ import annotations

import asyncio
import datetime
import email.message
import io
import json
import tarfile
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import pytest

from bionemo_ir.data.clients import (
    ColabFoldClient,
    ColabFoldConfig,
    ConfigurationError,
    HttpError,
    StructureSource,
    StructureSourceConfig,
    TemplateHit,
    TemplateSearchBackend,
)
from bionemo_ir.data.columns import INFERENCE_ERROR_COLUMN
from bionemo_ir.experimental.workflows.collectors import (
    CollectJob,
    CollectorContext,
    MsaCollector,
    MsaCollectorSpec,
    MsaSourceSpecBase,
    TemplateCollector,
    TemplateCollectorSpec,
    TemplateSourceSpecBase,
    msa_source_kinds,
    register_msa_source,
    register_template_source,
    template_chain_id,
    template_source_kinds,
)
from bionemo_ir.experimental.workflows.collectors.msa import _MSA_SOURCE_SPECS
from bionemo_ir.experimental.workflows.collectors.templates import _TEMPLATE_SOURCE_SPECS, TEMPLATES
from bionemo_ir.experimental.workflows.stage import CollectorStageUDF


def _run_udf(udf: CollectorStageUDF, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    batch = {k: [r.get(k) for r in rows] for k in {key for r in rows for key in r}}

    async def _go() -> list[dict[str, Any]]:
        out_batches = [chunk async for chunk in udf(batch)]
        return udf._unpack_rows_from_batch(out_batches[0])

    return asyncio.run(_go())


def _mmcif(
    pdb_id: str, release: str | None, *, auth_chain: str = "A", label_chain: str = "A", group: str = "ATOM"
) -> str:
    rev = ""
    if release is not None:
        rev = f"""\
loop_
_pdbx_audit_revision_history.ordinal
_pdbx_audit_revision_history.revision_date
1 {release}
"""
    seq_id = "." if group == "HETATM" else "1"
    return f"""\
data_{pdb_id}
{rev}loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
{group} 1 N N . ALA {label_chain} 1 {seq_id} ? 0.0 0.0 0.0 1.0 10.0 1 ALA {auth_chain} N 1
"""


class _FakeMsaBackend:
    name = "fake_msa"

    def __init__(self, *, unpaired_error: Exception | None = None, paired_error: Exception | None = None) -> None:
        self.unpaired_calls: list[str] = []
        self.paired_calls: list[tuple[str, ...]] = []
        self.unpaired_error = unpaired_error
        self.paired_error = paired_error
        self.bad_a3m: str | None = None

    def identity(self) -> Mapping[str, Any]:
        return {"url": "fake://msa"}

    def unpaired(self, sequence: str) -> str:
        self.unpaired_calls.append(sequence)
        if self.unpaired_error is not None:
            raise self.unpaired_error
        if self.bad_a3m is not None:
            return self.bad_a3m
        return f">q\n{sequence}\n>hit\n{sequence}\n"

    def paired(self, sequences: Sequence[str]) -> list[str]:
        key = tuple(sequences)
        self.paired_calls.append(key)
        if self.paired_error is not None:
            raise self.paired_error
        return [f">q{i}\n{seq}\n>p{i}\n{seq}\n" for i, seq in enumerate(sequences)]


class _FakeTemplateBackend:
    name = "fake_tpl"

    def __init__(self, hits: list[TemplateHit], error: Exception | None = None) -> None:
        self.hits = hits
        self.error = error
        self.calls: list[str] = []

    def identity(self) -> Mapping[str, Any]:
        return {"url": "fake://tpl"}

    def search_templates(self, sequence: str) -> list[TemplateHit]:
        self.calls.append(sequence)
        if self.error is not None:
            raise self.error
        return list(self.hits)


class _FakeStructureSource(StructureSource):
    def __init__(self, entries: Mapping[str, str | Exception]) -> None:
        super().__init__(StructureSourceConfig(url="https://fake.rcsb/{pdb_id}.cif"))
        self.entries = dict(entries)
        self.calls: list[str] = []

    def mmcif(self, pdb_id: str) -> str:
        self.calls.append(pdb_id)
        item = self.entries.get(pdb_id.lower())
        if item is None:
            raise HttpError(f"{pdb_id} missing", 404)
        if isinstance(item, Exception):
            raise item
        return item


# ---------------------------------------------------------------------------
# Level-2 open registries (@register_msa_source, @register_template_source)
# ---------------------------------------------------------------------------


def test_level2_source_registries_support_custom_plugins_and_shorthands() -> None:
    assert "msa_nim" in msa_source_kinds()
    assert "colabfold" in msa_source_kinds()
    assert "colabfold" in template_source_kinds()

    spec_short = MsaCollectorSpec.model_validate({"source": "colabfold"})
    assert spec_short.source.kind == "colabfold"

    @register_msa_source
    class _CustomMsaSource(MsaSourceSpecBase):
        kind: Literal["_test_custom_msa"] = "_test_custom_msa"
        endpoint: str = "https://internal.corp/msa"

        def build(self, context: CollectorContext | None = None) -> _FakeMsaBackend:
            del context
            return _FakeMsaBackend()

    @register_template_source
    class _CustomTplSource(TemplateSourceSpecBase):
        kind: Literal["_test_custom_tpl"] = "_test_custom_tpl"

        def build(self, context: CollectorContext | None = None) -> _FakeTemplateBackend:
            del context
            return _FakeTemplateBackend([])

    try:
        msa_spec = MsaCollectorSpec.model_validate({"source": {"kind": "_test_custom_msa", "endpoint": "https://x"}})
        roundtrip = MsaCollectorSpec.model_validate(msa_spec.model_dump(mode="json"))
        assert isinstance(roundtrip.source, _CustomMsaSource)
        assert roundtrip.source.endpoint == "https://x"

        tpl_spec = TemplateCollectorSpec.model_validate({"source": "_test_custom_tpl"})
        assert isinstance(tpl_spec.source, _CustomTplSource)
    finally:
        _MSA_SOURCE_SPECS.pop("_test_custom_msa", None)
        _TEMPLATE_SOURCE_SPECS.pop("_test_custom_tpl", None)


# ---------------------------------------------------------------------------
# MsaCollector behavior
# ---------------------------------------------------------------------------


def test_msa_collector_enriches_proteins_skips_existing_and_non_proteins_and_caches_by_codec(tmp_path: Path) -> None:
    backend = _FakeMsaBackend()
    udf = CollectorStageUDF(collectors=[MsaCollector(source=backend)], cache_dir=tmp_path)

    existing_msa = [{"content": ">q\nGGGG\n", "path": None, "format": "a3m"}]
    record = {
        "input_id": "complex1",
        "polymers": [
            {"polymer_type": "protein", "chain_id": "A", "sequence": "ACDE"},
            {"polymer_type": "protein", "chain_id": "B", "sequence": "FGHI"},
            {"polymer_type": "protein", "chain_id": "C", "sequence": "GGGG", "msas": existing_msa},
            {"polymer_type": "rna", "chain_id": "R", "sequence": "AUGC"},
            {"polymer_type": "ccd_ligand", "chain_id": "L", "sequence": "ATP"},
        ],
    }
    out = _run_udf(udf, [{"record": record}])
    polymers = out[0]["record"]["polymers"]

    assert polymers[0]["msas"][0]["content"] == ">q\nACDE\n>hit\nACDE\n"
    assert polymers[1]["msas"][0]["content"] == ">q\nFGHI\n>hit\nFGHI\n"
    # Caller-supplied MSA is never replaced!
    assert polymers[2]["msas"] == existing_msa
    # Non-proteins stay untouched.
    assert "msas" not in polymers[3]
    assert "msas" not in polymers[4]
    # Paired MSA spans all 3 distinct protein sequences.
    assert polymers[0]["paired_msas"][0]["content"].startswith(">q0\nACDE\n")
    assert polymers[1]["paired_msas"][0]["content"].startswith(">q1\nFGHI\n")
    assert polymers[2]["paired_msas"][0]["content"].startswith(">q2\nGGGG\n")

    # Verify TEXT_CODEC (.txt) for unpaired and JSON_CODEC (.json) for paired.
    assert len(list(tmp_path.rglob("*.txt"))) == 2
    assert len(list(tmp_path.rglob("*.json"))) == 1
    udf.close()


def test_msa_collector_non_standard_sequence_and_fallback_vs_setup_error() -> None:
    # Unsearchable sequence gets query-only MSA and skips paired search.
    backend = _FakeMsaBackend()
    udf = CollectorStageUDF(collectors=[MsaCollector(source=backend)])
    out = _run_udf(
        udf,
        [
            {
                "record": {
                    "input_id": "ambig",
                    "polymers": [
                        {"polymer_type": "protein", "chain_id": "A", "sequence": "ACDE"},
                        {"polymer_type": "protein", "chain_id": "B", "sequence": "ACX*"},
                    ],
                }
            }
        ],
    )
    polymers = out[0]["record"]["polymers"]
    assert polymers[1]["msas"][0]["content"] == ">query\nACX*\n"
    assert "paired_msas" not in polymers[0]
    assert backend.paired_calls == []
    udf.close()

    # Transient error with on_error="query_only" falls back cleanly.
    transient = _FakeMsaBackend(unpaired_error=HttpError("down", 503))
    udf_q = CollectorStageUDF(collectors=[MsaCollector(source=transient, on_error="query_only")])
    out_q = _run_udf(
        udf_q,
        [
            {
                "record": {
                    "input_id": "t1",
                    "polymers": [{"polymer_type": "protein", "chain_id": "A", "sequence": "ACDE"}],
                }
            }
        ],
    )
    assert out_q[0][INFERENCE_ERROR_COLUMN]["error_msg"] is None
    assert out_q[0]["record"]["polymers"][0]["msas"][0]["content"] == ">query\nACDE\n"
    udf_q.close()

    # Setup/auth error ALWAYS fails even when on_error="query_only"!
    for setup_exc in (HttpError("unauthorized", 401), ConfigurationError("missing NGC_API_KEY")):
        bad = _FakeMsaBackend(unpaired_error=setup_exc)
        udf_s = CollectorStageUDF(collectors=[MsaCollector(source=bad, on_error="query_only")])
        out_s = _run_udf(
            udf_s,
            [
                {
                    "record": {
                        "input_id": "s1",
                        "polymers": [{"polymer_type": "protein", "chain_id": "A", "sequence": "ACDE"}],
                    }
                }
            ],
        )
        assert out_s[0][INFERENCE_ERROR_COLUMN]["error_msg"] is not None
        udf_s.close()


def test_msa_collector_rejects_mismatched_a3m_and_ignores_non_folding_records(tmp_path: Path) -> None:
    backend = _FakeMsaBackend()
    backend.bad_a3m = ">q\nWRONG\n"
    udf = CollectorStageUDF(collectors=[MsaCollector(source=backend)], cache_dir=tmp_path)
    out = _run_udf(
        udf,
        [
            {
                "record": {
                    "input_id": "bad",
                    "polymers": [{"polymer_type": "protein", "chain_id": "A", "sequence": "ACDE"}],
                }
            },
            {"record": {"input_id": "design_req", "length": 100}},
        ],
    )
    assert "does not start with the searched sequence" in out[0][INFERENCE_ERROR_COLUMN]["error_msg"]
    # Bad reply is NEVER cached.
    assert not list(tmp_path.rglob("*.txt"))
    # Record without polymers passes through cleanly.
    assert out[1][INFERENCE_ERROR_COLUMN]["error_msg"] is None
    assert out[1]["record"] == {"input_id": "design_req", "length": 100}
    udf.close()


# ---------------------------------------------------------------------------
# TemplateCollector behavior
# ---------------------------------------------------------------------------


def test_template_collector_filters_by_date_chain_id_and_skips_gone_hits() -> None:
    hits = [
        TemplateHit("9mis", "A", 0.9, 1e-10),  # 404 -> skipped
        TemplateHit("1new", "A", 0.9, 1e-10),  # released after cutoff -> skipped
        TemplateHit("1lig", "Z", 0.9, 1e-10),  # non-polymer chain -> skipped
        TemplateHit("1ok1", "A", 0.9, 1e-10),  # auth == label -> chain_id="A"
        TemplateHit("1ok2", "X", 0.8, 1e-8),  # auth="X" != label="B" -> chain_id=None
        TemplateHit("1ok3", "A", 0.7, 1e-6),  # beyond max_templates=2 -> not downloaded!
    ]
    source = _FakeStructureSource(
        {
            "1new": _mmcif("1NEW", "2025-05-01"),
            "1lig": _mmcif("1LIG", "2020-01-01", auth_chain="Z", label_chain="Z", group="HETATM"),
            "1ok1": _mmcif("1OK1", "2020-01-01", auth_chain="A", label_chain="A"),
            "1ok2": _mmcif("1OK2", "2020-02-01", auth_chain="X", label_chain="B"),
            "1ok3": _mmcif("1OK3", "2020-03-01", auth_chain="A", label_chain="A"),
        }
    )
    collector = TemplateCollector(
        source=_FakeTemplateBackend(hits),
        structures=source,
        max_templates=2,
        max_template_date=datetime.date(2022, 1, 1),
    )
    udf = CollectorStageUDF(collectors=[collector])
    out = _run_udf(
        udf,
        [
            {
                "record": {
                    "input_id": "t1",
                    "polymers": [{"polymer_type": "protein", "chain_id": "A", "sequence": "ACDE"}],
                }
            }
        ],
    )
    templates = out[0]["record"]["polymers"][0]["templates"]
    assert len(templates) == 2
    assert templates[0]["chain_id"] == "A"
    assert templates[1]["chain_id"] is None
    assert "1ok3" not in source.calls
    assert template_chain_id(_mmcif("1OK1", "2020-01-01", auth_chain="A", label_chain="A"), "A") == "A"
    assert template_chain_id(_mmcif("1OK2", "2020-01-01", auth_chain="X", label_chain="B"), "X") is None
    udf.close()


def test_template_collector_fails_on_transient_download_error_and_respects_on_error(tmp_path: Path) -> None:
    hits = [TemplateHit("1err", "A", 0.9, 1e-10), TemplateHit("1ok1", "A", 0.8, 1e-8)]
    source = _FakeStructureSource(
        {
            "1err": HttpError("RCSB overloaded", 503),
            "1ok1": _mmcif("1OK1", "2020-01-01"),
        }
    )
    udf = CollectorStageUDF(
        collectors=[TemplateCollector(source=_FakeTemplateBackend(hits), structures=source, on_error="skip")],
        cache_dir=tmp_path,
    )
    out = _run_udf(
        udf,
        [
            {
                "record": {
                    "input_id": "t1",
                    "polymers": [{"polymer_type": "protein", "chain_id": "A", "sequence": "ACDE"}],
                }
            }
        ],
    )
    # on_error="skip" continues without templates AND does NOT cache degraded result!
    assert out[0][INFERENCE_ERROR_COLUMN]["error_msg"] is None
    assert "templates" not in out[0]["record"]["polymers"][0]
    assert not list(tmp_path.rglob("*.json"))
    udf.close()


# ---------------------------------------------------------------------------
# End-to-end Decision D: MsaCollector + TemplateCollector share 1 ColabFold ticket!
# ---------------------------------------------------------------------------


def _tar_gz(members: Mapping[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class _FakeHttpResponse:
    def __init__(self, body: bytes) -> None:
        self._buf = io.BytesIO(body)
        self.status = 200
        self.headers = email.message.Message()

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def close(self) -> None:
        pass

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        pass


def test_msa_and_templates_share_single_colabfold_ticket_via_collector_context() -> None:
    tickets: list[str] = []
    tar_bytes = _tar_gz(
        {
            "uniref.a3m": b">101\nACDE\n>h1\nACDF\n\x00",
            "bfd.mgnify30.metaeuk30.smag30.a3m": b">101\nACDE\n>e1\nACDG\n\x00",
            "pdb70.m8": b"101\t1ok1_A\t0.9\t100\t0\t0\t1\t100\t1\t100\t1e-10\t200\n",
        }
    )

    def fake_open(req: urllib.request.Request, timeout: float) -> _FakeHttpResponse:
        del timeout
        if req.full_url.endswith("/ticket/msa"):
            tickets.append("msa")
            return _FakeHttpResponse(json.dumps({"id": "t-shared", "status": "PENDING"}).encode())
        if req.full_url.endswith("/ticket/t-shared"):
            return _FakeHttpResponse(json.dumps({"status": "COMPLETE"}).encode())
        if req.full_url.endswith("/result/download/t-shared"):
            return _FakeHttpResponse(tar_bytes)
        raise AssertionError(f"unexpected URL {req.full_url}")

    class _LocalCfMsaSpec(MsaSourceSpecBase):
        kind: Literal["_local_cf_msa"] = "_local_cf_msa"

        def build(self, context: CollectorContext | None = None) -> ColabFoldClient:
            return ColabFoldClient(
                ColabFoldConfig(url="https://cf.local"),
                urlopen=fake_open,
                archive_store=context.shared if context else None,
            )

    class _LocalCfTplSpec(TemplateSourceSpecBase):
        kind: Literal["_local_cf_tpl"] = "_local_cf_tpl"

        def build(self, context: CollectorContext | None = None) -> ColabFoldClient:
            return ColabFoldClient(
                ColabFoldConfig(url="https://cf.local"),
                urlopen=fake_open,
                archive_store=context.shared if context else None,
            )

    structures = _FakeStructureSource({"1ok1": _mmcif("1OK1", "2020-01-01")})
    udf = CollectorStageUDF(
        collectors=[
            MsaCollector(source_spec=_LocalCfMsaSpec()),
            TemplateCollector(source_spec=_LocalCfTplSpec(), structures=structures, max_templates=1),
        ]
    )
    out = _run_udf(
        udf,
        [
            {
                "record": {
                    "input_id": "shared1",
                    "polymers": [{"polymer_type": "protein", "chain_id": "A", "sequence": "ACDE"}],
                }
            }
        ],
    )
    polymer = out[0]["record"]["polymers"][0]
    assert polymer["msas"][0]["content"] == ">101\nACDE\n>h1\nACDF\n>e1\nACDG\n"
    assert len(polymer["templates"]) == 1
    assert polymer["templates"][0]["chain_id"] == "A"
    # Key invariant: ONE /ticket/msa call served BOTH MsaCollector and TemplateCollector!
    assert tickets == ["msa"]
    udf.close()


def test_template_collector_does_not_swallow_missing_biotite_import_error(monkeypatch: Any) -> None:
    """Missing optional ``biotite`` dependency must fail the row even under ``on_error='skip'``."""
    from bionemo_ir.experimental.workflows.collectors import templates as templates_mod

    def _missing_biotite(_mmcif: str) -> Any:
        raise ModuleNotFoundError("No module named 'biotite'")

    monkeypatch.setattr(templates_mod, "inspect_mmcif_metadata", _missing_biotite)
    search = _FakeTemplateBackend([TemplateHit("1ok1", "A", 0.9, 1e-10)])
    structures = _FakeStructureSource({"1ok1": _mmcif("1OK1", "2020-01-01")})
    collector = TemplateCollector(source=search, structures=structures, max_templates=1, on_error="skip")
    udf = CollectorStageUDF(collectors=[collector])
    out = _run_udf(
        udf,
        [
            {
                "record": {
                    "input_id": "t_missing_dep",
                    "polymers": [{"polymer_type": "protein", "chain_id": "A", "sequence": "ACDE"}],
                }
            }
        ],
    )
    assert "No module named 'biotite'" in out[0][INFERENCE_ERROR_COLUMN]["error_msg"]
    udf.close()


def test_template_collector_parses_multichain_mmcif_once_and_negative_caches_404(monkeypatch: Any) -> None:
    """Multi-chain hits to one PDB parse mmCIF once, and 404/410 PDBs are not re-fetched across rows."""
    from bionemo_ir.experimental.workflows.collectors import templates as templates_mod

    multichain_cif = (
        "data_1MUL\n"
        "loop_\n"
        "_pdbx_audit_revision_history.revision_date\n"
        "2020-01-01\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.type_symbol\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_alt_id\n"
        "_atom_site.label_comp_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_entity_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.pdbx_PDB_ins_code\n"
        "_atom_site.Cartn_x\n"
        "_atom_site.Cartn_y\n"
        "_atom_site.Cartn_z\n"
        "_atom_site.occupancy\n"
        "_atom_site.B_iso_or_equiv\n"
        "_atom_site.auth_seq_id\n"
        "_atom_site.auth_comp_id\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_atom_id\n"
        "_atom_site.pdbx_PDB_model_num\n"
        "ATOM 1 N N . ALA A 1 1 ? 0.0 0.0 0.0 1.0 10.0 1 ALA A N 1\n"
        "ATOM 2 N N . ALA B 2 1 ? 1.0 0.0 0.0 1.0 10.0 1 ALA X N 1\n"
    )
    parse_calls = 0
    orig_inspect = templates_mod.inspect_mmcif_metadata

    def _counting_inspect(mmcif: str) -> Any:
        nonlocal parse_calls
        parse_calls += 1
        return orig_inspect(mmcif)

    monkeypatch.setattr(templates_mod, "inspect_mmcif_metadata", _counting_inspect)

    class _PerSeqSearch(TemplateSearchBackend):
        name = "fake_per_seq"

        def search_templates(self, sequence: str) -> list[TemplateHit]:
            chain = "A" if sequence == "ACDE" else "X"
            return [TemplateHit("9MIS", "A", 0.95, 1e-12), TemplateHit("1mul", chain, 0.9, 1e-10)]

        def identity(self) -> Mapping[str, object]:
            return {"kind": "fake_per_seq"}

    sources = _FakeStructureSource({"1mul": multichain_cif})
    collector = TemplateCollector(
        source=_PerSeqSearch(),
        structures=sources,
        max_templates=1,
        max_template_date=datetime.date(2022, 1, 1),
    )
    udf = CollectorStageUDF(collectors=[collector])
    out = _run_udf(
        udf,
        [
            {
                "record": {
                    "input_id": "r1",
                    "polymers": [{"polymer_type": "protein", "chain_id": "A", "sequence": "ACDE"}],
                }
            },
            {
                "record": {
                    "input_id": "r2",
                    "polymers": [{"polymer_type": "protein", "chain_id": "A", "sequence": "FGHI"}],
                }
            },
        ],
    )
    assert out[0]["record"]["polymers"][0]["templates"][0]["chain_id"] == "A"
    assert out[1]["record"]["polymers"][0]["templates"][0]["chain_id"] is None
    assert parse_calls == 1
    assert sources.calls.count("1mul") == 1
    assert sources.calls.count("9MIS") == 1
    udf.close()


def test_colabfold_m8_survives_large_a3m_eviction_in_shared_store() -> None:
    """Large A3M archives evicting from SharedStore must not evict pdb70.m8 in its dedicated sub-store."""
    from bionemo_ir.experimental.workflows.collectors.contracts import SharedStore

    store = SharedStore(max_entries=16, max_bytes=200)
    tickets: list[str] = []

    def fake_open(req: Any, timeout: float = 0) -> _FakeHttpResponse:
        del timeout
        url = req.full_url
        if url.endswith("/ticket/msa"):
            body = req.data.decode()
            seq = urllib.parse.parse_qs(body)["q"][0].splitlines()[1]
            tickets.append(seq)
            return _FakeHttpResponse(json.dumps({"id": f"t_{seq}", "status": "COMPLETE"}).encode())
        if "/ticket/t_" in url:
            return _FakeHttpResponse(json.dumps({"status": "COMPLETE"}).encode())
        if "/result/download/t_" in url:
            seq = url.rsplit("/result/download/t_", 1)[1]
            tar_bytes = _tar_gz(
                {
                    "uniref.a3m": (f">101\n{seq}\n" + (">h\n" + seq + "\n") * 25).encode(),
                    "pdb70.m8": b"101\t1ok1_A\t0.9\t4\t0\t0\t1\t4\t1\t4\t1e-10\t50\n",
                }
            )
            return _FakeHttpResponse(tar_bytes)
        raise AssertionError(f"unexpected URL {url}")

    cfg = ColabFoldConfig(url="https://cf.local", use_env=False)
    msa_client = ColabFoldClient(cfg, urlopen=fake_open, archive_store=store)
    tpl_client = ColabFoldClient(cfg, urlopen=fake_open, archive_store=store)

    seqs = ["ACDE", "FGHI", "KLMN", "PQRS"]
    for seq in seqs:
        assert msa_client.unpaired(seq).startswith(f">101\n{seq}\n")
    # Main archive store evicted earlier sequences due to small max_bytes=200,
    # yet every pdb70.m8 survives in the dedicated sub-store without re-submitting tickets.
    for seq in seqs:
        hits = tpl_client.search_templates(seq)
        assert [h.pdb_id for h in hits] == ["1ok1"]
    assert tickets == seqs


def test_template_collector_wave_fetch_runs_concurrently_preserves_order_and_respects_limit() -> None:
    """Wave fetching downloads up to max_templates concurrently, keeps hit order, and never fetches extra hits."""
    import threading

    barrier = threading.Barrier(4, timeout=5.0)
    calls: list[str] = []
    calls_lock = threading.Lock()
    cifs = {
        "1ok1": _mmcif("1OK1", "2020-01-01", auth_chain="A", label_chain="A"),
        "1ok2": _mmcif("1OK2", "2020-01-02", auth_chain="X", label_chain="B"),
        "1ok3": _mmcif("1OK3", "2020-01-03", auth_chain="A", label_chain="A"),
        "1ok4": _mmcif("1OK4", "2020-01-04", auth_chain="A", label_chain="A"),
        "1ok5": _mmcif("1OK5", "2020-01-05", auth_chain="A", label_chain="A"),
    }

    class _BarrierSource(StructureSource):
        def __init__(self) -> None:
            super().__init__(StructureSourceConfig(url="https://barrier.local/{pdb_id}.cif"))

        def mmcif(self, pdb_id: str) -> str:
            with calls_lock:
                calls.append(pdb_id.lower())
            # All 4 wave hits must reach the barrier concurrently; serial execution would deadlock/timeout.
            barrier.wait()
            return cifs[pdb_id.lower()]

    hits = [
        TemplateHit("1ok1", "A", 0.9, 1e-10),
        TemplateHit("1ok2", "X", 0.85, 1e-9),
        TemplateHit("1ok3", "A", 0.8, 1e-8),
        TemplateHit("1ok4", "A", 0.75, 1e-7),
        TemplateHit("1ok5", "A", 0.7, 1e-6),
    ]
    with TemplateCollector(source=_FakeTemplateBackend(hits), structures=_BarrierSource(), max_templates=4) as c:
        out = c.fetch(CollectJob(TEMPLATES, "ACDE"))

    assert [t["pdb_id"] for t in out] == ["1ok1", "1ok2", "1ok3", "1ok4"]
    assert [t["chain_id"] for t in out] == ["A", None, "A", "A"]
    assert "1ok5" not in calls

    # Transient error in wave propagates the first hit-order error cleanly.
    err_source = _FakeStructureSource(
        {
            "1ok1": cifs["1ok1"],
            "1err": HttpError("RCSB busy", 503),
            "1ok3": HttpError("later error", 502),
        }
    )
    err_hits = [
        TemplateHit("1ok1", "A", 0.9, 1e-10),
        TemplateHit("1err", "A", 0.8, 1e-8),
        TemplateHit("1ok3", "A", 0.7, 1e-6),
    ]
    with TemplateCollector(source=_FakeTemplateBackend(err_hits), structures=err_source, max_templates=3) as c:
        with pytest.raises(HttpError, match="RCSB busy"):
            c.fetch(CollectJob(TEMPLATES, "ACDE"))


def test_collectors_normalize_lowercase_protein_sequences_and_keep_non_searchable_fallback() -> None:
    """Lowercase ASCII protein sequences schedule MSA/template lookups while non-standard residues fall back."""
    msa_backend = _FakeMsaBackend()
    tpl_hits = [TemplateHit("1ok1", "A", 0.9, 1e-10)]
    tpl_backend = _FakeTemplateBackend(tpl_hits)
    sources = _FakeStructureSource({"1ok1": _mmcif("1OK1", "2020-01-01")})

    udf = CollectorStageUDF(
        collectors=[
            MsaCollector(source=msa_backend, paired=True),
            TemplateCollector(source=tpl_backend, structures=sources, max_templates=1),
        ]
    )
    out = _run_udf(
        udf,
        [
            {
                "record": {
                    "input_id": "lower_hetero",
                    "polymers": [
                        {"polymer_type": "protein", "chain_id": "A", "sequence": "acde"},
                        {"polymer_type": "protein", "chain_id": "B", "sequence": "FgHi"},
                    ],
                }
            },
            {
                "record": {
                    "input_id": "upper_dedup",
                    "polymers": [
                        {"polymer_type": "protein", "chain_id": "A", "sequence": "ACDE"},
                    ],
                }
            },
            {
                "record": {
                    "input_id": "lower_non_standard",
                    "polymers": [
                        {"polymer_type": "protein", "chain_id": "A", "sequence": "acdx"},
                        {"polymer_type": "protein", "chain_id": "B", "sequence": "acß"},
                    ],
                }
            },
        ],
    )

    # Lowercase chains scheduled remote uppercase searches and deduplicated with uppercase ACDE.
    assert sorted(msa_backend.unpaired_calls) == ["ACDE", "FGHI"]
    assert msa_backend.paired_calls == [("ACDE", "FGHI")]
    assert sorted(tpl_backend.calls) == ["ACDE", "FGHI"]

    hetero_polymers = out[0]["record"]["polymers"]
    assert hetero_polymers[0]["msas"][0]["content"] == ">q\nACDE\n>hit\nACDE\n"
    assert hetero_polymers[1]["msas"][0]["content"] == ">q\nFGHI\n>hit\nFGHI\n"
    assert hetero_polymers[0]["paired_msas"][0]["content"] == ">q0\nACDE\n>p0\nACDE\n"
    assert hetero_polymers[1]["paired_msas"][0]["content"] == ">q1\nFGHI\n>p1\nFGHI\n"
    assert len(hetero_polymers[0]["templates"]) == 1
    assert len(hetero_polymers[1]["templates"]) == 1

    # Non-searchable sequences (including Unicode sharp-s, which must not fold to SS) fall back safely.
    non_std = out[2]["record"]["polymers"]
    assert non_std[0]["msas"][0]["content"] == ">query\nACDX\n"
    assert "templates" not in non_std[0]
    assert non_std[1]["msas"][0]["content"] == ">query\nACß\n"
    assert "templates" not in non_std[1]
    assert "paired_msas" not in non_std[0]
    udf.close()
