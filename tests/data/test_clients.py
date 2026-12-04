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

"""Unit and security tests for ``bionemo_ir.data.clients``."""

from __future__ import annotations

import datetime
import email.message
import io
import json
import tarfile
import urllib.error
import urllib.request
from typing import Any

import pytest

from bionemo_ir.data.clients import (
    ColabFoldClient,
    ColabFoldConfig,
    ConfigurationError,
    HttpError,
    HttpTransport,
    MsaNimClient,
    MsaNimConfig,
    StructureSource,
    StructureSourceConfig,
    TemplateHit,
    check_searchable,
    clean_a3m,
    database_alignments,
    drop_first_record,
    is_searchable,
    is_setup_error,
    parse_m8,
    polymer_label_chain_ids,
    query_of,
    query_only_a3m,
    release_date,
    single_alignment,
    split_blocks,
)
from bionemo_ir.data.clients.transport import BoundedReader, _SameOriginRedirects
from bionemo_ir.experimental.workflows.collectors import SharedStore


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class _FakeHttpResponse:
    def __init__(self, body: bytes, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self._buf = io.BytesIO(body)
        self.status = status
        msg = email.message.Message()
        for k, v in (headers or {}).items():
            msg[k] = v
        self.headers = msg
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _http_error(
    url: str, code: int, body: bytes = b"err", headers: dict[str, str] | None = None
) -> urllib.error.HTTPError:
    msg = email.message.Message()
    for k, v in (headers or {}).items():
        msg[k] = v
    return urllib.error.HTTPError(url, code, f"HTTP {code}", msg, io.BytesIO(body))


def _tar_gz(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


_MINIMAL_MMCIF = """\
data_1ABC
loop_
_pdbx_audit_revision_history.ordinal
_pdbx_audit_revision_history.revision_date
1 2021-06-15
2 2023-01-10
loop_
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
ATOM 1 N N . ALA A 1 1 ? 0.0 0.0 0.0 1.0 10.0 1 ALA A N 1
ATOM 2 CA CA . ALA A 1 1 ? 1.5 0.0 0.0 1.0 10.0 1 ALA A CA 1
ATOM 3 N N . GLY B 2 1 ? 5.0 0.0 0.0 1.0 10.0 1 GLY X N 1
HETATM 4 O O . HOH C 3 . ? 9.0 0.0 0.0 1.0 10.0 101 HOH Z O 1
"""


# ---------------------------------------------------------------------------
# Transport, security, and sequence helpers
# ---------------------------------------------------------------------------


def test_sequence_and_a3m_helpers() -> None:
    assert is_searchable("ACDEFGHIKLMNPQRSTVWY")
    assert not is_searchable("")
    assert not is_searchable("ACDX")
    check_searchable(["MKTVRQ"])
    with pytest.raises(ValueError, match="outside the 20 standard amino acids"):
        check_searchable(["MKT*"])

    q = query_only_a3m("ACDE")
    assert query_of(q) == "ACDE"
    assert clean_a3m(">q\nACDE\x00\n>h\nAC-E") == ">q\nACDE\n>h\nAC-E\n"
    assert drop_first_record(">q\nACDE\n>h1\nAC-E\n>h2\nA-DE\n") == ">h1\nAC-E\n>h2\nA-DE\n"
    assert drop_first_record(">q\nACDE\n") == ""


def test_http_transport_retries_transient_and_respects_retry_after() -> None:
    clock = _FakeClock()
    calls = 0

    def fake_open(req: urllib.request.Request, timeout: float) -> _FakeHttpResponse:
        nonlocal calls
        del timeout
        calls += 1
        if calls == 1:
            raise _http_error(req.full_url, 429, b"rate limited", headers={"Retry-After": "3"})
        if calls == 2:
            raise _http_error(req.full_url, 503, b"unavailable")
        return _FakeHttpResponse(b"ok", status=200)

    http = HttpTransport("Test", retries=4, urlopen=fake_open, sleep=clock.sleep, clock=clock)
    resp = http.send("https://example.org/api", timeout_s=120.0, deadline=clock.now + 120.0)
    assert resp.body == b"ok"
    assert calls == 3
    assert clock.slept[0] == 3.0


def test_http_transport_does_not_retry_setup_errors_and_classifies_them() -> None:
    clock = _FakeClock()
    calls = 0

    def fake_open(req: urllib.request.Request, timeout: float) -> _FakeHttpResponse:
        nonlocal calls
        del timeout
        calls += 1
        raise _http_error(req.full_url, 401, b"bad key")

    http = HttpTransport("Test", retries=5, urlopen=fake_open, sleep=clock.sleep, clock=clock)
    with pytest.raises(HttpError) as exc_info:
        http.send("https://example.org/api", timeout_s=30.0, deadline=clock.now + 30.0)
    assert calls == 1
    assert exc_info.value.status == 401
    assert is_setup_error(exc_info.value)
    assert is_setup_error(ConfigurationError("missing key"))
    assert not is_setup_error(HttpError("boom", 500))
    assert not is_setup_error(HttpError("busy", 429))
    assert not is_setup_error(TimeoutError("slow"))


def test_bounded_reader_enforces_byte_limit() -> None:
    reader = BoundedReader(io.BytesIO(b"abcdefgh"), 5, "Payload", lambda: None)
    assert reader.read(3) == b"abc"
    with pytest.raises(RuntimeError, match="larger than the limit of 5 bytes"):
        reader.read(4)


def test_same_origin_redirects_blocks_cross_origin_with_credentials_and_allows_without() -> None:
    handler = _SameOriginRedirects()
    req = urllib.request.Request(
        "https://api.example.com/start",
        headers={"Authorization": "Bearer secret", "X-Custom": "keep"},
    )
    same = handler.redirect_request(req, io.BytesIO(), 302, "Found", {}, "https://api.example.com/next")
    assert same is not None
    assert same.get_header("Authorization") == "Bearer secret"

    with pytest.raises(RuntimeError, match="carries credentials"):
        handler.redirect_request(req, io.BytesIO(), 302, "Found", {}, "https://cdn.other.com/blob")

    proxy_req = urllib.request.Request(
        "https://api.example.com/start",
        headers={"Proxy-Authorization": "Basic c2VjcmV0"},
    )
    same_proxy = handler.redirect_request(proxy_req, io.BytesIO(), 302, "Found", {}, "https://api.example.com/next")
    assert same_proxy is not None
    assert same_proxy.get_header("Proxy-authorization") == "Basic c2VjcmV0"

    with pytest.raises(RuntimeError, match="carries credentials"):
        handler.redirect_request(proxy_req, io.BytesIO(), 302, "Found", {}, "https://cdn.other.com/blob")

    anon = urllib.request.Request("https://api.example.com/start")
    cross = handler.redirect_request(anon, io.BytesIO(), 302, "Found", {}, "https://cdn.other.com/blob")
    assert cross is not None
    assert cross.full_url == "https://cdn.other.com/blob"


def test_http_transport_enforces_deadline() -> None:
    clock = _FakeClock()

    def fake_open(req: urllib.request.Request, timeout: float) -> _FakeHttpResponse:
        del timeout
        clock.now += 10.0
        raise _http_error(req.full_url, 503, b"still busy")

    http = HttpTransport("Test", retries=5, urlopen=fake_open, sleep=clock.sleep, clock=clock)
    with pytest.raises(RuntimeError, match="ran out of time"):
        http.send("https://example.org/api", timeout_s=5.0, deadline=5.0)


# ---------------------------------------------------------------------------
# MSA Search NIM client
# ---------------------------------------------------------------------------


def test_msa_nim_single_and_multi_database_and_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_NIM_KEY", "nvapi-secret")
    clock = _FakeClock()
    requests_seen: list[tuple[str, str | None, Any]] = []

    def fake_open(req: urllib.request.Request, timeout: float) -> _FakeHttpResponse:
        del timeout
        body = json.loads(req.data.decode()) if req.data else None
        requests_seen.append((req.full_url, req.get_header("Authorization"), body))
        if req.full_url.endswith("/predict") and not req.full_url.endswith("/paired/predict"):
            if len(requests_seen) == 1:
                return _FakeHttpResponse(b"", status=202, headers={"nvcf-reqid": "req-123"})
        if req.full_url.endswith("/status/req-123"):
            payload = {
                "alignments": {
                    "Uniref30_2302": {"a3m": {"alignment": ">q\nACDE\n>u1\nAC-E\n"}},
                    "colabfold_envdb_202108": {"a3m": {"alignment": ">q\nACDE\n>e1\nA-DE\n"}},
                }
            }
            return _FakeHttpResponse(json.dumps(payload).encode(), status=200)
        if req.full_url.endswith("/paired/predict"):
            payload = {
                "alignments_by_chain": {
                    "0": {
                        "Uniref30_2302": {"a3m": {"alignment": ">q0\nACDE\n>p0\nACDF\n"}},
                        "colabfold_envdb_202108": {"a3m": {"alignment": ">q0\nACDE\n>e0\nACDG\n"}},
                    },
                    "1": {
                        "Uniref30_2302": {"a3m": {"alignment": ">q1\nFGHI\n>p1\nFGHK\n"}},
                        "colabfold_envdb_202108": {"a3m": {"alignment": ">q1\nFGHI\n>e1\nFGHL\n"}},
                    },
                }
            }
            return _FakeHttpResponse(json.dumps(payload).encode(), status=200)
        raise AssertionError(f"unexpected URL {req.full_url}")

    cfg = MsaNimConfig(
        url="https://nim.test/msa",
        status_url="https://nim.test/status/{reqid}",
        api_key_env="TEST_NIM_KEY",
        databases=("Uniref30_2302", "colabfold_envdb_202108"),
    )
    client = MsaNimClient(cfg, urlopen=fake_open, sleep=clock.sleep, clock=clock)

    unpaired = client.unpaired("ACDE")
    assert unpaired == ">q\nACDE\n>u1\nAC-E\n>e1\nA-DE\n"
    assert requests_seen[0][1] == "Bearer nvapi-secret"
    assert requests_seen[1][0] == "https://nim.test/status/req-123"

    paired = client.paired(("ACDE", "FGHI"))
    assert paired == [
        ">q0\nACDE\n>p0\nACDF\n>e0\nACDG\n",
        ">q1\nFGHI\n>p1\nFGHK\n>e1\nFGHL\n",
    ]

    identity = client.identity()
    assert "nvapi-secret" not in json.dumps(identity)
    assert identity["databases"] == ["Uniref30_2302", "colabfold_envdb_202108"]


def test_msa_nim_missing_api_key_raises_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISSING_NIM_KEY", raising=False)
    client = MsaNimClient(MsaNimConfig(api_key_env="MISSING_NIM_KEY"), urlopen=lambda *_: _FakeHttpResponse(b"{}"))
    with pytest.raises(ConfigurationError, match="MISSING_NIM_KEY"):
        client.unpaired("ACDE")


def test_msa_nim_alignment_helpers_reject_ambiguous_nodes() -> None:
    with pytest.raises(ValueError, match="expected 1 alignment"):
        single_alignment({"a": ">1\nAA\n", "b": ">2\nBB\n"})
    with pytest.raises(ValueError, match="holds no alignment for each"):
        database_alignments({"db1": {"alignment": ">q\nAA\n"}}, ["db1", "db2"])


def test_msa_nim_paired_validates_hit_counts_for_single_and_multi_database() -> None:
    single_db_equal = {
        "alignments_by_chain": {
            "0": {"Uniref30_2302": {"a3m": {"alignment": ">q0\nACDE\n>p0\nACDF\n"}}},
            "1": {"Uniref30_2302": {"a3m": {"alignment": ">q1\nFGHI\n>p0\nFGHK\n"}}},
        }
    }
    single_ok_client = MsaNimClient(
        MsaNimConfig(url="https://nim.test/msa", api_key_env=None, databases=("Uniref30_2302",)),
        urlopen=lambda _req, timeout: _FakeHttpResponse(json.dumps(single_db_equal).encode()),
    )
    assert single_ok_client.paired(("ACDE", "FGHI")) == [">q0\nACDE\n>p0\nACDF\n", ">q1\nFGHI\n>p0\nFGHK\n"]

    single_db_mismatch = {
        "alignments_by_chain": {
            "0": {"Uniref30_2302": {"a3m": {"alignment": ">q0\nACDE\n>p0\nACDF\n>p1\nACDG\n"}}},
            "1": {"Uniref30_2302": {"a3m": {"alignment": ">q1\nFGHI\n>p0\nFGHK\n"}}},
        }
    }
    single_client = MsaNimClient(
        MsaNimConfig(url="https://nim.test/msa", api_key_env=None, databases=("Uniref30_2302",)),
        urlopen=lambda _req, timeout: _FakeHttpResponse(json.dumps(single_db_mismatch).encode()),
    )
    with pytest.raises(RuntimeError, match="different hit counts per chain"):
        single_client.paired(("ACDE", "FGHI"))

    multi_db_mismatch = {
        "alignments_by_chain": {
            "0": {
                "Uniref30_2302": {"a3m": {"alignment": ">q0\nACDE\n>u1\nACDF\n>u2\nACDG\n"}},
                "colabfold_envdb_202108": {"a3m": {"alignment": ">q0\nACDE\n>e1\nACDH\n"}},
            },
            "1": {
                "Uniref30_2302": {"a3m": {"alignment": ">q1\nFGHI\n>u1\nFGHK\n"}},
                "colabfold_envdb_202108": {"a3m": {"alignment": ">q1\nFGHI\n>e1\nFGHL\n>e2\nFGHM\n"}},
            },
        }
    }
    multi_client = MsaNimClient(
        MsaNimConfig(
            url="https://nim.test/msa",
            api_key_env=None,
            databases=("Uniref30_2302", "colabfold_envdb_202108"),
        ),
        urlopen=lambda _req, timeout: _FakeHttpResponse(json.dumps(multi_db_mismatch).encode()),
    )
    with pytest.raises(RuntimeError, match="different hit counts per chain"):
        multi_client.paired(("ACDE", "FGHI"))


# ---------------------------------------------------------------------------
# ColabFold client + Decision D shared archive cache + tar-bomb protection
# ---------------------------------------------------------------------------


def _m8_row(qid: int, target: str, ident: float, evalue: float) -> str:
    return f"{qid}\t{target}\t{ident}\t100\t0\t0\t1\t100\t1\t100\t{evalue}\t200\n"


def test_colabfold_unpaired_paired_templates_and_shared_archive() -> None:
    clock = _FakeClock()
    tickets_submitted: list[str] = []

    msa_tar = _tar_gz(
        {
            "uniref.a3m": b">101\nACDE\n>u1\nACDF\n\x00",
            "bfd.mgnify30.metaeuk30.smag30.a3m": b">101\nACDE\n>e1\nACDG\n\x00",
            "pdb70.m8": (
                _m8_row(101, "1abc_A", 0.9, 1e-10)
                + _m8_row(101, "1abc_A", 0.8, 1e-8)
                + _m8_row(101, "2def_B", 0.7, 1e-6)
            ).encode(),
        }
    )
    pair_tar = _tar_gz(
        {
            "pair.a3m": b">101\nACDE\n>p1\nACDF\n\x00>102\nFGHI\n>p2\nFGHK\n\x00",
        }
    )

    def fake_open(req: urllib.request.Request, timeout: float) -> _FakeHttpResponse:
        del timeout
        if req.full_url.endswith("/ticket/msa"):
            tickets_submitted.append("msa")
            return _FakeHttpResponse(json.dumps({"id": "t-msa", "status": "PENDING"}).encode())
        if req.full_url.endswith("/ticket/pair"):
            tickets_submitted.append("pair")
            return _FakeHttpResponse(json.dumps({"id": "t-pair", "status": "PENDING"}).encode())
        if req.full_url.endswith("/ticket/t-msa") or req.full_url.endswith("/ticket/t-pair"):
            return _FakeHttpResponse(json.dumps({"status": "COMPLETE"}).encode())
        if req.full_url.endswith("/result/download/t-msa"):
            return _FakeHttpResponse(msa_tar)
        if req.full_url.endswith("/result/download/t-pair"):
            return _FakeHttpResponse(pair_tar)
        raise AssertionError(f"unexpected URL {req.full_url}")

    shared = SharedStore()
    cfg = ColabFoldConfig(url="https://cf.test")
    msa_client = ColabFoldClient(cfg, urlopen=fake_open, sleep=clock.sleep, clock=clock, archive_store=shared)
    tpl_client = ColabFoldClient(cfg, urlopen=fake_open, sleep=clock.sleep, clock=clock, archive_store=shared)

    # First call fetches MSA AND populates shared archive with pdb70.m8.
    a3m = msa_client.unpaired("ACDE")
    assert a3m == ">101\nACDE\n>u1\nACDF\n>e1\nACDG\n"
    assert tickets_submitted == ["msa"]

    # Second call reuses the exact same archive — ZERO new /ticket/msa calls!
    hits = tpl_client.search_templates("ACDE")
    assert hits == [TemplateHit("1abc", "A", 0.9, 1e-10), TemplateHit("2def", "B", 0.7, 1e-6)]
    assert tickets_submitted == ["msa"]

    # Paired uses /ticket/pair.
    paired = msa_client.paired(("ACDE", "FGHI"))
    assert paired == [">101\nACDE\n>p1\nACDF\n", ">102\nFGHI\n>p2\nFGHK\n"]
    assert tickets_submitted == ["msa", "pair"]


def test_colabfold_unfiltered_mode_names_and_tar_guards() -> None:
    clock = _FakeClock()
    seen_bodies: list[str] = []
    evil_tar = _tar_gz({"../escape.a3m": b">101\nACDE\n"})

    def fake_open(req: urllib.request.Request, timeout: float) -> _FakeHttpResponse:
        del timeout
        if req.data:
            seen_bodies.append(req.data.decode())
        if req.full_url.endswith("/ticket/msa"):
            return _FakeHttpResponse(json.dumps({"id": "t1", "status": "PENDING"}).encode())
        if req.full_url.endswith("/ticket/t1"):
            return _FakeHttpResponse(json.dumps({"status": "COMPLETE"}).encode())
        return _FakeHttpResponse(evil_tar)

    client = ColabFoldClient(
        ColabFoldConfig(url="https://cf.test", use_env=True, use_filter=False),
        urlopen=fake_open,
        sleep=clock.sleep,
        clock=clock,
    )
    with pytest.raises(RuntimeError, match="has no uniref.a3m"):
        client.unpaired("ACDE")
    assert any("mode=env-nofilter" in body for body in seen_bodies)


def test_colabfold_tar_member_size_and_count_limits() -> None:
    clock = _FakeClock()
    big_tar = _tar_gz({"uniref.a3m": b">101\n" + b"A" * 500 + b"\n"})

    def fake_open(req: urllib.request.Request, timeout: float) -> _FakeHttpResponse:
        del timeout
        if req.full_url.endswith("/ticket/msa"):
            return _FakeHttpResponse(json.dumps({"id": "t1", "status": "PENDING"}).encode())
        if req.full_url.endswith("/ticket/t1"):
            return _FakeHttpResponse(json.dumps({"status": "COMPLETE"}).encode())
        return _FakeHttpResponse(big_tar)

    client = ColabFoldClient(
        ColabFoldConfig(url="https://cf.test", max_member_bytes=64),
        urlopen=fake_open,
        sleep=clock.sleep,
        clock=clock,
    )
    with pytest.raises(RuntimeError, match="over the limit of 64"):
        client.unpaired("ACDE")


def test_split_blocks_and_parse_m8() -> None:
    blocks = split_blocks(">101\nACDE\n\x00>102\nFGHI\n\x00")
    assert blocks == {101: ">101\nACDE\n", 102: ">102\nFGHI\n"}
    with pytest.raises(RuntimeError, match="numeric query name"):
        split_blocks(">notanumber\nACDE\n")
    m8 = _m8_row(101, "1abc_A", 0.9, 1e-10) + _m8_row(102, "9xyz_C", 0.9, 1e-9) + _m8_row(101, "2def_B", 0.5, 1e-4)
    hits = parse_m8(m8, 101)
    assert hits == [TemplateHit("1abc", "A", 0.9, 1e-10), TemplateHit("2def", "B", 0.5, 1e-4)]


# ---------------------------------------------------------------------------
# RCSB StructureSource
# ---------------------------------------------------------------------------


def test_structure_source_validates_pdb_id_and_parses_mmcif() -> None:
    seen_urls: list[str] = []

    def fake_open(req: urllib.request.Request, timeout: float) -> _FakeHttpResponse:
        del timeout
        seen_urls.append(req.full_url)
        return _FakeHttpResponse(_MINIMAL_MMCIF.encode())

    source = StructureSource(StructureSourceConfig(url="https://mirror.test/{pdb_id}.cif"), urlopen=fake_open)
    mmcif = source.mmcif("1abc")
    assert seen_urls == ["https://mirror.test/1ABC.cif"]
    assert release_date(mmcif) == datetime.date(2021, 6, 15)
    assert polymer_label_chain_ids(mmcif, "A") == {"A"}
    assert polymer_label_chain_ids(mmcif, "X") == {"B"}
    assert polymer_label_chain_ids(mmcif, "Z") == set()

    for bad_id in ("../etc/passwd", "http://evil", "12", "1ABC/../../x"):
        with pytest.raises(ValueError, match="not a PDB ID"):
            source.mmcif(bad_id)


def test_http_transport_gzip_decompression_and_bomb_limit() -> None:
    import gzip

    clock = _FakeClock()
    seen_accept: list[str | None] = []
    payload = b"data_1ABC\n" + b"ATOM 1 N N . ALA A 1 1 ? 0 0 0 1 10 1 ALA A N 1\n" * 50
    gz_payload = gzip.compress(payload)

    def fake_open(req: urllib.request.Request, timeout: float) -> _FakeHttpResponse:
        del timeout
        seen_accept.append(req.get_header("Accept-encoding"))
        if req.full_url.endswith("/gz"):
            return _FakeHttpResponse(
                gz_payload,
                status=200,
                headers={"Content-Encoding": "gzip", "Content-Length": str(len(gz_payload))},
            )
        if req.full_url.endswith("/bomb"):
            bomb = gzip.compress(b"A" * 10_000)
            return _FakeHttpResponse(
                bomb,
                status=200,
                headers={"Content-Encoding": "gzip", "Content-Length": str(len(bomb))},
            )
        return _FakeHttpResponse(b"raw", status=200)

    http = HttpTransport("Test", retries=1, urlopen=fake_open, sleep=clock.sleep, clock=clock, max_response_bytes=4096)
    resp = http.send("https://example.org/gz", timeout_s=30.0)
    assert resp.body == payload
    assert seen_accept[-1] == "gzip"

    resp_id = http.send("https://example.org/raw", timeout_s=30.0, headers={"Accept-Encoding": "identity"})
    assert resp_id.body == b"raw"
    assert seen_accept[-1] == "identity"

    with pytest.raises(RuntimeError, match="larger than the limit of 4096 bytes"):
        http.send("https://example.org/bomb", timeout_s=30.0)


def test_inspect_mmcif_metadata_fast_path_and_biotite_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from bionemo_ir.data.clients import rcsb

    quoted_and_modified_cif = (
        "data_1QUT\n"
        "#\n"
        "loop_\n"
        "_pdbx_audit_revision_history.ordinal\n"
        "_pdbx_audit_revision_history.data_content_type\n"
        "_pdbx_audit_revision_history.revision_date\n"
        "1 'Structure model' 2020-05-01\n"
        "2 'Structure model' 2022-07-15\n"
        "#\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.id\n"
        "_atom_site.label_atom_id\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.auth_asym_id\n"
        'ATOM 1 "O5\'" A 1 A\n'
        "HETATM 2 SE A 2 A\n"
        "ATOM 3 N B 1 X\n"
        "HETATM 4 O C . A\n"
        "HETATM 5 MG D ? X\n"
    )
    single_row_rev_cif = (
        "data_1SGL\n"
        "_pdbx_audit_revision_history.ordinal 1\n"
        "_pdbx_audit_revision_history.revision_date 2019-03-10\n"
        "loop_\n"
        "_atom_site.label_asym_id\n"
        "_atom_site.label_seq_id\n"
        "_atom_site.auth_asym_id\n"
        "A 1 A\n"
    )

    fallback_calls = 0
    orig_parse = rcsb.parse_mmcif_block

    def _counting_parse(mmcif: str) -> Any:
        nonlocal fallback_calls
        fallback_calls += 1
        return orig_parse(mmcif)

    monkeypatch.setattr(rcsb, "parse_mmcif_block", _counting_parse)

    for cif in (quoted_and_modified_cif, single_row_rev_cif):
        fast_date, fast_chains = rcsb.inspect_mmcif_metadata(cif)
        assert fallback_calls == 0
        block = orig_parse(cif)
        assert fast_date == rcsb.release_date_from_block(block)
        assert fast_chains == rcsb.polymer_label_chain_ids_by_author_from_block(block)

    # Non-loop single-row _atom_site triggers Biotite fallback and preserves exact parity.
    non_loop_atom_cif = (
        "data_1NON\n"
        "_pdbx_audit_revision_history.revision_date 2018-11-02\n"
        "_atom_site.label_asym_id A\n"
        "_atom_site.label_seq_id 1\n"
        "_atom_site.auth_asym_id X\n"
    )
    fb_date, fb_chains = rcsb.inspect_mmcif_metadata(non_loop_atom_cif)
    assert fallback_calls == 1
    assert fb_date == datetime.date(2018, 11, 2)
    assert fb_chains == {"X": {"A"}}
