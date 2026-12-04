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

"""MSA client for the MSA Search NIM (ColabFold MMseqs2 search behind NVCF).

Speaks to the hosted endpoint on ``health.api.nvidia.com`` and to a self-hosted
NIM. Returns A3M text that the BioIR parser reads unchanged.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from .transport import (
    DEFAULT_MAX_RESPONSE_BYTES,
    Clock,
    ConfigurationError,
    HttpTransport,
    MsaBackend,
    Sleep,
    UrlOpen,
    check_searchable,
    clean_a3m,
    join_a3ms,
    query_of,
)

HOSTED_MSA_NIM_URL = "https://health.api.nvidia.com/v1/biology/colabfold/msa-search"
HOSTED_STATUS_URL = "https://health.api.nvidia.com/v1/status/{reqid}"


class MsaNimConfig(BaseModel):
    """Connection and search settings for the MSA Search NIM."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str = Field(
        default=HOSTED_MSA_NIM_URL,
        description="Base URL of the search service. Posts to `<url>/predict` and `<url>/paired/predict`. "
        "Point it at a self-hosted NIM to lift the hosted depth limits.",
    )
    status_url: str = Field(
        default=HOSTED_STATUS_URL,
        description="NVCF status URL with `{reqid}`, polled when the service answers 202.",
    )
    api_key_env: str | None = Field(
        default="NGC_API_KEY",
        description="Environment variable holding the bearer token. Read at request time so the key never enters "
        "a pickled stage or cache key. None sends no Authorization header.",
    )
    databases: tuple[str, ...] = Field(
        default=("Uniref30_2302",),
        description="Databases to search, in order. Part of the cache key. With several, each database's hits are "
        "merged into one A3M holding the query once.",
    )
    e_value: float = Field(default=0.0001, gt=0, description="E-value cutoff of the search.")
    iterations: PositiveInt = Field(default=1, description="Search iterations for unpaired MSAs.")
    max_msa_sequences: PositiveInt | None = Field(
        default=None,
        description="Row limit sent to the service, counting the query. None sends no limit. "
        "The hosted endpoint returns at most 101 unpaired rows and rejects a paired limit above 500.",
    )
    pairing_strategy: str = Field(default="greedy", description="Pairing strategy for paired MSAs.")
    max_response_bytes: PositiveInt = Field(
        default=DEFAULT_MAX_RESPONSE_BYTES,
        description="Most bytes of one HTTP response. A larger body fails the search.",
    )
    timeout_s: PositiveInt = Field(
        default=900,
        description="Seconds one search may take in all: requests, retry waits, and polling.",
    )
    retries: PositiveInt = Field(default=6, description="Attempts for a request answered 429 or 5xx.")
    poll_interval_s: float = Field(default=5.0, gt=0, description="Seconds between status polls.")


_LEADING_FASTA_RE = re.compile(r"\s*>")


def _find_alignments(node: object) -> list[str]:
    found: list[str] = []

    def walk(n: object) -> None:
        if isinstance(n, str):
            if n.startswith(">") or (bool(n) and n[0].isspace() and _LEADING_FASTA_RE.match(n) is not None):
                found.append(n)
        elif isinstance(n, Mapping):
            for key, value in n.items():
                if key == "alignment" and isinstance(value, str):
                    found.append(value)
                else:
                    walk(value)
        elif isinstance(n, list):
            for value in n:
                walk(value)

    walk(node)
    return found if len(found) <= 1 else list(dict.fromkeys(found))


def single_alignment(node: object) -> str:
    """Return the one A3M inside a response node.

    The nesting of ``alignments`` has moved between NIM versions, so the node is
    searched rather than indexed. Finding zero or several alignments raises so a
    shape change cannot pick the wrong database silently.

    Raises:
        ValueError: If the node does not hold exactly one alignment.
    """
    alignments = _find_alignments(node)
    if len(alignments) != 1:
        raise ValueError(f"expected 1 alignment in the MSA search response, found {len(alignments)}")
    return clean_a3m(alignments[0])


def database_alignments(node: object, databases: Sequence[str]) -> list[str]:
    """Return the A3M of each database in a response node, ignoring any server-merged entry.

    Raises:
        ValueError: If the node does not hold one alignment per requested database.
    """
    names = list(dict.fromkeys(databases))
    if len(names) == 1:
        return [single_alignment(node)]
    if not isinstance(node, Mapping) or not all(name in node for name in names):
        raise ValueError(f"the MSA search response holds no alignment for each of the databases {names}")
    return [single_alignment(node[name]) for name in names]


class MsaNimClient(MsaBackend):
    """Blocking client for the MSA Search NIM.

    Args:
        config: Connection and search settings.
        urlopen: Replacement for ``urllib.request.urlopen``, for tests.
        sleep: Replacement for ``time.sleep``, for tests.
        clock: Replacement for ``time.monotonic``, for tests.
    """

    name = "msa_nim"

    def __init__(
        self,
        config: MsaNimConfig | None = None,
        urlopen: UrlOpen | None = None,
        sleep: Sleep | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.config = config or MsaNimConfig()
        self._http = HttpTransport(
            "MSA Search NIM", self.config.retries, urlopen, sleep, clock, self.config.max_response_bytes
        )

    def identity(self) -> dict[str, object]:
        c = self.config
        return {
            "url": c.url,
            "databases": list(c.databases),
            "e_value": c.e_value,
            "iterations": c.iterations,
            "max_msa_sequences": c.max_msa_sequences,
            "pairing_strategy": c.pairing_strategy,
        }

    def _auth(self) -> dict[str, str]:
        env = self.config.api_key_env
        if env is None:
            return {}
        key = os.environ.get(env)
        if not key:
            raise ConfigurationError(f"MSA Search NIM needs an API key in ${env}")
        return {"Authorization": f"Bearer {key}"}

    def _post(self, path: str, payload: dict[str, object], deadline: float) -> dict[str, object]:
        headers = {"Content-Type": "application/json", "Accept": "application/json", **self._auth()}
        response = self._http.send(
            self.config.url.rstrip("/") + path,
            timeout_s=self.config.timeout_s,
            deadline=deadline,
            data=json.dumps(payload).encode(),
            headers=headers,
            method="POST",
        )
        if response.status == 202:
            reqid = response.headers.get("nvcf-reqid")
            if not reqid:
                raise RuntimeError(f"MSA Search NIM {path} answered 202 without nvcf-reqid")
            return self._poll(reqid, deadline)
        return response.json()

    def _poll(self, reqid: str, deadline: float) -> dict[str, object]:
        url = self.config.status_url.format(reqid=reqid)
        while True:
            response = self._http.send(url, timeout_s=120, deadline=deadline, headers=self._auth())
            if response.status == 200:
                return response.json()
            self._http.pause(self.config.poll_interval_s, deadline, f"request {reqid}")

    def _base_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "databases": list(self.config.databases),
            "e_value": self.config.e_value,
        }
        if self.config.max_msa_sequences is not None:
            payload["max_msa_sequences"] = self.config.max_msa_sequences
        return payload

    def unpaired(self, sequence: str) -> str:
        """Search one protein chain and return its unpaired A3M.

        Raises:
            ValueError: If the sequence holds a residue MMseqs2 rejects.
        """
        check_searchable([sequence])
        deadline = self._http.deadline(self.config.timeout_s)
        payload: dict[str, object] = {
            **self._base_payload(),
            "sequence": sequence,
            "iterations": self.config.iterations,
            "output_alignment_formats": ["a3m"],
        }
        response = self._post("/predict", payload, deadline)
        return join_a3ms(
            database_alignments(response.get("alignments", response), self.config.databases), check_query=True
        )

    def paired(self, sequences: Sequence[str]) -> list[str]:
        """Search several protein chains together and return one paired A3M per input.

        Raises:
            ValueError: If a sequence holds a residue MMseqs2 rejects.
            RuntimeError: If the response does not carry one block per input.
        """
        check_searchable(sequences)
        deadline = self._http.deadline(self.config.timeout_s)
        payload: dict[str, object] = {
            **self._base_payload(),
            "sequences": list(sequences),
            "pairing_strategy": self.config.pairing_strategy,
        }
        response = self._post("/paired/predict", payload, deadline)
        blocks = response.get("alignments_by_chain")
        if not isinstance(blocks, Mapping) or len(blocks) != len(sequences):
            count = len(blocks) if isinstance(blocks, Mapping) else 0
            raise RuntimeError(f"paired MSA response carries {count} chain block(s), expected {len(sequences)}")
        chains = [database_alignments(block, self.config.databases) for block in blocks.values()]
        # Row i of every chain comes from one organism, in each database. Counts that differ cannot be paired safely.
        if chains and len({tuple(part.count("\n>") for part in parts) for parts in chains}) != 1:
            raise RuntimeError("paired MSA response holds different hit counts per chain in the databases")
        by_query: dict[str, list[str]] = {}
        for parts in chains:
            a3m = join_a3ms(parts, check_query=True)
            by_query.setdefault(query_of(a3m), []).append(a3m)
        out = []
        for i, sequence in enumerate(sequences):
            matches = by_query.get(sequence)
            if not matches:
                raise RuntimeError(f"paired MSA response has no block whose query is input {i}")
            out.append(matches.pop(0))
        return out


__all__ = [
    "HOSTED_MSA_NIM_URL",
    "HOSTED_STATUS_URL",
    "MsaNimClient",
    "MsaNimConfig",
    "database_alignments",
    "single_alignment",
]
