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
"""A structure oracle backed by a BioIR folding workflow.

:class:`WorkflowOracle` implements the ``OracleProvider`` contract over a :class:`Workflow`, so a
search or evaluation loop, in BioIR or in another code base, can refold its candidates with any
registered folding model. The workflow is built once and called many times. Inside BioIR, an
``OracleScorer`` over this provider scores a program's candidates.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from bionemo_ir.data.resolvers import (
    resolved_structure_to_complex_input_request,
    resolved_structure_to_input_request,
)
from bionemo_ir.data.schemas import (
    InputRequest,
    OracleRequest,
    OracleResponse,
    OracleStatus,
)
from bionemo_ir.experimental.workflows import CandidateSet
from bionemo_ir.experimental.workflows.config import WorkflowConfig
from bionemo_ir.experimental.workflows.providers import OracleProvider
from bionemo_ir.experimental.workflows.tasks.folding.adapter import FoldingEngineSpec
from bionemo_ir.experimental.workflows.workflow import Workflow, build_workflow
from bionemo_ir.hubs.support_matrix import FoldingSupportMatrix as SupMat


def _from_supplied_input_request(request: OracleRequest) -> InputRequest | None:
    if request.input_request is None:
        return None
    polymers = request.input_request.get("polymers")
    if not polymers:
        raise ValueError("input_request must contain at least one polymer")
    return InputRequest(
        input_id=request.request_id,
        polymers=polymers,
        constraints=request.input_request.get("constraints"),
        distance_constraint=request.input_request.get("distance_constraint"),
    )


def protein_request(request: OracleRequest, query_msa: bool = True) -> InputRequest:
    """Build a pipeline request for ``request``: its ``input_request``, or one protein chain per source chain.

    Without an ``input_request`` the chains come from the resolved structure, split by its chain
    indices and named ``A``, ``B`` and so on in order of first appearance. A design has no alignment,
    so each chain gets a query-only MSA, which the models that require an MSA accept.

    Note:
        When ``request.input_request`` comes from an untrusted source and references ``path``-backed
        ``MSARecord`` or ``Template`` entries, configure ``stages.parser.input_root`` on the backing
        workflow so disk reads are confined.

    Args:
        request: The oracle request.
        query_msa: Attach a query-only MSA to each chain built from the structure.

    Returns:
        A pipeline request; its ``input_id`` is the oracle request id.

    Raises:
        ValueError: No polymers or residues, a residue is not protein, or lacks a one-letter code.
    """
    supplied = _from_supplied_input_request(request)
    if supplied is not None:
        return supplied
    return resolved_structure_to_input_request(request.request_id, request.structure, query_msa=query_msa)


def complex_request(request: OracleRequest, query_msa: bool = True) -> InputRequest:
    """Build a multi-entity pipeline request supporting protein, RNA, DNA, and CCD ligand chains.

    Use this as ``to_input=complex_request`` on :class:`WorkflowOracle` when refolding multi-entity
    designs (for example protein + small-molecule ligand binders or protein + nucleic-acid complexes)
    with all-atom folding models such as OpenDDE, Boltz-2, Protenix-v2, or OpenFold3.

    Args:
        request: The oracle request.
        query_msa: Attach a query-only MSA to each protein chain built from the structure.

    Returns:
        A pipeline request; its ``input_id`` is the oracle request id.

    Raises:
        ValueError: No polymers or residues, an unsupported polymer type, or a polymer residue
            lacking a one-letter code.
    """
    supplied = _from_supplied_input_request(request)
    if supplied is not None:
        return supplied
    return resolved_structure_to_complex_input_request(request.request_id, request.structure, query_msa=query_msa)


class WorkflowOracle(OracleProvider):
    """A structure oracle that refolds each request with a BioIR folding workflow.

    A request whose input cannot be built is ``UNSUPPORTED``; a request the workflow fails on is
    ``FAILED`` with the pipeline's error. A successful response carries the numeric scores as
    metrics, the output row as ``output`` and any written files as ``artifacts`` by format. A request
    that names a ``seed`` is refolded under it, as a workflow scorer refolds a candidate.

    Args:
        workflow: A configuration to build lazily and own, or a built workflow to share. A built
            workflow must continue on error, so that every request gets a status; a configuration is
            set to continue on error.
        name: Provider name; ``bioir:<model_source>`` by default.
        to_input: Builds the pipeline request for an oracle request.

    Raises:
        ValueError: The workflow runs on Ray, or a built workflow stops on the first error.
    """

    def __init__(
        self,
        workflow: Workflow | WorkflowConfig,
        name: str | None = None,
        to_input: Callable[[OracleRequest], InputRequest] = protein_request,
    ) -> None:
        if isinstance(workflow, Workflow):
            config, self._workflow, self._owned = workflow.config, workflow, False
        else:
            # A workflow the provider owns reports every failure on the response, never by raising.
            execution = workflow.execution.model_copy(update={"should_continue_on_error": True})
            updates: dict[str, Any] = {"execution": execution}
            engine = workflow.engine
            if engine is not None and engine.model_source == SupMat.OpenDDE:
                # OpenDDE's oracle value includes scalar shape-complementarity extras; enable them
                # on owned configs unless the caller explicitly opted out with keep_extras=False.
                if isinstance(engine, FoldingEngineSpec):
                    if "keep_extras" not in engine.model_fields_set:
                        updates["engine"] = engine.model_copy(update={"keep_extras": True})
                else:
                    updates["engine"] = FoldingEngineSpec.model_validate({**engine.model_dump(), "keep_extras": True})
            config, self._workflow, self._owned = workflow.model_copy(update=updates), None, True
        config.execution.require_in_caller("an oracle")
        self._config = config
        primary = config.engine or next(iter(config.resolved_engines().values()), None)
        model_label = primary.model_source if primary is not None else config.resolved_adapter()
        self._name = name or f"bioir:{model_label}"
        self._to_input = to_input

    @property
    def name(self) -> str:
        """Provider name for diagnostics and cache keys."""
        return self._name

    def setup(self) -> None:
        """Build the workflow if this provider owns it and has not built it yet."""
        self._built()

    def teardown(self) -> None:
        """Close the workflow this provider built; a shared workflow stays open."""
        if self._owned and self._workflow is not None:
            self._workflow.close()
            self._workflow = None

    def run(self, requests: Sequence[OracleRequest]) -> list[OracleResponse]:
        """Refold every request and return one response each, in request order."""
        responses: dict[str, OracleResponse] = {}
        pending: list[InputRequest] = []
        seeds: list[int | None] = []
        for request in requests:
            try:
                built = self._to_input(request)
            except ValueError as error:
                responses[request.request_id] = OracleResponse(
                    request.request_id, OracleStatus.UNSUPPORTED, error=str(error)
                )
            else:
                polymers = built.get("polymers")
                if not polymers:
                    responses[request.request_id] = OracleResponse(
                        request.request_id,
                        OracleStatus.UNSUPPORTED,
                        error="request builder produced no polymers",
                    )
                    continue
                # The request id names the pipeline row, whatever id the builder chose.
                pending.append(
                    InputRequest(
                        input_id=request.request_id,
                        polymers=polymers,
                        constraints=built.get("constraints"),
                        distance_constraint=built.get("distance_constraint"),
                    )
                )
                seeds.append(request.seed)
        if pending:
            workflow = self._built()
            for result in workflow.run(pending, random_seeds=seeds):
                responses[result.task_id] = _response(result)
        return [responses[request.request_id] for request in requests]

    def _built(self) -> Workflow:
        if self._workflow is None:
            self._workflow = build_workflow(self._config)
        return self._workflow


def _response(result: CandidateSet) -> OracleResponse:
    """Map a workflow result to an oracle response."""
    if result.error is not None or not result.candidates:
        return OracleResponse(result.task_id, OracleStatus.FAILED, error=result.error or "no structure was kept")
    candidate = result.candidates[0]
    payload: Any = candidate.payload
    raw_paths = payload.get("output_paths") if isinstance(payload, Mapping) else None
    paths = (
        json.loads(raw_paths)
        if isinstance(raw_paths, str) and raw_paths
        else (raw_paths if isinstance(raw_paths, Mapping) else {})
    )
    artifacts = {str(fmt): str(path) for fmt, path in paths.items() if path} if isinstance(paths, Mapping) else {}
    return OracleResponse(
        result.task_id,
        OracleStatus.OK,
        metrics=dict(candidate.metrics),
        output=payload,
        artifacts=artifacts,
    )
