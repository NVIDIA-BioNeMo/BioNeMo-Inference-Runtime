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
"""The folding engine: one registered model, one ``forward`` per predicted structure.

The workflow runtime drives :class:`FoldingEngine` through :meth:`FoldingEngine.execute` and the
:class:`~bionemo_ir.experimental.workflows.contracts.Engine` contract. A folding model draws its
diffusion samples, scores them with a confidence head and keeps the best one inside a single
``forward``, and its postprocessor returns the selected structure. So the plan has one step,
``prepare`` has nothing to compute, and the one segment calls :meth:`FoldingEngine.execute`. The
engine declares neither ``segmentable`` nor ``branchable``, so a program that needs them is refused
when the workflow is built.

A member's only state is its sampling seed. Under ``NULL_CONTEXT`` the request keeps its own seed,
so a single pass computes the model's standard prediction. Under any other context, a model whose
``forward`` takes a sampling seed gets one drawn from that context, which lets ``BestOfN`` draw
independent members (:meth:`FoldingEngine.capabilities_for`).
"""

from __future__ import annotations

import inspect
import math
import pickle
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from bionemo_ir.configs.base import EngineConfig
from bionemo_ir.data.columns import (
    RANDOM_SEED_COLUMN,
    SAMPLING_SEED_ARG,
    SAMPLING_SEED_COLUMN,
    STAGE_TIMING_COLUMN,
)
from bionemo_ir.data.features.template_transfer import (
    TEMPLATE_TRANSFER_COLUMN,
    transfer_template_tensor,
)
from bionemo_ir.data.schemas import FoldingOutput
from bionemo_ir.experimental.workflows.candidates import Candidate
from bionemo_ir.experimental.workflows.components import PostProcessorBase
from bionemo_ir.experimental.workflows.contracts import (
    Capabilities,
    Engine,
    InitMode,
    Plan,
    RngContext,
    Segment,
    State,
    Task,
)
from bionemo_ir.experimental.workflows.overrides import row_runtime_args
from bionemo_ir.experimental.workflows.rng import is_null_context
from bionemo_ir.experimental.workflows.stage import StatefulStageUDF
from bionemo_ir.experimental.workflows.tasks.folding.extras import scalar_extras
from bionemo_ir.logger import logger

_RECORD_ID = StatefulStageUDF.RECORD_ID_IN_BATCH_COLUMN
_IDX_IN_BATCH = StatefulStageUDF.IDX_IN_BATCH_COLUMN
_SCALAR_SCORES = ("ptm", "iptm", "max_pae")


def _is_model_column(name: str) -> bool:
    """Whether a row column is a model input rather than pipeline bookkeeping.

    The pipeline's own columns (record id, batch index, error slot, sampling seed)
    are dunder-named, the resolved request seed rides in ``random_seed``, and stage
    timings change on every call. A model that hands its feature dict to a
    CUDA-graph region would key the graph on them.
    """
    return not name.startswith("__") and name not in (STAGE_TIMING_COLUMN, RANDOM_SEED_COLUMN)


def _own_arrays(record: FoldingOutput) -> FoldingOutput:
    """Replace each array of ``record`` that views other memory by a copy, and return ``record``.

    The records of one forward then share no storage and keep no reference into the raw output, so the samples a
    program does not keep free it.
    """
    for key, value in list(record.items()):
        if isinstance(value, np.ndarray) and not value.flags.owndata:
            record[key] = value.copy()
    return record


def confidence_metrics(output: Any) -> dict[str, float]:
    """Return finite scalar confidences of a folding output: ``ptm``, ``iptm``, ``max_pae`` and ``plddt_mean``.

    pLDDT keeps the model's own scale (0 to 1 for Boltz-1 and Boltz-2, 0 to 100 for the others),
    so rank members of one model, not across models.

    Args:
        output: A folding output, such as the ``FoldingOutput`` the engine returns; anything that is
            not a mapping has no confidences.
    """
    if not isinstance(output, Mapping):
        return {}
    metrics: dict[str, float] = {}
    for key in _SCALAR_SCORES:
        val = output.get(key)
        if val is not None:
            scalar = float(val)
            if math.isfinite(scalar):
                metrics[key] = scalar
    raw_plddt = output.get("plddt")
    if raw_plddt is not None:
        arr = np.asarray(raw_plddt, dtype=np.float64)
        if arr.size > 0:
            mean = float(np.mean(arr))
            if math.isfinite(mean):
                metrics["plddt_mean"] = mean
    return metrics


@dataclass
class _FoldingState:
    """A member's sampling seed (``None`` keeps the request's) and, after ``advance``, the engine output.

    The output is one folding output, or a list of them, best first, for an engine that keeps every sample.
    """

    output: Any = None
    seed: int | None = None

    def clone(self) -> State:
        return _FoldingState(self.output, self.seed)

    def select(self, rows: Sequence[int]) -> State:
        if isinstance(self.output, list):
            return _FoldingState([self.output[row] for row in rows], self.seed)
        return _FoldingState(self.output, self.seed)

    def serialize(self) -> bytes:
        """Return bytes that identify the member: empty before it has a seed or an output, else both."""
        if self.seed is None and self.output is None:
            return b""
        return pickle.dumps((self.seed, self.output), protocol=pickle.HIGHEST_PROTOCOL)


class FoldingEngine(Engine):
    """Run a registered folding model, for the stable folding stage and for programs alike.

    Args:
        config: Model, device, accelerated and postprocessor settings. ``all_samples`` makes the engine read out every
            sample of a forward (the postprocessor's ``samples``, best first) as a candidate of its own instead of the
            best one alone, so a program can rank and keep them: ``SinglePass`` keeps all, or
            ``SinglePass(metric=..., keep=k)`` the best ``k``. ``keep_extras`` adds the finite scalar extras of the
            postprocessor's output (:func:`~bionemo_ir.experimental.workflows.tasks.folding.extras.scalar_extras`) to
            each candidate's metrics, so a program can rank on them.
        model_cls: The registered model class.
        postprocessor_cls: Turns the model output into the folding output; a pass-through when ``None``.
        runtime_args: Arguments passed to ``model.forward()``. A row that carries per-request ``runtime_args``
            (``Workflow.run(..., overrides=...)``) has them merged over these for its own forward.
    """

    _non_blocking_h2d = False

    def __init__(
        self,
        config: EngineConfig,
        model_cls: type[nn.Module],
        postprocessor_cls: type[PostProcessorBase] | None = None,
        runtime_args: dict[str, Any] | None = None,
    ) -> None:
        self.config = config
        self.model_name = config.name
        self.model_config = config.model
        self.device_config = config.device
        self._non_blocking_h2d = (
            bool(getattr(config, "non_blocking_h2d", False)) and torch.device(config.device.device).type == "cuda"
        )
        self.postprocessor_config = config.postprocessor
        self.accelerated_configs = config.accelerated
        self.model_cls = model_cls
        self.runtime_args = runtime_args or {}
        if postprocessor_cls is None:
            self.postprocessor_cls = PostProcessorBase
        else:
            self.postprocessor_cls = postprocessor_cls

        self.create_model()
        self.create_postprocessor()

    def create_model(self) -> nn.Module:
        """Create the model from the model config."""
        from bionemo_ir._torch.utils.common import model_construction_scope

        # Defer folds until the weights reach the target device.
        with model_construction_scope():
            self.model = self.model_cls(config=self.model_config, model_name=self.model_name)
            self.model.to(self.device_config.device)
        self.model.eval()

        if self.accelerated_configs is not None:
            optimized = self.model.optimize(self.accelerated_configs)
            if isinstance(optimized, tuple):
                self.model, _ = optimized
            else:
                self.model = optimized
        return self.model

    def create_postprocessor(self) -> Callable:
        """Create the post processor from the post processor config."""
        self.postprocessor = self.postprocessor_cls(self.postprocessor_config)

    def transfer_batch_to_device(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Transfer the batch to the device."""
        device_batch: dict[str, Any] = {}
        target_device = torch.device(self.device_config.device)
        is_cuda = target_device.type == "cuda"
        non_blocking = self._non_blocking_h2d
        template_slots = batch.get(TEMPLATE_TRANSFER_COLUMN, {})
        for k, v in batch.items():
            if k == TEMPLATE_TRANSFER_COLUMN:
                continue
            if (
                is_cuda
                and k in template_slots
                and (isinstance(v, np.ndarray) or (isinstance(v, torch.Tensor) and v.device.type == "cpu"))
            ):
                try:
                    device_batch[k] = transfer_template_tensor(
                        v, target_device, template_slots[k], non_blocking=non_blocking
                    )
                    continue
                except ValueError as error:
                    # The dense feature is still exact: copy it instead of failing the request.
                    logger.warning(f"Copying {k} densely: {error}")
            if k == "of2_batched_items" and isinstance(v, list):
                device_batch[k] = [self.transfer_batch_to_device(item) for item in v]
                continue
            if isinstance(v, np.ndarray):
                arr = np.asarray(v, order="C")
                if not arr.flags.writeable:
                    arr = arr.copy()
                v = torch.from_numpy(arr)
            if isinstance(v, torch.Tensor):
                pinned = non_blocking and v.device.type == "cpu" and v.is_pinned()
                v = v.to(target_device, non_blocking=pinned)
            device_batch[k] = v
        if non_blocking:
            # NumPy views of the pinned IPC buffer can outlive their Torch storage
            # wrapper. Finish all copies before the caller can recycle the host batch.
            torch.cuda.current_stream(target_device).synchronize()
        return device_batch

    @torch.inference_mode()
    def execute(self, batch: dict[str, Any]) -> FoldingOutput:
        """Execute the model with the input."""
        output, model_inference_time = self._forward(batch, self.postprocessor)
        if model_inference_time is not None:
            output["model_inference_time"] = model_inference_time
        return output

    @torch.inference_mode()
    def execute_samples(self, batch: dict[str, Any]) -> list[FoldingOutput]:
        """Execute the model with the input and return the output of every sample, best first."""
        outputs, model_inference_time = self._forward(batch, self.postprocessor.samples)
        for output in outputs:
            _own_arrays(output)
            if model_inference_time is not None:
                output["model_inference_time"] = model_inference_time
        return outputs

    def _resolve_runtime_args(self, row: Mapping[str, Any]) -> dict[str, Any]:
        runtime_args = {**self.runtime_args, **row_runtime_args(row)}
        sampling_seed = row.get(SAMPLING_SEED_COLUMN)
        if sampling_seed is not None and runtime_args.get(SAMPLING_SEED_ARG) is None:
            runtime_args[SAMPLING_SEED_ARG] = int(sampling_seed)
        return runtime_args

    def _run_model_forward(
        self,
        device_batch: dict[str, Any],
        runtime_args: Mapping[str, Any],
        *,
        batch_size: int = 1,
        log_timing: bool = False,
    ) -> tuple[Any, float | None]:
        if not self.config.profile_inference:
            return self.model(device_batch, **runtime_args), None
        from bionemo_ir._torch.graph_optimization.cuda_graph.runtime import current_graph_stream_slot

        sync_fn = torch.cuda.current_stream().synchronize if current_graph_stream_slot() > 0 else torch.cuda.synchronize
        sync_fn()
        t0 = time.perf_counter()
        output = self.model(device_batch, **runtime_args)
        sync_fn()
        elapsed = (time.perf_counter() - t0) / max(batch_size, 1)
        if log_timing:
            logger.info(f"Model inference time: {elapsed:.4f} s")
        return output, elapsed

    def _forward(self, batch: dict[str, Any], finish: Callable[[dict[str, Any], Any], Any]) -> tuple[Any, float | None]:
        """Run the model on ``batch`` and return ``finish`` of its raw output, with the forward's time when profiling."""
        model_batch = {key: value for key, value in batch.items() if _is_model_column(key)}
        device_batch = self.transfer_batch_to_device(model_batch)
        runtime_args = self._resolve_runtime_args(batch)
        output, model_inference_time = self._run_model_forward(device_batch, runtime_args, log_timing=True)
        return finish(device_batch, output), model_inference_time

    @torch.inference_mode()
    def execute_batch(
        self,
        items: Sequence[Any],
        batch_adapter: Any,
        *,
        target_tokens: int,
        target_atoms: int,
        target_msa: int | None = None,
    ) -> list[Any]:
        """Run one VRAM-admitted batch of ``len(items)`` compatible requests and return per-item outputs.

        When ``len(items) == 1`` and no bucket padding is requested, delegates directly to
        :meth:`execute_samples` / :meth:`execute` so single-request semantics stay identical.
        """
        if not items:
            return []
        shape = {"target_tokens": target_tokens, "target_atoms": target_atoms}
        if target_msa is not None:
            shape["target_msa"] = target_msa
        if len(items) == 1 and target_tokens == items[0].num_tokens and target_atoms == items[0].num_atoms:
            row = dict(items[0].row)
            if target_msa is not None and target_msa > items[0].num_msa:
                row.update(batch_adapter.collate_batch(items, **shape))
            return [self.execute_samples(row) if self.config.all_samples else self.execute(row)]

        collated = batch_adapter.collate_batch(items, **shape)
        device_batch = self.transfer_batch_to_device(collated)
        runtime_args = self._resolve_runtime_args(items[0].row)
        # Pass a shallow dict copy so model forwards that pop keys never corrupt device_batch for postprocessing.
        raw_output, model_inference_time = self._run_model_forward(
            dict(device_batch), runtime_args, batch_size=len(items)
        )

        per_item = batch_adapter.unbatch_outputs(
            device_batch,
            raw_output,
            items,
            self.postprocessor,
            all_samples=self.config.all_samples,
        )
        for output in per_item:
            if isinstance(output, list):
                for sample in output:
                    _own_arrays(sample)
                    if model_inference_time is not None:
                        sample["model_inference_time"] = model_inference_time
            elif isinstance(output, Mapping) and model_inference_time is not None:
                output["model_inference_time"] = model_inference_time
        return per_item

    @staticmethod
    def capabilities_for(model: str | type[nn.Module], runtime_args: Mapping[str, Any] | None = None) -> Capabilities:
        """Return what a folding model can do as an engine, before it loads.

        A model whose ``forward`` takes a sampling seed declares ``context_rng``: the engine hands each
        member its own seed. A deterministic model, such as AlphaFold-2, does not, and neither does a
        configuration whose ``runtime_args`` pin the seed, because every member would then repeat.

        Args:
            model: Registered model name, or the model class.
            runtime_args: The arguments passed to ``model.forward()``.
        """
        if isinstance(model, str):
            # Deferred so importing FoldingEngine or inspecting a model class does not import the registry.
            from bionemo_ir.registry import get_model_class

            model_cls = get_model_class(model)
        else:
            model_cls = model
        seeded = SAMPLING_SEED_ARG in inspect.signature(model_cls.forward).parameters
        pinned = (runtime_args or {}).get(SAMPLING_SEED_ARG) is not None
        return Capabilities(context_rng=seeded and not pinned)

    @property
    def capabilities(self) -> Capabilities:
        """What this engine can do; see :meth:`capabilities_for`."""
        return self.capabilities_for(self.model_cls, self.runtime_args)

    @property
    def batch_adapter(self) -> Any:
        """Return the model-specific :class:`BatchAdapter` for ``B > 1`` offline batching, if registered."""
        from bionemo_ir.experimental.workflows.tasks.folding.batch_adapters import get_folding_batch_adapter

        return get_folding_batch_adapter(self.model_name)

    def plan(self, task: Task) -> Plan:
        """Return a one-step plan: the whole sampling loop is one ``forward`` call."""
        del task
        return Plan(num_steps=1)

    def prepare(self, batch: Mapping[str, Any]) -> Any:
        """Return the feature row unchanged; the trunk runs inside ``forward``."""
        return batch

    def init_state(self, prepared: Any, mode: InitMode, ctx: RngContext) -> State:
        """Return the member's state: the request's own seed, or one drawn from ``ctx``.

        The seed is drawn only when the model declares ``context_rng`` and ``ctx`` is not
        ``NULL_CONTEXT``.
        """
        del prepared
        if mode.kind != "noise":
            raise ValueError(f"a folding engine only supports InitMode('noise'), got {mode.kind!r}")
        if is_null_context(ctx) or not self.capabilities.context_rng:
            return _FoldingState()
        return _FoldingState(
            seed=int(torch.randint(0, 2**31 - 1, (1,), generator=ctx.generator, device=ctx.generator.device))
        )

    def advance(self, prepared: Any, state: State, segment: Segment, ctx: RngContext) -> State:
        """Run the model on the row, with the member's seed when it has one, and hold the output."""
        del ctx
        if (segment.start, segment.end) != (0, 1):
            raise ValueError(f"a folding engine runs one segment [0, 1), got {segment}")
        if not isinstance(state, _FoldingState):
            raise TypeError(f"expected a folding engine state, got {type(state).__name__}")
        seed = state.seed
        batch = prepared if seed is None else {**prepared, SAMPLING_SEED_COLUMN: seed}
        return _FoldingState(self.execute_samples(batch) if self.config.all_samples else self.execute(batch), seed)

    def readout_output(
        self,
        prepared: Any,
        output: Any,
        *,
        seed: int | None = None,
        what: str = "final",
    ) -> list[Candidate]:
        """Read out candidates from a raw engine output without exposing internal state types."""
        return self.readout(prepared, _FoldingState(output=output, seed=seed), what=what)

    def readout(self, prepared: Any, state: State, what: str = "final") -> list[Candidate]:
        """Return the output, already selected by the model's postprocessor, as one candidate.

        Its metrics are the output's scalar confidences (:func:`confidence_metrics`), and its
        provenance records the member's sampling seed when the engine chose one. With ``config.keep_extras`` its metrics
        also hold the finite scalar extras of the output; the confidences above win a name both define. An engine that
        keeps every sample (``all_samples``) returns one candidate per sample, best first, named ``{id}_{rank}`` and
        recording the ``sample_rank``; a forward with a single sample keeps the plain id.
        """
        if what != "final":
            raise ValueError(f"a folding engine only supports readout(..., what='final'), got {what!r}")
        if not isinstance(state, _FoldingState):
            raise TypeError(f"expected a folding engine state, got {type(state).__name__}")
        output, seed = state.output, state.seed
        raw_id = prepared.get(_RECORD_ID) if isinstance(prepared, Mapping) else None
        if raw_id is None and isinstance(prepared, Mapping):
            raw_id = prepared.get(_IDX_IN_BATCH)
        record_id = "0" if raw_id is None else str(raw_id)
        provenance = {} if seed is None else {SAMPLING_SEED_ARG: seed}

        def metrics_of(sample: Any) -> dict[str, float]:
            extras = scalar_extras(sample) if getattr(self.config, "keep_extras", False) else {}
            return {**extras, **confidence_metrics(sample)}

        if not isinstance(output, list):
            return [
                Candidate(candidate_id=record_id, payload=output, metrics=metrics_of(output), provenance=provenance)
            ]
        several = len(output) > 1
        return [
            Candidate(
                candidate_id=f"{record_id}_{rank}" if several else record_id,
                payload=sample,
                metrics=metrics_of(sample),
                provenance={**provenance, "sample_rank": rank},
            )
            for rank, sample in enumerate(output)
        ]
