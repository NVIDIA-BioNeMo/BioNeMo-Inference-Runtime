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
"""The design engine: a model-agnostic generative engine driving any :class:`GenerativeModel`.

A design model (such as :class:`RFProteina`) samples a structure by integrating its plan step by
step. A program drives it through the :class:`~bionemo_ir.experimental.workflows.contracts.Engine`
contract: ``prepare`` turns or prepares the task batch once, ``init_state`` draws the reference
state or corrupts an encoded input to a time, ``advance`` integrates a slice of the plan, and
``readout`` decodes a state (optionally via a model postprocessor) into a candidate.

The engine owns no policy and no model specifics (no modalities, schedules, vocabularies, or tensor
schemas). Any generative model implementing :class:`GenerativeModel` runs directly under
workflows and programs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch

from bionemo_ir.data.columns import RANDOM_SEED_COLUMN
from bionemo_ir.data.schemas.design import AnnotatedStructure
from bionemo_ir.experimental.workflows.candidates import Candidate
from bionemo_ir.experimental.workflows.contracts import (
    Capabilities,
    InitMode,
    Plan,
    RngContext,
    Segment,
    State,
    Task,
)
from bionemo_ir.experimental.workflows.engines import GenerativeEngine
from bionemo_ir.experimental.workflows.rng import is_null_context

#: ``Plan.data`` key under which an engine keeps what its model needs for a run.
SCHEDULE = "schedule"
_BATCH_SEED_KEY = "_batch_seed"


def remaining_steps(num_steps: int, fraction: float) -> int:
    """Return how many steps a partial run of ``fraction`` of the trajectory integrates.

    Args:
        num_steps: Steps of a full run.
        fraction: Fraction of the trajectory to run, in ``(0, 1]``.

    Raises:
        ValueError: ``num_steps`` is not positive, the fraction lies outside ``(0, 1]``, or it rounds to no step.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be positive, got {num_steps}")
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must lie in (0, 1], got {fraction}")
    steps = round(fraction * num_steps)
    if steps < 1:
        raise ValueError(f"fraction {fraction} of {num_steps} steps rounds to zero steps to run")
    return steps


def partial_t_for_fraction(num_steps: int, fraction: float) -> float:
    """Return the ``t`` that makes ``Partial`` start where ``fraction`` of the trajectory remains.

    ``Partial`` starts at ``Plan.step_at(t)``, so this returns the start step as a fraction of the plan: on an evenly
    spaced plan, exactly ``num_steps - round(fraction * num_steps)``.

    Args:
        num_steps: Steps of a full run.
        fraction: Fraction of the trajectory to run, in ``(0, 1]``.
    """
    return (num_steps - remaining_steps(num_steps, fraction)) / num_steps


@runtime_checkable
class GenerativeModel(Protocol):
    """Contract implemented directly by a generative design model (e.g. :class:`RFProteina`)."""

    def plan_steps(self) -> int:
        """Return the steps of a full run."""
        ...

    def schedule(self) -> Any:
        """Return what a run integrates with, such as time grids and per-step compute. Opaque to the engine."""
        ...

    def sample_reference(
        self, batch: Mapping[str, Any], generator: torch.Generator | None, rows: int | None = None
    ) -> Any:
        """Return a reference state drawn at the start of the plan.

        A model that declares ``Capabilities.batched`` takes ``rows``, how many members the state holds, and reads
        the count from ``batch`` when the engine passes ``None``. The engine passes ``rows`` only when a program
        asked for a count, so a model that holds one member per state never sees the argument.
        """
        ...

    def encode_state(self, batch: Mapping[str, Any], generator: torch.Generator | None, rows: int | None = None) -> Any:
        """Encode the input for partial corruption.

        As with ``sample_reference``, batched models accept an explicit row count. A deterministic
        encoder can return one clean row for the engine to broadcast before corruption.
        """
        ...

    def corrupt(
        self, batch: Mapping[str, Any], clean: Any, step: int, schedule: Any, generator: torch.Generator | None
    ) -> Any:
        """Return the clean state corrupted to the time its schedule holds at ``step``."""
        ...

    def advance(
        self,
        batch: Mapping[str, Any],
        state: Any,
        segment: tuple[int, int],
        schedule: Any,
        generator: torch.Generator | None,
        clean_prediction: Any | None,
    ) -> tuple[Any, Any, Mapping[str, Any]]:
        """Integrate ``segment`` and return the new state, its clean prediction and the readout's extras."""
        ...


@dataclass(frozen=True)
class DesignState:
    """One member's state: what the model integrates, plus what it needs to resume.

    Attributes:
        value: The model's own state object at ``step``.
        step: Absolute step of the plan this state sits at.
        clean_prediction: The model's clean prediction of the previous step, for self-conditioning across a
            segment boundary; ``None`` before the first step.
        extras: What the last segment produced besides the state, such as the heads a readout reads.
    """

    value: Any
    step: int = 0
    clean_prediction: Any = None
    extras: Mapping[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.extras is None:
            object.__setattr__(self, "extras", {})

    def clone(self) -> State:
        """Return an independent copy, so branches never share a tensor."""
        return replace(
            self,
            value=_clone(self.value),
            clean_prediction=None if self.clean_prediction is None else _clone(self.clean_prediction),
            extras={key: _clone(value) for key, value in self.extras.items()},
        )

    def select(self, rows: Sequence[int]) -> State:
        """Return the members ``rows`` names, in order; duplicates are allowed."""
        index = list(rows)
        return replace(
            self,
            value=_select(self.value, index),
            clean_prediction=None if self.clean_prediction is None else _select(self.clean_prediction, index),
            extras={key: _select(value, index) for key, value in self.extras.items()},
        )

    @classmethod
    def stack(cls, states: Sequence[DesignState]) -> DesignState:
        """Concatenate single-row or multi-row ``DesignState`` objects along axis 0."""
        if not states:
            raise ValueError("cannot stack an empty sequence of DesignState objects")
        step = states[0].step
        if any(s.step != step for s in states[1:]):
            raise ValueError("all stacked DesignState objects must share the same step")
        has_clean = all(s.clean_prediction is not None for s in states)
        common_extras = set(states[0].extras.keys())
        for s in states[1:]:
            common_extras &= set(s.extras.keys())
        return cls(
            value=_stack_tree([s.value for s in states]),
            step=step,
            clean_prediction=_stack_tree([s.clean_prediction for s in states]) if has_clean else None,
            extras={
                key: _stack_tree([s.extras[key] for s in states])
                for key in sorted(common_extras)
                if all(s.extras[key] is not None for s in states)
            },
        )

    def serialize(self) -> bytes:
        """Return bytes identifying the state, for resume and for hashing.

        Two states that resume differently must not serialize alike, so the clean prediction the next segment
        self-conditions on and the extras a readout decodes are part of the identity, each under its own marker.
        """
        parts = [f"step={self.step}".encode(), b"value"]
        parts += _encode(_tensors(self.value))
        parts.append(b"clean")
        parts += [b"none"] if self.clean_prediction is None else _encode(_tensors(self.clean_prediction))
        parts.append(b"extras")
        for name, value in sorted(self.extras.items()):
            parts.append(name.encode())
            parts += _encode({"": value}) if torch.is_tensor(value) else [repr(value).encode()]
        return b"|".join(parts)


def _encode(tensors: Mapping[str, torch.Tensor]) -> list[bytes]:
    """Return the bytes identifying a mapping of tensors: each one's name, shape, dtype and contents."""
    parts: list[bytes] = []
    for name, tensor in sorted(tensors.items()):
        parts.append(f"{name}:{tuple(tensor.shape)}:{tensor.dtype}".encode())
        # View as uint8 so dtypes without a NumPy equivalent (such as bfloat16) serialize losslessly.
        parts.append(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return parts


def _tensors(value: Any) -> dict[str, torch.Tensor]:
    if torch.is_tensor(value):
        return {"": value}
    if isinstance(value, Mapping):
        return {key: tensor for key, tensor in value.items() if torch.is_tensor(tensor)}
    raise TypeError(f"a design state holds a tensor or a mapping of tensors, got {type(value).__name__}")


def _map_tree(
    value: Any,
    *,
    on_tensor: Callable[[torch.Tensor], Any],
    on_array: Callable[[np.ndarray], Any],
    checkpoint: bool = False,
) -> Any:
    if torch.is_tensor(value):
        return on_tensor(value)
    if isinstance(value, np.ndarray):
        return on_array(value)
    if isinstance(value, Mapping):
        return {
            (str(key) if checkpoint else key): _map_tree(
                item, on_tensor=on_tensor, on_array=on_array, checkpoint=checkpoint
            )
            for key, item in value.items()
        }
    # Clone and select keep sequences whole: their items need not be row-aligned.
    if checkpoint and isinstance(value, list | tuple):
        return [_map_tree(item, on_tensor=on_tensor, on_array=on_array, checkpoint=True) for item in value]
    return value


def _clone(value: Any) -> Any:
    return _map_tree(value, on_tensor=lambda t: t.clone(), on_array=lambda a: a.copy())


def _select(value: Any, rows: Sequence[int]) -> Any:
    idx = list(rows)
    return _map_tree(value, on_tensor=lambda t: t[idx].clone(), on_array=lambda a: a[idx].copy())


def _stack_tree(values: Sequence[Any]) -> Any:
    first = values[0]
    if torch.is_tensor(first):
        return torch.cat(list(values), dim=0)
    if isinstance(first, np.ndarray):
        return np.concatenate(list(values), axis=0)
    if isinstance(first, Mapping):
        return {key: _stack_tree([v[key] for v in values]) for key in first}
    return first


def _detach_cpu_owning(tensor: torch.Tensor) -> torch.Tensor:
    detached = tensor.detach()
    return detached.cpu() if detached.device.type != "cpu" else detached.clone()


def _to_cpu_checkpoint(value: Any) -> Any:
    """Recursively detach and move tensors onto CPU for ``torch.save(..., weights_only=True)`` checkpoints."""
    return _map_tree(value, on_tensor=_detach_cpu_owning, on_array=lambda a: a.copy(), checkpoint=True)


def _validate_finite_tensors(value: Any, label: str) -> None:
    if torch.is_tensor(value):
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(f"loaded state tensor {label!r} contains non-finite values")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _validate_finite_tensors(item, f"{label}.{key}")
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            _validate_finite_tensors(item, f"{label}[{index}]")


def _leading_rows(value: Any) -> int | None:
    if torch.is_tensor(value) and value.ndim > 0:
        return int(value.shape[0])
    if isinstance(value, Mapping):
        for item in value.values():
            found = _leading_rows(item)
            if found is not None:
                return found
    return None


class DesignEngine(GenerativeEngine):
    """Drive any generative model (e.g. :class:`RFProteina`) through the engine contract.

    Args:
        model: The generative model (typically an ``nn.Module`` from ``modeling.py``).
        postprocessor: Optional callable ``(model, batch, state, extras) -> Mapping`` restoring designed structures.
            Its model owns it, so the adapter takes it from that model's factory; without one, :meth:`readout`
            falls back to ``model.decode(batch, state, extras)``.
        featurizer: Optional callable turning an :class:`AnnotatedStructure` into model features. The adapter takes
            it from the model's factory; without one, :meth:`prepare` uses ``model.featurize`` when it exists and
            otherwise passes the batch through.
        self_conditions: Whether the model carries a clean prediction across a segment boundary, which makes a
            resumed segment continue rather than restart its self-conditioning.
        capabilities: Optional explicit capabilities overriding the default generative capabilities.
    """

    def __init__(
        self,
        model: GenerativeModel,
        *,
        postprocessor: Callable[..., Mapping[str, Any]] | None = None,
        featurizer: Callable[..., Mapping[str, Any]] | None = None,
        self_conditions: bool = True,
        capabilities: Capabilities | None = None,
        model_name: str | None = None,
        defer_restore: bool = False,
    ) -> None:
        self.model = model
        self.model_name = model_name or type(model).__name__.lower()
        self.defer_restore = bool(defer_restore)
        self.postprocessor = postprocessor
        model_featurize = getattr(model, "featurize", None)
        self.featurizer = featurizer if featurizer is not None else model_featurize
        if capabilities is not None:
            self.capabilities = capabilities
        else:
            default_caps = getattr(model, "capabilities", None)
            if isinstance(default_caps, Capabilities):
                self.capabilities = default_caps
            else:
                self.capabilities = Capabilities(
                    segmentable=True,
                    branchable=True,
                    partial=True,
                    carries_aux_state=self_conditions,
                    context_rng=True,
                    state_kind="product",
                )

    def plan(self, task: Task) -> Plan:
        """Return the plan of a full run, with the model's schedule under :data:`SCHEDULE`."""
        del task
        return Plan(num_steps=self.model.plan_steps(), data={SCHEDULE: self.model.schedule()})

    def prepare(self, batch: Mapping[str, Any]) -> Any:
        """Return ``batch`` featurized, then in the layout the model wants.

        An unfeaturized structure is featurized when a featurizer is available. The featurizer sees the seed the reader
        gave the request; a batch that names none (an engine used outside a workflow) is featurized without a context, so
        nothing invents a seed. A model that defines ``prepare(batch)`` then gets the result and returns what the
        program hands to every later call, such as the batch on the model's device.
        """
        prepared = self._featurize(batch)
        prepare = getattr(self.model, "prepare", None)
        return prepare(prepared) if callable(prepare) else prepared

    def _featurize(self, batch: Mapping[str, Any]) -> Any:
        featurize_fn = self.featurizer
        if not callable(featurize_fn):
            return batch
        seed = batch.get(RANDOM_SEED_COLUMN) if isinstance(batch, Mapping) else None
        context = None if seed is None else {RANDOM_SEED_COLUMN: seed}
        if isinstance(batch, AnnotatedStructure):
            return featurize_fn(batch, "design", context=context)
        if isinstance(batch, Mapping) and "structure" in batch and "features" not in batch:
            structure = batch["structure"]
            if isinstance(structure, AnnotatedStructure):
                featurized = dict(featurize_fn(structure, str(batch.get("example_id") or "design"), context=context))
                return {**batch, **featurized}
        return batch

    def init_state(self, prepared: Any, mode: InitMode, ctx: RngContext) -> State:
        """Draw the reference state, or corrupt the encoded input to the time of ``mode.t``.

        Args:
            prepared: What :meth:`prepare` returned.
            mode: ``noise`` starts a full run; ``corrupt`` starts from the input at time ``t``; ``given`` resumes a
                state this engine produced.
            ctx: Where the draws come from.

        Raises:
            ValueError: ``corrupt`` without a time, ``given`` without a state, or an unknown mode.
            NotImplementedError: ``corrupt`` when the engine does not declare ``partial`` capability.
        """
        generator = None if is_null_context(ctx) else ctx.generator
        if mode.kind == "given":
            if not isinstance(mode.given, DesignState):
                raise ValueError("InitMode('given') needs a state this engine produced")
            return mode.given
        if mode.rows is not None and mode.rows > 1 and not self.capabilities.batched:
            raise TypeError("multiple rows require a batched design engine")
        rows = {"rows": mode.rows} if mode.rows is not None and self.capabilities.batched else {}
        if mode.kind == "noise":
            return DesignState(value=self.model.sample_reference(prepared, generator, **rows), step=0)
        if mode.kind == "corrupt":
            if not self.capabilities.partial:
                raise NotImplementedError("this design engine does not support partial corruption")
            if mode.t is None:
                raise ValueError("InitMode('corrupt') needs a time t")
            plan = Plan(num_steps=self.model.plan_steps())
            step = plan.step_at(mode.t)
            if step >= plan.num_steps:
                raise ValueError(f"t={mode.t} corrupts to the clean state, which leaves no step to integrate")
            clean = self.model.encode_state(prepared, generator, **rows)
            if mode.rows is not None and mode.rows > 1 and _leading_rows(clean) == 1:
                clean = _select(clean, [0] * mode.rows)
            value = self.model.corrupt(prepared, clean, step, self.model.schedule(), generator)
            return DesignState(value=value, step=step)
        raise ValueError(f"a design engine starts from noise, a corrupted input or a given state, got {mode.kind!r}")

    def dump_state(self, state: State) -> dict[str, Any]:
        """Serialize a :class:`DesignState` to a CPU checkpoint dict suitable for ``torch.save``."""
        if not isinstance(state, DesignState):
            raise TypeError(f"expected a design state, got {type(state).__name__}")
        return {
            "format": "bionemo_ir.design_state.v1",
            "step": int(state.step),
            "value": _to_cpu_checkpoint(state.value),
            "clean_prediction": _to_cpu_checkpoint(state.clean_prediction),
            "extras": _to_cpu_checkpoint(state.extras),
        }

    def load_state(self, payload: Mapping[str, Any]) -> DesignState:
        """Reconstruct a :class:`DesignState` from a BioIR or upstream ``{"step", "x"}`` checkpoint dict."""
        if not isinstance(payload, Mapping) or "step" not in payload:
            raise ValueError("saved state must be a mapping containing 'step'")
        step = payload["step"]
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(f"saved state 'step' must be a non-negative integer, got {step!r}")
        if "value" in payload:
            value = _clone(payload["value"])
            clean = _clone(payload.get("clean_prediction"))
            raw_extras = payload.get("extras")
            if raw_extras is None:
                extras: dict[str, Any] = {}
            elif isinstance(raw_extras, Mapping):
                extras = {str(k): _clone(v) for k, v in raw_extras.items()}
            else:
                raise ValueError(f"saved state 'extras' must be a mapping, got {type(raw_extras).__name__}")
        elif "x" in payload:
            # Compatibility with upstream RFD4-Proteina beam search state files: {"step": int, "x": {mode: tensor}}.
            value = _clone(payload["x"])
            clean = None
            extras = {}
        else:
            raise ValueError("saved state must contain 'value' (BioIR format) or 'x' (upstream format)")
        _validate_finite_tensors(value, "value")
        if clean is not None:
            _validate_finite_tensors(clean, "clean_prediction")
        return DesignState(value=value, step=step, clean_prediction=clean, extras=extras)

    def advance(self, prepared: Any, state: State, segment: Segment, ctx: RngContext) -> State:
        """Integrate ``segment`` and return the new state, leaving ``state`` untouched.

        Raises:
            TypeError: ``state`` did not come from this engine.
            ValueError: The segment does not start where the state sits, or it leaves the plan.
        """
        if not isinstance(state, DesignState):
            raise TypeError(f"expected a design state, got {type(state).__name__}")
        num_steps = self.model.plan_steps()
        if segment.end > num_steps:
            raise ValueError(f"segment {segment} exceeds a plan of {num_steps} steps")
        if segment.start != state.step:
            raise ValueError(f"segment {segment} does not start where the state sits (step {state.step})")
        if segment.start == segment.end:
            return state
        generator = None if is_null_context(ctx) else ctx.generator
        value, clean, extras = self.model.advance(
            prepared,
            state.value,
            (segment.start, segment.end),
            self.model.schedule(),
            generator,
            state.clean_prediction if self.capabilities.carries_aux_state else None,
        )
        return DesignState(value=value, step=segment.end, clean_prediction=clean, extras=dict(extras))

    def readout(self, prepared: Any, state: State, what: str = "final") -> list[Candidate]:
        """Decode a state into candidates: the whole state as ``"0"``, or one per row.

        A model whose state holds several rows (``Capabilities.batched``) may define ``split_rows(decoded, prepared)``,
        which returns one payload per row; the candidates are then ``"0"``, ``"1"`` and so on. Without it the whole
        state is one candidate. A candidate owns its storage, so the payload the model returns must not be a view into a
        larger buffer, such as a row of the batch (clone it): the engine passes it on as it is, and ``check_engine``
        refuses a view.

        Args:
            prepared: What :meth:`prepare` returned.
            state: The state to decode.
            what: ``final`` decodes the state itself; ``clean`` decodes the model's clean prediction, which a search
                program scores without integrating to the end.

        Raises:
            TypeError: ``state`` did not come from this engine, or the model has neither a postprocessor nor a
                ``decode`` of its own.
            ValueError: ``what`` is unknown, or ``clean`` before the first step produced a prediction.
        """
        if not isinstance(state, DesignState):
            raise TypeError(f"expected a design state, got {type(state).__name__}")
        if what == "final":
            value = state.value
        elif what == "clean":
            if state.clean_prediction is None:
                raise ValueError("no clean prediction yet; advance the state before reading it out")
            value = state.clean_prediction
        else:
            raise ValueError(f"a design engine reads out 'final' or 'clean', got {what!r}")

        if self.postprocessor is not None:
            decoded = self.postprocessor(self.model, prepared, value, state.extras)
        else:
            decode_fn = getattr(self.model, "decode", None)
            if not callable(decode_fn):
                raise TypeError(
                    f"{type(self.model).__name__} needs a postprocessor from its factory or a decode() of its own "
                    "to read a design out"
                )
            decoded = decode_fn(prepared, value, state.extras)
        split_rows = getattr(self.model, "split_rows", None) if self.capabilities.batched else None
        payloads = split_rows(decoded, prepared) if callable(split_rows) else [decoded]
        return [
            Candidate(candidate_id=str(row), payload=dict(payload), provenance={"step": state.step, "what": what})
            for row, payload in enumerate(payloads)
        ]

    @property
    def batch_adapter(self) -> Any:
        """Return the model-specific :class:`BatchAdapter` for ``B > 1`` design batching, if registered."""
        from bionemo_ir.experimental.workflows.tasks.design.batch_adapters import get_design_batch_adapter

        return get_design_batch_adapter(self.model_name)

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
        """Run one VRAM-admitted ``B >= 1`` batch of design requests and return per-item payloads."""
        if not items:
            return []

        collated = batch_adapter.collate_batch(
            items,
            target_tokens=target_tokens,
            target_atoms=target_atoms,
            target_msa=target_msa,
        )
        # Stage collated feature tensors to the model device once for sample_reference, advance, and decode.
        dev = getattr(self.model, "device", None)
        if dev is not None and isinstance(collated.get("features"), Mapping):
            collated_dev = {
                **collated,
                "features": {
                    k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) and v.device != dev else v)
                    for k, v in collated["features"].items()
                },
            }
        else:
            collated_dev = collated

        seeds: list[int | None] = collated.get("_seeds", [None] * len(items))
        lead_seed = int(seeds[0]) if seeds and seeds[0] is not None else None
        gen = torch.Generator().manual_seed(lead_seed) if lead_seed is not None else None
        schedule = self.model.schedule()
        num_steps = self.model.plan_steps()

        state = self.model.sample_reference(collated_dev, gen, rows=len(items))
        final_state, _, extras = self.model.advance(
            collated_dev,
            state,
            (0, num_steps),
            schedule,
            gen,
            None,
        )

        decode_fn = getattr(batch_adapter, "decode_and_unbatch", None)
        if callable(decode_fn):
            outputs = decode_fn(
                self.model,
                collated,
                final_state,
                extras,
                items,
                self.postprocessor,
                defer_restore=self.defer_restore,
            )
        else:
            decoded = (
                self.postprocessor(self.model, collated_dev, final_state, extras)
                if self.postprocessor is not None
                else self.model.decode_batch(collated_dev, final_state)
            )
            outputs = batch_adapter.unbatch_outputs(collated, decoded, items, self.postprocessor)
        return [
            {**payload, _BATCH_SEED_KEY: lead_seed} if isinstance(payload, Mapping) else payload for payload in outputs
        ]

    def readout_output(
        self,
        prepared: Any,
        output: Any,
        *,
        seed: int | None = None,
        what: str = "final",
    ) -> list[Candidate]:
        """Wrap one per-item batched design payload into a workflow :class:`Candidate`."""
        del prepared
        payload = dict(output)
        has_batch_seed = _BATCH_SEED_KEY in payload
        used_seed = payload.pop(_BATCH_SEED_KEY) if has_batch_seed else seed
        provenance: dict[str, Any] = {"step": self.model.plan_steps(), "what": what}
        if used_seed is not None:
            provenance["seed"] = int(used_seed)
        elif has_batch_seed:
            provenance["seed"] = None
        return [Candidate(candidate_id="0", payload=payload, provenance=provenance)]


__all__ = [
    "SCHEDULE",
    "DesignEngine",
    "DesignState",
    "GenerativeModel",
    "partial_t_for_fraction",
    "remaining_steps",
]
