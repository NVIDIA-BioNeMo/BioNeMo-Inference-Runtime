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
"""Model-agnostic scoring engine driving any scoring ``nn.Module`` or callable."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from bionemo_ir.data.columns import RANDOM_SEED_COLUMN, RUNTIME_ARGS_COLUMN, SAMPLING_SEED_ARG, STAGE_TIMING_COLUMN
from bionemo_ir.experimental.workflows.candidates import Candidate
from bionemo_ir.experimental.workflows.contracts import Capabilities
from bionemo_ir.experimental.workflows.engines import ScoreEngine
from bionemo_ir.experimental.workflows.overrides import row_runtime_args


def _is_model_column(name: str) -> bool:
    return not name.startswith("__") and name != STAGE_TIMING_COLUMN


def _extract_finite_metrics(raw: Any) -> dict[str, float]:
    source = raw.get_scores() if hasattr(raw, "get_scores") and callable(raw.get_scores) else raw
    if not isinstance(source, Mapping):
        raise TypeError(f"Scoring model output must be a mapping or expose get_scores(), got {type(raw).__name__}")
    nested = source.get("scores") if isinstance(source.get("scores"), Mapping) else source
    return {
        str(k): float(v)
        for k, v in nested.items()
        if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(float(v))
    }


def _extract_extras(raw: Any, metrics: Mapping[str, float]) -> dict[str, Any]:
    """Return the entries of a model's output that are not metrics: embeddings and other model-specific values.

    The output is a mapping, such as a ``ScoringOutput``. Its ``scores`` entry, and every key that ``metrics`` already
    holds, stay out; what is left is kept as it is.
    """
    if not isinstance(raw, Mapping):
        return {}
    return {str(k): v for k, v in raw.items() if k != "scores" and k not in metrics}


class ScoringEngine(ScoreEngine):
    """Model-agnostic :class:`ScoreEngine` driving a scoring ``nn.Module`` (e.g. :class:`Boltz2Affinity`) or callable.

    A prepared input that carries per-request ``runtime_args`` (``Workflow.run(..., overrides=...)``) has them merged over
    the engine's for its own call to the model. A model that evaluates itself (``model.evaluate``) takes none.

    Args:
        keep_extras: Keep what the model's output holds beyond its scalar metrics, such as the embeddings of a
            ``ScoringOutput``, and return it in the candidate's ``payload["extras"]``. Off by default, which keeps
            the scalar metrics alone.
    """

    def __init__(
        self,
        model: Any,
        *,
        postprocessor: Callable[[dict[str, Any], Any], Any] | None = None,
        featurizer: Callable[..., Any] | None = None,
        runtime_args: Mapping[str, Any] | None = None,
        device: str | torch.device | None = None,
        capabilities: Capabilities | None = None,
        keep_extras: bool = False,
    ) -> None:
        self.model = model
        self.keep_extras = keep_extras
        self.postprocessor = postprocessor
        model_featurize = getattr(model, "featurize", None)
        self.featurizer = featurizer if featurizer is not None else model_featurize
        self.runtime_args = dict(runtime_args or {})
        self.device = (
            torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        if capabilities is not None:
            self.capabilities = capabilities
        else:
            default_caps = getattr(model, "capabilities", None)
            self.capabilities = default_caps if isinstance(default_caps, Capabilities) else Capabilities()

    def prepare(self, batch: Mapping[str, Any]) -> Any:
        """Featurize ``batch`` when a featurizer is configured, preserving upstream payload keys."""
        featurize_fn = self.featurizer
        if callable(featurize_fn):
            prepared = dict(featurize_fn(batch))
            if isinstance(batch, Mapping) and batch.get(RUNTIME_ARGS_COLUMN) is not None:
                prepared[RUNTIME_ARGS_COLUMN] = batch[RUNTIME_ARGS_COLUMN]  # the request's own arguments for the model
            if isinstance(batch, Mapping) and ("atom_positions" in batch or "structure" in batch):
                source_payload = {
                    k: v for k, v in batch.items() if not str(k).startswith("__") and k != "record" and k != "parsed"
                }
                if source_payload:
                    prepared.setdefault("__source_payload__", source_payload)
            return prepared
        return batch

    def _to_device(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in batch.items():
            if not _is_model_column(k):
                continue
            if isinstance(v, torch.Tensor):
                out[k] = v.to(device=self.device)
            elif isinstance(v, np.ndarray):
                arr = np.asarray(v, order="C")
                if not arr.flags.writeable:
                    arr = arr.copy()
                out[k] = torch.as_tensor(arr, device=self.device)
            else:
                out[k] = v
        return out

    def evaluate(self, prepared: Any) -> Mapping[str, float]:
        """Run ``model.evaluate`` or ``model(batch, **runtime_args)`` + postprocessor and return finite scalar scores."""
        return _extract_finite_metrics(self._evaluate_raw(prepared))

    def evaluate_with_extras(self, prepared: Any) -> tuple[Mapping[str, float], Mapping[str, Any]]:
        """Return the finite scalar scores as :meth:`evaluate` does, and the rest of the output with ``keep_extras``."""
        raw = self._evaluate_raw(prepared)
        metrics = _extract_finite_metrics(raw)
        return metrics, (_extract_extras(raw, metrics) if self.keep_extras else {})

    @torch.inference_mode()
    def _evaluate_raw(self, prepared: Any) -> Any:
        """Run the model on ``prepared`` and return its output, after the postprocessor when there is one."""
        eval_fn = getattr(self.model, "evaluate", None)
        if callable(eval_fn):
            return eval_fn(prepared)

        device_batch = self._to_device(prepared)
        call_args = {**self.runtime_args, **row_runtime_args(prepared)}
        if (
            isinstance(prepared, Mapping)
            and RANDOM_SEED_COLUMN in prepared
            and call_args.get(SAMPLING_SEED_ARG) is None
        ):
            seed_val = prepared[RANDOM_SEED_COLUMN]
            if seed_val is not None:
                call_args[SAMPLING_SEED_ARG] = int(seed_val)
        raw_output = self.model(device_batch, **call_args)
        if self.postprocessor is not None:
            raw_output = self.postprocessor(dict(prepared), raw_output)
        return raw_output

    def evaluate_batch(self, prepared_items: Sequence[Any]) -> list[Mapping[str, float]]:
        """Score a batch of prepared items using ``model.evaluate_batch`` when present."""
        batch_fn = getattr(self.model, "evaluate_batch", None)
        if callable(batch_fn):
            return [_extract_finite_metrics(item) for item in batch_fn(prepared_items)]
        return [self.evaluate(item) for item in prepared_items]

    def readout(self, prepared: Any, state: Any, what: str = "final") -> list[Candidate]:
        """Return evaluated metrics as one candidate carrying a serializable score payload."""
        base = super().readout(prepared, state, what=what)
        metrics = dict(base[0].metrics)
        source_payload = prepared.get("__source_payload__") if isinstance(prepared, Mapping) else None
        if isinstance(source_payload, Mapping) and (
            "atom_positions" in source_payload or "structure" in source_payload
        ):
            payload: dict[str, Any] = {**source_payload, "scores": metrics}
        else:
            payload = {"scores": metrics}
            if isinstance(prepared, Mapping):
                if "example_id" in prepared:
                    payload["example_id"] = prepared["example_id"]
                if "structure" in prepared:
                    payload["structure"] = prepared["structure"]
        if state.extras:
            payload["extras"] = dict(state.extras)
        return [Candidate(candidate_id=base[0].candidate_id, payload=payload, metrics=metrics)]


__all__ = ["ScoringEngine"]
