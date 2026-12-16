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
"""PostProcessor for Boltz-2 Affinity: maps raw model output to :class:`ScoringOutput`."""

from __future__ import annotations

import math
from typing import Any

import torch
from pydantic import BaseModel

from bionemo_ir.data.schemas.scoring import ScoringOutput
from bionemo_ir.experimental.workflows.components import PostProcessorBase

_AFFINITY_SCORE_KEYS = (
    "affinity_pred_value",
    "affinity_probability_binary",
    "affinity_pred_value1",
    "affinity_probability_binary1",
    "affinity_pred_value2",
    "affinity_probability_binary2",
)
# pIC50 from the predicted log10(IC50 in uM): ``(6 - y) * 1.364``, the Boltz-2 paper's conversion (kcal/mol scale).
_PIC50_SLOPE = 1.364
_CONFIDENCE_SCORE_KEYS = (
    "confidence_score",
    "ptm",
    "iptm",
    "complex_plddt",
    "complex_iplddt",
    "complex_pde",
    "complex_ipde",
    "ligand_iptm",
    "protein_iptm",
)


class PostProcessorConfig(BaseModel):
    """Configuration for the Boltz-2 Affinity postprocessor."""


def _select_sample(value: Any, best_idx: int) -> Any:
    if isinstance(value, torch.Tensor):
        if value.ndim >= 2:
            return value[0, best_idx]
        if value.ndim == 1:
            return value[0]
    return value


def _to_scalar_dict(output: dict[str, Any]) -> dict[str, float]:
    conf = output.get("confidence_score")
    best_idx = int(torch.as_tensor(conf)[0].argmax().item()) if conf is not None else 0

    keys: list[str] = []
    values: list[Any] = []
    for key in (*_AFFINITY_SCORE_KEYS, *_CONFIDENCE_SCORE_KEYS):
        if key not in output or output[key] is None:
            continue
        keys.append(key)
        val = output[key]
        if key in _CONFIDENCE_SCORE_KEYS and key != "confidence_score":
            values.append(_select_sample(val, best_idx))
        elif key == "confidence_score":
            values.append(_select_sample(val, best_idx))
        else:
            values.append(val)

    tensors = [v.reshape(()) for v in values if isinstance(v, torch.Tensor)]
    if len({(t.device, t.dtype) for t in tensors}) > 1:
        tensors = [t.to(tensors[0].device, torch.float64) for t in tensors]
    host = iter(torch.stack(tensors).tolist() if tensors else ())

    scores: dict[str, float] = {}
    for key, raw in zip(keys, values, strict=True):
        val = float(next(host)) if isinstance(raw, torch.Tensor) else float(raw)
        if math.isfinite(val):
            scores[key] = val
    if "affinity_pred_value" in scores:
        scores["affinity_pic50"] = (6.0 - scores["affinity_pred_value"]) * _PIC50_SLOPE
    return scores


class PostProcessor(PostProcessorBase):
    """Convert raw :class:`Boltz2Affinity` output dict into :class:`ScoringOutput`."""

    def __init__(self, config: BaseModel | None = None) -> None:
        super().__init__(config)
        if self.config is None:
            self.config = PostProcessorConfig()

    def __call__(self, batch: dict[str, Any], output: dict[str, Any]) -> ScoringOutput:
        del batch
        scores = _to_scalar_dict(output)
        embeddings = {}
        for key in ("affinity_embedding", "affinity_embedding1", "affinity_embedding2"):
            if key in output and isinstance(output[key], torch.Tensor):
                embeddings[key] = output[key].detach().float().cpu().numpy()
        return ScoringOutput(scores=scores, embeddings=embeddings or None)
