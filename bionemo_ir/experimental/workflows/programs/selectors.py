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
"""Selectors: rules that keep a subset of scored members."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from bionemo_ir.experimental.workflows.contracts import Parents, RngContext


class TopKSelector:
    """Keep the ``k`` highest scores; ties go to the lower index.

    Non-finite scores rank last, so a failed member is dropped before a valid one.

    Args:
        k: Number of members to keep.
    """

    def __init__(self, k: int = 1) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k

    def select(self, scores: Sequence[float], weights: Sequence[float] | None, ctx: RngContext) -> Parents:
        """Return the indices of the top ``k`` scores."""
        del weights, ctx

        def key(index: int) -> tuple[bool, float, int]:
            value = float(scores[index])
            finite = math.isfinite(value)
            return (not finite, -value if finite else 0.0, index)

        order = sorted(range(len(scores)), key=key)
        return Parents(indices=order[: self.k])


class MultinomialSelector:
    """Draw ``k`` rows with replacement, ``P(i)`` proportional to ``exp(score_i / temperature)`` (upstream FK steering).

    Draws from ``ctx.generator`` with the float32 softmax upstream computes. A row whose probabilities come out NaN or all
    zero falls back to uniform, as upstream does.
    """

    def __init__(self, k: int, temperature: float) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature}")
        self.k, self.temperature = k, temperature

    def select(self, scores: Sequence[float], weights: Sequence[float] | None, ctx: RngContext) -> Parents:
        del weights
        rewards = torch.tensor([list(scores)], dtype=torch.float32, device=ctx.generator.device)
        probs = torch.softmax(rewards / self.temperature, dim=1)
        if torch.isnan(probs).any() or probs.sum() < 1e-8:
            probs = torch.full_like(probs, 1.0 / probs.shape[1])
        drawn = torch.multinomial(probs, num_samples=self.k, replacement=True, generator=ctx.generator)
        return Parents(indices=drawn[0].tolist())


class StratifiedResampler:
    """Stratified resampling inside groups of ``group_size`` consecutive rows, triggered by the effective sample size.

    The scores are log weights. The ESS is averaged over groups and normalized by the group size, and the rows resample when
    it falls below ``ess_threshold`` (or always, with ``force``). Same arithmetic as ``bioemu.steering.utils`` (the log
    softmax, the cumulative sum, the stratified uniforms, the search), in torch, drawing from ``ctx.generator``.

    A resampled population is equally weighted (``Parents.weights`` is ``None``). An untouched one keeps its rows and gets its
    normalized weights back.
    """

    def __init__(self, group_size: int, ess_threshold: float, force: bool = False) -> None:
        if group_size < 1:
            raise ValueError("group_size must be at least 1")
        if not 0.0 <= ess_threshold <= 1.0:
            raise ValueError(f"ess_threshold must lie in [0, 1], got {ess_threshold}")
        self.group_size, self.ess_threshold, self.force = group_size, ess_threshold, force

    def select(self, scores: Sequence[float], weights: Sequence[float] | None, ctx: RngContext) -> Parents:
        del weights
        log_w = torch.as_tensor(scores, dtype=torch.float32, device=ctx.generator.device)
        n = log_w.shape[0]
        size = min(self.group_size, n)  # a population smaller than a group is one group
        if n % size:
            raise ValueError(f"population {n} is not a multiple of the group size {size}")
        groups = n // size
        w = torch.exp(torch.nn.functional.log_softmax(log_w.view(groups, size), dim=-1))
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-12)
        ess = ((1.0 / (w**2).sum(dim=-1)) / size).mean()
        info = {"ess": float(ess)}
        if not (self.force or ess < self.ess_threshold):
            return Parents(indices=list(range(n)), weights=w.flatten().tolist(), info=info)
        cdf = torch.cumsum(w, dim=-1)
        cdf = cdf / cdf[..., -1:].clamp(min=1e-12)
        u = (
            torch.rand(groups, size, device=w.device, generator=ctx.generator) + torch.arange(size, device=w.device)
        ) / size
        picked = torch.searchsorted(cdf, u, right=True)
        picked.clamp_(0, size - 1)
        picked = (picked + (torch.arange(groups).unsqueeze(-1) * size).to(picked.device)).flatten()
        return Parents(indices=picked.tolist(), weights=None, info=info)
