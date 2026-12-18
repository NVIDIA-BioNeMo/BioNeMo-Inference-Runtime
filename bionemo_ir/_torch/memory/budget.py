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
"""Calibrated peak VRAM estimation and budget-based admission control.

Coefficients are calibrated against BioIR's 17-sample folding baseline (30–1,734 residues,
real MSAs and templates, 5 diffusion samples, 200 steps) and track three scaling drivers:

- ``O(B * N^2)`` pairwise trunk / pairformer / confidence activations,
- ``O(B * N)`` single/atom representations and diffusion rollout trajectories (scaled by ``S``),
- ``O(B * N_msa * N)`` MSA stack activations and ``O(B * T * N^2)`` template pair stacks.

An adaptive safety multiplier nudges upward whenever an unexpected OOM occurs so subsequent
batches self-correct instead of repeating OOM failures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

GIB = 1 << 30


@dataclass(frozen=True)
class ModelMemoryProfile:
    """Analytical peak-activation profile for one model family.

    All byte-scale coefficients are expressed in GiB at reference scales (``N=1000`` tokens,
    ``M=1000`` MSA rows, ``S=5`` diffusion samples).
    """

    model_family: str
    weights_gb: float
    pair_n2_gb: float
    single_n_gb: float
    sample_scale_n_gb: float
    msa_mn_gb: float
    template_n2_gb: float
    base_overhead_gb: float
    graph_pool_multiplier: float = 1.6

    def estimate_activation_gb(
        self,
        *,
        num_tokens: int,
        batch_size: int = 1,
        num_atoms: int | None = None,
        num_msa: int = 1,
        num_templates: int = 0,
        diffusion_samples: int = 5,
        chunk_size: int | None = None,
    ) -> float:
        """Estimate live peak activation memory in GiB (excluding model weights)."""
        n_k = max(num_tokens, 1) / 1000.0
        m_k = max(num_msa, 1) / 1000.0
        atom_ratio = (num_atoms / max(num_tokens * 8.0, 1.0)) if num_atoms else 1.0
        atom_factor = max(0.7, min(atom_ratio, 2.5))

        # Chunking caps transient row-block intermediates; dense resident pair state still scales O(N^2).
        chunk_reduction = 1.0
        if chunk_size is not None and chunk_size > 0 and num_tokens > chunk_size:
            frac = chunk_size / num_tokens
            chunk_reduction = 0.62 + 0.38 * frac

        pair_term = self.pair_n2_gb * (n_k**2) * chunk_reduction
        single_term = self.single_n_gb * n_k * atom_factor
        sample_term = self.sample_scale_n_gb * n_k * (max(diffusion_samples, 1) / 5.0) * atom_factor
        msa_term = self.msa_mn_gb * m_k * n_k
        tmpl_term = self.template_n2_gb * (n_k**2) * min(max(num_templates, 0), 4) / 4.0

        per_item = self.base_overhead_gb + pair_term + single_term + sample_term + msa_term + tmpl_term
        return max(0.05, batch_size * per_item)


# Calibrated from GB300 17-sample benchmark-dataset-0.3.0 baselines (5 diffusion samples, 200 steps).
DEFAULT_MODEL_MEMORY_PROFILES: dict[str, ModelMemoryProfile] = {
    "boltz-2": ModelMemoryProfile(
        model_family="boltz-2",
        weights_gb=1.24,
        pair_n2_gb=4.45,
        single_n_gb=0.45,
        sample_scale_n_gb=0.35,
        msa_mn_gb=0.22,
        template_n2_gb=0.65,
        base_overhead_gb=0.12,
        graph_pool_multiplier=1.6,
    ),
    "protenix-v2": ModelMemoryProfile(
        model_family="protenix-v2",
        weights_gb=1.27,
        pair_n2_gb=11.0,
        single_n_gb=0.55,
        sample_scale_n_gb=0.50,
        msa_mn_gb=0.35,
        template_n2_gb=0.90,
        base_overhead_gb=0.20,
        graph_pool_multiplier=1.8,
    ),
    "opendde": ModelMemoryProfile(
        model_family="opendde",
        weights_gb=2.00,
        pair_n2_gb=36.0,
        single_n_gb=1.10,
        sample_scale_n_gb=2.10,
        msa_mn_gb=0.55,
        template_n2_gb=2.00,
        base_overhead_gb=0.25,
        graph_pool_multiplier=1.8,
    ),
    "openfold3": ModelMemoryProfile(
        model_family="openfold3",
        weights_gb=0.92,
        pair_n2_gb=6.35,
        single_n_gb=0.55,
        sample_scale_n_gb=0.45,
        msa_mn_gb=0.25,
        template_n2_gb=0.80,
        base_overhead_gb=0.18,
        graph_pool_multiplier=1.6,
    ),
    "openfold2": ModelMemoryProfile(
        model_family="openfold2",
        weights_gb=0.38,
        pair_n2_gb=4.40,
        single_n_gb=0.40,
        sample_scale_n_gb=0.0,
        msa_mn_gb=1.80,
        template_n2_gb=0.55,
        base_overhead_gb=0.20,
        graph_pool_multiplier=2.2,
    ),
    "rfproteina": ModelMemoryProfile(
        model_family="rfproteina",
        weights_gb=0.95,
        pair_n2_gb=3.20,
        single_n_gb=0.35,
        sample_scale_n_gb=0.0,
        msa_mn_gb=0.0,
        template_n2_gb=0.0,
        base_overhead_gb=0.10,
        graph_pool_multiplier=1.6,
    ),
    "default": ModelMemoryProfile(
        model_family="default",
        weights_gb=1.50,
        pair_n2_gb=8.0,
        single_n_gb=0.60,
        sample_scale_n_gb=0.50,
        msa_mn_gb=0.30,
        template_n2_gb=0.80,
        base_overhead_gb=0.25,
        graph_pool_multiplier=1.7,
    ),
}


_MODEL_FAMILY_ALIASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("boltz",), "boltz-2"),
    (("protenix",), "protenix-v2"),
    (("opendde",), "opendde"),
    (("openfold3", "of3"), "openfold3"),
    (("openfold2", "alphafold2", "of2"), "openfold2"),
    (("rfproteina", "rfd4"), "rfproteina"),
)


def profile_for_model(model_name: str) -> ModelMemoryProfile:
    """Return the calibrated :class:`ModelMemoryProfile` for ``model_name`` (conservative default if unknown)."""
    key = model_name.strip().lower()
    if key in DEFAULT_MODEL_MEMORY_PROFILES:
        return DEFAULT_MODEL_MEMORY_PROFILES[key]
    for aliases, family in _MODEL_FAMILY_ALIASES:
        if any(alias in key for alias in aliases):
            return DEFAULT_MODEL_MEMORY_PROFILES[family]
    return DEFAULT_MODEL_MEMORY_PROFILES["default"]


@dataclass(frozen=True)
class RequestMemoryFeatures:
    """Shape and inference settings that govern one batch's GPU memory footprint."""

    model_name: str
    num_tokens: int
    batch_size: int = 1
    num_atoms: int | None = None
    num_msa: int = 1
    num_templates: int = 0
    diffusion_samples: int = 5
    chunk_size: int | None = None


@dataclass(frozen=True)
class AdmissionDecision:
    """Result of checking a candidate batch against a :class:`VRAMBudget`."""

    admitted: bool
    predicted_bytes: int
    budget_bytes: int
    headroom_bytes: int
    needs_chunking: bool
    reason: str


class MemoryEstimator:
    """Predict peak GPU memory for a model batch with adaptive OOM safety calibration.

    Args:
        model_name: Registered model key (selects calibrated profile).
        weights_bytes: Measured resident model weights in bytes; defaults to the profile estimate.
        safety_margin: Multiplicative cushion applied to predicted activation bytes.
        profile: Optional explicit :class:`ModelMemoryProfile` override.
    """

    def __init__(
        self,
        model_name: str,
        *,
        weights_bytes: int | None = None,
        safety_margin: float = 1.18,
        profile: ModelMemoryProfile | None = None,
    ) -> None:
        if safety_margin < 1.0 or not math.isfinite(safety_margin):
            raise ValueError(f"safety_margin must be finite and >= 1.0, got {safety_margin!r}")
        self.model_name = model_name
        self.profile = profile or profile_for_model(model_name)
        self.weights_bytes = int(weights_bytes) if weights_bytes is not None else int(self.profile.weights_gb * GIB)
        self.safety_margin = float(safety_margin)
        self._observed_ratios: list[float] = []

    def estimate_activation_bytes(self, features: RequestMemoryFeatures) -> int:
        """Predict peak activation bytes (with safety margin) for ``features``."""
        act_gb = self.profile.estimate_activation_gb(
            num_tokens=features.num_tokens,
            batch_size=features.batch_size,
            num_atoms=features.num_atoms,
            num_msa=features.num_msa,
            num_templates=features.num_templates,
            diffusion_samples=features.diffusion_samples,
            chunk_size=features.chunk_size,
        )
        return int(act_gb * self.safety_margin * GIB)

    def estimate_total_bytes(
        self,
        features: RequestMemoryFeatures,
        *,
        graph_pool_bytes: int = 0,
    ) -> int:
        """Predict total VRAM residency: weights + graph pools + activations."""
        return self.weights_bytes + max(0, int(graph_pool_bytes)) + self.estimate_activation_bytes(features)

    def record_observation(self, predicted_bytes: int, observed_peak_alloc_bytes: int) -> None:
        """Record an observed peak allocation for calibration diagnostics."""
        if predicted_bytes > 0 and observed_peak_alloc_bytes > 0:
            self._observed_ratios.append(observed_peak_alloc_bytes / predicted_bytes)
            if len(self._observed_ratios) > 256:
                self._observed_ratios = self._observed_ratios[-256:]

    def record_oom(self) -> float:
        """Nudge ``safety_margin`` upward after an unexpected OOM (capped at 2.5x unless already higher)."""
        self.safety_margin = max(self.safety_margin, min(2.5, round(self.safety_margin * 1.20, 4)))
        return self.safety_margin

    @property
    def max_observed_ratio(self) -> float | None:
        """Largest ``observed / predicted`` ratio seen so far, or ``None`` with no data."""
        return max(self._observed_ratios) if self._observed_ratios else None


class VRAMBudget:
    """Device-aware VRAM budget and admission controller.

    Args:
        budget_fraction: Fraction of total device VRAM allowed when ``budget_gb`` is unset.
        budget_gb: Explicit VRAM ceiling in GiB (capped by physical device memory when CUDA is available).
        reserve_gb: Fixed headroom reserved for CUDA context, cuBLAS workspaces, and fragmentation.
        device: Target CUDA device; uses current device or a fallback total when CPU-only.
        total_vram_bytes: Explicit physical VRAM override (useful for unit tests and H100 simulation).
    """

    def __init__(
        self,
        *,
        budget_fraction: float = 0.85,
        budget_gb: float | None = None,
        reserve_gb: float = 2.0,
        device: torch.device | int | None = None,
        total_vram_bytes: int | None = None,
    ) -> None:
        if not (0.1 <= budget_fraction <= 0.98):
            raise ValueError(f"budget_fraction must lie in [0.1, 0.98], got {budget_fraction!r}")
        if budget_gb is not None and (not math.isfinite(budget_gb) or budget_gb <= 0.0):
            raise ValueError(f"budget_gb must be positive and finite, got {budget_gb!r}")
        if not math.isfinite(reserve_gb) or reserve_gb < 0.0:
            raise ValueError(f"reserve_gb must be finite and non-negative, got {reserve_gb!r}")

        self.device = device
        self.budget_fraction = budget_fraction
        self.reserve_bytes = int(reserve_gb * GIB)
        if total_vram_bytes is not None:
            self.total_vram_bytes = int(total_vram_bytes)
        elif torch.cuda.is_available():
            self.total_vram_bytes = int(torch.cuda.get_device_properties(device).total_memory)
        else:
            self.total_vram_bytes = int(80 * GIB)

        if budget_gb is not None:
            ceiling = min(self.total_vram_bytes, int(budget_gb * GIB))
        else:
            ceiling = int(self.total_vram_bytes * budget_fraction)
        self.effective_budget_bytes = max(0, ceiling - self.reserve_bytes)

    def can_admit(
        self,
        predicted_bytes: int,
        *,
        live_free_bytes: int | None = None,
    ) -> AdmissionDecision:
        """Decide whether a batch requiring ``predicted_bytes`` fits inside the VRAM budget."""
        cap = self.effective_budget_bytes
        if live_free_bytes is not None:
            # Never admit if live free memory (plus currently held weights) cannot cover it,
            # while allowing the caller to pass ``None`` when checking against the static budget.
            cap = min(cap, max(0, live_free_bytes))
        headroom = cap - predicted_bytes
        admitted = predicted_bytes <= cap
        pressure = predicted_bytes / max(cap, 1)
        needs_chunking = pressure >= 0.72
        reason = "ok" if admitted else f"predicted {predicted_bytes / GIB:.2f} GiB exceeds budget {cap / GIB:.2f} GiB"
        return AdmissionDecision(
            admitted=admitted,
            predicted_bytes=predicted_bytes,
            budget_bytes=cap,
            headroom_bytes=headroom,
            needs_chunking=needs_chunking,
            reason=reason,
        )


__all__ = [
    "AdmissionDecision",
    "DEFAULT_MODEL_MEMORY_PROFILES",
    "GIB",
    "MemoryEstimator",
    "ModelMemoryProfile",
    "RequestMemoryFeatures",
    "VRAMBudget",
    "profile_for_model",
]
