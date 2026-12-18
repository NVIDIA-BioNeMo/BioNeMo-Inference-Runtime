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

"""Unit tests for OpenDDE weight conversion, forward contract, graph release, and config hygiene."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Protocol

import pytest
import torch

from bionemo_ir._torch.memory.budget import profile_for_model
from bionemo_ir._torch.modules.opendde.structural_tokens import (
    N_ROLE_PAIR_TYPES,
    N_ROLES,
    OpenDDEStructuralTokenExpander,
)
from bionemo_ir.experimental.workflows.overrides import validate_runtime_args_override
from bionemo_ir.experimental.workflows.tasks.folding.engine import FoldingEngine
from bionemo_ir.hubs import FoldingSupportMatrix as SupMat
from bionemo_ir.models.opendde import MODEL_NAME, OpenDDE, OpenDDEConfig
from bionemo_ir.models.opendde.convert import convert_structural_token_expander_torch


def _synthetic_expander_weights(
    *,
    c_s: int = 16,
    c_z: int = 16,
    c_s_inputs: int = 12,
    prefix: str = "structural_token_expander",
) -> dict[str, torch.Tensor]:
    head = f"{prefix}." if prefix else ""
    weights: dict[str, torch.Tensor] = {
        f"{head}single_split_mlp.0.weight": torch.randn(c_s),
        f"{head}single_split_mlp.0.bias": torch.randn(c_s),
        f"{head}single_split_mlp.1.weight": torch.randn(2 * c_s, c_s),
        f"{head}single_split_mlp.3.weight": torch.randn(c_s, 2 * c_s),
        f"{head}single_input_role_embedding.weight": torch.randn(N_ROLES, c_s_inputs),
        f"{head}single_role_embedding.weight": torch.randn(N_ROLES, c_s),
        f"{head}same_parent_embedding.weight": torch.randn(2, c_z),
        f"{head}same_residue_twin_embedding.weight": torch.randn(2, c_z),
        f"{head}prev_bb_chain_embedding.weight": torch.randn(2, c_z),
        f"{head}next_bb_chain_embedding.weight": torch.randn(2, c_z),
        f"{head}role_pair_type_embedding.weight": torch.randn(N_ROLE_PAIR_TYPES, c_z),
        f"{head}attn_bias_same_parent": torch.randn(()),
        f"{head}attn_bias_same_residue_twin": torch.randn(()),
        f"{head}attn_bias_prev_bb_chain": torch.randn(()),
        f"{head}attn_bias_next_bb_chain": torch.randn(()),
        f"{head}attn_bias_role_pair_type": torch.randn(N_ROLE_PAIR_TYPES),
    }
    for k in range(N_ROLES * N_ROLES):
        weights[f"{head}pair_block_proj.{k}.weight"] = torch.full((c_z, c_z), float(k))
    return weights


class _NamedRegion(Protocol):
    """Minimal protocol for stub graph-region objects checked by ``_release_unused_graphs``."""

    name: str


@pytest.mark.parametrize("prefix", ["structural_token_expander", ""])
def test_convert_structural_token_expander_strict_load_and_dtypes(prefix: str) -> None:
    """Verify structural-token expander conversion produces strict-loadable tensors with expected dtypes.

    Args:
        prefix: Checkpoint key prefix (``"structural_token_expander"`` or bare ``""``).
    """
    c_s, c_z, c_s_inputs = 16, 16, 12
    raw = _synthetic_expander_weights(c_s=c_s, c_z=c_z, c_s_inputs=c_s_inputs, prefix=prefix)
    converted = convert_structural_token_expander_torch(raw, prefix=prefix, dtype=torch.bfloat16)

    assert converted["pair_block_proj"].shape == (N_ROLES * N_ROLES, c_z, c_z)
    assert converted["pair_block_proj"].dtype == torch.bfloat16
    assert converted["single_split_mlp.1.weight"].dtype == torch.bfloat16
    assert converted["single_role_embedding.weight"].dtype == torch.float32
    assert converted["attn_bias_role_pair_type"].dtype == torch.float32
    for k in (0, 7, N_ROLES * N_ROLES - 1):
        torch.testing.assert_close(
            converted["pair_block_proj"][k],
            torch.full((c_z, c_z), float(k), dtype=torch.bfloat16),
        )

    module = OpenDDEStructuralTokenExpander(
        c_s=c_s, c_z=c_z, c_s_inputs=c_s_inputs, dtype=torch.bfloat16, skip_create_weights=True
    )
    # ``Linear(..., skip_create_weights=True)`` defers registering ``weight`` until ``create_weights`` (CUDA-only);
    # register CPU placeholders on the two Linear layers so strict loading runs identically on CPU and GPU.
    for idx, shape in ((1, (2 * c_s, c_s)), (3, (c_s, 2 * c_s))):
        module.single_split_mlp[idx].register_parameter(
            "weight", torch.nn.Parameter(torch.empty(shape, dtype=torch.bfloat16), requires_grad=False)
        )
    module.load_state_dict(converted, strict=True)


def test_convert_structural_token_expander_rejects_unused_keys() -> None:
    """Verify unexpected keys under the expander prefix raise ``ValueError`` during conversion."""
    raw = _synthetic_expander_weights()
    raw["structural_token_expander.unexpected_extra"] = torch.zeros(1)
    with pytest.raises(ValueError, match="OpenDDE weights not converted"):
        convert_structural_token_expander_torch(raw)


def test_opendde_forward_signature_capabilities_and_override_validation() -> None:
    """Verify ``OpenDDE.forward`` exposes an explicit signature, RNG capabilities, and runtime-arg validation."""
    sig = inspect.signature(OpenDDE.forward)
    kinds = {p.kind for p in sig.parameters.values()}
    assert inspect.Parameter.VAR_POSITIONAL not in kinds
    assert inspect.Parameter.VAR_KEYWORD not in kinds
    assert "sampling_seed" in sig.parameters
    assert sig.parameters["recycling_steps"].default == 9

    assert FoldingEngine.capabilities_for(SupMat.OpenDDE).context_rng is True
    assert FoldingEngine.capabilities_for(SupMat.OpenDDE, {"sampling_seed": 7}).context_rng is False

    validate_runtime_args_override(
        {"recycling_steps": 3, "num_sampling_steps": 50},
        model_source=SupMat.OpenDDE,
        forward=OpenDDE.forward,
    )
    with pytest.raises(ValueError, match="not_a_real_arg"):
        validate_runtime_args_override(
            {"not_a_real_arg": 1},
            model_source=SupMat.OpenDDE,
            forward=OpenDDE.forward,
        )


def test_opendde_release_graphs_for_batch_does_not_double_evict_diffusion(monkeypatch: pytest.MonkeyPatch) -> None:
    """When ``512 < n_res <= 1024`` and ``n_struct != n_res``, diffusion graphs are checked only against ``n_struct``.

    Args:
        monkeypatch: Pytest monkeypatch fixture used to intercept ``_release_unused_graphs``.
    """
    from bionemo_ir.models.opendde import modeling as opendde_modeling

    calls: list[tuple[tuple[str, ...], int]] = []

    def _record_release(regions: Sequence[_NamedRegion], *, num_tokens: int) -> None:
        calls.append((tuple(r.name for r in regions), num_tokens))

    monkeypatch.setattr(opendde_modeling, "_release_unused_graphs", _record_release)

    stub = OpenDDE.__new__(OpenDDE)
    torch.nn.Module.__init__(stub)
    stub.trunk = SimpleNamespace(graph=SimpleNamespace(name="trunk"))
    stub.diffusion_sampler = SimpleNamespace(graph=SimpleNamespace(name="diffusion"))
    stub.confidence_head = SimpleNamespace(pairformer_graph=SimpleNamespace(name="confidence"))

    batch = {
        "asym_id": torch.zeros(1, 600, dtype=torch.long),
        "parent_residue_idx": torch.zeros(1, 900, dtype=torch.long),
    }
    stub._release_graphs_for_batch(batch)

    assert calls == [
        (("trunk", "confidence"), 600),
        (("diffusion",), 900),
    ]


def test_opendde_config_uses_support_matrix_and_isolated_default_factories() -> None:
    """Verify ``MODEL_NAME`` matches ``SupMat.OpenDDE`` and sub-configs use isolated default factories."""
    assert MODEL_NAME is SupMat.OpenDDE
    cfg_a = OpenDDEConfig()
    cfg_b = OpenDDEConfig()
    assert cfg_a.trunk_config is not cfg_b.trunk_config
    assert cfg_a.diffusion_module_config is not cfg_b.diffusion_module_config
    assert cfg_a.confidence_head_config is not cfg_b.confidence_head_config
    assert cfg_a.shape_complementarity_config is not cfg_b.shape_complementarity_config


def test_opendde_memory_profile_alias_resolution() -> None:
    """Verify OpenDDE memory profile aliases all resolve to the ``opendde`` model family."""
    assert profile_for_model("opendde").model_family == "opendde"
    assert profile_for_model("opendde-v2").model_family == "opendde"
    assert profile_for_model("opendde_v2").model_family == "opendde"
