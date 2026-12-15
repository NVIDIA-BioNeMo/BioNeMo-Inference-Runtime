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

"""AlphaFold2 JAX ``.npz`` reader, the ``alphafold2_{k}_ptm`` keys and the local checkpoint lookup."""

from pathlib import Path

import numpy as np
import pytest
import torch

from bionemo_ir.hubs import local
from bionemo_ir.hubs.support_matrix import FoldingSupportMatrix as SupMat
from bionemo_ir.models.openfold2 import convert
from bionemo_ir.models.openfold2.config import PRETRAINED_CONFIG_REGISTRY
from bionemo_ir.models.openfold2.factory import OpenFold2Factory

N_EVO, N_EXTRA, N_TEMPL = 3, 2, 2
# A JAX array shape that each transform accepts, for the fabricated file.
_SHAPE = {
    convert._linear: (3, 4),
    convert._linear_mha: (3, 2, 2),
    convert._linear_mha_out: (2, 2, 3),
    convert._bias_mha: (2, 2),
    convert._identity: (4,),
}


def _arrays(templates: bool = False, tm: bool = True) -> dict[str, np.ndarray]:
    """Build a small archive with the same keys and ranks as the real weights."""
    rng = np.random.default_rng(0)
    arrays: dict[str, np.ndarray] = {}

    def add(rules: list[convert._Rule], prefix: str = "", stack: int | None = None) -> None:
        for rule_path, _, transform in rules:
            shape = _SHAPE[transform] if stack is None else (stack, *_SHAPE[transform])
            arrays[convert._jax_key(f"{prefix}{rule_path}")] = rng.standard_normal(shape)

    add(convert._single_rules())
    add(convert._evoformer_block_rules(True), "evoformer/extra_msa_stack/", N_EXTRA)
    add(convert._evoformer_block_rules(False), "evoformer/evoformer_iteration/", N_EVO)
    if templates:
        add(convert._template_rules())
        prefix = "evoformer/template_embedding/single_template_embedding/template_pair_stack/__layer_stack_no_state/"
        add(convert._pair_stack_rules(), prefix, N_TEMPL)
    if tm:
        add(convert._tm_rules())
    return arrays


@pytest.mark.parametrize(("templates", "tm"), [(True, True), (True, False), (False, True), (False, False)])
def test_every_array_is_read_once(tmp_path: Path, templates: bool, tm: bool) -> None:
    arrays = _arrays(templates, tm)
    np.savez(tmp_path / "p.npz", **arrays)
    # Float64 input and a different default device exercise the CPU float32 contract.
    with torch.device("meta"):
        state_dict = convert.load_alphafold2_jax_params(tmp_path / "p.npz")

    assert any(k.startswith("template_embedder.") for k in state_dict) is templates
    assert any(k.startswith("aux_heads.tm.") for k in state_dict) is tm
    assert f"evoformer.blocks.{N_EVO - 1}.pair_stack.tri_mul_in.linear_a_p.weight" in state_dict
    assert f"evoformer.blocks.{N_EVO}.pair_stack.tri_mul_in.linear_a_p.weight" not in state_dict
    assert f"extra_msa_stack.blocks.{N_EXTRA - 1}.msa_att_col.global_attention.linear_k.weight" in state_dict
    assert all(v.device.type == "cpu" and v.dtype == torch.float32 and v.is_contiguous() for v in state_dict.values())
    # One torch parameter per JAX array, except the stacked ones, which split per block.
    n_stacked = {"extra_msa_stack": N_EXTRA, "evoformer_iteration": N_EVO, "__layer_stack_no_state": N_TEMPL}
    expected = sum(next((n for k, n in n_stacked.items() if f"/{k}/" in key), 1) for key in arrays)
    assert len(state_dict) == expected


def test_transforms_match_the_jax_layout() -> None:
    w = torch.arange(24, dtype=torch.float32)
    # [in, heads, c] -> [heads * c, in]: output row h*c + j holds input column i at (i, h, j).
    qkv = w.reshape(3, 2, 4)
    out = convert._linear_mha(qkv)
    assert out.shape == (8, 3)
    assert out[1 * 4 + 2, 1] == qkv[1, 1, 2]
    # [heads, c, out] -> [out, heads * c]
    o = w.reshape(2, 4, 3)
    out = convert._linear_mha_out(o)
    assert out.shape == (3, 8)
    assert out[2, 1 * 4 + 3] == o[1, 3, 2]
    assert convert._bias_mha(w.reshape(2, 12)).shape == (24,)
    assert convert._linear(w.reshape(4, 6)).shape == (6, 4)
    assert convert._linear(w).shape == (24, 1)


def test_known_source_keys_map_to_expected_tensors(tmp_path: Path) -> None:
    """Spelled-out JAX keys and expected tensors, independent of the rule tables the reader is built from."""
    arrays = _arrays()
    prefix = "alphafold/alphafold_iteration/"
    rng = np.random.default_rng(1)
    base = prefix + "evoformer/evoformer_iteration/"
    # Plain linear: [in, out] -> [out, in]; the bias is copied.
    lin_w = rng.standard_normal((3, 5)).astype(np.float32)
    lin_b = rng.standard_normal(5).astype(np.float32)
    arrays[prefix + "evoformer/preprocess_1d//weights"] = lin_w
    arrays[prefix + "evoformer/preprocess_1d//bias"] = lin_b
    # Stacked attention query, [blocks, in, heads, c] -> per block [heads * c, in].
    query = rng.standard_normal((N_EVO, 3, 2, 4)).astype(np.float32)
    arrays[base + "msa_row_attention_with_pair_bias/attention//query_w"] = query
    # Stacked attention output, [blocks, heads, c, out] -> per block [out, heads * c].
    out_w = rng.standard_normal((N_EVO, 2, 4, 3)).astype(np.float32)
    arrays[base + "msa_row_attention_with_pair_bias/attention//output_w"] = out_w
    # Gating bias, [blocks, heads, c] -> per block [heads * c].
    gate_b = rng.standard_normal((N_EVO, 2, 4)).astype(np.float32)
    arrays[base + "msa_row_attention_with_pair_bias/attention//gating_b"] = gate_b
    # Extra-MSA global attention shares a single key and value head.
    extra = prefix + "evoformer/extra_msa_stack/msa_column_global_attention/attention"
    key_w = rng.standard_normal((N_EXTRA, 3, 5)).astype(np.float32)
    value_w = rng.standard_normal((N_EXTRA, 3, 5)).astype(np.float32)
    arrays[extra + "//key_w"] = key_w
    arrays[extra + "//value_w"] = value_w
    # Triangle multiplication: AlphaFold's left/right are a/b for outgoing and b/a for incoming.
    left_out = rng.standard_normal((N_EVO, 3, 3)).astype(np.float32)
    left_in = rng.standard_normal((N_EVO, 3, 3)).astype(np.float32)
    arrays[base + "triangle_multiplication_outgoing/left_projection//weights"] = left_out
    arrays[base + "triangle_multiplication_incoming/left_projection//weights"] = left_in
    np.savez(tmp_path / "p.npz", **arrays)

    sd = convert.load_alphafold2_jax_params(tmp_path / "p.npz")

    np.testing.assert_array_equal(sd["input_embedder.linear_tf_m.weight"].numpy(), lin_w.T)
    np.testing.assert_array_equal(sd["input_embedder.linear_tf_m.bias"].numpy(), lin_b)
    for i in range(N_EXTRA):
        attn = f"extra_msa_stack.blocks.{i}.msa_att_col.global_attention."
        np.testing.assert_array_equal(sd[attn + "linear_k.weight"].numpy(), key_w[i].T)
        np.testing.assert_array_equal(sd[attn + "linear_v.weight"].numpy(), value_w[i].T)
    for i in range(N_EVO):
        blk = f"evoformer.blocks.{i}."
        np.testing.assert_array_equal(sd[blk + "msa_att_row.mha.linear_q.weight"].numpy(), query[i].reshape(3, 8).T)
        np.testing.assert_array_equal(sd[blk + "msa_att_row.mha.linear_o.weight"].numpy(), out_w[i].reshape(8, 3).T)
        np.testing.assert_array_equal(sd[blk + "msa_att_row.mha.linear_g.bias"].numpy(), gate_b[i].reshape(8))
        np.testing.assert_array_equal(sd[blk + "pair_stack.tri_mul_out.linear_a_p.weight"].numpy(), left_out[i].T)
        np.testing.assert_array_equal(sd[blk + "pair_stack.tri_mul_in.linear_b_p.weight"].numpy(), left_in[i].T)


def test_single_array_is_not_an_npz_archive(tmp_path: Path) -> None:
    path = tmp_path / "p.npz"
    with path.open("wb") as handle:
        np.save(handle, np.zeros(1))
    with pytest.raises(ValueError, match="NPZ archive"):
        convert.load_alphafold2_jax_params(path)


@pytest.mark.parametrize("stack", ["extra_msa_stack", "evoformer_iteration", "__layer_stack_no_state"])
@pytest.mark.parametrize("shape", [(), (1, 4)], ids=["scalar", "wrong-block-count"])
def test_invalid_block_axis(tmp_path: Path, stack: str, shape: tuple[int, ...]) -> None:
    arrays = _arrays(templates=True)
    key = next(k for k in arrays if f"/{stack}/" in k and k.endswith("//offset"))
    arrays[key] = np.zeros(shape)
    np.savez(tmp_path / "p.npz", **arrays)
    with pytest.raises(ValueError, match=key.removeprefix("alphafold/alphafold_iteration/")):
        convert.load_alphafold2_jax_params(tmp_path / "p.npz")


def test_unknown_array_is_an_error(tmp_path: Path) -> None:
    arrays = _arrays()
    arrays[convert._jax_key("evoformer/surprise//weights")] = np.zeros((2, 2), dtype=np.float32)
    np.savez(tmp_path / "p.npz", **arrays)
    with pytest.raises(ValueError, match="unrecognised"):
        convert.load_alphafold2_jax_params(tmp_path / "p.npz")


def test_missing_required_array_is_an_error(tmp_path: Path) -> None:
    arrays = _arrays()
    del arrays[convert._jax_key("structure_module/single_layer_norm//scale")]
    np.savez(tmp_path / "p.npz", **arrays)
    with pytest.raises(KeyError):
        convert.load_alphafold2_jax_params(tmp_path / "p.npz")


def test_multimer_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="multimer"):
        convert.load_alphafold2_jax_params(tmp_path / "params_model_1_multimer_v3.npz")


@pytest.mark.parametrize("k", range(1, 6))
def test_ptm_keys(k: int) -> None:
    name = f"alphafold2_{k}_ptm"
    assert SupMat.is_supported(name)
    assert name in OpenFold2Factory.get_supported_model_names()
    config = PRETRAINED_CONFIG_REGISTRY[name]()
    plain = PRETRAINED_CONFIG_REGISTRY[f"alphafold2_{k}"]()
    assert config.confidence_module.tm.enabled
    assert not plain.confidence_module.tm.enabled
    assert config.enable_template == (k in (1, 2))
    assert config.max_extra_msa == (5120 if k in (1, 3, 4) else 1024)
    plain.confidence_module.tm.enabled = True
    assert config.model_dump() == plain.model_dump()
    assert local.LOCAL_CHECKPOINTS[name].env == f"ALPHAFOLD2_{k}_PTM_CKPT"


@pytest.mark.parametrize("name", ["alphafold2_3", "alphafold2_3_ptm"])
def test_npz_loads_through_the_local_hub(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ptm = name.endswith("_ptm")
    np.savez(tmp_path / "p.npz", **_arrays(tm=ptm))
    monkeypatch.setenv(f"{name.upper()}_CKPT", str(tmp_path / "p.npz"))
    state_dict = local.load_local_weights(name)
    assert ("aux_heads.tm.linear.weight" in state_dict) is ptm


def test_npz_is_found_in_the_checkpoint_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir = tmp_path / "alphafold2_4_ptm"
    model_dir.mkdir()
    np.savez(model_dir / "params_model_4_ptm.npz", **_arrays())
    monkeypatch.delenv("ALPHAFOLD2_4_PTM_CKPT", raising=False)
    monkeypatch.setenv("BIOIR_CHECKPOINTS", str(tmp_path))
    assert "aux_heads.tm.linear.weight" in local.load_local_weights("alphafold2_4_ptm")
    # Preserve the existing preference for a converted checkpoint when both are staged.
    converted = model_dir / "params_model_4_ptm.pt"
    converted.touch()
    assert local.resolve_cached_checkpoint("alphafold2_4_ptm") == str(converted)


@pytest.mark.parametrize("name", ["boltz-2", "alphafold2_multimer_1"])
def test_npz_is_only_a_checkpoint_for_af2_monomers(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / name / "statistics.npz"
    path.parent.mkdir()
    path.touch()
    monkeypatch.setenv("BIOIR_CHECKPOINTS", str(tmp_path))
    assert local.resolve_cached_checkpoint(name) is None
    with pytest.raises(ValueError, match="does not support .npz"):
        local.load_local_weights(name, cache_path=path)


@pytest.mark.parametrize("k", range(1, 6))
def test_ptm_weights_match_openfold_conversion(k: int) -> None:
    path, env = local._resolve_local_checkpoint(f"alphafold2_{k}_ptm")
    checkpoint = Path(path) if path else None
    if checkpoint is None or checkpoint.suffix != ".npz":
        pytest.skip(f"Set {env} to params_model_{k}_ptm.npz")
    assert checkpoint.is_file(), checkpoint
    reference = checkpoint.with_suffix(".pt")
    if not reference.is_file() and checkpoint.is_symlink():
        reference = checkpoint.resolve().with_suffix(".pt")
    if not reference.is_file():
        pytest.skip(f"Missing OpenFold conversion {reference}")
    actual = convert.load_alphafold2_jax_params(checkpoint)
    expected = torch.load(reference, map_location="cpu", weights_only=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
