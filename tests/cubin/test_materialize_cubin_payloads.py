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
"""Source-independent and adversarial tests for public CUBIN materialization."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import lzma
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MATERIALIZER_PATH = REPO_ROOT / "cpp" / "cmake" / "materialize_cubin_payloads.py"


def _load_materializer() -> ModuleType:
    spec = importlib.util.spec_from_file_location("bioir_test_materializer", MATERIALIZER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


materializer = _load_materializer()

FAMILIES = (
    "adaln_layernorm_sigmoid",
    "conditioned_transition_mlp",
    "dual_gemm_x0_x1",
    "dual_gemm_x_x",
    "gated_sigmoid",
    "outer_product_mean",
    "pair_weighted_averaging",
    "pairwise_attention",
    "transition_mlp",
    "transition_mlp_w_norm",
    "triangle_attention",
    "attn_epilogue",
    "trimul_kf_k1",
    "trimul_kf_k2",
    "trimul_kf_k3",
    "window_attention",
)
_BF16_ONLY_FAMILIES = {
    "conditioned_transition_mlp",
    "transition_mlp",
    "transition_mlp_w_norm",
    "trimul_kf_k1",
    "trimul_kf_k2",
    "trimul_kf_k3",
}
# Operand names, TMA rank (per operand where they differ), whether an epilogue tile is recorded,
# and threads per block, per native-SM90 family. The attention epilogue and transition MLP run one
# load and two compute warpgroups; the TriMul KF K1 and K3 mix rank-2 rows with rank-3
# channel-major buffers.
_SM90_LAUNCH_SHAPES = {
    "attn_epilogue": (("o", "g", "w", "z", "y", "d"), (4, 3, 2, 3, 3, 3), False, 384),
    "dual_gemm_x0_x1": (("x0", "x1", "w0", "w1", "output"), 2, True, 128),
    "dual_gemm_x_x": (("x0", "x1", "w0", "w1", "output"), 2, True, 128),
    "outer_product_mean": (("a", "a2", "b", "w"), (3, 4, 3, 2), False, 384),
    "pair_weighted_averaging": (("w", "v", "g", "wo"), (4, 4, 4, 2), False, 384),
    "pairwise_attention": (("q", "k", "v", "bias", "output"), 4, False, 128),
    "transition_mlp": (("x", "w1", "w2", "residual", "output"), 2, False, 384),
    "triangle_attention": (("q", "k", "v", "bias", "output"), 4, False, 128),
    "trimul_kf_k1": (("x", "w_proj", "w_gate", "a", "b"), (2, 2, 2, 3, 3), False, 512),
    "trimul_kf_k2": (("a", "b", "prod"), 3, False, 384),
    "trimul_kf_k3": (("prod", "x", "w_out", "w_gate", "output"), (3, 2, 2, 2, 2), False, 512),
}
# Operand names, TMA rank (per operand where they differ), whether cluster launch fields
# are recorded, and threads per block, per native-SM100 family. Dual GEMM, the outer product
# mean and the triangle attention epilogue run 2-SM UMMA on a CTA-pair cluster.
_SM100_LAUNCH_SHAPES = {
    "attn_epilogue": (("o", "g", "w", "z", "d"), (3, 3, 2, 3, 3), True, 512),
    "conditioned_transition_mlp": (("x", "w1", "w2", "output"), (2, 4, 2, 2), True, 512),
    "dual_gemm_x0_x1": (("x0", "x1", "w0", "w1", "residual", "output"), 2, True, 256),
    "dual_gemm_x_x": (("x", "w0", "w1", "output"), 2, True, 256),
    "gated_sigmoid": (("s", "weight"), 2, False, 576),
    "pairwise_attention": (("q", "k", "v", "bias", "output"), 4, False, 512),
    "transition_mlp": (("x", "w1", "w2"), (2, 4, 2), True, 512),
    "outer_product_mean": (("a", "b", "w", "output"), (4, 3, 2, 4), True, 352),
    "pair_weighted_averaging": (("w", "v"), (4, 5), True, 512),
    "triangle_attention": (("q", "k", "v", "bias", "output"), 4, False, 512),
}


def _stable_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _aliases(family: str) -> list[dict[str, object]]:
    return {
        "adaln_layernorm_sigmoid": [{"feature_dim": 128, "num_threads": 128}],
        "conditioned_transition_mlp": [
            {"width": 128, "hidden": 256, "is_three_way": False, "cond_stage": False, "samples": 0}
        ],
        "dual_gemm_x0_x1": [{"K": 64, "K1": 64, "N": 32, "has_bias": False, "fused_residual": False}],
        "dual_gemm_x_x": [{"N": 32, "bucket": 64}],
        "gated_sigmoid": [{"K": 64, "N": 32, "m_bucket": 0}],
        "outer_product_mean": [{"default_config": True}],
        "pair_weighted_averaging": [{"n_anchor": 64, "s_anchor": 128}],
        "pairwise_attention": [{"head_dim": 64, "packed": False}],
        "transition_mlp": [
            {
                "width": 64,
                "hidden": 128,
                "bucket": 256,
                "is_silu_gate": False,
                "has_bias": True,
                "has_mask": True,
                "has_residual": True,
            }
        ],
        "transition_mlp_w_norm": [{"width": 384, "hidden": 768, "is_silu_gate": False}],
        "triangle_attention": [{"head_dim": 64, "packed": False}],
        "attn_epilogue": [{"heads": 4, "head_dim": 32, "channels": 128, "has_bias": False, "has_output_gate": False}],
        "trimul_kf_k1": [{"C": 128, "D": 128, "bucket": 256}],
        "trimul_kf_k2": [{"D": 128, "bucket": 384, "outgoing": True}],
        "trimul_kf_k3": [{"C": 128, "D": 128, "bucket": 128, "residual": True}],
        "window_attention": [{"head_dim": 32, "n_queries": 32, "n_keys": 128}],
    }[family]


def _tma_descriptor(dtype: str, rank: int) -> dict[str, object]:
    return {
        "data_type": "bfloat16" if dtype == "bf16" else "float16",
        "rank": rank,
        "global_dim_order": list(reversed(range(rank))),
        "box_dims": [16] * rank,
        "element_strides": [1] * rank,
        "interleave": "none",
        "swizzle": "128b",
        "l2_promotion": "128b",
        "oob_fill": "none",
    }


def _sm90_launch(family: str, dtype: str) -> dict[str, object]:
    names, rank, epi_tile, threads = _SM90_LAUNCH_SHAPES[family]
    ranks = rank if isinstance(rank, tuple) else (rank,) * len(names)
    result: dict[str, object] = {
        "block_dims": [threads, 1, 1],
        "cluster_dims": [1, 1, 1],
        "cluster_scheduling_policy": "default",
        "tma_descriptors": {name: _tma_descriptor(dtype, r) for name, r in zip(names, ranks, strict=True)},
    }
    if epi_tile:
        result["epi_tile"] = [32, 32]
    return result


def _sm100_launch(family: str, dtype: str) -> dict[str, object]:
    names, rank, clusters, threads = _SM100_LAUNCH_SHAPES[family]
    ranks = rank if isinstance(rank, tuple) else (rank,) * len(names)
    result: dict[str, object] = {
        "block_dims": [threads, 1, 1],
        "tma_descriptors": {name: _tma_descriptor(dtype, r) for name, r in zip(names, ranks, strict=True)},
    }
    if clusters:
        result["cluster_dims"] = [2, 1, 1]
        result["cluster_scheduling_policy"] = "default"
    return result


_SM120_TMA = {
    "trimul_kf_k1": {"x": 3, "w_proj": 2, "w_gate": 2, "a": 3, "b": 3},
    "trimul_kf_k2": {"a": 3, "b": 3, "prod": 3},
    "trimul_kf_k3": {"prod": 3, "x": 3, "w_out": 2, "w_gate": 2, "output": 3},
}
_SM120_DUAL_GEMM_TMA = {
    "dual_gemm_x_x": ("dual_gemm_x_x_sm120_mask_ptr_v1", {"x": 2, "w0": 2, "w1": 2, "output": 2}),
    "dual_gemm_x0_x1": (
        "dual_gemm_x0_x1_sm120_residual_mask_ptr_v1",
        {"x0": 2, "x1": 2, "w0": 2, "w1": 2, "residual": 2, "output": 2},
    ),
}


def _metadata(family: str, dtype: str, kernel_sm: int) -> dict[str, object]:
    common: dict[str, object] = {
        "dynamic_smem_bytes": 4096,
        "non_portable_cluster_size_allowed": kernel_sm in {90, 100}
        and family not in {"adaln_layernorm_sigmoid", "transition_mlp_w_norm", "window_attention"},
    }
    concrete: dict[str, object]
    if family == "adaln_layernorm_sigmoid":
        concrete = {
            "dtype_name": dtype,
            "feature_dim": 128,
            "threads_per_row": 32,
            "num_threads": 128,
            "cluster_n": 1,
        }
    elif family == "gated_sigmoid":
        concrete = {
            "is_bfloat16": dtype == "bf16",
            "has_bias": False,
            "m_block_size": 64,
            "n_block_size": 64,
            "k_block_size": 32,
            "num_stages": 2,
            "raster_factor": 1,
            "num_threads": 128,
            "atom_layout_mnk": [2, 2, 1],
        }
        if kernel_sm == 100:
            concrete.update(
                m_block_size=128,
                num_threads=576,
                atom_layout_mnk=[1, 1, 1],
                sm100_launch=_sm100_launch(family, dtype),
            )
    elif family == "outer_product_mean":
        concrete = {
            "is_bfloat16": dtype == "bf16",
            "has_bias": False,
            "norm_before": True,
            "config_identity": "tile-64x64",
            "tile_i": 64,
            "tile_j": 64,
            "raster_factor": 1,
            "num_threads": 128,
        }
        if kernel_sm == 90:
            concrete.update(
                num_threads=384, c_z=256, tile_s=32, ptile=2, csplit=2, sm90_launch=_sm90_launch(family, dtype)
            )
        elif kernel_sm == 100:
            concrete.update(
                num_threads=352,
                tile_i=32,
                tile_j=4,
                c_z=128,
                tile_s=64,
                ptile=1,
                csplit=1,
                sm100_launch=_sm100_launch(family, dtype),
            )
        elif kernel_sm == 120:
            concrete.update(
                num_threads=256,
                tile_i=8,
                tile_j=8,
                raster_factor=8,
                c_z=128,
                tile_s=16,
                ptile=1,
                csplit=2,
                sm100_launch={
                    "block_dims": [256, 1, 1],
                    "cluster_dims": [1, 1, 1],
                    "cluster_scheduling_policy": "default",
                    "tma_descriptors": {
                        "a": _tma_descriptor(dtype, 4),
                        "a2": _tma_descriptor(dtype, 4),
                        "b": _tma_descriptor(dtype, 3),
                        "w": _tma_descriptor(dtype, 2),
                    },
                },
            )
    elif family == "pair_weighted_averaging":
        concrete = {
            "is_bfloat16": dtype == "bf16",
            "tile_i": 64,
            "tile_s": 32,
            "tile_j": 64,
            "num_threads": {90: 384, 100: 512}.get(kernel_sm, 128),
            "H": 8,
            "D": 32,
            "c_m": 64,
            "runtime_aliases": [{"n_anchor": 64, "s_anchor": 128}],
            "sm90_launch": _sm90_launch(family, dtype) if kernel_sm == 90 else None,
            # Omitted below SM100, and the cluster fields everywhere, so records published before them stay covered.
            **({"sm100_launch": _sm100_launch(family, dtype)} if kernel_sm == 100 else {}),
        }
    elif family in {"pairwise_attention", "triangle_attention"}:
        concrete = {
            "head_dim": 64,
            "bucket": 128,
            "is_bfloat16": dtype == "bf16",
            "packed_output": False,
            "sm90_launch": _sm90_launch(family, dtype) if kernel_sm == 90 else None,
            "sm100_launch": _sm100_launch(family, dtype) if kernel_sm == 100 else None,
        }
    elif family == "transition_mlp":
        concrete = {
            "width": 64,
            "hidden": 128,
            "bucket": 256,
            "is_bfloat16": dtype == "bf16",
            "is_silu_gate": False,
            "has_bias": True,
            "has_mask": True,
            "has_residual": True,
            "tile_m": 64 if kernel_sm == 120 else 128,
            "num_threads": 128 if kernel_sm == 120 else 384,
            "sm90_launch": _sm90_launch(family, dtype) if kernel_sm == 90 else None,
            **({"sm100_launch": _sm100_launch(family, dtype)} if kernel_sm == 100 else {}),
            **(
                {
                    "ctas_per_sm": 2,
                    "sm100_launch": {
                        "block_dims": [128, 1, 1],
                        "cluster_dims": [1, 1, 1],
                        "cluster_scheduling_policy": "default",
                        "tma_descriptors": {
                            name: _tma_descriptor(dtype, 2) for name in ("x", "w1", "w2", "residual", "output")
                        },
                    },
                }
                if kernel_sm == 120
                else {}
            ),
        }
    elif family == "trimul_kf_k1":
        concrete = {
            "is_bfloat16": dtype == "bf16",
            "C": 128,
            "D": 128,
            "kernel_variant": 1,
            "num_threads": 512,
            "sm90_launch": _sm90_launch(family, dtype) if kernel_sm == 90 else None,
        }
    elif family == "trimul_kf_k2":
        concrete = {
            "is_bfloat16": dtype == "bf16",
            "outgoing": True,
            "kernel_variant": 1,
            "tile_m": 128,
            "tile_n": 192,
            "cluster_m": 1,
            "defer_kmin": 0,
            "split_epi": False,
            "num_threads": 384,
            "sm90_launch": _sm90_launch(family, dtype) if kernel_sm == 90 else None,
        }
    elif family == "trimul_kf_k3":
        concrete = {
            "is_bfloat16": dtype == "bf16",
            "C": 128,
            "D": 128,
            "kernel_variant": 0,
            "residual": True,
            "num_threads": 512,
            "sm90_launch": _sm90_launch(family, dtype) if kernel_sm == 90 else None,
        }
    elif family == "dual_gemm_x_x":
        concrete = {
            "K": 64,
            "is_bfloat16": dtype == "bf16",
            "transpose_out": False,
            "has_bias": False,
            "has_mask": False,
            "tile_m": 64,
            "tile_n": 64,
            "tile_k": 32,
            "num_threads": 128,
            "raster_factor": 1,
            "runtime_aliases": [{"N": 32, "bucket": 64}],
            "sm90_launch": _sm90_launch(family, dtype) if kernel_sm == 90 else None,
            # Omitted below SM100 so the legacy records without the field stay covered.
            **({"sm100_launch": _sm100_launch(family, dtype)} if kernel_sm == 100 else {}),
        }
    elif family == "attn_epilogue":
        concrete = {
            "heads": 4,
            "head_dim": 32,
            "channels": 128,
            "is_bfloat16": dtype == "bf16",
            "has_bias": False,
            "has_output_gate": False,
            "tile_j": 64,
            "num_threads": 160 if kernel_sm == 120 else 384,
            "sm90_launch": _sm90_launch(family, dtype) if kernel_sm == 90 else None,
            **({"sm100_launch": _sm100_launch(family, dtype)} if kernel_sm == 100 else {}),
            **(
                {
                    "blocks_per_sm": 2,
                    "persistent": True,
                    "sm100_launch": {
                        "block_dims": [160, 1, 1],
                        "cluster_dims": [1, 1, 1],
                        "cluster_scheduling_policy": "default",
                        "tma_descriptors": {
                            name: _tma_descriptor(dtype, rank)
                            for name, rank in (("o", 3), ("g", 3), ("w", 2), ("z", 3), ("d", 3), ("y", 3))
                        },
                    },
                }
                if kernel_sm == 120
                else {}
            ),
        }
    elif family == "conditioned_transition_mlp":
        concrete = {
            "is_bfloat16": dtype == "bf16",
            "width": 128,
            "hidden": 256,
            "is_three_way": False,
            "cond_stage": False,
            "samples": 0,
            "tile_m": 256,
            "tile_atoms": 0,
            "num_threads": 512,
            **({"sm100_launch": _sm100_launch(family, dtype)} if kernel_sm == 100 else {}),
        }
    elif family == "transition_mlp_w_norm":
        concrete = {
            "is_bfloat16": dtype == "bf16",
            "width": 384,
            "hidden": 768,
            "num_threads": 256,
            "tile_m": 128,
        }
    elif family == "window_attention":
        concrete = {
            "is_bfloat16": dtype == "bf16",
            "head_dim": 32,
            "n_queries": 32,
            "n_keys": 128,
            "num_threads": 128 if kernel_sm in {90, 107, 120} else 64,
        }
    else:
        concrete = {
            "K": 64,
            "K1": 64,
            "N": 32,
            "bucket": 64,
            "is_bfloat16": dtype == "bf16",
            "has_bias": False,
            "fused_residual": False,
            "tile_m": 64,
            "tile_n": 64,
            "num_threads": 128,
            "raster_factor": 1,
            "sm90_launch": _sm90_launch(family, dtype) if kernel_sm == 90 else None,
            **({"sm100_launch": _sm100_launch(family, dtype)} if kernel_sm == 100 else {}),
        }
    if kernel_sm == 120 and family in _SM120_TMA:
        concrete.update(
            blocks_per_sm=2,
            sm100_launch={
                "block_dims": [concrete["num_threads"], 1, 1],
                "cluster_dims": [1, 1, 1],
                "cluster_scheduling_policy": "default",
                "tma_descriptors": {name: _tma_descriptor(dtype, r) for name, r in _SM120_TMA[family].items()},
            },
        )
        if family == "trimul_kf_k2":
            concrete.update(tile_k=32, stages=4, warp_m=2, warp_n=2, epi_n=32, epi_stages=2)
    elif kernel_sm == 120 and family in ("pairwise_attention", "triangle_attention"):
        concrete["sm100_launch"] = _sm100_launch(family, dtype)
    elif kernel_sm == 120 and family in _SM120_DUAL_GEMM_TMA:
        _, tma_ranks = _SM120_DUAL_GEMM_TMA[family]
        concrete.update(
            blocks_per_sm=1,
            epi_n=64,
            epi_stages=1,
            group_m=4,
            persistent=False,
            alias_sc=False,
            sm100_launch={
                "block_dims": [concrete["num_threads"], 1, 1],
                "cluster_dims": [1, 1, 1],
                "cluster_scheduling_policy": "default",
                "tma_descriptors": {name: _tma_descriptor(dtype, r) for name, r in tma_ranks.items()},
            },
        )
        if family == "dual_gemm_x0_x1":
            concrete.update(tile_k=64, fused_residual=True)
    return common | concrete


def _tar_bytes(
    members: list[tuple[str, bytes, bytes]],
    *,
    tar_format: int = tarfile.USTAR_FORMAT,
    trailing: bytes = b"",
) -> bytes:
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w", format=tar_format) as archive:
        for name, payload, member_type in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mode = 0o444
            info.uid = 0
            info.gid = 0
            info.mtime = 0
            info.uname = ""
            info.gname = ""
            info.type = member_type
            if member_type == tarfile.SYMTYPE:
                info.linkname = "target"
                info.size = 0
                archive.addfile(info)
            else:
                archive.addfile(info, io.BytesIO(payload))
    return output.getvalue() + trailing


def _xz_bytes(tar_bytes: bytes) -> bytes:
    return lzma.compress(
        tar_bytes,
        format=lzma.FORMAT_XZ,
        check=lzma.CHECK_CRC64,
        filters=[{"id": lzma.FILTER_LZMA2, "preset": 6, "dict_size": 8 * 1024 * 1024}],
    )


def _write_case(
    root: Path,
    family: str,
    *,
    image: bytes | None = None,
    indexed_image: bytes | None = None,
    kernel_sm: int = 80,
    target_sm: int | None = None,
    dtype: str | None = None,
    launch_abi: str | None = None,
    archive_name: str | None = None,
    member_type: bytes = tarfile.REGTYPE,
    duplicate_member: bool = False,
    tar_format: int = tarfile.USTAR_FORMAT,
    trailing_tar: bytes = b"",
    nonzero_padding: bool = False,
) -> Path:
    image = image if image is not None else b"\x7fELF" + family.encode()
    indexed_image = indexed_image if indexed_image is not None else image
    image_hash = hashlib.sha256(indexed_image).hexdigest()
    if target_sm is None:
        target_sm = kernel_sm if kernel_sm in {90, 100, 120} else 80
    target_arch = f"sm_{target_sm}a" if target_sm in {90, 100, 103, 120} else "sm_80"
    if dtype is None:
        dtype = "fp32" if family == "adaln_layernorm_sigmoid" else "bf16" if family in _BF16_ONLY_FAMILIES else "fp16"
    identity_spec = {"family_case": family, "kernel_sm": kernel_sm}
    canonical = {
        "registry_version": 2,
        "family": family,
        "target_sm": target_sm,
        "dtype": dtype,
        "spec": identity_spec,
    }
    variant_id = hashlib.sha256(_stable_json(canonical)).hexdigest()[:20]
    member_name = archive_name or f"objects/{image_hash}.cubin"
    members = [(member_name, image, member_type)]
    if duplicate_member:
        members.append((member_name, image, member_type))
    raw_tar = _tar_bytes(members, tar_format=tar_format, trailing=trailing_tar)
    if nonzero_padding:
        raw_tar = raw_tar[: 512 + len(image)] + b"x" + raw_tar[513 + len(image) :]
    compressed = _xz_bytes(raw_tar)
    pack_hash = hashlib.sha256(compressed).hexdigest()
    cubins = root / f"cutedsl_{family}" / "cubins"
    packs = cubins / "packs"
    packs.mkdir(parents=True)
    pack_name = f"{family}_{target_arch.replace('_', '')}_{pack_hash}.tar.xz"
    (packs / pack_name).write_bytes(compressed)
    symbol = f"k{hashlib.sha256(family.encode()).hexdigest()}"
    symbol_id = hashlib.sha256(_stable_json(symbol)).hexdigest()
    metadata = _metadata(family, dtype, kernel_sm)
    sm90_launch = metadata.pop("sm90_launch", None)
    sm90_launches = {}
    executable = {
        "image_sha256": image_hash,
        "image_size": len(indexed_image),
        "target_sm": target_sm,
        "target_arch": target_arch,
        "kernel_sm": kernel_sm,
        "launch_abi": launch_abi or f"{family}_sm{kernel_sm}",
        "dtype": dtype,
        "kernel_symbol": symbol_id,
        "dynamic_smem_bytes": metadata.pop("dynamic_smem_bytes"),
    }
    nonportable = metadata.pop("non_portable_cluster_size_allowed")
    if nonportable:
        executable["non_portable_cluster_size_allowed"] = True
    if sm90_launch is not None:
        launch_id = hashlib.sha256(_stable_json(sm90_launch)).hexdigest()
        sm90_launches[launch_id] = sm90_launch
        executable["sm90_launch"] = launch_id
    metadata.pop("is_bfloat16", None)
    metadata.pop("dtype_name", None)
    executable_id = hashlib.sha256(_stable_json(executable)).hexdigest()
    variant = {"variant_id": variant_id, "executable": executable_id, "runtime_metadata": metadata}
    shards = {
        digit: {"kernel_symbols": {}, "sm90_launches": {}, "executables": {}, "variants": []}
        for digit in "0123456789abcdef"
    }
    shards[symbol_id[0]]["kernel_symbols"][symbol_id] = symbol
    for launch_id, launch in sm90_launches.items():
        shards[launch_id[0]]["sm90_launches"][launch_id] = launch
    shards[executable_id[0]]["executables"][executable_id] = executable
    shards[variant_id[0]]["variants"].append(variant)
    shard_records = {}
    records = cubins / "records"
    records.mkdir()
    for digit, shard in shards.items():
        shard_bytes = json.dumps(shard, indent=2, sort_keys=True).encode() + b"\n"
        shard_hash = hashlib.sha256(shard_bytes).hexdigest()
        (records / f"{digit}_{shard_hash}.json").write_bytes(shard_bytes)
        shard_records[digit] = {"sha256": shard_hash, "size": len(shard_bytes)}
    index = {
        "format": "bioir-cubin-pack-v2",
        "family": family,
        "registry_version": 2,
        "compile_fingerprint": "1" * 64,
        "toolchain": {
            "nvidia-cutlass-dsl": "4.5.2",
            "compile_environment": f"sha256:{'2' * 64}",
        },
        "packs": {
            target_arch: {
                "sha256": pack_hash,
                "size": len(compressed),
            }
        },
        "shards": shard_records,
    }
    index_path = cubins / "index.json"
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    return index_path


def _pack_for_index(index_path: Path) -> Path:
    index = json.loads(index_path.read_text())
    target_arch, pack = next(iter(index["packs"].items()))
    return index_path.parent / "packs" / (f"{index['family']}_{target_arch.replace('_', '')}_{pack['sha256']}.tar.xz")


@pytest.mark.parametrize("family", FAMILIES)
def test_materializes_every_family_registry_shape(tmp_path: Path, family: str) -> None:
    index = _write_case(tmp_path / "source", family)
    result = materializer.materialize([(family, index)], tmp_path / "build")

    assert result.output_dir == tmp_path / "build" / result.fingerprint
    assert len(result.fingerprint) == 64
    assert (result.output_dir / "materialization.json").is_file()
    assert len(list(result.output_dir.glob("cubin_payloads_?.S"))) == 16
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert "struct RegistryView" in header
    assert "RegistryView registry() noexcept;" in header
    assert "RegistryView registry() noexcept" in source
    assert "CubinImage const kImages[]" in source
    if family == "dual_gemm_x_x":
        # The synthetic record deliberately omits this newly added axis. Its
        # successful materialization proves the legacy corpus defaults to the
        # sigmoid image, while the generated registry always exposes the field
        # the current launcher selects on.
        assert "bool is_silu_gate;" in header
    if family == "adaln_layernorm_sigmoid":
        # The legacy corpus contains only LayerNorm images and predates the
        # explicit norm axis.
        assert "bool is_rms_norm;" in header
    if family == "transition_mlp":
        # The synthetic record omits the 3-way SwiGLU axis, as every image
        # published before it does.
        assert "bool is_three_way;" in header
    if family == "transition_mlp_w_norm":
        # The synthetic record omits the activation, the CTAs per SM, the
        # launch layouts and the persistent image, as every image of the first
        # launch ABI does.
        assert "bool is_silu_gate;" in header and "std::uint32_t ctas_per_sm;" in header
        assert "std::uint32_t layouts;" in header and "bool is_persistent;" in header
    assert '"label"' not in index.read_text()
    assert all('"label"' not in path.read_text() for path in (index.parent / "records").glob("*.json"))
    objects = list((result.output_dir / "objects").glob("*.cubin"))
    assert len(objects) == 1 and objects[0].read_bytes().startswith(b"\x7fELF")


def test_dual_gemm_x_x_gate_is_a_distinct_runtime_key(tmp_path: Path) -> None:
    family = "dual_gemm_x_x"
    index = _write_case(tmp_path / "source", family)

    def add_silu_variant(value: dict[str, object]) -> None:
        variants = value["variants"]
        assert isinstance(variants, list)
        silu = json.loads(json.dumps(variants[0]))
        silu["runtime_metadata"]["is_silu_gate"] = True
        silu["variant_id"] = hashlib.sha256(b"silu").hexdigest()[:20]
        variants.append(silu)
        variants.sort(key=lambda variant: variant["variant_id"])

    _mutate_records(index, add_silu_variant)
    result = materializer.materialize([(family, index)], tmp_path / "build")

    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert source.count('"dual_gemm_x_x_sm80"') == 2


def test_transition_mlp_three_way_swiglu_is_a_distinct_runtime_key(tmp_path: Path) -> None:
    family = "transition_mlp"
    index = _write_case(tmp_path / "source", family)

    def add_three_way_variant(value: dict[str, object]) -> None:
        variants = value["variants"]
        assert isinstance(variants, list)
        two_way = variants[0]
        two_way["runtime_metadata"]["is_silu_gate"] = True
        three_way = json.loads(json.dumps(two_way))
        three_way["runtime_metadata"]["is_three_way"] = True
        three_way["variant_id"] = hashlib.sha256(b"three-way").hexdigest()[:20]
        variants.append(three_way)

    _mutate_records(index, add_three_way_variant)
    result = materializer.materialize([(family, index)], tmp_path / "build")

    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert source.count('"transition_mlp_sm80"') == 2


@pytest.mark.parametrize(
    ("launch_abi", "kernel_sm", "both_states"),
    [("transition_mlp_sm100_mask_ptr_v1", 100, True), ("transition_mlp_sm90_v1", 90, False)],
    ids=["mask-pointer", "compile-time-mask"],
)
def test_transition_mlp_mask_pointer_images_claim_both_mask_states(
    tmp_path: Path, launch_abi: str, kernel_sm: int, both_states: bool
) -> None:
    """A transition MLP image on the mask-pointer ABI runs masked and unmasked calls, so an image of the other mask state
    beside it claims a runtime key it already holds; on a compile-time-mask ABI the two images are distinct."""
    family = "transition_mlp"
    index = _write_case(tmp_path / "source", family, kernel_sm=kernel_sm, launch_abi=launch_abi)

    def add_mask_twin(value: dict[str, object]) -> None:
        variants = value["variants"]
        assert isinstance(variants, list)
        twin = json.loads(json.dumps(variants[0]))
        twin["runtime_metadata"]["has_mask"] = not twin["runtime_metadata"]["has_mask"]
        twin["variant_id"] = hashlib.sha256(b"mask-twin").hexdigest()[:20]
        variants.append(twin)

    _mutate_records(index, add_mask_twin)
    if both_states:
        with pytest.raises(materializer.MaterializationError, match="runtime key"):
            materializer.materialize([(family, index)], tmp_path / "build")
        return
    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert source.count(f'"{launch_abi}"') == 2


def test_adaln_norm_kind_is_a_distinct_runtime_key(tmp_path: Path) -> None:
    family = "adaln_layernorm_sigmoid"
    index = _write_case(tmp_path / "source", family)

    def add_rms_norm_variant(value: dict[str, object]) -> None:
        variants = value["variants"]
        assert isinstance(variants, list)
        rms_norm = json.loads(json.dumps(variants[0]))
        rms_norm["runtime_metadata"]["is_rms_norm"] = True
        rms_norm["variant_id"] = hashlib.sha256(b"rms-norm").hexdigest()[:20]
        variants.append(rms_norm)
        variants.sort(key=lambda variant: variant["variant_id"])

    _mutate_records(index, add_rms_norm_variant)
    result = materializer.materialize([(family, index)], tmp_path / "build")

    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert source.count('"adaln_layernorm_sigmoid_sm80"') == 2


def test_triangle_scheduler_key(tmp_path: Path) -> None:
    family = "triangle_attention"
    index = _write_case(tmp_path / "source", family, kernel_sm=100)

    def add_scheduler_variant(value: dict[str, object]) -> None:
        variants = value["variants"]
        assert isinstance(variants, list)
        dynamic = json.loads(json.dumps(variants[0]))
        dynamic["runtime_metadata"]["kernel_variant"] = 1
        dynamic["runtime_metadata"]["scheduler_variants"] = True
        dynamic["variant_id"] = hashlib.sha256(b"triangle-dynamic").hexdigest()[:20]
        variants.append(dynamic)
        variants.sort(key=lambda variant: variant["variant_id"])

    _mutate_records(index, add_scheduler_variant)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert "std::int32_t kernel_variant;" in header
    assert "bool scheduler_variants;" in header
    assert source.count('"triangle_attention_sm100"') == 2


def test_sm90_registry_renders_tma_metadata(tmp_path: Path) -> None:
    family = "triangle_attention"
    index = _write_case(tmp_path / "source", family, kernel_sm=90)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "CU_TENSOR_MAP_DATA_TYPE_FLOAT16" in source
    assert "CU_TENSOR_MAP_SWIZZLE_128B" in source
    assert "CU_CLUSTER_SCHEDULING_POLICY_DEFAULT" in source


def test_sm90_registry_renders_mixed_rank_operands(tmp_path: Path) -> None:
    family = "attn_epilogue"
    index = _write_case(tmp_path / "source", family, kernel_sm=90)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert all(f"  TmaDescriptorInfo {name};" in header for name in ("o", "g", "w", "z", "y", "d"))
    assert "  SM90LaunchInfo sm90;" in header
    for rank in (4, 3, 2, 3, 3, 3):
        assert f"    {rank}U," in source


def test_sm90_rejects_an_operand_with_another_rank(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    family = "attn_epilogue"
    names, _, epi_tile, threads = _SM90_LAUNCH_SHAPES[family]
    monkeypatch.setitem(_SM90_LAUNCH_SHAPES, family, (names, (4, 3, 3, 3, 3, 3), epi_tile, threads))
    index = _write_case(tmp_path / "source", family, kernel_sm=90)

    with pytest.raises(materializer.MaterializationError, match=r"tma_descriptors\.w\.rank must be 2"):
        materializer.verify_packs([(family, index)])


def test_sm90_outer_product_mean_takes_either_rank_for_a(tmp_path: Path) -> None:
    """The a and a2 maps lower to rank 3 without a C split and to rank 4 with one."""
    family = "outer_product_mean"
    index = _write_case(tmp_path / "source", family, kernel_sm=90)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert all(f"  TmaDescriptorInfo {name};" in header for name in ("a", "a2", "b", "w"))
    for rank in (3, 4, 3, 2):
        assert f"    {rank}U," in source


def test_sm90_outer_product_mean_rejects_a_rank_outside_its_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    family = "outer_product_mean"
    names, _, epi_tile, threads = _SM90_LAUNCH_SHAPES[family]
    monkeypatch.setitem(_SM90_LAUNCH_SHAPES, family, (names, (2, 4, 3, 2), epi_tile, threads))
    index = _write_case(tmp_path / "source", family, kernel_sm=90)

    with pytest.raises(materializer.MaterializationError, match=r"tma_descriptors\.a\.rank must be one of \[3, 4\]"):
        materializer.verify_packs([(family, index)])


@pytest.mark.parametrize("family", ["pair_weighted_averaging", "trimul_kf_k1", "trimul_kf_k3"])
def test_sm90_registry_renders_per_operand_tma_ranks(tmp_path: Path, family: str) -> None:
    """A family mixing rank-2, rank-3, or rank-4 TMA maps records each operand's own rank."""
    index = _write_case(tmp_path / "source", family, kernel_sm=90)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    names, ranks, _, _ = _SM90_LAUNCH_SHAPES[family]
    rendered = [int(line.strip().rstrip("U,")) for line in source.splitlines() if line.strip() in {"2U,", "3U,", "4U,"}]
    assert rendered == list(ranks)
    expected_dtype = (
        "CU_TENSOR_MAP_DATA_TYPE_BFLOAT16" if family in _BF16_ONLY_FAMILIES else "CU_TENSOR_MAP_DATA_TYPE_FLOAT16"
    )
    assert expected_dtype in source


@pytest.mark.parametrize("family", sorted(_SM120_TMA))
def test_sm120_trimul_registry_uses_its_native_abi(tmp_path: Path, family: str) -> None:
    abi = f"{family}_sm120_v1"
    index = _write_case(tmp_path / "source", family, kernel_sm=120, launch_abi=abi)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert f'"{abi}"' in source
    assert source.count("CU_TENSOR_MAP_DATA_TYPE_BFLOAT16") == len(_SM120_TMA[family])


def test_sm120_e4m3_registries_render_uint8_operand_maps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SM120 E4M3 variants for K1, K2, and transition_mlp_w_norm encode uint8 TMA maps for their byte operands."""
    base_meta = _metadata

    def k1_e4m3(family: str, dtype: str, kernel_sm: int) -> dict:
        md = base_meta(family, dtype, kernel_sm)
        md["planes_e4m3"] = True
        for name in ("w_proj", "w_gate", "a", "b"):
            md["sm100_launch"]["tma_descriptors"][name]["data_type"] = "uint8"
        return md

    monkeypatch.setattr(sys.modules[__name__], "_metadata", k1_e4m3)
    idx_k1 = _write_case(tmp_path / "k1_src", "trimul_kf_k1", kernel_sm=120, launch_abi="trimul_kf_k1_sm120_v1")
    src_k1 = (
        materializer.materialize([("trimul_kf_k1", idx_k1)], tmp_path / "k1_bld").output_dir
        / "trimul_kf_k1_registry.cpp"
    ).read_text()
    assert src_k1.count("CU_TENSOR_MAP_DATA_TYPE_UINT8") == 4
    assert src_k1.count("CU_TENSOR_MAP_DATA_TYPE_BFLOAT16") == 1

    def k2_e4m3(family: str, dtype: str, kernel_sm: int) -> dict:
        md = base_meta(family, dtype, kernel_sm)
        md["ab_e4m3"] = True
        md["group_m"] = 4
        for name in ("a", "b"):
            md["sm100_launch"]["tma_descriptors"][name]["data_type"] = "uint8"
        return md

    monkeypatch.setattr(sys.modules[__name__], "_metadata", k2_e4m3)
    idx_k2 = _write_case(tmp_path / "k2_src", "trimul_kf_k2", kernel_sm=120, launch_abi="trimul_kf_k2_sm120_v1")
    src_k2 = (
        materializer.materialize([("trimul_kf_k2", idx_k2)], tmp_path / "k2_bld").output_dir
        / "trimul_kf_k2_registry.cpp"
    ).read_text()
    assert src_k2.count("CU_TENSOR_MAP_DATA_TYPE_UINT8") == 2
    assert src_k2.count("CU_TENSOR_MAP_DATA_TYPE_BFLOAT16") == 1
    assert "    4U,\n" in src_k2

    def trans_e4m3(family: str, dtype: str, kernel_sm: int) -> dict:
        md = _normalized_transition_blackwell_metadata(False)
        md["ab_e4m3"] = True
        md["non_portable_cluster_size_allowed"] = False
        md["sm100_launch"]["cluster_dims"] = [1, 1, 1]
        md["sm100_launch"]["tma_descriptors"]["output"] = {
            "rank": 2,
            "data_type": "bfloat16",
            "swizzle": "128b",
            "l2_promotion": "128b",
            "interleave": "none",
            "oob_fill": "none",
            "global_dim_order": [0, 1],
            "element_strides": [1, 1],
            "box_dims": [64, 64],
        }
        for name in ("w1", "w2"):
            md["sm100_launch"]["tma_descriptors"][name] = {
                **md["sm100_launch"]["tma_descriptors"][name],
                "rank": 2,
                "data_type": "uint8",
                "global_dim_order": [0, 1],
                "element_strides": [1, 1],
                "box_dims": [128, 64],
            }
        return md

    monkeypatch.setattr(sys.modules[__name__], "_metadata", trans_e4m3)
    idx_tr = _write_case(
        tmp_path / "tr_src", "transition_mlp_w_norm", kernel_sm=120, launch_abi="transition_mlp_w_norm_sm120_v1"
    )
    src_tr = (
        materializer.materialize([("transition_mlp_w_norm", idx_tr)], tmp_path / "tr_bld").output_dir
        / "transition_mlp_w_norm_registry.cpp"
    ).read_text()
    assert src_tr.count("CU_TENSOR_MAP_DATA_TYPE_UINT8") == 2
    assert src_tr.count("CU_TENSOR_MAP_DATA_TYPE_BFLOAT16") == 2

    def k3_e4m3(family: str, dtype: str, kernel_sm: int) -> dict:
        md = base_meta(family, dtype, kernel_sm)
        md["e4m3"] = True
        for name in ("w_out", "w_gate"):
            md["sm100_launch"]["tma_descriptors"][name]["data_type"] = "uint8"
        return md

    monkeypatch.setattr(sys.modules[__name__], "_metadata", k3_e4m3)
    idx_k3 = _write_case(tmp_path / "k3_src", "trimul_kf_k3", kernel_sm=120, launch_abi="trimul_kf_k3_sm120_v1")
    src_k3 = (
        materializer.materialize([("trimul_kf_k3", idx_k3)], tmp_path / "k3_bld").output_dir
        / "trimul_kf_k3_registry.cpp"
    ).read_text()
    assert src_k3.count("CU_TENSOR_MAP_DATA_TYPE_UINT8") == 2
    assert src_k3.count("CU_TENSOR_MAP_DATA_TYPE_BFLOAT16") == 3


@pytest.mark.parametrize(
    ("family", "abi"),
    [
        ("pairwise_attention", "pairwise_attention_sm120_nullable_lse_v1"),
        ("triangle_attention", "triangle_attention_sm120_nullable_lse_v1"),
    ],
)
def test_sm120_attention_registry_uses_its_native_abi(tmp_path: Path, family: str, abi: str) -> None:
    index = _write_case(tmp_path / "source", family, kernel_sm=120, launch_abi=abi)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert f'"{abi}"' in source
    assert source.count("CU_TENSOR_MAP_DATA_TYPE_FLOAT16") == 5


def test_sm120_trimul_rejects_cluster_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_metadata = _metadata

    def with_pair(family: str, dtype: str, kernel_sm: int) -> dict:
        metadata = make_metadata(family, dtype, kernel_sm)
        metadata["sm100_launch"]["cluster_dims"] = [2, 1, 1]
        return metadata

    monkeypatch.setattr(sys.modules[__name__], "_metadata", with_pair)
    family = "trimul_kf_k2"
    index = _write_case(tmp_path, family, kernel_sm=120)
    with pytest.raises(materializer.MaterializationError, match="single-CTA SM120"):
        materializer.verify_packs([(family, index)])


@pytest.mark.parametrize("family", sorted(_SM120_DUAL_GEMM_TMA))
@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_sm120_dual_gemm_registry_uses_its_native_abi(tmp_path: Path, family: str, dtype: str) -> None:
    abi, tma_ranks = _SM120_DUAL_GEMM_TMA[family]
    index = _write_case(tmp_path / "source", family, dtype=dtype, kernel_sm=120, target_sm=120, launch_abi=abi)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    expected_dtype = "CU_TENSOR_MAP_DATA_TYPE_BFLOAT16" if dtype == "bf16" else "CU_TENSOR_MAP_DATA_TYPE_FLOAT16"
    assert f'"{abi}"' in source
    assert source.count(expected_dtype) == len(tma_ranks)


@pytest.mark.parametrize("family", sorted(_SM120_DUAL_GEMM_TMA))
def test_sm120_dual_gemm_rejects_cluster_pair(tmp_path: Path, family: str, monkeypatch: pytest.MonkeyPatch) -> None:
    make_metadata = _metadata

    def with_pair(fam: str, dtype: str, kernel_sm: int) -> dict:
        metadata = make_metadata(fam, dtype, kernel_sm)
        metadata["sm100_launch"]["cluster_dims"] = [2, 1, 1]
        return metadata

    monkeypatch.setattr(sys.modules[__name__], "_metadata", with_pair)
    abi, _ = _SM120_DUAL_GEMM_TMA[family]
    index = _write_case(tmp_path, family, kernel_sm=120, target_sm=120, launch_abi=abi)
    with pytest.raises(materializer.MaterializationError, match="single-CTA SM120"):
        materializer.verify_packs([(family, index)])


@pytest.mark.parametrize("tile_k", [None, 0], ids=["missing", "zero"])
def test_sm120_dual_gemm_x0_x1_rejects_non_positive_tile_k(
    tmp_path: Path, tile_k: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_metadata = _metadata

    def with_bad_tile_k(fam: str, dtype: str, kernel_sm: int) -> dict:
        metadata = make_metadata(fam, dtype, kernel_sm)
        if tile_k is None:
            metadata.pop("tile_k", None)
        else:
            metadata["tile_k"] = tile_k
        return metadata

    monkeypatch.setattr(sys.modules[__name__], "_metadata", with_bad_tile_k)
    abi, _ = _SM120_DUAL_GEMM_TMA["dual_gemm_x0_x1"]
    index = _write_case(tmp_path, "dual_gemm_x0_x1", kernel_sm=120, target_sm=120, launch_abi=abi)
    with pytest.raises(materializer.MaterializationError, match="tile_k"):
        materializer.verify_packs([("dual_gemm_x0_x1", index)])


def test_window_attention_sm90_registry_has_no_tma_metadata(tmp_path: Path) -> None:
    """The cp.async + WGMMA image takes raw pointers and strides, so its record carries no SM90 launch info."""
    family = "window_attention"
    index = _write_case(tmp_path / "source", family, kernel_sm=90)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "SM90LaunchInfo" not in header
    assert "TmaDescriptorInfo" not in header
    assert '"window_attention_sm90"' in source
    assert "    128U,\n" in source


def test_window_attention_sm120_registry_has_no_tma_metadata(tmp_path: Path) -> None:
    """The SM120 launcher encodes its five TMA descriptors at launch time, so its record carries no TMA metadata."""
    family = "window_attention"
    index = _write_case(tmp_path / "source", family, kernel_sm=120, launch_abi="window_attention_sm120_v1")
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "SM90LaunchInfo" not in header
    assert "SM100LaunchInfo" not in header
    assert "TmaDescriptorInfo" not in header
    assert '"window_attention_sm120_v1"' in source
    assert "    128U,\n" in source


def test_transition_mlp_w_norm_sm90_registry_has_no_tma_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The image bulk-copies from raw addresses, so its record carries its shape, activation, launch geometry and
    launch layouts, no maps."""
    family = "transition_mlp_w_norm"
    base = _metadata
    monkeypatch.setattr(
        sys.modules[__name__],
        "_metadata",
        lambda *args: {**base(*args), "is_silu_gate": True, "ctas_per_sm": 2, "layouts": 0x100, "is_persistent": True},
    )
    index = _write_case(tmp_path / "source", family, kernel_sm=90)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "SM90LaunchInfo" not in header
    assert "SM100LaunchInfo sm100;" in header
    assert "TmaDescriptorInfo x;" in header and "TmaDescriptorInfo w1;" in header
    assert "TmaDescriptorInfo w2;" in header
    assert "CU_TENSOR_MAP_DATA_TYPE_BFLOAT16" not in source
    assert (
        "  std::int32_t width;\n  std::int32_t hidden;\n  bool is_silu_gate;\n  std::uint32_t num_threads;\n"
        "  std::uint32_t tile_m;\n  std::uint32_t ctas_per_sm;\n  std::uint32_t layouts;\n  bool is_persistent;\n"
        "  bool ab_e4m3;\n"
    ) in header
    assert '"transition_mlp_w_norm_sm90"' in source
    assert (
        "    true,\n    384,\n    768,\n    true,\n    256U,\n    128U,\n    2U,\n    256U,\n    true,\n    false,\n    {},\n"
        in source
    )


def _normalized_transition_blackwell_metadata(is_silu_gate: bool) -> dict[str, object]:
    """The two activation descriptor groups, independent of the private builder."""
    width, hidden = (128, 512) if is_silu_gate else (384, 768)
    boxes = {
        "x": [64, 128],
        "w1": [64, 64, 1, 1] if is_silu_gate else [64, 32, 1],
        "w2": [64, min(width, 128) // 2],
    }
    descriptors = {
        name: {
            **_tma_descriptor("bf16", len(box)),
            "global_dim_order": list(range(len(box))),
            "box_dims": box,
        }
        for name, box in boxes.items()
    }
    return {
        "dynamic_smem_bytes": 4096,
        "non_portable_cluster_size_allowed": True,
        "is_bfloat16": True,
        "width": width,
        "hidden": hidden,
        "is_silu_gate": is_silu_gate,
        "num_threads": 512,
        "tile_m": 256,
        "ctas_per_sm": 1,
        "layouts": 1 << 16,
        "is_persistent": False,
        "sm100_launch": {
            "block_dims": [512, 1, 1],
            "cluster_dims": [2, 1, 1],
            "cluster_scheduling_policy": "default",
            "tma_descriptors": descriptors,
        },
    }


@pytest.mark.parametrize("target_sm", (100, 103))
@pytest.mark.parametrize("is_silu_gate", (False, True), ids=("relu", "swiglu"))
def test_transition_mlp_w_norm_blackwell_registry_keeps_activation_descriptor_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_sm: int, is_silu_gate: bool
) -> None:
    """Native target images retain two-CTA rank-3 ReLU or rank-4 SwiGLU W1 maps."""
    family = "transition_mlp_w_norm"
    metadata = _normalized_transition_blackwell_metadata(is_silu_gate)
    monkeypatch.setattr(sys.modules[__name__], "_metadata", lambda *_args: metadata.copy())
    index = _write_case(tmp_path / "source", family, kernel_sm=100, target_sm=target_sm)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "SM90LaunchInfo" not in header
    assert "SM100LaunchInfo sm100;" in header
    assert "std::uint32_t cluster_dims[3];" in header
    assert "TmaDescriptorInfo x;" in header
    assert "TmaDescriptorInfo w1;" in header
    assert "TmaDescriptorInfo w2;" in header
    assert source.count("CU_TENSOR_MAP_DATA_TYPE_BFLOAT16") == 3
    assert "{512U, 1U, 1U}" in source and "{2U, 1U, 1U}" in source
    assert "CU_CLUSTER_SCHEDULING_POLICY_DEFAULT" in source
    assert ("{64U, 64U, 1U, 1U, 1U}" if is_silu_gate else "{64U, 32U, 1U, 1U, 1U}") in source
    assert f"      {target_sm},\n      100,\n" in source
    assert '"transition_mlp_w_norm_sm100"' in source


@pytest.mark.parametrize("samples", (0, 5))
def test_conditioned_transition_registry_keeps_row_and_sample_major_maps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, samples: int
) -> None:
    """A sample-major image maps x and the output as rank-3 [atoms, C, samples] boxes, a row-tiled one as rank 2;
    both land in the same four-map launch record."""
    family = "conditioned_transition_mlp"
    rows = {**_tma_descriptor("bf16", 3), "global_dim_order": [1, 0, 2], "box_dims": [64, 24, 1]}
    if not samples:
        rows = {**_tma_descriptor("bf16", 2), "global_dim_order": [1, 0], "box_dims": [64, 128]}
    metadata = _metadata(family, "bf16", 100)
    metadata.update(samples=samples, cond_stage=bool(samples), tile_atoms=48 if samples else 0)
    metadata["sm100_launch"]["tma_descriptors"].update(x=rows, output=rows)
    monkeypatch.setattr(sys.modules[__name__], "_metadata", lambda *_args: metadata.copy())
    index = _write_case(tmp_path / "source", family, kernel_sm=100)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    for operand in ("x", "w1", "w2", "output"):
        assert f"TmaDescriptorInfo {operand};" in header
    assert "bool is_three_way;" in header and "bool cond_stage;" in header and "std::uint32_t samples;" in header
    assert source.count("CU_TENSOR_MAP_DATA_TYPE_BFLOAT16") == 4
    assert ("{64U, 24U, 1U, 1U, 1U}" if samples else "{64U, 128U, 1U, 1U, 1U}") in source
    # Legacy SM100 records omit stage/variant/tile_n/tile_k/blocks_per_sm/is_persistent; stage defaults to 0.
    assert "    512U,\n    0U,\n    0U,\n    0U,\n    0U,\n    1U,\n    false,\n" in source


_SM120_CONDITIONED_TRANSITION_STAGES = [
    (0, "conditioned_transition_mlp_sm120_v1", ("x", "w1", "w2", "output"), 50176),
    (1, "conditioned_transition_mlp_sm120_stage0_v1", (), 0),
    (2, "conditioned_transition_mlp_sm120_stage1_v1", ("x", "w1", "output"), 82944),
    (3, "conditioned_transition_mlp_sm120_stage2_v1", ("x", "w2", "output"), 91136),
]


def _conditioned_transition_sm120_metadata(stage: int, operands: tuple[str, ...], smem_bytes: int) -> dict[str, object]:
    tma_2d = {**_tma_descriptor("bf16", 2), "global_dim_order": [1, 0], "box_dims": [64, 64]}
    return {
        "dynamic_smem_bytes": smem_bytes,
        "non_portable_cluster_size_allowed": False,
        "is_bfloat16": True,
        "width": 128 if stage == 0 else 768,
        "hidden": 256 if stage == 0 else 1536,
        "is_three_way": False,
        "cond_stage": False,
        "samples": 0,
        "tile_m": 8 if stage == 1 else 64,
        "tile_atoms": 8 if stage == 1 else 0,
        "num_threads": 256,
        "stage": stage,
        "variant": 0,
        "tile_n": 0 if stage in (0, 1) else 64,
        "tile_k": 0 if stage in (0, 1) else 64,
        "blocks_per_sm": 2,
        "is_persistent": stage != 0,
        "sm100_launch": {
            "block_dims": [256, 1, 1],
            "cluster_dims": [1, 1, 1],
            "cluster_scheduling_policy": "default",
            "tma_descriptors": {name: dict(tma_2d) for name in operands},
        },
    }


@pytest.mark.parametrize(("stage", "launch_abi", "operands", "smem_bytes"), _SM120_CONDITIONED_TRANSITION_STAGES)
def test_conditioned_transition_sm120_stages_materialize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: int,
    launch_abi: str,
    operands: tuple[str, ...],
    smem_bytes: int,
) -> None:
    """Every SM120 conditioned transition ABI (single kernel and 3-stage pipeline) validates and materializes."""
    family = "conditioned_transition_mlp"
    metadata = _conditioned_transition_sm120_metadata(stage, operands, smem_bytes)
    monkeypatch.setattr(sys.modules[__name__], "_metadata", lambda *_args: metadata.copy())
    index = _write_case(tmp_path / "source", family, target_sm=120, kernel_sm=120, launch_abi=launch_abi)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    for field in ("stage", "variant", "tile_n", "tile_k", "blocks_per_sm"):
        assert f"std::uint32_t {field};" in header
    assert "bool is_persistent;" in header
    assert source.count("CU_TENSOR_MAP_DATA_TYPE_BFLOAT16") == len(operands)


@pytest.mark.parametrize(("stage", "launch_abi", "operands", "smem_bytes"), _SM120_CONDITIONED_TRANSITION_STAGES)
def test_conditioned_transition_sm120_rejects_missing_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: int,
    launch_abi: str,
    operands: tuple[str, ...],
    smem_bytes: int,
) -> None:
    """SM120 conditioned transition records must state stage explicitly rather than inheriting the SM100 default."""
    family = "conditioned_transition_mlp"
    metadata = _conditioned_transition_sm120_metadata(stage, operands, smem_bytes)
    metadata.pop("stage")
    monkeypatch.setattr(sys.modules[__name__], "_metadata", lambda *_args: metadata.copy())
    index = _write_case(tmp_path / "source", family, target_sm=120, kernel_sm=120, launch_abi=launch_abi)
    with pytest.raises(materializer.MaterializationError, match=r"missing=\['stage'\]"):
        materializer.verify_packs([(family, index)])


@pytest.mark.parametrize(
    ("expected_stage", "launch_abi", "operands", "smem_bytes", "wrong_stage"),
    [
        (stage, launch_abi, operands, smem_bytes, (stage + 1) % 4)
        for stage, launch_abi, operands, smem_bytes in _SM120_CONDITIONED_TRANSITION_STAGES
    ],
)
def test_conditioned_transition_sm120_rejects_mismatched_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    expected_stage: int,
    launch_abi: str,
    operands: tuple[str, ...],
    smem_bytes: int,
    wrong_stage: int,
) -> None:
    """SM120 conditioned transition records must carry the stage encoded in their launch_abi."""
    family = "conditioned_transition_mlp"
    metadata = _conditioned_transition_sm120_metadata(expected_stage, operands, smem_bytes)
    metadata["stage"] = wrong_stage
    monkeypatch.setattr(sys.modules[__name__], "_metadata", lambda *_args: metadata.copy())
    index = _write_case(tmp_path / "source", family, target_sm=120, kernel_sm=120, launch_abi=launch_abi)
    with pytest.raises(
        materializer.MaterializationError,
        match=rf"stage must be {expected_stage} for launch_abi {launch_abi!r}, got {wrong_stage}",
    ):
        materializer.verify_packs([(family, index)])


@pytest.mark.parametrize("with_output", (False, True))
def test_normalized_transition_optional_output_map_materializes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_output: bool
) -> None:
    metadata = _normalized_transition_blackwell_metadata(True)
    if with_output:
        metadata["sm100_launch"]["tma_descriptors"]["output"] = {
            **_tma_descriptor("bf16", 2),
            "global_dim_order": [0, 1],
            "box_dims": [64, 32],
        }
    monkeypatch.setattr(sys.modules[__name__], "_metadata", lambda *_args: metadata.copy())
    family = "transition_mlp_w_norm"
    index = _write_case(tmp_path / "source", family, kernel_sm=100)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert "TmaDescriptorInfo output;" in header
    assert source.count("CU_TENSOR_MAP_DATA_TYPE_BFLOAT16") == 3 + int(with_output)


@pytest.mark.parametrize("f16_abi", (False, True), ids=("bf16_abi", "f16_abi"))
def test_transition_mlp_w_norm_fp16_gemm2_abi_takes_an_fp16_w2_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, f16_abi: bool
) -> None:
    """The launcher encodes W2 as FP16 under the FP16 GEMM2 ABI, so only that ABI's record may type W2 as FP16."""
    metadata = _normalized_transition_blackwell_metadata(False)
    w2 = metadata["sm100_launch"]["tma_descriptors"]["w2"]
    metadata["sm100_launch"]["tma_descriptors"]["w2"] = {**w2, "data_type": "float16"}
    monkeypatch.setattr(sys.modules[__name__], "_metadata", lambda *_args: metadata.copy())
    family = "transition_mlp_w_norm"
    abi = "transition_mlp_w_norm_sm100_f16_v1" if f16_abi else None
    index = _write_case(tmp_path / "source", family, kernel_sm=100, launch_abi=abi)
    if not f16_abi:
        with pytest.raises(materializer.MaterializationError, match=r"w2\.data_type does not match"):
            materializer.verify_packs([(family, index)])
        return
    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert source.count("CU_TENSOR_MAP_DATA_TYPE_BFLOAT16") == 2
    assert source.count("CU_TENSOR_MAP_DATA_TYPE_FLOAT16") == 1


@pytest.mark.parametrize("is_silu_gate", (False, True), ids=("relu", "swiglu"))
@pytest.mark.parametrize("change", ("missing_launch", "missing_map", "wrong_rank", "missing_cluster", "output_rank"))
def test_transition_mlp_w_norm_blackwell_registry_rejects_incomplete_descriptor_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_silu_gate: bool, change: str
) -> None:
    """Each activation requires all three typed operand maps and the cluster fields."""
    metadata = _normalized_transition_blackwell_metadata(is_silu_gate)
    launch = metadata["sm100_launch"]
    if change == "missing_launch":
        del metadata["sm100_launch"]
        match = "sm100_launch is required"
    elif change == "missing_map":
        del launch["tma_descriptors"]["w1"]
        match = "tma_descriptors"
    elif change == "wrong_rank":
        launch["tma_descriptors"]["w1"] = _tma_descriptor("bf16", 2)
        match = r"w1\.rank must be one of"
    elif change == "output_rank":
        launch["tma_descriptors"]["output"] = _tma_descriptor("bf16", 3)
        match = r"output\.rank must be 2"
    else:
        del launch["cluster_dims"]
        match = "cluster_dims"
    monkeypatch.setattr(sys.modules[__name__], "_metadata", lambda *_args: metadata.copy())
    index = _write_case(tmp_path / "source", "transition_mlp_w_norm", kernel_sm=100)
    with pytest.raises(materializer.MaterializationError, match=match):
        materializer.verify_packs([("transition_mlp_w_norm", index)])


def test_transition_mlp_w_norm_records_predating_the_activation_keep_their_meaning(tmp_path: Path) -> None:
    """A record of the first launch ABI names no activation, no CTAs per SM, no launch layouts and no persistent image:
    it materializes as the ReLU image it is, one CTA per SM, taking no layout, not persistent. The launcher still
    declines it, since it matches images by launch ABI too."""
    family = "transition_mlp_w_norm"
    index = _write_case(tmp_path / "source", family, kernel_sm=90)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert (
        "    true,\n    384,\n    768,\n    false,\n    256U,\n    128U,\n    1U,\n    0U,\n    false,\n    false,\n    {},\n"
        in source
    )


def test_transition_mlp_w_norm_activation_is_a_distinct_runtime_key(tmp_path: Path) -> None:
    """ReLU and SwiGLU images of one shape coexist, and so do persistent and E4M3 images; two identical keys collide."""
    family = "transition_mlp_w_norm"
    index = _write_case(tmp_path / "source", family, kernel_sm=90)

    def add_variant(
        is_silu_gate: bool, seed: bytes, is_persistent: bool = False, ab_e4m3: bool = False
    ) -> Callable[[dict[str, object]], None]:
        def add(value: dict[str, object]) -> None:
            variants = value["variants"]
            assert isinstance(variants, list)
            twin = json.loads(json.dumps(variants[0]))
            twin["runtime_metadata"]["is_silu_gate"] = is_silu_gate
            twin["runtime_metadata"]["is_persistent"] = is_persistent
            if ab_e4m3:
                twin["runtime_metadata"]["ab_e4m3"] = True
            twin["variant_id"] = hashlib.sha256(seed).hexdigest()[:20]
            variants.append(twin)
            variants.sort(key=lambda variant: variant["variant_id"])

        return add

    _mutate_records(index, add_variant(True, b"silu-gate"))
    _mutate_records(index, add_variant(False, b"relu-persistent", is_persistent=True))
    _mutate_records(index, add_variant(False, b"relu-e4m3", ab_e4m3=True))
    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert source.count('"transition_mlp_w_norm_sm90"') == 4

    _mutate_records(index, add_variant(False, b"second-relu"))
    with pytest.raises(materializer.MaterializationError, match="runtime key"):
        materializer.verify_packs([(family, index)])


def test_trimul_kf_records_predating_new_axes_keep_their_meaning(tmp_path: Path) -> None:
    """K1 and K3 records without the padded flavour, the ping-pong tile fields or K3's statistics flag still
    materialize: dense planes, no row-chunk map, one CTA per 128-row tile, and K3_0 re-reducing its statistics."""
    sources, headers = {}, {}
    for family in ("trimul_kf_k1", "trimul_kf_k3"):
        index = _write_case(tmp_path / family / "source", family, kernel_sm=90)
        result = materializer.materialize([(family, index)], tmp_path / family / "build")
        sources[family] = (result.output_dir / f"{family}_registry.cpp").read_text()
        headers[family] = (result.output_dir / f"{family}_registry.h").read_text()
    assert "TmaDescriptorInfo x_chunk;" in headers["trimul_kf_k1"] and "bool padded;" in headers["trimul_kf_k1"]
    assert "std::uint32_t tile_ctas;" in headers["trimul_kf_k3"] and "bool reads_stats;" in headers["trimul_kf_k3"]
    # K1: num_threads, then padded; the absent row-chunk map renders as a rank-0 map.
    assert "    512U,\n    false,\n" in sources["trimul_kf_k1"]
    assert "      {},\n    },\n" in sources["trimul_kf_k1"]
    # K3: num_threads, then tile_m, tile_ctas and reads_stats.
    assert "    512U,\n    128U,\n    1U,\n    false,\n" in sources["trimul_kf_k3"]


@pytest.mark.parametrize(
    ("kernel_variant", "reads_stats", "rendered"),
    [
        (1, None, "true"),
        (3, None, "true"),
        (4, None, "true"),
        (2, None, "false"),
        (5, True, "true"),
        (5, False, "false"),
    ],
)
def test_trimul_kf_k3_image_states_whether_it_reads_k1s_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kernel_variant: int, reads_stats: bool | None, rendered: str
) -> None:
    """The K3 launcher takes reads_stats from the image, never from its variant number: an image published before
    the field gets its variant's known value (K3_1, K3_3 and K3_4 read K1's statistics), a later one states it."""
    family = "trimul_kf_k3"
    base = _metadata
    extra = {} if reads_stats is None else {"reads_stats": reads_stats}
    monkeypatch.setattr(
        sys.modules[__name__], "_metadata", lambda *args: {**base(*args), "kernel_variant": kernel_variant, **extra}
    )
    index = _write_case(tmp_path / "source", family, kernel_sm=90)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert f"    512U,\n    128U,\n    1U,\n    {rendered},\n" in source


def test_trimul_kf_k3_image_of_a_new_variant_must_state_its_statistics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the images published before reads_stats existed may omit it: a later variant's image must carry it."""
    family = "trimul_kf_k3"
    base = _metadata
    monkeypatch.setattr(sys.modules[__name__], "_metadata", lambda *args: {**base(*args), "kernel_variant": 5})
    index = _write_case(tmp_path / "source", family, kernel_sm=90)
    with pytest.raises(materializer.MaterializationError, match=r"missing=\['reads_stats'\]"):
        materializer.verify_packs([(family, index)])


def test_trimul_kf_k3_resident_image_renders_no_output_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A weights-resident K3 stores its output from registers: its record has no output map, which renders as a
    rank-0 map."""
    family = "trimul_kf_k3"
    names, ranks, epi_tile, threads = _SM90_LAUNCH_SHAPES[family]
    monkeypatch.setitem(_SM90_LAUNCH_SHAPES, family, (names[:-1], ranks[:-1], epi_tile, threads))
    index = _write_case(tmp_path / "source", family, kernel_sm=90)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    header = (result.output_dir / f"{family}_registry.h").read_text()
    assert "TmaDescriptorInfo output;" in header
    rendered = [int(line.strip().rstrip("U,")) for line in source.splitlines() if line.strip() in {"2U,", "3U,"}]
    assert rendered == [3, 2, 2, 2]
    assert "      {},\n    },\n" in source


def test_trimul_kf_k1_padded_image_renders_its_row_chunk_map(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A padded K1 image records the rank-3 x_chunk map its launcher encodes for the row-chunk x loads."""
    family = "trimul_kf_k1"
    names, ranks, epi_tile, threads = _SM90_LAUNCH_SHAPES[family]
    monkeypatch.setitem(_SM90_LAUNCH_SHAPES, family, ((*names, "x_chunk"), (*ranks, 3), epi_tile, threads))
    dense_metadata = _metadata
    monkeypatch.setattr(sys.modules[__name__], "_metadata", lambda *args: {**dense_metadata(*args), "padded": True})
    index = _write_case(tmp_path / "source", family, kernel_sm=90)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    rendered = [int(line.strip().rstrip("U,")) for line in source.splitlines() if line.strip() in {"2U,", "3U,"}]
    assert rendered == [*ranks, 3]
    assert "    512U,\n    true,\n" in source

    monkeypatch.setitem(_SM90_LAUNCH_SHAPES, family, ((*names, "x_chunk"), (*ranks, 2), epi_tile, threads))
    index = _write_case(tmp_path / "wrong_rank", family, kernel_sm=90)
    with pytest.raises(materializer.MaterializationError, match=r"tma_descriptors\.x_chunk\.rank must be 3"):
        materializer.verify_packs([(family, index)])


def test_pair_weighted_averaging_sm90_output_map_is_optional(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The D=32 Hopper kernel stores its output from registers and renders a rank-0 output map; the D=8 kernel
    records the rank-4 map its TMA store encodes."""
    family = "pair_weighted_averaging"
    names, ranks, epi_tile, threads = _SM90_LAUNCH_SHAPES[family]
    index = _write_case(tmp_path / "register_store", family, kernel_sm=90)
    result = materializer.materialize([(family, index)], tmp_path / "register_build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert "TmaDescriptorInfo output;" in header
    assert "std::int32_t kernel_variant;" in header
    assert "      {},\n    },\n" in source

    monkeypatch.setitem(_SM90_LAUNCH_SHAPES, family, ((*names, "output"), (*ranks, 4), epi_tile, threads))
    index = _write_case(tmp_path / "tma_store", family, kernel_sm=90)
    result = materializer.materialize([(family, index)], tmp_path / "tma_build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    rendered = [int(line.strip().rstrip("U,")) for line in source.splitlines() if line.strip() in {"2U,", "4U,"}]
    assert rendered == [*ranks, 4]
    assert "      {},\n    },\n" not in source

    monkeypatch.setitem(_SM90_LAUNCH_SHAPES, family, ((*names, "output"), (*ranks, 2), epi_tile, threads))
    index = _write_case(tmp_path / "wrong_rank", family, kernel_sm=90)
    with pytest.raises(materializer.MaterializationError, match=r"tma_descriptors\.output\.rank must be 4"):
        materializer.verify_packs([(family, index)])


def _sm100_ranks(source: str) -> list[int]:
    """The TMA ranks a generated registry renders, in order."""
    return [int(line.strip().rstrip("U,")) for line in source.splitlines() if line.strip() in {"2U,", "4U,", "5U,"}]


@pytest.mark.parametrize(
    "maps,ranks",
    [((), ()), (("wo",), (2,)), (("wo", "g", "output"), (2, 5, 4)), (("wo", "g"), (2, 4))],
    ids=["d32-split", "d32-direct-or-pair", "d32-tma-epilogue", "d8"],
)
def test_pair_weighted_averaging_sm100_registry_renders_each_kernels_maps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, maps: tuple[str, ...], ranks: tuple[int, ...]
) -> None:
    """Every tcgen05 image maps w and a rank-5 v, and all but the D=32 split tile map Wo. Only the D=32 TMA epilogue
    adds a rank-5 g and the output store, and the D=8 kernel a rank-4 g; a map an image does not record renders as
    rank 0."""
    family = "pair_weighted_averaging"
    names, required, clusters, threads = _SM100_LAUNCH_SHAPES[family]
    monkeypatch.setitem(_SM100_LAUNCH_SHAPES, family, ((*names, *maps), (*required, *ranks), clusters, threads))
    index = _write_case(tmp_path / "source", family, kernel_sm=100)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "SM100LaunchInfo sm100;" in header and "SM90LaunchInfo sm90;" in header
    assert all(f"  TmaDescriptorInfo {name};" in header for name in ("w", "v", "wo", "g", "output"))
    assert "std::uint32_t cluster_i;" in header and "std::uint32_t cluster_s;" in header
    assert '"pair_weighted_averaging_sm100"' in source
    assert _sm100_ranks(source) == [*required, *ranks]
    assert source.count("      {},\n") == 3 - len(maps)


@pytest.mark.parametrize("name,rank", [("v", 4), ("wo", 3), ("g", 3), ("output", 5)])
def test_pair_weighted_averaging_sm100_rejects_a_map_of_another_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, rank: int
) -> None:
    family = "pair_weighted_averaging"
    names, required, clusters, threads = _SM100_LAUNCH_SHAPES[family]
    ranks = dict(zip(names, required, strict=True)) | {"wo": 2, "g": 5, "output": 4, name: rank}
    monkeypatch.setitem(_SM100_LAUNCH_SHAPES, family, (tuple(ranks), tuple(ranks.values()), clusters, threads))
    index = _write_case(tmp_path / "source", family, kernel_sm=100)

    with pytest.raises(materializer.MaterializationError, match=rf"tma_descriptors\.{name}\.rank must be"):
        materializer.verify_packs([(family, index)])


def test_pair_weighted_averaging_sm120_registry_renders_five_maps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SM120 PWA renders all five single-CTA tensor maps in sm100_launch and rejects clusters."""
    family = "pair_weighted_averaging"
    make_metadata = _metadata
    sm120_ranks = {"w": 4, "v": 4, "g": 4, "wo": 2, "output": 4}

    def with_sm120_pwa(fam: str, dtype: str, kernel_sm: int) -> dict:
        metadata = make_metadata(fam, dtype, kernel_sm)
        if fam == family and kernel_sm == 120:
            metadata["non_portable_cluster_size_allowed"] = False
            metadata["sm100_launch"] = {
                "block_dims": [metadata["num_threads"], 1, 1],
                "cluster_dims": [1, 1, 1],
                "cluster_scheduling_policy": "default",
                "tma_descriptors": {name: _tma_descriptor(dtype, rank) for name, rank in sm120_ranks.items()},
            }
        return metadata

    monkeypatch.setattr(sys.modules[__name__], "_metadata", with_sm120_pwa)
    index = _write_case(tmp_path / "source", family, kernel_sm=120, launch_abi="pair_weighted_averaging_sm120")
    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert '"pair_weighted_averaging_sm120"' in source
    assert _sm100_ranks(source) == [4, 4, 2, 4, 4]
    assert "      {},\n" not in source

    def with_cluster(fam: str, dtype: str, kernel_sm: int) -> dict:
        metadata = with_sm120_pwa(fam, dtype, kernel_sm)
        metadata["sm100_launch"]["cluster_dims"] = [2, 1, 1]
        return metadata

    monkeypatch.setattr(sys.modules[__name__], "_metadata", with_cluster)
    bad_index = _write_case(tmp_path / "bad_cluster", family, kernel_sm=120, launch_abi="pair_weighted_averaging_sm120")
    with pytest.raises(materializer.MaterializationError, match="single-CTA SM120"):
        materializer.verify_packs([(family, bad_index)])


@pytest.mark.parametrize("family", ["pairwise_attention", "triangle_attention"])
def test_sm100_registry_renders_tma_metadata(tmp_path: Path, family: str) -> None:
    index = _write_case(tmp_path / "source", family, kernel_sm=100)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "struct SM100LaunchInfo" in header
    assert "SM100LaunchInfo sm100;" in header
    assert "CU_TENSOR_MAP_DATA_TYPE_FLOAT16" in source
    assert "CU_TENSOR_MAP_SWIZZLE_128B" in source
    assert "    true," in source


@pytest.mark.parametrize("family", ["pairwise_attention", "triangle_attention"])
def test_sm100_registry_requires_launch_metadata(tmp_path: Path, family: str) -> None:
    index = _write_case(tmp_path / "source", family, kernel_sm=100)
    _mutate_records(index, lambda value: value["variants"][0]["runtime_metadata"].pop("sm100_launch"))

    with pytest.raises(materializer.MaterializationError, match="sm100_launch is required"):
        materializer.verify_packs([(family, index)])


@pytest.mark.parametrize("family", ["pairwise_attention", "triangle_attention"])
def test_sm100_registry_requires_nonportable_cluster_attribute(tmp_path: Path, family: str) -> None:
    index = _write_case(tmp_path / "source", family, kernel_sm=100)

    def disable_nonportable_cluster(value: dict[str, object]) -> None:
        variant = value["variants"][0]
        old_id = variant["executable"]
        executable = value["executables"].pop(old_id)
        executable["non_portable_cluster_size_allowed"] = False
        new_id = hashlib.sha256(_stable_json(executable)).hexdigest()
        value["executables"][new_id] = executable
        variant["executable"] = new_id

    _mutate_records(index, disable_nonportable_cluster)

    with pytest.raises(materializer.MaterializationError, match="required for an SM100 kernel ABI"):
        materializer.verify_packs([(family, index)])


@pytest.mark.parametrize("family", ["pairwise_attention", "triangle_attention"])
def test_sm80_registry_rejects_sm100_launch_metadata(tmp_path: Path, family: str) -> None:
    index = _write_case(tmp_path / "source", family)
    _mutate_records(
        index,
        lambda value: value["variants"][0]["runtime_metadata"].update(sm100_launch=_sm100_launch(family, "fp16")),
    )

    with pytest.raises(materializer.MaterializationError, match="sm100_launch must be null"):
        materializer.verify_packs([(family, index)])


def test_attn_epilogue_sm100_registry_renders_mixed_rank_cluster_launch(tmp_path: Path) -> None:
    """The triangle kernel's rank-3 pair maps and the token kernel's rank-2 row maps share one registry."""
    family = "attn_epilogue"
    index = _write_case(tmp_path / "source", family, kernel_sm=100)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "SM100LaunchInfo sm100;" in header
    assert "bool pairs;" in header
    assert "std::uint32_t cluster_dims[3];" in header
    assert "CU_CLUSTER_SCHEDULING_POLICY_DEFAULT" in source
    for rank in (3, 2):
        assert f"    {rank}U," in source


def test_attn_epilogue_sm100_rejects_a_rank_outside_its_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    family = "attn_epilogue"
    names, _, clusters, threads = _SM100_LAUNCH_SHAPES[family]
    monkeypatch.setitem(_SM100_LAUNCH_SHAPES, family, (names, (4, 3, 2, 3, 3), clusters, threads))
    index = _write_case(tmp_path / "source", family, kernel_sm=100)

    with pytest.raises(materializer.MaterializationError, match=r"tma_descriptors\.o\.rank must be one of \[2, 3\]"):
        materializer.verify_packs([(family, index)])


def test_attn_epilogue_sm100_accepts_the_token_kernel_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    family = "attn_epilogue"
    names, _, clusters, threads = _SM100_LAUNCH_SHAPES[family]
    monkeypatch.setitem(_SM100_LAUNCH_SHAPES, family, (names, 2, clusters, threads))
    index = _write_case(tmp_path / "source", family, kernel_sm=100)
    _mutate_records(
        index, lambda value: value["variants"][0]["runtime_metadata"]["sm100_launch"].update(cluster_dims=[6, 1, 1])
    )

    materializer.verify_packs([(family, index)])


@pytest.mark.parametrize(
    ("ranks", "cluster"),
    [
        ((3, 3, 3, 3, 3), [2, 1, 1]),
        ((2, 2, 2, 2, 2), [2, 1, 1]),
        ((3, 3, 2, 3, 3), [6, 1, 1]),
        ((2, 3, 2, 3, 3), [2, 1, 1]),
    ],
    ids=["rank3_weight", "token_maps_on_a_pair_cluster", "pair_maps_on_a_token_cluster", "mixed_maps"],
)
def test_attn_epilogue_sm100_rejects_a_launch_no_kernel_has(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ranks: tuple[int, ...], cluster: list[int]
) -> None:
    """Each image is the triangle kernel (rank-3 pair maps, rank-2 weight, 2x1x1) or the token kernel (rank-2 maps,
    6x1x1); a mix of the two describes neither."""
    family = "attn_epilogue"
    names, _, clusters, threads = _SM100_LAUNCH_SHAPES[family]
    monkeypatch.setitem(_SM100_LAUNCH_SHAPES, family, (names, ranks, clusters, threads))
    index = _write_case(tmp_path / "source", family, kernel_sm=100)
    _mutate_records(
        index, lambda value: value["variants"][0]["runtime_metadata"]["sm100_launch"].update(cluster_dims=cluster)
    )

    with pytest.raises(materializer.MaterializationError, match=r"pairs cluster \[\d, 1, 1\] with ranks"):
        materializer.verify_packs([(family, index)])


def _gate_attn_epilogue(index: Path, rank: int) -> None:
    """Record the triangle kernel's output gate and its ``y`` map of ``rank`` on the case's one image."""

    def gate(value: dict[str, object]) -> None:
        metadata = value["variants"][0]["runtime_metadata"]
        metadata["has_output_gate"] = True
        metadata["sm100_launch"]["tma_descriptors"]["y"] = _tma_descriptor("fp16", rank)

    _mutate_records(index, gate)


def test_attn_epilogue_sm100_renders_the_output_gate_map_only_where_recorded(tmp_path: Path) -> None:
    """A gated triangle image records a rank-3 ``y`` map after its five others; any other image renders it rank 0."""
    family = "attn_epilogue"
    plain = _write_case(tmp_path / "plain", family, kernel_sm=100)
    gated = _write_case(tmp_path / "gated", family, kernel_sm=100)
    _gate_attn_epilogue(gated, 3)
    sources = []
    for name, index in (("plain", plain), ("gated", gated)):
        result = materializer.materialize([(family, index)], tmp_path / f"{name}_build")
        header = (result.output_dir / f"{family}_registry.h").read_text()
        assert "  TmaDescriptorInfo d;\n  TmaDescriptorInfo y;\n};" in header
        sources.append((result.output_dir / f"{family}_registry.cpp").read_text())

    assert [source.count("CU_TENSOR_MAP_SWIZZLE_128B") for source in sources] == [5, 6]


def test_attn_epilogue_sm100_rejects_an_output_gate_map_of_another_rank(tmp_path: Path) -> None:
    family = "attn_epilogue"
    index = _write_case(tmp_path / "source", family, kernel_sm=100)
    _gate_attn_epilogue(index, 2)

    with pytest.raises(materializer.MaterializationError, match=r"tma_descriptors\.y\.rank must be 3"):
        materializer.verify_packs([(family, index)])


def test_attn_epilogue_sm120_registry_renders_six_maps_and_dynamic_ptr_keys(tmp_path: Path) -> None:
    """SM120 attn_epilogue renders blocks_per_sm, persistent, 6 TMA maps and expands dynamic bias/residual keys."""
    family = "attn_epilogue"
    abi = "attn_epilogue_sm120_ptr_v1"
    index = _write_case(tmp_path / "source", family, kernel_sm=120, launch_abi=abi)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "std::uint32_t blocks_per_sm;" in header
    assert "bool persistent;" in header
    assert f'"{abi}"' in source
    assert source.count("CU_TENSOR_MAP_SWIZZLE_128B") == 6

    bad_cluster = _write_case(tmp_path / "bad_cluster", family, kernel_sm=120, launch_abi=abi)
    _mutate_records(
        bad_cluster,
        lambda value: value["variants"][0]["runtime_metadata"]["sm100_launch"].update(cluster_dims=[2, 1, 1]),
    )
    with pytest.raises(materializer.MaterializationError, match=r"cluster_dims must be \[1, 1, 1\]"):
        materializer.verify_packs([(family, bad_cluster)])

    # A second variant claiming has_bias=True collides with the dynamic-pointer image's expanded runtime keys.
    dup = _write_case(tmp_path / "dup", family, kernel_sm=120, launch_abi=abi)

    def add_biased_clone(value: dict[str, object]) -> None:
        base = value["variants"][0]
        clone = {
            **base,
            "variant_id": hashlib.sha256(b"sm120-bias-clone").hexdigest()[:20],
            "runtime_metadata": {**base["runtime_metadata"], "has_bias": True},
        }
        value["variants"].append(clone)

    _mutate_records(dup, add_biased_clone)
    with pytest.raises(materializer.MaterializationError, match="runtime key"):
        materializer.verify_packs([(family, dup)])


@pytest.mark.parametrize("family", ["dual_gemm_x_x", "dual_gemm_x0_x1"])
def test_dual_gemm_sm100_registry_renders_cluster_launch_metadata(tmp_path: Path, family: str) -> None:
    index = _write_case(tmp_path / "source", family, kernel_sm=100)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "SM100LaunchInfo sm100;" in header
    assert "std::uint32_t cluster_dims[3];" in header
    assert "CUclusterSchedulingPolicy cluster_scheduling_policy;" in header
    assert "CU_CLUSTER_SCHEDULING_POLICY_DEFAULT" in source
    assert "CU_TENSOR_MAP_SWIZZLE_128B" in source


@pytest.mark.parametrize("family", ["dual_gemm_x_x", "dual_gemm_x0_x1"])
def test_dual_gemm_sm100_launch_requires_cluster_dims(tmp_path: Path, family: str) -> None:
    index = _write_case(tmp_path / "source", family, kernel_sm=100)
    _mutate_records(
        index,
        lambda value: value["variants"][0]["runtime_metadata"]["sm100_launch"].pop("cluster_dims"),
    )

    with pytest.raises(materializer.MaterializationError, match="missing=\\['cluster_dims'\\]"):
        materializer.verify_packs([(family, index)])


def test_outer_product_mean_sm100_registry_renders_per_operand_ranks(tmp_path: Path) -> None:
    """The relaid a and the output store are rank 4, b rank 3 and W rank 2, on a CTA-pair cluster launch."""
    family = "outer_product_mean"
    index = _write_case(tmp_path / "source", family, kernel_sm=100)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "SM100LaunchInfo sm100;" in header and "bool is_sm100;" in header
    assert all(f"  TmaDescriptorInfo {name};" in header for name in ("a", "b", "w", "output"))
    assert "std::uint32_t cluster_dims[3];" in header
    assert '"outer_product_mean_sm100"' in source
    assert "CU_CLUSTER_SCHEDULING_POLICY_DEFAULT" in source
    rendered = [int(line.strip().rstrip("U,")) for line in source.splitlines() if line.strip() in {"2U,", "3U,", "4U,"}]
    assert rendered[-4:] == [4, 3, 2, 4]


def test_outer_product_mean_sm100_rejects_an_operand_with_another_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    family = "outer_product_mean"
    names, _, clusters, threads = _SM100_LAUNCH_SHAPES[family]
    monkeypatch.setitem(_SM100_LAUNCH_SHAPES, family, (names, (4, 3, 3, 4), clusters, threads))
    index = _write_case(tmp_path / "source", family, kernel_sm=100)

    with pytest.raises(materializer.MaterializationError, match=r"tma_descriptors\.w\.rank must be 2"):
        materializer.verify_packs([(family, index)])


@pytest.mark.parametrize("a_rank", [3, 4], ids=["csplit1", "csplit2"])
@pytest.mark.parametrize("dtype", ["bf16", "fp16"])
def test_outer_product_mean_sm120_registry_renders_per_operand_ranks(
    tmp_path: Path, a_rank: int, dtype: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SM120 OPM shares SM100LaunchInfo with a2 added, output empty, cluster [1, 1, 1], and rank 3 or 4 for a/a2."""
    family = "outer_product_mean"
    original = _metadata

    def with_a_rank(fam: str, dt: str, kernel_sm: int) -> dict[str, object]:
        metadata = original(fam, dt, kernel_sm)
        if fam == family and kernel_sm == 120:
            metadata["csplit"] = 1 if a_rank == 3 else 2
            descriptors = metadata["sm100_launch"]["tma_descriptors"]
            descriptors["a"] = _tma_descriptor(dt, a_rank)
            descriptors["a2"] = _tma_descriptor(dt, a_rank)
        return metadata

    monkeypatch.setattr(sys.modules[__name__], "_metadata", with_a_rank)
    index = _write_case(tmp_path / "source", family, dtype=dtype, kernel_sm=120, launch_abi="outer_product_mean_sm120")
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "SM100LaunchInfo sm100;" in header and "bool is_sm100;" in header
    assert all(f"  TmaDescriptorInfo {name};" in header for name in ("a", "b", "w", "output", "a2"))
    assert '"outer_product_mean_sm120"' in source
    expected_dtype = "CU_TENSOR_MAP_DATA_TYPE_BFLOAT16" if dtype == "bf16" else "CU_TENSOR_MAP_DATA_TYPE_FLOAT16"
    assert source.count(expected_dtype) == 4
    rendered = [int(line.strip().rstrip("U,")) for line in source.splitlines() if line.strip() in {"2U,", "3U,", "4U,"}]
    assert rendered[-4:] == [a_rank, 3, 2, a_rank]


def test_outer_product_mean_sm120_rejects_cluster_pair(tmp_path: Path) -> None:
    """Reject an SM120 outer-product-mean record whose cluster_dims is not [1, 1, 1].

    Args:
        tmp_path: Pytest temporary directory for staging the mutated pack index.
    """
    family = "outer_product_mean"
    index = _write_case(tmp_path / "source", family, kernel_sm=120, launch_abi="outer_product_mean_sm120")
    _mutate_records(
        index,
        lambda value: value["variants"][0]["runtime_metadata"]["sm100_launch"].update(cluster_dims=[2, 1, 1]),
    )

    with pytest.raises(materializer.MaterializationError, match=r"cluster_dims must be \[1, 1, 1\]"):
        materializer.verify_packs([(family, index)])


def test_outer_product_mean_sm120_rejects_unexpected_output_descriptor(tmp_path: Path) -> None:
    """Reject an SM120 outer-product-mean record carrying an SM100-only output TMA descriptor.

    Args:
        tmp_path: Pytest temporary directory for staging the mutated pack index.
    """
    family = "outer_product_mean"
    index = _write_case(tmp_path / "source", family, kernel_sm=120, launch_abi="outer_product_mean_sm120")
    _mutate_records(
        index,
        lambda value: value["variants"][0]["runtime_metadata"]["sm100_launch"]["tma_descriptors"].update(
            output=_tma_descriptor("bf16", 4)
        ),
    )

    with pytest.raises(materializer.MaterializationError, match=r"extra=\['output'\]"):
        materializer.verify_packs([(family, index)])


def test_outer_product_mean_sm120_rejects_bad_a_rank(tmp_path: Path) -> None:
    """Reject an SM120 outer-product-mean record whose a TMA descriptor rank is outside [3, 4].

    Args:
        tmp_path: Pytest temporary directory for staging the mutated pack index.
    """
    family = "outer_product_mean"
    index = _write_case(tmp_path / "source", family, kernel_sm=120, launch_abi="outer_product_mean_sm120")
    _mutate_records(
        index,
        lambda value: value["variants"][0]["runtime_metadata"]["sm100_launch"]["tma_descriptors"].update(
            a=_tma_descriptor("bf16", 2)
        ),
    )

    with pytest.raises(materializer.MaterializationError, match=r"tma_descriptors\.a\.rank must be one of \[3, 4\]"):
        materializer.verify_packs([(family, index)])


def test_dual_gemm_x0_x1_sm100_launch_requires_residual_map(tmp_path: Path) -> None:
    family = "dual_gemm_x0_x1"
    index = _write_case(tmp_path / "source", family, kernel_sm=100)
    _mutate_records(
        index,
        lambda value: value["variants"][0]["runtime_metadata"]["sm100_launch"]["tma_descriptors"].pop("residual"),
    )

    with pytest.raises(materializer.MaterializationError, match="missing=\\['residual'\\]"):
        materializer.verify_packs([(family, index)])


@pytest.mark.parametrize("family", ["pairwise_attention", "triangle_attention"])
def test_attention_sm100_launch_rejects_cluster_dims(tmp_path: Path, family: str) -> None:
    index = _write_case(tmp_path / "source", family, kernel_sm=100)
    _mutate_records(
        index,
        lambda value: value["variants"][0]["runtime_metadata"]["sm100_launch"].update(
            cluster_dims=[2, 1, 1], cluster_scheduling_policy="default"
        ),
    )

    with pytest.raises(materializer.MaterializationError, match="extra=\\['cluster_dims'"):
        materializer.verify_packs([(family, index)])


def test_adaln_sm90_does_not_imply_nonportable_cluster_size(tmp_path: Path) -> None:
    family = "adaln_layernorm_sigmoid"
    index = _write_case(tmp_path / "source", family, kernel_sm=90)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "      90," in source
    assert "      false," in source


def test_cross_family_images_have_one_object_and_definition(tmp_path: Path) -> None:
    image = b"\x7fELFshared-image"
    source = tmp_path / "source"
    first = _write_case(source, "triangle_attention", image=image)
    second = _write_case(source, "pairwise_attention", image=image)
    result = materializer.materialize(
        [("pairwise_attention", second), ("triangle_attention", first)],
        tmp_path / "build",
    )
    digest = hashlib.sha256(image).hexdigest()

    assert [path.name for path in (result.output_dir / "objects").iterdir()] == [f"{digest}.cubin"]
    assembly = "".join(path.read_text() for path in sorted(result.output_dir.glob("cubin_payloads_?.S")))
    assert assembly.count(f"{digest}_start:") == 1
    assert assembly.count(f'.incbin "{result.output_dir / "objects" / f"{digest}.cubin"}"') == 1


def test_verify_packs_is_write_free_and_reports_global_counts(tmp_path: Path) -> None:
    image = b"\x7fELFshared-image"
    first = _write_case(tmp_path / "source", "triangle_attention", image=image)
    second = _write_case(tmp_path / "source", "pairwise_attention", image=image)
    summary = materializer.verify_packs([("triangle_attention", first), ("pairwise_attention", second)])

    assert summary.family_count == 2
    assert summary.pack_count == 2
    assert summary.variant_count == 2
    assert summary.image_count == 1
    assert summary.total_image_bytes == len(image)
    assert not list(tmp_path.rglob("materialization.json"))


def test_dual_gemm_x0_x1_accepts_previous_artifact_alias_schema(tmp_path: Path) -> None:
    """An implementation MR must still build with the last protected corpus."""
    family = "dual_gemm_x0_x1"
    index = _write_case(tmp_path / "source", family)

    def drop_legacy_k1(value: dict[str, object]) -> None:
        variant = value["variants"][0]
        variant["runtime_metadata"].pop("K1")

    _mutate_records(index, drop_legacy_k1)

    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "std::int32_t K1;" in header
    # K, K1, N, bucket: missing K1 copies K, so both inner dims are 64.
    assert "    64,\n    64,\n    32,\n    64," in source


def test_dual_gemm_x0_x1_asymmetric_k1_is_a_runtime_axis(tmp_path: Path) -> None:
    """Asymmetric tunings keep K1 distinct from K in the generated registry."""
    family = "dual_gemm_x0_x1"
    index = _write_case(tmp_path / "source", family)

    def set_asymmetric_k1(value: dict[str, object]) -> None:
        variant = value["variants"][0]
        variant["runtime_metadata"]["K1"] = 200

    _mutate_records(index, set_asymmetric_k1)

    result = materializer.materialize([(family, index)], tmp_path / "build")
    source = (result.output_dir / f"{family}_registry.cpp").read_text()

    assert "    64,\n    200,\n    32,\n    64," in source


def test_dual_gemm_x0_x1_index_parses(tmp_path: Path) -> None:
    """pip install materializes the tracked corpus; it must survive a K1-less index."""
    index = _write_case(tmp_path / "source", "dual_gemm_x0_x1")
    families = materializer._load_families([("dual_gemm_x0_x1", index)])

    assert families[0].variants
    corpus_has_k1 = any("K1" in variant.runtime_metadata for variant in families[0].variants)
    for variant in families[0].variants:
        k1 = int(variant.runtime_metadata["K1"])
        assert k1 >= 1
        if not corpus_has_k1:
            assert k1 == int(variant.runtime_metadata["K"])


def test_materialization_is_stable_and_reuses_completion_stamp(tmp_path: Path) -> None:
    family = "gated_sigmoid"
    index = _write_case(tmp_path / "source", family)
    first = materializer.materialize([(family, index)], tmp_path / "build")
    stamp = first.output_dir / "materialization.json"
    original_stat = stamp.stat()
    second = materializer.materialize([(family, index)], tmp_path / "build")

    assert second == first
    assert stamp.stat().st_mtime_ns == original_stat.st_mtime_ns


def test_materialization_repairs_shards_copied_to_another_output_root(tmp_path: Path) -> None:
    family = "triangle_attention"
    index = _write_case(tmp_path / "source", family)
    first_root = tmp_path / "build-one"
    first = materializer.materialize([(family, index)], first_root)
    second_output = tmp_path / "build-two" / first.fingerprint
    second_output.parent.mkdir()
    shutil.copytree(first.output_dir, second_output)
    shutil.rmtree(first_root)

    second = materializer.materialize([(family, index)], second_output.parent)
    assembly = "".join(path.read_text() for path in sorted(second.output_dir.glob("cubin_payloads_?.S")))

    assert second.output_dir == second_output
    assert str(first.output_dir / "objects") not in assembly
    assert str(second.output_dir / "objects") in assembly


def test_materialization_repairs_modified_registry_source(tmp_path: Path) -> None:
    family = "pairwise_attention"
    index = _write_case(tmp_path / "source", family)
    first = materializer.materialize([(family, index)], tmp_path / "build")
    registry = first.output_dir / f"{family}_registry.cpp"
    expected = registry.read_bytes()
    registry.write_text("tampered\n")

    second = materializer.materialize([(family, index)], tmp_path / "build")

    assert second == first
    assert registry.read_bytes() == expected


def test_completion_reuse_prunes_unindexed_object(tmp_path: Path) -> None:
    family = "gated_sigmoid"
    index = _write_case(tmp_path / "source", family)
    first = materializer.materialize([(family, index)], tmp_path / "build")
    object_dir = first.output_dir / "objects"
    expected = {path.name for path in object_dir.iterdir()}
    extra_hash = hashlib.sha256(b"unindexed").hexdigest()
    extra = object_dir / f"{extra_hash}.cubin"
    extra.write_bytes(b"\x7fELFunindexed")

    second = materializer.materialize([(family, index)], tmp_path / "build")

    assert second == first
    assert {path.name for path in object_dir.iterdir()} == expected
    assert not extra.exists()


def test_completion_reuse_repairs_same_size_corrupted_object(tmp_path: Path) -> None:
    family = "gated_sigmoid"
    index = _write_case(tmp_path / "source", family)
    first = materializer.materialize([(family, index)], tmp_path / "build")
    object_path = next((first.output_dir / "objects").iterdir())
    expected = object_path.read_bytes()
    object_path.chmod(0o644)
    object_path.write_bytes(b"x" * len(expected))

    second = materializer.materialize([(family, index)], tmp_path / "build")

    assert second == first
    assert object_path.read_bytes() == expected


def test_rejects_symlinked_materialized_object_directory(tmp_path: Path) -> None:
    family = "gated_sigmoid"
    index = _write_case(tmp_path / "source", family)
    first = materializer.materialize([(family, index)], tmp_path / "build")
    object_dir = first.output_dir / "objects"
    shutil.rmtree(object_dir)
    outside = tmp_path / "outside"
    outside.mkdir()
    object_dir.symlink_to(outside, target_is_directory=True)

    with pytest.raises(materializer.MaterializationError, match="object directory must not be a symlink"):
        materializer.materialize([(family, index)], tmp_path / "build")
    assert not list(outside.iterdir())


def test_all_shards_use_portable_elf_syntax_and_empty_shard_assembles(tmp_path: Path) -> None:
    family = "outer_product_mean"
    index = _write_case(tmp_path / "source", family)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    shards = sorted(result.output_dir.glob("cubin_payloads_?.S"))

    assert all("%progbits" in shard.read_text() for shard in shards)
    populated = next(shard for shard in shards if ".incbin" in shard.read_text())
    assert ".type bioir_cubin_" in populated.read_text() and ",%object" in populated.read_text()
    assembler = shutil.which("as")
    if assembler is None:
        pytest.skip("GNU assembler is unavailable")
    empty = next(shard for shard in shards if ".incbin" not in shard.read_text())
    subprocess.run([assembler, "-o", tmp_path / "empty.o", empty], check=True, capture_output=True, text=True)
    subprocess.run([assembler, "-o", tmp_path / "payload.o", populated], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("native_kernel_sm", [90, 100])
def test_all_generated_registry_sources_compile_as_cpp17(tmp_path: Path, native_kernel_sm: int) -> None:
    compiler = shutil.which("c++")
    cuda_include = Path("/usr/local/cuda/include")
    if compiler is None or not (cuda_include / "cuda.h").is_file():
        pytest.skip("a C++ compiler and CUDA headers are required")
    indexes = [
        (
            family,
            _write_case(
                tmp_path / "source",
                family,
                kernel_sm=native_kernel_sm
                if family in {"dual_gemm_x0_x1", "dual_gemm_x_x", "triangle_attention"}
                else 80,
            ),
        )
        for family in FAMILIES
    ]
    result = materializer.materialize(indexes, tmp_path / "build")

    for family in FAMILIES:
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                f"-I{result.output_dir}",
                f"-I{REPO_ROOT / 'cpp' / 'kernels'}",
                f"-I{cuda_include}",
                "-c",
                result.output_dir / f"{family}_registry.cpp",
                "-o",
                tmp_path / f"{family}.o",
            ],
            check=True,
            capture_output=True,
            text=True,
        )


@pytest.mark.parametrize(
    ("case", "mutate", "match"),
    [
        (
            "duplicate-json-key",
            lambda index: index.write_text(index.read_text().replace('"format":', '"format": "bad", "format":', 1)),
            "duplicate key",
        ),
        (
            "bad-alias-shape",
            lambda index: _mutate_records(
                index, lambda value: value["variants"][0]["runtime_metadata"].update(extra=1)
            ),
            "invalid keys",
        ),
        (
            "duplicate-runtime-key",
            lambda index: _add_duplicate_runtime_key(index),
            "runtime key",
        ),
        (
            "corrupt-compressed-pack",
            lambda index: _pack_for_index(index).write_bytes(_pack_for_index(index).read_bytes()[:-1] + b"x"),
            "XZ pack|SHA-256",
        ),
        (
            "lfs-pointer",
            lambda index: _pack_for_index(index).write_text(
                "version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\nsize 123\n"
            ),
            "Git LFS pointer",
        ),
    ],
)
def test_rejects_index_and_pack_corruption(
    tmp_path: Path,
    case: str,
    mutate: Callable[[Path], object],
    match: str,
) -> None:
    family = "triangle_attention"
    index = _write_case(tmp_path / case, family)
    mutate(index)

    with pytest.raises(materializer.MaterializationError, match=match):
        materializer.materialize([(family, index)], tmp_path / "build")
    assert not list((tmp_path / "build").rglob("materialization.json"))


def _mutate_index(index: Path, mutation: Callable[[dict[str, object]], object]) -> None:
    value = json.loads(index.read_text())
    mutation(value)
    index.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _mutate_records(index: Path, mutation: Callable[[dict[str, object]], object]) -> None:
    header = json.loads(index.read_text())
    merged: dict[str, object] = {"kernel_symbols": {}, "sm90_launches": {}, "executables": {}, "variants": []}
    records_dir = index.parent / "records"
    for digit, record in header["shards"].items():
        path = records_dir / f"{digit}_{record['sha256']}.json"
        shard = json.loads(path.read_text())
        merged["kernel_symbols"].update(shard["kernel_symbols"])
        merged["sm90_launches"].update(shard["sm90_launches"])
        merged["executables"].update(shard["executables"])
        merged["variants"].extend(shard["variants"])
        path.unlink()
    mutation(merged)
    merged["variants"].sort(key=lambda variant: variant["variant_id"])
    shards = {
        digit: {"kernel_symbols": {}, "sm90_launches": {}, "executables": {}, "variants": []}
        for digit in "0123456789abcdef"
    }
    for symbol_id, symbol in merged["kernel_symbols"].items():
        shards[symbol_id[0]]["kernel_symbols"][symbol_id] = symbol
    for launch_id, launch in merged["sm90_launches"].items():
        shards[launch_id[0]]["sm90_launches"][launch_id] = launch
    for executable_id, executable in merged["executables"].items():
        shards[executable_id[0]]["executables"][executable_id] = executable
    for variant in merged["variants"]:
        shards[variant["variant_id"][0]]["variants"].append(variant)
    for digit, shard in shards.items():
        raw = json.dumps(shard, indent=2, sort_keys=True).encode() + b"\n"
        digest = hashlib.sha256(raw).hexdigest()
        (records_dir / f"{digit}_{digest}.json").write_bytes(raw)
        header["shards"][digit] = {"sha256": digest, "size": len(raw)}
    index.write_text(json.dumps(header, indent=2, sort_keys=True) + "\n")


def _add_duplicate_runtime_key(index: Path) -> None:
    def mutate(value: dict[str, object]) -> None:
        variants = value["variants"]
        assert isinstance(variants, list)
        duplicate = json.loads(json.dumps(variants[0]))
        duplicate["variant_id"] = hashlib.sha256(b"duplicate-runtime-key").hexdigest()[:20]
        variants.append(duplicate)
        variants.sort(key=lambda variant: variant["variant_id"])

    _mutate_records(index, mutate)


def test_rejects_extra_variant_field(tmp_path: Path) -> None:
    family = "dual_gemm_x_x"
    index = _write_case(tmp_path / "source", family, kernel_sm=90)
    _mutate_records(
        index,
        lambda value: value["variants"][0].update(label="not-public"),
    )

    with pytest.raises(materializer.MaterializationError, match="invalid keys"):
        materializer.verify_packs([(family, index)])


def test_rejects_symlinked_index(tmp_path: Path) -> None:
    family = "triangle_attention"
    index = _write_case(tmp_path / "source", family)
    symlink = tmp_path / "index.json"
    symlink.symlink_to(index)

    with pytest.raises(materializer.MaterializationError, match="CUBIN index must not be a symlink"):
        materializer.materialize([(family, symlink)], tmp_path / "build")


@pytest.mark.parametrize(
    ("case", "kwargs", "match"),
    [
        ("traversal", {"archive_name": "../escape.cubin"}, "canonical USTAR name|objects/<sha256>"),
        ("symlink", {"member_type": tarfile.SYMTYPE}, "regular-file USTAR"),
        ("duplicate", {"duplicate_member": True}, "after its final member|missing, duplicated"),
        ("gnu", {"tar_format": tarfile.GNU_FORMAT}, "POSIX USTAR"),
        ("member-padding", {"nonzero_padding": True}, "nonzero USTAR member padding"),
        ("tar-trailing", {"trailing_tar": b"evil"}, "after its final member"),
        ("non-elf", {"image": b"NOPE-invalid-image"}, "not an ELF"),
        (
            "wrong-image-hash",
            {"image": b"\x7fELF-wrong-content", "indexed_image": b"\x7fELF-right-content"},
            "content does not match",
        ),
    ],
)
def test_rejects_adversarial_archive(
    tmp_path: Path,
    case: str,
    kwargs: dict[str, object],
    match: str,
) -> None:
    family = "triangle_attention"
    index = _write_case(tmp_path / case, family, **kwargs)

    with pytest.raises(materializer.MaterializationError, match=match):
        materializer.verify_packs([(family, index)])


def test_rejects_concatenated_xz_stream(tmp_path: Path) -> None:
    family = "triangle_attention"
    index = _write_case(tmp_path / "source", family)
    pack_path = _pack_for_index(index)
    concatenated = pack_path.read_bytes() + _xz_bytes(b"extra")
    pack_hash = hashlib.sha256(concatenated).hexdigest()
    old_name = pack_path.name
    target_arch = "sm_80"
    new_name = f"{family}_sm80_{pack_hash}.tar.xz"
    pack_path.rename(pack_path.with_name(new_name))
    pack_path = pack_path.with_name(new_name)
    pack_path.write_bytes(concatenated)

    def mutate(value: dict[str, object]) -> None:
        pack = value["packs"][target_arch]
        pack["sha256"] = pack_hash
        pack["size"] = len(concatenated)

    _mutate_index(index, mutate)
    assert old_name != new_name
    with pytest.raises(materializer.MaterializationError, match="more than one XZ stream|trailing data"):
        materializer.verify_packs([(family, index)])


def test_rejects_noncanonical_xz_dictionary_profile(tmp_path: Path) -> None:
    family = "triangle_attention"
    index = _write_case(tmp_path / "source", family)
    pack_path = _pack_for_index(index)
    compressed = lzma.compress(
        lzma.decompress(pack_path.read_bytes()),
        format=lzma.FORMAT_XZ,
        check=lzma.CHECK_CRC64,
        filters=[{"id": lzma.FILTER_LZMA2, "preset": 6, "dict_size": 1024 * 1024}],
    )
    pack_hash = hashlib.sha256(compressed).hexdigest()
    new_name = f"{family}_sm80_{pack_hash}.tar.xz"
    pack_path = pack_path.rename(pack_path.with_name(new_name))
    pack_path.write_bytes(compressed)

    def mutate(value: dict[str, object]) -> None:
        pack = value["packs"]["sm_80"]
        pack["sha256"] = pack_hash
        pack["size"] = len(compressed)

    _mutate_index(index, mutate)
    with pytest.raises(materializer.MaterializationError, match="LZMA2 8 MiB dictionary"):
        materializer.verify_packs([(family, index)])


@pytest.mark.parametrize("operation", ("verify", "materialize", "materialize-reuse"))
def test_rejects_unreferenced_sibling_pack(tmp_path: Path, operation: str) -> None:
    family = "triangle_attention"
    index = _write_case(tmp_path / "source", family)
    if operation == "materialize-reuse":
        materializer.materialize([(family, index)], tmp_path / "build")
    extra = index.parent / "packs" / f"{family}_sm89_{'0' * 64}.tar.xz"
    extra.write_bytes(b"unreferenced")

    with pytest.raises(materializer.MaterializationError, match="does not exactly match.*unreferenced"):
        if operation == "verify":
            materializer.verify_packs([(family, index)])
        else:
            materializer.materialize([(family, index)], tmp_path / "build")


def test_rejects_unreferenced_sibling_record_shard(tmp_path: Path) -> None:
    family = "triangle_attention"
    index = _write_case(tmp_path / "source", family)
    extra = index.parent / "records" / f"0_{'0' * 64}.json"
    extra.write_text("{}\n")

    with pytest.raises(materializer.MaterializationError, match="does not exactly match.*unreferenced"):
        materializer.verify_packs([(family, index)])


def test_rejects_record_shard_hash_mismatch(tmp_path: Path) -> None:
    family = "triangle_attention"
    index = _write_case(tmp_path / "source", family)
    header = json.loads(index.read_text())
    digit, record = next(iter(header["shards"].items()))
    shard = index.parent / "records" / f"{digit}_{record['sha256']}.json"
    shard.write_bytes(shard.read_bytes().replace(b"  ", b" \t", 1))

    with pytest.raises(materializer.MaterializationError, match="does not match its index record"):
        materializer.verify_packs([(family, index)])


def test_rejects_indexed_pack_size_before_decompression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    family = "triangle_attention"
    index = _write_case(tmp_path / "source", family)

    def record_wrong_size(value: dict[str, object]) -> None:
        pack = next(iter(value["packs"].values()))
        pack["size"] += 1

    _mutate_index(index, record_wrong_size)

    def unexpected_decompression(*_args: object, **_kwargs: object) -> object:
        pytest.fail("pack size mismatch reached the XZ decompressor")

    monkeypatch.setattr(materializer.lzma, "LZMADecompressor", unexpected_decompression)
    with pytest.raises(materializer.MaterializationError, match="compressed size is .* expected"):
        materializer.verify_packs([(family, index)])


def test_cli_prints_only_materialized_directory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    family = "adaln_layernorm_sigmoid"
    index = _write_case(tmp_path / "source", family)
    status = materializer.main(["--output-root", str(tmp_path / "build"), "--index", f"{family}={index}"])
    captured = capsys.readouterr()

    assert status == 0
    assert Path(captured.out.strip()).is_dir()
    assert captured.err == ""


@pytest.mark.parametrize("target_sm", [100, 103])
def test_transition_mlp_sm100_mixed_tma_ranks(tmp_path: Path, target_sm: int) -> None:
    family = "transition_mlp"
    index = _write_case(tmp_path / "source", family, kernel_sm=100, target_sm=target_sm)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    assert "SM100LaunchInfo sm100;" in header
    assert all(f"TmaDescriptorInfo {name};" in header for name in ("x", "w1", "w2"))
    _mutate_records(
        index,
        lambda value: value["variants"][0]["runtime_metadata"]["sm100_launch"]["tma_descriptors"]["w1"].update(rank=2),
    )
    with pytest.raises(materializer.MaterializationError, match=r"w1.rank must be 4"):
        materializer.verify_packs([(family, index)])


@pytest.mark.parametrize("flag", ["has_bias", "has_mask", "has_residual"])
def test_transition_mlp_sm120_runtime_operand_images_claim_all_flag_states(tmp_path: Path, flag: str) -> None:
    """An SM120 runtime-operand image claims all 8 (bias, mask, residual) states, emits 5 rank-2 TMA descriptors on a
    single-CTA cluster with ctas_per_sm, and rejects a second image differing only in those runtime flags."""
    family = "transition_mlp"
    launch_abi = "transition_mlp_sm120_ptr_v1"
    index = _write_case(tmp_path / "source", family, kernel_sm=120, target_sm=120, launch_abi=launch_abi)
    result = materializer.materialize([(family, index)], tmp_path / "build")
    header = (result.output_dir / f"{family}_registry.h").read_text()
    source = (result.output_dir / f"{family}_registry.cpp").read_text()
    assert "SM100LaunchInfo sm100;" in header
    assert "std::uint32_t ctas_per_sm;" in header
    assert all(f"TmaDescriptorInfo {name};" in header for name in ("x", "w1", "w2", "residual", "output"))
    assert f'"{launch_abi}"' in source

    def add_flag_twin(value: dict[str, object]) -> None:
        variants = value["variants"]
        assert isinstance(variants, list)
        twin = json.loads(json.dumps(variants[0]))
        twin["runtime_metadata"][flag] = not twin["runtime_metadata"][flag]
        twin["variant_id"] = hashlib.sha256(f"sm120-{flag}-twin".encode()).hexdigest()[:20]
        variants.append(twin)

    _mutate_records(index, add_flag_twin)
    with pytest.raises(materializer.MaterializationError, match="runtime key"):
        materializer.materialize([(family, index)], tmp_path / "build-dup")


def test_transition_mlp_sm120_rejects_multi_cta_cluster_and_wrong_tma_rank(tmp_path: Path) -> None:
    family = "transition_mlp"
    launch_abi = "transition_mlp_sm120_ptr_v1"
    index = _write_case(tmp_path / "source", family, kernel_sm=120, target_sm=120, launch_abi=launch_abi)
    _mutate_records(
        index,
        lambda value: value["variants"][0]["runtime_metadata"]["sm100_launch"]["tma_descriptors"]["w1"].update(rank=4),
    )
    with pytest.raises(materializer.MaterializationError, match=r"w1.rank must be 2"):
        materializer.verify_packs([(family, index)])

    index_cluster = _write_case(
        tmp_path / "source-cluster", family, kernel_sm=120, target_sm=120, launch_abi=launch_abi
    )
    _mutate_records(
        index_cluster,
        lambda value: value["variants"][0]["runtime_metadata"]["sm100_launch"].update(cluster_dims=[2, 1, 1]),
    )
    with pytest.raises(materializer.MaterializationError, match="cluster_dims"):
        materializer.verify_packs([(family, index_cluster)])
