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
"""Shared torch helpers: RNG, tensors, auto-chunking, and kernel backends."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from . import kernel

if TYPE_CHECKING:
    from .auto_chunk import (
        AUTOCHUNK_MIN_AUTO,
        CHUNK_REGISTRY,
        CHUNK_TIER_LADDER,
        CONFIDENCE_PAIR_EMBEDDING,
        CONFIDENCE_PAIR_PROJECTION,
        CONFIDENCE_TRIANGLE_ATTENTION,
        CONTACT_PROB,
        DEFAULT_AUTOCHUNK_MIN,
        DEFAULT_AUTOCHUNK_MIN_REF,
        DEFAULT_MSA_AUTOCHUNK_MIN,
        DEFAULT_MSA_CHUNK_ROWS,
        DEFAULT_PAIR_CHUNK_ROWS,
        DEFAULT_PAIR_TRANSITION_POLICY,
        DIFFUSION_CONDITIONING_PROJECTION,
        DIFFUSION_PAIR_TRANSITION,
        INPUT_EMBEDDER_PAIR_BUILD,
        MSA_TRANSITION,
        OUTER_PRODUCT_MEAN,
        PAIR_CHUNK_OPS,
        PAIR_TRANSITION,
        PAIR_WEIGHTED_AVERAGING,
        RECYCLE_PAIR_UPDATE,
        TRIANGLE_ATTENTION,
        ChunkPolicy,
        ChunkRegistry,
        build_pair_chunk_overrides,
        chunk_apply,
        chunk_scope,
        default_autochunk_min,
        iter_chunks,
        select_chunk_overrides,
    )
    from .common import (
        _deterministic_algorithms,
        commit_graph_safe_generator,
        make_graph_safe_generator,
        recursive_calling_load_weights,
        safe_generator,
    )
    from .kernel import (
        CuTeDSLKernelLibraryError,
        CuTeDSLKernelLibraryExecutable,
        CuTeDSLKernelLibraryUnavailable,
        CuTeDSLKernelVariantUnavailable,
        KernelConfigBundle,
        KernelSourceUnavailable,
        get_config_file_name,
        launch_compiled_kernel,
        load_kernel_configs,
        load_source_module,
        populate_compiled_cache_from_library,
        require_kernel_backend,
        resolve_implementation,
        tensor_s1_d0,
        tensor_s2_d1,
        tensor_s3_d2,
        tensor_s4_d3,
    )
    from .tensor import (
        batched_gather,
        dict_map,
        dict_multimap,
        dist_one_hot,
        flatten_final_dims,
        masked_mean,
        pad_dim,
        permute_final_dims,
        tensor_tree_map,
        tree_map,
    )

__all__ = [
    "AUTOCHUNK_MIN_AUTO",
    "CHUNK_REGISTRY",
    "CHUNK_TIER_LADDER",
    "CONTACT_PROB",
    "CONFIDENCE_PAIR_EMBEDDING",
    "CONFIDENCE_PAIR_PROJECTION",
    "CONFIDENCE_TRIANGLE_ATTENTION",
    "CuTeDSLKernelLibraryError",
    "CuTeDSLKernelLibraryExecutable",
    "CuTeDSLKernelLibraryUnavailable",
    "CuTeDSLKernelVariantUnavailable",
    "DEFAULT_AUTOCHUNK_MIN",
    "DEFAULT_AUTOCHUNK_MIN_REF",
    "DEFAULT_MSA_AUTOCHUNK_MIN",
    "DEFAULT_MSA_CHUNK_ROWS",
    "DEFAULT_PAIR_CHUNK_ROWS",
    "DEFAULT_PAIR_TRANSITION_POLICY",
    "DIFFUSION_CONDITIONING_PROJECTION",
    "DIFFUSION_PAIR_TRANSITION",
    "INPUT_EMBEDDER_PAIR_BUILD",
    "KernelConfigBundle",
    "KernelSourceUnavailable",
    "MSA_TRANSITION",
    "OUTER_PRODUCT_MEAN",
    "PAIR_CHUNK_OPS",
    "PAIR_TRANSITION",
    "PAIR_WEIGHTED_AVERAGING",
    "RECYCLE_PAIR_UPDATE",
    "TRIANGLE_ATTENTION",
    "ChunkPolicy",
    "ChunkRegistry",
    "_deterministic_algorithms",
    "batched_gather",
    "build_pair_chunk_overrides",
    "chunk_apply",
    "chunk_scope",
    "commit_graph_safe_generator",
    "default_autochunk_min",
    "dict_map",
    "dict_multimap",
    "dist_one_hot",
    "flatten_final_dims",
    "get_config_file_name",
    "iter_chunks",
    "launch_compiled_kernel",
    "load_kernel_configs",
    "load_source_module",
    "make_graph_safe_generator",
    "masked_mean",
    "pad_dim",
    "permute_final_dims",
    "populate_compiled_cache_from_library",
    "recursive_calling_load_weights",
    "require_kernel_backend",
    "resolve_implementation",
    "safe_generator",
    "select_chunk_overrides",
    "tensor_s1_d0",
    "tensor_s2_d1",
    "tensor_s3_d2",
    "tensor_s4_d3",
    "tensor_tree_map",
    "tree_map",
]


def __getattr__(name: str) -> Any:
    """Keep the installation check independent of PyTorch and the CUDA runtime."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name in kernel.__all__:
        module = ".kernel"
    elif name in {
        "_deterministic_algorithms",
        "commit_graph_safe_generator",
        "make_graph_safe_generator",
        "recursive_calling_load_weights",
        "safe_generator",
    }:
        module = ".common"
    elif name in {
        "batched_gather",
        "dict_map",
        "dict_multimap",
        "dist_one_hot",
        "flatten_final_dims",
        "masked_mean",
        "pad_dim",
        "permute_final_dims",
        "tensor_tree_map",
        "tree_map",
    }:
        module = ".tensor"
    else:
        module = ".auto_chunk"
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
