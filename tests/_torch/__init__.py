# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import contextlib
import importlib.util
import os
import sys
from collections.abc import Callable, Iterator
from types import ModuleType

import pytest
import torch

from bionemo_ir._torch.utils.kernel import _cutedsl_kernel_library as library_runtime

SM_VERSION: int = (
    torch.cuda.get_device_capability()[0] * 10 + torch.cuda.get_device_capability()[1]
    if torch.cuda.is_available()
    else 0
)


def init_module_weights(module: "torch.nn.Module", std: float = 0.02, *, post_load: bool = True) -> "torch.nn.Module":
    """Fill a module's parameters with finite values in-place.

    TRT-BNM ``Linear`` allocates its weights with ``torch.empty`` and defers
    real initialization to a checkpoint load. Tests that build a module but
    never load weights therefore run on uninitialized memory: it reads as
    zeros on a fresh CUDA context (benign), but as arbitrary garbage once a
    prior test has dirtied the allocator — which then overflows downstream
    kernels (e.g. attention softmax) to NaN. Initializing here makes such
    tests deterministic and independent of execution order.

    Norm scales (1-D ``*.weight``) are set to 1, biases to 0, and matrix
    weights to a small normal. Every submodule's ``post_load_weights`` then
    runs, as after a checkpoint load, so state derived from the weights
    (such as the TriMul KF chain's folds) matches them; ``post_load=False``
    leaves that to the caller.
    """
    with torch.no_grad():
        for name, p in module.named_parameters():
            if p.dim() >= 2:
                p.normal_(0.0, std)
            elif name.endswith("weight"):
                p.fill_(1.0)
            else:
                p.zero_()
    return run_post_load_weights(module) if post_load else module


def run_post_load_weights(module: "torch.nn.Module") -> "torch.nn.Module":
    """Run every submodule's ``post_load_weights``, as ``recursive_calling_load_weights`` does after a load.

    Tests that fill weights in place call this afterwards, so that state derived from the weights, such as the
    TriMul KF chain's and the transition layers' folded weights, matches them.
    """
    for submodule in module.modules():
        post_load_weights = getattr(submodule, "post_load_weights", None)
        if post_load_weights is not None:
            post_load_weights()
    return module


# The generic CuTeDSL SM range (Ampere through Hopper). Most kernels run on
# the whole range; ``skip_if_no_cutedsl`` / ``skip_if_cutedsl`` look up an
# op-specific override below by op name when one is supplied.
_CUTEDSL_SUPPORTED_SM = (80, 86, 89, 90)

# Per-op CuTeDSL SM overrides. Most kernels run on the generic range from their
# dispatch / config coverage in ``bionemo_ir/_torch``:
#   * gated_sigmoid            -- additionally ships a Blackwell kernel with
#                                 its own ``sm_*a`` image for SM100, SM103,
#                                 SM120 and SM121.
#   * dual_gemm_x_x / x0_x1     -- additionally ship native Blackwell kernels
#                                 with ``sm100`` and ``sm103`` configs (the SM90
#                                 ping-pong is just the kernel the ``sm90``
#                                 configs resolve to, not a distinct op).
#   * outer_product_mean        -- additionally ships native Blackwell kernels
#                                 for SM100/103/107 (tcgen05) and SM120.
#   * adaln_layernorm_sigmoid   -- runs on every SM (``sm < 90`` uses the
#                                 default single-bucket schedule).
#   * pairwise_attention        -- left-mask kernels ship Ampere (SM80) +
#                                 Hopper (SM90) classes with configs for
#                                 80/86/89/90, and a native Blackwell kernel
#                                 for SM100/103/107.
#   * triangle_attention        -- additionally ships native Blackwell
#                                 implementations for SM100/103/107 and SM120.
# Add an entry only when an op's kernel support genuinely diverges from the
# generic range; ``skip_if_no_cutedsl`` / ``skip_if_cutedsl`` then honor it.
# (Tests that assert an SM-specific *kernel path* should use a direct SM
# gate like ``skip_if_not_sm90`` instead -- that's a test requirement, not an
# op-support fact.)
_CUTEDSL_OP_SUPPORTED_SM: "dict[str, tuple[int, ...]]" = {
    "gated_sigmoid": (80, 86, 89, 90, 100, 103, 107, 120, 121),
    "dual_gemm_x0_x1": (80, 86, 89, 90, 100, 103, 107, 120),
    "dual_gemm_x_x": (80, 86, 89, 90, 100, 103, 107, 120),
    "outer_product_mean": (80, 86, 89, 90, 100, 103, 107, 120),
    "pair_weighted_averaging": (80, 90, 100, 103, 107, 120, 121),
    "pairwise_attention": (80, 86, 89, 90, 100, 103, 107, 120),
    "triangle_attention": (80, 86, 89, 90, 100, 103, 107, 120),
    "transition_mlp": (80, 86, 89, 90, 100, 103),
    "conditioned_transition_mlp": (100, 103, 107, 120),
}

CUTEDSL_TEST_MODES_ENV = "BIOIR_TEST_CUTEDSL_MODES"
_CUTEDSL_TEST_MODES = ("source", "cubin")
_COMPILER_MODULES = ("cutlass", "tvm_ffi")
_CUTEDSL_MODE_CACHES: dict[tuple[type, str], dict] = {}


def source_module_available(source_module: str | None) -> bool:
    """Whether ``source_module`` can be imported in this build.

    A public checkout has no ``_source`` adapter — the sync withholds
    ``**/_source.py`` — and an environment without the ``cutedsl`` dependency
    group cannot compile one, so anything that reaches one has to be skipped
    rather than fail there.
    """
    try:
        return (
            source_module is not None
            and importlib.util.find_spec(source_module) is not None
            and importlib.util.find_spec("cutlass") is not None
        )
    except (ImportError, ModuleNotFoundError):
        return False


def cutedsl_test_modes(source_module: str | None = None) -> tuple[str, ...]:
    """Return the explicitly requested CuTeDSL implementation test modes.

    A build carrying kernel sources defaults to ``source`` when
    ``source_module`` exists; a source-free build defaults to ``cubin``. Set
    ``BIOIR_TEST_CUTEDSL_MODES=source,cubin`` to exercise both paths.
    Requesting ``source`` is strict: tests must fail rather than silently
    falling back to CUBINs when kernel sources are unavailable.
    """
    raw_modes = os.getenv(CUTEDSL_TEST_MODES_ENV)
    if raw_modes is None:
        return ("source",) if source_module_available(source_module) else ("cubin",)

    modes = tuple(dict.fromkeys(mode.strip().lower() for mode in raw_modes.split(",") if mode.strip()))
    if not modes:
        raise pytest.UsageError(f"{CUTEDSL_TEST_MODES_ENV} must select at least one of {_CUTEDSL_TEST_MODES}")

    invalid = sorted(set(modes) - set(_CUTEDSL_TEST_MODES))
    if invalid:
        raise pytest.UsageError(
            f"{CUTEDSL_TEST_MODES_ENV} contains unsupported modes {invalid}; choose from {_CUTEDSL_TEST_MODES}"
        )
    return modes


def require_cubin_library() -> ModuleType:
    """The CUBIN launcher extension, or fail the test that asked for it.

    Delegates to the runtime loader rather than importing here. One cache per
    process is the point: a second import site would still re-enter
    ``PyInit__cutedsl_kernels`` after the other had already failed, and
    nanobind aborts the interpreter on the duplicate enum registration
    instead of raising.
    """
    try:
        return library_runtime._load_kernel_library()
    except library_runtime.CuTeDSLKernelLibraryUnavailable as error:
        pytest.fail(f"CUBIN test mode requires the _cutedsl_kernels extension: {error}")


def require_cubin_family(family: str) -> None:
    """Skip a CUBIN-mode test of a family the extension does not carry yet.

    A new family's kernel directory, and with it its extension submodule, lands
    only after the protected publisher has added the family's CUBIN corpus.
    """
    if not hasattr(require_cubin_library(), family):
        pytest.skip(f"this _cutedsl_kernels extension carries no {family} family yet")


def gated_sigmoid_cubin_sms() -> frozenset[int]:
    """SMs with a gated-sigmoid image in the installed kernel library.

    Asks the extension, so it also works from a wheel, which has no ``cpp/`` source tree.
    """
    launcher = getattr(require_cubin_library(), "gated_sigmoid", None)
    return frozenset(spec.target_sm for spec in launcher.kernel_specs()) if launcher is not None else frozenset()


def run_cutedsl_test_mode(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    backend: type,
    module,
    operation: Callable[[], torch.Tensor],
) -> torch.Tensor:
    """Run twice through exactly one source/CUBIN path and verify dispatch."""
    monkeypatch.delenv("CUTEDSL_FORCE_CUBIN", raising=False)
    cache = _CUTEDSL_MODE_CACHES.setdefault((backend, mode), {})
    monkeypatch.setattr(backend, "_compiled_cache", cache)

    if mode == "cubin":
        monkeypatch.setenv("CUTEDSL_FORCE_CUBIN", "1")
        monkeypatch.setattr(library_runtime, "_kernel_library", None)
        # The CUBIN path must run without the CuTeDSL compiler installed.
        compiler = [name for name in sys.modules if name.partition(".")[0] in _COMPILER_MODULES]
        for name in {*compiler, *_COMPILER_MODULES}:
            monkeypatch.setitem(sys.modules, name, None)
    else:

        def reject_cubin(*_args, **_kwargs):
            raise AssertionError("source test mode unexpectedly fell back to the CUBIN library")

        monkeypatch.setattr(module, "populate_compiled_cache_from_library", reject_cubin)

    operation()
    result = operation()
    assert cache
    is_library = all(isinstance(value, library_runtime.CuTeDSLKernelLibraryExecutable) for value in cache.values())
    assert is_library == (mode == "cubin")
    return result


def _cute_backends() -> set[type]:
    from bionemo_ir.dsl_kernels.cute_cache import CuteKernelCache

    found: set[type] = set()
    pending = [CuteKernelCache]
    while pending:
        for subclass in pending.pop().__subclasses__():
            if subclass not in found:
                found.add(subclass)
                pending.append(subclass)
    return {backend for backend in found if "_compiled_cache" in vars(backend)}


@contextlib.contextmanager
def packaged_cubin_kernels() -> Iterator[None]:
    """Run CuTeDSL ops from the packaged CUBINs, leaving source-mode caches cold.

    For tests whose property does not depend on how a kernel was built: graph
    capture, batching and pipeline plumbing. The per-op tests own source-mode
    coverage, so these skip its compilation.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUTEDSL_FORCE_CUBIN", "1")
        patched = _cute_backends()
        for backend in patched:
            patch.setattr(backend, "_compiled_cache", {})
        try:
            yield
        finally:
            # Backends first imported inside the block started empty.
            for backend in _cute_backends() - patched:
                backend._compiled_cache.clear()


def _cutedsl_supported_sm(op_name: str | None = None) -> tuple[int, ...]:
    """SM versions the CuTeDSL kernel for *op_name* supports.

    Unknown / ``None`` op names fall back to the generic CuTeDSL range.
    """
    return _CUTEDSL_OP_SUPPORTED_SM.get(op_name, _CUTEDSL_SUPPORTED_SM)


def _cutedsl_skip_reason(supported: tuple[int, ...]) -> str:
    return f"CuTeDSL kernel requires SM{'/'.join(str(s) for s in supported)} (current SM{SM_VERSION})"


SKIP_CUTEDSL_REASON = _cutedsl_skip_reason(_CUTEDSL_SUPPORTED_SM)

skip_cutedsl = pytest.mark.skipif(
    SM_VERSION not in _CUTEDSL_SUPPORTED_SM,
    reason=SKIP_CUTEDSL_REASON,
)


def skip_cutedsl_for(op_name: str):
    """Return a pytest marker for one op's registered CuTeDSL SM range."""
    supported = _cutedsl_supported_sm(op_name)
    return pytest.mark.skipif(SM_VERSION not in supported, reason=_cutedsl_skip_reason(supported))


def skip_if_no_cutedsl(op_name: str | None = None):
    """Call inside a test body to skip when the current GPU can't run the
    CuTeDSL kernel for *op_name*.

    Args:
        op_name: Optional op identifier. Architecture-specific kernels (e.g.
            ``"dual_gemm_sm90"``, the Hopper-only ping-pong dual GEMM) are
            checked against their own SM set; ``None`` or any unlisted name
            uses the generic CuTeDSL range.
    """
    supported = _cutedsl_supported_sm(op_name)
    if SM_VERSION not in supported:
        pytest.skip(_cutedsl_skip_reason(supported))


def skip_if_cutedsl(backend_name: str, op_name: str | None = None):
    """Skip if *backend_name* is ``"CuTeDSL"`` and the current GPU can't run
    the CuTeDSL kernel for *op_name*.

    Args:
        backend_name: Attention / module backend selected by the test; the
            check is a no-op unless it is ``"CuTeDSL"``.
        op_name: Optional op identifier classified against
            ``_CUTEDSL_OP_SUPPORTED_SM`` (e.g. ``"triangle_attention"``).
            ``None`` or any unlisted name uses the generic CuTeDSL range.
    """
    if backend_name != "CuTeDSL":
        return
    supported = _cutedsl_supported_sm(op_name)
    if SM_VERSION not in supported:
        pytest.skip(_cutedsl_skip_reason(supported))


def skip_if_not_sm90():
    """Skip when the current GPU isn't Hopper (SM90).

    For tests that assert / exercise an SM90-specific *kernel path* (e.g.
    the Hopper ping-pong dual GEMM) rather than just needing *a* CuTeDSL
    kernel for the op.
    """
    if SM_VERSION != 90:
        pytest.skip(f"requires SM90 (current SM{SM_VERSION})")


def skip_if_not_sm100_family(*, sm107: bool = False) -> None:
    """Skip when the current GPU cannot run the native SM100 launch ABI.

    ``sm107=True`` also admits Vera Rubin (SM107), for ops that ship SM107 configs for the ``sm100`` ABI.
    """
    supported = (100, 103, 107) if sm107 else (100, 103)
    if SM_VERSION not in supported:
        pytest.skip(f"requires SM{'/SM'.join(map(str, supported))} (current SM{SM_VERSION})")


def skip_if_epilogue_tile_exceeds_smem(backend) -> None:
    """Skip when the SM80 attention-epilogue tile ``backend`` builds needs more shared memory than this GPU has.

    The SM80 kernel runs on any SM80+ GPU, so tests pin other SMs' tunings; an A100 tile can ask for more
    than the 99 KiB per block of an SM86 or SM89 part, whose launch then fails with an invalid value.
    """
    from bionemo_ir._torch.custom_ops.attn_epilogue import _source

    tuning = backend._tuning()
    heads, head_dim, channels = backend._shape
    kernel = _source.make_kernel(
        tuning.kernel_abi,
        tuning.tile_params,
        heads,
        head_dim,
        has_bias=backend._has_bias,
        has_output_gate=backend._has_output_gate,
        channels=channels,
        kernel_variant=tuning.kernel_variant,
    )
    needed = kernel.dynamic_smem_bytes(
        kernel.bM, kernel.bK, kernel.num_stages, kernel.has_output_gate, kernel.bN, kernel.atom_layout_mnk[2]
    )
    available = torch.cuda.get_device_properties(torch.cuda.current_device()).shared_memory_per_block_optin
    if needed > available:
        pytest.skip(
            f"the SM{backend._sm_version} R={tuning.rows} epilogue tile needs {needed} bytes of shared memory "
            f"per block; this GPU has {available}"
        )


def make_left_aligned_mask(
    *shape: int,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cuda",
    n_valid: torch.Tensor | None = None,
    min_valid: int = 1,
) -> torch.Tensor:
    """Return a left-aligned 0/1 mask of the given shape (last dim is the
    masked axis).

    For each leading-dim slice, the last dim is filled with ``1`` for the
    first ``n`` positions and ``0`` afterwards, with ``n`` drawn uniformly
    from ``[min_valid, last_dim]`` (or supplied via ``n_valid``).

    The CuTeDSL triangle attention left-mask kernel requires this layout,
    and ``pair_mask = seq_mask[..., None] * seq_mask[..., None, :]`` built
    from a left-aligned ``seq_mask`` is also left-aligned.

    Args:
        shape: Tensor shape; the last dim is the axis along which the mask
            is left-aligned.
        dtype: Output dtype (typically ``float32`` or a half dtype).
        device: Output device.
        n_valid: Optional tensor of shape ``shape[:-1]`` giving the count of
            leading 1s per row. If omitted, drawn uniformly per row.
        min_valid: Lower bound for the random count when ``n_valid`` is None.
    """
    assert len(shape) >= 1, "shape must have at least one dimension"
    last = shape[-1]
    leading = shape[:-1] or (1,)
    if n_valid is None:
        n_valid = torch.randint(low=min_valid, high=last + 1, size=leading, device=device, dtype=torch.int64)
    else:
        n_valid = n_valid.to(device=device, dtype=torch.int64)
        assert tuple(n_valid.shape) == tuple(leading), (
            f"n_valid shape {tuple(n_valid.shape)} != leading {tuple(leading)}"
        )
    arange = torch.arange(last, device=device).expand(*leading, last)
    mask = (arange < n_valid.unsqueeze(-1)).to(dtype=dtype)
    return mask.reshape(shape)


def make_left_aligned_pair_mask(
    bs: int,
    n: int,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cuda",
    n_valid: torch.Tensor | None = None,
    min_valid: int = 1,
) -> torch.Tensor:
    """Return a ``[bs, n, n]`` pair mask = outer product of a left-aligned
    1D ``seq_mask`` of shape ``[bs, n]``.

    This matches the CuTeDSL triangle-attention left-mask kernel's contract:
    every row ``pair_mask[b, i, :]`` is left-aligned with the same number
    of leading 1s for all valid ``i``, and zero for padded ``i``.
    """
    seq_mask = make_left_aligned_mask(bs, n, dtype=dtype, device=device, n_valid=n_valid, min_valid=min_valid)
    return seq_mask[..., None] * seq_mask[..., None, :]
