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
"""Tuned kernel configuration for fused outer-product-mean."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace

from bionemo_ir._torch.utils.kernel import get_config_file_name, load_kernel_configs


@dataclass
class KernelConfig:
    """Machine-code configuration shared by source and CUBIN selection."""

    ab_dtype: str = "bf16"
    TILE_I: int = 4
    TILE_J: int = 8
    TILE_C: int = 32
    TILE_S: int = 32
    KO_TILE: int = 64
    num_stages: int = 3
    num_stages_w: int = 2
    reg_prefetch: bool = True
    vec_epilogue: bool = True
    swizzle: bool = True
    swizzle_ab: bool = True
    raster_factor: int = 8
    C: int = 32
    D: int = 32
    C_z: int = 128
    num_threads: int = 256
    atom_layout_s: tuple[int, int, int] = (2, 4, 1)
    atom_layout_o: tuple[int, int, int] = (2, 4, 1)

    def to_dict(self) -> dict:
        result = dict(self.__dict__)
        result["atom_layout_s"] = list(self.atom_layout_s)
        result["atom_layout_o"] = list(self.atom_layout_o)
        return result

    @staticmethod
    def from_dict(raw: dict) -> KernelConfig:
        config = KernelConfig()
        for key, value in raw.items():
            setattr(config, key, tuple(value) if key.startswith("atom_layout") else value)
        return config

    def config_key(self) -> tuple:
        return (
            self.ab_dtype,
            self.TILE_I,
            self.TILE_J,
            self.TILE_C,
            self.TILE_S,
            self.KO_TILE,
            self.num_stages,
            self.num_stages_w,
            self.reg_prefetch,
            self.vec_epilogue,
            self.swizzle,
            self.swizzle_ab,
            self.raster_factor,
            self.C,
            self.D,
            self.C_z,
            self.num_threads,
            tuple(self.atom_layout_s),
            tuple(self.atom_layout_o),
        )


@dataclass(frozen=True)
class Sm90KernelConfig:
    """Tile of the SM90 kernel (TMA + wgmma, warp specialized); shape-independent."""

    ab_dtype: str = "bf16"
    C: int = 32
    D: int = 32
    C_z: int = 128
    TI: int = 8  # i indices per CTA; the S-GEMM M is TI * C / csplit
    TJ: int = 6  # j indices per CTA; the S-GEMM N is TJ * D
    TILE_S: int = 32  # S-GEMM K tile
    stages: int = 4  # a/b ring depth
    KO: int = 64  # O-GEMM K tile (one W_o chunk)
    w_stages: int = 4  # W_o ring depth
    raster: int = 8  # L2 rasterization group
    rswap: int = 0  # rasterize in j strips instead of i strips
    o_lag: int = 1  # O-GEMM wgmma groups kept in flight across W_o chunks
    csplit: int = 1  # S-GEMM passes over the C axis
    zsep: int = 0  # 1: sZ gets its own SMEM instead of aliasing the a/b ring
    ptile: int = 1  # (i, j) tiles per CTA
    zstm: int = 0  # relayout the S-GEMM accumulator to SMEM with stmatrix

    @property
    def cz(self) -> int:
        return self.C_z

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @staticmethod
    def from_dict(raw: dict) -> Sm90KernelConfig:
        return Sm90KernelConfig(**raw)

    def config_key(self) -> tuple:
        return ("sm90", *self.__dict__.values())


@dataclass(frozen=True)
class Sm100KernelConfig:
    """Tile of the SM100/SM103 kernel (2-SM tcgen05, persistent); shape-independent."""

    ab_dtype: str = "bf16"
    C: int = 32
    D: int = 32
    C_z: int = 128
    cc: int = 4  # c values per chunk; a CTA owns 128 / cc rows i, the CTA pair cc columns j
    tile_s: int = 64  # S per a/b ring stage
    ab_stages: int = 3  # a/b ring depth
    w_stages: int = 4  # W_o ring depth, 64 columns per stage
    z_stages: int = 2  # relayout buffers, one chunk (or half of one) each
    raster: int = 0  # j tiles per raster band; 0 walks whole rows of j tiles
    epi_cols: int = 64  # output channels per TMA-store slice
    b_res: int = 0  # 0 streams b per chunk; n > 0 keeps a tile's b resident, serving S <= n * tile_s
    pairs: int = 1  # CTA pairs per cluster; 2 multicasts the shared a and W across two j tiles
    z_split: int = 1  # parts of a chunk per relayout buffer; 2 halves the buffers

    @property
    def cz(self) -> int:
        return self.C_z

    def to_dict(self) -> dict:
        # z_split postdates the shipped tables and CUBINs: whole-chunk buffers keep the identity they were
        # built under.
        return {k: v for k, v in self.__dict__.items() if k != "z_split" or v != 1}

    @staticmethod
    def from_dict(raw: dict) -> Sm100KernelConfig:
        return Sm100KernelConfig(**raw)

    def config_key(self) -> tuple:
        return ("sm100", *self.to_dict().values())


@dataclass(frozen=True)
class Sm120KernelConfig:
    """Tile of the SM120 kernel (TMA + mma.sync, 99 KiB per block); shape-independent."""

    ab_dtype: str = "bf16"
    C: int = 32
    D: int = 32
    C_z: int = 128
    TI: int = 8  # i indices per CTA; the S-GEMM M is TI * C / csplit
    TJ: int = 8  # j indices per CTA; the S-GEMM N is TJ * D
    TILE_S: int = 16  # S-GEMM K tile
    stages: int = 2  # a/b ring depth
    KO: int = 64  # O-GEMM K tile (one W_o chunk)
    w_stages: int = 2  # W_o ring depth
    csplit: int = 2  # S-GEMM passes over the C axis
    raster: int = 8  # i tiles per L2 rasterization group (0: i fastest over the whole grid)
    s_warps: int = 2  # warps along the S-GEMM's M
    o_warps: int = 2  # warps along the O-GEMM's M

    @property
    def cz(self) -> int:
        return self.C_z

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @staticmethod
    def from_dict(raw: dict) -> Sm120KernelConfig:
        return Sm120KernelConfig(**raw)

    def config_key(self) -> tuple:
        return ("sm120", *self.__dict__.values())


_KERNEL_C = 32
_KERNEL_D = 32
_KERNEL_CZ = 128
# Output widths the fused op serves: Boltz/OpenFold (128) and Protenix-v2 (256).
_SUPPORTED_CZ = (128, 256)

# The SM100 kernel's family. SM103 runs the same machine code; its tiles (configs/sm103.json) were swept on a B300
# (SM clock locked at 1500 MHz) at every pair N of the 17 benchmark samples and the four tuned depths. SM100's tiles
# stay within 1.3% of the best from N = 768 up, but run up to 13% slower from N = 336 to 656, where one 2-SM pair
# per cluster (C_z = 128) or rastered j tiles (S = 597, up to N = 640) win. The N = 640 and N = 656 buckets hold
# those; N = 768 and up keep SM100's tiles. SM107 (Vera Rubin, 212 SMs) runs it too, from configs/sm107.json: every
# anchor (N 256, 640, 960 and 1536; S 48 to 1536 at C_z = 128, 64 to 1024 at C_z = 256) starts from the tile SM103's
# table selects and keeps it unless a swept tile wins by more than 2% with norm_before 0 and 1 alike. The sweep also
# covered N = 192, 384, 512, 768 and 1144; those rows do not ship, so their N take the nearest shipped row's tiles.
_SM100_FAMILY = (100, 103, 107)

_OPM_CONFIGS_DIR = os.path.join(os.path.dirname(__file__), "configs")


# The default tile exceeds SM86/89 shared memory. The W_o slab (KO_TILE x C_z) shares
# the aliased S-GEMM ring, so the wider output halves KO_TILE.
_SMEM_CONSTRAINED_SMS = (86, 89)
_SMEM_CONSTRAINED_TILE_BY_CZ = {
    128: {"TILE_S": 16, "num_stages": 2, "KO_TILE": 32},
    256: {"TILE_S": 16, "num_stages": 2, "KO_TILE": 16},
}


def default_config(
    dtype_str: str, C: int = _KERNEL_C, D: int = _KERNEL_D, C_z: int = _KERNEL_CZ, sm: int | None = None
) -> KernelConfig:
    """Return the shipped fallback tile."""
    overrides = _SMEM_CONSTRAINED_TILE_BY_CZ.get(C_z, {}) if sm in _SMEM_CONSTRAINED_SMS else {}
    return KernelConfig(ab_dtype=dtype_str, C=C, D=D, C_z=C_z, **overrides)


# SM90 fallback tile per output width.
_SM90_DEFAULT_TILES = {
    128: {
        "TI": 8,
        "TJ": 6,
        "csplit": 1,
        "zsep": 0,
        "ptile": 1,
        "stages": 4,
        "KO": 64,
        "w_stages": 5,
        "o_lag": 1,
        "raster": 16,
        "zstm": 1,
    },
    256: {
        "TI": 8,
        "TJ": 8,
        "csplit": 2,
        "zsep": 0,
        "ptile": 1,
        "stages": 5,
        "KO": 64,
        "w_stages": 3,
        "o_lag": 0,
        "raster": 8,
        "zstm": 1,
    },
}


def sm90_default_config(dtype_str: str, C_z: int = _KERNEL_CZ) -> Sm90KernelConfig:
    """Return the SM90 fallback tile for ``C_z``."""
    return Sm90KernelConfig(ab_dtype=dtype_str, C_z=C_z, **_SM90_DEFAULT_TILES[C_z])


# SM100/SM103 fallback tile per output width. It streams b, so it serves every S.
_SM100_DEFAULT_TILES = {
    128: {"cc": 4, "tile_s": 64, "ab_stages": 4, "w_stages": 4, "z_stages": 2, "epi_cols": 64},
    256: {"cc": 4, "tile_s": 64, "ab_stages": 3, "w_stages": 4, "z_stages": 2, "epi_cols": 32},
}


def sm100_default_config(dtype_str: str, C_z: int = _KERNEL_CZ) -> Sm100KernelConfig:
    """Return the SM100/SM103 fallback tile for ``C_z``."""
    return Sm100KernelConfig(ab_dtype=dtype_str, C_z=C_z, **_SM100_DEFAULT_TILES[C_z])


def sm100_holds(config: Sm100KernelConfig, S: int) -> bool:
    """Whether ``config`` serves depth ``S``: it streams ``b``, or its resident ``b`` holds ``S``."""
    return not config.b_res or -(-S // config.tile_s) <= config.b_res


def sm100_fit(config: Sm100KernelConfig, S: int) -> Sm100KernelConfig:
    """``config``, or the streaming fallback tile when its resident ``b`` cannot hold ``S``."""
    return config if sm100_holds(config, S) else sm100_default_config(config.ab_dtype, config.C_z)


def sm100_a_chunks(sm_version: int, C_z: int) -> tuple[int, ...]:
    """The chunk width ``cc`` of every tile the SM100 selector can pick on ``sm_version`` for ``C_z``: the table's
    and the default it falls back to."""
    bundle = load_kernel_configs(_OPM_CONFIGS_DIR, get_config_file_name(sm_version))
    raws = bundle.configs.values() if bundle is not None and bundle.kernel_abi == "sm100" else ()
    chunks = {Sm100KernelConfig.from_dict(raw).cc for raw in raws if raw.get("C_z", _KERNEL_CZ) == C_z}
    return tuple(sorted(chunks | {sm100_default_config("bf16", C_z).cc}))


# SM120 tiles per output width: (max_s, tile) rows by increasing MSA depth, the last serving every deeper MSA. Every
# tile owns 8 x 8 pairs over two C passes; the relayout half (32 KiB) and the epilogue staging share one buffer, so
# the rings get the rest of the 99 KiB. On an RTX PRO 6000 Blackwell Server (188 SMs) under CUDA-graph replay at
# N = 64-768, C_z = 128 runs 16-deep S tiles behind a 2 x 64-column W_o ring up to S = 1024, by up to 10% over the
# deep tile; deeper, 32-deep S tiles behind a 2 x 32-column ring run 1-10% faster, most at S = 8192. At C_z = 256 a
# 32-deep S tile leaves room for only a 2 x 16-column ring, whose per-chunk waits cost more than the halved S steps
# save through S = 4096 in BF16 (by up to 7%), so the 16-deep tile behind a 2 x 32-column ring serves those depths.
# Past them the 32-deep tile runs 0-4% faster in BF16 and 4-9% in FP16, which gains up to 4% from S = 3072.
_SM120_TILES = {
    128: (
        (1024, {"TILE_S": 16, "stages": 2, "KO": 64, "w_stages": 2}),
        (None, {"TILE_S": 32, "stages": 2, "KO": 32, "w_stages": 2}),
    ),
    256: (
        (4096, {"TILE_S": 16, "stages": 2, "KO": 32, "w_stages": 2}),
        (None, {"TILE_S": 32, "stages": 2, "KO": 16, "w_stages": 2}),
    ),
}


# The last of a few waves of 8 x 8 tiles leaves most SMs idle. Below max(1, sqrt(S) / 8) waves a call runs its row's
# tile on 4 x 8 pairs in one C pass instead, which launches twice the CTAs; each W_o chunk then serves half the rows,
# a cost that deeper MSAs amortize. On the RTX PRO 6000 at S = 64-16384 and N = 64-640, in BF16 and FP16, this choice
# runs up to 1.99x faster than the 8 x 8 tile and stays within 3% of the faster tile at every shape.
_SM120_NARROW_TILE = {"TI": 4, "TJ": 8, "csplit": 1}


def sm120_default_config(
    dtype_str: str, C_z: int = _KERNEL_CZ, S: int = 0, I: int = 0, J: int = 0, num_sms: int = 0
) -> Sm120KernelConfig:
    """Return the SM120 tile for ``C_z`` at MSA depth ``S``; given ``num_sms``, the narrow tile when the ``[I, J]``
    pairs of one batch element fill too few waves."""
    tile = next(tile for max_s, tile in _SM120_TILES[C_z] if max_s is None or S <= max_s)
    config = Sm120KernelConfig(ab_dtype=dtype_str, C_z=C_z, **tile)
    waves = math.ceil(I / config.TI) * math.ceil(J / config.TJ) / num_sms if num_sms else math.inf
    return replace(config, **_SM120_NARROW_TILE) if waves < max(1.0, math.sqrt(S) / 8) else config


def sm120_default_configs(dtype_str: str, C_z: int = _KERNEL_CZ) -> tuple[Sm120KernelConfig, ...]:
    """Return every SM120 tile :func:`sm120_default_config` can select for ``C_z``.

    Yields each depth row's wide and narrow tile in order.

    Args:
        dtype_str: Input element dtype key (``"bf16"`` or ``"fp16"``).
        C_z: Pair output width; supports ``128`` and ``256``.
    """
    configs: list[Sm120KernelConfig] = []
    for _, tile in _SM120_TILES[C_z]:
        wide = Sm120KernelConfig(ab_dtype=dtype_str, C_z=C_z, **tile)
        configs.append(wide)
        configs.append(replace(wide, **_SM120_NARROW_TILE))
    return tuple(configs)


type OpmConfig = KernelConfig | Sm90KernelConfig | Sm100KernelConfig | Sm120KernelConfig


def config_identity(config: OpmConfig) -> str:
    """Return the CUBIN selection identity."""
    return "|".join(
        ",".join(str(item) for item in value) if isinstance(value, tuple) else str(value)
        for value in config.config_key()
    )


def _parse_key(key: str):
    """``"N=128|S=256|nb=1|bias=1|dt=bf16[|cz=256]"`` -> (N, S, norm_before, has_bias, dt)."""
    p = dict(kv.split("=", 1) for kv in key.split("|"))
    return int(p["N"]), int(p["S"]), p["nb"] == "1", p["bias"] == "1", p["dt"]


def _select_opm_config_bucket(
    sm_version: int,
    I: int,
    J: int,
    S: int,
    norm_before: bool,
    has_bias: bool,
    dtype_str: str,
    C: int = _KERNEL_C,
    D: int = _KERNEL_D,
    C_z: int = _KERNEL_CZ,
    num_sms: int = 0,
) -> tuple[OpmConfig, tuple[OpmConfig, ...]]:
    """Return the nearest-S config and unique configs in its nearest-N bucket.

    On SM120, ``num_sms`` only drives the narrow-tile decision in :func:`sm120_default_config`; the kernel
    constructor and CUBIN launcher obtain the persistent launch grid's SM count separately.
    """
    bundle = load_kernel_configs(_OPM_CONFIGS_DIR, get_config_file_name(sm_version))
    sm90 = bundle is not None and bundle.kernel_abi == "sm90"
    sm100 = bundle.kernel_abi == "sm100" if bundle is not None else sm_version in _SM100_FAMILY
    sm120 = bundle.kernel_abi == "sm120" if bundle is not None else sm_version == 120
    if sm90 and dtype_str != "bf16":
        # The SM90 kernel is bf16-only; other dtypes keep the SM80 kernel.
        default = default_config(dtype_str, C=C, D=D, C_z=C_z, sm=sm_version)
        return default, (default,)
    config_cls = (
        Sm100KernelConfig if sm100 else Sm90KernelConfig if sm90 else Sm120KernelConfig if sm120 else KernelConfig
    )
    # SM100 and SM120 tiles are tuned in bf16 and serve fp16 unchanged.
    any_dtype = sm100 or sm120

    def load(raw: dict) -> OpmConfig:
        return config_cls.from_dict(dict(raw, ab_dtype=dtype_str) if any_dtype else raw)

    def fit(config: OpmConfig) -> OpmConfig:
        return sm100_fit(config, S) if sm100 else config

    if bundle is not None:
        side = math.sqrt(float(I) * float(J))
        candidates = []
        for key in bundle.configs:
            kN, kS, knb, kbias, kdt = _parse_key(key)
            raw = bundle.configs[key]
            if (kdt != dtype_str and not any_dtype) or (
                raw.get("C", _KERNEL_C),
                raw.get("D", _KERNEL_D),
                raw.get("C_z", _KERNEL_CZ),
            ) != (C, D, C_z):
                continue
            # SM90, SM100 and SM120 tiles serve every flag combination; SM80 tiles are tuned per flag.
            if not (sm90 or any_dtype) and (knb != norm_before or kbias != has_bias):
                continue
            candidates.append((kN, kS, key))
        if candidates:
            n_bucket = min({kN for kN, _, _ in candidates}, key=lambda kN: (abs(kN - side), kN))
            in_bucket = [candidate for candidate in candidates if candidate[0] == n_bucket]
            # SM100: the nearest S among the tiles whose resident b holds S; fit() streams when none does.
            holding = [c for c in in_bucket if not sm100 or sm100_holds(load(bundle.configs[c[2]]), S)]
            _, _, best_key = min(holding or in_bucket, key=lambda candidate: (abs(candidate[1] - S), candidate[1]))
            selected = fit(load(bundle.configs[best_key]))
            variants = {}
            for _, _, key in sorted(in_bucket, key=lambda candidate: candidate[1]):
                config = fit(load(bundle.configs[key]))
                variants.setdefault(config.config_key(), config)
            return selected, tuple(variants.values())
    if sm100:
        default = sm100_default_config(dtype_str, C_z=C_z)
    elif sm90:
        default = sm90_default_config(dtype_str, C_z=C_z)
    elif sm120:
        default = sm120_default_config(dtype_str, C_z=C_z, S=S, I=I, J=J, num_sms=num_sms)
    else:
        default = default_config(dtype_str, C=C, D=D, C_z=C_z, sm=sm_version)
    return default, (default,)


def select_opm_config(
    sm_version: int,
    I: int,
    J: int,
    S: int,
    norm_before: bool,
    has_bias: bool,
    dtype_str: str,
    C: int = _KERNEL_C,
    D: int = _KERNEL_D,
    C_z: int = _KERNEL_CZ,
    num_sms: int = 0,
) -> OpmConfig:
    """Select the nearest-S config from the nearest tuned N bucket."""
    return _select_opm_config_bucket(
        sm_version, I, J, S, norm_before, has_bias, dtype_str, C=C, D=D, C_z=C_z, num_sms=num_sms
    )[0]
