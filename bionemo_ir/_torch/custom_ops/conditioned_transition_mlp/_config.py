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
"""Configs of the conditioned transition MLP.

One ``configs/CT{width}_H{hidden}_sm{sm}.json`` per shape the kernel serves.

On SM100, SM103, and SM107, each entry is keyed ``act=<activation>|tile=<tile>`` and holds the kernel's constructor
arguments for one kind of call::

    {"kernel_abi": "sm100", "configs": {"act=silu_gate|tile=base": {...}, "act=silu_gate_3way|tile=base": {...}}}

The activation is the 2-way SwiGLU (``silu_gate``) or the 3-way one (``silu_gate_3way``), and each has a ``base`` tile,
which runs any call. ``staged`` stages each atom's conditioning in shared memory, which pays off when a call has at
most one row tile per CTA pair. ``sample_major`` and ``sample_stream`` take a call whose rows are ``samples`` copies of
the atoms in sample-major tiles of whole atoms, which read each atom's conditioning once; the first stages it, the
second streams it. :func:`choose_config` picks one of an activation's tiles per call.

On SM120, ``kernel_variant`` distinguishes the single-kernel width (``"single"``, e.g. ``CT128_H256``) from the
three-stage pipeline (``"staged"``, e.g. ``CT768_H1536``). Each activation declares its shipped variants and wave-aware
dispatch rules; :func:`choose_sm120_single` and :func:`choose_sm120_staged` select them per call.

The file names carry ``CT`` so that the transition families' files can share one ``BIOIR_TUNED_CONFIG_FOLDER``.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

from bionemo_ir._torch.utils.kernel import get_config_file_name, load_kernel_configs

CONFIGS_DIR = Path(__file__).with_name("configs")
# SM103 runs the SM100 kernel ABI from images compiled for it. Its configs copy SM100's (B200-measured) until a B300
# tunes them. SM120 runs its native warp-MMA single-kernel and 3-stage pipelines.
KERNEL_ABIS = {100: "sm100", 103: "sm100", 107: "sm100", 120: "sm120"}
#: W1 row blocks per activation: the SwiGLU's value and gate rows, then for the 3-way one its second value rows.
W1_BLOCKS = {"silu_gate": 2, "silu_gate_3way": 3}
ACTIVATIONS = tuple(W1_BLOCKS)
#: Every SM100 tile a bundle may name, by the calls it serves; see the module docstring.
TILES = ("base", "staged", "sample_major", "sample_stream")
#: Valid SM120 bundle variants: single-kernel (narrow width) or 3-stage pipeline (wide width).
SM120_VARIANTS = ("single", "staged")
#: Default SM120 SM count (RTX PRO 4500 Blackwell reference) when callers omit a live device SM count.
DEFAULT_SM120_NUM_SMS = 82
#: Rows of an SM100 CTA's tile; a CTA pair takes two.
CTA_ROWS = 128
# The SM100 kernel's constructor arguments a config may set.
_PARAMS = frozenset(
    {
        "x_stages",
        "w2_stages",
        "gemm2_lag",
        "out_stages",
        "norm_ahead",
        "gate_ahead",
        "norm_group",
        "norm_tree",
        "cond_stage",
        "gate_group",
        "sample_major",
    }
)
_SM120_SINGLE_PARAMS = frozenset(
    {
        "variant",
        "bm",
        "bh",
        "bk",
        "bn_o",
        "w_stages",
        "warp_m",
        "warp_n",
        "blocks_per_sm",
        "input_impl",
        "handoff_impl",
        "tile_impl",
        "grid_impl",
    }
)
_SM120_STAGE0_PARAMS = frozenset(
    {"variant", "sched_impl", "warps_per_cta", "grid_impl", "preload_cond", "blocks_per_sm"}
)
_SM120_STAGE1_PARAMS = frozenset(
    {
        "variant",
        "bm",
        "bn",
        "bk",
        "stages",
        "warp_m",
        "warp_n",
        "blocks_per_sm",
        "epi_n",
        "epi_stages",
        "epilogue_smem_impl",
        "group_m",
        "grid_impl",
    }
)
_SM120_STAGE2_PARAMS = frozenset(
    {
        "variant",
        "bm",
        "bn",
        "bk",
        "stages",
        "warp_m",
        "warp_n",
        "blocks_per_sm",
        "epi_n",
        "epi_stages",
        "epilogue_smem_impl",
        "epilogue_impl",
        "group_m",
        "grid_impl",
    }
)
_FILE_RE = re.compile(r"^CT(?P<width>\d+)_H(?P<hidden>\d+)_sm(?P<sm>\d+)\.json$")
_KEY_RE = re.compile(rf"^act=(?P<activation>{'|'.join(ACTIVATIONS)})\|tile=(?P<tile>{'|'.join(TILES)})$")


def config_file_name(sm: int, width: int, hidden: int) -> str:
    """The config file name for one ``(width, hidden)`` on one SM."""
    return get_config_file_name(sm, CT=width, H=hidden)


def config_key(activation: str, tile: str) -> str:
    """The ``configs`` entry of ``activation``'s ``tile``; the inverse of :func:`parse_config_key`."""
    return f"act={activation}|tile={tile}"


def parse_config_key(key: str) -> tuple[str, str]:
    """``(activation, tile)`` of one ``configs`` key."""
    match = _KEY_RE.fullmatch(key)
    if match is None:
        raise ValueError(
            f"invalid conditioned transition config key {key!r}; expected act=<{'|'.join(ACTIVATIONS)}>|"
            f"tile=<{'|'.join(TILES)}>"
        )
    return match["activation"], match["tile"]


def image_key(params: Mapping[str, int]) -> tuple[bool, int]:
    """``(cond_stage, samples)`` of an SM100 config: with the activation, the axes that tell its image apart, on which
    the CUBIN library keys it."""
    return bool(params.get("cond_stage", 0)), int(params.get("sample_major", 0))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


_SM120_POS_INT_PARAMS = frozenset(
    {
        "bm",
        "bh",
        "bk",
        "bn",
        "bn_o",
        "w_stages",
        "stages",
        "warp_m",
        "warp_n",
        "blocks_per_sm",
        "epi_stages",
        "group_m",
        "warps_per_cta",
    }
)
_SM120_OPT_POS_INT_PARAMS = frozenset({"epi_n"})
_SM120_BOOL_PARAMS = frozenset({"preload_cond"})
_SM120_STR_PARAMS = frozenset(
    {
        "input_impl",
        "handoff_impl",
        "tile_impl",
        "grid_impl",
        "sched_impl",
        "epilogue_smem_impl",
        "epilogue_impl",
    }
)


def _validate_sm120_param(key: str, value: Any, where: str) -> None:
    if key == "variant":
        return
    if key in _SM120_POS_INT_PARAMS:
        if not _is_int(value) or value < 1:
            raise ValueError(f"{where}.{key}: must be a positive integer, got {value!r}")
        return
    if key in _SM120_OPT_POS_INT_PARAMS:
        if value is not None and (not _is_int(value) or value < 1):
            raise ValueError(f"{where}.{key}: must be a positive integer or null, got {value!r}")
        return
    if key in _SM120_BOOL_PARAMS:
        if not isinstance(value, bool):
            raise ValueError(f"{where}.{key}: must be a boolean, got {value!r}")
        return
    if key in _SM120_STR_PARAMS:
        if not isinstance(value, str) or not value:
            raise ValueError(f"{where}.{key}: must be a non-empty string, got {value!r}")
        return
    raise ValueError(f"{where}.{key}: unexpected parameter")


def _validate_sm120_variants(variants: Any, allowed_keys: frozenset[str], where: str) -> dict[str, dict[str, Any]]:
    if not isinstance(variants, Mapping) or not variants:
        raise ValueError(f"{where}: variants must be a non-empty mapping")
    parsed: dict[str, dict[str, Any]] = {}
    seen_ids: set[int] = set()
    for bucket, entry in variants.items():
        if not isinstance(bucket, str) or not bucket or not isinstance(entry, Mapping):
            raise ValueError(f"{where}: invalid variant entry {bucket!r}")
        if set(entry) != allowed_keys:
            raise ValueError(f"{where}.{bucket}: expected keys {sorted(allowed_keys)}, got {sorted(entry)}")
        vid = entry["variant"]
        if not _is_int(vid) or vid < 0 or vid in seen_ids:
            raise ValueError(f"{where}.{bucket}: variant id must be a unique non-negative integer")
        for key, value in entry.items():
            _validate_sm120_param(key, value, f"{where}.{bucket}")
        seen_ids.add(vid)
        parsed[bucket] = dict(entry)
    if seen_ids != set(range(len(parsed))):
        raise ValueError(f"{where}: variant ids must form 0..{len(parsed) - 1}")
    return parsed


def _validate_row_intervals(
    rules: Any, valid_targets: Collection[str], target_key: str, where: str
) -> list[dict[str, Any]]:
    if not isinstance(rules, list) or not rules:
        raise ValueError(f"{where}: dispatch rules must be a non-empty list")
    validated: list[dict[str, Any]] = []
    prev_max = 0
    limit_key: str | None = None
    for idx, rule in enumerate(rules):
        if not isinstance(rule, Mapping):
            raise ValueError(f"{where}[{idx}]: dispatch rule must be a mapping")
        keys = set(rule)
        if keys == {"max_rows", target_key}:
            rule_limit_key = "max_rows"
        elif keys == {"max_rows_per_sm", target_key}:
            rule_limit_key = "max_rows_per_sm"
        else:
            raise ValueError(
                f"{where}[{idx}]: expected keys ['max_rows', {target_key!r}] or ['max_rows_per_sm', {target_key!r}]"
            )
        if limit_key is None:
            limit_key = rule_limit_key
        elif rule_limit_key != limit_key:
            raise ValueError(f"{where}[{idx}]: mixed limit keys {limit_key!r} and {rule_limit_key!r}")
        target = rule[target_key]
        if not isinstance(target, str) or target not in valid_targets:
            raise ValueError(f"{where}[{idx}]: unknown {target_key} {target!r}")
        limit_val = rule[rule_limit_key]
        if idx == len(rules) - 1:
            if limit_val is not None:
                raise ValueError(f"{where}[{idx}]: final interval must have {rule_limit_key}=null")
        else:
            if not _is_int(limit_val) or limit_val <= prev_max:
                raise ValueError(f"{where}[{idx}]: {rule_limit_key} must strictly increase")
            prev_max = limit_val
        validated.append({rule_limit_key: limit_val, target_key: target})
    return validated


def _validate_sm120_wave_block(
    block: Any,
    int_keys: tuple[str, ...],
    bucket_keys: tuple[str, ...],
    valid_buckets: Collection[str],
    where: str,
) -> dict[str, Any]:
    expected_keys = set(int_keys) | set(bucket_keys)
    if not isinstance(block, Mapping) or set(block) != expected_keys:
        raise ValueError(f"{where}: expected keys {sorted(expected_keys)}")
    for int_key in int_keys:
        if not _is_int(block[int_key]) or block[int_key] < 1:
            raise ValueError(f"{where}.{int_key}: must be a positive integer")
    for bucket_key in bucket_keys:
        bucket = block[bucket_key]
        if not isinstance(bucket, str) or bucket not in valid_buckets:
            raise ValueError(f"{where}: unknown bucket name for {bucket_key}: {bucket!r}")
    return dict(block)


def _validate_sm120_config(
    kernel_variant: str | None, configs: Mapping[str, Any], name: str
) -> dict[str, dict[str, Any]]:
    if kernel_variant not in SM120_VARIANTS:
        raise ValueError(f"{name}: SM120 requires kernel_variant in {SM120_VARIANTS}, got {kernel_variant!r}")
    if not isinstance(configs, Mapping) or not configs or not set(configs) <= set(ACTIVATIONS):
        raise ValueError(f"{name}: SM120 configs must be keyed by activations in {ACTIVATIONS}")

    parsed: dict[str, dict[str, Any]] = {}
    for activation in ACTIVATIONS:
        if activation not in configs:
            continue
        entry = configs[activation]
        where = f"{name}:{activation}"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{where}: activation entry must be a mapping")
        min_rows = entry.get("min_rows")
        if not _is_int(min_rows) or min_rows < 1:
            raise ValueError(f"{where}: min_rows must be a positive integer")
        if kernel_variant == "single":
            if set(entry) != {"min_rows", "variants", "dispatch"}:
                raise ValueError(f"{where}: single-kernel config expects keys min_rows, variants, dispatch")
            variants = _validate_sm120_variants(entry["variants"], _SM120_SINGLE_PARAMS, f"{where}.variants")
            dispatch = _validate_row_intervals(entry["dispatch"], variants, "tile", f"{where}.dispatch")
            parsed[activation] = {"min_rows": min_rows, "variants": variants, "dispatch": dispatch}
            continue

        if set(entry) != {"min_rows", "stage0", "stage1", "stage2"}:
            raise ValueError(f"{where}: staged config expects keys min_rows, stage0, stage1, stage2")
        s0 = entry["stage0"]
        s1 = entry["stage1"]
        s2 = entry["stage2"]
        if not isinstance(s0, Mapping) or set(s0) != {"variants", "dispatch"}:
            raise ValueError(f"{where}.stage0: expected keys variants, dispatch")
        s0_variants = _validate_sm120_variants(s0["variants"], _SM120_STAGE0_PARAMS, f"{where}.stage0.variants")
        s0_dispatch_raw = s0["dispatch"]
        if not isinstance(s0_dispatch_raw, list) or not s0_dispatch_raw:
            raise ValueError(f"{where}.stage0.dispatch: must be a non-empty list")
        s0_dispatch: list[dict[str, Any]] = []
        for idx, rule in enumerate(s0_dispatch_raw):
            if not isinstance(rule, Mapping):
                raise ValueError(f"{where}.stage0.dispatch[{idx}]: invalid rule keys")
            rule_keys = set(rule)
            if rule_keys == {"min_samples", "min_atoms", "bucket"}:
                atoms_key = "min_atoms"
            elif rule_keys == {"min_samples", "min_atoms_per_sm", "bucket"}:
                atoms_key = "min_atoms_per_sm"
            else:
                raise ValueError(f"{where}.stage0.dispatch[{idx}]: invalid rule keys")
            if (
                not _is_int(rule["min_samples"])
                or rule["min_samples"] < 1
                or not _is_int(rule[atoms_key])
                or rule[atoms_key] < 1
                or not isinstance(rule["bucket"], str)
                or rule["bucket"] not in s0_variants
            ):
                raise ValueError(f"{where}.stage0.dispatch[{idx}]: invalid stage0 rule")
            s0_dispatch.append(dict(rule))
        if s0_dispatch[-1]["min_samples"] != 1 or s0_dispatch[-1].get("min_atoms") != 1:
            raise ValueError(f"{where}.stage0.dispatch: final rule must match min_samples=1, min_atoms=1")

        if not isinstance(s1, Mapping) or "variants" not in s1 or "dispatch_mode" not in s1:
            raise ValueError(f"{where}.stage1: missing variants or dispatch_mode")
        s1_variants = _validate_sm120_variants(s1["variants"], _SM120_STAGE1_PARAMS, f"{where}.stage1.variants")
        mode = s1["dispatch_mode"]
        if mode == "wave_ratio":
            if set(s1) != {"variants", "dispatch_mode", "wave_ratio"}:
                raise ValueError(f"{where}.stage1: unexpected wave_ratio keys")
            wr = _validate_sm120_wave_block(
                s1["wave_ratio"],
                (
                    "small_m_tile",
                    "small_n_tiles",
                    "small_max_waves",
                    "m_tile",
                    "med_n_tiles",
                    "large_n_tiles",
                    "large_weight_num",
                    "large_weight_den",
                ),
                ("small_bucket", "large_bucket", "med_bucket"),
                s1_variants,
                f"{where}.stage1.wave_ratio",
            )
            s1_parsed = {"variants": s1_variants, "dispatch_mode": mode, "wave_ratio": wr}
        elif mode == "wave_3way":
            if set(s1) != {"variants", "dispatch_mode", "wave_3way"}:
                raise ValueError(f"{where}.stage1: unexpected wave_3way keys")
            w3 = _validate_sm120_wave_block(
                s1["wave_3way"],
                ("small_m_tile", "small_n_tiles", "small_max_waves", "large_m_tile", "large_n_tiles"),
                ("tiny_bucket", "small_bucket", "large_bucket"),
                s1_variants,
                f"{where}.stage1.wave_3way",
            )
            s1_parsed = {"variants": s1_variants, "dispatch_mode": mode, "wave_3way": w3}
        elif mode == "intervals":
            if set(s1) != {"variants", "dispatch_mode", "dispatch"}:
                raise ValueError(f"{where}.stage1: unexpected intervals keys")
            s1_parsed = {
                "variants": s1_variants,
                "dispatch_mode": mode,
                "dispatch": _validate_row_intervals(s1["dispatch"], s1_variants, "bucket", f"{where}.stage1.dispatch"),
            }
        else:
            raise ValueError(f"{where}.stage1: unsupported dispatch_mode {mode!r}")

        if not isinstance(s2, Mapping) or "variants" not in s2:
            raise ValueError(f"{where}.stage2: missing variants")
        s2_variants = _validate_sm120_variants(s2["variants"], _SM120_STAGE2_PARAMS, f"{where}.stage2.variants")
        s2_mode = s2.get("dispatch_mode", "intervals")
        if s2_mode == "wave_ratio":
            if set(s2) != {"variants", "dispatch_mode", "wave_ratio"}:
                raise ValueError(f"{where}.stage2: unexpected wave_ratio keys")
            s2_wr = _validate_sm120_wave_block(
                s2["wave_ratio"],
                (
                    "m_tile",
                    "med_n_tiles",
                    "large_n_tiles",
                    "large_weight_num",
                    "large_weight_den",
                    "reg_max_occ_num",
                    "reg_max_occ_den",
                ),
                ("reg_bucket", "med_bucket", "large_bucket"),
                s2_variants,
                f"{where}.stage2.wave_ratio",
            )
            s2_parsed: dict[str, Any] = {"variants": s2_variants, "dispatch_mode": s2_mode, "wave_ratio": s2_wr}
        elif s2_mode == "intervals":
            if set(s2) not in ({"variants", "dispatch"}, {"variants", "dispatch_mode", "dispatch"}):
                raise ValueError(f"{where}.stage2: unexpected intervals keys")
            s2_parsed = {
                "variants": s2_variants,
                "dispatch_mode": s2_mode,
                "dispatch": _validate_row_intervals(s2["dispatch"], s2_variants, "bucket", f"{where}.stage2.dispatch"),
            }
        else:
            raise ValueError(f"{where}.stage2: unsupported dispatch_mode {s2_mode!r}")

        parsed[activation] = {
            "min_rows": min_rows,
            "stage0": {"variants": s0_variants, "dispatch": s0_dispatch},
            "stage1": s1_parsed,
            "stage2": s2_parsed,
        }

    if kernel_variant == "staged" and len(parsed) > 1:
        activations = list(parsed)
        first = parsed[activations[0]]
        for other_act in activations[1:]:
            other = parsed[other_act]
            if other["stage0"]["variants"] != first["stage0"]["variants"]:
                raise ValueError(f"{name}: stage0 variants must be shared across activations")
            if other["stage2"]["variants"] != first["stage2"]["variants"]:
                raise ValueError(f"{name}: stage2 variants must be shared across activations")
    return parsed


def validate_config(
    kernel_abi: str, kernel_variant: str | None, configs: Mapping[str, Any], name: str
) -> tuple[str, dict[str, Any]]:
    """Return a config file's kernel ABI and validated per-activation configs; raise on malformed metadata."""
    if kernel_abi not in KERNEL_ABIS.values():
        raise ValueError(
            f"{name}: the conditioned transition has no {kernel_abi!r} kernel; expected one of "
            f"{sorted(set(KERNEL_ABIS.values()))}"
        )
    if kernel_abi == "sm120":
        return kernel_abi, _validate_sm120_config(kernel_variant, configs, name)
    if kernel_variant is not None:
        raise ValueError(f"{name}: the conditioned transition has no kernel variants")
    parsed: dict[str, dict[str, dict[str, int]]] = {}
    for key, entry in configs.items():
        activation, tile = parse_config_key(key)
        if (
            not isinstance(entry, Mapping)
            or not set(entry) <= _PARAMS
            or not all(_is_int(value) and value >= 0 for value in entry.values())
        ):
            raise ValueError(f"{name}: config {key!r} takes non-negative integers for {sorted(_PARAMS)}")
        staged, samples = image_key(entry)
        if staged != (tile in ("staged", "sample_major")) or (samples > 0) != tile.startswith("sample_"):
            raise ValueError(f"{name}: config {key!r} has cond_stage={int(staged)}, sample_major={samples}")
        parsed.setdefault(activation, {})[tile] = dict(entry)
    if not parsed:
        raise ValueError(f"{name}: a conditioned transition config names at least one activation")
    for activation, tiles in parsed.items():
        if "base" not in tiles:
            raise ValueError(f"{name}: {activation} has no base tile")
        if len({image_key(params)[1] for tile, params in tiles.items() if tile.startswith("sample_")}) > 1:
            raise ValueError(f"{name}: {activation}'s sample-major tiles must take the same samples")
    ordered = {
        activation: {tile: parsed[activation][tile] for tile in TILES if tile in parsed[activation]}
        for activation in ACTIVATIONS
        if activation in parsed
    }
    return kernel_abi, ordered


def _load_validated(sm: int, width: int, hidden: int) -> tuple[str, str | None, dict[str, Any]] | None:
    expected_abi = KERNEL_ABIS.get(sm)
    if expected_abi is None:
        return None
    name = config_file_name(sm, width, hidden)
    bundle = load_kernel_configs(str(CONFIGS_DIR), name)
    if bundle is None:
        return None
    bundle_abi, parsed = validate_config(bundle.kernel_abi, bundle.kernel_variant, bundle.configs, name)
    if bundle_abi != expected_abi:
        return None
    return bundle_abi, bundle.kernel_variant, parsed


def kernel_variant(sm: int, width: int, hidden: int) -> str | None:
    """Return the bundle's ``kernel_variant`` for ``(sm, width, hidden)``, or ``None``."""
    loaded = _load_validated(sm, width, hidden)
    return None if loaded is None else loaded[1]


def sm120_config(sm: int, width: int, hidden: int, activation: str = "silu_gate") -> dict[str, Any]:
    """Return the validated SM120 config entry for ``(width, hidden, activation)``, or ``{}``."""
    loaded = _load_validated(sm, width, hidden)
    if loaded is None or loaded[0] != "sm120":
        return {}
    return loaded[2].get(activation, {})


def configs(sm: int, width: int, hidden: int, activation: str = "silu_gate") -> dict[str, Any]:
    """``activation``'s configs in the packaged bundle for ``(width, hidden)`` on ``sm``'s kernel ABI, by tile; none
    without one."""
    loaded = _load_validated(sm, width, hidden)
    if loaded is None:
        return {}
    bundle_abi, variant, parsed = loaded
    entry = parsed.get(activation, {})
    if bundle_abi == "sm120" and entry:
        if variant == "single":
            return dict(entry["variants"])
        return {
            "stage0": dict(entry["stage0"]["variants"]),
            "stage1": dict(entry["stage1"]["variants"]),
            "stage2": dict(entry["stage2"]["variants"]),
        }
    return entry


def shipped_shapes(sm: int) -> frozenset[tuple[int, int, str]]:
    """Every ``(width, hidden, activation)`` the packaged configs ship for ``sm``."""
    shapes = set()
    for path in sorted(CONFIGS_DIR.glob(f"CT*_H*_sm{sm}.json")):
        match = _FILE_RE.fullmatch(path.name)
        if match is None:
            continue
        width, hidden = int(match["width"]), int(match["hidden"])
        shapes.update(
            (width, hidden, activation) for activation in ACTIVATIONS if configs(sm, width, hidden, activation)
        )
    return frozenset(shapes)


def sample_atoms(samples: int) -> int:
    """Atoms per CTA in an SM100 sample-major tile: its ``samples`` rows each, in whole 8-row blocks within a CTA's
    tile."""
    return CTA_ROWS // samples // 8 * 8


def choose_config(rows: int, atoms: int, pairs: int, samples: int, tiles: Collection[str] = TILES) -> str:
    """The SM100 tile of ``tiles`` for a call of ``rows`` rows over ``atoms`` atoms on a GPU of ``pairs`` CTA pairs,
    whose sample-major tiles take ``samples`` samples."""
    count = -(-rows // (2 * CTA_ROWS))
    if samples and rows == atoms * samples:
        sample_tiles = -(-atoms // (2 * sample_atoms(samples)))
        # Staging the conditioning in shared memory pays off only once tiles fill over half the pairs.
        if "sample_major" in tiles and pairs < 2 * sample_tiles <= 2 * pairs:
            return "sample_major"
        # Sample-major tiles hold fewer rows than the CTA's 128: they win unless that adds a round of tiles.
        if "sample_stream" in tiles and -(-sample_tiles // pairs) <= -(-count // pairs):
            return "sample_stream"
    if "staged" in tiles and count <= pairs:
        return "staged"
    return "base"


def _select_interval(rows: int, rules: list[dict[str, Any]], target_key: str, *, num_sms: int) -> str:
    for rule in rules:
        if "max_rows_per_sm" in rule:
            max_per_sm = rule["max_rows_per_sm"]
            max_rows = None if max_per_sm is None else max_per_sm * num_sms
        else:
            max_rows = rule["max_rows"]
        if max_rows is None or rows <= max_rows:
            return rule[target_key]
    return rules[-1][target_key]


def choose_sm120_single(
    sm: int,
    width: int,
    hidden: int,
    activation: str,
    rows: int,
    *,
    num_sms: int = DEFAULT_SM120_NUM_SMS,
) -> tuple[str, dict[str, Any]] | None:
    """Select the SM120 single-kernel ``(tile_name, params)`` for ``rows`` on ``num_sms``, or ``None``."""
    if not _is_int(num_sms) or num_sms < 1:
        raise ValueError(f"num_sms must be a positive integer, got {num_sms!r}")
    entry = sm120_config(sm, width, hidden, activation)
    if not entry or rows < entry["min_rows"]:
        return None
    tile = _select_interval(rows, entry["dispatch"], "tile", num_sms=num_sms)
    return tile, dict(entry["variants"][tile])


def choose_sm120_staged(
    sm: int,
    width: int,
    hidden: int,
    activation: str,
    rows: int,
    atoms: int,
    *,
    num_sms: int = DEFAULT_SM120_NUM_SMS,
) -> dict[str, tuple[str, dict[str, Any]]] | None:
    """Select the SM120 3-stage ``(bucket_name, params)`` per stage for ``(rows, atoms)`` on ``num_sms``, or ``None``."""
    if not _is_int(num_sms) or num_sms < 1:
        raise ValueError(f"num_sms must be a positive integer, got {num_sms!r}")
    entry = sm120_config(sm, width, hidden, activation)
    if not entry or rows < entry["min_rows"]:
        return None
    samples = rows // atoms if atoms > 0 and rows % atoms == 0 else 1

    s0_bucket = entry["stage0"]["dispatch"][-1]["bucket"]
    for rule in entry["stage0"]["dispatch"]:
        min_atoms = rule["min_atoms"] if "min_atoms" in rule else rule["min_atoms_per_sm"] * num_sms
        if samples >= rule["min_samples"] and atoms >= min_atoms:
            s0_bucket = rule["bucket"]
            break

    s1_cfg = entry["stage1"]
    s1_mode = s1_cfg["dispatch_mode"]
    if s1_mode == "wave_ratio":
        wr = s1_cfg["wave_ratio"]
        w_small = -(-(-(-rows // wr["small_m_tile"]) * wr["small_n_tiles"]) // num_sms)
        m_tiles = -(-rows // wr["m_tile"])
        w_med = -(-(m_tiles * wr["med_n_tiles"]) // num_sms)
        w_lrg = -(-(m_tiles * wr["large_n_tiles"]) // num_sms)
        if w_small == 1 or (w_med > 1 and w_small <= wr["small_max_waves"]):
            s1_bucket = wr["small_bucket"]
        elif w_lrg * wr["large_weight_num"] <= w_med * wr["large_weight_den"]:
            s1_bucket = wr["large_bucket"]
        else:
            s1_bucket = wr["med_bucket"]
    elif s1_mode == "wave_3way":
        w3 = s1_cfg["wave_3way"]
        w_small = -(-(-(-rows // w3["small_m_tile"]) * w3["small_n_tiles"]) // num_sms)
        w_lrg = -(-(-(-rows // w3["large_m_tile"]) * w3["large_n_tiles"]) // num_sms)
        if w_small == 1:
            s1_bucket = w3["tiny_bucket"]
        elif w_lrg == 2 and w_small <= w3["small_max_waves"]:
            s1_bucket = w3["small_bucket"]
        else:
            s1_bucket = w3["large_bucket"]
    else:
        s1_bucket = _select_interval(rows, s1_cfg["dispatch"], "bucket", num_sms=num_sms)

    s2_cfg = entry["stage2"]
    if s2_cfg["dispatch_mode"] == "wave_ratio":
        wr = s2_cfg["wave_ratio"]
        m_tiles = -(-rows // wr["m_tile"])
        s64_ctas = m_tiles * wr["med_n_tiles"]
        w_med = -(-s64_ctas // num_sms)
        w_lrg = -(-(m_tiles * wr["large_n_tiles"]) // num_sms)
        if w_lrg * wr["large_weight_num"] <= w_med * wr["large_weight_den"]:
            s2_bucket = wr["large_bucket"]
        elif s64_ctas * wr["reg_max_occ_den"] <= num_sms * wr["reg_max_occ_num"]:
            s2_bucket = wr["reg_bucket"]
        else:
            s2_bucket = wr["med_bucket"]
    else:
        s2_bucket = _select_interval(rows, s2_cfg["dispatch"], "bucket", num_sms=num_sms)

    return {
        "stage0": (s0_bucket, dict(entry["stage0"]["variants"][s0_bucket])),
        "stage1": (s1_bucket, dict(s1_cfg["variants"][s1_bucket])),
        "stage2": (s2_bucket, dict(s2_cfg["variants"][s2_bucket])),
    }
