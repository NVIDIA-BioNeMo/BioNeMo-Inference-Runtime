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
"""Request-local randomness for CPU feature preparation."""

import numbers
import random
import secrets
from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from types import ModuleType
from typing import Any

import numpy as np
import torch

from bionemo_ir.data.columns import RANDOM_SEED_COLUMN, SAMPLING_SEED_ARG


class _RequestRNG:
    def __init__(self, seed: int, torch_seed: int | None = None) -> None:
        self.python = random.Random(seed)
        self.numpy = np.random.RandomState(seed)
        self.torch = torch.Generator(device="cpu")
        self.torch.manual_seed(seed if torch_seed is None else torch_seed)


def coerce_seed(value: Any, *, label: str = "seed") -> int:
    """Return ``value`` as a plain ``int``, refusing booleans and non-integer types."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    return int(value)


def fresh_request_seed() -> int:
    """Return a seed drawn from the operating system, for a request that names none."""
    return secrets.randbelow(2**31)


def ensure_seed(row: MutableMapping[str, Any]) -> int:
    """Return the seed ``row`` names under ``random_seed``, drawing one and storing it in the row when it names none.

    The first stage that needs a seed calls this, so every later stage of the request, and the program that records the seed
    in its candidates' provenance, read the one the request ran with.
    """
    seed = row.get(RANDOM_SEED_COLUMN)
    if seed is None:
        seed = row[RANDOM_SEED_COLUMN] = fresh_request_seed()
        return seed
    return coerce_seed(seed)


def _initialize_request_rng(context: dict) -> dict:
    """Seed feature and sampling stages with the context's seed, or a fresh one when it names none.

    Args:
        context: Request context, initialized before tokenization and features.
    """
    seed = ensure_seed(context)
    context[RANDOM_SEED_COLUMN] = seed
    context[SAMPLING_SEED_ARG] = seed
    context["_rng"] = _RequestRNG(seed)
    return context


_RNG: ContextVar[_RequestRNG | None] = ContextVar("bioir_feature_rng", default=None)


@contextmanager
def _feature_rng(rng: _RequestRNG | None) -> Iterator[None]:
    token = _RNG.set(rng)
    try:
        yield
    finally:
        _RNG.reset(token)


def _torch_generator() -> torch.Generator | None:
    rng = _RNG.get()
    return None if rng is None else rng.torch


def _python_rng() -> random.Random | ModuleType:
    rng = _RNG.get()
    return random if rng is None else rng.python
