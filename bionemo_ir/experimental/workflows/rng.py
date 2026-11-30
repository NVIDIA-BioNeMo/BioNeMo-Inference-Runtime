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

"""Random number plans: where each draw of a program run comes from.

A program asks its plan for a context per key, such as ``(task_id, member)``, and draws from that
context. The plan's mode decides what the key means:

- ``compat`` returns one shared context whatever the key, so draws follow the program's documented
  order. This reproduces a reference implementation draw for draw, which parity gates need.
- ``keyed`` returns a fresh context seeded from the root seed and the key. A result then depends on
  its key only, not on how tasks are ordered or batched, and one member can be replayed alone.

:data:`NULL_CONTEXT` is the context that draws nothing: an engine handed it keeps the randomness
its input already carries, such as a request's own sampling seed.

An engine that wraps code with implicit draws (``torch.randn``, ``np.random``, ``random``) reaches a context
through :func:`context_streams` and :func:`global_streams`.
"""

from __future__ import annotations

import contextlib
import hashlib
import random
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch

from bionemo_ir._torch.sampling.contracts import SamplingContext
from bionemo_ir.experimental.workflows.contracts import RngContext


def derive_seed(seed: int, key: Sequence[str | int]) -> int:
    """Return a 63-bit seed for ``key`` under ``seed``, stable across processes and Python versions.

    Parts are type-tagged and length-prefixed so keys containing ``/`` or differing in ``str`` vs
    ``int`` cannot collide.

    Args:
        seed: Root seed.
        key: Parts that name a stream, such as a task id and a member index.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    hasher = hashlib.blake2b(digest_size=8)

    def _feed(tag: bytes, raw: bytes) -> None:
        hasher.update(tag)
        hasher.update(len(raw).to_bytes(8, "little"))
        hasher.update(raw)

    _feed(b"i", str(seed).encode("ascii"))
    for part in key:
        if isinstance(part, bool) or not isinstance(part, int | str):
            raise TypeError(f"rng key parts must be str or int, got {type(part).__name__}")
        if isinstance(part, int):
            _feed(b"i", str(part).encode("ascii"))
        else:
            _feed(b"s", part.encode("utf-8"))
    return int.from_bytes(hasher.digest(), "little") >> 1


@dataclass(frozen=True)
class RngPlan:
    """Where every random draw of a program run comes from.

    Build one with :meth:`compat` or :meth:`keyed` rather than directly.

    Attributes:
        mode: ``compat`` (one shared context) or ``keyed`` (one context per key).
        seed: Root seed; in compat mode, the shared context's seed.
        device: Device of the generators that keyed mode creates.
        shared: The shared context in compat mode; ``None`` in keyed mode.
        prefix: Key prefix prepended in keyed mode (set by :meth:`scoped`).

    Raises:
        ValueError: Invalid mode, compat mode without a shared context, or keyed mode with one.
    """

    mode: Literal["compat", "keyed"]
    seed: int
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    shared: RngContext | None = None
    prefix: tuple[str | int, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in ("compat", "keyed"):
            raise ValueError(f"RngPlan mode must be 'compat' or 'keyed', got {self.mode!r}")
        if (self.mode == "compat") != (self.shared is not None):
            raise ValueError("compat mode needs a shared context and keyed mode takes none")

    @classmethod
    def compat(cls, ctx: RngContext) -> RngPlan:
        """Draw everything from ``ctx``, in the program's documented order."""
        return cls("compat", ctx.seed, ctx.generator.device, ctx)

    @classmethod
    def keyed(cls, seed: int, device: torch.device | str = "cpu") -> RngPlan:
        """Give every key its own generator, derived from ``seed`` and the key."""
        return cls("keyed", seed, torch.device(device))

    @classmethod
    def for_seed(
        cls, seed: int, mode: Literal["compat", "keyed"] = "keyed", device: torch.device | str = "cpu"
    ) -> RngPlan:
        """Return the plan a request seed names: :meth:`keyed`, or :meth:`compat` over one context seeded with it.

        Args:
            seed: The request's seed.
            mode: ``keyed`` gives every key its own stream; ``compat`` shares one stream, in the program's draw order.
            device: Device of the generators.
        """
        if mode == "keyed":
            return cls.keyed(seed, device)
        return cls.compat(SamplingContext.create(torch.device(device), seed=seed))

    def scoped(self, *prefix: str | int) -> RngPlan:
        """Return a plan scoped by ``prefix`` in keyed mode, or ``self`` in compat mode."""
        if self.shared is not None or not prefix:
            return self
        return RngPlan("keyed", self.seed, self.device, None, (*self.prefix, *prefix))

    def context(self, *key: str | int) -> RngContext:
        """Return the context for the draws that ``key`` names, such as ``(task_id, member)``.

        Compat mode returns the shared context whatever the key. Keyed mode returns a fresh context
        each call, seeded from the root seed and the key, so the same key replays the same draws.
        """
        if self.shared is not None:
            return self.shared
        return SamplingContext.create(self.device, seed=derive_seed(self.seed, (*self.prefix, *key)))


class _NullContext(SamplingContext):
    """Context under which an engine keeps the randomness its input carries."""


def is_null_context(ctx: RngContext) -> bool:
    """Return whether ``ctx`` is :data:`NULL_CONTEXT`, or a copy of it made by pickling."""
    return isinstance(ctx, _NullContext)


#: The context that tells an engine to keep the randomness its input carries, such as a request's
#: own sampling seed, instead of drawing from the context.
NULL_CONTEXT: RngContext = _NullContext.create(torch.device("cpu"), seed=0)
#: The plan for a program that draws nothing: compat mode over :data:`NULL_CONTEXT`.
NULL_PLAN: RngPlan = RngPlan.compat(NULL_CONTEXT)


# Streams a context owns, and the bridge for code that draws from the process-global generators ----------

_GLOBAL_LOCK = threading.RLock()


def _with_index(device: torch.device) -> torch.device:
    """Return ``device`` in one spelling: a bare ``cuda`` is the current CUDA device, and ``cpu:0`` is ``cpu``."""
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    if device.type == "cpu":
        return torch.device("cpu")
    return device


class ContextStreams:
    """The named random streams of one context: torch generators, a NumPy stream and a Python ``random`` stream.

    Every stream is seeded the way ``seed_everything(ctx.seed)`` seeds the process-global one, so a reference
    implementation that seeds its globals with a seed is reproduced draw for draw. The NumPy stream takes
    ``seed % 2**32``, the range NumPy accepts. The streams persist, so successive calls continue them.
    """

    def __init__(self, seed: int, generator: torch.Generator) -> None:
        self.seed = seed
        self._generator = generator
        self._torch: dict[str, torch.Generator] = {}
        self._numpy: np.random.RandomState | None = None
        self._python: random.Random | None = None

    def torch(self, device: torch.device | str | None = None) -> torch.Generator:
        """Return the torch generator for ``device``: the context's own on its device, else one seeded with ``seed``.

        ``cuda`` and ``cuda:0`` name one device when 0 is the current device, as they do to torch, so a context made
        for ``cuda`` is the same stream whichever way a caller spells it.
        """
        own = _with_index(self._generator.device)
        wanted = own if device is None else _with_index(torch.device(device))
        if wanted == own:
            return self._generator
        key = str(wanted)
        if key not in self._torch:
            self._torch[key] = torch.Generator(wanted).manual_seed(self.seed)
        return self._torch[key]

    def numpy(self) -> np.random.RandomState:
        """Return the NumPy stream."""
        if self._numpy is None:
            self._numpy = np.random.RandomState(self.seed % 2**32)
        return self._numpy

    def python(self) -> random.Random:
        """Return the Python ``random`` stream."""
        if self._python is None:
            self._python = random.Random(self.seed)
        return self._python


_STREAMS_ATTR = "_context_streams"


def context_streams(ctx: RngContext) -> ContextStreams:
    """Return the streams of ``ctx``, creating them on first use. The same context gets the same streams.

    The streams live on the context, so ``ctx`` must accept an attribute, as a :class:`SamplingContext` does.
    :data:`NULL_CONTEXT` draws nothing and is shared by the whole process, so it owns no streams: check
    :func:`is_null_context` first.

    Raises:
        ValueError: ``ctx`` is :data:`NULL_CONTEXT`.
    """
    if is_null_context(ctx):
        raise ValueError("NULL_CONTEXT draws nothing, so it has no streams; check is_null_context(ctx) first")
    streams = getattr(ctx, _STREAMS_ATTR, None)
    if streams is None:
        streams = ContextStreams(ctx.seed, ctx.generator)
        try:
            setattr(ctx, _STREAMS_ATTR, streams)
        except AttributeError:
            raise TypeError(f"{type(ctx).__name__} cannot hold streams: it needs a __dict__") from None
    return streams


_Bridge = tuple[Callable[[], Any], Callable[[Any], None], Callable[[], Any], Callable[[Any], None]]
# Active global_streams frames in LIFO order, guarded by _GLOBAL_LOCK: (streams, active_bridges_by_name).
_ACTIVE_STREAMS: list[tuple[ContextStreams, dict[str, _Bridge]]] = []


def _cuda_bridge(owned: ContextStreams, target: torch.device) -> _Bridge:
    stream = owned.torch(target)
    return (
        lambda: torch.cuda.get_rng_state(target),
        lambda state: torch.cuda.set_rng_state(state, target),
        stream.get_state,
        stream.set_state,
    )


def _stream_bridges(owned: ContextStreams, target: torch.device) -> dict[str, _Bridge]:
    bridges: dict[str, _Bridge] = {
        "python": (random.getstate, random.setstate, owned.python().getstate, owned.python().setstate),
        "numpy": (np.random.get_state, np.random.set_state, owned.numpy().get_state, owned.numpy().set_state),
        "cpu": (torch.get_rng_state, torch.set_rng_state, owned.torch("cpu").get_state, owned.torch("cpu").set_state),
    }
    if target.type == "cuda":
        bridges[str(target)] = _cuda_bridge(owned, target)
    return bridges


@contextlib.contextmanager
def global_streams(ctx: RngContext, device: torch.device | str | None = None) -> Iterator[ContextStreams | None]:
    """Run code that draws from the process-global generators on the streams of ``ctx``.

    An engine that wraps code written against ``torch.randn``, ``np.random`` or ``random`` (dropout masks inside a
    network included) draws from the process, which a plan cannot key. Wrap its calls in this block and every draw
    comes from ``ctx``: Python's ``random``, NumPy's global stream, torch's default CPU generator and the default
    generator of ``device`` (the context's own device when omitted) take the context's streams, and on exit
    their advanced state goes back to the context and the process state is restored. A second block on the same
    context continues where the first stopped, so a plan replays whatever the order of tasks.

    Under :data:`NULL_CONTEXT` nothing changes: the engine keeps the process randomness its input carries.

    A block opened on the currently active context draws on the outer block's streams (also bridging ``device`` if the
    outer block had not bridged it); a block on another context flushes the outer context, swaps to the new one, and
    restores on exit.

    The swap is process-wide, so blocks serialize on a lock, and a thread that draws from the globals without this
    block is not protected. It is for eager code: do not capture a CUDA graph inside it. Saving and restoring the
    four states costs a fraction of a millisecond, so wrap a segment, not each layer.

    Args:
        ctx: Where the draws come from.
        device: Device whose default generator is swapped; ``ctx.generator.device`` when omitted.

    Yields:
        The context's :class:`ContextStreams`, or ``None`` under :data:`NULL_CONTEXT`.
    """
    if is_null_context(ctx):
        yield None
        return
    owned = context_streams(ctx)
    target = _with_index(ctx.generator.device if device is None else torch.device(device))
    cuda_key = str(target) if target.type == "cuda" else None
    with _GLOBAL_LOCK:
        top = _ACTIVE_STREAMS[-1] if _ACTIVE_STREAMS else None
        if top is not None and top[0] is owned:
            if cuda_key is None or cuda_key in top[1]:
                yield owned
                return
            # Same active context, widening to an additional CUDA device.
            bridge = _cuda_bridge(owned, target)
            saved_cuda = bridge[0]()
            bridge[1](bridge[2]())
            _ACTIVE_STREAMS.append((owned, {**top[1], cuda_key: bridge}))
            try:
                yield owned
            finally:
                _ACTIVE_STREAMS.pop()
                bridge[3](bridge[0]())
                bridge[1](saved_cuda)
            return

        if top is not None:
            # Flush the outer context's live process generators before switching away so re-entering it sees them.
            for process_get, _, _, owned_set in top[1].values():
                owned_set(process_get())
        bridges = _stream_bridges(owned, target)
        saved = [process_get() for process_get, *_ in bridges.values()]
        for _, process_set, owned_get, _ in bridges.values():
            process_set(owned_get())
        _ACTIVE_STREAMS.append((owned, bridges))
        try:
            yield owned
        finally:
            _ACTIVE_STREAMS.pop()
            for (process_get, process_set, _, owned_set), before in zip(bridges.values(), saved, strict=True):
                owned_set(process_get())
                process_set(before)
            if _ACTIVE_STREAMS:
                # Reload the enclosing context from its ContextStreams in case a nested block advanced it.
                for _, process_set, owned_get, _ in _ACTIVE_STREAMS[-1][1].values():
                    process_set(owned_get())
