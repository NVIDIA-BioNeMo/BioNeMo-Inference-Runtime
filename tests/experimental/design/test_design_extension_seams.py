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

"""What a model package gets without writing an adapter: its engine class, its name, its seed and its own request."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import pytest
from pydantic import BaseModel

from bionemo_ir.data.columns import RANDOM_SEED_COLUMN
from bionemo_ir.experimental.workflows import (
    BestOfNSpec,
    MetricsScorerSpec,
    build_workflow,
    get_adapter,
)
from bionemo_ir.experimental.workflows.tasks.design import DesignEngine
from bionemo_ir.registry import GenerativeRegistry
from tests.experimental.design.test_design_adapter import _config, _ReplayModel


class _TaggedEngine(DesignEngine):
    """A model's own engine: the task's engine with a different readout, say."""


class _Factory:
    """A generative factory registered under two names, as one checkpoint family would be."""

    created_for: list[str | None] = []

    @classmethod
    def get_supported_model_names(cls) -> list[str]:
        return ["seam-protein", "seam-ligand"]

    @classmethod
    def create_model(
        cls,
        *,
        engine_kwargs: Mapping[str, Any] | None = None,
        runtime_args: Mapping[str, Any] | None = None,
        device: Any = None,
        model_source: str | None = None,
    ) -> Any:
        del engine_kwargs, runtime_args, device
        cls.created_for.append(model_source)
        return _ReplayModel("unconditional")

    @classmethod
    def get_engine_class(cls) -> type[DesignEngine]:
        return _TaggedEngine


class _Request(BaseModel):
    """A model's own request schema, not a ``DesignRequest``."""

    input_id: str
    target_len: int = 4
    binder_len: int = 6


@pytest.fixture
def factory() -> Iterator[type[_Factory]]:
    saved = dict(GenerativeRegistry._factories)
    _Factory.created_for.clear()
    GenerativeRegistry.register_factory(_Factory)
    try:
        yield _Factory
    finally:
        GenerativeRegistry._factories.clear()
        GenerativeRegistry._factories.update(saved)


def test_a_factory_names_its_engine_class_and_learns_which_model_was_asked_for(factory: type[_Factory]) -> None:
    adapter = get_adapter("design")
    for name in ("seam-protein", "seam-ligand"):
        engine = adapter.create_engine({"model_source": name, "engine_kwargs": {}, "runtime_args": {}, "device": "cpu"})
        assert type(engine) is _TaggedEngine
    assert factory.created_for == ["seam-protein", "seam-ligand"], "one factory, two checkpoints, told apart by name"


def test_a_factory_that_names_no_engine_class_gets_the_tasks() -> None:
    engine = get_adapter("design").create_engine({"model_source": "x", "engine_kwargs": {"model": _ReplayModel()}})
    assert type(engine) is DesignEngine


def test_a_program_may_keep_several_designs_of_one_request() -> None:
    config = _config(
        program=BestOfNSpec(n=3, keep=2, metric="m.ca_rg"), scorers={"m": MetricsScorerSpec(provider="design")}
    )
    with build_workflow(config) as workflow:
        [result] = workflow.run([{"input_id": "u", "length": 100}], random_seeds=[3])
    assert result.error is None and len(result.candidates) == 2
    assert result.considered == 3
    first, second = result.candidates
    assert first.metrics["m.ca_rg"] >= second.metrics["m.ca_rg"]


def test_the_reader_hands_the_row_seed_to_the_featurizer_and_accepts_a_models_own_request() -> None:
    seen: list[tuple[str, Mapping[str, Any] | None]] = []
    model = _ReplayModel("unconditional")

    def featurizer(
        record: Mapping[str, Any], example_id: str, *, context: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        seen.append((example_id, context))
        return {"example_id": example_id, **model.featurize(_structure(), example_id)}

    def _structure() -> Any:
        from bionemo_ir.data.parsers.annotated_structure import realize_segments, unconditional_structure

        return realize_segments(unconditional_structure(100))

    config = _config(model=model, featurizer=featurizer)
    with build_workflow(config) as workflow:
        [seeded] = workflow.run([_Request(input_id="mine")], random_seeds=[5])
        [unseeded] = workflow.run([_Request(input_id="mine-too")])
    assert seeded.error is None and unseeded.error is None
    drawn = unseeded.candidates[0].provenance["seed"]
    assert seen == [("mine", {RANDOM_SEED_COLUMN: 5}), ("mine-too", {RANDOM_SEED_COLUMN: drawn})]
    assert drawn != 0 and seeded.candidates[0].provenance["seed"] == 5, (
        "a drawn seed, recorded where an explicit one is"
    )
    assert get_adapter("design").record_id(_Request(input_id="mine")) == "mine"
    assert get_adapter("design").record_id(object()) is None


def test_a_custom_request_model_with_a_length_field_reaches_the_model_featurizer() -> None:
    class _LengthRequest(BaseModel):
        input_id: str
        length: int = 80
        binder_name: str = "foo"

    seen: list[Mapping[str, Any]] = []
    model = _ReplayModel("unconditional")

    def featurizer(
        record: Mapping[str, Any], example_id: str, *, context: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        del context
        seen.append(record)
        from bionemo_ir.data.parsers.annotated_structure import realize_segments, unconditional_structure

        return {"example_id": example_id, **model.featurize(realize_segments(unconditional_structure(100)), example_id)}

    config = _config(model=model, featurizer=featurizer)
    with build_workflow(config) as workflow:
        [result] = workflow.run([_LengthRequest(input_id="custom-len")], random_seeds=[7])
    assert result.error is None
    assert seen == [{"input_id": "custom-len", "length": 80, "binder_name": "foo"}]


def test_design_state_serializes_bfloat16_and_deep_clones_nested_extras() -> None:
    import numpy as np
    import torch

    from bionemo_ir.experimental.workflows.tasks.design.engine import DesignState

    state = DesignState(
        value=torch.ones(2, 3, dtype=torch.bfloat16),
        step=1,
        clean_prediction={"coords": torch.zeros(2, 3, dtype=torch.bfloat16)},
        extras={"nested": {"t": torch.tensor([[1.0], [2.0]]), "arr": np.array([[3.0], [4.0]])}},
    )
    blob = state.serialize()
    assert isinstance(blob, bytes) and len(blob) > 0

    cloned = state.clone()
    cloned.extras["nested"]["t"].fill_(9.0)
    cloned.extras["nested"]["arr"].fill(9.0)
    assert float(state.extras["nested"]["t"][0, 0]) == 1.0
    assert float(state.extras["nested"]["arr"][0, 0]) == 3.0

    selected = state.select([1, 0])
    assert selected.extras["nested"]["t"].tolist() == [[2.0], [1.0]]
    assert selected.extras["nested"]["arr"].tolist() == [[4.0], [3.0]]
