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

import asyncio
import pickle

import numpy as np
import pytest
import torch

from bionemo_ir.data.columns import RANDOM_SEED_COLUMN, SAMPLING_SEED_COLUMN
from bionemo_ir.experimental.workflows.components import (
    FeatureCollatorBase,
    FeatureGeneratorBase,
    default_context_and_feature_merger,
)
from bionemo_ir.experimental.workflows.stage import StatefulStageUDF
from bionemo_ir.experimental.workflows.tasks.folding.stages.feature_generator_stage import FeatureGeneratorUDF


def _unpack_columnar(output):
    """Unpack DATA_COLUMN format back to flat columnar dict for test assertions."""
    data_col = output.get(StatefulStageUDF.DATA_COLUMN)
    if data_col is None:
        return output
    rows = [pickle.loads(d) if isinstance(d, bytes) else d for d in data_col]
    n = len(rows)
    flat = {
        "__inference_error__": output.get("__inference_error__", [None] * n),
        "__record_id": output.get(StatefulStageUDF.RECORD_ID_IN_BATCH_COLUMN, [None] * n),
    }
    all_keys: set = set()
    for row in rows:
        all_keys.update(row.keys())
    for key in all_keys:
        flat[key] = [row.get(key) for row in rows]
    return flat


class MockFeatureGenerator(FeatureGeneratorBase):
    def __init__(self, output_tensors: dict = None, enabled: bool = True, name: str = "mock"):
        super().__init__(config=None, name=name)
        self._output = output_tensors or {"generated_feature": torch.ones(10)}
        self._enabled = enabled

    def __call__(self, batch: dict, context: dict) -> dict:
        return self._output

    def is_enabled(self) -> bool:
        return self._enabled


class MockFeatureCollator(FeatureCollatorBase):
    def __init__(self, enabled: bool = True, name: str = "collator"):
        super().__init__(config=None, name=name)
        self._enabled = enabled

    def __call__(self, batch: dict, context: dict) -> dict:
        batch["collated"] = True
        return batch

    def is_enabled(self) -> bool:
        return self._enabled


class TestFeatureGeneratorUDFBasicProcessing:
    @pytest.fixture
    def feature_udf(self):
        return FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[],
            features_merger_func=default_context_and_feature_merger,
        )

    def test_init_with_defaults(self):
        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[],
        )
        assert udf.feature_generators == []
        assert udf.feature_collators == []
        assert udf.pre_init is None

    def test_init_with_feature_generators(self):
        generators = [MockFeatureGenerator()]
        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=generators,
        )
        assert len(udf.feature_generators) == 1

    def test_init_with_collators(self):
        collators = [MockFeatureCollator()]
        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[],
            feature_collators=collators,
        )
        assert len(udf.feature_collators) == 1


class TestFeatureGeneratorUDFTensorExtraction:
    @pytest.fixture
    def udf(self):
        return FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[],
        )

    def test_extract_tensors_from_torch_tensor(self, udf):
        row = {"tensor_field": torch.randn(5, 10)}
        result = udf._extract_tensors(row)

        assert "tensor_field" in result
        assert isinstance(result["tensor_field"], torch.Tensor)

    def test_extract_tensors_from_numpy_array(self, udf):
        row = {"numpy_field": np.array([1.0, 2.0, 3.0])}
        result = udf._extract_tensors(row)

        assert "numpy_field" in result
        assert isinstance(result["numpy_field"], torch.Tensor)

    def test_extract_tensors_from_numpy_scalar(self, udf):
        row = {"scalar_field": np.float32(3.14)}
        result = udf._extract_tensors(row)

        assert "scalar_field" in result
        assert isinstance(result["scalar_field"], torch.Tensor)

    def test_extract_tensors_ignores_non_numeric(self, udf):
        row = {
            "tensor": torch.ones(3),
            "string": "hello",
            "list": [1, 2, 3],
            "dict": {"a": 1},
        }
        result = udf._extract_tensors(row)

        assert "tensor" in result
        assert "string" not in result
        assert "list" not in result
        assert "dict" not in result


class TestFeatureGeneratorUDFFeatureGeneration:
    def test_single_feature_generator(self):
        output = {"feature_x": torch.randn(5, 10)}
        generator = MockFeatureGenerator(output_tensors=output, name="gen1")

        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[generator],
            features_merger_func=default_context_and_feature_merger,
        )

        row = {"input_tensor": torch.ones(3), "__record_id": "test"}
        result = asyncio.run(udf.udf_for_item(row))

        assert "feature_x" in result
        assert result["feature_x"].shape == (5, 10)

    def test_multiple_feature_generators(self):
        gen1 = MockFeatureGenerator({"feat1": torch.ones(3)}, name="gen1")
        gen2 = MockFeatureGenerator({"feat2": torch.zeros(5)}, name="gen2")

        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[gen1, gen2],
            features_merger_func=default_context_and_feature_merger,
        )

        row = {"__record_id": "test"}
        result = asyncio.run(udf.udf_for_item(row))

        assert "feat1" in result
        assert "feat2" in result

    def test_disabled_generator_skipped(self):
        enabled_gen = MockFeatureGenerator({"enabled_feat": torch.ones(3)}, enabled=True, name="enabled")
        disabled_gen = MockFeatureGenerator({"disabled_feat": torch.zeros(3)}, enabled=False, name="disabled")

        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[enabled_gen, disabled_gen],
            features_merger_func=default_context_and_feature_merger,
        )

        row = {"__record_id": "test"}
        result = asyncio.run(udf.udf_for_item(row))

        assert "enabled_feat" in result
        assert "disabled_feat" not in result

    def test_duplicate_generator_name_raises_error(self):
        gen1 = MockFeatureGenerator({"feat": torch.ones(3)}, name="same_name")
        gen2 = MockFeatureGenerator({"feat": torch.zeros(3)}, name="same_name")

        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[gen1, gen2],
            features_merger_func=default_context_and_feature_merger,
        )

        row = {"__record_id": "test"}
        with pytest.raises(ValueError, match="conflicts with a previously generated feature"):
            asyncio.run(udf.udf_for_item(row))


class TestFeatureGeneratorUDFCollators:
    def test_collator_applied_when_enabled(self):
        generator = MockFeatureGenerator({"feat": torch.ones(3)}, name="gen")
        collator = MockFeatureCollator(enabled=True, name="collator")

        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[generator],
            feature_collators=[collator],
            features_merger_func=default_context_and_feature_merger,
        )

        row = {"__record_id": "test"}
        result = asyncio.run(udf.udf_for_item(row))

        assert result.get("collated") is True

    def test_collator_skipped_when_disabled(self):
        generator = MockFeatureGenerator({"feat": torch.ones(3)}, name="gen")
        collator = MockFeatureCollator(enabled=False, name="collator")

        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[generator],
            feature_collators=[collator],
            features_merger_func=default_context_and_feature_merger,
        )

        row = {"__record_id": "test"}
        result = asyncio.run(udf.udf_for_item(row))

        assert "collated" not in result

    def test_multiple_collators_chained(self):

        class CollatorA(FeatureCollatorBase):
            def __init__(self):
                super().__init__(config=None, name="collator_a")

            def __call__(self, batch, context):
                batch["step_a"] = True
                return batch

            def is_enabled(self):
                return True

        class CollatorB(FeatureCollatorBase):
            def __init__(self):
                super().__init__(config=None, name="collator_b")

            def __call__(self, batch, context):
                batch["step_b"] = batch.get("step_a", False)
                return batch

            def is_enabled(self):
                return True

        generator = MockFeatureGenerator({"feat": torch.ones(3)}, name="gen")

        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[generator],
            feature_collators=[CollatorA(), CollatorB()],
            features_merger_func=default_context_and_feature_merger,
        )

        row = {"__record_id": "test"}
        result = asyncio.run(udf.udf_for_item(row))

        assert result["step_a"] is True
        assert result["step_b"] is True


class TestFeatureGeneratorUDFPreInit:
    def test_pre_init_called(self):

        def mock_pre_init(context):
            context["initialized"] = True
            return context

        generator = MockFeatureGenerator({"feat": torch.ones(3)}, name="gen")

        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[generator],
            features_merger_func=default_context_and_feature_merger,
            pre_init=mock_pre_init,
        )

        row = {"__record_id": "test"}
        result = asyncio.run(udf.udf_for_item(row))

        assert "feat" in result
        assert SAMPLING_SEED_COLUMN not in result

    def test_pre_init_none_allowed(self):
        generator = MockFeatureGenerator({"feat": torch.ones(3)}, name="gen")

        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[generator],
            features_merger_func=default_context_and_feature_merger,
            pre_init=None,
        )

        row = {"__record_id": "test"}
        result = asyncio.run(udf.udf_for_item(row))

        assert "feat" in result


class TestFeatureGeneratorUDFBatchProcessing:
    def test_batch_processing_multiple_rows(self):
        generator = MockFeatureGenerator({"feat": torch.ones(5)}, name="gen")

        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[generator],
            features_merger_func=default_context_and_feature_merger,
        )

        async def run_batch():
            batch = {
                "input_data": [np.ones(3), np.ones(3), np.ones(3)],
                "__record_id": ["r1", "r2", "r3"],
            }
            results = []
            async for output in udf(batch):
                results.append(output)
            return results

        results = asyncio.run(run_batch())

        assert len(results) == 1
        output = _unpack_columnar(results[0])
        assert len(output["feat"]) == 3


class TestFeatureGeneratorUDFSeedPropagation:
    def test_row_seed_reaches_pre_init_and_sampling_metadata(self):
        seen_contexts = []

        def pre_init(context):
            seen_contexts.append({key: value for key, value in context.items() if key != "_row"})
            context["sampling_seed"] = context[RANDOM_SEED_COLUMN]
            return context

        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[],
            pre_init=pre_init,
            init_context={RANDOM_SEED_COLUMN: 41},
        )
        row = {
            "input_tensor": torch.ones(3),
            "__record_id": "test",
            RANDOM_SEED_COLUMN: 17,
        }

        result = asyncio.run(udf.udf_for_item(row))

        assert seen_contexts == [{RANDOM_SEED_COLUMN: 17}]
        assert result[SAMPLING_SEED_COLUMN] == 17
        assert result[RANDOM_SEED_COLUMN] == 17, "the resolved seed rides with the row, as the tokenizer's does"
        assert udf.init_context == {RANDOM_SEED_COLUMN: 41}

    def test_a_seed_the_context_draws_rides_with_the_row_even_when_the_model_takes_no_sampling_seed(self):
        def pre_init(context):
            context[RANDOM_SEED_COLUMN] = 99  # drawn here: the row and the pin named none, and no sampling seed is set
            return context

        udf = FeatureGeneratorUDF(
            compute_by_rows=True,
            drop_keys=None,
            expected_input_keys=[],
            update_row=False,
            feature_generators=[],
            pre_init=pre_init,
        )

        result = asyncio.run(udf.udf_for_item({"input_tensor": torch.ones(3), "__record_id": "test"}))

        assert result[RANDOM_SEED_COLUMN] == 99 and SAMPLING_SEED_COLUMN not in result
