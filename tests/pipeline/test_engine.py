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

from unittest.mock import Mock, patch

import numpy as np
import torch
import torch.nn as nn

from bionemo_ir.data.columns import RANDOM_SEED_COLUMN, SAMPLING_SEED_COLUMN, STAGE_TIMING_COLUMN
from bionemo_ir.experimental.workflows.components import PostProcessorBase
from bionemo_ir.experimental.workflows.stage import StatefulStageUDF
from bionemo_ir.experimental.workflows.tasks.folding.engine import FoldingEngine

# Determine device based on CUDA availability
TEST_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class MockEngineConfig:
    """Mock EngineConfig for testing."""

    def __init__(self):
        self.name = "test_model"
        self.model = Mock()
        self.device = Mock(device=TEST_DEVICE)
        self.postprocessor = Mock()
        self.accelerated = None
        self.profile_inference = False
        self.all_samples = False


class MockModel(nn.Module):
    """Mock model for testing."""

    def __init__(self, config=None, model_name=None):
        super().__init__()
        self.config = config
        self.model_name = model_name
        self.linear = nn.Linear(10, 10)

    def forward(self, batch):
        return {"output": torch.randn(2, 3, 10)}

    def optimize(self, accelerated_configs, **kwargs):
        return self


class MockSeededModel(MockModel):
    """Mock model that records the seed and feature dict for each call."""

    def __init__(self, config=None, model_name=None):
        super().__init__(config=config, model_name=model_name)
        self.sampling_seeds = []
        self.batches = []

    def forward(self, batch, sampling_seed=None):
        self.sampling_seeds.append(sampling_seed)
        self.batches.append(batch)
        return {"output": torch.randn(2, 3, 10)}


class MockPostProcessor(PostProcessorBase):
    """Mock postprocessor for testing."""

    def __call__(self, batch, output):
        return {"processed": output}


class MockSamplesPostProcessor(MockPostProcessor):
    """A postprocessor that also lists every sample, best first, as the real ones do."""

    def samples(self, batch, output):
        return [{"processed": output, "rank": rank} for rank in range(3)]


class TestFoldingEngine:
    """Test suite for FoldingEngine - four essential tests."""

    def test_initialization_creates_model_and_postprocessor(self):
        """Test that FoldingEngine initializes model and postprocessor correctly."""
        config = MockEngineConfig()

        with (
            patch.object(FoldingEngine, "create_model") as mock_create_model,
            patch.object(FoldingEngine, "create_postprocessor") as mock_create_postprocessor,
        ):
            engine = FoldingEngine(config, MockModel, MockPostProcessor)

            assert engine.config == config
            assert engine.model_cls == MockModel
            assert engine.postprocessor_cls == MockPostProcessor
            mock_create_model.assert_called_once()
            mock_create_postprocessor.assert_called_once()

    def test_transfer_batch_to_device(self):
        """Test that transfer_batch_to_device correctly moves data to device."""
        config = MockEngineConfig()
        engine = FoldingEngine(config, MockModel)

        # Test with mixed batch data
        batch = {
            "tensor_data": torch.randn(2, 3),
            "numpy_data": np.array([1, 2, 3]),
            "string_data": "test",
            "int_data": 42,
        }

        device_batch = engine.transfer_batch_to_device(batch)

        # Verify tensors/arrays are converted
        assert isinstance(device_batch["tensor_data"], torch.Tensor)
        assert isinstance(device_batch["numpy_data"], torch.Tensor)
        assert device_batch["tensor_data"].device.type == TEST_DEVICE

        # Verify non-tensor data is preserved
        assert device_batch["string_data"] == "test"
        assert device_batch["int_data"] == 42

    def test_execute_runs_inference_pipeline(self):
        """Test that execute runs the full inference pipeline."""
        config = MockEngineConfig()
        engine = FoldingEngine(config, MockModel, MockPostProcessor)

        # Create test batch
        batch = {"input": torch.randn(2, 10), "metadata": "test_metadata"}

        # Execute inference
        output = engine.execute(batch)

        # Verify output structure
        assert "processed" in output
        assert "output" in output["processed"]

    def test_execute_samples_returns_every_sample_and_execute_the_one_it_always_did(self):
        engine = FoldingEngine(MockEngineConfig(), MockModel, MockSamplesPostProcessor)
        batch = {"input": torch.randn(2, 10)}

        samples = engine.execute_samples(batch)

        assert [sample["rank"] for sample in samples] == [0, 1, 2]
        assert set(engine.execute(batch)) == {"processed"}, "execute has no rank: it never lists samples"

    def test_execute_samples_of_a_postprocessor_with_the_default_samples_is_the_one_output(self):
        engine = FoldingEngine(MockEngineConfig(), MockModel, MockPostProcessor)

        [only] = engine.execute_samples({"input": torch.randn(2, 10)})

        assert "processed" in only

    def test_execute_samples_makes_every_record_own_its_arrays(self):
        raw = np.arange(12.0)
        views = [raw[:4], raw[4:8], raw[8:]]

        class Viewing(MockPostProcessor):
            def samples(self, batch, output):
                return [{"plddt": view, "ptm": 0.5} for view in views]

        engine = FoldingEngine(MockEngineConfig(), MockModel, Viewing)

        records = engine.execute_samples({"input": torch.randn(2, 10)})

        assert all(record["plddt"].flags.owndata for record in records)
        assert not any(np.shares_memory(record["plddt"], raw) for record in records)
        np.testing.assert_array_equal(records[1]["plddt"], [4.0, 5.0, 6.0, 7.0])

    def test_create_model_with_accelerated_configs(self):
        """Test model creation with acceleration enabled."""
        config = MockEngineConfig()
        config.accelerated = Mock()  # Enable acceleration

        engine = FoldingEngine(config, MockModel)

        assert engine.model is not None
        assert next(engine.model.parameters()).device.type == TEST_DEVICE

    def test_execute_passes_each_request_seed_without_mutating_runtime_args(self):
        """Request seeds remain per-call instead of becoming engine state."""
        config = MockEngineConfig()
        engine = FoldingEngine(config, MockSeededModel, MockPostProcessor)
        batch = {"input": torch.randn(2, 10), SAMPLING_SEED_COLUMN: 17}

        engine.execute(batch)
        batch[SAMPLING_SEED_COLUMN] = 29
        engine.execute(batch)

        assert engine.model.sampling_seeds == [17, 29]
        assert all(SAMPLING_SEED_COLUMN not in model_batch for model_batch in engine.model.batches)
        assert engine.runtime_args == {}

    def test_execute_keeps_pipeline_columns_out_of_the_model_batch(self):
        """Stage timings and the pipeline's own columns would key a graph region that takes the feature dict."""
        config = MockEngineConfig()
        engine = FoldingEngine(config, MockSeededModel, MockPostProcessor)
        row = {
            "input": torch.randn(2, 10),
            "token_resnames": ["GLY", "PRO"],
            STAGE_TIMING_COLUMN: {"ParserUDF": 0.0056, "FeatureGeneratorUDF": 0.0426},
            StatefulStageUDF.RECORD_ID_IN_BATCH_COLUMN: "7WR3_seed2",
            StatefulStageUDF.IDX_IN_BATCH_COLUMN: 1,
            "__inference_error__": {"error_msg": None, "traceback": None},
            RANDOM_SEED_COLUMN: 17,  # the resolved request seed rides with the row, for the program stage
        }

        engine.execute(row)

        assert set(engine.model.batches[0]) == {"input", "token_resnames"}

    def test_explicit_runtime_sampling_seed_overrides_request_seed(self):
        """A model-only seed override keeps its documented precedence."""
        config = MockEngineConfig()
        engine = FoldingEngine(
            config,
            MockSeededModel,
            MockPostProcessor,
            runtime_args={"sampling_seed": 41},
        )

        engine.execute({"input": torch.randn(2, 10), SAMPLING_SEED_COLUMN: 17})

        assert engine.model.sampling_seeds == [41]
