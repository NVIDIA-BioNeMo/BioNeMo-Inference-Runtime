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

# Run one serial Boltz-2 prediction and print a compact confidence summary.

import json

from bionemo_ir.data.schemas import InputRequest, MSARecord, Polymer
from bionemo_ir.experimental.workflows import ExecutionSpec, WorkflowConfig, build_workflow
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec, FoldingStagesSpec
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import (
    FeatureGeneratorStageConfig,
    WriterStageConfig,
)

# Step 1:
# ------------------------------------------------------------------------------
# Prepare a complete protein request and its required unpaired MSA.
SEQUENCE = "ACKIENIKYKGKEVESKLGSQLIDIFNDLDRAKEEYDKLSSPEFIAKFGDWINDEVERNVNEDGEPLLIQDVRQDSSKHYFFILKNGERFDLLTR"

request = InputRequest(
    input_id="T1031",
    polymers=[
        Polymer(
            polymer_type="protein",
            chain_id=["A1"],
            sequence=SEQUENCE,
            msas=[MSARecord(content=f">T1031\n{SEQUENCE}\n")],
        )
    ],
)

# Step 2:
# ------------------------------------------------------------------------------
# Configure a deterministic serial workflow before introducing Ray replicas.
config = WorkflowConfig(
    engine=FoldingEngineSpec(
        model_source="boltz-2",
        runtime_args={"num_sampling_steps": 50},
        engine_kwargs={"profile_inference": True},
    ),
    stages=FoldingStagesSpec(
        feature_generator=FeatureGeneratorStageConfig(init_context={"random_seed": 42}),
        writer=WriterStageConfig(output_path="output/serial", format="cif"),
    ),
    execution=ExecutionSpec(backend="inline"),
)

# Run the prediction and decode the writer's JSON score payload.
with build_workflow(config) as workflow:
    [result] = workflow.run([request])
row = result.candidates[0].payload
scores = json.loads(row["scores"])

# Print compact scalars and shapes instead of large pLDDT and PAE arrays.
summary = {
    "record_id": row["__record_id"],
    "output_path": row["output_path"],
    "model_inference_time_s": round(row["model_inference_time"], 2),
    "score_keys": sorted(scores),
    "ptm": scores["ptm"],
    "mean_plddt": round(sum(scores["plddt"]) / len(scores["plddt"]), 2),
    "pae_shape": [len(scores["pae"]), len(scores["pae"][0])],
}
print(json.dumps(summary, indent=2))
