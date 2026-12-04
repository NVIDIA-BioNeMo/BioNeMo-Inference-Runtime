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

# Fold a bare protein sequence with Boltz-2 while built-in collectors fetch
# its MSA and template structures automatically and cache them on disk.
#
# Usage (ColabFold public API, no API key required):
#   python examples/quickstart/boltz2_collectors.py
#
# Or switch the MSA source to NVIDIA MSA Search NIM (requires NGC_API_KEY):
#   MSA_SOURCE=msa_nim NGC_API_KEY=... python examples/quickstart/boltz2_collectors.py

import json
import os

from bionemo_ir.data.schemas import InputRequest, Polymer
from bionemo_ir.experimental.workflows import (
    CollectorStageConfig,
    ExecutionSpec,
    MsaCollectorSpec,
    TemplateCollectorSpec,
    WorkflowConfig,
    build_workflow,
)
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec, FoldingStagesSpec
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import (
    FeatureGeneratorStageConfig,
    WriterStageConfig,
)
from bionemo_ir.models.boltz2 import Boltz2

# Step 1:
# ------------------------------------------------------------------------------
# Supply only the protein sequence; the collector stage fetches missing MSAs
# and templates before ParserStage runs.
SEQUENCE = "ACKIENIKYKGKEVESKLGSQLIDIFNDLDRAKEEYDKLSSPEFIAKFGDWINDEVERNVNEDGEPLLIQDVRQDSSKHYFFILKNGERFDLLTR"

request = InputRequest(
    input_id="T1031",
    polymers=[Polymer(chain_id=["A1"], sequence=SEQUENCE)],
)

# Step 2:
# ------------------------------------------------------------------------------
# Enable built-in "msa" and "templates" collectors. When both use "colabfold",
# they share one /ticket/msa archive download automatically.
msa_source = os.environ.get("MSA_SOURCE", "colabfold")
collectors = (
    MsaCollectorSpec(source=msa_source),
    TemplateCollectorSpec(source="colabfold", max_templates=4),
)

# Enable Boltz-2's template module so the trunk consumes downloaded templates.
model_config = Boltz2.get_pretrained_config("boltz-2")
model_config.trunk.use_templates_v2 = True

config = WorkflowConfig(
    engine=FoldingEngineSpec(
        model_source="boltz-2",
        runtime_args={"num_sampling_steps": 50},
        engine_kwargs={"config": model_config, "profile_inference": True},
    ),
    collectors=collectors,
    stages=FoldingStagesSpec(
        collector=CollectorStageConfig(
            cache_dir=os.environ.get("BIOIR_COLLECTOR_CACHE", "output/collector_cache"),
            max_concurrency=8,
        ),
        feature_generator=FeatureGeneratorStageConfig(init_context={"random_seed": 42}),
        writer=WriterStageConfig(output_path="output/collectors", format="cif"),
    ),
    execution=ExecutionSpec(backend="pipelined", prefetch=2),
)

# Step 3:
# ------------------------------------------------------------------------------
# Run the workflow; completed collector rows stream directly into CPU/GPU stages.
with build_workflow(config) as workflow:
    [result] = workflow.run([request])
row = result.candidates[0].payload
scores = json.loads(row["scores"])

summary = {
    "record_id": row["__record_id"],
    "output_path": row["output_path"],
    "ptm": scores["ptm"],
    "mean_plddt": round(sum(scores["plddt"]) / len(scores["plddt"]), 2),
}
print(json.dumps(summary, indent=2))
