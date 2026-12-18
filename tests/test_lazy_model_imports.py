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

"""Importing one model must not import another model's code.

Each check runs in a fresh interpreter, so modules the test session already
imported do not hide a regression.
"""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import bionemo_ir

MODELS = ("boltz1", "boltz2", "opendde", "openfold2", "openfold3", "protenix", "rfproteina")
_PACKAGE_PARENT = Path(bionemo_ir.__file__).resolve().parent.parent

# Boltz-1 reuses Boltz-2's MSA config, denoising graph policy and token vocabulary, and Boltz-2 converts its
# Pairformer and diffusion transformer with Boltz-1's checkpoint mapping. The pair is one model family.
# OpenDDE subclasses Protenix and shares its network modules and checkpoint converters.
_MODEL_ALLOWED = {
    "boltz1": {
        "bionemo_ir.models.boltz2",
        "bionemo_ir.models.boltz2.config",
        "bionemo_ir.models.boltz2.const",
    },
    "boltz2": {"bionemo_ir.models.boltz1", "bionemo_ir.models.boltz1.convert"},
    "opendde": {
        "bionemo_ir._torch.modules.protenix",
        *(
            f"bionemo_ir._torch.modules.protenix.{name}"
            for name in (
                "_common",
                "atom_attention",
                "confidence",
                "diffusion",
                "embedders",
                "heads",
                "summary",
                "template",
                "trunk",
            )
        ),
        "bionemo_ir.models.protenix.config",
        "bionemo_ir.models.protenix.convert",
        "bionemo_ir.models.protenix.modeling",
    },
}

# Pipelines another model's pipeline is built on. Boltz-1's data pipeline is Boltz-2's; Protenix shares Boltz-2's
# atom vocabulary and OpenFold3's residue vocabulary and template selection; OpenDDE extends Protenix's pipeline.
_PROTENIX_PIPELINE_ALLOWED = {
    "bionemo_ir.models.boltz2",
    "bionemo_ir.models.boltz2.const",
    "bionemo_ir.models.openfold3",
    "bionemo_ir.models.openfold3.const",
    "bionemo_ir.models.openfold3.components",
    "bionemo_ir.models.openfold3.components.common",
    "bionemo_ir.models.openfold3.components.template_logic",
}
_PIPELINE_ALLOWED = {
    "boltz1": {
        "bionemo_ir.models.boltz2.components",
        *(
            f"bionemo_ir.models.boltz2.components.{name}"
            for name in (
                "constraints",
                "feature_collators",
                "feature_context",
                "feature_factory",
                "feature_generators",
                "featurizer",
                "postprocessor",
                "structure",
                "template_logic",
                "tokenizer_logic",
            )
        ),
    },
    "protenix": _PROTENIX_PIPELINE_ALLOWED,
    "opendde": {
        *_PROTENIX_PIPELINE_ALLOWED,
        "bionemo_ir.models.protenix.const",
        "bionemo_ir.models.protenix.components",
        *(
            f"bionemo_ir.models.protenix.components.{name}"
            for name in (
                "feature_collators",
                "feature_context",
                "feature_generators",
                "msa",
                "postprocessor",
                "structure",
                "templates",
            )
        ),
    },
}

# Importing the registry loads each model's package shell and its factory module. A
# factory declares its components and loads no network or data-pipeline code. Allowing exactly these names, not
# everything under ``bionemo_ir.models.<model>``, lets a heavy import added to a factory fail the test.
_SHELLS = {
    name
    for model in (*MODELS, "boltz2_affinity")
    for name in (f"bionemo_ir.models.{model}", f"bionemo_ir.models.{model}.factory")
}

_PROBE = """
import json, re, sys
own, models = sys.argv[1], set(json.loads(sys.argv[2]))
exec(sys.argv[3])
pattern = re.compile(r"^bionemo_ir\\.(?:models|_torch\\.modules)\\.(\\w+)")
# The shared Boltz network modules belong to both Boltz models.
owners = {"boltz": {"boltz1", "boltz2"}}
foreign = sorted(
    name for name in sys.modules
    if (match := pattern.match(name))
    and (owner := owners.get(match.group(1), {match.group(1)}) & models)
    and own not in owner
)
print(json.dumps(foreign))
"""


def _foreign_modules(own: str, code: str) -> set[str]:
    """Run ``code`` in a fresh CPU-only interpreter; return the other models' modules it imported."""
    # Resolve the same bionemo_ir this session imported, whether a source tree or an installed wheel.
    python_path = os.pathsep.join(filter(None, [str(_PACKAGE_PARENT), os.environ.get("PYTHONPATH")]))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": python_path}
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, own, json.dumps(MODELS), code],
        capture_output=True,
        check=True,
        env=env,
        text=True,
    )
    return set(json.loads(result.stdout.strip().splitlines()[-1]))


def _unexpected(model: str, foreign: set[str]) -> list[str]:
    return sorted(foreign - _MODEL_ALLOWED.get(model, set()) - _SHELLS)


@pytest.mark.parametrize(
    ("model", "attr"),
    [
        ("boltz1", "Boltz1"),
        ("boltz2", "Boltz2"),
        ("opendde", "OpenDDE"),
        ("openfold2", "OpenFold2"),
        ("openfold3", "OpenFold3"),
        ("protenix", "Protenix"),
        ("rfproteina", "RFProteina"),
    ],
)
def test_model_class_imports_only_its_model(model: str, attr: str) -> None:
    """``from bionemo_ir.models.<model> import <Class>`` loads no other model's modules."""
    foreign = _foreign_modules(model, f"from bionemo_ir.models.{model} import {attr}")

    assert _unexpected(model, foreign) == []


def test_models_package_imports_no_model() -> None:
    """``import bionemo_ir.models`` defers every model until its class is accessed."""
    assert _unexpected("", _foreign_modules("", "import bionemo_ir.models")) == []


@pytest.mark.parametrize(
    ("model", "factory"),
    [
        ("boltz1", "Boltz1Factory"),
        ("boltz2", "Boltz2Factory"),
        ("opendde", "OpenDDEFactory"),
        ("openfold2", "OpenFold2Factory"),
        ("openfold2", "OpenFold2MultimerFactory"),
        ("openfold3", "OpenFold3Factory"),
        ("protenix", "ProtenixFactory"),
    ],
)
def test_registry_factory_imports_only_its_model(model: str, factory: str) -> None:
    """The registry calls that assemble a pipeline load no other model's modules but factories and shared helpers."""
    code = (
        f"from bionemo_ir.registry import {factory} as f\n"
        "f.get_model_class(); f.get_tokenizer(); f.get_feature_factory(); f.get_postprocessor()"
    )
    foreign = _foreign_modules(model, code) - _PIPELINE_ALLOWED.get(model, set())

    assert _unexpected(model, foreign) == []


@pytest.mark.parametrize("model", ["", *MODELS])
def test_probe_assigns_shared_boltz_modules_to_both_boltz_models(model: str) -> None:
    """``bionemo_ir._torch.modules.boltz`` is foreign to every model but Boltz-1 and Boltz-2."""
    name = "bionemo_ir._torch.modules.boltz.trunk"
    code = f"import sys, types; sys.modules[{name!r}] = types.ModuleType({name!r})"

    expected = [] if model in ("boltz1", "boltz2") else [name]
    assert _unexpected(model, _foreign_modules(model, code)) == expected


@pytest.mark.parametrize(
    "package",
    [
        "bionemo_ir._torch.utils",
        "bionemo_ir._torch.utils.kernel",
        "bionemo_ir.models",
        *(f"bionemo_ir.models.{model}" for model in MODELS),
    ],
)
def test_public_names_resolve(package: str) -> None:
    """Every name in a package's ``__all__`` still resolves after the lazy split."""
    module = importlib.import_module(package)

    for name in module.__all__:
        assert getattr(module, name) is not None, name


def test_kernel_backend_check_is_lightweight() -> None:
    """Both utility packages expose the same installation check before PyTorch loads."""
    _foreign_modules(
        "",
        """\
from bionemo_ir._torch import utils
from bionemo_ir._torch.utils import kernel

assert utils.require_kernel_backend is kernel.require_kernel_backend
assert utils.CuTeDSLKernelLibraryUnavailable is kernel.CuTeDSLKernelLibraryUnavailable
utils.require_kernel_backend()
assert not {"torch", "triton", "bionemo_ir.libs._cutedsl_kernels"}.intersection(sys.modules)
""",
    )


def test_metadata_and_request_schemas_do_not_load_torch() -> None:
    """A request producer needs no tensor runtime, device context or Arrow library."""
    _foreign_modules(
        "",
        "import bionemo_ir\n"
        "from bionemo_ir.hubs import FoldingSupportMatrix\n"
        "from bionemo_ir.data.schemas import InputRequest\n"
        "assert bionemo_ir.__version__ and FoldingSupportMatrix.Boltz2 and InputRequest\n"
        "assert not {'torch', 'triton', 'pyarrow', 'bionemo_ir.registry'}.intersection(sys.modules)",
    )


def test_registry_access_still_registers_builtins() -> None:
    """Direct access on the package and explicit imports resolve to the same populated registry."""
    _foreign_modules(
        "",
        "import bionemo_ir\n"
        "names = bionemo_ir.registry.ModelRegistry.get_models()\n"
        "from bionemo_ir.registry import ModelRegistry, register_all_factories\n"
        "assert names and names == ModelRegistry.get_models()\n"
        "assert bionemo_ir.register_all_factories is register_all_factories\n"
        "for name in names: ModelRegistry.get_default_runtime_args(name)\n"
        "assert 'torch' not in sys.modules",
    )


def test_inline_stage_defers_arrow_and_handles_empty_arrow_tables() -> None:
    """An inline worker can start without Arrow and still accept Ray's empty table."""
    _foreign_modules(
        "",
        "import asyncio\n"
        "from bionemo_ir.experimental.workflows.stage import StatefulStageUDF\n"
        "assert 'pyarrow' not in sys.modules\n"
        "import pyarrow\n"
        "async def check():\n"
        "    batch = pyarrow.table({'id': []})\n"
        "    assert [row async for row in StatefulStageUDF()(batch)] == [{}]\n"
        "asyncio.run(check())",
    )


def test_cpu_workflow_stages_parse_a_request_without_torch() -> None:
    """A fresh collector, parser or writer worker needs no GPU libraries."""
    _foreign_modules(
        "",
        """\
import asyncio
from bionemo_ir.data.schemas import InputRequest, MSARecord, Polymer
from bionemo_ir.experimental.workflows import CollectorStageConfig
from bionemo_ir.experimental.workflows.tasks.folding.stages import ParserStage, WriterStage
from bionemo_ir.experimental.workflows.tasks.folding.stages.parser_stage import ParserUDF

request = InputRequest(
    input_id="request",
    polymers=[Polymer(chain_id=["A"], sequence="ACKI", msas=[MSARecord(content=">A\\nACKI\\n")])],
)
result = asyncio.run(ParserUDF().udf_for_item({"record": request}))
assert result["parsed"]["polymers"][0]["sequence"] == "ACKI"
assert not {"torch", "triton", "pyarrow", "ray"}.intersection(sys.modules)
""",
    )


def test_quickstart_config_defers_optional_libraries() -> None:
    """A standard folding configuration resolves before Ray, Arrow and the EDM kernels load."""
    _foreign_modules(
        "",
        """\
from bionemo_ir.experimental.workflows import ExecutionSpec, WorkflowConfig, build_workflow
from bionemo_ir.experimental.workflows.tasks.folding import FoldingEngineSpec, FoldingStagesSpec
from bionemo_ir.experimental.workflows.tasks.folding.stages.configs import FeatureGeneratorStageConfig, WriterStageConfig

config = WorkflowConfig(
    engine=FoldingEngineSpec(model_source="boltz-2", runtime_args={"num_sampling_steps": 50}),
    stages=FoldingStagesSpec(
        feature_generator=FeatureGeneratorStageConfig(init_context={"random_seed": 42}),
        writer=WriterStageConfig(format="cif"),
    ),
    execution=ExecutionSpec(backend="inline"),
)
assert callable(build_workflow) and config.primary_engine().model_source == "boltz-2"
assert not {"ray", "pyarrow", "bionemo_ir._torch.sampling.edm"}.intersection(sys.modules)
from bionemo_ir._torch import sampling
assert all(getattr(sampling, name) is not None for name in sampling.__all__)
""",
    )


def test_evaluating_tensor_annotations_resolves_the_original_types() -> None:
    """Runtime inspection can resolve the annotations without a caller supplying globals."""
    _foreign_modules(
        "",
        """\
from typing import get_type_hints
from bionemo_ir.data.features.msa import msa_profile
from bionemo_ir.experimental.workflows import RngContext
from bionemo_ir.experimental.workflows.components import ModelComponentsFactory
from bionemo_ir.registry import GenerativeRegistry, ModelRegistry, ScoringRegistry

assert "torch" not in sys.modules
generator_type = get_type_hints(RngContext)["generator"]
import torch
from bionemo_ir.configs import BaseConfig

assert generator_type is torch.Generator
assert get_type_hints(msa_profile)["return"] is torch.Tensor
assert get_type_hints(ModelComponentsFactory.featurization_config)["return"] is BaseConfig
for registry in (ModelRegistry, GenerativeRegistry, ScoringRegistry):
    assert get_type_hints(registry.get_model_class)["return"] == type[torch.nn.Module]
    for name in registry.get_models():
        factory = registry.get_factory(name)
        assert get_type_hints(factory.get_model_class)["return"] == type[torch.nn.Module]
""",
    )


def test_ray_dispatcher_import_needs_no_tensor_runtime() -> None:
    """The actor that relays Ray Data batches does not load the model runtime."""
    _foreign_modules(
        "",
        """\
from bionemo_ir.experimental.workflows.processor._ray_pool import _Dispatch
from bionemo_ir.experimental.workflows.processor import Processor, SerialProcessor
assert not {"torch", "triton", "ray", "pyarrow"}.intersection(sys.modules)
from bionemo_ir.experimental.workflows.processor import PipelinedSerialProcessor
from bionemo_ir.experimental.workflows.processor.pipelined import PipelinedSerialProcessor as implementation
assert PipelinedSerialProcessor is implementation
""",
    )
