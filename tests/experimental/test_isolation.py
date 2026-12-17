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

"""Dependencies around ``bionemo_ir.experimental`` point inward, and the workflow layers stay apart.

``bionemo_ir.oracles`` and ``bionemo_ir.experimental.workflows.tasks.folding.processor`` are gone,
and ``bionemo_ir.pipeline`` survives only as a deprecated compatibility proxy for
``bionemo_ir.experimental.workflows`` that internal code does not import. Each model's data
pipeline lives in ``bionemo_ir.models.<model>.components``, the oracle provider contract in the
workflow core, and the structure resolvers in ``bionemo_ir.data``. Stable code imports only the
component contracts from the experimental package. Inside it, the runtime (``stage``,
``processor``, ``adapter``, ``config``, and ``workflow``) knows no domain: it imports no model code
and no task, and the tasks build on it. Model packages load their exports on first use, so neither
a data pipeline nor the model registration loads a network.
"""

from __future__ import annotations

import ast
import functools
import importlib
import importlib.util
import subprocess
import sys
import warnings
from pathlib import Path

import pytest


def _imported_modules(source: str, package_parts: tuple[str, ...]) -> list[str]:
    """Return every module target imported in ``source``, resolving relative imports."""
    modules: list[str] = []
    with warnings.catch_warnings():
        # A scanned script may hold an invalid escape sequence; its imports still parse.
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                if node.module:
                    modules.append(node.module)
                    # ``from bionemo_ir import experimental`` names the package through its parent.
                    modules.extend(f"{node.module}.{alias.name}" for alias in node.names)
                continue
            up = node.level - 1
            if up > len(package_parts):
                continue
            anchor = package_parts[: len(package_parts) - up]
            if node.module:
                resolved = ".".join([*anchor, node.module])
                modules.append(resolved)
                modules.extend(f"{resolved}.{alias.name}" for alias in node.names)
            else:
                modules.extend(".".join([*anchor, alias.name]) for alias in node.names)
    return modules


_REPO = Path(__file__).resolve().parents[2]
_PACKAGE = _REPO / "bionemo_ir"
_WORKFLOWS = "bionemo_ir.experimental.workflows"
# The runtime: stages, executors (processor/), processor adapter/registry, config, and builder.
_RUNTIME_MODULES = (
    f"{_WORKFLOWS}.stage",
    f"{_WORKFLOWS}.processor",
    f"{_WORKFLOWS}.adapter",
    f"{_WORKFLOWS}.config",
    f"{_WORKFLOWS}.workflow",
)
_FOLDING = f"{_WORKFLOWS}.tasks.folding"
_MODELS = ("boltz1", "boltz2", "boltz2_affinity", "openfold2", "openfold3", "protenix", "rfproteina")
_MODEL_CODE = ("bionemo_ir.models", "bionemo_ir._torch.modules", "bionemo_ir.registry", "bionemo_ir.hubs")
# Packages and modules removed without an alias; nothing may import them again.
_REMOVED = (
    "bionemo_ir.oracles",
    f"{_WORKFLOWS}.pipeline",
    f"{_WORKFLOWS}.specs",
    f"{_WORKFLOWS}.selectors",
    f"{_WORKFLOWS}.tasks.design.rfd4_atomworks",
    f"{_WORKFLOWS}.tasks.design.rfd4_metrics",
    f"{_FOLDING}.family",
    f"{_FOLDING}.processor",
    "bionemo_ir.models.boltz2_affinity.components.numerics",
    "bionemo_ir.models.rfproteina.components.numerics",
)
# The only experimental module that stable code may import: the contracts the model packages implement.
_CONTRACTS = "bionemo_ir.experimental.workflows.components"
# Modules that importing folding stages alone must not load: adapters, config, builder, and oracle.
_LOADED_ON_DEMAND = (
    f"{_WORKFLOWS}.adapter",
    f"{_WORKFLOWS}.config",
    f"{_WORKFLOWS}.workflow",
    f"{_FOLDING}.adapter",
    f"{_FOLDING}.oracle",
)


@functools.cache
def _imports_of(path: Path) -> tuple[str, ...]:
    package_parts = path.relative_to(_REPO).parts[:-1]
    return tuple(_imported_modules(path.read_text(), package_parts))


@functools.cache
def _package_py_files() -> tuple[Path, ...]:
    return tuple(sorted(_PACKAGE.rglob("*.py")))


def _offenders(paths: list[Path], forbidden: str) -> list[str]:
    """Return ``file: module`` for every import in ``paths`` of ``forbidden`` or one of its submodules."""
    found = []
    for path in paths:
        names = _imports_of(path)
        found += [f"{path.relative_to(_REPO)}: {n}" for n in names if n == forbidden or n.startswith(f"{forbidden}.")]
    return found


def _run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)


@pytest.mark.parametrize("module", _REMOVED)
def test_a_removed_module_is_gone(module: str) -> None:
    path = _REPO / Path(*module.split("."))
    assert not path.exists() and not path.with_suffix(".py").exists()
    try:
        spec = importlib.util.find_spec(module)
    except ModuleNotFoundError:  # the parent is a module now, not a package
        spec = None
    assert spec is None


@functools.cache
def _tracked_examples() -> tuple[Path, ...]:
    """Example scripts git tracks; a checkout can hold many local, untracked ones."""
    listing = subprocess.run(
        ["git", "ls-files", "--", "examples"], cwd=_REPO, capture_output=True, text=True, check=False
    ).stdout
    return tuple(_REPO / line for line in listing.splitlines() if line.endswith(".py") and (_REPO / line).is_file())


def test_nothing_imports_a_removed_module() -> None:
    sources = [*_package_py_files(), *sorted((_REPO / "tests").rglob("*.py")), *_tracked_examples()]
    assert len(sources) >= 500, f"scanned only {len(sources)} files"
    markers = (*_REMOVED, *(module.rpartition(".")[2] for module in _REMOVED), "from .")
    candidates = [
        path for path in sources if (text := path.read_text(errors="ignore")) and any(m in text for m in markers)
    ]
    offenders = [hit for module in _REMOVED for hit in _offenders(candidates, module)]
    assert not offenders, offenders


def test_non_legacy_code_does_not_import_deprecated_pipeline() -> None:
    """Internal package code and tracked examples do not depend on the deprecated ``bionemo_ir.pipeline`` proxy."""
    sources = [p for p in _package_py_files() if not p.is_relative_to(_PACKAGE / "pipeline")]
    sources.extend(_tracked_examples())
    assert len(sources) >= 200, f"scanned only {len(sources)} files"
    offenders = _offenders(sources, "bionemo_ir.pipeline")
    assert not offenders, offenders


def test_stable_code_imports_only_the_contracts_of_experimental_code() -> None:
    # ``bionemo_ir/pipeline`` is the deprecated compatibility proxy for ``bionemo_ir.experimental.workflows``.
    excluded = (_PACKAGE / "experimental", _PACKAGE / "pipeline")
    stable = [p for p in _package_py_files() if not any(p.is_relative_to(root) for root in excluded)]
    assert len(stable) >= 100, f"scanned only {len(stable)} files"
    parents = {"bionemo_ir.experimental", "bionemo_ir.experimental.workflows"}
    offenders = [
        hit
        for hit in _offenders(stable, "bionemo_ir.experimental")
        if (name := hit.split(": ")[1]) not in parents and name != _CONTRACTS and not name.startswith(f"{_CONTRACTS}.")
    ]
    assert not offenders, offenders


def test_the_contracts_import_no_model_code_no_runtime_and_no_task() -> None:
    path = _REPO / Path(*_CONTRACTS.split(".")).with_suffix(".py")
    forbidden = (*_MODEL_CODE, *_RUNTIME_MODULES, f"{_WORKFLOWS}.tasks")
    offenders = [hit for name in forbidden for hit in _offenders([path], name)]
    assert not offenders, offenders


def test_the_runtime_imports_no_model_code_and_no_task() -> None:
    runtime = []
    for name in _RUNTIME_MODULES:
        target = _REPO / Path(*name.split("."))
        if target.is_dir():
            runtime.extend(sorted(target.rglob("*.py")))
        else:
            runtime.append(target.with_suffix(".py"))
    assert len(runtime) >= 8 and all(path.is_file() for path in runtime), runtime
    forbidden = (*_MODEL_CODE, f"{_WORKFLOWS}.tasks")
    offenders = [hit for name in forbidden for hit in _offenders(runtime, name)]
    assert not offenders, offenders


def test_a_task_imports_no_model_package() -> None:
    """A task names a model only through the registry, so a second model of that task costs no task code."""
    tasks = sorted((_REPO / Path(*f"{_WORKFLOWS}.tasks".split("."))).rglob("*.py"))
    assert len(tasks) >= 15, f"scanned only {len(tasks)} files"
    forbidden = ("bionemo_ir.models", "bionemo_ir._torch.modules")
    offenders = [hit for name in forbidden for hit in _offenders(tasks, name)]
    assert not offenders, offenders


def test_models_data_and_kernels_do_not_import_the_registry() -> None:
    """The registry imports each model's ``factory.py``, so the reverse import would close a cycle."""
    roots = [_PACKAGE / "models", _PACKAGE / "data", _PACKAGE / "_torch"]
    sources = [path for root in roots for path in sorted(root.rglob("*.py"))]
    assert len(sources) >= 200, f"scanned only {len(sources)} files"
    offenders = _offenders(sources, "bionemo_ir.registry")
    assert not offenders, offenders


@pytest.mark.parametrize(
    "package",
    [
        "bionemo_ir.experimental.workflows",
        _FOLDING,
        f"{_WORKFLOWS}.tasks.design",
        f"{_WORKFLOWS}.tasks.scoring",
        "bionemo_ir.models",
        *(f"bionemo_ir.models.{m}" for m in _MODELS),
    ],
)
def test_every_lazy_export_resolves(package: str) -> None:
    module = importlib.import_module(package)
    missing = [name for name in module.__all__ if not hasattr(module, name)]
    assert not missing, missing


@pytest.mark.parametrize("model", _MODELS)
def test_a_models_data_pipeline_loads_no_network(model: str) -> None:
    """Model packages load their exports on first use; eager inits closed import cycles through ``const``."""
    submods = (
        "bionemo_ir.models.rfproteina.components.sampler, bionemo_ir.models.rfproteina.components.features, "
        "bionemo_ir.models.rfproteina.components.restore"
        if model == "rfproteina"
        else f"bionemo_ir.models.{model}.components.tokenizer, bionemo_ir.models.{model}.components.feature_factory"
    )
    result = _run(
        "import sys\n"
        f"import {submods}\n"
        "nets = [m for m in sys.modules if m.startswith('bionemo_ir.models.') and m.endswith('.modeling')]\n"
        "sys.exit(', '.join(nets) if nets else 0)\n"
    )
    assert result.returncode == 0, f"loaded: {result.stderr.strip()[-300:]}"


def test_registering_every_model_loads_no_network() -> None:
    """``import bionemo_ir`` registers each model's ``factory.py``; that must not load its network."""
    result = _run(
        "import sys\n"
        "import bionemo_ir\n"
        "from bionemo_ir.registry import ModelRegistry\n"
        "assert len(ModelRegistry.get_models()) >= 20\n"
        "for name in ModelRegistry.get_models():\n"
        "    ModelRegistry.get_default_runtime_args(name)\n"
        "nets = [m for m in sys.modules if m.startswith('bionemo_ir.models.') and m.endswith('.modeling')]\n"
        "sys.exit(', '.join(nets) if nets else 0)\n"
    )
    assert result.returncode == 0, f"loaded: {result.stderr.strip()[-300:]}"


def test_folding_stages_import_leaves_adapter_and_builder_unloaded() -> None:
    """Importing the folding stage definitions leaves adapter, config, builder, and oracle unloaded."""
    result = _run(
        "import sys\n"
        f"from {_FOLDING}.stages import FoldingEngineStage, ParserStage, WriterStage\n"
        f"loaded = [m for m in {_LOADED_ON_DEMAND!r} if m in sys.modules]\n"
        "sys.exit(', '.join(loaded) if loaded else 0)\n"
    )
    assert result.returncode == 0, f"loaded: {result.stderr.strip()}"


def test_every_import_form_is_detected() -> None:
    assert "bionemo_ir.experimental.workflows" in _imported_modules(
        "from ..experimental.workflows import SinglePass", ("bionemo_ir", "models")
    )
    assert "bionemo_ir.experimental.workflows.workflow" in _imported_modules(
        "from ..experimental.workflows import workflow", ("bionemo_ir", "models")
    )
    assert "bionemo_ir.experimental" in _imported_modules("from . import experimental", ("bionemo_ir",))
    assert "bionemo_ir.experimental" in _imported_modules("from bionemo_ir import experimental", ("bionemo_ir",))
    workflows = ("bionemo_ir", "experimental", "workflows")
    assert "bionemo_ir.pipeline" in _imported_modules("from ...pipeline import engine", workflows)
    assert "bionemo_ir.oracles" in _imported_modules("from bionemo_ir import (\n    oracles,\n)", workflows)
    assert "bionemo_ir.registry" in _imported_modules("from bionemo_ir import registry", workflows)
    assert "bionemo_ir.registry" in _imported_modules("import bionemo_ir.registry", workflows)
