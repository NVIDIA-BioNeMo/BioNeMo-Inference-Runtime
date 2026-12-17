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

"""Reading the experiment config a released RFProteína checkpoint records, without trusting the file."""

import os
from collections.abc import Callable
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from bionemo_ir.models.rfproteina.convert import (
    load_rfproteina_checkpoint_state,
    read_rfproteina_checkpoint,
    rfproteina_lora_options,
    rfproteina_reference_laws,
)

_CONFIG = {
    "lora": {"r": 32, "lora_alpha": 48.0, "use_rslora": True},
    "product_flowmatcher": {
        "bb_ca": {
            "zero_com_noise": True,
            "dim": 3,
            "stochastic_centering_mode": "x_0",
            "stochastic_centering_scale": 0.2,
            "stochastic_centering_scope": "per_group",
            "stochastic_centering_group_keys": ["molecule_iid"],
        },
        "local_latents": {"zero_com_noise": False, "stochastic_centering_mode": "none"},
    },
    "nn": {"noise_align_chirality": True, "nlayers": 2},
}


def _write(path: Path, *, hyper: object) -> None:
    torch.save({"state_dict": {"nn.w": torch.ones(2, 3)}, "hyper_parameters": hyper}, path)


def test_config_is_read_as_plain_data(tmp_path: Path) -> None:
    omegaconf = pytest.importorskip("omegaconf")
    path = tmp_path / "flow.ckpt"
    _write(path, hyper={"cfg_exp": omegaconf.OmegaConf.create(_CONFIG), "store_dir": "/somewhere"})

    checkpoint = read_rfproteina_checkpoint(path)

    assert set(checkpoint.state) == {"nn.w"}
    assert checkpoint.config["nn"] == {"noise_align_chirality": True, "nlayers": 2}
    assert checkpoint.config["lora"]["lora_alpha"] == 48.0
    assert type(checkpoint.config["lora"]) is dict
    assert type(checkpoint.config["product_flowmatcher"]["bb_ca"]["stochastic_centering_group_keys"]) is list


def test_lora_options_and_reference_laws_come_from_the_recorded_config(tmp_path: Path) -> None:
    omegaconf = pytest.importorskip("omegaconf")
    path = tmp_path / "flow.ckpt"
    _write(path, hyper={"cfg_exp": omegaconf.OmegaConf.create(_CONFIG)})
    config = read_rfproteina_checkpoint(path).config

    assert rfproteina_lora_options(config) == {"lora_alpha": 48.0, "use_rslora": True}
    laws = rfproteina_reference_laws(config)
    assert laws["bb_ca"]["stochastic_centering_group_keys"] == ("molecule_iid",)
    assert laws["bb_ca"]["stochastic_centering_scale"] == 0.2
    assert "dim" not in laws["bb_ca"]
    assert laws["local_latents"] == {"zero_com_noise": False, "stochastic_centering_mode": "none"}


@pytest.mark.parametrize(
    ("recorded", "options", "expected"),
    [
        ({"lora_alpha": 8, "use_rslora": True}, {}, (8, True)),
        ({"lora_alpha": 8, "use_rslora": True}, {"use_rslora": False}, (8, False)),
        ({"lora_alpha": 8, "use_rslora": False}, {"use_rslora": True}, (8, True)),
        ({"r": 8}, {"lora_alpha": 4}, (4, False)),
    ],
)
def test_factory_honors_explicit_lora_options(
    tmp_path: Path, recorded: dict[str, object], options: dict[str, object], expected: tuple[int, bool]
) -> None:
    """Check the merge arguments without constructing the network."""
    from bionemo_ir.models.rfproteina.factory import RFProteinaFactory

    path = tmp_path / "flow.ckpt"
    _write(path, hyper={"cfg_exp": {"lora": recorded}})
    kwargs = {"checkpoint_path": str(path), "autoencoder_checkpoint_path": str(path), **options}
    with patch("bionemo_ir.models.rfproteina.modeling.merge_rfproteina_lora", side_effect=StopIteration) as merge:
        with pytest.raises(StopIteration):
            RFProteinaFactory.create_model(engine_kwargs=kwargs, device="cpu")
    assert merge.call_args.kwargs == {"lora_alpha": expected[0], "use_rslora": expected[1]}


@pytest.mark.parametrize("field", ["noise_align_chirality", "noise_align_chirality_translate"])
def test_one_network_override_preserves_other_checkpoint_settings(tmp_path: Path, field: str) -> None:
    """Inspect the merged metadata before network construction."""
    from bionemo_ir.models.rfproteina.modeling import RFProteina

    path = tmp_path / "flow.ckpt"
    recorded = {"noise_align_chirality": True, "noise_align_chirality_translate": True, "nlayers": 2}
    _write(path, hyper={"cfg_exp": {"nn": recorded}})
    with patch.object(RFProteina, "_config_from_state_dicts", side_effect=StopIteration) as build:
        with pytest.raises(StopIteration):
            RFProteina.from_checkpoints(
                path, path, device="cpu", use_checkpoint_config=True, lora_alpha=None, **{field: False}
            )
    assert build.call_args.kwargs["reference_config"] == {**recorded, field: False}
    with pytest.raises(ValueError, match="either reference_config or explicit"):
        RFProteina.from_checkpoints(path, path, reference_config=recorded, **{field: False})


def test_a_checkpoint_that_records_no_config_reads_as_empty(tmp_path: Path) -> None:
    path = tmp_path / "ae.ckpt"
    torch.save({"state_dict": {"w": torch.zeros(1)}}, path)

    checkpoint = read_rfproteina_checkpoint(path)

    assert checkpoint.config == {}
    assert rfproteina_lora_options(checkpoint.config) is None
    assert rfproteina_reference_laws(checkpoint.config) == {}


@pytest.mark.parametrize(
    ("lora", "message"),
    [({"r": 8}, "without lora_alpha"), ({"lora_alpha": 16.0, "use_dora": True}, "DoRA")],
)
def test_lora_options_refuse_what_cannot_be_folded(lora: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        rfproteina_lora_options({"lora": lora})


def test_an_explicit_scale_still_rejects_unsupported_adapters() -> None:
    with pytest.raises(ValueError, match="DoRA"):
        rfproteina_lora_options({"lora": {"use_dora": True}}, alpha_override=8)


def test_inert_interpolation_names_the_unresolved_field() -> None:
    """Report the source and field without evaluating checkpoint expressions."""
    config = {"lora": {"lora_alpha": "${scale}"}}
    with pytest.raises(ValueError, match=r"flow.ckpt: lora\.lora_alpha must resolve to a number"):
        rfproteina_lora_options(config, "flow.ckpt")
    assert rfproteina_lora_options(config, alpha_override=8) == {"lora_alpha": 8.0, "use_rslora": False}


class _Exploit:
    """Pickles as a call to ``os.system``; reading the file must never make it."""

    def __reduce__(self) -> tuple[Callable[[str], int], tuple[str]]:
        return (os.system, ("touch exploit_marker",))


def test_reading_runs_no_code_the_file_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "flow.ckpt"
    _write(path, hyper={"cfg_exp": {"lora": {"lora_alpha": 1.0}}, "callbacks": _Exploit()})

    checkpoint = read_rfproteina_checkpoint(path)

    assert checkpoint.config == {"lora": {"lora_alpha": 1.0}}
    assert not (tmp_path / "exploit_marker").exists()
    assert set(load_rfproteina_checkpoint_state(path)) == {"nn.w"}


def test_a_released_checkpoint_gives_its_own_config() -> None:
    from bionemo_ir.hubs import resolve_rfproteina_checkpoint

    flow = resolve_rfproteina_checkpoint()
    if flow is None or not Path(flow).is_file():
        pytest.skip("RFPROTEINA_LDM_CKPT is not set to the released checkpoint")

    checkpoint = read_rfproteina_checkpoint(flow)

    assert rfproteina_lora_options(checkpoint.config) == {"lora_alpha": 64.0, "use_rslora": False}
    laws = rfproteina_reference_laws(checkpoint.config)
    assert laws["bb_ca"]["stochastic_centering_mode"] == "x_0"
    assert laws["local_latents"]["stochastic_centering_mode"] == "none"
    assert checkpoint.config["nn"]["noise_align_chirality"] is True
    assert set(load_rfproteina_checkpoint_state(flow)) == set(checkpoint.state)
