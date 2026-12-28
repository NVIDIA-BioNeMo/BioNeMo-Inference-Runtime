/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kf_pair_transition_sm90/launcher.h"

#include <nanobind/nanobind.h>

namespace nb = nanobind;
using namespace nb::literals;

namespace bioir::kf_pair_transition_sm90
{

void bind(nb::module_& parent)
{
  nb::module_ module = parent.def_submodule(
    "kf_pair_transition_sm90",
    "SM90a E4M3 fused PairTransition + RMSNorm attention pair-bias kernel (width=384, hidden=768, heads=12)");

  nb::class_<LaunchParams>(module, "LaunchParams")
    .def(nb::init<>())
    .def_rw("z_in", &LaunchParams::z_in)
    .def_rw("gamma", &LaunchParams::gamma)
    .def_rw("beta", &LaunchParams::beta)
    .def_rw("w1_q", &LaunchParams::w1_q)
    .def_rw("alpha1", &LaunchParams::alpha1)
    .def_rw("b1", &LaunchParams::b1)
    .def_rw("w2_q", &LaunchParams::w2_q)
    .def_rw("alpha2", &LaunchParams::alpha2)
    .def_rw("b2", &LaunchParams::b2)
    .def_rw("fold0", &LaunchParams::fold0)
    .def_rw("fold1", &LaunchParams::fold1)
    .def_rw("z_out", &LaunchParams::z_out)
    .def_rw("token_mask", &LaunchParams::token_mask)
    .def_rw("bout0", &LaunchParams::bout0)
    .def_rw("bout1", &LaunchParams::bout1)
    .def_rw("row_sumsq", &LaunchParams::row_sumsq)
    .def_rw("batch", &LaunchParams::batch)
    .def_rw("tokens", &LaunchParams::tokens)
    .def_rw("padded_keys", &LaunchParams::padded_keys)
    .def_rw("bias_layers", &LaunchParams::bias_layers)
    .def_rw("mask_fill_zero", &LaunchParams::mask_fill_zero)
    .def_rw("stream", &LaunchParams::stream);

  module.attr("PAIR_DIM") = 384;
  module.attr("HIDDEN_DIM") = 768;
  module.attr("NUM_HEADS") = 12;

  module.def(
    "is_supported", &is_supported, "Return True when the active CUDA device is SM90 and the kernel is enabled.");

  module.def(
    "quantize_weight",
    [](std::uint64_t bf16_src, std::uint64_t e4m3_dst, std::size_t count, std::uint64_t stream)
    {
      nb::gil_scoped_release release;
      return quantize_weight(bf16_src, e4m3_dst, count, stream);
    },
    "bf16_src"_a,
    "e4m3_dst"_a,
    "count"_a,
    "stream"_a,
    "Quantize a contiguous BF16 weight tensor to E4M3 (uint8) and return its max-abs / 448.0 scale.");

  module.def(
    "launch",
    [](LaunchParams const& params)
    {
      nb::gil_scoped_release release;
      return launch(params);
    },
    "params"_a,
    "Launch the fused SM90a E4M3 PairTransition + pair-bias kernel; returns False when declined.");
}

} // namespace bioir::kf_pair_transition_sm90
