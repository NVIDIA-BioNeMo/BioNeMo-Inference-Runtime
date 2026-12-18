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

#include "launcher.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <cstdint>

namespace nb = nanobind;
using namespace nb::literals;

namespace bioir::cutedsl::trimul_kf_k2
{

void bind(nb::module_& parent)
{
  nb::module_ module = parent.def_submodule(
    "trimul_kf_k2", "Direct CUDA Driver launcher for precompiled Hopper and Blackwell TriMul KF K2 CUBINs");

  nb::enum_<DType>(module, "DType").value("BFLOAT16", DType::kBFloat16);

  nb::class_<KernelSpec>(module, "KernelSpec")
    .def_ro("target_sm", &KernelSpec::target_sm)
    .def_ro("kernel_sm", &KernelSpec::kernel_sm)
    .def_ro("outgoing", &KernelSpec::outgoing)
    .def_ro("kernel_variant", &KernelSpec::kernel_variant)
    .def_ro("tile_m", &KernelSpec::tile_m)
    .def_ro("tile_n", &KernelSpec::tile_n)
    .def_ro("cluster_m", &KernelSpec::cluster_m)
    .def_ro("defer_kmin", &KernelSpec::defer_kmin)
    .def_ro("split_epi", &KernelSpec::split_epi)
    .def_ro("num_threads", &KernelSpec::num_threads)
    .def_ro("dynamic", &KernelSpec::dynamic)
    .def_ro("cluster_n", &KernelSpec::cluster_n)
    .def_ro("clc", &KernelSpec::clc)
    .def_ro("tail_w", &KernelSpec::tail_w)
    .def_ro("tile_k", &KernelSpec::tile_k)
    .def_ro("stages", &KernelSpec::stages)
    .def_ro("warp_m", &KernelSpec::warp_m)
    .def_ro("warp_n", &KernelSpec::warp_n)
    .def_ro("blocks_per_sm", &KernelSpec::blocks_per_sm)
    .def_ro("epi_n", &KernelSpec::epi_n)
    .def_ro("epi_stages", &KernelSpec::epi_stages)
    .def_ro("ab_e4m3", &KernelSpec::ab_e4m3)
    .def_ro("group_m", &KernelSpec::group_m);

  nb::class_<KernelConfig>(module, "KernelConfig")
    .def_ro("spec", &KernelConfig::spec)
    .def_ro("dtype", &KernelConfig::dtype)
    .def_ro("cubin", &KernelConfig::cubin)
    .def_prop_ro("dynamic_smem_bytes", &dynamic_smem_bytes)
    .def_prop_ro("variant_id", [](KernelConfig const& config) { return config.cubin.variant_id; })
    .def_prop_ro("kernel_symbol", [](KernelConfig const& config) { return config.cubin.kernel_symbol; });

  nb::class_<LaunchParams>(module, "LaunchParams")
    .def(nb::init<>())
    .def_rw("a", &LaunchParams::a)
    .def_rw("b", &LaunchParams::b)
    .def_rw("prod", &LaunchParams::prod)
    .def_rw("n", &LaunchParams::n)
    .def_rw("l", &LaunchParams::l)
    .def_rw("ab_pitch", &LaunchParams::ab_pitch)
    .def_rw("ab_plane", &LaunchParams::ab_plane)
    .def_rw("prod_pitch", &LaunchParams::prod_pitch)
    .def_rw("prod_plane", &LaunchParams::prod_plane)
    .def_rw("counter", &LaunchParams::counter)
    .def_rw("scale", &LaunchParams::scale)
    .def_rw("stream", &LaunchParams::stream);

  module.def("kernel_specs", &kernel_specs, "Return every registered trimul KF K2 variant.");
  module.def(
    "make_kernel_config",
    &make_kernel_config,
    "target_sm"_a,
    "dtype"_a,
    "outgoing"_a,
    "kernel_variant"_a,
    "tile_n"_a,
    "cluster_m"_a,
    "defer_kmin"_a,
    "split_epi"_a,
    "dynamic"_a = false,
    "cluster_n"_a = 0U,
    "clc"_a = false,
    "tail_w"_a = 0U,
    "ab_e4m3"_a = false);
  module.def(
    "make_sm120_kernel_config",
    &make_sm120_kernel_config,
    "target_sm"_a,
    "dtype"_a,
    "outgoing"_a,
    "kernel_variant"_a,
    "tile_m"_a,
    "tile_n"_a,
    "tile_k"_a,
    "stages"_a,
    "warp_m"_a,
    "warp_n"_a,
    "blocks_per_sm"_a,
    "epi_n"_a,
    "epi_stages"_a,
    "ab_e4m3"_a = false,
    "group_m"_a = 1U);
  module.def(
    "launch",
    [](KernelConfig const& config, LaunchParams const& params)
    {
      nb::gil_scoped_release release;
      trimul_kf_k2::launch(config, params);
    },
    "config"_a,
    "params"_a,
    "Launch using prepacked raw pointers, shapes, and stream.");
}

} // namespace bioir::cutedsl::trimul_kf_k2
