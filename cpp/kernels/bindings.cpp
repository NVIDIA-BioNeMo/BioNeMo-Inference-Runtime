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

#include "cubin_runtime.h"
#include "cutedsl_tensor_abi.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#if !defined(Py_LIMITED_API) || Py_LIMITED_API != 0x030C0000
#error "BioIR requires the CPython 3.12 limited API"
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace bioir::cutedsl::adaln_layernorm_sigmoid
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::adaln_layernorm_sigmoid

namespace bioir::cutedsl::gated_sigmoid
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::gated_sigmoid

namespace bioir::cutedsl::outer_product_mean
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::outer_product_mean

namespace bioir::cutedsl::triangle_attention
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::triangle_attention

namespace bioir::cutedsl::pairwise_attention
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::pairwise_attention

namespace bioir::cutedsl::dual_gemm_x_x
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::dual_gemm_x_x

namespace bioir::cutedsl::dual_gemm_x0_x1
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::dual_gemm_x0_x1

namespace bioir::cutedsl::pair_weighted_averaging
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::pair_weighted_averaging

namespace bioir::cutedsl::transition_mlp
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::transition_mlp

namespace bioir::cutedsl::conditioned_transition_mlp
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::conditioned_transition_mlp

namespace bioir::cutedsl::transition_mlp_w_norm
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::transition_mlp_w_norm

namespace bioir::cutedsl::attn_epilogue
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::attn_epilogue

namespace bioir::cutedsl::trimul_kf_k1
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::trimul_kf_k1

namespace bioir::cutedsl::trimul_kf_k2
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::trimul_kf_k2

namespace bioir::cutedsl::trimul_kf_k3
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::trimul_kf_k3

namespace bioir::cutedsl::window_attention
{

void bind(nb::module_& module);

} // namespace bioir::cutedsl::window_attention

#if defined(BIOIR_WITH_CLAUDE_KIT)
namespace bioir::claude_kit_triangle_attention_sm90_d32
{

void bind(nb::module_& module);

} // namespace bioir::claude_kit_triangle_attention_sm90_d32
#endif

#if defined(BIOIR_WITH_KF_PAIR_TRANSITION_SM90)
namespace bioir::kf_pair_transition_sm90
{

void bind(nb::module_& module);

} // namespace bioir::kf_pair_transition_sm90
#endif

namespace bioir::heuristic
{

void bind(nb::module_& module);

} // namespace bioir::heuristic

namespace
{

template <std::size_t N>
void bind_tensor_view(nb::module_& module, char const* name)
{
  using View = bioir::cutedsl::TensorView<N>;
  nb::class_<View>(module, name)
    .def(
      nb::init<std::uint64_t, std::array<std::int32_t, N>, std::array<std::int64_t, N - 1>, std::int32_t>(),
      "data"_a,
      "shape"_a,
      "strides"_a,
      "device"_a = bioir::cutedsl::kUnknownDevice)
    .def_rw("data", &View::data)
    .def_rw("shape", &View::shape)
    .def_rw("strides", &View::strides)
    .def_rw("device", &View::device);
}

} // namespace

NB_MODULE(_cutedsl_kernels, module)
{
  using namespace bioir::cutedsl;

  module.doc() = "CUDA Driver runtime for precompiled BioIR CuTeDSL kernels";
  // Python-side executable caches live until interpreter teardown.
  nb::set_leak_warnings(false);

  nb::class_<EmbeddedCubinImage>(module, "Cubin")
    .def_ro("target_sm", &EmbeddedCubinImage::target_sm)
    .def_ro("kernel_sm", &EmbeddedCubinImage::kernel_sm)
    .def_ro("dynamic_smem_bytes", &EmbeddedCubinImage::dynamic_smem_bytes)
    .def_ro("non_portable_cluster_size_allowed", &EmbeddedCubinImage::non_portable_cluster_size_allowed)
    .def_ro("launch_abi", &EmbeddedCubinImage::launch_abi)
    .def_prop_ro(
      "supported_sms",
      [](EmbeddedCubinImage const& image)
      {
        if (image.supported_sms == nullptr)
          return std::vector<std::int32_t>{};
        return std::vector<std::int32_t>(image.supported_sms, image.supported_sms + image.supported_sm_count);
      })
    .def_ro("variant_id", &EmbeddedCubinImage::variant_id)
    .def_ro("kernel_symbol", &EmbeddedCubinImage::kernel_symbol)
    .def_ro("size", &EmbeddedCubinImage::size);

  module.attr("UNKNOWN_DEVICE") = kUnknownDevice;

  bind_tensor_view<1>(module, "Tensor1View");
  bind_tensor_view<2>(module, "Tensor2View");
  bind_tensor_view<3>(module, "Tensor3View");
  bind_tensor_view<4>(module, "Tensor4View");
  bind_tensor_view<5>(module, "Tensor5View");
  nb::class_<FlatTensorView>(module, "FlatTensorView")
    .def(nb::init<std::uint64_t, std::int64_t, std::int32_t>(), "data"_a, "extent"_a, "device"_a = kUnknownDevice)
    .def_rw("data", &FlatTensorView::data)
    .def_rw("extent", &FlatTensorView::extent)
    .def_rw("device", &FlatTensorView::device);

  module.def(
    "preload",
    []()
    {
      nb::gil_scoped_release release;
      return preload_registered_kernels();
    },
    "Load every registered CUBIN compatible with the current CUDA device.");

  adaln_layernorm_sigmoid::bind(module);
  gated_sigmoid::bind(module);
  outer_product_mean::bind(module);
  triangle_attention::bind(module);
  pairwise_attention::bind(module);
  dual_gemm_x_x::bind(module);
  dual_gemm_x0_x1::bind(module);
  pair_weighted_averaging::bind(module);
  transition_mlp::bind(module);
  conditioned_transition_mlp::bind(module);
  transition_mlp_w_norm::bind(module);
  attn_epilogue::bind(module);
  trimul_kf_k1::bind(module);
  trimul_kf_k2::bind(module);
  trimul_kf_k3::bind(module);
  window_attention::bind(module);
#if defined(BIOIR_WITH_CLAUDE_KIT)
  bioir::claude_kit_triangle_attention_sm90_d32::bind(module);
#endif
#if defined(BIOIR_WITH_KF_PAIR_TRANSITION_SM90)
  bioir::kf_pair_transition_sm90::bind(module);
#endif
  bioir::heuristic::bind(module);
  (void) preload_registered_kernels_if_context_active();
}
