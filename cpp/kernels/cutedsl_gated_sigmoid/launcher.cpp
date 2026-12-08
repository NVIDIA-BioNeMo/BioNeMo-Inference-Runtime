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

#include "gated_sigmoid_registry.h"

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace bioir::cutedsl::gated_sigmoid
{
namespace
{

constexpr char kSM80LaunchAbi[] = "gated_sigmoid_sm80";
constexpr char kSM90LaunchAbi[] = "gated_sigmoid_sm90";
constexpr char kSM100LaunchAbi[] = "gated_sigmoid_sm100";
constexpr char kSM120LaunchAbi[] = "gated_sigmoid_sm120";

LaunchAbi launch_abi_of(EmbeddedCubinImage const& cubin)
{
  if (cubin.launch_abi != nullptr && cubin.kernel_sm == 80 && std::strcmp(cubin.launch_abi, kSM80LaunchAbi) == 0)
    return LaunchAbi::kSM80;
  if (cubin.launch_abi != nullptr && cubin.kernel_sm == 90 && std::strcmp(cubin.launch_abi, kSM90LaunchAbi) == 0)
    return LaunchAbi::kSM90;
  if (cubin.launch_abi != nullptr && cubin.kernel_sm == 100 && std::strcmp(cubin.launch_abi, kSM100LaunchAbi) == 0)
    return LaunchAbi::kSM100;
  if (cubin.launch_abi != nullptr && cubin.kernel_sm == 120 && std::strcmp(cubin.launch_abi, kSM120LaunchAbi) == 0)
    return LaunchAbi::kSM120;
  throw std::invalid_argument("gated-sigmoid CUBIN has an incompatible launch ABI");
}

void validate_launch(KernelConfig const& config, LaunchParams const& params)
{
  if (config.cubin.data == nullptr || config.cubin.size == 0)
    throw std::invalid_argument("embedded CUBIN image must not be empty");
  if (config.cubin.variant_id == nullptr || config.cubin.variant_id[0] == '\0')
    throw std::invalid_argument("embedded CUBIN variant_id must not be empty");
  if (config.cubin.kernel_symbol == nullptr || config.cubin.kernel_symbol[0] == '\0')
    throw std::invalid_argument("kernel_symbol must not be empty");
  if (launch_abi_of(config.cubin) != config.spec.launch_abi)
    throw std::invalid_argument("gated-sigmoid spec and CUBIN disagree on the launch ABI");
  if (!cubin_supports_sm(config.cubin, config.spec.target_sm))
    throw std::invalid_argument("gated-sigmoid CUBIN does not support its configured target SM");
  if (config.spec.num_threads <= 0)
    throw std::invalid_argument("gated-sigmoid spec has a non-positive thread count");
  if (config.spec.m_block_size <= 0 || config.spec.n_block_size <= 0)
    throw std::invalid_argument("gated-sigmoid spec has a non-positive tile");
  if (config.spec.raster_factor <= 0)
    throw std::invalid_argument("gated-sigmoid spec has a non-positive rasterization factor");

  validate_tensor(params.s, "s", 16);
  validate_tensor(params.weight, "weight", 16);
  validate_tensor(params.mha_out, "mha_out", 16);
  validate_tensor(params.output, "output", 16);
  if (config.has_bias)
    validate_tensor(params.bias, "bias", 16);
  if (config.has_residual)
    validate_tensor(params.residual, "residual", 16);
  if (config.has_mask)
    validate_tensor(params.mask, "mask", 2);

  std::int32_t const K = params.s.shape[1];
  std::int32_t const N = params.weight.shape[0];
  if (params.weight.shape[1] != K)
    throw std::invalid_argument("weight inner extent must match s's inner extent (K)");
  if (params.mha_out.shape[1] != N || params.output.shape[1] != N)
    throw std::invalid_argument("mha_out and output inner extents must equal weight.shape[0] (N)");
  if (params.output.shape[0] != params.mha_out.shape[0])
    throw std::invalid_argument("output and mha_out must have the same row count");
  if (config.has_bias && params.bias.shape[0] != N)
    throw std::invalid_argument("bias extent must equal N");
  if (config.has_residual && (params.residual.shape[0] != params.output.shape[0] || params.residual.shape[1] != N))
  {
    throw std::invalid_argument("residual must have output's shape");
  }
  if (config.has_mask && params.mask.shape[0] != params.output.shape[0])
    throw std::invalid_argument("mask needs one entry per output row");
  if (config.spec.launch_abi == LaunchAbi::kSM90)
  {
    if (K % config.spec.k_block_size != 0)
      throw std::invalid_argument("SM90 gated sigmoid needs K to be a multiple of k_block_size");
    if (N % 8 != 0)
      throw std::invalid_argument("SM90 gated sigmoid needs N to be a multiple of 8");
    if (params.chunk < 0)
      throw std::invalid_argument("chunk must not be negative");
  }

  if (config.spec.launch_abi == LaunchAbi::kSM100)
  {
    /* TMA needs 16-byte row strides on both tensor-mapped operands; their pointers are checked above, and a
     * Tensor2View is contiguous along K by construction: it carries only the row stride.
     */
    if ((params.s.strides[0] * 2) % 16 != 0 || (params.weight.strides[0] * 2) % 16 != 0)
      throw std::invalid_argument("SM100 TMA gated sigmoid needs 16-byte aligned row strides for s and weight");
  }

  if (config.spec.launch_abi == LaunchAbi::kSM120)
  {
    if (K % 8 != 0 || N % 8 != 0)
      throw std::invalid_argument("SM120 TMA gated sigmoid needs K and N to be multiples of 8");
    if (
      (params.s.strides[0] * 2) % 16 != 0 || (params.weight.strides[0] * 2) % 16 != 0
      || (params.mha_out.strides[0] * 2) % 16 != 0 || (params.output.strides[0] * 2) % 16 != 0
      || (config.has_residual && (params.residual.strides[0] * 2) % 16 != 0))
    {
      throw std::invalid_argument("SM120 TMA gated sigmoid needs 16-byte aligned row strides for all 2D operands");
    }
  }

  if (params.mult <= 0)
    throw std::invalid_argument("mult must be positive");
  if (params.inner <= 0)
    throw std::invalid_argument("inner must be positive");
  if (params.s.shape[0] % params.inner != 0)
    throw std::invalid_argument("s row count must be divisible by inner");
  /* The epilogue fans each gate tile out to `mult` output tiles, so the output
   * must have exactly that many times as many rows as the gate.
   */
  if (static_cast<std::int64_t>(params.s.shape[0]) * params.mult != params.mha_out.shape[0])
    throw std::invalid_argument("mha_out row count must equal s row count times mult");
}

void validate_operand_devices(KernelConfig const& config, LaunchParams const& params, std::int32_t device)
{
  auto const check = [device](std::int32_t operand_device, char const* name)
  {
    if (operand_device == kUnknownDevice)
    {
      throw std::invalid_argument(
        std::string(name) + " has no CUDA device: it is a host tensor, or its view was built without one");
    }
    if (operand_device != device)
    {
      throw std::invalid_argument(
        std::string(name) + " is on CUDA device " + std::to_string(operand_device) + " but the launch targets device "
        + std::to_string(device));
    }
  };

  check(params.s.device, "s");
  check(params.weight.device, "weight");
  check(params.mha_out.device, "mha_out");
  check(params.output.device, "output");
  if (config.has_bias)
    check(params.bias.device, "bias");
  if (config.has_residual)
    check(params.residual.device, "residual");
  if (config.has_mask)
    check(params.mask.device, "mask");
}

/* Reproduces the CuTeDSL host launcher's grid arithmetic exactly:
 *
 *   inner_tiles = ceil_div(inner, bM)
 *   batches     = s.rows / inner
 *   grid        = (batches * inner_tiles * raster, ceil_div(ceil_div(N, bN), raster), 1)
 */
cubin_launch_config_t
make_launch_config(KernelSpec const& spec, LaunchParams const& params, std::uint32_t smem_bytes, CUstream stream)
{
  std::uint64_t const inner_tiles
    = ceil_div(static_cast<std::uint64_t>(params.inner), static_cast<std::uint64_t>(spec.m_block_size));
  std::uint64_t const batches
    = static_cast<std::uint64_t>(params.s.shape[0]) / static_cast<std::uint64_t>(params.inner);
  std::uint64_t const grid_m = batches * inner_tiles;
  std::uint64_t const grid_n
    = ceil_div(static_cast<std::uint64_t>(params.output.shape[1]), static_cast<std::uint64_t>(spec.n_block_size));
  std::uint64_t const raster = static_cast<std::uint64_t>(spec.raster_factor);

  cubin_launch_config_t config = {0};
  config.grid_x = checked_u32(grid_m * raster, "gated-sigmoid grid.x");
  config.grid_y = checked_u32(ceil_div(grid_n, raster), "gated-sigmoid grid.y");
  config.grid_z = 1;
  config.block_x = static_cast<std::uint32_t>(spec.num_threads);
  config.block_y = 1;
  config.block_z = 1;
  config.dynamic_smem_bytes = smem_bytes;
  config.stream = stream;
  /* Cluster dimensions stay zero: this kernel launches through the plain
   * cuLaunchKernel path on every target SM, including sm_90a.
   */
  return config;
}

void launch_sm80(
  cubin_kernel_t loaded,
  KernelConfig const& config,
  LaunchParams const& params,
  CUcontext context,
  std::uint32_t smem_bytes)
{
  validate_operand_devices(config, params, cuda_device_for_context(context));

  abi::SM80Params device_params{};
  device_params.s = make_tensor2_s2_d1_descriptor(params.s);
  device_params.weight = make_tensor2_s2_d1_descriptor(params.weight);
  if (config.has_bias)
    device_params.bias = make_tensor1_descriptor(params.bias);
  device_params.mha_out = make_tensor2_s2_d1_descriptor(params.mha_out);
  if (config.has_residual)
    device_params.residual = make_tensor2_s2_d1_descriptor(params.residual);
  if (config.has_mask)
    device_params.mask = make_tensor1_descriptor(params.mask);
  device_params.output = make_tensor2_s2_d1_descriptor(params.output);
  device_params.rasterization_factor = config.spec.raster_factor;
  device_params.mult = params.mult;
  device_params.inner = params.inner;

  void* kernel_params[abi::kSM80MaxParameterCount];
  std::size_t const count = abi::pack_sm80_kernel_params(
    &device_params, kernel_params, config.has_bias, config.has_residual, config.has_mask);
  if (count != abi::sm80_parameter_count(config.has_bias, config.has_residual, config.has_mask))
    throw std::invalid_argument("gated-sigmoid packed an unexpected number of kernel parameters");

  cubin_launch_config_t const launch_config = make_launch_config(
    config.spec, params, smem_bytes, reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(params.stream)));

  check_cuda_driver(
    launch_cubin_kernel(loaded, &launch_config, kernel_params, nullptr), "launch_cubin_kernel(gated_sigmoid_sm80)");
}

/* Reproduces the CuTeDSL host launcher's grid arithmetic exactly:
 *
 *   grid = ceil_div(N, bN) * ceil_div(inner, 64) * ceil_div(mult, chunk) * (s.rows / inner)
 */
void launch_sm90(
  cubin_kernel_t loaded,
  KernelConfig const& config,
  LaunchParams const& params,
  CUcontext context,
  std::uint32_t smem_bytes)
{
  validate_operand_devices(config, params, cuda_device_for_context(context));
  KernelSpec const& spec = config.spec;
  std::int32_t const N = params.weight.shape[0];
  std::int32_t const chunk = params.chunk == 0 ? params.mult : params.chunk;

  abi::SM90Params device_params{};
  device_params.s = make_tensor2_s2_d1_descriptor(params.s);
  device_params.weight = make_tensor2_s2_d1_descriptor(params.weight);
  if (config.has_bias)
    device_params.bias = make_tensor1_descriptor(params.bias);
  device_params.mha_out = make_tensor2_s2_d1_descriptor(params.mha_out);
  if (config.has_residual)
    device_params.residual = make_tensor2_s2_d1_descriptor(params.residual);
  if (config.has_mask)
    device_params.mask = make_tensor1_descriptor(params.mask);
  device_params.output = make_tensor2_s2_d1_descriptor(params.output);
  device_params.mult = params.mult;
  device_params.inner = params.inner;
  device_params.chunk = chunk;
  device_params.n_it = static_cast<std::int32_t>(ceil_div(params.inner, spec.m_block_size));
  device_params.n_nt = static_cast<std::int32_t>(ceil_div(N, spec.n_block_size));
  device_params.n_chunks = static_cast<std::int32_t>(ceil_div(params.mult, chunk));
  device_params.N = N;
  device_params.k_blocks = params.s.shape[1] / spec.k_block_size;

  void* kernel_params[abi::kSM90MaxParameterCount];
  std::size_t const count = abi::pack_sm90_kernel_params(
    &device_params, kernel_params, config.has_bias, config.has_residual, config.has_mask);
  if (count != abi::sm90_parameter_count(config.has_bias, config.has_residual, config.has_mask))
    throw std::invalid_argument("gated-sigmoid packed an unexpected number of kernel parameters");

  std::uint64_t const outer = static_cast<std::uint64_t>(params.s.shape[0]) / static_cast<std::uint64_t>(params.inner);
  std::uint64_t const grid = static_cast<std::uint64_t>(device_params.n_nt)
    * static_cast<std::uint64_t>(device_params.n_it) * static_cast<std::uint64_t>(device_params.n_chunks) * outer;

  cubin_launch_config_t launch_config = {0};
  launch_config.grid_x = checked_u32(grid, "gated-sigmoid grid.x");
  launch_config.grid_y = 1;
  launch_config.grid_z = 1;
  launch_config.block_x = static_cast<std::uint32_t>(spec.num_threads);
  launch_config.block_y = 1;
  launch_config.block_z = 1;
  launch_config.dynamic_smem_bytes = smem_bytes;
  launch_config.stream = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(params.stream));

  check_cuda_driver(
    launch_cubin_kernel(loaded, &launch_config, kernel_params, nullptr), "launch_cubin_kernel(gated_sigmoid_sm90)");
}

void launch_sm100(
  cubin_kernel_t loaded,
  KernelConfig const& config,
  LaunchParams const& params,
  CUcontext context,
  std::uint32_t smem_bytes)
{
  validate_operand_devices(config, params, cuda_device_for_context(context));
  KernelSpec const& spec = config.spec;
  /* Each box is one swizzle atom of the K block and the tile's rows; the builder checks the recipe against the atoms
   * CuTeDSL lowers, so a change there fails the build, not a launch.
   */
  auto const& metadata = config.embedded_image->sm100;
  if (!metadata.enabled)
    throw std::invalid_argument("gated-sigmoid SM100 CUBIN has no tensor-map metadata");
  auto const dtype = tma_data_type(config.dtype == DType::kBFloat16);

  abi::SM100Params device_params{};
  encode_tma_descriptor(device_params.s_tma, metadata.s, dtype, make_tma_tensor2_source(params.s, false), "s");
  encode_tma_descriptor(
    device_params.weight_tma, metadata.weight, dtype, make_tma_tensor2_source(params.weight, false), "weight");
  finalize_sm100_tma_atom(device_params.s_tma);
  finalize_sm100_tma_atom(device_params.weight_tma);
  device_params.s_coord = make_tensor2_s2_coord(params.s);
  device_params.weight_coord = make_tensor2_s2_coord(params.weight);
  if (config.has_bias)
    device_params.bias = make_tensor1_descriptor(params.bias);
  device_params.mha_out = make_tensor2_s2_d1_descriptor(params.mha_out);
  if (config.has_residual)
    device_params.residual = make_tensor2_s2_d1_descriptor(params.residual);
  if (config.has_mask)
    device_params.mask = make_tensor1_descriptor(params.mask);
  device_params.output = make_tensor2_s2_d1_descriptor(params.output);
  device_params.mult = params.mult;
  device_params.inner = params.inner;

  void* kernel_params[abi::kSM100MaxParameterCount];
  std::size_t const count = abi::pack_sm100_kernel_params(
    &device_params, kernel_params, config.has_bias, config.has_residual, config.has_mask);
  if (count != abi::sm100_parameter_count(config.has_bias, config.has_residual, config.has_mask))
    throw std::invalid_argument("gated-sigmoid packed an unexpected number of kernel parameters");

  /* One persistent CTA per SM: tensor memory is per SM, so a second resident CTA could not allocate its own. The
   * kernel walks (batch, inner tile, N tile) work items with a grid-sized stride.
   */
  std::uint64_t const inner_tiles
    = ceil_div(static_cast<std::uint64_t>(params.inner), static_cast<std::uint64_t>(spec.m_block_size));
  std::uint64_t const batches
    = static_cast<std::uint64_t>(params.s.shape[0]) / static_cast<std::uint64_t>(params.inner);
  std::uint64_t const n_tiles
    = ceil_div(static_cast<std::uint64_t>(params.output.shape[1]), static_cast<std::uint64_t>(spec.n_block_size));
  std::uint64_t const work_items = batches * inner_tiles * n_tiles;
  std::uint64_t const sm_count = static_cast<std::uint64_t>(cuda_multiprocessor_count_for_context(context));
  std::uint64_t const grid = work_items < sm_count ? work_items : sm_count;

  cubin_launch_config_t launch_config = {0};
  launch_config.grid_x = checked_u32(grid, "gated-sigmoid grid.x");
  launch_config.grid_y = 1;
  launch_config.grid_z = 1;
  launch_config.block_x = static_cast<std::uint32_t>(spec.num_threads);
  launch_config.block_y = 1;
  launch_config.block_z = 1;
  launch_config.dynamic_smem_bytes = smem_bytes;
  launch_config.stream = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(params.stream));

  check_cuda_driver(
    launch_cubin_kernel(loaded, &launch_config, kernel_params, nullptr), "launch_cubin_kernel(gated_sigmoid_sm100)");
}

void launch_sm120(
  cubin_kernel_t loaded,
  KernelConfig const& config,
  LaunchParams const& params,
  CUcontext context,
  std::uint32_t smem_bytes)
{
  validate_operand_devices(config, params, cuda_device_for_context(context));
  KernelSpec const& spec = config.spec;
  auto const& metadata = config.embedded_image->sm100;
  if (!metadata.enabled)
    throw std::invalid_argument("gated-sigmoid SM120 CUBIN has no tensor-map metadata");
  auto const dtype = tma_data_type(config.dtype == DType::kBFloat16);

  std::int32_t const K = params.s.shape[1];
  std::int32_t const N = params.weight.shape[0];
  std::int32_t const inner = params.inner;
  std::int32_t const mult = params.mult;
  std::int32_t const outer = params.s.shape[0] / inner;
  std::int32_t const num_samples = outer * mult;

  auto const make_3d_source = [inner](Tensor2View const& view, std::int32_t cols, std::int32_t depth) -> TmaTensorSource
  {
    std::uint64_t const row_stride = static_cast<std::uint64_t>(view.strides[0]);
    return TmaTensorSource{
      view.data,
      {
        static_cast<std::uint64_t>(inner),
        static_cast<std::uint64_t>(cols),
        static_cast<std::uint64_t>(depth),
        0,
        0,
      },
      {
        row_stride,
        1,
        static_cast<std::uint64_t>(inner) * row_stride,
        0,
        0,
      },
    };
  };

  auto const encode
    = [&](CUtensorMap& descriptor, TmaDescriptorInfo const& info, TmaTensorSource const& source, char const* name)
  {
    encode_tma_descriptor(descriptor, info, dtype, source, name);
    finalize_sm100_tma_atom(descriptor);
  };

  abi::SM120Params device_params{};
  encode(device_params.s_tma, metadata.s, make_3d_source(params.s, K, outer), "s");
  device_params.s_coord = CoordTensorS3{{inner, K, outer}};
  encode(device_params.weight_tma, metadata.weight, make_tma_tensor2_source(params.weight, false), "weight");
  device_params.weight_coord = make_tensor2_s2_coord(params.weight);
  encode(device_params.mha_out_tma, metadata.output, make_3d_source(params.mha_out, N, num_samples), "mha_out");
  device_params.mha_out_coord = CoordTensorS3{{inner, N, num_samples}};
  if (config.has_residual)
  {
    encode(device_params.residual_tma, metadata.output, make_3d_source(params.residual, N, num_samples), "residual");
    device_params.residual_coord = CoordTensorS3{{inner, N, num_samples}};
  }
  encode(device_params.output_tma, metadata.output, make_3d_source(params.output, N, num_samples), "output");
  device_params.output_coord = CoordTensorS3{{inner, N, num_samples}};
  if (config.has_bias)
    device_params.bias = make_tensor1_descriptor(params.bias);
  if (config.has_mask)
    device_params.mask = make_tensor1_descriptor(params.mask);
  device_params.K = K;
  device_params.N = N;
  device_params.mult = mult;
  device_params.inner = inner;
  device_params.outer = outer;

  void* kernel_params[abi::kSM120MaxParameterCount];
  std::size_t const count = abi::pack_sm120_kernel_params(
    &device_params, kernel_params, config.has_bias, config.has_residual, config.has_mask);
  if (count != abi::sm120_parameter_count(config.has_bias, config.has_residual, config.has_mask))
    throw std::invalid_argument("gated-sigmoid SM120 packed an unexpected number of kernel parameters");

  std::uint64_t const inner_tiles
    = ceil_div(static_cast<std::uint64_t>(inner), static_cast<std::uint64_t>(spec.m_block_size));
  std::uint64_t const grid_m = static_cast<std::uint64_t>(outer) * inner_tiles;
  std::uint64_t const grid_n = ceil_div(static_cast<std::uint64_t>(N), static_cast<std::uint64_t>(spec.n_block_size));

  cubin_launch_config_t launch_config = {0};
  if (spec.raster_factor > 1)
  {
    launch_config.grid_x = checked_u32(grid_m * grid_n, "gated-sigmoid SM120 grid.x");
    launch_config.grid_y = 1;
  }
  else
  {
    launch_config.grid_x = checked_u32(grid_m, "gated-sigmoid SM120 grid.x");
    launch_config.grid_y = checked_u32(grid_n, "gated-sigmoid SM120 grid.y");
  }
  launch_config.grid_z = 1;
  launch_config.block_x = metadata.block_dims[0];
  launch_config.block_y = metadata.block_dims[1];
  launch_config.block_z = metadata.block_dims[2];
  launch_config.dynamic_smem_bytes = smem_bytes;
  launch_config.stream = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(params.stream));

  check_cuda_driver(
    launch_cubin_kernel(loaded, &launch_config, kernel_params, nullptr), "launch_cubin_kernel(gated_sigmoid_sm120)");
}

embedded::CubinImage const& find_embedded_cubin(
  std::int32_t target_sm,
  DType dtype,
  bool has_bias,
  bool has_residual,
  bool has_mask,
  std::int32_t m_block_size,
  std::int32_t n_block_size,
  std::int32_t k_block_size,
  std::int32_t num_stages,
  std::int32_t raster_factor,
  std::int32_t atom_layout_m,
  std::int32_t atom_layout_n,
  std::int32_t atom_layout_k,
  std::int32_t unroll)
{
  bool const is_bfloat16 = dtype == DType::kBFloat16;
  embedded::RegistryView const registry = embedded::registry();
  for (std::size_t index = 0; index < registry.count; ++index)
  {
    embedded::CubinImage const& image = registry.images[index];
    if (
      cubin_supports_sm(image.cubin, target_sm) && image.is_bfloat16 == is_bfloat16 && image.has_bias == has_bias
      && image.has_residual == has_residual && image.has_mask == has_mask && image.unroll == unroll
      && image.m_block_size == m_block_size && image.n_block_size == n_block_size && image.k_block_size == k_block_size
      && image.num_stages == num_stages && image.raster_factor == raster_factor
      && image.atom_layout_mnk[0] == atom_layout_m && image.atom_layout_mnk[1] == atom_layout_n
      && image.atom_layout_mnk[2] == atom_layout_k)
    {
      return image;
    }
  }

  throw std::invalid_argument(
    "No embedded gated-sigmoid CUBIN for SM" + std::to_string(target_sm) + ", bf16=" + std::to_string(is_bfloat16)
    + ", bias=" + std::to_string(has_bias) + ", residual=" + std::to_string(has_residual) + ", mask="
    + std::to_string(has_mask) + ", unroll=" + std::to_string(unroll) + ", tile=" + std::to_string(m_block_size) + "x"
    + std::to_string(n_block_size) + "x" + std::to_string(k_block_size) + ", stages=" + std::to_string(num_stages)
    + ", raster=" + std::to_string(raster_factor) + ", atom_layout=" + std::to_string(atom_layout_m) + "x"
    + std::to_string(atom_layout_n) + "x" + std::to_string(atom_layout_k));
}

std::size_t preload_kernels(CUcontext context, std::int32_t device_sm)
{
  return preload_registry_kernels(context, device_sm, embedded::registry());
}

CubinPreloadRegistration const kPreloader{
  "gated_sigmoid",
  &preload_kernels,
};

} // namespace

KernelConfig make_kernel_config(
  std::int32_t target_sm,
  DType dtype,
  bool has_bias,
  bool has_residual,
  bool has_mask,
  std::int32_t m_block_size,
  std::int32_t n_block_size,
  std::int32_t k_block_size,
  std::int32_t num_stages,
  std::int32_t raster_factor,
  std::int32_t atom_layout_m,
  std::int32_t atom_layout_n,
  std::int32_t atom_layout_k,
  std::int32_t unroll)
{
  embedded::CubinImage const& image = find_embedded_cubin(
    target_sm,
    dtype,
    has_bias,
    has_residual,
    has_mask,
    m_block_size,
    n_block_size,
    k_block_size,
    num_stages,
    raster_factor,
    atom_layout_m,
    atom_layout_n,
    atom_layout_k,
    unroll);
  KernelSpec const spec{
    target_sm,
    launch_abi_of(image.cubin),
    image.m_block_size,
    image.n_block_size,
    image.k_block_size,
    image.num_stages,
    image.raster_factor,
    {image.atom_layout_mnk[0], image.atom_layout_mnk[1], image.atom_layout_mnk[2]},
    image.num_threads,
    image.unroll,
  };
  return KernelConfig{
    spec,
    dtype,
    has_bias,
    has_residual,
    has_mask,
    image.cubin,
    &image,
  };
}

void launch(KernelConfig const& config, LaunchParams const& params)
{
  validate_launch(config, params);
  CUcontext const context = current_cuda_context();
  std::int32_t const device_sm = cuda_sm_for_context(context);
  if (device_sm != config.spec.target_sm || !cubin_supports_sm(config.cubin, device_sm))
  {
    throw std::invalid_argument(
      "gated-sigmoid config selects SM" + std::to_string(config.spec.target_sm) + " but current device is SM"
      + std::to_string(device_sm));
  }

  int const carveout
    = config.spec.launch_abi == LaunchAbi::kSM120 ? static_cast<int>(CU_SHAREDMEM_CARVEOUT_MAX_SHARED) : -1;
  cubin_kernel_t const loaded = load_embedded_kernel(context, config.cubin, true, carveout);
  if (config.spec.launch_abi == LaunchAbi::kSM90)
    launch_sm90(loaded, config, params, context, dynamic_smem_bytes(config));
  else if (config.spec.launch_abi == LaunchAbi::kSM100)
    launch_sm100(loaded, config, params, context, dynamic_smem_bytes(config));
  else if (config.spec.launch_abi == LaunchAbi::kSM120)
    launch_sm120(loaded, config, params, context, dynamic_smem_bytes(config));
  else
    launch_sm80(loaded, config, params, context, dynamic_smem_bytes(config));
}

} // namespace bioir::cutedsl::gated_sigmoid
