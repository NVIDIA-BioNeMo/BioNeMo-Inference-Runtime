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

#include "conditioned_transition_mlp_registry.h"

#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace bioir::cutedsl::conditioned_transition_mlp
{
namespace
{

constexpr char kSM100LaunchAbi[] = "conditioned_transition_mlp_sm100_v1";
constexpr char kSM120SingleLaunchAbi[] = "conditioned_transition_mlp_sm120_v1";
constexpr char kSM120Stage0LaunchAbi[] = "conditioned_transition_mlp_sm120_stage0_v1";
constexpr char kSM120Stage1LaunchAbi[] = "conditioned_transition_mlp_sm120_stage1_v1";
constexpr char kSM120Stage2LaunchAbi[] = "conditioned_transition_mlp_sm120_stage2_v1";

std::int32_t checked_i32(std::uint64_t value, char const* name)
{
  if (value == 0 || value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
    throw std::invalid_argument(std::string(name) + " does not fit a positive int32");
  return static_cast<std::int32_t>(value);
}

cute_tensor_s1_d0_t make_tensor2_s1_d0_descriptor(Tensor2View const& view)
{
  cute_tensor_s1_d0_t descriptor{};
  descriptor.data = static_cast<CUdeviceptr>(view.data);
  descriptor.dynamic_shapes[0] = view.shape[0];
  return descriptor;
}

abi::FastDivmod make_fast_divmod(std::uint64_t divisor_u64)
{
  if (divisor_u64 == 0 || divisor_u64 > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
    throw std::invalid_argument("conditioned transition MLP fast-divmod divisor must be a positive int32");
  std::uint32_t const value = static_cast<std::uint32_t>(divisor_u64);
  std::uint32_t log2 = 0;
  std::uint64_t power_of_two = 1;
  while (power_of_two < value)
  {
    power_of_two <<= 1;
    ++log2;
  }
  std::uint64_t const multiplier = ((power_of_two - value) << 32) / value + 1;
  if (multiplier > std::numeric_limits<std::uint32_t>::max())
    throw std::overflow_error("conditioned transition MLP fast-divmod multiplier overflow");
  std::uint8_t const shift_right_1 = static_cast<std::uint8_t>(std::min(log2, 1U));
  return abi::FastDivmod{
    static_cast<std::int32_t>(value),
    static_cast<std::uint32_t>(multiplier),
    shift_right_1,
    static_cast<std::uint8_t>(log2 - shift_right_1),
  };
}

void check_operand_device(std::int32_t operand_device, std::int32_t device, char const* name)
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
}

void validate_row_operand(
  Tensor2View const& view, std::int32_t rows, std::int32_t width, bool contiguous, char const* name)
{
  validate_tensor(view, name, 16);
  if (view.shape[0] != rows || view.shape[1] != width)
    throw std::invalid_argument(std::string(name) + " must be [rows, " + std::to_string(width) + "]");
  if (view.strides[0] < width || view.strides[0] % 8 != 0)
    throw std::invalid_argument(std::string(name) + " row stride must cover the width and keep 16-byte rows");
  if (contiguous && view.strides[0] != width)
    throw std::invalid_argument(std::string(name) + " must be contiguous");
}

void validate_cond_operand(Tensor2View const& cond, std::int32_t width, bool contiguous = false)
{
  validate_tensor(cond, "cond", 16);
  if (cond.shape[1] != 3 * width || cond.strides[0] < 3 * width || cond.strides[0] % 8 != 0)
    throw std::invalid_argument("cond must be [atoms, " + std::to_string(3 * width) + "] with 16-byte rows");
  if (contiguous && cond.strides[0] != 3 * width)
    throw std::invalid_argument("cond must be contiguous");
}

void validate_w1_operand(Tensor2View const& w1, std::int32_t width, std::int32_t hidden, bool is_three_way)
{
  std::int32_t const w1_rows = (is_three_way ? 3 : 2) * hidden;
  validate_tensor(w1, "w1", 16);
  if (w1.shape[0] != w1_rows || w1.shape[1] != width || w1.strides[0] != width)
  {
    throw std::invalid_argument(
      "w1 must be contiguous [" + std::to_string(w1_rows) + ", " + std::to_string(width) + "]");
  }
}

void validate_w2_operand(Tensor2View const& w2, std::int32_t width, std::int32_t hidden)
{
  validate_tensor(w2, "w2", 16);
  if (w2.shape[0] != width || w2.shape[1] != hidden || w2.strides[0] != hidden)
  {
    throw std::invalid_argument(
      "w2 must be contiguous [" + std::to_string(width) + ", " + std::to_string(hidden) + "]");
  }
}

void validate_common_cubin(KernelConfig const& config)
{
  if (config.cubin.data == nullptr || config.cubin.size == 0)
    throw std::invalid_argument("embedded CUBIN image must not be empty");
  if (config.cubin.variant_id == nullptr || config.cubin.variant_id[0] == '\0')
    throw std::invalid_argument("embedded CUBIN variant_id must not be empty");
  if (config.cubin.kernel_symbol == nullptr || config.cubin.kernel_symbol[0] == '\0')
    throw std::invalid_argument("kernel_symbol must not be empty");
  if (config.embedded_image == nullptr || !config.embedded_image->sm100.enabled)
    throw std::invalid_argument("conditioned transition MLP CUBIN has no Blackwell launch metadata");
  if (!cubin_supports_sm(config.cubin, config.spec.target_sm))
    throw std::invalid_argument(
      "embedded CUBIN does not support configured device SM" + std::to_string(config.spec.target_sm));
}

void validate_sm100_launch(KernelConfig const& config, LaunchParams const& params)
{
  KernelSpec const& spec = config.spec;
  if (
    config.cubin.kernel_sm != 100 || (spec.target_sm != 100 && spec.target_sm != 103 && spec.target_sm != 107)
    || config.cubin.launch_abi == nullptr || std::strcmp(config.cubin.launch_abi, kSM100LaunchAbi) != 0)
  {
    throw std::invalid_argument("conditioned transition MLP CUBIN has an incompatible launch ABI");
  }
  if (
    spec.width <= 0 || spec.hidden <= 0 || spec.tile_m == 0 || spec.num_threads == 0
    || (spec.samples != 0) != (spec.tile_atoms != 0))
    throw std::invalid_argument("conditioned transition MLP CUBIN has invalid launch geometry");

  std::int32_t const rows = params.x.shape[0];
  std::int32_t const atoms = params.cond.shape[0];
  if (rows <= 0 || atoms <= 0 || rows % atoms != 0)
    throw std::invalid_argument("x needs a positive whole number of rows per cond row");
  if (spec.samples != 0 && std::int64_t{atoms} * spec.samples != rows)
    throw std::invalid_argument("a sample-major image needs rows == samples * atoms");
  bool const sample_major = spec.samples != 0;
  validate_row_operand(params.x, rows, spec.width, sample_major, "x");
  validate_row_operand(params.output, rows, spec.width, sample_major, "output");
  validate_cond_operand(params.cond, spec.width);
  validate_w1_operand(params.w1, spec.width, spec.hidden, spec.is_three_way);
  validate_w2_operand(params.w2, spec.width, spec.hidden);
}

void validate_sm120_launch(KernelConfig const& config, LaunchParams const& params)
{
  KernelSpec const& spec = config.spec;
  auto const& metadata = config.embedded_image->sm100;
  char const* expected_abi = spec.stage == 0 ? kSM120SingleLaunchAbi
    : spec.stage == 1                        ? kSM120Stage0LaunchAbi
    : spec.stage == 2                        ? kSM120Stage1LaunchAbi
    : spec.stage == 3                        ? kSM120Stage2LaunchAbi
                                             : nullptr;
  if (
    config.cubin.kernel_sm != 120 || spec.target_sm != 120 || expected_abi == nullptr
    || config.cubin.launch_abi == nullptr || std::strcmp(config.cubin.launch_abi, expected_abi) != 0)
  {
    throw std::invalid_argument("conditioned transition MLP SM120 CUBIN has an incompatible launch ABI");
  }
  if (
    spec.width <= 0 || spec.hidden <= 0 || spec.tile_m == 0 || spec.num_threads == 0 || spec.blocks_per_sm == 0
    || metadata.cluster_dims[0] != 1 || metadata.cluster_dims[1] != 1 || metadata.cluster_dims[2] != 1)
  {
    throw std::invalid_argument("conditioned transition MLP SM120 CUBIN has invalid launch geometry");
  }

  std::int32_t const rows = params.x.shape[0];
  if (rows <= 0)
    throw std::invalid_argument("x needs a positive row count");

  if (spec.stage == 0)
  {
    std::int32_t const atoms = params.cond.shape[0];
    if (atoms <= 0 || rows % atoms != 0)
      throw std::invalid_argument("x needs a positive whole number of rows per cond row");
    validate_row_operand(params.x, rows, spec.width, true, "x");
    validate_row_operand(params.output, rows, spec.width, true, "output");
    validate_cond_operand(params.cond, spec.width, true);
    validate_w1_operand(params.w1, spec.width, spec.hidden, spec.is_three_way);
    validate_w2_operand(params.w2, spec.width, spec.hidden);
  }
  else if (spec.stage == 1)
  {
    std::int32_t const atoms = params.cond.shape[0];
    if (atoms <= 0 || rows % atoms != 0)
      throw std::invalid_argument("a needs a positive whole number of rows per cond row");
    validate_row_operand(params.x, rows, spec.width, true, "a");
    validate_row_operand(params.output, rows, spec.width, true, "u");
    validate_cond_operand(params.cond, spec.width, true);
  }
  else if (spec.stage == 2)
  {
    if (
      spec.tile_n == 0 || spec.tile_k == 0 || spec.hidden % static_cast<std::int32_t>(spec.tile_n) != 0
      || spec.width % static_cast<std::int32_t>(spec.tile_k) != 0)
      throw std::invalid_argument("conditioned transition MLP SM120 Stage 1 has invalid tile dimensions");
    validate_row_operand(params.x, rows, spec.width, true, "u");
    validate_row_operand(params.output, rows, spec.hidden, true, "h");
    validate_w1_operand(params.w1, spec.width, spec.hidden, spec.is_three_way);
  }
  else if (spec.stage == 3)
  {
    if (
      spec.tile_n == 0 || spec.tile_k == 0 || spec.width % static_cast<std::int32_t>(spec.tile_n) != 0
      || spec.hidden % static_cast<std::int32_t>(spec.tile_k) != 0)
      throw std::invalid_argument("conditioned transition MLP SM120 Stage 2 has invalid tile dimensions");
    std::int32_t const atoms = params.cond.shape[0];
    if (atoms <= 0 || rows % atoms != 0)
      throw std::invalid_argument("h needs a positive whole number of rows per cond row");
    validate_row_operand(params.x, rows, spec.hidden, true, "h");
    validate_row_operand(params.residual, rows, spec.width, true, "residual");
    validate_row_operand(params.output, rows, spec.width, true, "output");
    validate_cond_operand(params.cond, spec.width, true);
    validate_w2_operand(params.w2, spec.width, spec.hidden);
  }
}

TmaTensorSource sample_major_source(Tensor2View const& view, std::int32_t atoms, std::uint32_t samples)
{
  auto const width = static_cast<std::uint64_t>(view.shape[1]);
  auto const atom_count = static_cast<std::uint64_t>(atoms);
  return TmaTensorSource{view.data, {atom_count, width, samples, 0}, {width, 1, atom_count * width, 0}};
}

void launch_sm100(
  cubin_kernel_t loaded,
  KernelConfig const& config,
  LaunchParams const& params,
  CUcontext context,
  std::uint32_t smem_bytes)
{
  std::int32_t const device = cuda_device_for_context(context);
  check_operand_device(params.x.device, device, "x");
  check_operand_device(params.w1.device, device, "w1");
  check_operand_device(params.w2.device, device, "w2");
  check_operand_device(params.cond.device, device, "cond");
  check_operand_device(params.output.device, device, "output");

  auto const& metadata = config.embedded_image->sm100;
  if (metadata.cluster_dims[0] != 2 || metadata.cluster_dims[1] != 1 || metadata.cluster_dims[2] != 1)
    throw std::invalid_argument("conditioned transition MLP SM100 requires a two-CTA cluster");

  KernelSpec const& spec = config.spec;
  std::int32_t const atoms = params.cond.shape[0];
  abi::SM100Params device_params{};
  auto const width = static_cast<std::uint64_t>(spec.width);
  auto const hidden = static_cast<std::uint64_t>(spec.hidden);
  std::uint64_t const block_rows = spec.is_three_way ? 32 : 64;
  std::uint64_t const blocks = spec.is_three_way ? 3 : 2;
  TmaTensorSource const w1_source{
    params.w1.data, {block_rows, blocks, hidden / block_rows, width}, {width, hidden * width, block_rows * width, 1}};
  bool const sample_major = spec.samples != 0;
  TmaTensorSource const x_source
    = sample_major ? sample_major_source(params.x, atoms, spec.samples) : make_tma_tensor2_source(params.x, false);
  TmaTensorSource const output_source = sample_major ? sample_major_source(params.output, atoms, spec.samples)
                                                     : make_tma_tensor2_source(params.output, false);
  auto const dtype = tma_data_type(true);
  encode_tma_descriptor(device_params.x_tma, metadata.x, dtype, x_source, "x");
  encode_tma_descriptor(device_params.w1_tma, metadata.w1, dtype, w1_source, "w1");
  encode_tma_descriptor(device_params.w2_tma, metadata.w2, dtype, make_tma_tensor2_source(params.w2, false), "w2");
  encode_tma_descriptor(device_params.output_tma, metadata.output, dtype, output_source, "output");
  finalize_sm100_tma_atom(device_params.x_tma);
  finalize_sm100_tma_atom(device_params.w1_tma);
  finalize_sm100_tma_atom(device_params.w2_tma);
  finalize_sm100_tma_atom(device_params.output_tma);
  std::int32_t const tiled_extent = sample_major ? atoms : params.x.shape[0];
  device_params.x_coord = CoordTensorS1{{tiled_extent}};
  device_params.output_coord = CoordTensorS1{{tiled_extent}};
  device_params.residual = make_tensor2_s1_d1_descriptor(params.x);
  device_params.output = make_tensor2_s1_d1_descriptor(params.output);
  device_params.cond = make_tensor2_s1_d1_descriptor(params.cond);
  void* kernel_params[abi::kSM100ParameterCount]{};
  abi::pack_sm100_kernel_params(&device_params, kernel_params);

  auto const pair_tiles = sample_major ? ceil_div(static_cast<std::uint64_t>(atoms), spec.tile_atoms)
                                       : ceil_div(static_cast<std::uint64_t>(params.x.shape[0]), spec.tile_m);
  auto const sm_count = cuda_multiprocessor_count_for_context(context);
  auto const clusters = std::min(pair_tiles, static_cast<std::uint64_t>(std::max(1, sm_count / 2)));
  if (spec.cond_stage && pair_tiles > clusters)
    throw std::invalid_argument("a staged conditioned transition image takes at most one tile per CTA pair");
  cubin_launch_config_t launch_config{};
  launch_config.grid_x = checked_u32(2 * clusters, "conditioned transition MLP SM100 grid.x");
  launch_config.grid_y = launch_config.grid_z = 1;
  launch_config.block_x = metadata.block_dims[0];
  launch_config.block_y = metadata.block_dims[1];
  launch_config.block_z = metadata.block_dims[2];
  launch_config.cluster_x = metadata.cluster_dims[0];
  launch_config.cluster_y = metadata.cluster_dims[1];
  launch_config.cluster_z = metadata.cluster_dims[2];
  launch_config.cluster_scheduling_policy = metadata.cluster_scheduling_policy;
  launch_config.dynamic_smem_bytes = smem_bytes;
  launch_config.stream = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(params.stream));
  check_cuda_driver(
    launch_cubin_kernel(loaded, &launch_config, kernel_params, nullptr),
    "launch_cubin_kernel(conditioned_transition_mlp_sm100)");
}

void launch_sm120_single(
  cubin_kernel_t loaded,
  KernelConfig const& config,
  LaunchParams const& params,
  CUcontext context,
  std::uint32_t smem_bytes)
{
  std::int32_t const device = cuda_device_for_context(context);
  check_operand_device(params.x.device, device, "x");
  check_operand_device(params.w1.device, device, "w1");
  check_operand_device(params.w2.device, device, "w2");
  check_operand_device(params.cond.device, device, "cond");
  check_operand_device(params.output.device, device, "output");

  KernelSpec const& spec = config.spec;
  auto const& metadata = config.embedded_image->sm100;
  std::int32_t const rows = params.x.shape[0];
  std::int32_t const atoms = params.cond.shape[0];
  std::uint64_t const num_tiles = ceil_div(static_cast<std::uint64_t>(rows), spec.tile_m);
  std::int32_t const samples = rows / atoms;
  std::int32_t const samples_safe = std::max(samples, 1);
  std::int32_t const atom_tiles = atoms / static_cast<std::int32_t>(spec.tile_m);
  std::int32_t const is_sample_aligned
    = (samples > 1 && rows == samples * atoms && atoms == atom_tiles * static_cast<std::int32_t>(spec.tile_m)) ? 1 : 0;

  abi::SM120SingleParams device_params{};
  auto const dtype = tma_data_type(true);
  encode_tma_descriptor(device_params.x_tma, metadata.x, dtype, make_tma_tensor2_source(params.x, false), "x");
  encode_tma_descriptor(device_params.w1_tma, metadata.w1, dtype, make_tma_tensor2_source(params.w1, false), "w1");
  encode_tma_descriptor(device_params.w2_tma, metadata.w2, dtype, make_tma_tensor2_source(params.w2, false), "w2");
  encode_tma_descriptor(
    device_params.output_tma, metadata.output, dtype, make_tma_tensor2_source(params.output, false), "output");
  finalize_sm100_tma_atom(device_params.x_tma);
  finalize_sm100_tma_atom(device_params.w1_tma);
  finalize_sm100_tma_atom(device_params.w2_tma);
  finalize_sm100_tma_atom(device_params.output_tma);
  device_params.x_coord = CoordTensorS1{{rows}};
  device_params.output_coord = CoordTensorS1{{rows}};
  device_params.cond = make_tensor2_s1_d0_descriptor(params.cond);
  device_params.rows = rows;
  device_params.atoms = atoms;
  device_params.num_tiles = checked_i32(num_tiles, "conditioned transition MLP SM120 num_tiles");
  device_params.atom_tiles = atom_tiles;
  device_params.is_sample_aligned = is_sample_aligned;
  device_params.fdm_atoms = make_fast_divmod(static_cast<std::uint64_t>(atoms));
  device_params.fdm_samples = make_fast_divmod(static_cast<std::uint64_t>(samples_safe));

  void* kernel_params[abi::kSM120SingleParameterCount]{};
  abi::pack_sm120_single_kernel_params(&device_params, kernel_params);

  auto const sm_count = static_cast<std::uint64_t>(std::max(1, cuda_multiprocessor_count_for_context(context)));
  std::uint64_t const grid_x = spec.is_persistent ? std::min(num_tiles, sm_count * spec.blocks_per_sm) : num_tiles;

  cubin_launch_config_t launch_config{};
  launch_config.grid_x = checked_u32(grid_x, "conditioned transition MLP SM120 grid.x");
  launch_config.grid_y = launch_config.grid_z = 1;
  launch_config.block_x = metadata.block_dims[0];
  launch_config.block_y = metadata.block_dims[1];
  launch_config.block_z = metadata.block_dims[2];
  launch_config.cluster_x = launch_config.cluster_y = launch_config.cluster_z = 1;
  launch_config.cluster_scheduling_policy = metadata.cluster_scheduling_policy;
  launch_config.dynamic_smem_bytes = smem_bytes;
  launch_config.programmatic_stream_serialization = 0;
  launch_config.stream = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(params.stream));
  check_cuda_driver(
    launch_cubin_kernel(loaded, &launch_config, kernel_params, nullptr),
    "launch_cubin_kernel(conditioned_transition_mlp_sm120)");
}

void launch_sm120_stage0(
  cubin_kernel_t loaded,
  KernelConfig const& config,
  LaunchParams const& params,
  CUcontext context,
  std::uint32_t smem_bytes)
{
  std::int32_t const device = cuda_device_for_context(context);
  check_operand_device(params.x.device, device, "a");
  check_operand_device(params.cond.device, device, "cond");
  check_operand_device(params.output.device, device, "u");

  KernelSpec const& spec = config.spec;
  auto const& metadata = config.embedded_image->sm100;
  std::int32_t const rows = params.x.shape[0];
  std::int32_t const atoms = params.cond.shape[0];

  abi::SM120Stage0Params device_params{};
  device_params.a = make_tensor2_s1_d0_descriptor(params.x);
  device_params.cond = make_tensor2_s1_d0_descriptor(params.cond);
  device_params.u = make_tensor2_s1_d0_descriptor(params.output);
  device_params.rows = rows;
  device_params.atoms = atoms;
  device_params.fdm_atoms = make_fast_divmod(static_cast<std::uint64_t>(atoms));

  void* kernel_params[abi::kSM120Stage0ParameterCount]{};
  abi::pack_sm120_stage0_kernel_params(&device_params, kernel_params);

  std::uint64_t const total_ctas = spec.tile_atoms > 0
    ? ceil_div(static_cast<std::uint64_t>(std::min(rows, atoms)), spec.tile_atoms)
    : ceil_div(static_cast<std::uint64_t>(rows), spec.tile_m);
  auto const sm_count = static_cast<std::uint64_t>(std::max(1, cuda_multiprocessor_count_for_context(context)));
  std::uint64_t const grid_x = spec.is_persistent ? std::min(total_ctas, sm_count * spec.blocks_per_sm) : total_ctas;

  cubin_launch_config_t launch_config{};
  launch_config.grid_x = checked_u32(grid_x, "conditioned transition MLP SM120 stage0 grid.x");
  launch_config.grid_y = launch_config.grid_z = 1;
  launch_config.block_x = metadata.block_dims[0];
  launch_config.block_y = metadata.block_dims[1];
  launch_config.block_z = metadata.block_dims[2];
  launch_config.cluster_x = launch_config.cluster_y = launch_config.cluster_z = 1;
  launch_config.cluster_scheduling_policy = metadata.cluster_scheduling_policy;
  launch_config.dynamic_smem_bytes = smem_bytes;
  launch_config.programmatic_stream_serialization = 0;
  launch_config.stream = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(params.stream));
  check_cuda_driver(
    launch_cubin_kernel(loaded, &launch_config, kernel_params, nullptr),
    "launch_cubin_kernel(conditioned_transition_mlp_sm120_stage0)");
}

void launch_sm120_stage1(
  cubin_kernel_t loaded,
  KernelConfig const& config,
  LaunchParams const& params,
  CUcontext context,
  std::uint32_t smem_bytes)
{
  std::int32_t const device = cuda_device_for_context(context);
  check_operand_device(params.x.device, device, "u");
  check_operand_device(params.w1.device, device, "w1");
  check_operand_device(params.output.device, device, "h");

  KernelSpec const& spec = config.spec;
  auto const& metadata = config.embedded_image->sm100;
  std::int32_t const rows = params.x.shape[0];
  std::uint64_t const tiles_m = ceil_div(static_cast<std::uint64_t>(rows), spec.tile_m);
  std::uint64_t const tiles_n = static_cast<std::uint64_t>(spec.hidden) / spec.tile_n;
  std::uint64_t const k_blocks = static_cast<std::uint64_t>(spec.width) / spec.tile_k;
  std::uint64_t const total_tiles = tiles_m * tiles_n;

  abi::SM120Stage1Params device_params{};
  auto const dtype = tma_data_type(true);
  encode_tma_descriptor(device_params.u_tma, metadata.x, dtype, make_tma_tensor2_source(params.x, false), "u");
  encode_tma_descriptor(device_params.w1_tma, metadata.w1, dtype, make_tma_tensor2_source(params.w1, false), "w1");
  encode_tma_descriptor(
    device_params.h_tma, metadata.output, dtype, make_tma_tensor2_source(params.output, false), "h");
  finalize_sm100_tma_atom(device_params.u_tma);
  finalize_sm100_tma_atom(device_params.w1_tma);
  finalize_sm100_tma_atom(device_params.h_tma);
  device_params.u_coord = CoordTensorS1{{rows}};
  device_params.h_coord = CoordTensorS1{{rows}};
  device_params.tiles_m = checked_i32(tiles_m, "conditioned transition MLP SM120 stage1 tiles_m");
  device_params.tiles_n = checked_i32(tiles_n, "conditioned transition MLP SM120 stage1 tiles_n");
  device_params.k_blocks = checked_i32(k_blocks, "conditioned transition MLP SM120 stage1 k_blocks");
  device_params.total_tiles = checked_i32(total_tiles, "conditioned transition MLP SM120 stage1 total_tiles");
  device_params.fdm_m = make_fast_divmod(tiles_m);

  void* kernel_params[abi::kSM120Stage1ParameterCount]{};
  abi::pack_sm120_stage1_kernel_params(&device_params, kernel_params);

  auto const sm_count = static_cast<std::uint64_t>(std::max(1, cuda_multiprocessor_count_for_context(context)));
  std::uint64_t const grid_x = spec.is_persistent ? std::min(total_tiles, sm_count * spec.blocks_per_sm) : total_tiles;

  cubin_launch_config_t launch_config{};
  launch_config.grid_x = checked_u32(grid_x, "conditioned transition MLP SM120 stage1 grid.x");
  launch_config.grid_y = launch_config.grid_z = 1;
  launch_config.block_x = metadata.block_dims[0];
  launch_config.block_y = metadata.block_dims[1];
  launch_config.block_z = metadata.block_dims[2];
  launch_config.cluster_x = launch_config.cluster_y = launch_config.cluster_z = 1;
  launch_config.cluster_scheduling_policy = metadata.cluster_scheduling_policy;
  launch_config.dynamic_smem_bytes = smem_bytes;
  launch_config.programmatic_stream_serialization = 0;
  launch_config.stream = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(params.stream));
  check_cuda_driver(
    launch_cubin_kernel(loaded, &launch_config, kernel_params, nullptr),
    "launch_cubin_kernel(conditioned_transition_mlp_sm120_stage1)");
}

void launch_sm120_stage2(
  cubin_kernel_t loaded,
  KernelConfig const& config,
  LaunchParams const& params,
  CUcontext context,
  std::uint32_t smem_bytes)
{
  std::int32_t const device = cuda_device_for_context(context);
  check_operand_device(params.x.device, device, "h");
  check_operand_device(params.w2.device, device, "w2");
  check_operand_device(params.residual.device, device, "residual");
  check_operand_device(params.cond.device, device, "cond");
  check_operand_device(params.output.device, device, "output");

  KernelSpec const& spec = config.spec;
  auto const& metadata = config.embedded_image->sm100;
  std::int32_t const rows = params.x.shape[0];
  std::int32_t const atoms = params.cond.shape[0];
  std::uint64_t const tiles_m = ceil_div(static_cast<std::uint64_t>(rows), spec.tile_m);
  std::uint64_t const tiles_n = static_cast<std::uint64_t>(spec.width) / spec.tile_n;
  std::uint64_t const k_blocks = static_cast<std::uint64_t>(spec.hidden) / spec.tile_k;
  std::uint64_t const total_tiles = tiles_m * tiles_n;

  abi::SM120Stage2Params device_params{};
  auto const dtype = tma_data_type(true);
  encode_tma_descriptor(device_params.h_tma, metadata.x, dtype, make_tma_tensor2_source(params.x, false), "h");
  encode_tma_descriptor(device_params.w2_tma, metadata.w2, dtype, make_tma_tensor2_source(params.w2, false), "w2");
  encode_tma_descriptor(
    device_params.output_tma, metadata.output, dtype, make_tma_tensor2_source(params.output, false), "output");
  finalize_sm100_tma_atom(device_params.h_tma);
  finalize_sm100_tma_atom(device_params.w2_tma);
  finalize_sm100_tma_atom(device_params.output_tma);
  device_params.h_coord = CoordTensorS1{{rows}};
  device_params.output_coord = CoordTensorS1{{rows}};
  device_params.residual = make_tensor2_s1_d0_descriptor(params.residual);
  device_params.cond = make_tensor2_s1_d0_descriptor(params.cond);
  device_params.rows = rows;
  device_params.tiles_m = checked_i32(tiles_m, "conditioned transition MLP SM120 stage2 tiles_m");
  device_params.tiles_n = checked_i32(tiles_n, "conditioned transition MLP SM120 stage2 tiles_n");
  device_params.k_blocks = checked_i32(k_blocks, "conditioned transition MLP SM120 stage2 k_blocks");
  device_params.total_tiles = checked_i32(total_tiles, "conditioned transition MLP SM120 stage2 total_tiles");
  device_params.fdm_m = make_fast_divmod(tiles_m);
  device_params.fdm_atoms = make_fast_divmod(static_cast<std::uint64_t>(atoms));

  void* kernel_params[abi::kSM120Stage2ParameterCount]{};
  abi::pack_sm120_stage2_kernel_params(&device_params, kernel_params);

  auto const sm_count = static_cast<std::uint64_t>(std::max(1, cuda_multiprocessor_count_for_context(context)));
  std::uint64_t const grid_x = spec.is_persistent ? std::min(total_tiles, sm_count * spec.blocks_per_sm) : total_tiles;

  cubin_launch_config_t launch_config{};
  launch_config.grid_x = checked_u32(grid_x, "conditioned transition MLP SM120 stage2 grid.x");
  launch_config.grid_y = launch_config.grid_z = 1;
  launch_config.block_x = metadata.block_dims[0];
  launch_config.block_y = metadata.block_dims[1];
  launch_config.block_z = metadata.block_dims[2];
  launch_config.cluster_x = launch_config.cluster_y = launch_config.cluster_z = 1;
  launch_config.cluster_scheduling_policy = metadata.cluster_scheduling_policy;
  launch_config.dynamic_smem_bytes = smem_bytes;
  launch_config.programmatic_stream_serialization = 0;
  launch_config.stream = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(params.stream));
  check_cuda_driver(
    launch_cubin_kernel(loaded, &launch_config, kernel_params, nullptr),
    "launch_cubin_kernel(conditioned_transition_mlp_sm120_stage2)");
}

KernelSpec make_kernel_spec(embedded::CubinImage const& image)
{
  return KernelSpec{
    image.cubin.target_sm,
    image.cubin.kernel_sm,
    image.width,
    image.hidden,
    image.is_three_way,
    image.cond_stage,
    image.samples,
    image.tile_m,
    image.tile_atoms,
    image.num_threads,
    image.stage,
    image.variant,
    image.tile_n,
    image.tile_k,
    image.blocks_per_sm,
    image.is_persistent,
  };
}

embedded::CubinImage const& find_embedded_cubin(
  std::int32_t target_sm,
  DType dtype,
  std::int32_t width,
  std::int32_t hidden,
  bool is_three_way,
  bool cond_stage,
  std::int32_t samples,
  std::uint32_t stage,
  std::uint32_t variant)
{
  bool const is_bfloat16 = dtype == DType::kBFloat16;
  embedded::RegistryView const registry = embedded::registry();
  for (std::size_t index = 0; index < registry.count; ++index)
  {
    embedded::CubinImage const& image = registry.images[index];
    if (
      cubin_supports_sm(image.cubin, target_sm) && image.is_bfloat16 == is_bfloat16 && image.width == width
      && image.is_three_way == is_three_way && image.hidden == hidden && image.cond_stage == cond_stage
      && static_cast<std::int64_t>(image.samples) == samples && image.stage == stage && image.variant == variant)
      return image;
  }
  throw std::out_of_range(
    "No embedded conditioned transition MLP CUBIN for SM" + std::to_string(target_sm) + ", width="
    + std::to_string(width) + ", hidden=" + std::to_string(hidden) + ", three_way=" + (is_three_way ? "true" : "false")
    + ", cond_stage=" + (cond_stage ? "true" : "false") + ", samples=" + std::to_string(samples)
    + ", stage=" + std::to_string(stage) + ", variant=" + std::to_string(variant));
}

std::size_t preload_kernels(CUcontext context, std::int32_t device_sm)
{
  return preload_registry_kernels(context, device_sm, embedded::registry());
}

CubinPreloadRegistration const kPreloader{
  "conditioned_transition_mlp",
  &preload_kernels,
};

} // namespace

std::vector<KernelSpec> kernel_specs()
{
  return map_registry(embedded::registry(), make_kernel_spec);
}

KernelConfig make_kernel_config(
  std::int32_t target_sm,
  DType dtype,
  std::int32_t width,
  std::int32_t hidden,
  bool is_three_way,
  bool cond_stage,
  std::int32_t samples,
  std::uint32_t stage,
  std::uint32_t variant)
{
  embedded::CubinImage const& image
    = find_embedded_cubin(target_sm, dtype, width, hidden, is_three_way, cond_stage, samples, stage, variant);
  return KernelConfig{make_kernel_spec(image), dtype, image.cubin, &image};
}

void launch(KernelConfig const& config, LaunchParams const& params)
{
  validate_common_cubin(config);
  if (config.cubin.kernel_sm == 100)
    validate_sm100_launch(config, params);
  else if (config.cubin.kernel_sm == 120)
    validate_sm120_launch(config, params);
  else
    throw std::invalid_argument("conditioned transition MLP CUBIN has an unsupported kernel SM");

  CUcontext const context = current_cuda_context();
  std::int32_t const device_sm = cuda_sm_for_context(context);
  if (device_sm != config.spec.target_sm || !cubin_supports_sm(config.cubin, device_sm))
  {
    throw std::invalid_argument(
      "conditioned transition MLP config selects SM" + std::to_string(config.spec.target_sm)
      + " but current device is SM" + std::to_string(device_sm));
  }
  cubin_kernel_t const loaded = load_embedded_kernel(context, config.cubin);
  std::uint32_t const smem_bytes = dynamic_smem_bytes(config);
  if (config.cubin.kernel_sm == 100)
  {
    launch_sm100(loaded, config, params, context, smem_bytes);
    return;
  }
  if (config.spec.stage == 0)
    launch_sm120_single(loaded, config, params, context, smem_bytes);
  else if (config.spec.stage == 1)
    launch_sm120_stage0(loaded, config, params, context, smem_bytes);
  else if (config.spec.stage == 2)
    launch_sm120_stage1(loaded, config, params, context, smem_bytes);
  else if (config.spec.stage == 3)
    launch_sm120_stage2(loaded, config, params, context, smem_bytes);
  else
    throw std::invalid_argument("conditioned transition MLP SM120 stage out of range");
}

} // namespace bioir::cutedsl::conditioned_transition_mlp
