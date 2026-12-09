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

#include "dual_gemm_x_x_registry.h"

#include <cuda.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace bioir::cutedsl::dual_gemm_x_x
{
namespace
{

constexpr char kSM80LaunchAbi[] = "dual_gemm_x_x_sm80";
constexpr char kSM80DynamicMaskLaunchAbi[] = "dual_gemm_x_x_sm80_mask_ptr_v1";
constexpr char kSM90LaunchAbi[] = "dual_gemm_x_x_sm90";
constexpr char kSM90DynamicMaskLaunchAbi[] = "dual_gemm_x_x_sm90_mask_ptr_v1";
/* Ping-pong parameter order with tagged non-executable TMA atoms; a column-owning grid and cluster [1, y, 1]. */
constexpr char kSM90ResidentLaunchAbi[] = "dual_gemm_x_x_sm90_resident_mask_ptr_v1";
/* 2-SM UMMA on cluster [2, y, 1] with the CLC scheduler's tile counts. */
constexpr char kSM100LaunchAbi[] = "dual_gemm_x_x_sm100_mask_ptr_v1";
/* Resident weights on the static column-owning grid (2, ceil(N / 128), Z). */
constexpr char kSM100ResidentLaunchAbi[] = "dual_gemm_x_x_sm100_resident_mask_ptr_v1";
/* Native SM120 1-CTA TMA warp-MMA with FastDivmod divisors and a nullable mask pointer. */
constexpr char kSM120LaunchAbi[] = "dual_gemm_x_x_sm120_mask_ptr_v1";
constexpr std::int64_t kElementsPer16Bytes = 8;
constexpr std::uint32_t kSM100MmaPairCtas = 2;

bool uses_dynamic_mask(embedded::CubinImage const& image)
{
  /* Nullable-mask images are identified by ABI, not another registry flag. */
  return image.cubin.launch_abi != nullptr
    && (std::strcmp(image.cubin.launch_abi, kSM80DynamicMaskLaunchAbi) == 0
        || std::strcmp(image.cubin.launch_abi, kSM90DynamicMaskLaunchAbi) == 0
        || std::strcmp(image.cubin.launch_abi, kSM90ResidentLaunchAbi) == 0
        || std::strcmp(image.cubin.launch_abi, kSM100LaunchAbi) == 0
        || std::strcmp(image.cubin.launch_abi, kSM100ResidentLaunchAbi) == 0
        || std::strcmp(image.cubin.launch_abi, kSM120LaunchAbi) == 0);
}

bool uses_resident_grid(embedded::CubinImage const& image)
{
  return image.cubin.launch_abi != nullptr && std::strcmp(image.cubin.launch_abi, kSM90ResidentLaunchAbi) == 0;
}

bool uses_sm100_resident_grid(embedded::CubinImage const& image)
{
  return image.cubin.launch_abi != nullptr && std::strcmp(image.cubin.launch_abi, kSM100ResidentLaunchAbi) == 0;
}

bool uses_dynamic_mask(KernelConfig const& config)
{
  return config.embedded_image != nullptr && uses_dynamic_mask(*config.embedded_image);
}

struct EmbeddedSelection
{
  embedded::CubinImage const* image;
  embedded::RuntimeAlias const* alias;
};

bool mask_present(KernelConfig const& config, LaunchParams const& params)
{
  /* The resident epilogue reads actual_seqlen without a null check, so its launches always carry one. */
  if (config.embedded_image != nullptr && uses_resident_grid(*config.embedded_image))
    return true;
  return uses_dynamic_mask(config) ? params.actual_seqlen.data != 0 : config.runtime_mask;
}

bool dtype_is_bfloat16(DType dtype)
{
  switch (dtype)
  {
  case DType::kFloat16: return false;
  case DType::kBFloat16: return true;
  }
  throw std::invalid_argument("dual_gemm_x_x config has an unsupported dtype");
}

bool equal_c_strings(char const* lhs, char const* rhs)
{
  return lhs != nullptr && rhs != nullptr && std::strcmp(lhs, rhs) == 0;
}

std::uint64_t checked_multiply(std::uint64_t lhs, std::uint64_t rhs, char const* name)
{
  if (lhs != 0 && rhs > std::numeric_limits<std::uint64_t>::max() / lhs)
    throw std::overflow_error(std::string(name) + " overflow");
  return lhs * rhs;
}

cute_tensor_s1_d0_t make_static_weight_descriptor(Tensor2View const& view)
{
  cute_tensor_s1_d0_t descriptor{};
  descriptor.data = static_cast<CUdeviceptr>(view.data);
  descriptor.dynamic_shapes[0] = view.shape[0];
  return descriptor;
}

void validate_tma_metadata(
  TmaDescriptorInfo const& info, CUtensorMapDataType expected_dtype, bool is_column_major, char const* name)
{
  if (info.rank != 2)
    throw std::invalid_argument(std::string("native ") + name + " metadata must describe a rank-2 TMA map");
  if (info.data_type != expected_dtype)
    throw std::invalid_argument(std::string("native ") + name + " TMA metadata has the wrong dtype");

  std::uint32_t const expected_inner = is_column_major ? 0U : 1U;
  std::uint32_t const expected_outer = is_column_major ? 1U : 0U;
  if (info.global_dim_order[0] != expected_inner || info.global_dim_order[1] != expected_outer)
  {
    throw std::invalid_argument(std::string("native ") + name + " TMA metadata has an incompatible dimension order");
  }
  for (std::size_t index = 0; index < 2; ++index)
  {
    if (info.box_dims[index] == 0 || info.element_strides[index] != 1)
      throw std::invalid_argument(std::string("native ") + name + " TMA metadata has invalid traversal geometry");
  }
}

void validate_sm90_metadata(KernelConfig const& config, embedded::CubinImage const& image)
{
  embedded::SM90LaunchInfo const& sm90 = image.sm90;
  if (!sm90.enabled)
    throw std::invalid_argument("native SM90 dual_gemm_x_x CUBIN has no host launch metadata");
  for (std::uint32_t dimension : sm90.block_dims)
  {
    if (dimension == 0)
      throw std::invalid_argument("native SM90 dual_gemm_x_x CUBIN has an invalid block dimension");
  }
  for (std::uint32_t dimension : sm90.cluster_dims)
  {
    if (dimension == 0)
      throw std::invalid_argument("native SM90 dual_gemm_x_x CUBIN has an invalid cluster dimension");
  }
  if (sm90.block_dims[0] != image.num_threads || sm90.block_dims[1] != 1 || sm90.block_dims[2] != 1)
    throw std::invalid_argument("native SM90 block metadata disagrees with the generated launch geometry");
  if (uses_resident_grid(image))
  {
    /* The column tiles of one cluster share their x rows through multicast. */
    if (sm90.cluster_dims[0] != 1 || sm90.cluster_dims[2] != 1)
      throw std::invalid_argument("native SM90 dual_gemm_x_x resident grid requires cluster dimensions [1, y, 1]");
  }
  else if (sm90.cluster_dims[1] != 1 || sm90.cluster_dims[2] != 1)
  {
    throw std::invalid_argument(
      "native SM90 dual_gemm_x_x flattened persistent grid requires cluster dimensions [x, 1, 1]");
  }

  CUtensorMapDataType const expected_dtype = tma_data_type(config.dtype == DType::kBFloat16);
  validate_tma_metadata(sm90.x0, expected_dtype, false, "x0");
  validate_tma_metadata(sm90.x1, expected_dtype, false, "x1");
  validate_tma_metadata(sm90.w0, expected_dtype, false, "w0");
  validate_tma_metadata(sm90.w1, expected_dtype, false, "w1");
  validate_tma_metadata(sm90.output, expected_dtype, config.transpose_out, "output");
}

void validate_sm100_metadata(KernelConfig const& config, embedded::CubinImage const& image)
{
  embedded::SM100LaunchInfo const& sm100 = image.sm100;
  if (!sm100.enabled)
    throw std::invalid_argument("native SM100 dual_gemm_x_x CUBIN has no host launch metadata");
  if (sm100.block_dims[0] != image.num_threads || sm100.block_dims[1] != 1 || sm100.block_dims[2] != 1)
    throw std::invalid_argument("native SM100 block metadata disagrees with the generated launch geometry");
  /* tcgen05.mma.cta_group::2 pairs the two CTAs along x; y is the multicast width over column tiles. */
  std::uint32_t const multicast = sm100.cluster_dims[1];
  if (
    sm100.cluster_dims[0] != kSM100MmaPairCtas || sm100.cluster_dims[2] != 1
    || (multicast != 1 && multicast != 2 && multicast != 4) || (!uses_sm100_resident_grid(image) && multicast > 2))
  {
    throw std::invalid_argument("native SM100 dual_gemm_x_x CUBIN has an unsupported cluster shape");
  }
  CUtensorMapDataType const expected_dtype = tma_data_type(config.dtype == DType::kBFloat16);
  validate_tma_metadata(sm100.x, expected_dtype, false, "x");
  validate_tma_metadata(sm100.w0, expected_dtype, false, "w0");
  validate_tma_metadata(sm100.w1, expected_dtype, false, "w1");
  validate_tma_metadata(sm100.output, expected_dtype, config.transpose_out, "output");
}

void validate_sm120_metadata(KernelConfig const& config, embedded::CubinImage const& image)
{
  embedded::SM100LaunchInfo const& sm120 = image.sm100;
  if (!sm120.enabled)
    throw std::invalid_argument("native SM120 dual_gemm_x_x CUBIN has no host launch metadata");
  if (sm120.block_dims[0] != image.num_threads || sm120.block_dims[1] != 1 || sm120.block_dims[2] != 1)
    throw std::invalid_argument("native SM120 block metadata disagrees with the generated launch geometry");
  if (sm120.cluster_dims[0] != 1 || sm120.cluster_dims[1] != 1 || sm120.cluster_dims[2] != 1)
    throw std::invalid_argument("native SM120 dual_gemm_x_x CUBIN requires cluster dimensions [1, 1, 1]");
  if (image.blocks_per_sm == 0 || image.group_m == 0)
    throw std::invalid_argument("native SM120 dual_gemm_x_x CUBIN requires positive blocks_per_sm and group_m");
  CUtensorMapDataType const expected_dtype = tma_data_type(config.dtype == DType::kBFloat16);
  validate_tma_metadata(sm120.x, expected_dtype, false, "x");
  validate_tma_metadata(sm120.w0, expected_dtype, false, "w0");
  validate_tma_metadata(sm120.w1, expected_dtype, false, "w1");
  validate_tma_metadata(sm120.output, expected_dtype, config.transpose_out, "output");
}

abi::FastDivmod make_fast_divmod(std::uint64_t divisor_u64)
{
  if (divisor_u64 == 0 || divisor_u64 > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
    throw std::invalid_argument("dual_gemm_x_x SM120 fast-divmod divisor must be a positive int32");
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
    throw std::overflow_error("dual_gemm_x_x SM120 fast-divmod multiplier overflow");
  std::uint8_t const shift_right_1 = static_cast<std::uint8_t>(std::min(log2, 1U));
  return abi::FastDivmod{
    static_cast<std::int32_t>(value),
    static_cast<std::uint32_t>(multiplier),
    shift_right_1,
    static_cast<std::uint8_t>(log2 - shift_right_1),
  };
}

void ensure_sm120_smem_carveout(CUcontext context, CUfunction function)
{
  static std::mutex mutex;
  static std::set<std::pair<std::uintptr_t, std::uintptr_t>> configured;
  std::pair<std::uintptr_t, std::uintptr_t> const key{
    reinterpret_cast<std::uintptr_t>(context),
    reinterpret_cast<std::uintptr_t>(function),
  };
  std::lock_guard<std::mutex> lock(mutex);
  if (configured.find(key) != configured.end())
    return;
  check_cuda_driver(
    cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100),
    "cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT)");
  configured.insert(key);
}

void validate_config(KernelConfig const& config)
{
  if (config.embedded_image == nullptr)
    throw std::invalid_argument("dual_gemm_x_x config has no generated CUBIN image");
  embedded::CubinImage const& image = *config.embedded_image;

  if (config.cubin.data == nullptr || config.cubin.size == 0)
    throw std::invalid_argument("embedded CUBIN image must not be empty");
  if (config.cubin.variant_id == nullptr || config.cubin.variant_id[0] == '\0')
    throw std::invalid_argument("embedded CUBIN variant_id must not be empty");
  if (config.cubin.kernel_symbol == nullptr || config.cubin.kernel_symbol[0] == '\0')
    throw std::invalid_argument("kernel_symbol must not be empty");
  if (config.cubin.launch_abi == nullptr || config.cubin.launch_abi[0] == '\0')
    throw std::invalid_argument("launch_abi must not be empty");
  if (
    image.cubin.target_sm != config.cubin.target_sm || image.cubin.kernel_sm != config.cubin.kernel_sm
    || image.cubin.dynamic_smem_bytes != config.cubin.dynamic_smem_bytes
    || image.cubin.non_portable_cluster_size_allowed != config.cubin.non_portable_cluster_size_allowed
    || image.cubin.supported_sms != config.cubin.supported_sms
    || image.cubin.supported_sm_count != config.cubin.supported_sm_count || image.cubin.data != config.cubin.data
    || image.cubin.size != config.cubin.size || !equal_c_strings(image.cubin.variant_id, config.cubin.variant_id)
    || !equal_c_strings(image.cubin.kernel_symbol, config.cubin.kernel_symbol)
    || !equal_c_strings(image.cubin.launch_abi, config.cubin.launch_abi))
  {
    throw std::invalid_argument("dual_gemm_x_x config and generated CUBIN image disagree");
  }
  if (config.target_sm != config.cubin.target_sm || !cubin_supports_sm(config.cubin, config.target_sm))
  {
    throw std::invalid_argument(
      "embedded CUBIN does not support configured device SM" + std::to_string(config.target_sm));
  }
  if (
    config.K != image.K || image.is_bfloat16 != dtype_is_bfloat16(config.dtype)
    || config.transpose_out != image.transpose_out || config.has_bias != image.has_bias
    || (!uses_dynamic_mask(image) && config.runtime_mask != image.legacy_has_mask)
    || config.silu_gate != image.is_silu_gate)
  {
    throw std::invalid_argument("dual_gemm_x_x config axes disagree with the generated CUBIN image");
  }

  bool alias_found = false;
  if (image.aliases != nullptr)
  {
    for (std::size_t index = 0; index < image.alias_count; ++index)
    {
      embedded::RuntimeAlias const& alias = image.aliases[index];
      if (alias.N == config.N && alias.bucket == config.bucket)
      {
        alias_found = true;
        break;
      }
    }
  }
  if (!alias_found)
    throw std::invalid_argument("dual_gemm_x_x config does not name a generated runtime alias");

  if (image.tile_m == 0 || image.tile_n == 0 || image.tile_k == 0 || image.num_threads == 0 || image.num_threads > 1024)
  {
    throw std::invalid_argument("dual_gemm_x_x CUBIN has invalid launch geometry");
  }
  if (config.cubin.dynamic_smem_bytes == 0)
    throw std::invalid_argument("dual_gemm_x_x CUBIN has no dynamic shared-memory metadata");

  bool const is_sm80 = config.cubin.kernel_sm == 80;
  bool const is_sm90 = config.cubin.kernel_sm == 90;
  bool const is_sm100 = config.cubin.kernel_sm == 100;
  bool const is_sm120 = config.cubin.kernel_sm == 120;
  if (!is_sm80 && !is_sm90 && !is_sm100 && !is_sm120)
    throw std::invalid_argument("dual_gemm_x_x CUBIN has no registered kernel-SM launcher");
  bool const is_blackwell_target = config.target_sm == 100 || config.target_sm == 103 || config.target_sm == 107;
  if ((config.target_sm == 90) != is_sm90 || is_blackwell_target != is_sm100 || (is_sm120 && config.target_sm != 120))
    throw std::invalid_argument("dual_gemm_x_x target SM and kernel SM are inconsistent");

  char const* expected_abi = is_sm80 ? (uses_dynamic_mask(config) ? kSM80DynamicMaskLaunchAbi : kSM80LaunchAbi)
                                     : (uses_dynamic_mask(config) ? kSM90DynamicMaskLaunchAbi : kSM90LaunchAbi);
  if (is_sm90 && uses_resident_grid(image))
    expected_abi = kSM90ResidentLaunchAbi;
  if (is_sm100)
    expected_abi = uses_sm100_resident_grid(image) ? kSM100ResidentLaunchAbi : kSM100LaunchAbi;
  if (is_sm120)
    expected_abi = kSM120LaunchAbi;
  if (!equal_c_strings(config.cubin.launch_abi, expected_abi))
    throw std::invalid_argument("dual_gemm_x_x CUBIN has an incompatible launch ABI");
  if (config.cubin.non_portable_cluster_size_allowed != (is_sm90 || is_sm100))
    throw std::invalid_argument("dual_gemm_x_x CUBIN has inconsistent cluster function metadata");
  if (image.sm90.enabled != is_sm90 || image.sm100.enabled != (is_sm100 || is_sm120))
    throw std::invalid_argument("dual_gemm_x_x CUBIN carries launch metadata for another kernel SM");

  if (is_sm80)
  {
    if (
      image.raster_factor == 0
      || image.raster_factor > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()))
      throw std::invalid_argument("SM80 dual_gemm_x_x CUBIN requires a positive raster factor");
  }
  else if (is_sm90)
  {
    validate_sm90_metadata(config, image);
  }
  else if (is_sm100)
  {
    validate_sm100_metadata(config, image);
  }
  else
  {
    validate_sm120_metadata(config, image);
  }
}

void validate_launch(KernelConfig const& config, LaunchParams const& params)
{
  validate_config(config);
  if (params.i_dim <= 0)
    throw std::invalid_argument("i_dim must be positive");

  validate_tensor(params.x, "x", 16);
  validate_tensor(params.w0, "w0", 16);
  validate_tensor(params.w1, "w1", 16);
  validate_tensor(params.output, "output", 16);

  std::int32_t const M = params.x.shape[0];
  if (params.x.shape[1] != config.K)
    throw std::invalid_argument("x shape must be [M, K] for the configured K");
  if (params.output.shape[0] != M || params.output.shape[1] != config.N)
    throw std::invalid_argument("output shape must be [M, N] for the configured N");
  if (params.w0.shape[0] != config.N || params.w0.shape[1] != config.K || params.w1.shape != params.w0.shape)
  {
    throw std::invalid_argument("w0 and w1 shapes must both be [N, K]");
  }
  if (params.w0.strides[0] != config.K || params.w1.strides[0] != config.K)
    throw std::invalid_argument("w0 and w1 must use the static contiguous row stride K");
  if (params.x.strides[0] < config.K || params.x.strides[0] % kElementsPer16Bytes != 0)
    throw std::invalid_argument("x row stride must cover K and be 16-byte aligned");

  std::int64_t const output_contiguous_extent = config.transpose_out ? M : config.N;
  if (params.output.strides[0] < output_contiguous_extent || params.output.strides[0] % kElementsPer16Bytes != 0)
  {
    throw std::invalid_argument(
      config.transpose_out ? "column-major output stride must cover M and be 16-byte aligned"
                           : "row-major output stride must cover N and be 16-byte aligned");
  }
  if (M % params.i_dim != 0)
    throw std::invalid_argument("x.shape[0] must be divisible by i_dim");

  if (config.has_bias)
  {
    validate_tensor(params.bias0, "bias0", 16);
    validate_tensor(params.bias1, "bias1", 16);
    if (params.bias0.shape[0] != config.N || params.bias1.shape[0] != config.N)
      throw std::invalid_argument("bias0 and bias1 shapes must both be [N]");
  }
  if (mask_present(config, params))
  {
    validate_tensor(params.actual_seqlen, "actual_seqlen", 4);
    if (params.actual_seqlen.shape[0] != M / params.i_dim)
      throw std::invalid_argument("actual_seqlen shape must be [M / i_dim]");
  }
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

  check(params.x.device, "x");
  check(params.w0.device, "w0");
  check(params.w1.device, "w1");
  check(params.output.device, "output");
  if (config.has_bias)
  {
    check(params.bias0.device, "bias0");
    check(params.bias1.device, "bias1");
  }
  if (mask_present(config, params))
    check(params.actual_seqlen.device, "actual_seqlen");
}

cubin_launch_config_t
make_sm80_launch_config(embedded::CubinImage const& image, LaunchParams const& params, std::uint32_t smem_bytes)
{
  std::uint64_t const grid_m
    = ceil_div(static_cast<std::uint64_t>(params.x.shape[0]), static_cast<std::uint64_t>(image.tile_m));
  std::uint64_t const grid_n
    = ceil_div(static_cast<std::uint64_t>(params.output.shape[1]), static_cast<std::uint64_t>(image.tile_n));
  std::uint64_t const grid_x
    = checked_multiply(grid_m, static_cast<std::uint64_t>(image.raster_factor), "dual_gemm_x_x SM80 grid.x");
  std::uint64_t const grid_y = ceil_div(grid_n, static_cast<std::uint64_t>(image.raster_factor));

  cubin_launch_config_t launch_config{};
  launch_config.grid_x = checked_u32(grid_x, "dual_gemm_x_x SM80 grid.x");
  launch_config.grid_y = checked_u32(grid_y, "dual_gemm_x_x SM80 grid.y");
  launch_config.grid_z = 1;
  launch_config.block_x = image.num_threads;
  launch_config.block_y = 1;
  launch_config.block_z = 1;
  launch_config.dynamic_smem_bytes = smem_bytes;
  launch_config.stream = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(params.stream));
  return launch_config;
}

/* Resident-weight grid: y is the output-column tile a CTA owns for its lifetime and x the
 * row-worker slot, with two consumer warp groups per CTA. Mirrors the kernel's own launch.
 */
cubin_launch_config_t make_sm90_resident_launch_config(
  embedded::CubinImage const& image,
  LaunchParams const& params,
  std::int32_t multiprocessor_count,
  std::uint32_t smem_bytes)
{
  embedded::SM90LaunchInfo const& metadata = image.sm90;
  std::uint64_t const gm
    = ceil_div(static_cast<std::uint64_t>(params.x.shape[0]), static_cast<std::uint64_t>(image.tile_m));
  std::uint64_t const gn
    = ceil_div(static_cast<std::uint64_t>(params.output.shape[1]), static_cast<std::uint64_t>(image.tile_n));
  if (gm == 0 || gn == 0 || gn % metadata.cluster_dims[1] != 0)
    throw std::invalid_argument("dual_gemm_x_x resident SM90 grid requires cluster y dividing grid.n");
  std::uint64_t const per_column_cap
    = std::max<std::uint64_t>(1, static_cast<std::uint64_t>(multiprocessor_count) / gn);
  constexpr std::uint64_t kConsumerWarpGroups = 2;
  std::uint64_t const full_workers = checked_multiply(kConsumerWarpGroups, per_column_cap, "resident SM90 row workers");
  std::uint64_t const target_iterations = ceil_div(gm, full_workers);
  std::uint64_t const row_workers_per_cta
    = checked_multiply(kConsumerWarpGroups, target_iterations, "resident SM90 row workers per CTA");

  cubin_launch_config_t launch_config{};
  launch_config.grid_x = checked_u32(ceil_div(gm, row_workers_per_cta), "dual_gemm_x_x resident SM90 grid.x");
  launch_config.grid_y = checked_u32(gn, "dual_gemm_x_x resident SM90 grid.y");
  launch_config.grid_z = 1;
  launch_config.block_x = metadata.block_dims[0];
  launch_config.block_y = metadata.block_dims[1];
  launch_config.block_z = metadata.block_dims[2];
  launch_config.cluster_x = metadata.cluster_dims[0];
  launch_config.cluster_y = metadata.cluster_dims[1];
  launch_config.cluster_z = metadata.cluster_dims[2];
  launch_config.cluster_scheduling_policy = metadata.cluster_scheduling_policy;
  launch_config.dynamic_smem_bytes = smem_bytes;
  launch_config.stream = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(params.stream));
  return launch_config;
}

cubin_launch_config_t make_sm90_launch_config(
  embedded::CubinImage const& image, LaunchParams const& params, CUcontext context, std::uint32_t smem_bytes)
{
  embedded::SM90LaunchInfo const& metadata = image.sm90;
  if (uses_resident_grid(image))
  {
    std::int32_t const multiprocessor_count = cuda_multiprocessor_count_for_context(context);
    if (multiprocessor_count <= 0)
      throw std::invalid_argument("current CUDA device has no active multiprocessors");
    return make_sm90_resident_launch_config(image, params, multiprocessor_count, smem_bytes);
  }
  std::uint64_t const gm
    = ceil_div(static_cast<std::uint64_t>(params.x.shape[0]), static_cast<std::uint64_t>(image.tile_m));
  std::uint64_t const gn
    = ceil_div(static_cast<std::uint64_t>(params.output.shape[1]), static_cast<std::uint64_t>(image.tile_n));
  std::uint64_t const logical_gm = ceil_div(gm, static_cast<std::uint64_t>(metadata.cluster_dims[0]));
  std::uint64_t const logical_gn = ceil_div(gn, static_cast<std::uint64_t>(metadata.cluster_dims[1]));
  std::uint64_t const cluster_xy = checked_multiply(
    static_cast<std::uint64_t>(metadata.cluster_dims[0]),
    static_cast<std::uint64_t>(metadata.cluster_dims[1]),
    "dual_gemm_x_x SM90 cluster size");
  std::uint64_t const cluster_size = checked_multiply(
    cluster_xy, static_cast<std::uint64_t>(metadata.cluster_dims[2]), "dual_gemm_x_x SM90 cluster size");

  std::int32_t const multiprocessor_count = cuda_multiprocessor_count_for_context(context);
  if (multiprocessor_count <= 0)
    throw std::invalid_argument("current CUDA device has no active multiprocessors");
  std::uint64_t const max_clusters = static_cast<std::uint64_t>(multiprocessor_count) / cluster_size;
  if (max_clusters == 0)
    throw std::invalid_argument("native SM90 cluster size exceeds the current device's multiprocessor count");

  std::uint64_t persistent_clusters = 0;
  if (image.raster_factor > 0)
  {
    std::uint64_t const raster_factor = image.raster_factor;
    std::uint64_t const padded_gm
      = checked_multiply(ceil_div(logical_gm, raster_factor), raster_factor, "dual_gemm_x_x SM90 rasterized M tiles");
    std::uint64_t const total_iterations
      = checked_multiply(padded_gm, logical_gn, "dual_gemm_x_x SM90 total iterations");
    std::uint64_t const rounded_cap = max_clusters / raster_factor * raster_factor;
    std::uint64_t const cap = std::max(rounded_cap, raster_factor);
    persistent_clusters = std::min(total_iterations, cap);
  }
  else
  {
    std::uint64_t const logical_total
      = checked_multiply(logical_gm, logical_gn, "dual_gemm_x_x SM90 logical tile count");
    persistent_clusters = std::min(logical_total, max_clusters);
  }
  std::uint64_t const grid_x = checked_multiply(persistent_clusters, cluster_size, "dual_gemm_x_x SM90 grid.x");

  cubin_launch_config_t launch_config{};
  launch_config.grid_x = checked_u32(grid_x, "dual_gemm_x_x SM90 grid.x");
  launch_config.grid_y = 1;
  launch_config.grid_z = 1;
  launch_config.block_x = metadata.block_dims[0];
  launch_config.block_y = metadata.block_dims[1];
  launch_config.block_z = metadata.block_dims[2];
  launch_config.cluster_x = metadata.cluster_dims[0];
  launch_config.cluster_y = metadata.cluster_dims[1];
  launch_config.cluster_z = metadata.cluster_dims[2];
  launch_config.cluster_scheduling_policy = metadata.cluster_scheduling_policy;
  launch_config.dynamic_smem_bytes = smem_bytes;
  launch_config.stream = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(params.stream));
  return launch_config;
}

void launch_sm80(
  cubin_kernel_t loaded, KernelConfig const& config, LaunchParams const& params, std::uint32_t smem_bytes)
{
  embedded::CubinImage const& image = *config.embedded_image;
  abi::SM80Params device_params{};
  device_params.x = make_tensor2_s1_d1_descriptor(params.x);
  device_params.w0 = make_static_weight_descriptor(params.w0);
  device_params.w1 = make_static_weight_descriptor(params.w1);
  if (config.has_bias)
  {
    device_params.bias0 = make_tensor1_descriptor(params.bias0);
    device_params.bias1 = make_tensor1_descriptor(params.bias1);
  }
  bool const dynamic_mask = uses_dynamic_mask(config);
  if (dynamic_mask)
  {
    if (params.actual_seqlen.data != 0)
      device_params.actual_seqlen = make_tensor1_descriptor(params.actual_seqlen);
  }
  else if (config.runtime_mask)
    device_params.actual_seqlen = make_tensor1_descriptor(params.actual_seqlen);
  device_params.output = make_tensor2_s2_d1_descriptor(params.output);
  device_params.i_dim = params.i_dim;
  device_params.raster_factor = static_cast<std::int32_t>(image.raster_factor);

  void* kernel_params[abi::kSM80MaxParameterCount]{};
  std::size_t const parameter_count
    = abi::pack_sm80_kernel_params(&device_params, config.has_bias, config.runtime_mask, dynamic_mask, kernel_params);
  if (parameter_count != abi::sm80_parameter_count(config.has_bias, config.runtime_mask, dynamic_mask))
    throw std::logic_error("dual_gemm_x_x SM80 parameter packer produced the wrong ABI count");

  cubin_launch_config_t const launch_config = make_sm80_launch_config(image, params, smem_bytes);
  check_cuda_driver(
    launch_cubin_kernel(loaded, &launch_config, kernel_params, nullptr), "launch_cubin_kernel(dual_gemm_x_x_sm80)");
}

void launch_sm90(
  cubin_kernel_t loaded,
  KernelConfig const& config,
  LaunchParams const& params,
  CUcontext context,
  std::uint32_t smem_bytes)
{
  embedded::CubinImage const& image = *config.embedded_image;
  embedded::SM90LaunchInfo const& metadata = image.sm90;
  CUtensorMapDataType const expected_dtype = tma_data_type(config.dtype == DType::kBFloat16);

  abi::SM90Params device_params{};
  TmaTensorSource const x_source = make_tma_tensor2_source(params.x, false);
  TmaTensorSource const w0_source = make_tma_tensor2_source(params.w0, false);
  TmaTensorSource const w1_source = make_tma_tensor2_source(params.w1, false);
  TmaTensorSource const output_source = make_tma_tensor2_source(params.output, config.transpose_out);
  /* Each CTA of a resident cluster loads its share of the x tile and multicasts it to the
   * column tiles beside it; a full box would never complete their transaction barriers.
   */
  bool const resident = uses_resident_grid(image);
  std::uint32_t const x_multicast = resident ? metadata.cluster_dims[1] : 1;
  encode_tma_descriptor(
    device_params.x0_tma, multicast_tma_descriptor(metadata.x0, x_multicast, "x0"), expected_dtype, x_source, "x0");
  encode_tma_descriptor(
    device_params.x1_tma, multicast_tma_descriptor(metadata.x1, x_multicast, "x1"), expected_dtype, x_source, "x1");
  encode_tma_descriptor(device_params.w0_tma, metadata.w0, expected_dtype, w0_source, "w0");
  encode_tma_descriptor(device_params.w1_tma, metadata.w1, expected_dtype, w1_source, "w1");
  encode_tma_descriptor(device_params.output_tma, metadata.output, expected_dtype, output_source, "output");
  if (resident)
  {
    /* The resident kernel takes non-executable atoms; only its weights are static. */
    bool const weight_tag
      = sm90_static_tma_operation_tag(std::int64_t{params.w0.shape[0]} * std::int64_t{params.w0.shape[1]});
    finalize_sm90_tma_atom(device_params.x0_tma, true);
    finalize_sm90_tma_atom(device_params.x1_tma, true);
    finalize_sm90_tma_atom(device_params.w0_tma, weight_tag);
    finalize_sm90_tma_atom(device_params.w1_tma, weight_tag);
    finalize_sm90_tma_atom(device_params.output_tma, true);
  }

  device_params.x0_coord = make_tensor2_s1_coord(params.x);
  device_params.x1_coord = device_params.x0_coord;
  device_params.w0_coord = make_tensor2_s1_coord(params.w0);
  device_params.w1_coord = make_tensor2_s1_coord(params.w1);
  device_params.output_coord = make_tensor2_s2_coord(params.output);
  if (config.has_bias)
  {
    device_params.bias0 = make_tensor1_descriptor(params.bias0);
    device_params.bias1 = make_tensor1_descriptor(params.bias1);
  }
  bool const dynamic_mask = uses_dynamic_mask(config);
  if (dynamic_mask)
  {
    if (params.actual_seqlen.data != 0)
      device_params.actual_seqlen = make_tensor1_descriptor(params.actual_seqlen);
  }
  else if (config.runtime_mask)
    device_params.actual_seqlen = make_tensor1_descriptor(params.actual_seqlen);
  device_params.i_dim = params.i_dim;
  device_params.tiled_mma = 0;

  void* kernel_params[abi::kSM90MaxParameterCount]{};
  std::size_t const parameter_count
    = abi::pack_sm90_kernel_params(&device_params, config.has_bias, config.runtime_mask, dynamic_mask, kernel_params);
  if (parameter_count != abi::sm90_parameter_count(config.has_bias, config.runtime_mask, dynamic_mask))
    throw std::logic_error("dual_gemm_x_x SM90 parameter packer produced the wrong ABI count");

  cubin_launch_config_t const launch_config = make_sm90_launch_config(image, params, context, smem_bytes);
  check_cuda_driver(
    launch_cubin_kernel(loaded, &launch_config, kernel_params, nullptr), "launch_cubin_kernel(dual_gemm_x_x_sm90)");
}

/* Mirrors the source-built host wrappers. The streaming kernel launches one
 * cluster per (row pair, column group), all of them along x as
 * (2 * clusters, cluster_n, 1), so the CLC hands them out N-first and a row
 * block's column tiles share X through L2; the unrounded tile counts stay the
 * scheduler's trailing parameters. The resident kernel owns one column tile per
 * CTA pair, x is the pair, and z is Z persistent clusters per column group,
 * bounded by the SMs a column group can use.
 */
cubin_launch_config_t make_sm100_launch_config(
  embedded::CubinImage const& image,
  LaunchParams const& params,
  CUcontext context,
  std::uint32_t smem_bytes,
  std::int32_t& scheduler_m_tiles,
  std::int32_t& scheduler_n_tiles)
{
  embedded::SM100LaunchInfo const& metadata = image.sm100;
  std::uint64_t const M = static_cast<std::uint64_t>(params.x.shape[0]);
  std::uint64_t const N = static_cast<std::uint64_t>(params.output.shape[1]);
  std::uint64_t const m_tiles = ceil_div(M, image.tile_m);
  std::uint64_t const n_tiles = ceil_div(N, image.tile_n);
  if (m_tiles > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
    throw std::overflow_error("dual_gemm_x_x SM100 M tile count overflow");

  cubin_launch_config_t launch_config{};
  if (uses_sm100_resident_grid(image))
  {
    std::uint64_t const multicast = metadata.cluster_dims[1];
    if (n_tiles % multicast != 0)
      throw std::invalid_argument("dual_gemm_x_x resident SM100 grid requires cluster y dividing the N tiles");
    std::int32_t const multiprocessor_count = cuda_multiprocessor_count_for_context(context);
    if (multiprocessor_count <= 0)
      throw std::invalid_argument("current CUDA device has no active multiprocessors");
    std::uint64_t const pair_slots = static_cast<std::uint64_t>(multiprocessor_count) / (kSM100MmaPairCtas * multicast);
    std::uint64_t const clusters_per_group = std::max<std::uint64_t>(1, pair_slots / (n_tiles / multicast));
    std::uint64_t const m_pairs = ceil_div(M, static_cast<std::uint64_t>(kSM100MmaPairCtas) * image.tile_m);
    launch_config.grid_x = kSM100MmaPairCtas;
    launch_config.grid_y = checked_u32(n_tiles, "dual_gemm_x_x resident SM100 grid.y");
    launch_config.grid_z = checked_u32(std::min(m_pairs, clusters_per_group), "dual_gemm_x_x resident SM100 grid.z");
  }
  else
  {
    scheduler_m_tiles = static_cast<std::int32_t>(m_tiles);
    scheduler_n_tiles = static_cast<std::int32_t>(n_tiles);
    std::uint64_t const clusters = checked_multiply(
      ceil_div(m_tiles, metadata.cluster_dims[0]),
      ceil_div(n_tiles, metadata.cluster_dims[1]),
      "dual_gemm_x_x SM100 cluster count");
    launch_config.grid_x = checked_u32(
      checked_multiply(clusters, metadata.cluster_dims[0], "dual_gemm_x_x SM100 grid.x"), "dual_gemm_x_x SM100 grid.x");
    launch_config.grid_y = metadata.cluster_dims[1];
    launch_config.grid_z = 1;
  }
  launch_config.block_x = metadata.block_dims[0];
  launch_config.block_y = metadata.block_dims[1];
  launch_config.block_z = metadata.block_dims[2];
  launch_config.cluster_x = metadata.cluster_dims[0];
  launch_config.cluster_y = metadata.cluster_dims[1];
  launch_config.cluster_z = metadata.cluster_dims[2];
  launch_config.cluster_scheduling_policy = metadata.cluster_scheduling_policy;
  launch_config.dynamic_smem_bytes = smem_bytes;
  launch_config.stream = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(params.stream));
  return launch_config;
}

void launch_sm100(
  cubin_kernel_t loaded,
  KernelConfig const& config,
  LaunchParams const& params,
  CUcontext context,
  std::uint32_t smem_bytes)
{
  embedded::CubinImage const& image = *config.embedded_image;
  embedded::SM100LaunchInfo const& metadata = image.sm100;
  bool const resident = uses_sm100_resident_grid(image);
  CUtensorMapDataType const expected_dtype = tma_data_type(config.dtype == DType::kBFloat16);

  abi::SM100Params device_params{};
  TmaTensorSource const x_source = make_tma_tensor2_source(params.x, false);
  TmaTensorSource const w0_source = make_tma_tensor2_source(params.w0, false);
  TmaTensorSource const w1_source = make_tma_tensor2_source(params.w1, false);
  TmaTensorSource const output_source = make_tma_tensor2_source(params.output, config.transpose_out);
  /* Only x multicasts, across the cluster's y extent (the column tiles sharing its rows). */
  encode_tma_descriptor(
    device_params.x_tma,
    multicast_tma_descriptor(metadata.x, metadata.cluster_dims[1], "x"),
    expected_dtype,
    x_source,
    "x");
  encode_tma_descriptor(device_params.w0_tma, metadata.w0, expected_dtype, w0_source, "w0");
  encode_tma_descriptor(device_params.w1_tma, metadata.w1, expected_dtype, w1_source, "w1");
  encode_tma_descriptor(device_params.output_tma, metadata.output, expected_dtype, output_source, "output");
  finalize_sm100_tma_atom(device_params.x_tma);
  finalize_sm100_tma_atom(device_params.w0_tma);
  finalize_sm100_tma_atom(device_params.w1_tma);
  finalize_sm100_tma_atom(device_params.output_tma);

  device_params.x_coord = make_tensor2_s1_coord(params.x);
  device_params.w0_coord = make_tensor2_s1_coord(params.w0);
  device_params.w1_coord = make_tensor2_s1_coord(params.w1);
  device_params.output_coord = make_tensor2_s2_coord(params.output);
  if (config.has_bias)
  {
    device_params.bias0 = make_tensor1_descriptor(params.bias0);
    device_params.bias1 = make_tensor1_descriptor(params.bias1);
    device_params.static_bias0.data = static_cast<CUdeviceptr>(params.bias0.data);
    device_params.static_bias1.data = static_cast<CUdeviceptr>(params.bias1.data);
  }
  /* A null pointer disables the mask; the extent is still the mask's row count. */
  device_params.actual_seqlen.data = static_cast<CUdeviceptr>(params.actual_seqlen.data);
  device_params.actual_seqlen.dynamic_shapes[0] = static_cast<std::int32_t>(
    ceil_div(static_cast<std::uint64_t>(params.x.shape[0]), static_cast<std::uint64_t>(params.i_dim)));
  device_params.i_dim = params.i_dim;

  cubin_launch_config_t const launch_config = make_sm100_launch_config(
    image, params, context, smem_bytes, device_params.scheduler_m_tiles, device_params.scheduler_n_tiles);
  void* kernel_params[abi::kSM100MaxParameterCount]{};
  std::size_t const parameter_count
    = abi::pack_sm100_kernel_params(&device_params, config.has_bias, resident, kernel_params);
  if (parameter_count != abi::sm100_parameter_count(config.has_bias, resident))
    throw std::logic_error("dual_gemm_x_x SM100 parameter packer produced the wrong ABI count");
  check_cuda_driver(
    launch_cubin_kernel(loaded, &launch_config, kernel_params, nullptr), "launch_cubin_kernel(dual_gemm_x_x_sm100)");
}

void launch_sm120(
  cubin_kernel_t loaded,
  KernelConfig const& config,
  LaunchParams const& params,
  CUcontext context,
  std::uint32_t smem_bytes)
{
  embedded::CubinImage const& image = *config.embedded_image;
  embedded::SM100LaunchInfo const& metadata = image.sm100;
  CUtensorMapDataType const expected_dtype = tma_data_type(config.dtype == DType::kBFloat16);

  abi::SM120Params device_params{};
  auto const encode
    = [&](CUtensorMap& descriptor, TmaDescriptorInfo const& info, TmaTensorSource const& source, char const* name)
  {
    encode_tma_descriptor(descriptor, info, expected_dtype, source, name);
    finalize_sm100_tma_atom(descriptor);
  };
  encode(device_params.x_tma, metadata.x, make_tma_tensor2_source(params.x, false), "x");
  encode(device_params.w0_tma, metadata.w0, make_tma_tensor2_source(params.w0, false), "w0");
  encode(device_params.w1_tma, metadata.w1, make_tma_tensor2_source(params.w1, false), "w1");
  encode(
    device_params.output_tma, metadata.output, make_tma_tensor2_source(params.output, config.transpose_out), "output");

  device_params.x_coord = make_tensor2_s1_coord(params.x);
  device_params.w0_coord = make_tensor2_s1_coord(params.w0);
  device_params.w1_coord = make_tensor2_s1_coord(params.w1);
  device_params.output_coord = make_tensor2_s2_coord(params.output);
  if (config.has_bias)
  {
    device_params.bias0 = make_tensor1_descriptor(params.bias0);
    device_params.bias1 = make_tensor1_descriptor(params.bias1);
  }
  std::int32_t const M = params.x.shape[0];
  std::int32_t const K = params.x.shape[1];
  std::int32_t const N = params.output.shape[1];
  std::uint64_t const i_dim_u64 = static_cast<std::uint64_t>(std::max<std::int32_t>(params.i_dim, 1));
  device_params.actual_seqlen.data = static_cast<CUdeviceptr>(params.actual_seqlen.data);
  device_params.actual_seqlen.dynamic_shapes[0]
    = static_cast<std::int32_t>(ceil_div(static_cast<std::uint64_t>(M), i_dim_u64));

  std::uint64_t const tiles_m = ceil_div(static_cast<std::uint64_t>(M), image.tile_m);
  std::uint64_t const tiles_n = ceil_div(static_cast<std::uint64_t>(N), image.tile_n);
  std::uint64_t const total_tiles = checked_multiply(tiles_m, tiles_n, "dual_gemm_x_x SM120 total tiles");
  std::uint64_t const k_blocks = ceil_div(static_cast<std::uint64_t>(K), image.tile_k);
  if (
    tiles_m > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())
    || total_tiles > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())
    || k_blocks > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
  {
    throw std::overflow_error("dual_gemm_x_x SM120 tile count overflow");
  }
  device_params.M = M;
  device_params.N = N;
  device_params.tiles_m = static_cast<std::int32_t>(tiles_m);
  device_params.total_tiles = static_cast<std::int32_t>(total_tiles);
  device_params.k_blocks = static_cast<std::int32_t>(k_blocks);

  std::uint64_t const group_m = std::max<std::uint64_t>(1, image.group_m);
  std::uint64_t const tail_rem = tiles_m % group_m;
  device_params.fdm_n = make_fast_divmod(std::max<std::uint64_t>(tiles_n, 1));
  device_params.fdm_group_size = make_fast_divmod(
    std::max<std::uint64_t>(checked_multiply(group_m, tiles_n, "dual_gemm_x_x SM120 group size"), 1));
  device_params.fdm_tail_gm = make_fast_divmod(std::max<std::uint64_t>(tail_rem, 1));
  device_params.fdm_i_dim = make_fast_divmod(i_dim_u64);

  if (image.blocks_per_sm >= 2)
    ensure_sm120_smem_carveout(context, loaded.function);

  cubin_launch_config_t launch_config{};
  if (image.persistent)
  {
    std::int32_t const sms = cuda_multiprocessor_count_for_context(context);
    if (sms <= 0)
      throw std::invalid_argument("current CUDA device has no active multiprocessors");
    std::uint64_t const max_ctas
      = checked_multiply(static_cast<std::uint64_t>(sms), image.blocks_per_sm, "dual_gemm_x_x SM120 persistent grid");
    launch_config.grid_x = checked_u32(std::min(total_tiles, max_ctas), "dual_gemm_x_x SM120 grid.x");
  }
  else
  {
    launch_config.grid_x = checked_u32(total_tiles, "dual_gemm_x_x SM120 grid.x");
  }
  launch_config.grid_y = 1;
  launch_config.grid_z = 1;
  launch_config.block_x = metadata.block_dims[0];
  launch_config.block_y = metadata.block_dims[1];
  launch_config.block_z = metadata.block_dims[2];
  launch_config.cluster_x = 1;
  launch_config.cluster_y = 1;
  launch_config.cluster_z = 1;
  launch_config.cluster_scheduling_policy = metadata.cluster_scheduling_policy;
  launch_config.dynamic_smem_bytes = smem_bytes;
  launch_config.stream = reinterpret_cast<CUstream>(static_cast<std::uintptr_t>(params.stream));

  void* kernel_params[abi::kSM120MaxParameterCount]{};
  std::size_t const parameter_count = abi::pack_sm120_kernel_params(&device_params, config.has_bias, kernel_params);
  if (parameter_count != abi::sm120_parameter_count(config.has_bias))
    throw std::logic_error("dual_gemm_x_x SM120 parameter packer produced the wrong ABI count");
  check_cuda_driver(
    launch_cubin_kernel(loaded, &launch_config, kernel_params, nullptr), "launch_cubin_kernel(dual_gemm_x_x_sm120)");
}

EmbeddedSelection find_embedded_cubin(
  std::int32_t target_sm,
  std::int32_t K,
  std::int32_t N,
  std::int32_t S,
  DType dtype,
  bool transpose_out,
  bool has_bias,
  bool runtime_mask,
  bool silu_gate)
{
  if (target_sm <= 0 || K <= 0 || N <= 0)
    throw std::invalid_argument("dual_gemm_x_x target SM, K, and N must be positive");
  if (S < 0)
    throw std::invalid_argument("dual_gemm_x_x S must be non-negative");

  bool const is_bfloat16 = dtype_is_bfloat16(dtype);
  embedded::RegistryView const registry = embedded::registry();
  EmbeddedSelection nearest{};
  std::uint64_t nearest_distance = 0;
  for (std::size_t image_index = 0; image_index < registry.count; ++image_index)
  {
    embedded::CubinImage const& image = registry.images[image_index];
    if (
      !cubin_supports_sm(image.cubin, target_sm) || image.K != K || image.is_bfloat16 != is_bfloat16
      || image.transpose_out != transpose_out || image.has_bias != has_bias
      || (!uses_dynamic_mask(image) && image.legacy_has_mask != runtime_mask) || image.is_silu_gate != silu_gate)
    {
      continue;
    }

    if (image.aliases == nullptr)
      continue;
    for (std::size_t alias_index = 0; alias_index < image.alias_count; ++alias_index)
    {
      embedded::RuntimeAlias const& alias = image.aliases[alias_index];
      if (alias.N != N)
        continue;

      std::int64_t const delta = static_cast<std::int64_t>(alias.bucket) - static_cast<std::int64_t>(S);
      std::uint64_t const distance = static_cast<std::uint64_t>(delta < 0 ? -delta : delta);
      if (
        nearest.image == nullptr || distance < nearest_distance
        || (distance == nearest_distance && alias.bucket < nearest.alias->bucket))
      {
        nearest = EmbeddedSelection{&image, &alias};
        nearest_distance = distance;
      }
    }
  }
  if (nearest.image != nullptr)
    return nearest;

  throw std::invalid_argument(
    "No embedded dual_gemm_x_x CUBIN for SM" + std::to_string(target_sm) + ", K=" + std::to_string(K)
    + ", N=" + std::to_string(N) + ", S=" + std::to_string(S));
}

std::size_t preload_kernels(CUcontext context, std::int32_t device_sm)
{
  return preload_registry_kernels(context, device_sm, embedded::registry());
}

CubinPreloadRegistration const kPreloader{
  "dual_gemm_x_x",
  &preload_kernels,
};

} // namespace

KernelConfig make_kernel_config(
  std::int32_t target_sm,
  std::int32_t K,
  std::int32_t N,
  std::int32_t S,
  DType dtype,
  bool transpose_out,
  bool has_bias,
  bool runtime_mask,
  bool silu_gate)
{
  EmbeddedSelection const selection
    = find_embedded_cubin(target_sm, K, N, S, dtype, transpose_out, has_bias, runtime_mask, silu_gate);
  return KernelConfig{
    target_sm,
    selection.image->K,
    selection.alias->N,
    selection.alias->bucket,
    dtype,
    transpose_out,
    has_bias,
    runtime_mask,
    silu_gate,
    selection.image->cubin,
    selection.image,
  };
}

std::uint32_t dynamic_smem_bytes(KernelConfig const& config)
{
  if (config.cubin.dynamic_smem_bytes == 0)
    throw std::invalid_argument("dual_gemm_x_x CUBIN has no dynamic shared-memory metadata");
  return config.cubin.dynamic_smem_bytes;
}

void launch(KernelConfig const& config, LaunchParams const& params)
{
  validate_launch(config, params);
  CUcontext const context = current_cuda_context();
  std::int32_t const device_sm = cuda_sm_for_context(context);
  if (device_sm != config.target_sm || !cubin_supports_sm(config.cubin, device_sm))
  {
    throw std::invalid_argument(
      "dual_gemm_x_x config selects SM" + std::to_string(config.target_sm) + " but current device is SM"
      + std::to_string(device_sm));
  }
  validate_operand_devices(config, params, cuda_device_for_context(context));

  cubin_kernel_t const loaded = load_embedded_kernel(context, config.cubin);
  std::uint32_t const smem_bytes = dynamic_smem_bytes(config);
  if (config.cubin.kernel_sm == 80)
  {
    launch_sm80(loaded, config, params, smem_bytes);
    return;
  }
  if (config.cubin.kernel_sm == 90)
  {
    launch_sm90(loaded, config, params, context, smem_bytes);
    return;
  }
  if (config.cubin.kernel_sm == 100)
  {
    launch_sm100(loaded, config, params, context, smem_bytes);
    return;
  }
  if (config.cubin.kernel_sm == 120)
  {
    launch_sm120(loaded, config, params, context, smem_bytes);
    return;
  }
  throw std::invalid_argument("dual_gemm_x_x config has no registered SM launcher");
}

} // namespace bioir::cutedsl::dual_gemm_x_x
