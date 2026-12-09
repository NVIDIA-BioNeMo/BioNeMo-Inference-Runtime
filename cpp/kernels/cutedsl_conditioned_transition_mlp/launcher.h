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

/* Conditioned transition MLP CUBIN configuration, device ABI, and launcher interface. */

#ifndef BIOIR_CPP_KERNELS_CUTEDSL_CONDITIONED_TRANSITION_MLP_LAUNCHER_H_
#define BIOIR_CPP_KERNELS_CUTEDSL_CONDITIONED_TRANSITION_MLP_LAUNCHER_H_

#include "cubin_runtime.h"
#include "cutedsl_launch_utils.h"
#include "cutedsl_tensor_abi.h"

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace bioir::cutedsl::conditioned_transition_mlp::embedded
{
struct CubinImage;
}

/* Device parameter banks from EIATTR_KPARAM_INFO.
 *
 * 1) conditioned_transition_mlp_sm100_v1 (11 parameters):
 *   ord  0  0x000  0x03  gemm1         tiled MMA record
 *   ord  1  0x003  0x03  gemm2         tiled MMA record
 *   ord  2  0x040  0x80  x_tma         CUtensorMap
 *   ord  3  0x0c0  0x04  x_coord       CoordTensorS1
 *   ord  4  0x100  0x80  w1_tma        CUtensorMap
 *   ord  5  0x180  0x80  w2_tma        CUtensorMap
 *   ord  6  0x200  0x18  residual      cute_tensor_s1_d1_t, x itself
 *   ord  7  0x218  0x18  output        cute_tensor_s1_d1_t
 *   ord  8  0x240  0x80  output_tma    CUtensorMap
 *   ord  9  0x2c0  0x04  output_coord  CoordTensorS1
 *   ord 10  0x2c8  0x18  cond          cute_tensor_s1_d1_t
 *
 * 2) conditioned_transition_mlp_sm120_v1 (single-kernel narrow width, 14 parameters):
 *   ord  0  x_tma (128B), ord 1 x_coord (4B), ord 2 w1_tma (128B), ord 3 w2_tma (128B),
 *   ord  4  output_tma (128B), ord 5 output_coord (4B), ord 6 cond (16B, cute_tensor_s1_d0_t),
 *   ord  7  rows (4B), ord 8 atoms (4B), ord 9 num_tiles (4B), ord 10 atom_tiles (4B),
 *   ord 11  is_sample_aligned (4B), ord 12 fdm_atoms (12B), ord 13 fdm_samples (12B).
 *
 * 3) conditioned_transition_mlp_sm120_stage0_v1 (wide Stage 0 AdaLN, 6 parameters):
 *   ord  0  a (16B), ord 1 cond (16B), ord 2 u (16B), ord 3 rows (4B), ord 4 atoms (4B), ord 5 fdm_atoms (12B).
 *
 * 4) conditioned_transition_mlp_sm120_stage1_v1 (wide Stage 1 DualGemm+SwiGLU, 10 parameters):
 *   ord  0  u_tma (128B), ord 1 u_coord (4B), ord 2 w1_tma (128B), ord 3 h_tma (128B), ord 4 h_coord (4B),
 *   ord  5  tiles_m (4B), ord 6 tiles_n (4B), ord 7 k_blocks (4B), ord 8 total_tiles (4B), ord 9 fdm_m (12B).
 *
 * 5) conditioned_transition_mlp_sm120_stage2_v1 (wide Stage 2 Gemm+GatedResidual, 14 parameters):
 *   ord  0  h_tma (128B), ord 1 h_coord (4B), ord 2 w2_tma (128B), ord 3 output_tma (128B), ord 4 output_coord (4B),
 *   ord  5  residual (16B), ord 6 cond (16B), ord 7 rows (4B), ord 8 tiles_m (4B), ord 9 tiles_n (4B),
 *   ord 10  k_blocks (4B), ord 11 total_tiles (4B), ord 12 fdm_m (12B), ord 13 fdm_atoms (12B).
 *
 * Warp MMA descriptors and compile-time SMEM layouts occupy no parameter slots on SM120; static weight coordinate
 * tensors also lower to no parameter. Every TMA slot carries finalize_sm100_tma_atom.
 */
namespace bioir::cutedsl::conditioned_transition_mlp::abi
{

using SM100TiledMmaDescriptor = bioir::cutedsl::SM100TiledMmaToken;

/* CuTe's FastDivmodDivisor: quotient is
 * (umulhi(n, multiplier) + ((n - umulhi(n, multiplier)) >> shift_right_1)) >> shift_right_2.
 */
struct FastDivmod
{
  std::int32_t divisor;
  std::uint32_t multiplier;
  std::uint8_t shift_right_1;
  std::uint8_t shift_right_2;
  std::uint8_t reserved[2]{};
};

struct SM100Params
{
  SM100TiledMmaDescriptor gemm1;
  SM100TiledMmaDescriptor gemm2;
  CUtensorMap x_tma;
  CoordTensorS1 x_coord;
  CUtensorMap w1_tma;
  CUtensorMap w2_tma;
  cute_tensor_s1_d1_t residual;
  cute_tensor_s1_d1_t output;
  CUtensorMap output_tma;
  CoordTensorS1 output_coord;
  cute_tensor_s1_d1_t cond;
};

struct SM120SingleParams
{
  CUtensorMap x_tma;
  CoordTensorS1 x_coord;
  CUtensorMap w1_tma;
  CUtensorMap w2_tma;
  CUtensorMap output_tma;
  CoordTensorS1 output_coord;
  cute_tensor_s1_d0_t cond;
  std::int32_t rows;
  std::int32_t atoms;
  std::int32_t num_tiles;
  std::int32_t atom_tiles;
  std::int32_t is_sample_aligned;
  FastDivmod fdm_atoms;
  FastDivmod fdm_samples;
};

struct SM120Stage0Params
{
  cute_tensor_s1_d0_t a;
  cute_tensor_s1_d0_t cond;
  cute_tensor_s1_d0_t u;
  std::int32_t rows;
  std::int32_t atoms;
  FastDivmod fdm_atoms;
};

struct SM120Stage1Params
{
  CUtensorMap u_tma;
  CoordTensorS1 u_coord;
  CUtensorMap w1_tma;
  CUtensorMap h_tma;
  CoordTensorS1 h_coord;
  std::int32_t tiles_m;
  std::int32_t tiles_n;
  std::int32_t k_blocks;
  std::int32_t total_tiles;
  FastDivmod fdm_m;
};

struct SM120Stage2Params
{
  CUtensorMap h_tma;
  CoordTensorS1 h_coord;
  CUtensorMap w2_tma;
  CUtensorMap output_tma;
  CoordTensorS1 output_coord;
  cute_tensor_s1_d0_t residual;
  cute_tensor_s1_d0_t cond;
  std::int32_t rows;
  std::int32_t tiles_m;
  std::int32_t tiles_n;
  std::int32_t k_blocks;
  std::int32_t total_tiles;
  FastDivmod fdm_m;
  FastDivmod fdm_atoms;
};

inline constexpr std::size_t kSM100ParameterCount = 11U;
inline constexpr std::size_t kSM120SingleParameterCount = 14U;
inline constexpr std::size_t kSM120Stage0ParameterCount = 6U;
inline constexpr std::size_t kSM120Stage1ParameterCount = 10U;
inline constexpr std::size_t kSM120Stage2ParameterCount = 14U;

/* params and kernel_params must stay alive until the launch call returns. */
inline void pack_sm100_kernel_params(SM100Params* params, void* kernel_params[kSM100ParameterCount])
{
  kernel_params[0] = &params->gemm1;
  kernel_params[1] = &params->gemm2;
  kernel_params[2] = &params->x_tma;
  kernel_params[3] = &params->x_coord;
  kernel_params[4] = &params->w1_tma;
  kernel_params[5] = &params->w2_tma;
  kernel_params[6] = &params->residual;
  kernel_params[7] = &params->output;
  kernel_params[8] = &params->output_tma;
  kernel_params[9] = &params->output_coord;
  kernel_params[10] = &params->cond;
}

inline void pack_sm120_single_kernel_params(SM120SingleParams* params, void* kernel_params[kSM120SingleParameterCount])
{
  kernel_params[0] = &params->x_tma;
  kernel_params[1] = &params->x_coord;
  kernel_params[2] = &params->w1_tma;
  kernel_params[3] = &params->w2_tma;
  kernel_params[4] = &params->output_tma;
  kernel_params[5] = &params->output_coord;
  kernel_params[6] = &params->cond;
  kernel_params[7] = &params->rows;
  kernel_params[8] = &params->atoms;
  kernel_params[9] = &params->num_tiles;
  kernel_params[10] = &params->atom_tiles;
  kernel_params[11] = &params->is_sample_aligned;
  kernel_params[12] = &params->fdm_atoms;
  kernel_params[13] = &params->fdm_samples;
}

inline void pack_sm120_stage0_kernel_params(SM120Stage0Params* params, void* kernel_params[kSM120Stage0ParameterCount])
{
  kernel_params[0] = &params->a;
  kernel_params[1] = &params->cond;
  kernel_params[2] = &params->u;
  kernel_params[3] = &params->rows;
  kernel_params[4] = &params->atoms;
  kernel_params[5] = &params->fdm_atoms;
}

inline void pack_sm120_stage1_kernel_params(SM120Stage1Params* params, void* kernel_params[kSM120Stage1ParameterCount])
{
  kernel_params[0] = &params->u_tma;
  kernel_params[1] = &params->u_coord;
  kernel_params[2] = &params->w1_tma;
  kernel_params[3] = &params->h_tma;
  kernel_params[4] = &params->h_coord;
  kernel_params[5] = &params->tiles_m;
  kernel_params[6] = &params->tiles_n;
  kernel_params[7] = &params->k_blocks;
  kernel_params[8] = &params->total_tiles;
  kernel_params[9] = &params->fdm_m;
}

inline void pack_sm120_stage2_kernel_params(SM120Stage2Params* params, void* kernel_params[kSM120Stage2ParameterCount])
{
  kernel_params[0] = &params->h_tma;
  kernel_params[1] = &params->h_coord;
  kernel_params[2] = &params->w2_tma;
  kernel_params[3] = &params->output_tma;
  kernel_params[4] = &params->output_coord;
  kernel_params[5] = &params->residual;
  kernel_params[6] = &params->cond;
  kernel_params[7] = &params->rows;
  kernel_params[8] = &params->tiles_m;
  kernel_params[9] = &params->tiles_n;
  kernel_params[10] = &params->k_blocks;
  kernel_params[11] = &params->total_tiles;
  kernel_params[12] = &params->fdm_m;
  kernel_params[13] = &params->fdm_atoms;
}

/* The driver takes one pointer per parameter, so host struct padding is irrelevant; only each parameter's width must
 * match the CUBIN.
 */
static_assert(std::is_standard_layout_v<SM100Params>);
static_assert(std::is_standard_layout_v<SM120SingleParams>);
static_assert(std::is_standard_layout_v<SM120Stage0Params>);
static_assert(std::is_standard_layout_v<SM120Stage1Params>);
static_assert(std::is_standard_layout_v<SM120Stage2Params>);
static_assert(sizeof(FastDivmod) == 12 && alignof(FastDivmod) == 4);
static_assert(sizeof(SM100TiledMmaDescriptor) == 64 && alignof(SM100TiledMmaDescriptor) == 1);
static_assert(sizeof(SM100Params::x_tma) == 128 && sizeof(SM100Params::output_tma) == 128);
static_assert(sizeof(SM100Params::x_coord) == 4 && sizeof(SM100Params::output_coord) == 4);
static_assert(sizeof(SM100Params::residual) == 24 && sizeof(SM100Params::output) == 24);
static_assert(sizeof(SM100Params::cond) == 24);
static_assert(sizeof(SM120SingleParams::cond) == 16);
static_assert(sizeof(SM120Stage0Params::a) == 16 && sizeof(SM120Stage0Params::cond) == 16);
static_assert(sizeof(SM120Stage0Params::u) == 16);
static_assert(sizeof(SM120Stage2Params::residual) == 16 && sizeof(SM120Stage2Params::cond) == 16);

} // namespace bioir::cutedsl::conditioned_transition_mlp::abi

namespace bioir::cutedsl::conditioned_transition_mlp
{

enum class DType : std::uint8_t
{
  kBFloat16,
};

/* Launch fields generated with the corresponding CUBIN. */
struct KernelSpec
{
  std::int32_t target_sm;
  std::int32_t kernel_sm;
  std::int32_t width;
  std::int32_t hidden;
  bool is_three_way;
  bool cond_stage;
  std::uint32_t samples;
  std::uint32_t tile_m;
  std::uint32_t tile_atoms;
  std::uint32_t num_threads;
  std::uint32_t stage;
  std::uint32_t variant;
  std::uint32_t tile_n;
  std::uint32_t tile_k;
  std::uint32_t blocks_per_sm;
  bool is_persistent;
};

struct KernelConfig
{
  KernelSpec spec;
  DType dtype;
  EmbeddedCubinImage cubin;
  embedded::CubinImage const* embedded_image;
};

inline std::uint32_t dynamic_smem_bytes(KernelConfig const& config)
{
  if (config.spec.kernel_sm == 120 && config.spec.stage == 1)
    return config.cubin.dynamic_smem_bytes;
  if (config.cubin.dynamic_smem_bytes == 0)
    throw std::invalid_argument("conditioned transition MLP CUBIN has no dynamic shared-memory metadata");
  return config.cubin.dynamic_smem_bytes;
}

/* For single-kernel images (stage == 0): x, w1, w2, cond, output.
 * For SM120 wide-width stages:
 *   stage == 1 (Stage 0): x = a, cond, output = u.
 *   stage == 2 (Stage 1): x = u, w1, output = h.
 *   stage == 3 (Stage 2): x = h, w2, residual = a, cond, output = out.
 */
struct LaunchParams
{
  Tensor2View x;
  Tensor2View w1;
  Tensor2View w2;
  Tensor2View cond;
  Tensor2View output;
  Tensor2View residual;
  std::uint64_t stream{};
};

std::vector<KernelSpec> kernel_specs();

KernelConfig make_kernel_config(
  std::int32_t target_sm,
  DType dtype,
  std::int32_t width,
  std::int32_t hidden,
  bool is_three_way,
  bool cond_stage,
  std::int32_t samples,
  std::uint32_t stage = 0,
  std::uint32_t variant = 0);

void launch(KernelConfig const& config, LaunchParams const& params);

} // namespace bioir::cutedsl::conditioned_transition_mlp

#endif /* BIOIR_CPP_KERNELS_CUTEDSL_CONDITIONED_TRANSITION_MLP_LAUNCHER_H_ */
