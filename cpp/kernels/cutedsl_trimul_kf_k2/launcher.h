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

/* TriMul KF K2 CUBIN configuration, device ABIs, and launcher interface. */

#ifndef BIOIR_CPP_KERNELS_CUTEDSL_TRIMUL_KF_K2_LAUNCHER_H_
#define BIOIR_CPP_KERNELS_CUTEDSL_TRIMUL_KF_K2_LAUNCHER_H_

#include "cubin_runtime.h"
#include "cutedsl_launch_utils.h"
#include "cutedsl_tensor_abi.h"

#include <cuda.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace bioir::cutedsl::trimul_kf_k2::embedded
{
struct CubinImage;
}

/* Hopper device ABI trimul_kf_k2_sm90_v1, read from EIATTR_KPARAM_INFO for variant K2_0:
 *
 *   ord  0  0x030  0x80  a_tma          CUtensorMap
 *   ord  1  0x0b0  0x0c  a_coord        CoordTensorS3   (n, n, l)
 *   ord  2  0x0f0  0x80  b_tma          CUtensorMap
 *   ord  3  0x170  0x0c  b_coord        CoordTensorS3   (n, n, l)
 *   ord  4  0x1b0  0x80  prod_tma       CUtensorMap
 *   ord  5  0x230  0x0c  prod_coord     CoordTensorS3   (n, n, l)
 *   ord  6  0x23c  0x01  tiled_mma      std::uint8_t
 *   ord  7  0x23d  0x01  tiled_mma_out  std::uint8_t
 *   ord  8  0x240  0x04  m_clusters     std::int32_t
 *   ord  9  0x244  0x04  n_tiles        std::int32_t
 *   ord 10  0x248  0x04  work_units     std::int32_t
 *   ord 11  0x250  0x08  counter        std::uint64_t   (dynamic images only)
 *
 * K2_2 lowers the same bank. A dynamic image of K2_0 or K2_2 claims its work units from a global
 * int32 counter. E4M3 K2_0 takes the product scale (cute_tensor_s1_d0_t, fp32 [D]) after any
 * counter. Its a and b maps read K-major bytes for either direction, with 128 entries per
 * contraction block. K2_1 has a single MMA token and ends with
 * its row-tile count and total tile count (m_tiles, num_tiles) instead of the cluster schedule.
 * Each 0x80 TMA slot
 * carries CuTe DSL 4.5.2's 0x40-byte non-executable CopyAtom payload followed by zero padding:
 * loads of a and b, one of them multicast across a 2-CTA cluster when the image clusters, and
 * the store of prod.
 */
namespace bioir::cutedsl::trimul_kf_k2::abi
{

struct SM90Params
{
  CUtensorMap a_tma;
  CoordTensorS3 a_coord;
  CUtensorMap b_tma;
  CoordTensorS3 b_coord;
  CUtensorMap prod_tma;
  CoordTensorS3 prod_coord;
  std::uint8_t tiled_mma;
  std::uint8_t tiled_mma_out;
  /* K2_0 and K2_2: m_clusters, column clusters, work_units. K2_1: m_tiles, num_tiles, and the
   * third unused.
   */
  std::int32_t schedule[3];
  /* Dynamic images: global address of the int32 work counter. */
  std::uint64_t counter;
  /* K2_0 with E4M3 planes takes the fp32 product scale last. */
  cute_tensor_s1_d0_t scale;
};

constexpr std::size_t sm90_parameter_count(std::int32_t kernel_variant, bool dynamic = false, bool scaled = false)
{
  return (kernel_variant == 1 ? 9U : dynamic ? 12U : 11U) + (scaled ? 1U : 0U);
}

inline constexpr std::size_t kSM90MaxParameterCount = 13;

/* params and kernel_params must stay alive until the launch call returns. */
inline std::size_t pack_sm90_kernel_params(
  SM90Params* params,
  std::int32_t kernel_variant,
  bool dynamic,
  void* kernel_params[kSM90MaxParameterCount],
  bool scaled = false)
{
  std::size_t count = 0;
  kernel_params[count++] = &params->a_tma;
  kernel_params[count++] = &params->a_coord;
  kernel_params[count++] = &params->b_tma;
  kernel_params[count++] = &params->b_coord;
  kernel_params[count++] = &params->prod_tma;
  kernel_params[count++] = &params->prod_coord;
  kernel_params[count++] = &params->tiled_mma;
  if (kernel_variant != 1)
    kernel_params[count++] = &params->tiled_mma_out;
  std::size_t const schedule_count = kernel_variant == 1 ? 2U : 3U;
  for (std::size_t index = 0; index < schedule_count; ++index)
    kernel_params[count++] = &params->schedule[index];
  if (dynamic)
    kernel_params[count++] = &params->counter;
  if (scaled)
    kernel_params[count++] = &params->scale;
  return count;
}

/* The driver takes one pointer per parameter, so host struct padding is irrelevant; only each
 * parameter's width must match the CUBIN.
 */
static_assert(std::is_standard_layout_v<SM90Params>);
static_assert(sizeof(CUtensorMap) == 0x80 && alignof(CUtensorMap) >= 64);
static_assert(sizeof(SM90Params::a_coord) == 0x0c, "unexpected trimul KF K2 coordinate width");
static_assert(sizeof(SM90Params::tiled_mma) == 0x01, "unexpected trimul KF K2 MMA token width");
static_assert(sizeof(SM90Params::schedule[0]) == 0x04, "unexpected trimul KF K2 schedule width");
static_assert(sizeof(SM90Params::scale) == 0x10, "unexpected trimul KF K2 scale width");
static_assert(sizeof(SM90Params::counter) == 0x08, "unexpected trimul KF K2 counter width");
static_assert(sm90_parameter_count(0) == 11U && sm90_parameter_count(1) == 9U && sm90_parameter_count(2) == 11U);
static_assert(sm90_parameter_count(0, true, true) == kSM90MaxParameterCount);
static_assert(sm90_parameter_count(0, true) == 12U && sm90_parameter_count(2, true) == 12U);

/* Blackwell device ABI trimul_kf_k2_sm100_v1, read from EIATTR_KPARAM_INFO. Every variant opens with
 *
 *   ord  0  0x000  0x03  tiled_mma      SM100TiledMma
 *   ord  1  0x040  0x80  a_tma          CUtensorMap
 *   ord  2  0x0c0  0x0c  a_coord        CoordTensorS3   (n, n, l)
 *   ord  3  0x100  0x80  b_tma          CUtensorMap
 *   ord  4  0x180  0x0c  b_coord        CoordTensorS3   (n, n, l)
 *   ord  5  0x1c0  0x80  prod_tma       CUtensorMap
 *   ord  6  0x240  0x0c  prod_coord     CoordTensorS3   (n, n, l)
 *
 * then K2_B0 (11 parameters): n, tiles_m and tiles_n as CuTe FastDivmodDivisors (12 bytes each),
 * work_units. K2_B1 (13): m_clusters, n_clusters, work_units, l, and its tile scheduler's problem shape,
 * whose one dynamic extent is the launch's grid.x (static and cluster-launch-control schedules alike). CuTeDSL 4.8
 * extracts that scheduler and then its fallback, which is the same object, so grid.x is a kernel parameter twice;
 * pass it again. A 4.5 cubin declares it once (12 parameters) and the driver ignores the extra pointer. K2_B2 (22): n,
 * main_m, work_units, the atoms and coordinates of b's narrow tail (b_tail), a's narrow tail (a_tail), b loaded as an A
 * operand (b_as_a) and the transposed product store (prod_t), then use, km, jm and the narrow tiled MMA's token. Every
 * TMA slot carries CuTe DSL 4.5.2's tagged Blackwell atom (finalize_sm100_tma_atom); the MMA tokens are runtime state
 * passed as zeros (SM100TiledMmaToken).
 */
using SM100TiledMma = bioir::cutedsl::SM100TiledMmaToken;

/* CuTe's FastDivmodDivisor: the quotient is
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
  SM100TiledMma tiled_mma;
  CUtensorMap a_tma;
  CUtensorMap b_tma;
  CUtensorMap prod_tma;
  CoordTensorS3 coord;
  std::int32_t n;
  FastDivmod tiles_m;
  FastDivmod tiles_n;
  std::int32_t m_clusters;
  std::int32_t n_clusters;
  std::int32_t main_m;
  std::int32_t work_units;
  std::int32_t l;
  std::int32_t grid_x;
  CUtensorMap b_tail_tma;
  CUtensorMap a_tail_tma;
  CUtensorMap b_as_a_tma;
  CUtensorMap prod_t_tma;
  std::int32_t use;
  std::int32_t km;
  std::int32_t jm;
  SM100TiledMma tiled_mma_n;
  /* K2_B1 with E4M3 planes takes the fp32 product scale last. */
  cute_tensor_s1_d0_t scale;
};

constexpr std::size_t sm100_parameter_count(std::int32_t kernel_variant, bool scaled = false)
{
  return (kernel_variant == 0 ? 11U : kernel_variant == 1 ? 13U : 22U) + (scaled ? 1U : 0U);
}

inline constexpr std::size_t kSM100MaxParameterCount = 22;

/* params and kernel_params must stay alive until the launch call returns. Every (n, n, l) operand and
 * the transposed product share one coordinate extent.
 */
inline std::size_t pack_sm100_kernel_params(
  SM100Params* params, std::int32_t kernel_variant, void* kernel_params[kSM100MaxParameterCount], bool scaled = false)
{
  std::size_t count = 0;
  kernel_params[count++] = &params->tiled_mma;
  kernel_params[count++] = &params->a_tma;
  kernel_params[count++] = &params->coord;
  kernel_params[count++] = &params->b_tma;
  kernel_params[count++] = &params->coord;
  kernel_params[count++] = &params->prod_tma;
  kernel_params[count++] = &params->coord;
  if (kernel_variant == 0)
  {
    kernel_params[count++] = &params->n;
    kernel_params[count++] = &params->tiles_m;
    kernel_params[count++] = &params->tiles_n;
    kernel_params[count++] = &params->work_units;
  }
  else if (kernel_variant == 1)
  {
    kernel_params[count++] = &params->m_clusters;
    kernel_params[count++] = &params->n_clusters;
    kernel_params[count++] = &params->work_units;
    kernel_params[count++] = &params->l;
    kernel_params[count++] = &params->grid_x;
    kernel_params[count++] = &params->grid_x;
    if (scaled)
      kernel_params[count++] = &params->scale;
  }
  else
  {
    kernel_params[count++] = &params->n;
    kernel_params[count++] = &params->main_m;
    kernel_params[count++] = &params->work_units;
    kernel_params[count++] = &params->b_tail_tma;
    kernel_params[count++] = &params->coord;
    kernel_params[count++] = &params->a_tail_tma;
    kernel_params[count++] = &params->coord;
    kernel_params[count++] = &params->b_as_a_tma;
    kernel_params[count++] = &params->coord;
    kernel_params[count++] = &params->prod_t_tma;
    kernel_params[count++] = &params->coord;
    kernel_params[count++] = &params->use;
    kernel_params[count++] = &params->km;
    kernel_params[count++] = &params->jm;
    kernel_params[count++] = &params->tiled_mma_n;
  }
  return count;
}

static_assert(std::is_standard_layout_v<SM100Params>);
static_assert(sizeof(SM100TiledMma) == 64 && alignof(SM100TiledMma) == 1);
static_assert(sizeof(FastDivmod) == 0x0c && alignof(FastDivmod) == 4);
static_assert(
  offsetof(FastDivmod, multiplier) == 4 && offsetof(FastDivmod, shift_right_1) == 8
  && offsetof(FastDivmod, shift_right_2) == 9);
static_assert(sizeof(CoordTensorS3) == 0x0c);
static_assert(sizeof(SM100Params::scale) == 0x10, "unexpected trimul KF K2 SM100 scale width");
static_assert(
  sm100_parameter_count(0) == 11U && sm100_parameter_count(1) == 13U && sm100_parameter_count(1, true) == 14U
  && sm100_parameter_count(2) == kSM100MaxParameterCount);

/* trimul_kf_k2_sm120_v1, identical for both tiles and both directions. CuTeDSL 4.8 ELF KPARAM_INFO:
 *   offset      size     argument
 *   0x000/0x080 128/12   A non-executable TMA load, (n,n,l)
 *   0x0c0/0x140 128/12   B non-executable TMA load, (n,n,l)
 *   0x180/0x200 128/12   product non-executable TMA store, (n,n,l)
 *   0x20c..218    4      l, row tiles, column tiles, k blocks
 *   0x21c/0x228  12      fast divmod by tiles per plane, then by row tiles
 *   0x234         4      total tiles
 *   0x238        16      scale (cute_tensor_s1_d0_t, fp32 [D], E4M3 only)
 *   0x248        12      fast divmod by D (E4M3 only)
 * No warp-MMA or static shared-layout token survives lowering. CUDA graph parameter captures
 * show each atom uses the low 64 bytes, with the same descriptor tags as the SM90 helper.
 */
struct SM120Params
{
  CUtensorMap a_tma, b_tma, prod_tma;
  CoordTensorS3 coord;
  std::int32_t l, tiles_m, tiles_n, k_blocks;
  FastDivmod div_plane, div_m;
  std::int32_t total_tiles;
  cute_tensor_s1_d0_t scale;
  FastDivmod div_d;
};

constexpr std::size_t sm120_parameter_count(bool scaled = false)
{
  return scaled ? 15U : 13U;
}

inline constexpr std::size_t kSM120MaxParameterCount = 15;

inline std::size_t pack_sm120_kernel_params(SM120Params* p, bool scaled, void* kernel_params[kSM120MaxParameterCount])
{
  std::size_t count = 0;
  kernel_params[count++] = &p->a_tma;
  kernel_params[count++] = &p->coord;
  kernel_params[count++] = &p->b_tma;
  kernel_params[count++] = &p->coord;
  kernel_params[count++] = &p->prod_tma;
  kernel_params[count++] = &p->coord;
  kernel_params[count++] = &p->l;
  kernel_params[count++] = &p->tiles_m;
  kernel_params[count++] = &p->tiles_n;
  kernel_params[count++] = &p->k_blocks;
  kernel_params[count++] = &p->div_plane;
  kernel_params[count++] = &p->div_m;
  kernel_params[count++] = &p->total_tiles;
  if (scaled)
  {
    kernel_params[count++] = &p->scale;
    kernel_params[count++] = &p->div_d;
  }
  return count;
}

static_assert(std::is_standard_layout_v<SM120Params> && sizeof(SM120Params::l) == 0x04);
static_assert(sizeof(SM120Params::scale) == 0x10 && sizeof(SM120Params::div_d) == 0x0c);
static_assert(sm120_parameter_count(false) == 13U && sm120_parameter_count(true) == kSM120MaxParameterCount);

} // namespace bioir::cutedsl::trimul_kf_k2::abi

namespace bioir::cutedsl::trimul_kf_k2
{

enum class DType : std::uint8_t
{
  kBFloat16,
};

/* Launch fields generated with the corresponding CUBIN. On SM90 (kernel_sm 90) it runs the configs'
 * K2_<kernel_variant> on 128 x tile_n output tiles. K2_0 clusters cluster_m CTAs along M and K2_2 along
 * N; both overlap each tile's stores with the next tile's first defer_kmin k-blocks, split their
 * epilogue per warpgroup under split_epi, and under dynamic claim their work units from a counter
 * instead of a static round-robin. K2_1 clusters along N at tile_n 192.
 *
 * On SM100 and SM103 (kernel_sm 100) kernel_variant 0, 1 and 2 are K2_B0, K2_B1 and K2_B2, writing a
 * dense product. tile_m is 256 on a CTA pair (cluster_m 2), cluster_n the CTAs or pairs per cluster
 * along N, clc whether K2_B1 schedules by cluster launch control, and tail_w K2_B2's tail width.
 *
 * SM90 K2_0 reads E4M3 planes when ab_e4m3 is set and rescales each product channel.
 *
 * Each SM120 variant runs a single-CTA warp-MMA tile. Its dispatch key includes its complete tile shape,
 * stage counts, warp shape, blocks per SM and epilogue width, as well as direction.
 */
struct KernelSpec
{
  std::int32_t target_sm;
  std::int32_t kernel_sm;
  bool outgoing;
  std::int32_t kernel_variant;
  std::uint32_t tile_m;
  std::uint32_t tile_n;
  std::uint32_t cluster_m;
  std::uint32_t defer_kmin;
  bool split_epi;
  std::uint32_t num_threads;
  bool dynamic;
  std::uint32_t cluster_n;
  bool clc;
  std::uint32_t tail_w;
  std::uint32_t tile_k;
  std::uint32_t stages;
  std::uint32_t warp_m;
  std::uint32_t warp_n;
  std::uint32_t blocks_per_sm;
  std::uint32_t epi_n;
  std::uint32_t epi_stages;
  bool ab_e4m3;
  std::uint32_t group_m;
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
  if (config.cubin.dynamic_smem_bytes == 0)
    throw std::invalid_argument("trimul KF K2 CUBIN has no dynamic shared-memory metadata");
  return config.cubin.dynamic_smem_bytes;
}

/* a, b and prod are flat, channel-major buffers holding l = B * D matrices of n x n. For logical operands A and B,
 * the outgoing contraction sums A[l, i, k] * B[l, j, k] over k. Incoming sums A[l, k, i] * B[l, k, j].
 * BF16 inputs follow the logical layout. With ab_e4m3, both directions read k contiguously. For incoming E4M3,
 * the caller must transpose both planes before launch so a[l, i, k] holds A[l, k, i] and b[l, j, k] holds B[l, k, j].
 * The rows of a and b sit ab_pitch elements apart and their matrices ab_plane apart, counted in elements of the
 * input type (one byte for E4M3). The rows of the BF16 product sit
 * prod_pitch apart and its matrices prod_plane apart (n and n * n for a dense product). The kernel
 * writes the first n columns of every prod row. A dynamic image claims its work from counter, int32
 * words on the launch's device: zero before the launch and zero again after it, so launches sharing one
 * must be stream-ordered. Static images ignore it. An ab_e4m3 image takes scale, fp32 [D] with D dividing l:
 * prod[l] is scale[l % D] times the contraction of the stored planes. Other images take none.
 */
struct LaunchParams
{
  FlatTensorView a;
  FlatTensorView b;
  FlatTensorView prod;
  std::int32_t n{};
  std::int32_t l{};
  std::int64_t ab_pitch{};
  std::int64_t ab_plane{};
  std::int64_t prod_pitch{};
  std::int64_t prod_plane{};
  FlatTensorView counter;
  FlatTensorView scale;
  std::uint64_t stream{};
};

std::vector<KernelSpec> kernel_specs();

KernelConfig make_kernel_config(
  std::int32_t target_sm,
  DType dtype,
  bool outgoing,
  std::int32_t kernel_variant,
  std::uint32_t tile_n,
  std::uint32_t cluster_m,
  std::uint32_t defer_kmin,
  bool split_epi,
  bool dynamic = false,
  std::uint32_t cluster_n = 0,
  bool clc = false,
  std::uint32_t tail_w = 0,
  bool ab_e4m3 = false);

KernelConfig make_sm120_kernel_config(
  std::int32_t target_sm,
  DType dtype,
  bool outgoing,
  std::int32_t kernel_variant,
  std::uint32_t tile_m,
  std::uint32_t tile_n,
  std::uint32_t tile_k,
  std::uint32_t stages,
  std::uint32_t warp_m,
  std::uint32_t warp_n,
  std::uint32_t blocks_per_sm,
  std::uint32_t epi_n,
  std::uint32_t epi_stages,
  bool ab_e4m3 = false,
  std::uint32_t group_m = 1);

void launch(KernelConfig const& config, LaunchParams const& params);

} // namespace bioir::cutedsl::trimul_kf_k2

#endif /* BIOIR_CPP_KERNELS_CUTEDSL_TRIMUL_KF_K2_LAUNCHER_H_ */
