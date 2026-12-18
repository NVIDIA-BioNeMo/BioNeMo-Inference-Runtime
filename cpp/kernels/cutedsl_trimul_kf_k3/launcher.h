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

/* TriMul KF K3 CUBIN configuration, device ABIs, and launcher interface. */

#ifndef BIOIR_CPP_KERNELS_CUTEDSL_TRIMUL_KF_K3_LAUNCHER_H_
#define BIOIR_CPP_KERNELS_CUTEDSL_TRIMUL_KF_K3_LAUNCHER_H_

#include "cubin_runtime.h"
#include "cutedsl_launch_utils.h"
#include "cutedsl_tensor_abi.h"

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace bioir::cutedsl::trimul_kf_k3::embedded
{
struct CubinImage;
}

/* Hopper device ABI trimul_kf_k3_sm90_v2 of the streaming variants, read from EIATTR_KPARAM_INFO for
 * an image that reads K1's row statistics, with the fused residual (a pitched image's coordinates
 * below):
 *
 *   ord  0  0x030  0x80  prod_tma    CUtensorMap
 *   ord  1  0x0b0  0x08  prod_coord  CoordTensorS2   (N * N, B)
 *   ord  2  0x0f0  0x80  x_tma       CUtensorMap
 *   ord  3  0x170  0x04  x_coord     CoordTensorS1   rows
 *   ord  4  0x1b0  0x80  w_out_tma   CUtensorMap
 *   ord  5  0x230  0x80  w_gate_tma  CUtensorMap
 *   ord  6  0x2b0  0x80  output_tma  CUtensorMap
 *   ord  7  0x330  0x04  output_coord CoordTensorS1  rows
 *   ord  8  0x338  0x08  vec         cute_tensor_s0_d0_t
 *   ord  9  0x340  0x10  stats       cute_tensor_s1_d0_t  (extent = rows)
 *   ord 10  0x350  0x10  seqlen      cute_tensor_s1_d0_t
 *   ord 11  0x360  0x01  mma_p       std::uint8_t
 *   ord 12  0x361  0x01  mma_x       std::uint8_t
 *   ord 13  0x364  0x04  n           std::int32_t
 *   ord 14  0x368  0x04  num_tiles   std::int32_t
 *   ord 15  0x36c  0x04  eps         float
 *   ord 16  0x370  0x04  rows        std::int32_t
 *
 * An image that re-reduces the row statistics (reads_stats false) has no stats; without the fused
 * residual, seqlen is absent; the remaining ordinals shift down. The weights have static shapes, so their coordinate
 * tensors lower to no parameter. Each 0x80 TMA slot carries CuTe DSL 4.5.2's 0x40-byte
 * non-executable CopyAtom payload followed by zero padding: plain loads of prod, x and the weights,
 * and one store of the output.
 */
namespace bioir::cutedsl::trimul_kf_k3::abi
{

struct SM90Params
{
  CUtensorMap prod_tma;
  CoordTensorS2 prod_coord;
  CoordTensorS3 prod_rows_coord;
  CUtensorMap x_tma;
  CoordTensorS1 x_coord;
  CoordTensorS2 x_rows_coord;
  CUtensorMap w_out_tma;
  CUtensorMap w_gate_tma;
  CUtensorMap output_tma;
  CoordTensorS1 output_coord;
  CoordTensorS2 output_rows_coord;
  cute_tensor_s0_d0_t vec;
  cute_tensor_s1_d0_t stats;
  cute_tensor_s1_d0_t seqlen;
  std::uint8_t mma_p;
  std::uint8_t mma_x;
  std::int32_t n;
  std::int32_t num_tiles;
  float eps;
  std::int32_t rows;
};

constexpr std::size_t sm90_parameter_count(bool reads_stats, bool residual)
{
  return 15U + (reads_stats ? 1U : 0U) + (residual ? 1U : 0U);
}

inline constexpr std::size_t kSM90MaxParameterCount = sm90_parameter_count(true, true);

/* params and kernel_params must stay alive until the launch call returns. */
inline std::size_t pack_sm90_kernel_params(
  SM90Params* params, bool reads_stats, bool residual, bool pitched, void* kernel_params[kSM90MaxParameterCount])
{
  std::size_t count = 0;
  kernel_params[count++] = &params->prod_tma;
  kernel_params[count++] = pitched ? static_cast<void*>(&params->prod_rows_coord) : &params->prod_coord;
  kernel_params[count++] = &params->x_tma;
  kernel_params[count++] = pitched ? static_cast<void*>(&params->x_rows_coord) : &params->x_coord;
  kernel_params[count++] = &params->w_out_tma;
  kernel_params[count++] = &params->w_gate_tma;
  kernel_params[count++] = &params->output_tma;
  kernel_params[count++] = pitched ? static_cast<void*>(&params->output_rows_coord) : &params->output_coord;
  kernel_params[count++] = &params->vec;
  if (reads_stats)
    kernel_params[count++] = &params->stats;
  if (residual)
    kernel_params[count++] = &params->seqlen;
  kernel_params[count++] = &params->mma_p;
  kernel_params[count++] = &params->mma_x;
  kernel_params[count++] = &params->n;
  kernel_params[count++] = &params->num_tiles;
  kernel_params[count++] = &params->eps;
  kernel_params[count++] = &params->rows;
  return count;
}

/* The driver takes one pointer per parameter, so host struct padding is irrelevant; only each
 * parameter's width must match the CUBIN.
 */
static_assert(std::is_standard_layout_v<SM90Params>);
static_assert(sizeof(CUtensorMap) == 0x80 && alignof(CUtensorMap) >= 64);
static_assert(sizeof(SM90Params::prod_coord) == 0x08, "unexpected trimul KF K3 product-coordinate width");
static_assert(sizeof(SM90Params::x_coord) == 0x04, "unexpected trimul KF K3 row-coordinate width");
static_assert(sizeof(SM90Params::vec) == 0x08, "unexpected trimul KF K3 vec width");
static_assert(sizeof(SM90Params::stats) == 0x10, "unexpected trimul KF K3 stats width");
static_assert(sizeof(SM90Params::seqlen) == 0x10, "unexpected trimul KF K3 seqlen width");
static_assert(sizeof(SM90Params::mma_p) == 0x01, "unexpected trimul KF K3 MMA token width");
static_assert(sizeof(SM90Params::eps) == 0x04, "unexpected trimul KF K3 eps width");
static_assert(sm90_parameter_count(false, false) == 15U && sm90_parameter_count(true, true) == 17U);

/* A pitched streaming image (spec pitched) reads the product at a row pitch past N, tiled per row: its
 * product map walks (N, D, N, B), (j, channel, i, b), and its x and output maps (N, C, B * N),
 * (j, k, b * N + i), so prod_coord takes three extents and x_coord and output_coord two
 * (prod_rows_coord, x_rows_coord, output_rows_coord), moving every later ordinal up. num_tiles counts
 * tile_m-column chunks of every pair row.
 */

/* Hopper device ABI trimul_kf_k3_sm90_resident_v1 of the weights-resident variants, which keep each
 * CTA's 128-column tile of the weights resident and store their output from registers, read from
 * EIATTR_KPARAM_INFO with the fused residual:
 *
 *   ord  0  0x030  0x80  prod_tma    CUtensorMap
 *   ord  1  0x0b0  0x08  prod_coord  CoordTensorS2   (N * N, B)
 *   ord  2  0x0f0  0x80  x_tma       CUtensorMap
 *   ord  3  0x170  0x04  x_coord     CoordTensorS1   rows
 *   ord  4  0x1b0  0x80  w_out_tma   CUtensorMap
 *   ord  5  0x230  0x80  w_gate_tma  CUtensorMap
 *   ord  6  0x2b0  0x08  vec         cute_tensor_s0_d0_t
 *   ord  7  0x2b8  0x10  stats       cute_tensor_s1_d0_t
 *   ord  8  0x2c8  0x10  seqlen      cute_tensor_s1_d0_t
 *   ord  9  0x2d8  0x10  output      cute_tensor_s1_d0_t
 *   ord 10  0x2e8  0x01  mma_p       std::uint8_t
 *   ord 11  0x2e9  0x01  mma_x       std::uint8_t
 *   ord 12  0x2ec  0x04  n           std::int32_t
 *   ord 13  0x2f0  0x04  rows        std::int32_t
 *   ord 14  0x2f4  0x04  num_slabs   std::int32_t   128-row slabs
 *   ord 15  0x2f8  0x04  eps         float
 *
 * Without the fused residual, seqlen is absent. The kernel takes only the address of output, and
 * indexes stats (padded per batch item to whole 128-row tiles, as K1 writes them) and seqlen without
 * reading their extents.
 *
 * A pitched image (spec pitched) reads the product at a row pitch past N, tiled per row: its product
 * map walks (N, D, N, B), (j, channel, i, b), and its x map (N, C, B * N), (j, k, b * N + i), so the
 * two coordinates take three and two extents (prod_rows_coord, x_rows_coord; 0x0c and 0x08 bytes)
 * and every later ordinal moves up by 4 bytes. num_slabs counts pairs of 64-column row chunks.
 */
struct SM90ResidentParams
{
  CUtensorMap prod_tma;
  CoordTensorS2 prod_coord;
  CoordTensorS3 prod_rows_coord;
  CUtensorMap x_tma;
  CoordTensorS1 x_coord;
  CoordTensorS2 x_rows_coord;
  CUtensorMap w_out_tma;
  CUtensorMap w_gate_tma;
  cute_tensor_s0_d0_t vec;
  cute_tensor_s1_d0_t stats;
  cute_tensor_s1_d0_t seqlen;
  cute_tensor_s1_d0_t output;
  std::uint8_t mma_p;
  std::uint8_t mma_x;
  std::int32_t n;
  std::int32_t rows;
  std::int32_t num_slabs;
  float eps;
};

constexpr std::size_t sm90_resident_parameter_count(bool residual)
{
  return 15U + (residual ? 1U : 0U);
}

inline constexpr std::size_t kSM90ResidentMaxParameterCount = sm90_resident_parameter_count(true);

/* params and kernel_params must stay alive until the launch call returns. */
inline std::size_t pack_sm90_resident_kernel_params(
  SM90ResidentParams* params, bool residual, bool pitched, void* kernel_params[kSM90ResidentMaxParameterCount])
{
  std::size_t count = 0;
  kernel_params[count++] = &params->prod_tma;
  kernel_params[count++] = pitched ? static_cast<void*>(&params->prod_rows_coord) : &params->prod_coord;
  kernel_params[count++] = &params->x_tma;
  kernel_params[count++] = pitched ? static_cast<void*>(&params->x_rows_coord) : &params->x_coord;
  kernel_params[count++] = &params->w_out_tma;
  kernel_params[count++] = &params->w_gate_tma;
  kernel_params[count++] = &params->vec;
  kernel_params[count++] = &params->stats;
  if (residual)
    kernel_params[count++] = &params->seqlen;
  kernel_params[count++] = &params->output;
  kernel_params[count++] = &params->mma_p;
  kernel_params[count++] = &params->mma_x;
  kernel_params[count++] = &params->n;
  kernel_params[count++] = &params->rows;
  kernel_params[count++] = &params->num_slabs;
  kernel_params[count++] = &params->eps;
  return count;
}

static_assert(std::is_standard_layout_v<SM90ResidentParams>);
static_assert(sizeof(SM90ResidentParams::prod_rows_coord) == 0x0c, "unexpected trimul KF K3 per-row product width");
static_assert(sizeof(SM90ResidentParams::x_rows_coord) == 0x08, "unexpected trimul KF K3 per-row x width");
static_assert(sizeof(SM90ResidentParams::output) == 0x10, "unexpected trimul KF K3 resident output width");
static_assert(sizeof(SM90ResidentParams::num_slabs) == 0x04, "unexpected trimul KF K3 resident slab-count width");
static_assert(sm90_resident_parameter_count(false) == 15U && sm90_resident_parameter_count(true) == 16U);

/* Blackwell device ABI trimul_kf_k3_sm100_v1, read from EIATTR_KPARAM_INFO for K3_B0 with the fused
 * residual:
 *
 *   ord  0  0x000  0x03  mma_p         SM100TiledMma
 *   ord  1  0x003  0x03  mma_x         SM100TiledMma
 *   ord  2  0x040  0x80  prod_tma      CUtensorMap
 *   ord  3  0x0c0  0x08  prod_coord    CoordTensorS2   (N * N, B)
 *   ord  4  0x100  0x80  x_tma         CUtensorMap
 *   ord  5  0x180  0x08  x_coord       CoordTensorS2   (N * N, B)
 *   ord  6  0x1c0  0x80  w_out_tma     CUtensorMap
 *   ord  7  0x240  0x80  w_gate_tma    CUtensorMap
 *   ord  8  0x2c0  0x80  output_tma    CUtensorMap
 *   ord  9  0x340  0x08  output_coord  CoordTensorS2   (N * N, B)
 *   ord 10  0x348  0x08  vec           cute_tensor_s0_d0_t
 *   ord 11  0x350  0x10  seqlen        cute_tensor_s1_d0_t
 *   ord 12  0x360  0x04  n             std::int32_t
 *   ord 13  0x364  0x04  tiles_per_batch std::int32_t
 *   ord 14  0x368  0x04  num_tiles     std::int32_t
 *   ord 15  0x36c  0x04  eps           float
 *
 * Without the fused residual seqlen is absent. K3_B2 and K3_B3 lower the same bank. K3_B1 swaps the pairs of
 * MMA tokens, x and the product, and the gate and output folds (mma_x, mma_p, x, product, w_gate, w_out), and
 * passes N * N before n. K3_B1 and K3_B2 count 256-row tiles of CTA pairs. The weights have static shapes, so
 * their coordinate tensors lower to no parameter. Every TMA slot carries CuTe DSL 4.5.2's tagged Blackwell
 * atom (finalize_sm100_tma_atom); the MMA tokens are runtime state passed as
 * zeros (SM100TiledMmaToken).
 */
using SM100TiledMma = bioir::cutedsl::SM100TiledMmaToken;

/* Host backing storage, not a packed device struct. SM100 and SM120 share the five dense tensor maps,
 * coordinates and vector. Only SM120 S1 passes x_epi_tma, and only SM100 passes the MMA tokens.
 */
struct BlackwellParams
{
  SM100TiledMma mma_p;
  SM100TiledMma mma_x;
  CUtensorMap prod_tma;
  CUtensorMap x_tma;
  CUtensorMap x_epi_tma;
  CUtensorMap w_out_tma;
  CUtensorMap w_gate_tma;
  CUtensorMap output_tma;
  CoordTensorS2 coord;
  cute_tensor_s0_d0_t vec;
  cute_tensor_s1_d0_t seqlen;
  std::int32_t nn;
  std::int32_t n;
  std::int32_t tiles_per_batch;
  std::int32_t num_tiles;
  float eps;
};

constexpr std::size_t sm100_parameter_count(std::int32_t kernel_variant, bool residual)
{
  return 15U + (kernel_variant == 1 ? 1U : 0U) + (residual ? 1U : 0U);
}

inline constexpr std::size_t kSM100MaxParameterCount = sm100_parameter_count(1, true);

/* params and kernel_params must stay alive until the launch call returns. The product, x and the output share
 * one coordinate extent.
 */
inline std::size_t pack_sm100_kernel_params(
  BlackwellParams* params, std::int32_t kernel_variant, bool residual, void* kernel_params[kSM100MaxParameterCount])
{
  bool const swapped = kernel_variant == 1;
  std::size_t count = 0;
  kernel_params[count++] = swapped ? &params->mma_x : &params->mma_p;
  kernel_params[count++] = swapped ? &params->mma_p : &params->mma_x;
  kernel_params[count++] = swapped ? &params->x_tma : &params->prod_tma;
  kernel_params[count++] = &params->coord;
  kernel_params[count++] = swapped ? &params->prod_tma : &params->x_tma;
  kernel_params[count++] = &params->coord;
  kernel_params[count++] = swapped ? &params->w_gate_tma : &params->w_out_tma;
  kernel_params[count++] = swapped ? &params->w_out_tma : &params->w_gate_tma;
  kernel_params[count++] = &params->output_tma;
  kernel_params[count++] = &params->coord;
  kernel_params[count++] = &params->vec;
  if (residual)
    kernel_params[count++] = &params->seqlen;
  if (swapped)
    kernel_params[count++] = &params->nn;
  kernel_params[count++] = &params->n;
  kernel_params[count++] = &params->tiles_per_batch;
  kernel_params[count++] = &params->num_tiles;
  kernel_params[count++] = &params->eps;
  return count;
}

static_assert(std::is_standard_layout_v<BlackwellParams>);
static_assert(sizeof(SM100TiledMma) == 64 && alignof(SM100TiledMma) == 1);
static_assert(sizeof(BlackwellParams::coord) == 0x08 && sizeof(BlackwellParams::seqlen) == 0x10);
static_assert(sm100_parameter_count(0, true) == 16U && sm100_parameter_count(1, true) == 17U);

/* trimul_kf_k3_sm120_v1, CuTe DSL 4.8.0. EIATTR_KPARAM_INFO offsets and sizes (hex) for residual S0:
 *
 *  000:80 prod atom    080:08 coord     0c0:80 x atom      140:08 coord
 *  180:80 w_out atom   200:80 w_gate    280:80 output atom 300:08 coord
 *  308:08 vec          310:10 seqlen    320:04 n           324:04 num_tiles    328:04 eps
 *
 * S1 inserts the x epilogue atom and coord after x, even in the non-residual specialization. The weight
 * atoms then start at 240 and 2c0, the output at 340, and vec at 3c8. Removing the residual removes
 * only seqlen. The warp MMA and the weight coordinates are entirely static and occupy no slots.
 * All coordinates are (N*N, B); num_tiles counts row tiles, not CTAs or output column groups.
 */
constexpr std::size_t sm120_parameter_count(std::int32_t kernel_variant, bool residual)
{
  return 12U + (kernel_variant == 1 ? 2U : 0U) + (residual ? 1U : 0U);
}

inline constexpr std::size_t kSM120MaxParameterCount = sm120_parameter_count(1, true);

inline std::size_t pack_sm120_kernel_params(
  BlackwellParams* params, std::int32_t kernel_variant, bool residual, void* kernel_params[kSM120MaxParameterCount])
{
  std::size_t count = 0;
  kernel_params[count++] = &params->prod_tma;
  kernel_params[count++] = &params->coord;
  kernel_params[count++] = &params->x_tma;
  kernel_params[count++] = &params->coord;
  if (kernel_variant == 1)
  {
    kernel_params[count++] = &params->x_epi_tma;
    kernel_params[count++] = &params->coord;
  }
  kernel_params[count++] = &params->w_out_tma;
  kernel_params[count++] = &params->w_gate_tma;
  kernel_params[count++] = &params->output_tma;
  kernel_params[count++] = &params->coord;
  kernel_params[count++] = &params->vec;
  if (residual)
    kernel_params[count++] = &params->seqlen;
  kernel_params[count++] = &params->n;
  kernel_params[count++] = &params->num_tiles;
  kernel_params[count++] = &params->eps;
  return count;
}

static_assert(sizeof(BlackwellParams::vec) == 8 && sizeof(BlackwellParams::x_epi_tma) == 128);
static_assert(sizeof(BlackwellParams::n) == 4 && sizeof(BlackwellParams::num_tiles) == 4);
static_assert(sizeof(BlackwellParams::eps) == 4);
static_assert(sm120_parameter_count(0, false) == 12U && sm120_parameter_count(1, true) == 15U);

} // namespace bioir::cutedsl::trimul_kf_k3::abi

namespace bioir::cutedsl::trimul_kf_k3
{

enum class DType : std::uint8_t
{
  kBFloat16,
};

/* Launch fields generated with the corresponding CUBIN, which runs the configs' K3_<kernel_variant> on SM90
 * (kernel_sm 90), K3_B<kernel_variant> on SM100/SM103/SM107, or K3_S<kernel_variant> on SM120;
 * kernel_variant names the image, and on SM100 also picks the parameter layout and K3_B2's unit-share
 * grid. reads_stats selects K1's row statistics; residual fuses (x + update) * mask; pitched selects
 * a product tiled per row. On SM120 tile_ctas counts the output column groups of a tile_m-row tile:
 * short grids split these over CTAs, long grids process every group in one CTA. blocks_per_sm sizes
 * the persistent grid. An image with the resident launch ABI (trimul_kf_k3_sm90_resident_v1) reads the
 * fold's centred, row-permuted weights and takes every batch item in one launch: its 128-row slabs may
 * straddle batch items.
 */
struct KernelSpec
{
  std::int32_t target_sm;
  std::int32_t kernel_sm;
  std::int32_t C;
  std::int32_t D;
  std::int32_t kernel_variant;
  bool residual;
  bool reads_stats;
  bool pitched;
  std::uint32_t num_threads;
  std::uint32_t tile_m;
  std::uint32_t tile_ctas;
  std::uint32_t blocks_per_sm;
  bool e4m3;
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
    throw std::invalid_argument("trimul KF K3 CUBIN has no dynamic shared-memory metadata");
  return config.cubin.dynamic_smem_bytes;
}

/* K3 operands, all flat: prod is the bf16 channel-major product, dense [nb * D * n * n] or, for a
 * pitched image, nb * D matrices of n rows prod_pitch elements apart and prod_plane apart, the batch
 * items D * prod_plane apart; x and output are [rows * C] with rows = nb * n * n. When KernelSpec::e4m3
 * is false, w_out is the bf16 [C * D] output-projection fold, w_gate_out the bf16 [C * C] gate fold
 * (both centred and row-permuted for a resident image), and vec_out the fp32 [4C] folded bias terms
 * carrying LayerNorm shifts and any output biases. When KernelSpec::e4m3 is true (SM120 dynamic-scale
 * E4M3), w_out and w_gate_out hold 1-byte E4M3 weights and fp32 vec_out [4C] is ordered as
 * [output_scale, output_shift, gate_scale, gate_shift]. Raw views do not encode dtype, so callers must
 * supply weights matching the selected image's KernelSpec::e4m3 flag. stats holds K1's row statistics,
 * read by an image whose spec has reads_stats; seqlen holds one int32 prefix length per (b, i) output
 * row, read with the fused residual alone. output must not alias x: a CTA streams every column of its x
 * rows again for each output column group.
 */
struct LaunchParams
{
  FlatTensorView prod;
  FlatTensorView x;
  Tensor1View w_out;
  Tensor1View w_gate_out;
  Tensor1View vec_out;
  FlatTensorView stats;
  Tensor1View seqlen;
  FlatTensorView output;
  std::int32_t rows{};
  std::int32_t n{};
  std::int32_t nb{};
  float eps{};
  std::int64_t prod_pitch{};
  std::int64_t prod_plane{};
  std::uint64_t stream{};
};

std::vector<KernelSpec> kernel_specs();

KernelConfig make_kernel_config(
  std::int32_t target_sm,
  DType dtype,
  std::int32_t C,
  std::int32_t D,
  std::int32_t kernel_variant,
  bool residual,
  bool pitched = false,
  bool e4m3 = false);

void launch(KernelConfig const& config, LaunchParams const& params);

} // namespace bioir::cutedsl::trimul_kf_k3

#endif /* BIOIR_CPP_KERNELS_CUTEDSL_TRIMUL_KF_K3_LAUNCHER_H_ */
