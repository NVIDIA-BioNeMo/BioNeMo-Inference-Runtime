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

// Hopper (sm_90a) single-pass fused E4M3 PairTransition (width=384, hidden=768, ReLU) + BF16
// masked residual + RMSNorm attention pair-bias projection (1 or 2 layers, 12 heads each) +
// optional FP32 row sum-of-squares for pair recycling.
// Uses raw wgmma.m64n128k32.f32.e4m3.e4m3, 5D TMA weight swizzle, and mma.m16n8k16 bias fold.

#include "kf_pair_transition_sm90/launcher.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace bioir::kf_pair_transition_sm90
{
namespace
{

using U16 = std::uint16_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;
using Byte = std::uint8_t;

#define BIOIR_SM90_TRANS_DEV __device__ __forceinline__

// --- Standalone per-device CUDA property, dynamic SMEM, TMA, and env helpers ---

constexpr int kMaxCachedDevices = 64;

struct CachedDeviceInfo
{
  std::atomic<int> state{0}; // 0 = uninit, 1 = initing, 2 = ready
  int cc{0};
  int sm_count{0};
  std::size_t optin_smem{0};
};

inline CachedDeviceInfo const* get_cached_device_info(int dev) noexcept
{
  if (dev < 0 || dev >= kMaxCachedDevices)
  {
    return nullptr;
  }
  static CachedDeviceInfo table[kMaxCachedDevices];
  CachedDeviceInfo& entry = table[dev];
  if (entry.state.load(std::memory_order_acquire) == 2)
  {
    return &entry;
  }
  int major = 0;
  int minor = 0;
  int sm_count = 0;
  int optin = 0;
  if (
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess
    || cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess
    || cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess
    || cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess)
  {
    (void) cudaGetLastError();
    return nullptr;
  }
  int expected = 0;
  if (entry.state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel))
  {
    entry.cc = major * 10 + minor;
    entry.sm_count = sm_count;
    entry.optin_smem = optin > 0 ? static_cast<std::size_t>(optin) : 0u;
    entry.state.store(2, std::memory_order_release);
    return &entry;
  }
  while (entry.state.load(std::memory_order_acquire) != 2)
  {
  }
  return &entry;
}

template <int L, bool ByQuery, bool Aligned, typename KernelFn>
inline bool try_ensure_dynamic_smem(KernelFn kernel_fn, int dev, std::size_t bytes) noexcept
{
  if (dev < 0 || dev >= kMaxCachedDevices)
  {
    return false;
  }
  static std::atomic<std::size_t> configured[kMaxCachedDevices];
  if (configured[dev].load(std::memory_order_acquire) >= bytes)
  {
    return true;
  }
  CachedDeviceInfo const* info = get_cached_device_info(dev);
  if (info == nullptr || info->optin_smem < bytes)
  {
    return false;
  }
  if (
    cudaFuncSetAttribute(
      reinterpret_cast<void const*>(kernel_fn), cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes))
    != cudaSuccess)
  {
    (void) cudaGetLastError();
    return false;
  }
  std::size_t prev = configured[dev].load(std::memory_order_relaxed);
  while (prev < bytes && !configured[dev].compare_exchange_weak(prev, bytes, std::memory_order_release))
  {
  }
  return true;
}

using EncodeTiledFn = decltype(&cuTensorMapEncodeTiled);

inline EncodeTiledFn try_encode_tiled_fn() noexcept
{
  static std::atomic<EncodeTiledFn> cached{nullptr};
  if (EncodeTiledFn fn = cached.load(std::memory_order_acquire))
  {
    return fn;
  }
  void* entry = nullptr;
  cudaDriverEntryPointQueryResult status{};
#if CUDART_VERSION >= 12050
  cudaError_t const err
    = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &status);
#else
  cudaError_t const err = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &entry, cudaEnableDefault, &status);
#endif
  if (err != cudaSuccess || status != cudaDriverEntryPointSuccess || entry == nullptr)
  {
    if (err != cudaSuccess)
    {
      (void) cudaGetLastError();
    }
    return nullptr;
  }
  auto const fn = reinterpret_cast<EncodeTiledFn>(entry);
  cached.store(fn, std::memory_order_release);
  return fn;
}

inline bool try_encode_tiled_3d(
  CUtensorMap& map,
  CUtensorMapDataType dtype,
  void const* ptr,
  std::uint64_t d0,
  std::uint64_t d1,
  std::uint64_t d2,
  std::uint64_t stride1_bytes,
  std::uint64_t stride2_bytes,
  std::uint32_t box0,
  std::uint32_t box1,
  std::uint32_t box2,
  CUtensorMapSwizzle swizzle,
  CUtensorMapL2promotion l2) noexcept
{
  EncodeTiledFn fn = try_encode_tiled_fn();
  if (fn == nullptr || ptr == nullptr)
  {
    return false;
  }
  cuuint64_t const dims[3] = {d0, d1, d2};
  cuuint64_t const strides[2] = {stride1_bytes, stride2_bytes};
  cuuint32_t const box[3] = {box0, box1, box2};
  cuuint32_t const estr[3] = {1, 1, 1};
  return fn(
           &map,
           dtype,
           3,
           const_cast<void*>(ptr),
           dims,
           strides,
           box,
           estr,
           CU_TENSOR_MAP_INTERLEAVE_NONE,
           swizzle,
           l2,
           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    == CUDA_SUCCESS;
}

inline bool env_enabled() noexcept
{
  char const* raw = std::getenv("BIOIR_SM90_PAIR_TRANSITION_E4M3");
  if (raw == nullptr || raw[0] == '\0')
  {
    return true;
  }
  std::string lower;
  for (char const* p = raw; *p != '\0'; ++p)
  {
    lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
  }
  return lower != "0" && lower != "false" && lower != "off" && lower != "no";
}

// --- Fast integer division and kernel parameter block ---

struct FastDiv
{
  U32 mul;
  U32 shift;
  U32 d;

  static FastDiv make(U32 divisor) noexcept
  {
    FastDiv fd{0, 0, divisor};
    if (divisor <= 1)
    {
      return fd;
    }
    U32 l = 0;
    while ((1u << l) < divisor)
    {
      ++l;
    }
    fd.shift = l;
    fd.mul = static_cast<U32>(((1ull << (32 + l)) - 1ull) / divisor + 1ull - (1ull << 32));
    return fd;
  }
};

BIOIR_SM90_TRANS_DEV int fast_div(int n, FastDiv fd)
{
  if (fd.d <= 1)
  {
    return n;
  }
  U32 const hi = __umulhi(U32(n), fd.mul);
  return int((hi + ((U32(n) - hi) >> 1)) >> (fd.shift - 1));
}

struct Inputs
{
  float const* gamma;
  float const* beta;
  U16 const* b1;
  U16 const* b2;
  Byte const* mask;
  U16* out0;
  U16* out1;
  float* row_sumsq;
  int batch;
  int n;
  int np;
  int rows;
  float a1;
  float a2;
  U32 masked_bias;
  FastDiv div_n;
};

// --- PTX / sm_90a primitives ---

BIOIR_SM90_TRANS_DEV U32 smaddr(void const* p)
{
  return static_cast<U32>(__cvta_generic_to_shared(p));
}

BIOIR_SM90_TRANS_DEV void proxy()
{
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

BIOIR_SM90_TRANS_DEV void init(U64* bar, int count)
{
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smaddr(bar)), "r"(count) : "memory");
}

BIOIR_SM90_TRANS_DEV void expect(U64* bar, int bytes)
{
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smaddr(bar)), "r"(bytes) : "memory");
}

BIOIR_SM90_TRANS_DEV void arrive(U64* bar)
{
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smaddr(bar)) : "memory");
}

BIOIR_SM90_TRANS_DEV void wait(U64* bar, unsigned phase)
{
  asm volatile(
    "{ .reg .pred ready;\n"
    "testbar: mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1;\n"
    "@!ready bra testbar;\n}" ::"r"(smaddr(bar)),
    "r"(phase)
    : "memory");
}

BIOIR_SM90_TRANS_DEV void load3d(void* dest, CUtensorMap const* t, int row, U64* bar)
{
  asm volatile(
    "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
    "[%0], [%1, {0,%2,0}], [%3];" ::"r"(smaddr(dest)),
    "l"(t),
    "r"(row),
    "r"(smaddr(bar))
    : "memory");
}

BIOIR_SM90_TRANS_DEV void load5d(void* dest, CUtensorMap const* t, int k, int g, U64* bar)
{
  asm volatile(
    "cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes "
    "[%0], [%1, {%2,0,0,0,%3}], [%4];" ::"r"(smaddr(dest)),
    "l"(t),
    "r"(k),
    "r"(g),
    "r"(smaddr(bar))
    : "memory");
}

BIOIR_SM90_TRANS_DEV U64 desc(void const* ptr)
{
  // K contiguous, 128-byte swizzle, one 8x128-byte atom in the minor mode.
  return (U64(1) << 62) | (U64(64) << 32) | (U64(1) << 16) | (smaddr(ptr) >> 4);
}

BIOIR_SM90_TRANS_DEV void mma_begin()
{
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

BIOIR_SM90_TRANS_DEV void commit()
{
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int Pending = 0>
BIOIR_SM90_TRANS_DEV void finish()
{
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(Pending) : "memory");
}

template <int N>
BIOIR_SM90_TRANS_DEV void touch(float (&v)[N])
{
#pragma unroll
  for (int i = 0; i < N; i++)
  {
    asm volatile("" : "+f"(v[i]) : : "memory");
  }
}

BIOIR_SM90_TRANS_DEV float low(U32 x)
{
  return __uint_as_float(x << 16);
}

BIOIR_SM90_TRANS_DEV float high(U32 x)
{
  return __uint_as_float(x & 0xffff0000u);
}

template <bool Relu = false>
BIOIR_SM90_TRANS_DEV U32 bfp(float x, float y)
{
  U32 z;
  if constexpr (Relu)
  {
    asm("cvt.rn.relu.bf16x2.f32 %0,%1,%2;" : "=r"(z) : "f"(y), "f"(x));
  }
  else
  {
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(z) : "f"(y), "f"(x));
  }
  return z;
}

BIOIR_SM90_TRANS_DEV U32 add_bf(U32 x, U32 y)
{
  U32 z;
  asm("add.rn.bf16x2 %0,%1,%2;" : "=r"(z) : "r"(x), "r"(y));
  return z;
}

template <bool Relu = false>
BIOIR_SM90_TRANS_DEV U16 quant(float x, float y)
{
  U16 q;
  float a = __uint_as_float(bfp<Relu>(0.f, x));
  float b = __uint_as_float(bfp<Relu>(0.f, y));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(q) : "f"(b), "f"(a));
  return q;
}

BIOIR_SM90_TRANS_DEV U32 pack(U16 a, U16 b)
{
  return a | (U32(b) << 16);
}

template <int N>
BIOIR_SM90_TRANS_DEV float sum(float x)
{
#pragma unroll
  for (int s = N / 2; s; s >>= 1)
  {
    x += __shfl_xor_sync(0xffffffff, x, s);
  }
  return x;
}

BIOIR_SM90_TRANS_DEV void fold8(float* d, U32 a0, U32 a1, U32 a2, U32 a3, U32 b0, U32 b1)
{
  asm(
    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <bool Acc>
BIOIR_SM90_TRANS_DEV void fp8_mma(float (&d)[64], U64 a, U64 b)
{
  asm volatile(
    "{ .reg .pred pacc; setp.ne.b32 pacc, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,"
    "%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,"
    "%58,%59,%60,%61,%62,%63}, %64, %65, pacc, 1, 1;\n}"
    : "+f"(d[0]),
      "+f"(d[1]),
      "+f"(d[2]),
      "+f"(d[3]),
      "+f"(d[4]),
      "+f"(d[5]),
      "+f"(d[6]),
      "+f"(d[7]),
      "+f"(d[8]),
      "+f"(d[9]),
      "+f"(d[10]),
      "+f"(d[11]),
      "+f"(d[12]),
      "+f"(d[13]),
      "+f"(d[14]),
      "+f"(d[15]),
      "+f"(d[16]),
      "+f"(d[17]),
      "+f"(d[18]),
      "+f"(d[19]),
      "+f"(d[20]),
      "+f"(d[21]),
      "+f"(d[22]),
      "+f"(d[23]),
      "+f"(d[24]),
      "+f"(d[25]),
      "+f"(d[26]),
      "+f"(d[27]),
      "+f"(d[28]),
      "+f"(d[29]),
      "+f"(d[30]),
      "+f"(d[31]),
      "+f"(d[32]),
      "+f"(d[33]),
      "+f"(d[34]),
      "+f"(d[35]),
      "+f"(d[36]),
      "+f"(d[37]),
      "+f"(d[38]),
      "+f"(d[39]),
      "+f"(d[40]),
      "+f"(d[41]),
      "+f"(d[42]),
      "+f"(d[43]),
      "+f"(d[44]),
      "+f"(d[45]),
      "+f"(d[46]),
      "+f"(d[47]),
      "+f"(d[48]),
      "+f"(d[49]),
      "+f"(d[50]),
      "+f"(d[51]),
      "+f"(d[52]),
      "+f"(d[53]),
      "+f"(d[54]),
      "+f"(d[55]),
      "+f"(d[56]),
      "+f"(d[57]),
      "+f"(d[58]),
      "+f"(d[59]),
      "+f"(d[60]),
      "+f"(d[61]),
      "+f"(d[62]),
      "+f"(d[63])
    : "l"(a), "l"(b), "n"(int(Acc))
    : "memory");
}

// --- Epilogue helpers ---

struct Row
{
  bool valid;
  bool keep;
};

BIOIR_SM90_TRANS_DEV std::size_t row_bias_offset(Inputs const& p, int r)
{
  int const q = fast_div(r, p.div_n);
  int const b = fast_div(q, p.div_n);
  return (std::size_t(b) * 11u * std::size_t(p.n) + std::size_t(q)) * std::size_t(p.np) + std::size_t(r - q * p.n);
}

BIOIR_SM90_TRANS_DEV Row locate(Inputs const& p, int r)
{
  int const q = fast_div(r, p.div_n);
  int const b = fast_div(q, p.div_n);
  int const k = r - q * p.n;
  bool const valid = r < p.rows;
  bool const keep = valid && (!p.mask || (p.mask[q] && p.mask[b * p.n + k]));
  return {valid, keep};
}

template <int L>
BIOIR_SM90_TRANS_DEV void pad(Inputs const& p)
{
  if (p.np == p.n)
  {
    return;
  }
  std::size_t const pad_cols = static_cast<std::size_t>(p.np - p.n);
  std::size_t const count = static_cast<std::size_t>(p.batch) * 12u * static_cast<std::size_t>(p.n) * pad_cols;
  std::size_t const stride = static_cast<std::size_t>(gridDim.x) * 96u;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * 96u + static_cast<std::size_t>(threadIdx.x - 288);
       i < count;
       i += stride)
  {
    std::size_t const offset = (i / pad_cols) * static_cast<std::size_t>(p.n) + static_cast<std::size_t>(p.n) + i;
    p.out0[offset] = 0;
    if constexpr (L == 2)
    {
      p.out1[offset] = 0;
    }
  }
}

template <int L>
struct Fold
{
  static constexpr int Tiles = (12 * L + 7) / 8;
  float accum[Tiles][4];
  float sq[2][4];

  BIOIR_SM90_TRANS_DEV void reset()
  {
#pragma unroll
    for (int i = 0; i < Tiles; i++)
    {
#pragma unroll
      for (int j = 0; j < 4; j++)
      {
        accum[i][j] = 0;
      }
    }
#pragma unroll
    for (int i = 0; i < 2; i++)
    {
#pragma unroll
      for (int j = 0; j < 4; j++)
      {
        sq[i][j] = 0;
      }
    }
  }

  template <bool Aligned>
  BIOIR_SM90_TRANS_DEV void emit(Inputs const& p, Row ra, Row rb, U32 scratch, int blockrow, int r_local)
  {
    float r0 = sum<4>((sq[0][0] + sq[0][1]) + (sq[0][2] + sq[0][3]));
    float r1 = sum<4>((sq[1][0] + sq[1][1]) + (sq[1][2] + sq[1][3]));
    if (p.row_sumsq != nullptr && (int(threadIdx.x) & 3) == 0)
    {
      if (ra.valid)
      {
        p.row_sumsq[std::size_t(blockrow + r_local)] = r0;
      }
      if (rb.valid)
      {
        p.row_sumsq[std::size_t(blockrow + r_local + 8)] = r1;
      }
    }
    float s0 = rsqrtf(r0 * (1.f / 384) + 1.e-5f);
    float s1 = rsqrtf(r1 * (1.f / 384) + 1.e-5f);
    int here;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(here));
    int lane = here & 31;
    U32 area = scratch + (here / 32) * 512;
    __syncwarp();
#pragma unroll
    for (int j = 0; j < Tiles; ++j)
    {
      U32 x = ra.keep ? bfp(accum[j][0] * s0, accum[j][1] * s0) : p.masked_bias;
      U32 y = rb.keep ? bfp(accum[j][2] * s1, accum[j][3] * s1) : p.masked_bias;
      int stripe = (here >> 5) * 2 + ((lane >> 3) & 1);
      U32 slot = (lane & 8) + ((lane & 7) ^ (stripe & 7));
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" ::"r"(area + 4096 * j + slot * 16),
                   "r"(x),
                   "r"(y)
                   : "memory");
    }
    asm volatile("bar.sync 1,256;" ::: "memory");
    int keypair = here & 63;
    int r = blockrow + 2 * keypair;
    if (r < p.rows)
    {
      std::size_t offset0 = row_bias_offset(p, r);
      std::size_t offset1 = 0;
      bool const has_r1 = !Aligned && (r + 1 < p.rows);
      if constexpr (!Aligned)
      {
        if (has_r1)
        {
          offset1 = row_bias_offset(p, r + 1);
        }
      }
      int stripe = keypair >> 2;
      int h = here >> 6;
#pragma unroll
      for (int i = 0; i < 3 * L; i++)
      {
        int head = h + i * 4;
        int slot = ((stripe & 1) << 3) + ((head ^ stripe) & 7);
        U32 addr = scratch + 4096 * (head / 8) + 512 * (stripe / 2) + 16 * slot + 4 * (here & 3);
        U32 v;
        asm volatile("ld.shared.b32 %0,[%1];" : "=r"(v) : "r"(addr) : "memory");
        U16* base = (i < 3 ? p.out0 : p.out1) + std::size_t(head % 12) * std::size_t(p.n) * std::size_t(p.np);
        if constexpr (Aligned)
        {
          *reinterpret_cast<U32*>(base + offset0) = v;
        }
        else
        {
          base[offset0] = static_cast<U16>(v & 0xffffu);
          if (has_r1)
          {
            base[offset1] = static_cast<U16>(v >> 16);
          }
        }
      }
    }
  }
};

// --- Core persistent kernel ---

constexpr int M = 128;
constexpr int N1 = 128;
constexpr int N2 = 128;
constexpr int Stages = 3;
constexpr int RegSlices = 9;
constexpr int WBytes = 128 * 128;

struct alignas(1024) Storage
{
  Byte weights[Stages][WBytes];
  Byte zn[2 * WBytes + 24 * 768];
  Byte h[M * 768];
  float g[384];
  float b[384];
  float4 bias1[192];
  U16 bias2[384];
  uint4 tail[12 - RegSlices][2][256];
  U64 full[5];
  U64 free[5];
  U64 proj;
  U64 zready;
};

static_assert(sizeof(Storage) <= 227 * 1024, "Storage exceeds Hopper dynamic shared memory");

struct Residual
{
  uint4 v[RegSlices][2];
};

BIOIR_SM90_TRANS_DEV int local_row()
{
  return int(threadIdx.x) / 32 * 16 + ((int(threadIdx.x) >> 2) & 7);
}

BIOIR_SM90_TRANS_DEV U32 zin_addr(Storage& s, int r, int k)
{
  return smaddr(s.h + ((k / 32 * M + r) * 32 + k % 32) * 2);
}

BIOIR_SM90_TRANS_DEV void load_zpanel(void* dest, CUtensorMap const* t, int i, int row, U64* bar)
{
  asm volatile(
    "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
    "[%0], [%1, {0,%2,%3}], [%4];" ::"r"(smaddr(dest)),
    "l"(t),
    "r"(row),
    "r"(i),
    "r"(smaddr(bar))
    : "memory");
}

BIOIR_SM90_TRANS_DEV uint4 load_vec(U32 addr)
{
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(addr)
               : "memory");
  return v;
}

BIOIR_SM90_TRANS_DEV void normalize(Storage& s, Residual& res)
{
  int tid = int(threadIdx.x);
  int r = local_row();
  int lane = tid & 3;
  float totals[2][4] = {};
  float gram[2][8] = {};
#pragma unroll 2
  for (int i = 0; i < 12; i++)
  {
    uint4 p = load_vec(zin_addr(s, r, i * 32 + lane * 8));
    uint4 q = load_vec(zin_addr(s, r + 8, i * 32 + lane * 8));
    constexpr U32 one = 0x3f803f80u;
    fold8(totals[0], p.x, q.x, p.y, q.y, one, one);
    fold8(gram[0], p.x, q.x, p.y, q.y, p.x, p.y);
    fold8(gram[0] + 4, p.x, q.x, p.y, q.y, q.x, q.y);
    fold8(totals[1], p.z, q.z, p.w, q.w, one, one);
    fold8(gram[1], p.z, q.z, p.w, q.w, p.z, p.w);
    fold8(gram[1] + 4, p.z, q.z, p.w, q.w, q.z, q.w);
  }
  float mu[2];
  float var[2];
  float inv[2];
#pragma unroll
  for (int j = 0; j < 2; j++)
  {
    mu[j] = (totals[0][2 * j] + totals[1][2 * j]) * (1.f / 384.f);
    float a = gram[0][6 * j] + gram[1][6 * j];
    float b = gram[0][6 * j + 1] + gram[1][6 * j + 1];
    float sq = __shfl_sync(0xffffffffu, (tid & 4) ? b : a, (tid >> 3) & 3, 4);
    var[j] = __fmaf_rn(-mu[j], mu[j], sq * (1.f / 384.f));
  }
#pragma unroll
  for (int j = 0; j < 2; j++)
  {
    bool centered = var[j] <= mu[j] * mu[j];
    if (__any_sync(0xffffffffu, centered))
    {
      float d[4] = {};
#pragma unroll 2
      for (int i = 0; i < 12; i++)
      {
        uint4 v = load_vec(zin_addr(s, r + 8 * j, i * 32 + lane * 8));
        U32 u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int t = 0; t < 4; t++)
        {
          float x = low(u[t]) - mu[j];
          float y = high(u[t]) - mu[j];
          d[t] = __fmaf_rn(x, x, __fmaf_rn(y, y, d[t]));
        }
      }
      float stable = sum<4>((d[0] + d[2]) + (d[1] + d[3])) * (1.f / 384.f);
      if (centered)
      {
        var[j] = stable;
      }
    }
    inv[j] = rsqrtf(var[j] + 1.e-5f);
  }
#pragma unroll
  for (int i = 0; i < 12; i++)
  {
    int col = i * 32 + lane * 8;
    uint4 v0 = load_vec(zin_addr(s, r, col));
    uint4 v1 = load_vec(zin_addr(s, r + 8, col));
    if (i < RegSlices)
    {
      res.v[i][0] = v0;
      res.v[i][1] = v1;
    }
    else
    {
      s.tail[i - RegSlices][0][tid] = v0;
      s.tail[i - RegSlices][1][tid] = v1;
    }
    U32 vals[2][4] = {{v0.x, v0.y, v0.z, v0.w}, {v1.x, v1.y, v1.z, v1.w}};
    U32 out[2][2];
#pragma unroll
    for (int j = 0; j < 2; j++)
    {
      float4 g = *reinterpret_cast<float4*>(s.g + col + 4 * j);
      float4 b = *reinterpret_cast<float4*>(s.b + col + 4 * j);
#pragma unroll
      for (int q = 0; q < 2; q++)
      {
        U32 a = vals[q][2 * j];
        U32 c = vals[q][2 * j + 1];
        out[q][j] = pack(
          quant(__fmaf_rn((low(a) - mu[q]) * inv[q], g.x, b.x), __fmaf_rn((high(a) - mu[q]) * inv[q], g.y, b.y)),
          quant(__fmaf_rn((low(c) - mu[q]) * inv[q], g.z, b.z), __fmaf_rn((high(c) - mu[q]) * inv[q], g.w, b.w)));
      }
    }
    int o = (i * M + r) * 32 + ((lane * 8) ^ (((r >> 2) & 1) * 16));
    *reinterpret_cast<uint2*>(s.zn + o) = uint2{out[0][0], out[0][1]};
    *reinterpret_cast<uint2*>(s.zn + o + 256) = uint2{out[1][0], out[1][1]};
  }
}

template <int K, int N>
BIOIR_SM90_TRANS_DEV void linear(Storage& s, int first, Byte const* x, float (&d)[N / 2], int phase)
{
  constexpr int span = K == 384 ? 3 : 5;
  constexpr int slabs = K / 128;
  U64 base = desc(x + (threadIdx.x / 128) * 64 * 128);
  if constexpr (K == 384)
  {
    base = (U64(3) << 62) | (U64(16) << 32) | (U64(1) << 16) | (smaddr(x + (threadIdx.x / 128) * 64 * 32) >> 4);
  }
  mma_begin();
#pragma unroll
  for (int k = 0; k < slabs; k++)
  {
    int slot = (first + k) % span;
    int turn = ((first + k) / span) & 1;
    if (slot >= 3)
    {
      turn ^= phase;
    }
    wait(s.full + slot, turn);
    Byte const* ptr = slot < 3 ? s.weights[slot] : s.zn + (slot - 3) * WBytes;
    U64 a = base + k * 8 * M;
    U64 b = desc(ptr);
    if (k == 0)
    {
      fp8_mma<false>(d, a, b);
    }
    else
    {
      fp8_mma<true>(d, a, b);
    }
#pragma unroll
    for (int i = 1; i < 4; i++)
    {
      if (K == 768 && k == 1 && i == 2)
      {
        commit();
        finish<1>();
        arrive(s.free + first % span);
      }
      fp8_mma<true>(d, a + (K == 384 ? 256 : 2) * i, b + 2 * i);
    }
    commit();
    if (k != 0 && !(K == 768 && k == 1))
    {
      finish<1>();
      arrive(s.free + (first + k - 1) % span);
    }
  }
  if constexpr (K == 768)
  {
    finish();
    touch(d);
    arrive(s.free + (first + slabs - 1) % span);
  }
}

BIOIR_SM90_TRANS_DEV void sync_math()
{
  asm volatile("bar.sync 1, 256;" ::: "memory");
}

template <int L, bool Aligned>
BIOIR_SM90_TRANS_DEV void
compute(Inputs const& p, Storage& s, int row, U16* zo, CUtensorMap const* f0, CUtensorMap const* f1, int phase)
{
  Residual res;
  wait(&s.zready, phase);
  normalize(s, res);
  proxy();
  sync_math();
  int const r = local_row();
#pragma unroll 1
  for (int t = 0; t < 768 / N1; t++)
  {
    float d[N1 / 2] = {};
    linear<384, N1>(s, t * 3, s.zn, d, phase);
    constexpr int Ahead = N1 / 16;
    float early[Ahead * 4];
#pragma unroll
    for (int j = 0; j < Ahead; j++)
    {
      int col = t * N1 + j * 16 + (int(threadIdx.x) & 3) * 4;
      float4 b = s.bias1[col / 4];
      early[j * 4] = b.x;
      early[j * 4 + 1] = b.y;
      early[j * 4 + 2] = b.z;
      early[j * 4 + 3] = b.w;
    }
    touch(early);
    finish();
    touch(d);
    arrive(s.free + 2);
#pragma unroll
    for (int i = 0; i < N1 / 32; i++)
    {
      U32 v[4];
#pragma unroll
      for (int k = 0; k < 2; k++)
      {
        int jbias = 2 * i + k;
        float4 bias = make_float4(early[jbias * 4], early[jbias * 4 + 1], early[jbias * 4 + 2], early[jbias * 4 + 3]);
#pragma unroll
        for (int q = 0; q < 2; q++)
        {
          int j = i * 16 + k * 8 + q * 2;
          v[k * 2 + q] = pack(
            quant<true>(__fmaf_rn(d[j], p.a1, bias.x), __fmaf_rn(d[j + 1], p.a1, bias.y)),
            quant<true>(__fmaf_rn(d[j + 4], p.a1, bias.z), __fmaf_rn(d[j + 5], p.a1, bias.w)));
        }
      }
      int rr = int(threadIdx.x) / 32 * 16 + (int(threadIdx.x) & 15);
      int col = (i * 32 + (int(threadIdx.x) & 16)) ^ ((int(threadIdx.x) & 7) * 16);
      U32 addr = smaddr(s.h + (t * M + rr) * 128 + col);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(addr),
                   "r"(v[0]),
                   "r"(v[1]),
                   "r"(v[2]),
                   "r"(v[3])
                   : "memory");
    }
  }
  proxy();
  sync_math();
  U16* proj = reinterpret_cast<U16*>(s.zn + 2 * WBytes);
  if (threadIdx.x == 0)
  {
    expect(&s.proj, L * 12 * 768);
    load3d(proj, f0, 0, &s.proj);
    if constexpr (L == 2)
    {
      load3d(proj + 12 * 384, f1, 0, &s.proj);
    }
  }
  Row ra = locate(p, row + r);
  Row rb = locate(p, row + r + 8);
  Fold<L> fold;
  fold.reset();

#pragma unroll
  for (int t = 0; t < 384 / N2; t++)
  {
    float d[N2 / 2] = {};
    linear<768, N2>(s, t * 6, s.h, d, phase);
    if (t == 0)
    {
      wait(&s.proj, phase);
    }
#pragma unroll
    for (int i = 0; i < N2 / 32; i++)
    {
      int slice = t * (N2 / 32) + i;
      int col = slice * 32 + (int(threadIdx.x) & 3) * 8;
      uint4 b = *reinterpret_cast<uint4 const*>(s.bias2 + col);
      U32 bias[4] = {b.x, b.y, b.z, b.w};
      U32 a[2][4];
#pragma unroll
      for (int q = 0; q < 2; q++)
      {
        Row pos = q == 0 ? ra : rb;
        uint4 v = slice < RegSlices ? res.v[slice][q] : s.tail[slice - RegSlices][q][threadIdx.x];
        U32 old[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; j++)
        {
          int o = i * 16 + j * 4 + 2 * q;
          U32 y = bfp(__fmaf_rn(d[o], p.a2, low(bias[j])), __fmaf_rn(d[o + 1], p.a2, high(bias[j])));
          a[q][j] = pos.keep ? add_bf(old[j], y) : 0;
          float x = low(a[q][j]);
          float u = high(a[q][j]);
          fold.sq[q][j] = __fmaf_rn(u, u, __fmaf_rn(x, x, fold.sq[q][j]));
        }
        if (pos.valid)
        {
          *reinterpret_cast<uint4*>(zo + std::size_t(row + r + 8 * q) * 384 + col)
            = uint4{a[q][0], a[q][1], a[q][2], a[q][3]};
        }
      }
#pragma unroll
      for (int tile = 0; tile < Fold<L>::Tiles; tile++)
      {
        int h = (int(threadIdx.x) >> 2) & 7;
        int head = tile * 8 + h;
        int base = 0;
        if constexpr (L == 1)
        {
          if (tile == 1)
          {
            head = 8 + (h & 3);
          }
        }
        else
        {
          if (head >= 12)
          {
            base = 12 * 384;
            head -= 12;
          }
        }
        int widx = base + (slice * 12 + head) * 32 + (int(threadIdx.x) & 3) * 8;
        uint4 w = *reinterpret_cast<uint4*>(proj + widx);
        fold8(fold.accum[tile], a[0][0], a[1][0], a[0][1], a[1][1], w.x, w.y);
        fold8(fold.accum[tile], a[0][2], a[1][2], a[0][3], a[1][3], w.z, w.w);
      }
    }
  }
  fold.template emit<Aligned>(p, ra, rb, smaddr(s.tail), row, r);
}

template <int L>
BIOIR_SM90_TRANS_DEV void clear_query(Inputs const& p, int q, U16* zo)
{
  int const tid = int(threadIdx.x);
  uint4* dst = reinterpret_cast<uint4*>(zo) + std::size_t(q) * std::size_t(p.n) * 48u;
#pragma unroll 4
  for (int j = tid; j < p.n * 48; j += 384)
  {
    dst[j] = uint4{0, 0, 0, 0};
  }
  if (p.row_sumsq != nullptr)
  {
    float* rs = p.row_sumsq + std::size_t(q) * std::size_t(p.n);
    for (int j = tid; j < p.n; j += 384)
    {
      rs[j] = 0.f;
    }
  }
  int const b = fast_div(q, p.div_n);
  U32 const neg = p.masked_bias;
  for (int j = tid * 8; j < 12 * p.n; j += 384 * 8)
  {
    int h = fast_div(j, p.div_n);
    std::size_t off
      = (std::size_t(q) + std::size_t(11 * b + h) * std::size_t(p.n)) * std::size_t(p.np) + std::size_t(j - h * p.n);
    uint4 sentinel{neg, neg, neg, neg};
    *reinterpret_cast<uint4*>(p.out0 + off) = sentinel;
    if constexpr (L == 2)
    {
      *reinterpret_cast<uint4*>(p.out1 + off) = sentinel;
    }
  }
}

template <int L, bool ByQuery, bool Aligned>
__global__ void __launch_bounds__(384, 1) pair128(
  Inputs p,
  __grid_constant__ CUtensorMap const z,
  U16* __restrict__ zo,
  __grid_constant__ CUtensorMap const w1,
  __grid_constant__ CUtensorMap const w2,
  __grid_constant__ CUtensorMap const f0,
  __grid_constant__ CUtensorMap const f1)
{
  extern __shared__ __align__(1024) Byte storage[];
  auto& s = *reinterpret_cast<Storage*>(storage);
  int const tid = int(threadIdx.x);
  if constexpr (ByQuery)
  {
    if (!p.mask[blockIdx.x])
    {
      if (tid >= 288)
      {
        pad<L>(p);
      }
      clear_query<L>(p, int(blockIdx.x), zo);
      return;
    }
  }
  int const begin = ByQuery ? int(blockIdx.x) * p.n : int(blockIdx.x) * M;
  int const jump = ByQuery ? M : int(gridDim.x) * M;
  int const end = ByQuery ? begin + p.n : p.rows;
  if (tid == 256)
  {
    init(&s.proj, 1);
    init(&s.zready, 1);
#pragma unroll
    for (int i = 0; i < 5; i++)
    {
      init(s.full + i, 1);
      init(s.free + i, 256);
    }
    proxy();
  }
  __syncthreads();
  if (tid >= 256)
  {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (tid >= 288)
    {
      pad<L>(p);
    }
    if (tid == 256)
    {
      if (begin < end)
      {
        expect(&s.zready, M * 768);
#pragma unroll
        for (int k = 0; k < 6; k++)
        {
          load_zpanel(s.h + k * M * 128, &z, k * 2, begin, &s.zready);
        }
      }
      int iter = 0;
      for (int row = begin; row < end; row += jump, iter++)
      {
#pragma unroll
        for (int i = 0; i < 36; i++)
        {
          int index = i < 18 ? i % 3 : (i - 18) % 5;
          int turn = i < 18 ? i / 3 : (i - 18) / 5;
          int parity = (turn & 1) ^ (index >= 3 ? (iter & 1) : 0);
          if (iter || (i >= 3 && i != 21 && i != 22))
          {
            wait(s.free + index, parity ^ 1);
          }
          if (i == 35 && row + jump < end)
          {
            expect(&s.zready, M * 768);
            load_zpanel(s.h, &z, 0, row + jump, &s.zready);
          }
          if (i < 3 && row != begin)
          {
            if (i == 0)
            {
              load_zpanel(s.h + M * 128, &z, 2, row, &s.zready);
              load_zpanel(s.h + 2 * M * 128, &z, 4, row, &s.zready);
            }
            load_zpanel(s.h + (i + 3) * M * 128, &z, (i + 3) * 2, row, &s.zready);
          }
          expect(s.full + index, WBytes);
          Byte* dest = index < 3 ? s.weights[index] : s.zn + (index - 3) * WBytes;
          if (i < 18)
          {
            load5d(dest, &w1, (i % 3) * 128, (i / 3) * 8, s.full + index);
          }
          else
          {
            load5d(dest, &w2, (i % 6) * 128, ((i - 18) / 6) * 4, s.full + index);
          }
        }
      }
    }
  }
  else
  {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 240;" ::: "memory");
    if (tid < 96)
    {
      *reinterpret_cast<float4*>(s.g + 4 * tid) = *reinterpret_cast<float4 const*>(p.gamma + 4 * tid);
      *reinterpret_cast<float4*>(s.b + 4 * tid) = *reinterpret_cast<float4 const*>(p.beta + 4 * tid);
    }
    if (tid < 192)
    {
      uint2 u = reinterpret_cast<uint2 const*>(p.b1)[tid];
      s.bias1[tid] = make_float4(low(u.x), high(u.x), low(u.y), high(u.y));
    }
    if (tid < 48)
    {
      *reinterpret_cast<uint4*>(s.bias2 + 8 * tid) = *reinterpret_cast<uint4 const*>(p.b2 + 8 * tid);
    }
    sync_math();
    int iter = 0;
#pragma unroll 1
    for (int row = begin; row < end; row += jump, iter++)
    {
      compute<L, Aligned>(p, s, row, zo, &f0, &f1, iter & 1);
      sync_math();
    }
  }
}

// --- Weight quantization kernels (max_abs / 448.0f -> E4M3) ---

__global__ void k_amax_bf16(U16 const* __restrict__ w, std::size_t count, unsigned* __restrict__ amax_u32)
{
  unsigned local = 0u;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * blockDim.x)
  {
    unsigned const mag = unsigned(w[i]) & 0x7fffu;
    if (mag > local)
    {
      local = mag;
    }
  }
  local = __reduce_max_sync(0xffffffffu, local);
  if ((threadIdx.x & 31) == 0 && local != 0u)
  {
    atomicMax(amax_u32, local);
  }
}

__global__ void
k_quant_bf16_to_e4m3(U16 const* __restrict__ src, Byte* __restrict__ dst, std::size_t count, float inv_alpha)
{
  std::size_t const pairs = count >> 1;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < pairs;
       i += std::size_t(gridDim.x) * blockDim.x)
  {
    float const a = __uint_as_float(U32(src[2 * i]) << 16) * inv_alpha;
    float const b = __uint_as_float(U32(src[2 * i + 1]) << 16) * inv_alpha;
    unsigned short q;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q) : "f"(b), "f"(a));
    reinterpret_cast<unsigned short*>(dst)[i] = q;
  }
}

// --- Host TMA & validation helpers ---

inline bool aligned16(void const* p) noexcept
{
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

inline bool ranges_overlap(void const* a, std::size_t alen, void const* b, std::size_t blen) noexcept
{
  if (a == nullptr || b == nullptr || alen == 0u || blen == 0u)
  {
    return false;
  }
  auto const a0 = reinterpret_cast<std::uintptr_t>(a);
  auto const b0 = reinterpret_cast<std::uintptr_t>(b);
  if (alen > ~std::uintptr_t(0) - a0 || blen > ~std::uintptr_t(0) - b0)
  {
    return true;
  }
  return a0 < b0 + blen && b0 < a0 + alen;
}

bool make_outputs_map(CUtensorMap& map, void const* w, int tile) noexcept
{
  EncodeTiledFn encode = try_encode_tiled_fn();
  if (encode == nullptr)
  {
    return false;
  }
  cuuint64_t const dims[5] = {768, 2, 4, 4, 12};
  cuuint64_t const st[4] = {768, 768 * 8, 768 * 2, 768 * 32};
  cuuint32_t const box[5] = {128, 2, 4, 4, cuuint32_t(tile / 32)};
  cuuint32_t const one[5] = {1, 1, 1, 1, 1};
  return encode(
           &map,
           CU_TENSOR_MAP_DATA_TYPE_UINT8,
           5,
           const_cast<void*>(w),
           dims,
           st,
           box,
           one,
           CU_TENSOR_MAP_INTERLEAVE_NONE,
           CU_TENSOR_MAP_SWIZZLE_128B,
           CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    == CUDA_SUCCESS;
}

bool make_hidden_map(CUtensorMap& map, void const* w, int tile) noexcept
{
  EncodeTiledFn encode = try_encode_tiled_fn();
  if (encode == nullptr)
  {
    return false;
  }
  cuuint64_t const dims[5] = {384, 2, 4, 2, 48};
  cuuint64_t const st[4] = {384, 384 * 4, 384 * 2, 384 * 16};
  cuuint32_t const box[5] = {128, 2, 4, 2, cuuint32_t(tile / 16)};
  cuuint32_t const one[5] = {1, 1, 1, 1, 1};
  return encode(
           &map,
           CU_TENSOR_MAP_DATA_TYPE_UINT8,
           5,
           const_cast<void*>(w),
           dims,
           st,
           box,
           one,
           CU_TENSOR_MAP_INTERLEAVE_NONE,
           CU_TENSOR_MAP_SWIZZLE_128B,
           CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
    == CUDA_SUCCESS;
}

bool make_projection_map(CUtensorMap& map, void const* f) noexcept
{
  return try_encode_tiled_3d(
    map,
    CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    f,
    32u,
    12u,
    12u,
    768u,
    64u,
    32u,
    12u,
    12u,
    CU_TENSOR_MAP_SWIZZLE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
}

bool make_input_map(CUtensorMap& map, void const* z, int rows, int tile) noexcept
{
  return try_encode_tiled_3d(
    map,
    CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    z,
    32u,
    static_cast<std::uint64_t>(rows),
    12u,
    768u,
    64u,
    32u,
    static_cast<std::uint32_t>(tile),
    2u,
    CU_TENSOR_MAP_SWIZZLE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
}

template <int L, bool ByQuery, bool Aligned>
bool dispatch(
  int dev,
  int sms,
  Inputs p,
  void const* z,
  void const* w1,
  void const* w2,
  void const* f0,
  void const* f1,
  void* zo,
  cudaStream_t stream) noexcept
{
  constexpr int kSmem = static_cast<int>(sizeof(Storage));
  if (!try_ensure_dynamic_smem<L, ByQuery, Aligned>(pair128<L, ByQuery, Aligned>, dev, std::size_t(kSmem)))
  {
    return false;
  }
  alignas(64) CUtensorMap zmap{};
  alignas(64) CUtensorMap w1map{};
  alignas(64) CUtensorMap w2map{};
  alignas(64) CUtensorMap f0map{};
  alignas(64) CUtensorMap f1map{};
  if (!make_input_map(zmap, z, p.rows, M))
  {
    return false;
  }
  if (!make_hidden_map(w1map, w1, N1))
  {
    return false;
  }
  if (!make_outputs_map(w2map, w2, N2))
  {
    return false;
  }
  if (!make_projection_map(f0map, f0))
  {
    return false;
  }
  if constexpr (L == 2)
  {
    if (!make_projection_map(f1map, f1))
    {
      return false;
    }
  }
  int const grid = ByQuery ? (p.batch * p.n) : sms;
  pair128<L, ByQuery, Aligned>
    <<<grid, 384, kSmem, stream>>>(p, zmap, static_cast<U16*>(zo), w1map, w2map, f0map, f1map);
  if (cudaGetLastError() != cudaSuccess)
  {
    return false;
  }
  return true;
}

} // namespace

bool is_supported() noexcept
{
  if (!env_enabled())
  {
    return false;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess)
  {
    (void) cudaGetLastError();
    return false;
  }
  CachedDeviceInfo const* info = get_cached_device_info(dev);
  return info != nullptr && info->cc == 90 && info->sm_count > 0 && info->optin_smem >= sizeof(Storage);
}

float quantize_weight(
  std::uint64_t bf16_src_u64, std::uint64_t e4m3_dst_u64, std::size_t count, std::uint64_t stream_u64)
{
  auto const* bf16_src = reinterpret_cast<void const*>(static_cast<std::uintptr_t>(bf16_src_u64));
  auto* e4m3_dst = reinterpret_cast<void*>(static_cast<std::uintptr_t>(e4m3_dst_u64));
  auto stream = reinterpret_cast<cudaStream_t>(static_cast<std::uintptr_t>(stream_u64));

  if (bf16_src == nullptr || e4m3_dst == nullptr || count == 0u || (count & 1u) != 0u)
  {
    throw std::invalid_argument("kf_pair_transition_sm90.quantize_weight requires non-null buffers and an even count");
  }
  if (
    (reinterpret_cast<std::uintptr_t>(bf16_src) & 1u) != 0u || (reinterpret_cast<std::uintptr_t>(e4m3_dst) & 1u) != 0u)
  {
    throw std::invalid_argument("kf_pair_transition_sm90.quantize_weight requires 2-byte aligned buffers");
  }

  unsigned* d_amax = nullptr;
  cudaError_t err = cudaMalloc(&d_amax, sizeof(unsigned));
  if (err != cudaSuccess)
  {
    throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
  }
  err = cudaMemsetAsync(d_amax, 0, sizeof(unsigned), stream);
  if (err != cudaSuccess)
  {
    (void) cudaFree(d_amax);
    throw std::runtime_error(std::string("cudaMemsetAsync failed: ") + cudaGetErrorString(err));
  }
  k_amax_bf16<<<64, 256, 0, stream>>>(static_cast<U16 const*>(bf16_src), count, d_amax);
  err = cudaGetLastError();
  if (err != cudaSuccess)
  {
    (void) cudaFree(d_amax);
    throw std::runtime_error(std::string("k_amax_bf16 launch failed: ") + cudaGetErrorString(err));
  }
  unsigned h_amax_bf16 = 0u;
  err = cudaMemcpyAsync(&h_amax_bf16, d_amax, sizeof(unsigned), cudaMemcpyDeviceToHost, stream);
  if (err == cudaSuccess)
  {
    err = cudaStreamSynchronize(stream);
  }
  (void) cudaFree(d_amax);
  if (err != cudaSuccess)
  {
    throw std::runtime_error(std::string("amax readback failed: ") + cudaGetErrorString(err));
  }

  std::uint32_t const amax_bits = static_cast<std::uint32_t>(h_amax_bf16) << 16;
  float max_abs = 0.f;
  std::memcpy(&max_abs, &amax_bits, sizeof(max_abs));
  if (!std::isfinite(max_abs))
  {
    throw std::runtime_error("kf_pair_transition_sm90.quantize_weight encountered non-finite BF16 weight");
  }
  float alpha = max_abs > 0.f ? (max_abs / 448.f) : 1.f;
  float inv_alpha = 1.f / alpha;
  if (!std::isfinite(alpha) || !std::isfinite(inv_alpha))
  {
    alpha = 1.f;
    inv_alpha = 1.f;
  }
  std::size_t const pairs = count >> 1;
  unsigned const grid = static_cast<unsigned>(std::min<std::size_t>((pairs + 255u) / 256u, 65535u));
  k_quant_bf16_to_e4m3<<<grid, 256, 0, stream>>>(
    static_cast<U16 const*>(bf16_src), static_cast<Byte*>(e4m3_dst), count, inv_alpha);
  err = cudaGetLastError();
  if (err != cudaSuccess)
  {
    throw std::runtime_error(std::string("k_quant_bf16_to_e4m3 launch failed: ") + cudaGetErrorString(err));
  }
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess)
  {
    throw std::runtime_error(std::string("k_quant_bf16_to_e4m3 sync failed: ") + cudaGetErrorString(err));
  }
  return alpha;
}

bool launch(LaunchParams const& params) noexcept
{
  if (!is_supported())
  {
    return false;
  }

  auto const* z = reinterpret_cast<void const*>(static_cast<std::uintptr_t>(params.z_in));
  auto const* gamma = reinterpret_cast<float const*>(static_cast<std::uintptr_t>(params.gamma));
  auto const* beta = reinterpret_cast<float const*>(static_cast<std::uintptr_t>(params.beta));
  auto const* w1_q = reinterpret_cast<void const*>(static_cast<std::uintptr_t>(params.w1_q));
  auto const* b1 = reinterpret_cast<void const*>(static_cast<std::uintptr_t>(params.b1));
  auto const* w2_q = reinterpret_cast<void const*>(static_cast<std::uintptr_t>(params.w2_q));
  auto const* b2 = reinterpret_cast<void const*>(static_cast<std::uintptr_t>(params.b2));
  auto const* fold0 = reinterpret_cast<void const*>(static_cast<std::uintptr_t>(params.fold0));
  auto const* fold1 = reinterpret_cast<void const*>(static_cast<std::uintptr_t>(params.fold1));
  auto* zout = reinterpret_cast<void*>(static_cast<std::uintptr_t>(params.z_out));
  auto const* token_mask = reinterpret_cast<std::uint8_t const*>(static_cast<std::uintptr_t>(params.token_mask));
  auto* bout0 = reinterpret_cast<void*>(static_cast<std::uintptr_t>(params.bout0));
  auto* bout1 = reinterpret_cast<void*>(static_cast<std::uintptr_t>(params.bout1));
  auto* row_sumsq = reinterpret_cast<float*>(static_cast<std::uintptr_t>(params.row_sumsq));
  auto stream = reinterpret_cast<cudaStream_t>(static_cast<std::uintptr_t>(params.stream));

  int const layers = params.bias_layers;
  int const batch = params.batch;
  int const tokens = params.tokens;
  int const padded_keys = params.padded_keys;

  if (
    z == nullptr || gamma == nullptr || beta == nullptr || w1_q == nullptr || b1 == nullptr || w2_q == nullptr
    || b2 == nullptr || fold0 == nullptr || zout == nullptr || bout0 == nullptr)
  {
    return false;
  }
  if (!std::isfinite(params.alpha1) || !std::isfinite(params.alpha2))
  {
    return false;
  }
  if (layers != 1 && layers != 2)
  {
    return false;
  }
  if (layers == 2 && (fold1 == nullptr || bout1 == nullptr))
  {
    return false;
  }
  if (batch <= 0 || tokens < 16 || tokens > 65535 || padded_keys < tokens)
  {
    return false;
  }

  std::uint64_t const rows64 = std::uint64_t(batch) * std::uint64_t(tokens) * std::uint64_t(tokens);
  if (rows64 == 0u || rows64 >= (1ull << 31))
  {
    return false;
  }
  std::uint64_t const b_elems = std::uint64_t(batch) * 12u * std::uint64_t(tokens) * std::uint64_t(padded_keys);

  if (
    !aligned16(z) || !aligned16(gamma) || !aligned16(beta) || !aligned16(w1_q) || !aligned16(b1) || !aligned16(w2_q)
    || !aligned16(b2) || !aligned16(fold0) || !aligned16(zout) || !aligned16(bout0))
  {
    return false;
  }
  if (layers == 2 && (!aligned16(fold1) || !aligned16(bout1)))
  {
    return false;
  }
  if (row_sumsq != nullptr && !aligned16(row_sumsq))
  {
    return false;
  }

  std::size_t const z_bytes = static_cast<std::size_t>(rows64) * 384u * 2u;
  std::size_t const b_bytes = static_cast<std::size_t>(b_elems) * 2u;
  std::size_t const rs_bytes = static_cast<std::size_t>(rows64) * sizeof(float);
  std::size_t const mask_bytes = static_cast<std::size_t>(batch) * static_cast<std::size_t>(tokens);
  auto overlaps_readonly = [&](void const* dst, std::size_t dst_bytes) noexcept -> bool
  {
    return ranges_overlap(dst, dst_bytes, z, z_bytes) || ranges_overlap(dst, dst_bytes, gamma, 384u * sizeof(float))
      || ranges_overlap(dst, dst_bytes, beta, 384u * sizeof(float)) || ranges_overlap(dst, dst_bytes, w1_q, 768u * 384u)
      || ranges_overlap(dst, dst_bytes, b1, 768u * 2u) || ranges_overlap(dst, dst_bytes, w2_q, 384u * 768u)
      || ranges_overlap(dst, dst_bytes, b2, 384u * 2u) || ranges_overlap(dst, dst_bytes, fold0, 12u * 384u * 2u)
      || (layers == 2 && ranges_overlap(dst, dst_bytes, fold1, 12u * 384u * 2u))
      || (token_mask != nullptr && ranges_overlap(dst, dst_bytes, token_mask, mask_bytes));
  };
  if (
    overlaps_readonly(zout, z_bytes) || overlaps_readonly(bout0, b_bytes)
    || ranges_overlap(zout, z_bytes, bout0, b_bytes))
  {
    return false;
  }
  if (layers == 2)
  {
    if (
      overlaps_readonly(bout1, b_bytes) || ranges_overlap(zout, z_bytes, bout1, b_bytes)
      || ranges_overlap(bout0, b_bytes, bout1, b_bytes))
    {
      return false;
    }
  }
  if (row_sumsq != nullptr)
  {
    if (
      overlaps_readonly(row_sumsq, rs_bytes) || ranges_overlap(row_sumsq, rs_bytes, zout, z_bytes)
      || ranges_overlap(row_sumsq, rs_bytes, bout0, b_bytes)
      || (layers == 2 && ranges_overlap(row_sumsq, rs_bytes, bout1, b_bytes)))
    {
      return false;
    }
  }

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess)
  {
    (void) cudaGetLastError();
    return false;
  }
  CachedDeviceInfo const* info = get_cached_device_info(dev);
  if (info == nullptr || info->sm_count <= 0)
  {
    return false;
  }

  Inputs p{};
  p.gamma = gamma;
  p.beta = beta;
  p.b1 = static_cast<U16 const*>(b1);
  p.b2 = static_cast<U16 const*>(b2);
  p.mask = token_mask;
  p.out0 = static_cast<U16*>(bout0);
  p.out1 = layers == 2 ? static_cast<U16*>(bout1) : nullptr;
  p.row_sumsq = row_sumsq;
  p.batch = batch;
  p.n = tokens;
  p.np = padded_keys;
  p.rows = static_cast<int>(rows64);
  p.a1 = params.alpha1;
  p.a2 = params.alpha2;
  p.masked_bias = params.mask_fill_zero ? 0u : 0xc61cc61cu;
  p.div_n = FastDiv::make(static_cast<U32>(tokens));

  bool const can_align = (tokens % 2 == 0) && (padded_keys % 2 == 0);
  bool const can_by_query = (layers == 2) && (token_mask != nullptr) && (tokens % M == 0) && (padded_keys % 8 == 0);
  if (can_by_query)
  {
    return dispatch<2, true, true>(dev, info->sm_count, p, z, w1_q, w2_q, fold0, fold1, zout, stream);
  }
  if (layers == 2 && can_align)
  {
    return dispatch<2, false, true>(dev, info->sm_count, p, z, w1_q, w2_q, fold0, fold1, zout, stream);
  }
  if (layers == 2)
  {
    return dispatch<2, false, false>(dev, info->sm_count, p, z, w1_q, w2_q, fold0, fold1, zout, stream);
  }
  if (can_align)
  {
    return dispatch<1, false, true>(dev, info->sm_count, p, z, w1_q, w2_q, fold0, nullptr, zout, stream);
  }
  return dispatch<1, false, false>(dev, info->sm_count, p, z, w1_q, w2_q, fold0, nullptr, zout, stream);
}

#undef BIOIR_SM90_TRANS_DEV

} // namespace bioir::kf_pair_transition_sm90
