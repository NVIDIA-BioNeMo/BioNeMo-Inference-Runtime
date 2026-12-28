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

#ifndef BIOIR_CPP_KERNELS_KF_PAIR_TRANSITION_SM90_LAUNCHER_H_
#define BIOIR_CPP_KERNELS_KF_PAIR_TRANSITION_SM90_LAUNCHER_H_

#include <cstddef>
#include <cstdint>

namespace bioir::kf_pair_transition_sm90
{

// Single-pass SM90a E4M3 PairTransition (width=384, hidden=768, ReLU, eps=1e-5) fused with
// BF16 masked residual, RMSNorm attention pair-bias projection (1 or 2 layers, 12 heads each),
// and optional FP32 row sum-of-squares for pair recycling.
struct LaunchParams
{
  std::uint64_t z_in{};       // [B, N, N, 384] bf16 contiguous
  std::uint64_t gamma{};      // [384] fp32
  std::uint64_t beta{};       // [384] fp32
  std::uint64_t w1_q{};       // [768, 384] e4m3 (uint8)
  float alpha1{1.0f};         // max_abs(w1) / 448.0f
  std::uint64_t b1{};         // [768] bf16
  std::uint64_t w2_q{};       // [384, 768] e4m3 (uint8)
  float alpha2{1.0f};         // max_abs(w2) / 448.0f
  std::uint64_t b2{};         // [384] bf16
  std::uint64_t fold0{};      // [12, 384] bf16 folded RMSNorm*proj_z weight for layer 0
  std::uint64_t fold1{};      // [12, 384] bf16 for layer 1 (0 when bias_layers == 1)
  std::uint64_t z_out{};      // [B, N, N, 384] bf16 contiguous (must not overlap z_in)
  std::uint64_t token_mask{}; // [B, N] uint8/bool (0 if unmasked)
  std::uint64_t bout0{};      // [B, 12, N, padded_keys] bf16 contiguous
  std::uint64_t bout1{};      // [B, 12, N, padded_keys] bf16 (0 when bias_layers == 1)
  std::uint64_t row_sumsq{};  // [B, N, N] fp32 contiguous (0 if not requested)
  std::int32_t batch{};
  std::int32_t tokens{};
  std::int32_t padded_keys{};
  std::int32_t bias_layers{1}; // 1 or 2
  bool mask_fill_zero{true};   // true -> masked bias entries written as 0.0f, false -> -1e4
  std::uint64_t stream{};
};

// Non-throwing SM90 capability and environment-flag probe for the active CUDA device.
bool is_supported() noexcept;

// Max-abs per-tensor BF16 -> E4M3 weight quantization (alpha = max_abs / 448.0f).
// Runs on `stream`, syncs to read back the scalar amax, and throws on invalid input or CUDA failure.
float quantize_weight(std::uint64_t bf16_src, std::uint64_t e4m3_dst, std::size_t count, std::uint64_t stream);

// Validate inputs and launch the persistent SM90a kernel; returns false when declined.
bool launch(LaunchParams const& params) noexcept;

} // namespace bioir::kf_pair_transition_sm90

#endif // BIOIR_CPP_KERNELS_KF_PAIR_TRANSITION_SM90_LAUNCHER_H_
