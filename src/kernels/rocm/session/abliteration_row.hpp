#ifndef GUFO_KERNELS_ROCM_SESSION_ABLITERATION_ROW_HPP_
#define GUFO_KERNELS_ROCM_SESSION_ABLITERATION_ROW_HPP_

// The runtime abliteration row projection shared by the Qwen3.8-27B and
// Qwen3.8-Flash-Next kernels. Device code only; include from HIP sources.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/adapt/abliteration.hpp"

namespace gufo::kernels::rocm::session {

/// Threads per row block; the reductions below assume exactly this many.
inline constexpr unsigned kAbliterationRowThreads = 256;

/// One block projects one `hidden`-float row in place with a session's
/// device settings (AbliterationSettings::DeviceWords):
///
///   y -= w * sum_j d_j * dot(d_j, y),   j < count
///
/// over `count` consecutive orthonormal rows d_j of `directions` starting at
/// the packed row, then, with norm preservation, y *= |y_before| / |y_after|.
/// Every dot product is computed from the unprojected row in one pass, with
/// FP32 per-thread sums and a fixed tree reduction, so results are
/// deterministic. One direction without norm preservation (word 0 is the
/// bare row) runs the single-direction code verbatim, block-uniformly, so
/// its output stays bit-identical to the single-direction kernel even where
/// compiled with relaxed arithmetic. Strength 0 returns before touching
/// the row.
/// The block-shared scratch of AbliterateRowIn. Slots 0..kMax-1 of
/// `partial`: dot products; kMax: |y|^2 before; kMax + 1: after. A kernel
/// with other row paths declares it once and shares it between them.
using AbliterationRowPartial = float[::gufo::adapt::kAbliterationMaxDirections +
                                     2][kAbliterationRowThreads];
using AbliterationRowSingle = float[kAbliterationRowThreads];

__device__ inline void AbliterateRowIn(
    AbliterationRowPartial& partial, AbliterationRowSingle& single,
    float* __restrict__ row, const float* __restrict__ directions,
    const float* __restrict__ settings, std::uint32_t weight_index,
    std::uint32_t hidden, const float* weights = nullptr) {
  constexpr unsigned kMax = ::gufo::adapt::kAbliterationMaxDirections;
  const float weight = weights ? 1.0F : settings[weight_index];
  if (weight == 0)
    return;
  const std::uint32_t word = __float_as_uint(settings[0]);
  if (word <= ::gufo::adapt::kAbliterationRowMask) {
    // The single-direction projection, unchanged.
    const float* direction = directions + std::size_t{word} * hidden;
    float sum = 0;
    for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x)
      sum += row[i] * direction[i];
    single[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned step = kAbliterationRowThreads / 2; step; step >>= 1) {
      if (threadIdx.x < step)
        single[threadIdx.x] += single[threadIdx.x + step];
      __syncthreads();
    }
    const float amount = weight * single[0];
    for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x)
      row[i] -= amount * direction[i];
    return;
  }
  const unsigned count =
      ((word >> ::gufo::adapt::kAbliterationCountShift) & (kMax - 1)) + 1;
  if (weights) {
    bool active = false;
    for (unsigned j = 0; j < count; ++j)
      active |= weights[j] != 0.0F;
    if (!active)
      return;
  }
  const bool preserve =
      (word & ::gufo::adapt::kAbliterationPreserveNormBit) != 0;
  const float* direction =
      directions +
      std::size_t{word & ::gufo::adapt::kAbliterationRowMask} * hidden;
  const unsigned t = threadIdx.x;
  float sums[kMax];
#pragma unroll
  for (unsigned j = 0; j < kMax; ++j)
    sums[j] = 0;
  float before = 0;
  for (std::uint32_t i = t; i < hidden; i += blockDim.x) {
    const float y = row[i];
#pragma unroll
    for (unsigned j = 0; j < kMax; ++j)
      if (j < count)
        sums[j] += y * direction[std::size_t{j} * hidden + i];
    if (preserve)
      before += y * y;
  }
#pragma unroll
  for (unsigned j = 0; j < kMax; ++j)
    if (j < count)
      partial[j][t] = sums[j];
  partial[kMax][t] = before;
  __syncthreads();
  for (unsigned step = kAbliterationRowThreads / 2; step; step >>= 1) {
    if (t < step) {
#pragma unroll
      for (unsigned j = 0; j < kMax; ++j)
        if (j < count)
          partial[j][t] += partial[j][t + step];
      if (preserve)
        partial[kMax][t] += partial[kMax][t + step];
    }
    __syncthreads();
  }
  float amounts[kMax];
#pragma unroll
  for (unsigned j = 0; j < kMax; ++j)
    amounts[j] =
        j < count ? (weights ? weights[j] : weight) * partial[j][0] : 0.0F;
  float after = 0;
  for (std::uint32_t i = t; i < hidden; i += blockDim.x) {
    float y = row[i];
#pragma unroll
    for (unsigned j = 0; j < kMax; ++j)
      if (j < count)
        y -= amounts[j] * direction[std::size_t{j} * hidden + i];
    row[i] = y;
    if (preserve)
      after += y * y;
  }
  if (!preserve)
    return;
  // Each thread rescales only the elements it wrote, so the row needs no
  // barrier; the norm reduction does.
  partial[kMax + 1][t] = after;
  __syncthreads();
  for (unsigned step = kAbliterationRowThreads / 2; step; step >>= 1) {
    if (t < step)
      partial[kMax + 1][t] += partial[kMax + 1][t + step];
    __syncthreads();
  }
  const float squared_before = partial[kMax][0];
  const float squared_after = partial[kMax + 1][0];
  // A row projected to exactly zero has no direction to rescale.
  if (!(squared_after > 0))
    return;
  const float scale = sqrtf(squared_before / squared_after);
  for (std::uint32_t i = t; i < hidden; i += blockDim.x)
    row[i] *= scale;
}

__device__ inline void AddDirection(float* row, const float* directions,
                                    const float* settings,
                                    unsigned weight_index, unsigned layer,
                                    unsigned hidden) {
  const std::uint32_t word = __float_as_uint(settings[0]);
  const float weight = settings[weight_index];
  if (weight == 0)
    return;
  const std::uint32_t stride =
      ((word >> ::gufo::adapt::kAbliterationCountShift) & 7U) + 1;
  const float* direction =
      directions + std::size_t{(word & ::gufo::adapt::kAbliterationRowMask) +
                               layer * stride} *
                       hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x)
    row[i] += weight * direction[i];
}
template<bool Extended, typename Rows>
__launch_bounds__(kAbliterationRowThreads) __global__
    void Project(float* output, const float* directions, Rows rows,
                 unsigned weight_index, unsigned layer, unsigned hidden,
                 unsigned streams) {
  const float* settings = rows(blockIdx.x / streams);
  if (!settings)
    return;
  float* row = output + size_t(blockIdx.x) * hidden;
  const float* weights = nullptr;
  if constexpr (Extended) {
    const unsigned bits = __float_as_uint(settings[0]);
    if (bits & adapt::kAbliterationWeightedBit)
      weights =
          settings + 1 + (weight_index - 1) * adapt::kAbliterationMaxDirections;
    else if (bits & adapt::kAbliterationAddBit) {
      AddDirection(row, directions, settings, weight_index, layer, hidden);
      return;
    }
  }
  __shared__ AbliterationRowPartial partial;
  __shared__ AbliterationRowSingle single;
  AbliterateRowIn(partial, single, row, directions, settings, weight_index,
                  hidden, weights);
}

template<unsigned Blocks, typename Rows>
__global__ void AddMasked(float* output, const float* directions, Rows rows,
                          std::uint32_t weight_index, std::uint32_t layer,
                          std::uint32_t hidden, std::uint32_t streams,
                          std::uint32_t block_words) {
  const unsigned token = blockIdx.x / streams;
  const float* adds = nullptr;
  std::uint32_t mask = 0;
  for (unsigned i = 0; i < rows.count; ++i)
    if (token < rows.spans[i].end_row) {
      adds = rows.spans[i].adds;
      mask = rows.spans[i].mask;
      break;
    }
  if (adds == nullptr)
    return;
  float* row = output + std::size_t{blockIdx.x} * hidden;
  for (unsigned a = 0; a < Blocks && mask; ++a, mask >>= 1) {
    if (!(mask & 1U))
      continue;
    const float* settings = adds + std::size_t{a} * block_words;
    AddDirection(row, directions, settings, weight_index, layer, hidden);
  }
}
template<typename List>
__global__ void DetectorScores(const float* __restrict__ res,
                               const float* __restrict__ directions, List list,
                               float* __restrict__ scores, std::uint32_t stride,
                               std::uint32_t hidden, std::uint32_t streams) {
  constexpr unsigned kThreads =
      ::gufo::kernels::rocm::session::kAbliterationRowThreads;
  __shared__ float partial[kThreads];
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t which = blockIdx.y;
  const float* direction =
      directions + std::size_t{list.detector[which]} * hidden;
  const float* x = res + std::size_t{row} * streams * hidden;
  float sum = 0;
  for (std::uint32_t s = 0; s < streams; ++s)
    for (std::uint32_t i = threadIdx.x; i < hidden; i += kThreads)
      sum += x[std::size_t{s} * hidden + i] * direction[i];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned step = kThreads / 2; step; step >>= 1) {
    if (threadIdx.x < step)
      partial[threadIdx.x] += partial[threadIdx.x + step];
    __syncthreads();
  }
  if (threadIdx.x == 0)
    scores[std::size_t{row} * stride + list.column[which]] =
        partial[0] / static_cast<float>(streams);
}

}  // namespace gufo::kernels::rocm::session

#endif  // GUFO_KERNELS_ROCM_SESSION_ABLITERATION_ROW_HPP_
