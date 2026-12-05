#ifndef GUFO_KERNELS_ROCM_ADAPT_LORA_HPP_
#define GUFO_KERNELS_ROCM_ADAPT_LORA_HPP_

// Multi-LoRA shrink/expand for the per-session additive layer
// (plan/shared/survey/host.md sections 3.2.3-3.2.6). Rows of a pass belong to
// sessions in contiguous spans; each span names its session's device words
// for one matrix: up to kMaxSessionLoras (slot, scale) pairs, slot -1 for
// none. A slot is one adapter's (A, B) pair of that matrix in the model's
// device slot table. Kernels read words and slots at run time, so a
// captured graph follows changes of scales and adapter choice; only a
// session turning a matrix ON or OFF changes the launched kernels.
//
//   t[row][j][r] = word_j.scale * slot_j.scale * sum_i A_j[r][i] x[row][i]
//   y[row][c]   += sum_j sum_r B_j[brow(c)][r] t[row][j][r]
//
// brow(c) = col_base + c, or map[c] (negative: column skipped). Columns of
// y at -infinity stay -infinity. A and B are F16, sums FP32.
//
// Device code only; include from one HIP source per model. The definitions
// have internal linkage, so each including translation unit compiles and
// registers its own copy with its own flags.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "src/kernels/rocm/adapt/lora_types.hpp"

namespace gufo::kernels::rocm::adapt {

namespace {

constexpr unsigned kShrinkThreads = 256;
constexpr unsigned kShrinkChunk = 8;  // ranks reduced per pass over x
constexpr unsigned kExpandThreads = 256;
// Rows per expand block: a block whose rows share one session (a decode
// row, a prompt chunk, a score pack segment) reads each B row once for all
// of them.
constexpr unsigned kExpandRows = 32;
constexpr unsigned kExpandRankChunk = 8;  // B halves held in registers

__device__ __forceinline__ const LoraWord* RowWords(const LoraSpans& spans,
                                                    std::uint32_t row) {
  for (std::uint32_t i = 0; i < spans.count; ++i)
    if (row < spans.spans[i].end_row)
      return spans.spans[i].words;
  return nullptr;
}

/// The pair row `row` reads in `slot` (LoraRows), or -1 to skip the row.
__device__ __forceinline__ int RowPair(const LoraSlot& slot,
                                       const LoraRows& rows,
                                       std::uint32_t row) {
  if (rows.ids == nullptr)
    return 0;
  const std::int32_t e = rows.ids[row];
  const std::int32_t experts =
      slot.experts == 0 ? 1 : static_cast<std::int32_t>(slot.experts);
  return e >= 0 && e < experts ? e : -1;
}

// One block per (row, stacked adapter j).
__global__ void __launch_bounds__(kShrinkThreads)
    LoraShrinkKernel(const float* __restrict__ x, std::uint32_t ldx,
                     const LoraSlot* __restrict__ slots, LoraSpans spans,
                     float* __restrict__ t, LoraRows rows) {
  const std::uint32_t row = blockIdx.x;
  const unsigned j = blockIdx.y;
  const LoraWord* words = RowWords(spans, row);
  if (words == nullptr)
    return;
  const LoraWord word = words[j];
  if (word.slot < 0)
    return;
  const LoraSlot slot = slots[word.slot];
  const int pair = RowPair(slot, rows, row);
  if (pair < 0)
    return;
  const __half* a = slot.a + std::size_t(pair) * slot.rank * slot.in;
  const float scale = word.scale * slot.scale;
  const std::uint32_t x_row = rows.x_div > 1 ? row / rows.x_div : row;
  const float* xr = x + std::size_t{x_row} * ldx;
  float* tr = t + std::size_t{row} * kTRowFloats + std::size_t{j} * kMaxRank;
  constexpr unsigned kWarps = kShrinkThreads / 32;
  __shared__ float partial[kWarps][kShrinkChunk];
  const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (std::uint32_t r0 = 0; r0 < slot.rank; r0 += kShrinkChunk) {
    const unsigned count =
        slot.rank - r0 < kShrinkChunk ? slot.rank - r0 : kShrinkChunk;
    float sums[kShrinkChunk] = {};
    for (std::uint32_t i = threadIdx.x; i < slot.in; i += kShrinkThreads) {
      const float xi = xr[i];
#pragma unroll
      for (unsigned k = 0; k < kShrinkChunk; ++k)
        if (k < count)
          sums[k] += __half2float(a[std::size_t{r0 + k} * slot.in + i]) * xi;
    }
#pragma unroll
    for (unsigned k = 0; k < kShrinkChunk; ++k) {
      float v = sums[k];
      for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_xor(v, offset, 32);
      if (lane == 0)
        partial[warp][k] = v;
    }
    __syncthreads();
    if (threadIdx.x < count) {
      float v = 0;
      for (unsigned w = 0; w < kWarps; ++w)
        v += partial[w][threadIdx.x];
      tr[r0 + threadIdx.x] = scale * v;
    }
    __syncthreads();
  }
}

// One thread per column, kExpandRows rows per block (grid.y). A block whose
// rows all read one words pointer (and no expert ids) loads each rank chunk
// of its column's B row once, into registers, for every row of the block.
// Other blocks (several sessions, or routed experts with a pair per row)
// sum row by row.
__global__ void __launch_bounds__(kExpandThreads)
    LoraExpandKernel(float* __restrict__ y, std::uint32_t ldy,
                     std::uint32_t cols, const std::int32_t* __restrict__ map,
                     std::uint32_t col_base, const LoraSlot* __restrict__ slots,
                     LoraSpans spans, const float* __restrict__ t,
                     std::uint32_t rows, LoraRows row_map) {
  __shared__ const LoraWord* row_words[kExpandRows];
  __shared__ bool uniform;
  const std::uint32_t row0 = blockIdx.y * kExpandRows;
  const unsigned n_rows = rows - row0 < kExpandRows ? rows - row0 : kExpandRows;
  if (threadIdx.x < kExpandRows)
    row_words[threadIdx.x] =
        threadIdx.x < n_rows ? RowWords(spans, row0 + threadIdx.x) : nullptr;
  __syncthreads();
  if (threadIdx.x == 0) {
    bool same = row_map.ids == nullptr;
    for (unsigned r = 1; same && r < n_rows; ++r)
      same = row_words[r] == row_words[0];
    uniform = same;
  }
  __syncthreads();
  const std::uint32_t c = blockIdx.x * kExpandThreads + threadIdx.x;
  if (c >= cols)
    return;
  const std::int32_t brow =
      map != nullptr ? map[c] : static_cast<std::int32_t>(col_base + c);
  if (brow < 0)
    return;
  if (uniform) {
    const LoraWord* words = row_words[0];
    if (words == nullptr)
      return;
    float acc[kExpandRows] = {};
    bool any = false;
    for (unsigned j = 0; j < kMaxSessionLoras; ++j) {
      const LoraWord word = words[j];
      if (word.slot < 0)
        continue;
      const LoraSlot& slot = slots[word.slot];
      if (static_cast<std::uint32_t>(brow) >= slot.out)
        continue;
      any = true;
      const __half* b = slot.b + std::size_t(brow) * slot.rank;
      const float* tj =
          t + std::size_t{row0} * kTRowFloats + std::size_t{j} * kMaxRank;
      for (std::uint32_t k0 = 0; k0 < slot.rank; k0 += kExpandRankChunk) {
        const unsigned count = slot.rank - k0 < kExpandRankChunk
                                   ? slot.rank - k0
                                   : kExpandRankChunk;
        float bk[kExpandRankChunk];
#pragma unroll
        for (unsigned k = 0; k < kExpandRankChunk; ++k)
          bk[k] = k < count ? __half2float(b[k0 + k]) : 0.0f;
#pragma unroll
        for (unsigned r = 0; r < kExpandRows; ++r) {
          if (r < n_rows) {
            const float* tr = tj + std::size_t{r} * kTRowFloats + k0;
            float sum = 0;
#pragma unroll
            for (unsigned k = 0; k < kExpandRankChunk; ++k)
              if (k < count)
                sum += bk[k] * tr[k];
            acc[r] += sum;
          }
        }
      }
    }
    if (!any)
      return;
#pragma unroll
    for (unsigned r = 0; r < kExpandRows; ++r)
      if (r < n_rows)
        y[std::size_t{row0 + r} * ldy + c] += acc[r];
    return;
  }
  for (unsigned r = 0; r < n_rows; ++r) {
    const LoraWord* words = row_words[r];
    if (words == nullptr)
      continue;
    const std::uint32_t row = row0 + r;
    const float* tr = t + std::size_t{row} * kTRowFloats;
    float acc = 0;
    bool any = false;
    for (unsigned j = 0; j < kMaxSessionLoras; ++j) {
      const LoraWord word = words[j];
      if (word.slot < 0)
        continue;
      const LoraSlot& slot = slots[word.slot];
      if (static_cast<std::uint32_t>(brow) >= slot.out)
        continue;
      const int pair = RowPair(slot, row_map, row);
      if (pair < 0)
        continue;
      const __half* b = slot.b + std::size_t(pair) * slot.out * slot.rank +
                        std::size_t(brow) * slot.rank;
      const float* tj = tr + std::size_t{j} * kMaxRank;
      for (std::uint32_t k = 0; k < slot.rank; ++k)
        acc += __half2float(b[k]) * tj[k];
      any = true;
    }
    if (any)
      y[std::size_t{row} * ldy + c] += acc;
  }
}

/// Whether any span carries words.
inline bool AnyLora(std::span<const LoraSpan> spans) {
  for (const auto& s : spans)
    if (s.words != nullptr)
      return true;
  return false;
}

/// `rows` rows of x ([rows][ldx]) into t ([rows][kTRowFloats]). Spans count
/// rows of this launch (end rows already relative to its first row).
inline void LaunchLoraShrink(const float* x, std::uint32_t ldx,
                             const LoraSlot* slots,
                             std::span<const LoraSpan> spans, float* t,
                             std::uint32_t rows, hipStream_t stream,
                             LoraRows row_map = {}) {
  if (spans.size() > kMaxSpans)
    throw std::invalid_argument("LoRA launch exceeds eight sessions");
  if (rows == 0 || !AnyLora(spans))
    return;
  LoraSpans s{};
  s.count = static_cast<std::uint32_t>(spans.size());
  for (std::size_t i = 0; i < spans.size(); ++i)
    s.spans[i] = spans[i];
  hipLaunchKernelGGL(LoraShrinkKernel, dim3(rows, kMaxSessionLoras),
                     dim3(kShrinkThreads), 0, stream, x, ldx, slots, s, t,
                     row_map);
}

/// y[row][c] += the stacked deltas for c in [0, cols) (see the header).
inline void LaunchLoraExpand(float* y, std::uint32_t ldy, std::uint32_t cols,
                             const std::int32_t* map, std::uint32_t col_base,
                             const LoraSlot* slots,
                             std::span<const LoraSpan> spans, const float* t,
                             std::uint32_t rows, hipStream_t stream,
                             LoraRows row_map = {}) {
  if (spans.size() > kMaxSpans)
    throw std::invalid_argument("LoRA launch exceeds eight sessions");
  if (rows == 0 || cols == 0 || !AnyLora(spans))
    return;
  LoraSpans s{};
  s.count = static_cast<std::uint32_t>(spans.size());
  for (std::size_t i = 0; i < spans.size(); ++i)
    s.spans[i] = spans[i];
  hipLaunchKernelGGL(LoraExpandKernel,
                     dim3((cols + kExpandThreads - 1) / kExpandThreads,
                          (rows + kExpandRows - 1) / kExpandRows),
                     dim3(kExpandThreads), 0, stream, y, ldy, cols, map,
                     col_base, slots, s, t, rows, row_map);
}

}  // namespace
}  // namespace gufo::kernels::rocm::adapt

#endif  // GUFO_KERNELS_ROCM_ADAPT_LORA_HPP_
