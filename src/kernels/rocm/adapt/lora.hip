// Multi-LoRA shrink/expand for the per-session additive layer. Rows of a
// pass belong to sessions in contiguous spans; each span names its session's
// device words for one matrix: up to kMaxSessionLoras (slot, scale) pairs, slot
// -1 for none. A slot is one adapter's (A, B) pair of that matrix in the
// model's device slot table. Kernels read words and slots at run time, so a
// captured graph follows changes of scales and adapter choice; only a
// session turning a matrix ON or OFF changes the launched kernels.
//
//   t[row][j][r] = word_j.scale * slot_j.scale * sum_i A_j[r][i] x[row][i]
//   y[row][c]   += sum_j sum_r B_j[brow(c)][r] t[row][j][r]
//
// brow(c) = col_base + c, or map[c] (negative: column skipped). Columns of
// y at -infinity stay -infinity. A and B are F16, sums FP32; x may be F32
// or F16 rows and y F32 or F16 rows (an F16 y is rounded once per add).
// t rows hold kMaxSessionLoras x t_rank values (LoraTRank).
//
// Both kernels take blocks of neighbouring launch rows and group the rows
// of a block that read the same A (shrink) or the same B pairs (expand):
// one session's rows of a dense matrix, or one expert's rows of a list
// sorted by expert (LoraRows), read each weight once per block. Rows of
// other sessions or experts form their own groups, so any row order is
// correct; a group's rows sum in the same order as a lone row.
//
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "src/kernels/rocm/adapt/lora.hpp"

namespace gufo::kernels::rocm::adapt {

namespace {

constexpr unsigned kShrinkThreads = 256;
constexpr unsigned kShrinkChunk = 8;  // ranks reduced per pass over x
// Rows per shrink block: a group of them sharing one A reads it once.
constexpr unsigned kShrinkRows = 8;
constexpr unsigned kExpandThreads = 256;
// Rows per expand block: a group of them sharing one B reads each B row
// once for all of them.
constexpr unsigned kExpandRows = 32;
constexpr unsigned kExpandRankChunk = 8;  // B halves held in registers

__device__ __forceinline__ const LoraWord* RowWords(const LoraSpans& spans,
                                                    std::uint32_t row) {
  for (std::uint32_t i = 0; i < spans.count; ++i)
    if (row < spans.spans[i].end_row)
      return spans.spans[i].words;
  return nullptr;
}

/// The source row of launch row `i` (LoraRows), or -1 to skip it.
__device__ __forceinline__ std::int32_t SourceRow(const LoraRows& rows,
                                                  std::uint32_t i) {
  if (rows.list == nullptr)
    return static_cast<std::int32_t>(i);
  const std::uint32_t at = rows.list_first + i;
  if (rows.list_end != nullptr &&
      static_cast<std::int64_t>(at) >= std::int64_t{*rows.list_end})
    return -1;
  return rows.list[at];
}

/// The pair source row `row` reads in `slot` (LoraRows), or -1 to skip it.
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

__device__ __forceinline__ float LoraLoad(const float* p) {
  return *p;
}
__device__ __forceinline__ float LoraLoad(const __half* p) {
  return __half2float(*p);
}
__device__ __forceinline__ void LoraAdd(float* p, float v) {
  *p += v;
}
__device__ __forceinline__ void LoraAdd(__half* p, float v) {
  *p = __float2half(__half2float(*p) + v);
}

// One block per (block_rows <= kShrinkRows launch rows, stacked adapter
// j). For each group of rows sharing one A, every thread sums its strided
// part of x for eight ranks at a time; the block then reduces them.
template<typename X>
__global__ void __launch_bounds__(kShrinkThreads)
    LoraShrinkKernel(const X* __restrict__ x, std::uint32_t ldx,
                     const LoraSlot* __restrict__ slots, LoraSpans spans,
                     float* __restrict__ t, std::uint32_t rows,
                     LoraRows row_map, std::uint32_t t_rank,
                     std::uint32_t block_rows) {
  constexpr unsigned kWarps = kShrinkThreads / 32;
  constexpr unsigned kValues = kShrinkRows * kShrinkChunk;
  __shared__ const __half* row_a[kShrinkRows];
  __shared__ const X* row_x[kShrinkRows];
  __shared__ float row_scale[kShrinkRows];
  __shared__ std::int32_t row_slot[kShrinkRows];
  __shared__ float partial[kWarps][kValues];
  const std::uint32_t row0 = blockIdx.x * block_rows;
  const unsigned j = blockIdx.y;
  const std::size_t t_ld = std::size_t{kMaxSessionLoras} * t_rank;
  if (threadIdx.x < kShrinkRows) {
    const __half* a = nullptr;
    const X* xr = nullptr;
    float scale = 0;
    std::int32_t slot_index = -1;
    const std::uint32_t i = row0 + threadIdx.x;
    const std::int32_t src =
        threadIdx.x < block_rows && i < rows ? SourceRow(row_map, i) : -1;
    const LoraWord* words =
        src >= 0 ? RowWords(spans, static_cast<std::uint32_t>(src)) : nullptr;
    if (words != nullptr) {
      const LoraWord word = words[j];
      if (word.slot >= 0) {
        const LoraSlot slot = slots[word.slot];
        const int pair =
            RowPair(slot, row_map, static_cast<std::uint32_t>(src));
        if (pair >= 0 && slot.rank <= t_rank) {
          a = slot.a + std::size_t(pair) * slot.rank * slot.in;
          scale = word.scale * slot.scale;
          slot_index = word.slot;
          const auto s = static_cast<std::uint32_t>(src);
          const std::uint32_t x_row = row_map.x_div > 1 ? s / row_map.x_div : s;
          xr = x + std::size_t{x_row} * ldx;
        }
      }
    }
    row_a[threadIdx.x] = a;
    row_x[threadIdx.x] = xr;
    row_scale[threadIdx.x] = scale;
    row_slot[threadIdx.x] = slot_index;
  }
  __syncthreads();
  // Every thread derives the same groups from shared memory, so the
  // barriers below are reached uniformly.
  unsigned pending = 0;
#pragma unroll
  for (unsigned r = 0; r < kShrinkRows; ++r)
    if (row_a[r] != nullptr)
      pending |= 1U << r;
  const X* xr[kShrinkRows];
#pragma unroll
  for (unsigned r = 0; r < kShrinkRows; ++r)
    xr[r] = row_x[r];
  const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  while (pending != 0) {
    const unsigned first = static_cast<unsigned>(__ffs(pending) - 1);
    const __half* a = row_a[first];
    unsigned group = 0;
#pragma unroll
    for (unsigned r = 0; r < kShrinkRows; ++r)
      if (((pending >> r) & 1U) != 0 && row_a[r] == a)
        group |= 1U << r;
    pending &= ~group;
    const LoraSlot slot = slots[row_slot[first]];
    for (std::uint32_t r0 = 0; r0 < slot.rank; r0 += kShrinkChunk) {
      const unsigned count =
          slot.rank - r0 < kShrinkChunk ? slot.rank - r0 : kShrinkChunk;
      float sums[kShrinkRows][kShrinkChunk] = {};
      for (std::uint32_t i = threadIdx.x; i < slot.in; i += kShrinkThreads) {
        float av[kShrinkChunk];
#pragma unroll
        for (unsigned k = 0; k < kShrinkChunk; ++k)
          av[k] = k < count ? __half2float(a[std::size_t{r0 + k} * slot.in + i])
                            : 0.0f;
#pragma unroll
        for (unsigned r = 0; r < kShrinkRows; ++r) {
          if (((group >> r) & 1U) == 0)
            continue;
          const float xi = LoraLoad(xr[r] + i);
#pragma unroll
          for (unsigned k = 0; k < kShrinkChunk; ++k)
            sums[r][k] += av[k] * xi;
        }
      }
#pragma unroll
      for (unsigned r = 0; r < kShrinkRows; ++r) {
        if (((group >> r) & 1U) == 0)
          continue;
#pragma unroll
        for (unsigned k = 0; k < kShrinkChunk; ++k) {
          float v = sums[r][k];
          for (int offset = 16; offset > 0; offset /= 2)
            v += __shfl_xor(v, offset, 32);
          if (lane == 0)
            partial[warp][r * kShrinkChunk + k] = v;
        }
      }
      __syncthreads();
      if (threadIdx.x < kValues) {
        const unsigned r = threadIdx.x / kShrinkChunk;
        const unsigned k = threadIdx.x % kShrinkChunk;
        if (((group >> r) & 1U) != 0 && k < count) {
          float v = 0;
          for (unsigned w = 0; w < kWarps; ++w)
            v += partial[w][threadIdx.x];
          t[std::size_t{row0 + r} * t_ld + std::size_t{j} * t_rank + r0 + k] =
              row_scale[r] * v;
        }
      }
      __syncthreads();
    }
  }
}

// One thread per column, kExpandRows launch rows per block (grid.y). The
// rows of a block that read the same B pairs (every stacked adapter j) form
// a group: each rank chunk of the column's B row is loaded once, into
// registers, for every row of the group.
template<typename Y>
__global__ void __launch_bounds__(kExpandThreads)
    LoraExpandKernel(Y* __restrict__ y, std::uint32_t ldy, std::uint32_t cols,
                     const std::int32_t* __restrict__ map,
                     std::uint32_t col_base, const LoraSlot* __restrict__ slots,
                     LoraSpans spans, const float* __restrict__ t,
                     std::uint32_t rows, LoraRows row_map,
                     std::uint32_t t_rank) {
  __shared__ const __half* row_b[kExpandRows][kMaxSessionLoras];
  __shared__ std::int32_t row_slot[kExpandRows][kMaxSessionLoras];
  __shared__ std::int32_t row_y[kExpandRows];
  const std::uint32_t row0 = blockIdx.y * kExpandRows;
  if (threadIdx.x < kExpandRows) {
    const std::uint32_t i = row0 + threadIdx.x;
    const std::int32_t src = i < rows ? SourceRow(row_map, i) : -1;
    const LoraWord* words =
        src >= 0 ? RowWords(spans, static_cast<std::uint32_t>(src)) : nullptr;
    for (unsigned j = 0; j < kMaxSessionLoras; ++j) {
      const __half* b = nullptr;
      std::int32_t slot_index = -1;
      if (words != nullptr) {
        const LoraWord word = words[j];
        if (word.slot >= 0) {
          const LoraSlot slot = slots[word.slot];
          const int pair =
              RowPair(slot, row_map, static_cast<std::uint32_t>(src));
          if (pair >= 0 && slot.rank <= t_rank) {
            b = slot.b + std::size_t(pair) * slot.out * slot.rank;
            slot_index = word.slot;
          }
        }
      }
      row_b[threadIdx.x][j] = b;
      row_slot[threadIdx.x][j] = slot_index;
    }
    row_y[threadIdx.x] = src;
  }
  __syncthreads();
  const std::uint32_t c = blockIdx.x * kExpandThreads + threadIdx.x;
  if (c >= cols)
    return;
  const std::int32_t brow =
      map != nullptr ? map[c] : static_cast<std::int32_t>(col_base + c);
  if (brow < 0)
    return;
  const std::size_t t_ld = std::size_t{kMaxSessionLoras} * t_rank;
  std::uint32_t pending = 0;
  for (unsigned r = 0; r < kExpandRows; ++r) {
    bool any = false;
#pragma unroll
    for (unsigned j = 0; j < kMaxSessionLoras; ++j)
      any = any || row_b[r][j] != nullptr;
    if (any)
      pending |= 1U << r;
  }
  while (pending != 0) {
    const unsigned first = static_cast<unsigned>(__ffs(pending) - 1);
    std::uint32_t group = 0;
    for (unsigned r = 0; r < kExpandRows; ++r) {
      if (((pending >> r) & 1U) == 0)
        continue;
      bool same = true;
#pragma unroll
      for (unsigned j = 0; j < kMaxSessionLoras; ++j)
        same = same && row_b[r][j] == row_b[first][j];
      if (same)
        group |= 1U << r;
    }
    pending &= ~group;
    float acc[kExpandRows] = {};
    bool any = false;
    for (unsigned j = 0; j < kMaxSessionLoras; ++j) {
      const __half* bj = row_b[first][j];
      if (bj == nullptr)
        continue;
      const LoraSlot& slot = slots[row_slot[first][j]];
      if (static_cast<std::uint32_t>(brow) >= slot.out)
        continue;
      any = true;
      const __half* b = bj + std::size_t(brow) * slot.rank;
      const float* tj = t + std::size_t{row0} * t_ld + std::size_t{j} * t_rank;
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
          if (((group >> r) & 1U) == 0)
            continue;
          const float* tr = tj + std::size_t{r} * t_ld + k0;
          float sum = 0;
#pragma unroll
          for (unsigned k = 0; k < kExpandRankChunk; ++k)
            if (k < count)
              sum += bk[k] * tr[k];
          acc[r] += sum;
        }
      }
    }
    if (!any)
      continue;
#pragma unroll
    for (unsigned r = 0; r < kExpandRows; ++r)
      if (((group >> r) & 1U) != 0)
        LoraAdd(y + std::size_t(row_y[r]) * ldy + c, acc[r]);
  }
}

/// Whether any span carries words.
inline bool AnyLora(std::span<const LoraSpan> spans) {
  for (const auto& s : spans)
    if (s.words != nullptr)
      return true;
  return false;
}

inline LoraSpans PackSpans(std::span<const LoraSpan> spans) {
  if (spans.size() > kMaxSpans)
    throw std::invalid_argument("LoRA launch exceeds eight sessions");
  LoraSpans s{};
  s.count = static_cast<std::uint32_t>(spans.size());
  for (std::size_t i = 0; i < spans.size(); ++i)
    s.spans[i] = spans[i];
  return s;
}

/// `rows` launch rows (LoraRows) of x ([.][ldx], F32 or F16) into t
/// ([rows][kMaxSessionLoras * t_rank]). Spans count source rows of this
/// launch (end rows already relative to its first source row).
template<typename X>
inline void LaunchLoraShrink(const X* x, std::uint32_t ldx,
                             const LoraSlot* slots,
                             std::span<const LoraSpan> spans, float* t,
                             std::uint32_t rows, hipStream_t stream,
                             LoraRows row_map = {},
                             std::uint32_t t_rank = kMaxRank) {
  const LoraSpans s = PackSpans(spans);
  if (rows == 0 || !AnyLora(spans))
    return;
  // Routed rows in token order rarely share an expert: a block per row
  // keeps them in parallel. Dense rows and expert-sorted lists group.
  const std::uint32_t block_rows =
      row_map.ids != nullptr && row_map.list == nullptr ? 1 : kShrinkRows;
  hipLaunchKernelGGL(
      LoraShrinkKernel<X>,
      dim3((rows + block_rows - 1) / block_rows, kMaxSessionLoras),
      dim3(kShrinkThreads), 0, stream, x, ldx, slots, s, t, rows, row_map,
      t_rank, block_rows);
}

/// y[row][c] += the stacked deltas for c in [0, cols) (see the header); y
/// F32 or F16.
template<typename Y>
inline void LaunchLoraExpand(Y* y, std::uint32_t ldy, std::uint32_t cols,
                             const std::int32_t* map, std::uint32_t col_base,
                             const LoraSlot* slots,
                             std::span<const LoraSpan> spans, const float* t,
                             std::uint32_t rows, hipStream_t stream,
                             LoraRows row_map = {},
                             std::uint32_t t_rank = kMaxRank) {
  const LoraSpans s = PackSpans(spans);
  if (rows == 0 || cols == 0 || !AnyLora(spans))
    return;
  hipLaunchKernelGGL(LoraExpandKernel<Y>,
                     dim3((cols + kExpandThreads - 1) / kExpandThreads,
                          (rows + kExpandRows - 1) / kExpandRows),
                     dim3(kExpandThreads), 0, stream, y, ldy, cols, map,
                     col_base, slots, s, t, rows, row_map, t_rank);
}

}  // namespace

void LoraShrink(const float* x, std::uint32_t ldx, const LoraSlot* slots,
                std::span<const LoraSpan> spans, float* t, std::uint32_t rows,
                hipStream_t stream, LoraRows row_map, std::uint32_t t_rank) {
  LaunchLoraShrink(x, ldx, slots, spans, t, rows, stream, row_map, t_rank);
}

void LoraShrink(const __half* x, std::uint32_t ldx, const LoraSlot* slots,
                std::span<const LoraSpan> spans, float* t, std::uint32_t rows,
                hipStream_t stream, LoraRows row_map, std::uint32_t t_rank) {
  LaunchLoraShrink(x, ldx, slots, spans, t, rows, stream, row_map, t_rank);
}

void LoraExpand(float* y, std::uint32_t ldy, std::uint32_t cols,
                const std::int32_t* map, std::uint32_t col_base,
                const LoraSlot* slots, std::span<const LoraSpan> spans,
                const float* t, std::uint32_t rows, hipStream_t stream,
                LoraRows row_map, std::uint32_t t_rank) {
  LaunchLoraExpand(y, ldy, cols, map, col_base, slots, spans, t, rows, stream,
                   row_map, t_rank);
}

void LoraExpand(__half* y, std::uint32_t ldy, std::uint32_t cols,
                const std::int32_t* map, std::uint32_t col_base,
                const LoraSlot* slots, std::span<const LoraSpan> spans,
                const float* t, std::uint32_t rows, hipStream_t stream,
                LoraRows row_map, std::uint32_t t_rank) {
  LaunchLoraExpand(y, ldy, cols, map, col_base, slots, spans, t, rows, stream,
                   row_map, t_rank);
}

hipError_t LoadLoraCodeObject() noexcept {
  const void* const kernels[] = {
      reinterpret_cast<const void*>(LoraShrinkKernel<float>),
      reinterpret_cast<const void*>(LoraShrinkKernel<__half>),
      reinterpret_cast<const void*>(LoraExpandKernel<float>),
      reinterpret_cast<const void*>(LoraExpandKernel<__half>)};
  for (const void* kernel : kernels) {
    hipFuncAttributes attributes{};
    if (const auto status = hipFuncGetAttributes(&attributes, kernel);
        status != hipSuccess)
      return status;
  }
  return hipSuccess;
}

}  // namespace gufo::kernels::rocm::adapt
