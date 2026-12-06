// Multi-LoRA shrink/expand for the per-session additive layer. Rows of a
// pass belong to sessions in contiguous spans; each span names its session's
// device words for one matrix: up to row_map.stack (slot, scale) pairs, slot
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
// t rows hold row_map.stack x t_rank values (LoraTRank).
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

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iterator>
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
  row += spans.first_row;
  const auto* table = spans.table ? spans.table : &spans.single;
  for (std::uint32_t i = 0; i < spans.count; ++i)
    if (row < table[i].end_row)
      return table[i].words ? table[i].words + spans.word_offset : nullptr;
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
  const std::size_t t_ld = std::size_t{row_map.stack} * t_rank;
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
  __shared__ const LoraWord* row_words[kExpandRows];
  __shared__ std::int32_t row_expert[kExpandRows], row_y[kExpandRows];
  const std::uint32_t row0 = blockIdx.y * kExpandRows;
  if (threadIdx.x < kExpandRows) {
    const auto i = row0 + threadIdx.x;
    const auto src = i < rows ? SourceRow(row_map, i) : -1;
    row_words[threadIdx.x] = src >= 0 ? RowWords(spans, src) : nullptr;
    row_expert[threadIdx.x] = src >= 0 && row_map.ids ? row_map.ids[src] : 0;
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
  const std::size_t t_ld = std::size_t{row_map.stack} * t_rank;
  std::uint32_t pending = 0;
  for (unsigned r = 0; r < kExpandRows; ++r) {
    if (row_words[r])
      pending |= 1U << r;
  }
  while (pending != 0) {
    const unsigned first = static_cast<unsigned>(__ffs(pending) - 1);
    std::uint32_t group = 0;
    for (unsigned r = 0; r < kExpandRows; ++r) {
      if (((pending >> r) & 1U) == 0)
        continue;
      if (row_words[r] == row_words[first] &&
          row_expert[r] == row_expert[first])
        group |= 1U << r;
    }
    pending &= ~group;
    float acc[kExpandRows] = {};
    bool any = false;
    for (unsigned j = 0; j < row_map.stack; ++j) {
      const auto word = row_words[first][j];
      if (word.slot < 0)
        continue;
      const auto& slot = slots[word.slot];
      const int pair = RowPair(slot, row_map, row_y[first]);
      if (pair < 0 || slot.rank > t_rank ||
          static_cast<std::uint32_t>(brow) >= slot.out)
        continue;
      any = true;
      const __half* b =
          slot.b + (std::size_t(pair) * slot.out + brow) * slot.rank;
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

/// `rows` launch rows (LoraRows) of x ([.][ldx], F32 or F16) into t
/// ([rows][row_map.stack * t_rank]). Spans count source rows of this
/// launch (end rows already relative to its first source row).
template<typename X>
inline void LaunchLoraShrink(const X* x, std::uint32_t ldx,
                             const LoraSlot* slots, LoraSpans spans, float* t,
                             std::uint32_t rows, hipStream_t stream,
                             LoraRows row_map = {},
                             std::uint32_t t_rank = kDefaultRankStride) {
  if (!row_map.stack || rows == 0 ||
      (!spans.count || (!spans.table && !spans.single.words)))
    return;
  // Routed rows in token order rarely share an expert: a block per row
  // keeps them in parallel. Dense rows and expert-sorted lists group.
  const std::uint32_t block_rows =
      row_map.ids != nullptr && row_map.list == nullptr ? 1 : kShrinkRows;
  hipLaunchKernelGGL(LoraShrinkKernel<X>,
                     dim3((rows + block_rows - 1) / block_rows, row_map.stack),
                     dim3(kShrinkThreads), 0, stream, x, ldx, slots, spans, t,
                     rows, row_map, t_rank, block_rows);
}

/// y[row][c] += the stacked deltas for c in [0, cols) (see the header); y
/// F32 or F16.
template<typename Y>
inline void LaunchLoraExpand(Y* y, std::uint32_t ldy, std::uint32_t cols,
                             const std::int32_t* map, std::uint32_t col_base,
                             const LoraSlot* slots, LoraSpans spans,
                             const float* t, std::uint32_t rows,
                             hipStream_t stream, LoraRows row_map = {},
                             std::uint32_t t_rank = kDefaultRankStride) {
  if (!row_map.stack || rows == 0 || cols == 0 ||
      (!spans.count || (!spans.table && !spans.single.words)))
    return;
  hipLaunchKernelGGL(LoraExpandKernel<Y>,
                     dim3((cols + kExpandThreads - 1) / kExpandThreads,
                          (rows + kExpandRows - 1) / kExpandRows),
                     dim3(kExpandThreads), 0, stream, y, ldy, cols, map,
                     col_base, slots, spans, t, rows, row_map, t_rank);
}

// One block owns a disjoint K interval of one input row. Cooperating waves
// take ranks of every projection/adapter and every expert fed by that row.
constexpr unsigned kWave = 32;
struct DecodeGeometry {
  const float* x;
  const __half* x_half;
  const LoraSlot* slots;
  float* partial;
  LoraRows map;
  std::uint32_t ldx, rows, rank, count, splits, grain;
};
struct DecodeGroup {
  DecodeGeometry g;
  const LoraDecodeProjection* projections;
  LoraDecodeProjection single;
  __device__ const LoraDecodeProjection& At(unsigned p) const {
    return projections ? projections[p] : single;
  }
};

__device__ __forceinline__ float* DecodePartials(const DecodeGeometry& g,
                                                 unsigned p, unsigned row,
                                                 unsigned j) {
  return g.partial + ((std::size_t{p} * g.rows + row) * g.map.stack + j) *
                         g.rank * g.splits;
}

__global__ void __launch_bounds__(kShrinkThreads)
    LoraDecodeShrinkKernel(const DecodeGroup group) {
  extern __shared__ float tile[];
  const auto& g = group.g;
  const auto stripes = (std::size_t{g.ldx} + g.grain - 1) / g.grain;
  const auto begin = (stripes * blockIdx.x / g.splits) * g.grain;
  const auto end = (stripes * (blockIdx.x + 1) / g.splits) * g.grain;
  const unsigned lane = threadIdx.x % kWave, warp = threadIdx.x / kWave;
  const auto first = std::size_t{blockIdx.y} * g.map.x_div;
  const std::size_t x_offset = std::size_t{blockIdx.y} * g.ldx + begin;
  std::size_t loaded = 0;
  for (unsigned p = 0; p < g.count; ++p) {
    for (auto row = first; row < first + g.map.x_div && row < g.rows; ++row) {
      const auto* words = RowWords(group.At(p).spans, row);
      if (!words)
        continue;
      for (unsigned j = 0; j < g.map.stack; ++j) {
        if (words[j].slot < 0)
          continue;
        const auto& slot = g.slots[words[j].slot];
        const int expert = RowPair(slot, g.map, row);
        if (expert < 0 || slot.rank > g.rank)
          continue;
        // A strided projection can occupy only a prefix of its input row.
        const auto stop = end < slot.in ? end : slot.in;
        const auto n = stop > begin ? stop - begin : 0;
        if (n > loaded) {
          for (auto i = loaded + threadIdx.x; i < n; i += blockDim.x)
            tile[i] = g.x_half ? LoraLoad(g.x_half + x_offset + i)
                               : LoraLoad(g.x + x_offset + i);
          __syncthreads();
          loaded = n;
        }
        auto* partial = DecodePartials(g, p, row, j);
        for (unsigned r = warp; r < slot.rank; r += kShrinkThreads / kWave) {
          float dot = 0;
          for (std::size_t i = lane; i < n; i += kWave) {
            const auto at =
                (std::size_t(expert) * slot.rank + r) * slot.in + begin + i;
            dot += tile[i] * LoraLoad(slot.a + at);
          }
          for (unsigned step = kWave / 2; step; step /= 2)
            dot += __shfl_down(dot, step, kWave);
          if (lane == 0)
            partial[std::size_t{r} * g.splits + blockIdx.x] = dot;
        }
      }
    }
  }
}

// Fold partials in a fixed order into LDS once per output tile. One block
// writes one disjoint projection tile, including its stacked deltas.
__global__ void __launch_bounds__(kExpandThreads)
    LoraDecodeExpandKernel(const DecodeGroup group) {
  extern __shared__ float coeff[];
  const auto& g = group.g;
  const unsigned p = blockIdx.z, row = blockIdx.y;
  const auto& dst = group.At(p);
  const std::size_t first = std::size_t{blockIdx.x} * kExpandThreads;
  if (first >= dst.cols)
    return;
  const auto* words = RowWords(dst.spans, row);
  if (!words)
    return;
  const auto c = first + threadIdx.x;
  const std::int64_t brow = c >= dst.cols
                                ? -1
                                : (dst.map ? std::int64_t{dst.map[c]}
                                           : std::int64_t(dst.col_base + c));
  float delta = 0;
  bool written = false;
  for (unsigned j = 0; j < g.map.stack; ++j) {
    if (words[j].slot < 0)
      continue;
    const auto& slot = g.slots[words[j].slot];
    const int expert = RowPair(slot, g.map, row);
    if (expert < 0 || slot.rank > g.rank)
      continue;
    const auto* partial = DecodePartials(g, p, row, j);
    const unsigned lane = threadIdx.x % kWave, warp = threadIdx.x / kWave;
    for (unsigned r = warp; r < slot.rank; r += kExpandThreads / kWave) {
      float sum = 0;
      for (unsigned s = lane; s < g.splits; s += kWave)
        sum += partial[std::size_t{r} * g.splits + s];
      for (unsigned step = kWave / 2; step; step /= 2)
        sum += __shfl_down(sum, step, kWave);
      if (lane == 0)
        coeff[r] = (words[j].scale * slot.scale) * sum;
    }
    __syncthreads();
    if (brow >= 0 && brow < slot.out) {
      const auto* b =
          slot.b + (std::size_t(expert) * slot.out + brow) * slot.rank;
      for (unsigned r = 0; r < slot.rank; ++r)
        delta += LoraLoad(b + r) * coeff[r];
      written = true;
    }
    __syncthreads();
  }
  if (written) {
    const auto offset = std::size_t{row} * dst.ldy + c;
    if (dst.y_half)
      LoraAdd(dst.y_half + offset, delta);
    else
      LoraAdd(dst.y + offset, delta);
  }
}

// One wave installs a packet. The host may reuse its storage as soon as the
// launch returns, including during capture and replay on another stream.
template<class T>
struct DescriptorPacket {
  T entries[kWave];
};
template<class T>
__global__ void StoreDescriptors(T* destination, DescriptorPacket<T> packet,
                                 unsigned count) {
  if (threadIdx.x < count)
    destination[threadIdx.x] = packet.entries[threadIdx.x];
}
template<class T>
void StoreTable(T* destination, std::span<const T> entries,
                hipStream_t stream) {
  while (!entries.empty()) {
    DescriptorPacket<T> packet{};
    const auto n = std::min<std::size_t>(entries.size(), kWave);
    std::copy_n(entries.begin(), n, packet.entries);
    hipLaunchKernelGGL((StoreDescriptors<T>), dim3(1), dim3(kWave), 0, stream,
                       destination, packet, static_cast<unsigned>(n));
    if (const auto status = hipGetLastError(); status != hipSuccess)
      throw std::runtime_error(hipGetErrorString(status));
    entries = entries.subspan(n);
    destination += n;
  }
}

}  // namespace

void LoraShrink(const float* x, std::uint32_t ldx, const LoraSlot* slots,
                LoraSpans spans, float* t, std::uint32_t rows,
                hipStream_t stream, LoraRows row_map, std::uint32_t t_rank) {
  LaunchLoraShrink(x, ldx, slots, spans, t, rows, stream, row_map, t_rank);
}

void LoraShrink(const __half* x, std::uint32_t ldx, const LoraSlot* slots,
                LoraSpans spans, float* t, std::uint32_t rows,
                hipStream_t stream, LoraRows row_map, std::uint32_t t_rank) {
  LaunchLoraShrink(x, ldx, slots, spans, t, rows, stream, row_map, t_rank);
}

void LoraExpand(float* y, std::uint32_t ldy, std::uint32_t cols,
                const std::int32_t* map, std::uint32_t col_base,
                const LoraSlot* slots, LoraSpans spans, const float* t,
                std::uint32_t rows, hipStream_t stream, LoraRows row_map,
                std::uint32_t t_rank) {
  LaunchLoraExpand(y, ldy, cols, map, col_base, slots, spans, t, rows, stream,
                   row_map, t_rank);
}

void LoraExpand(__half* y, std::uint32_t ldy, std::uint32_t cols,
                const std::int32_t* map, std::uint32_t col_base,
                const LoraSlot* slots, LoraSpans spans, const float* t,
                std::uint32_t rows, hipStream_t stream, LoraRows row_map,
                std::uint32_t t_rank) {
  LaunchLoraExpand(y, ldy, cols, map, col_base, slots, spans, t, rows, stream,
                   row_map, t_rank);
}

void StoreLoraSpans(LoraSpan* device, std::span<const LoraSpan> entries,
                    hipStream_t stream) {
  StoreTable(device, entries, stream);
}

bool TryLoraDecode(const float* x, const __half* x_half, std::uint32_t ldx,
                   const LoraSlot* slots,
                   std::span<const LoraDecodeProjection> projections,
                   std::span<LoraDecodeProjection> device_projections,
                   std::uint32_t rows, LoraRows row_map, std::uint32_t t_rank,
                   std::uint32_t compute_units, std::span<float> scratch,
                   hipStream_t stream) {
  if (projections.empty() || !rows || !row_map.stack)
    return true;
  unsigned cols = 0;
  for (const auto& view : projections) {
    cols = std::max(cols, view.cols);
  }
  if (!cols)
    return true;
  row_map.x_div = std::max(row_map.x_div, 1u);
  const auto input_rows = 1 + (rows - 1) / row_map.x_div;
  DecodeGroup group{};
  const auto small_rows = row_map.ids ? kExpandRows : kShrinkRows;
  if (row_map.list || input_rows > small_rows || !ldx || !t_rank ||
      !compute_units ||
      (projections.size() > 1 &&
       projections.size() > device_projections.size()))
    return false;
  const std::size_t per_split =
      projections.size() * rows * row_map.stack * t_rank;
  // Narrow K stripes still expose one block per CU on the loaded device
  // when just one token and one adapter rank are live.
  const auto grain =
      std::min(kWave, std::bit_floor(std::max(1u, ldx / compute_units)));
  const auto stripes = (std::size_t{ldx} + grain - 1) / grain;
  const auto splits = std::min(stripes, scratch.size() / per_split);
  if (!splits)
    return false;
  const auto tile = ((stripes + splits - 1) / splits) * grain;
  // gfx1151 has 64 KiB of LDS per workgroup.
  if (std::max<std::size_t>(tile, t_rank) * sizeof(float) > 64 * 1024)
    return false;
  if (projections.size() == 1)
    group.single = projections.front();
  else {
    group.projections = device_projections.data();
    StoreTable(device_projections.data(), projections, stream);
  }
  group.g = {x,
             x_half,
             slots,
             scratch.data(),
             row_map,
             ldx,
             rows,
             t_rank,
             static_cast<unsigned>(projections.size()),
             static_cast<unsigned>(splits),
             grain};
  hipLaunchKernelGGL(LoraDecodeShrinkKernel, dim3(splits, input_rows),
                     dim3(kShrinkThreads), tile * sizeof(float), stream, group);
  hipLaunchKernelGGL(LoraDecodeExpandKernel,
                     dim3(1 + (cols - 1) / kExpandThreads, rows, group.g.count),
                     dim3(kExpandThreads), t_rank * sizeof(float), stream,
                     group);
  return true;
}

hipError_t LoadLoraCodeObject() noexcept {
  const void* const kernels[] = {
      reinterpret_cast<const void*>(StoreDescriptors<LoraSpan>),
      reinterpret_cast<const void*>(StoreDescriptors<LoraDecodeProjection>),
      reinterpret_cast<const void*>(LoraDecodeShrinkKernel),
      reinterpret_cast<const void*>(LoraDecodeExpandKernel),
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
