#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "src/core/quant/exl3/experts.hpp"
#include "src/core/quant/exl3/gemv.hpp"
#include "src/core/quant/exl3/prefill_gemm.hpp"
#include "src/core/quant/exl3/trellis.hpp"
#include "src/kernels/rocm/embedding/gather.hpp"
#include "src/kernels/rocm/moe/exl3_activation.hpp"
#include "src/kernels/rocm/moe/group.hpp"

namespace gufo::quant::exl3 {
namespace {
namespace ex = quant::exl3;
namespace arithmetic = gufo::hip::exl3;
using arithmetic::Half2;
void Check() {
  const auto status = hipGetLastError();
  if (status != hipSuccess)
    throw std::runtime_error(std::string("EXL3: ") + hipGetErrorString(status));
}

// The same input rotation feeds one bank or a paired gate/up projection.
template<bool Paired, class Rows>
__global__ void RotateExpertRows(const ex::DeviceLinear* gate,
                                 const ex::DeviceLinear* up, Rows rows,
                                 const float* input, std::uint16_t* gate_out,
                                 std::uint16_t* up_out, unsigned width,
                                 unsigned divisor) {
  const unsigned lane = threadIdx.x, first = blockIdx.x * 128 + lane * 4;
  for (unsigned row = blockIdx.y; row < rows.Count(); row += gridDim.y) {
    const auto e = rows.Expert(row);
    const auto at = std::size_t{row} * width;
    float x[4];
    __builtin_memcpy(
        x, input + std::size_t{rows.Slot(row) / divisor} * width + first,
        sizeof(x));
    const auto rotate = [&](const ex::DeviceLinear* bank,
                            std::uint16_t* output) {
      float v[4];
      __builtin_memcpy(v, x, sizeof(v));
      arithmetic::RotateInputSegment(
          v, lane, first, reinterpret_cast<const _Float16*>(bank[e].suh),
          reinterpret_cast<_Float16*>(output) + at, 0, 1, true);
    };
    rotate(gate, gate_out);
    if constexpr (Paired)
      rotate(up, up_out);
  }
}

// The down slab can be entirely FP16 subnormal after SwiGLU. Widen its
// operands before arithmetic and pin the boundary so LLVM cannot fold it
// back into half/mixed instructions under this TU's fast-math flags.
__device__ __forceinline__ float DotPairF32(Half2 w, Half2 x, float acc) {
  float w0 = static_cast<float>(w.x);
  float w1 = static_cast<float>(w.y);
  float x0 = static_cast<float>(x.x);
  float x1 = static_cast<float>(x.y);
  asm volatile("" : "+v"(w0), "+v"(w1), "+v"(x0), "+v"(x1));
  acc = __builtin_fmaf(w0, x0, acc);
  return __builtin_fmaf(w1, x1, acc);
}

// Waves per routed GEMV block: adjacent output tiles of the same expert
// tile. Each wave's arithmetic is that of a one-wave block; packing only
// divides the block count by four (R=1 with one tile per wave would
// otherwise launch 40 x 10 x 2 gate/up and 160 x 10 down one-wave blocks).
constexpr unsigned kRoutedWaves = 4;

// Per-workgroup LDS budget for staged FP16 activations. Multirow blocks use
// at most 8 KiB, leaving room for 16 four-wave blocks per WGP.
constexpr unsigned kRoutedStageHalves = 8 * 1024 / sizeof(_Float16);
constexpr unsigned RoutedStageHalves(unsigned rows) {
  return rows == 1 ? 5 * 1024 / sizeof(_Float16) : kRoutedStageHalves;
}

// One wave owns Tiles adjacent output tiles and up to eight actual rows of
// one expert; each tile's arithmetic is the one-tile wave's. No
// floating-point atomics or masked reads from absent assignment rows.
// The block stages its rows' activations in LDS (`stage`,
// RoutedStageHalves(MaxRows) halves) once per K chunk, so the K loop issues
// only trellis global loads: an activation global load at its use made the
// wave wait for the next tile group's loads too (vmcnt counts in order).
// Every wave of the block reaches the staging barriers; a wave past the
// last output tile computes a duplicate of it and stores nothing.
template<int Bits, bool FullPrecision, unsigned MaxRows = 8,
         bool Scaled = false, bool ExactRows = false, unsigned Tiles = 1>
__device__ __forceinline__ void RoutedGemvBody(
    const ex::DeviceLinear* gate, const ex::DeviceLinear* up,
    const Exl3RouteTile* tiles, unsigned tile, const std::uint16_t* input,
    float* gate_y, float* up_y, unsigned k, unsigned n, unsigned assignments,
    const std::int32_t* exponents, _Float16* stage) {
  // A count past MaxRows (never built) would stage past `stage`.
  auto tile_rows = tiles[tile];
  tile_rows.count = min(tile_rows.count, MaxRows);
  const unsigned projection = blockIdx.z;
  const auto& l = (projection == 0 ? gate : up)[tile_rows.expert];
  const unsigned lane = threadIdx.x % 32;
  const unsigned r0 = (lane % 4) * 2;
  const unsigned n_tiles = n / 16;
  const unsigned wave_tile =
      (blockIdx.x * kRoutedWaves + threadIdx.x / 32) * Tiles;
  bool live[Tiles];
  unsigned nt[Tiles];
#pragma unroll
  for (unsigned t = 0; t < Tiles; ++t) {
    live[t] = wave_tile + t < n_tiles;
    nt[t] = live[t] ? wave_tile + t : n_tiles - 1;
  }
  if (n_tiles == 0)
    return;
  float a[Tiles][MaxRows]{}, b[Tiles][MaxRows]{};
  const auto lw = arithmetic::MakeLaneWindow<Bits>(lane);
  const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis);
  const auto* x = reinterpret_cast<const _Float16*>(input) +
                  std::size_t{projection} * assignments * k;
  // Tiles are fetched kAhead at a time so a wave keeps several loads in
  // flight (one tile per iteration left decode latency-bound, ~150 GB/s);
  // they are decoded and accumulated in K order exactly as before. The
  // next group's loads are issued before this group is decoded, so the
  // wave never drains to zero loads in flight at a group boundary (the
  // short K = 640 down projection has ten such boundaries per row). Indices
  // past the end clamp to the last tile, already cached by this group.
  constexpr unsigned kAhead = 4;
  const unsigned k_tiles = k / 16;
  // Global, not flat, loads: a flat load also counts against lgkmcnt, so a
  // scalar wait in the loop would drain the group still in flight.
  using GlobalDword = const __attribute__((address_space(1))) std::uint32_t;
  const auto fetch =
      [&](unsigned kt0, std::uint32_t (&raw)[kAhead][Tiles][3])
          __attribute__((always_inline)) {
#pragma unroll
            for (unsigned u = 0; u < kAhead; ++u) {
              const unsigned kt = min(kt0 + u, k_tiles - 1);
#pragma unroll
              for (unsigned t = 0; t < Tiles; ++t) {
                // An address-space conversion is spelled as a C cast.
                const auto* tile =
                    (GlobalDword*)(trellis +
                                   (std::size_t{kt} * (n / 16) + nt[t]) *
                                       arithmetic::TileDwords(Bits));
                raw[u][t][0] = tile[lw.o0];
                raw[u][t][1] = tile[lw.o1];
                raw[u][t][2] = tile[lw.o2];
              }
            }
          };
  if (k_tiles == 0)
    return;
  // K tiles per staged chunk (a whole number of fetch groups) and the
  // block's staging work: 16-byte vectors, two per tile row, spread over
  // the block's threads (at most four per thread), each load followed by
  // its guarded store (a round trip per vector): issuing them all first
  // kept 30-50 more VGPRs live through the K loop at R3-R8, and a staged
  // array of them went to scratch (and 48 KiB of promoted LDS) in the
  // multi-body R3/R4/R8 kernels.
  constexpr unsigned kChunk =
      RoutedStageHalves(MaxRows) / (MaxRows * 16) / kAhead * kAhead;
  constexpr unsigned kRowHalves = kChunk * 16;
  constexpr unsigned kThreads = 32 * kRoutedWaves;
  constexpr unsigned kPerThread =
      (MaxRows * kChunk * 2 + kThreads - 1) / kThreads;
  static_assert(kChunk >= kAhead && MaxRows * kRowHalves <= kRoutedStageHalves);
  const unsigned rows = ExactRows ? MaxRows : tile_rows.count;
  // The staging threads pick their row's slot from opaque copies: on the
  // tile's slots LLVM folds an equality select chain back into a
  // dynamically indexed load (R3/R4/R8 then promoted the tile to 40 KiB of
  // LDS, plus scratch).
  std::int32_t stage_slots[MaxRows];
#pragma unroll
  for (unsigned q = 0; q < MaxRows; ++q) {
    stage_slots[q] = tile_rows.slots[q];
    asm volatile("" : "+v"(stage_slots[q]));
  }
  const auto stage_chunk = [&](unsigned base) __attribute__((always_inline)) {
    const unsigned vectors = min(kChunk, k_tiles - base) * 2;
    const unsigned total = rows * vectors;
    __syncthreads();  // every wave is done with the previous chunk
#pragma unroll
    for (unsigned j = 0; j < kPerThread; ++j) {
      const unsigned i = threadIdx.x + j * kThreads;
      if (i >= total)
        break;
      const unsigned r = i / vectors;
      // A select tree on r's bits over fixed indices: a dynamically indexed
      // slot array promotes to LDS.
      std::int32_t pick[MaxRows];
#pragma unroll
      for (unsigned q = 0; q < MaxRows; ++q)
        pick[q] = stage_slots[q];
#pragma unroll
      for (unsigned bit = 1; bit < MaxRows; bit <<= 1)
#pragma unroll
        for (unsigned q = 0; q + bit < MaxRows; q += 2 * bit)
          pick[q] = (r & bit) != 0 ? pick[q + bit] : pick[q];
      const auto slot = static_cast<unsigned>(pick[0]);
      reinterpret_cast<uint4*>(stage + r * kRowHalves)[i % vectors] =
          reinterpret_cast<const uint4*>(x + std::size_t{slot} * k +
                                         base * 16)[i % vectors];
    }
    __syncthreads();
  };
  // A row's widened-FMA choice is fixed for the whole K loop.
  bool widened[MaxRows];
#pragma unroll
  for (unsigned r = 0; r < MaxRows; ++r)
    widened[r] =
        FullPrecision || (Scaled && (ExactRows || r < tile_rows.count) &&
                          exponents[tile_rows.slots[r]] < 0);
  // Two register sets alternate, so the group in flight is never copied
  // (a copy at the loop edge waited for it before the next group began).
  std::uint32_t even[kAhead][Tiles][3], odd[kAhead][Tiles][3];
  // The K-end test stays in every group: unguarded groups let the compiler
  // decode a whole group at once (30-40 more VGPRs at R3/R4). The loop edge
  // then makes each pair's first group wait for its own loads before it
  // issues the next group's; no tile waits for loads issued after it.
  const auto group =
      [&](unsigned kt0, const std::uint32_t (&raw)[kAhead][Tiles][3],
          std::uint32_t (&next)[kAhead][Tiles][3])
          __attribute__((always_inline)) {
            if (kt0 % kChunk == 0)
              stage_chunk(kt0);
            const unsigned chunk_base = kt0 - kt0 % kChunk;
            fetch(kt0 + kAhead, next);
#pragma unroll
            for (unsigned u = 0; u < kAhead; ++u) {
              const unsigned kt = kt0 + u;
              if (kt >= k_tiles)
                break;
#pragma unroll
              for (unsigned t = 0; t < Tiles; ++t) {
                Half2 w[4];
                arithmetic::DecodeLaneDwords<Bits>(raw[u][t][0], raw[u][t][1],
                                                   raw[u][t][2], lw.shift, w);
        // Fixed row indices keep the accumulators and route slots in VGPRs.
        // A dynamically indexed local array otherwise promotes to 40 KiB LDS
        // per one-wave block on the pinned compiler, starving verification.
#pragma unroll
                for (unsigned r = 0; r < MaxRows; ++r) {
                  if (!ExactRows && r >= tile_rows.count)
                    continue;
                  const auto* row =
                      stage + r * kRowHalves + (kt - chunk_base) * 16 + r0;
                  const Half2 v01 = *reinterpret_cast<const Half2*>(row);
                  const Half2 v89 = *reinterpret_cast<const Half2*>(row + 8);
                  if (widened[r]) {
                    a[t][r] = DotPairF32(w[0], v01, a[t][r]);
                    a[t][r] = DotPairF32(w[1], v89, a[t][r]);
                    b[t][r] = DotPairF32(w[2], v01, b[t][r]);
                    b[t][r] = DotPairF32(w[3], v89, b[t][r]);
                  } else {
                    a[t][r] = __builtin_amdgcn_fdot2(w[0], v01, a[t][r], false);
                    a[t][r] = __builtin_amdgcn_fdot2(w[1], v89, a[t][r], false);
                    b[t][r] = __builtin_amdgcn_fdot2(w[2], v01, b[t][r], false);
                    b[t][r] = __builtin_amdgcn_fdot2(w[3], v89, b[t][r], false);
                  }
                }
              }
            }
          };
  fetch(0, even);
  for (unsigned kt0 = 0; kt0 < k_tiles; kt0 += 2 * kAhead) {
    group(kt0, even, odd);
    if (kt0 + kAhead >= k_tiles)
      break;
    group(kt0 + kAhead, odd, even);
  }
#pragma unroll
  for (unsigned t = 0; t < Tiles; ++t) {
#pragma unroll
    for (unsigned r = 0; r < MaxRows; ++r) {
      if (!ExactRows && r >= tile_rows.count)
        continue;
      float va = a[t][r], vb = b[t][r];
      va += __shfl_xor(va, 1, 32);
      vb += __shfl_xor(vb, 1, 32);
      va += __shfl_xor(va, 2, 32);
      vb += __shfl_xor(vb, 2, 32);
      if (live[t] && lane % 4 == 0) {
        auto* y = (projection == 0 ? gate_y : up_y) +
                  std::size_t{tile_rows.slots[r]} * n + nt[t] * 16;
        float scale = 1.0F;
        if constexpr (Scaled) {
          const int exponent = exponents[tile_rows.slots[r]];
          if (exponent > 0)
            scale = __builtin_bit_cast(float, unsigned(127 - exponent) << 23);
        }
        y[lane / 4] = va * scale;
        y[lane / 4 + 8] = vb * scale;
      }
    }
  }
}

// Select the live-row loop once per expert tile, avoiding absent-row checks
// in every K step. Rate-specific decoding stays in the body; only the row
// loop is specialized, independently of the bit rate.
// The generic body remains for MaxRows 1/2 and unscaled full-precision down.
template<int Bits, bool FullPrecision, unsigned MaxRows = 8,
         bool Scaled = false, unsigned Tiles = 1>
__device__ __forceinline__ void RoutedGemvTile(
    const ex::DeviceLinear* gate, const ex::DeviceLinear* up,
    const Exl3RouteTile* tiles, unsigned tile, const std::uint16_t* input,
    float* gate_y, float* up_y, unsigned k, unsigned n, unsigned assignments,
    const std::int32_t* exponents, _Float16* stage) {
  if constexpr (!FullPrecision && MaxRows >= 3) {
    // Each live-row body runs exactly the generic body's arithmetic for the
    // tile's rows; R5-R8 verify tiles (MaxRows 8) mostly hold 1-2 rows.
    const auto exact = [&]<unsigned Rows>() __attribute__((always_inline)) {
      RoutedGemvBody<Bits, FullPrecision, Rows, Scaled, true, Tiles>(
          gate, up, tiles, tile, input, gate_y, up_y, k, n, assignments,
          exponents, stage);
    };
    const auto rows = min(tiles[tile].count, MaxRows);
    const auto visit =
        [&]<unsigned... I>(std::integer_sequence<unsigned, I...>) {
          return ((rows == I + 1 ? (exact.template operator()<I + 1>(), true)
                                 : false) ||
                  ...);
        };
    visit(std::make_integer_sequence<unsigned, MaxRows>{});
  } else {
    RoutedGemvBody<Bits, FullPrecision, MaxRows, Scaled, false, Tiles>(
        gate, up, tiles, tile, input, gate_y, up_y, k, n, assignments,
        exponents, stage);
  }
}

// Persistent over the route tiles: gridDim.y blocks stride the tile list
// (LaunchRouted caps it at kExl3RoutedGridRows, 160), so a wide
// verification launches no more blocks than a 16-row pass; the 64-row grid of
// one block per assignment (12800 gate/up blocks) stalled in the hardware
// queue. Each tile is still computed by exactly one block with the same
// arithmetic. The tile index and count are uniform over the block, so all its
// waves run the same iterations and reach every staging barrier together; the
// next tile's first staging barrier also orders its LDS writes after the
// previous tile's reads.
template<int Bits, bool FullPrecision, unsigned MaxRows = 8,
         bool Scaled = false, unsigned Tiles = 1>
__global__ void RoutedGemv(const ex::DeviceLinear* gate,
                           const ex::DeviceLinear* up,
                           const Exl3RouteTile* tiles, const unsigned* count,
                           const std::uint16_t* input, float* gate_y,
                           float* up_y, unsigned k, unsigned n,
                           unsigned assignments,
                           const std::int32_t* exponents) {
  // One staging buffer for whichever row body the tile selects.
  __shared__
      __attribute__((aligned(16))) _Float16 stage[RoutedStageHalves(MaxRows)];
  // The old grid of `assignments` rows also bounded the tiles read.
  const unsigned tiles_n = min(*count, assignments);
  for (unsigned tile = blockIdx.y; tile < tiles_n; tile += gridDim.y)
    RoutedGemvTile<Bits, FullPrecision, MaxRows, Scaled, Tiles>(
        gate, up, tiles, tile, input, gate_y, up_y, k, n, assignments,
        exponents, stage);
}

__global__ void ScaleDownRows(std::uint16_t* input, std::int32_t* exponents,
                              unsigned width) {
  const unsigned row = blockIdx.x;
  unsigned minimum = 0x7fffU, maximum = 0;
  for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
    const unsigned value = input[std::size_t{row} * width + i] & 0x7fffU;
    if (value != 0)
      minimum = min(minimum, value);
    maximum = max(maximum, value);
  }
  const int exponent = bucket::BlockExponent<8>(minimum, maximum);
  if (threadIdx.x == 0)
    exponents[row] = exponent;
  if (exponent > 0)
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) {
      auto& value = input[std::size_t{row} * width + i];
      value = bucket::ScaleHalf(value, exponent);
    }
}

template<int Bits, bool Wide>
__device__ __forceinline__ void RowTileDot(const ex::DeviceLinear& l,
                                           const _Float16* x, unsigned nt,
                                           unsigned lane, float& a, float& b) {
  const unsigned r0 = (lane % 4) * 2;
  const auto accumulate = [](Half2 w, Half2 v, float sum) {
    if constexpr (Wide)
      return DotPairF32(w, v, sum);
    else
      return __builtin_amdgcn_fdot2(w, v, sum, false);
  };
  const auto* trellis = reinterpret_cast<const std::uint32_t*>(l.trellis);
  const auto lw = arithmetic::MakeLaneWindow<Bits>(lane);
  a = b = 0;
  for (unsigned kt = 0; kt < l.k / 16; ++kt) {
    Half2 w[4];
    arithmetic::DecodeLane<Bits>(trellis + (std::size_t{kt} * (l.n / 16) + nt) *
                                               arithmetic::TileDwords(Bits),
                                 lw, w);
    const auto offset = kt * 16 + r0;
    const auto* group = x + offset;
    const Half2 v01{group[0], group[1]}, v89{group[8], group[9]};
    a = accumulate(w[0], v01, a);
    a = accumulate(w[1], v89, a);
    b = accumulate(w[2], v01, b);
    b = accumulate(w[3], v89, b);
  }
  a += __shfl_xor(a, 1, 32);
  b += __shfl_xor(b, 1, 32);
  a += __shfl_xor(a, 2, 32);
  b += __shfl_xor(b, 2, 32);
}

// One wave contracts one decoded trellis tile. Unsafe FP16 down rows widen
// each product. The selected logit head indexes complete H128 segments
// of the original N and restores each segment in the same block.
struct UnsafeRows {
  const ex::DeviceLinear* bank;
  bucket::PackedRows rows;
  const int* exponents;
  unsigned* counts;
};
struct SelectedHead {
  ex::DeviceLinear linear;
  const unsigned* selected;
  float* logits;
  unsigned prefix_segments;
};
template<int Bits, class Layout, class Out>
__global__ void ProjectRowTiles(Layout layout, const std::uint16_t* input,
                                Out* output, unsigned row_count) {
  constexpr bool head = std::is_same_v<Layout, SelectedHead>;
  const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  __shared__ float segment_values[head ? 128 : 1];
  if constexpr (!head) {
    if (layout.counts && threadIdx.x == 0)
      atomicAdd(layout.counts, 1U);
  }
  for (unsigned row = blockIdx.x; row < row_count; row += gridDim.x) {
    const ex::DeviceLinear* matrix;
    unsigned segment = 0, in_row = row, width;
    if constexpr (head) {
      if (row >= layout.prefix_segments) {
        const auto extra = row - layout.prefix_segments;
        if (extra >= layout.selected[0])
          return;
        segment = layout.selected[1 + extra];
      } else
        segment = row;
      matrix = &layout.linear;
      width = 128;
      in_row = 0;
    } else {
      if (row >= layout.rows.Count() || layout.exponents[row] >= 0)
        continue;
      if (layout.counts && threadIdx.x == 0)
        atomicAdd(layout.counts + 1, 1U);
      matrix = layout.bank + layout.rows.Expert(row);
      width = matrix->n;
    }
    const auto* x = reinterpret_cast<const _Float16*>(input) +
                    std::size_t{in_row} * matrix->k;
    for (unsigned tile = wave; tile < width / 16; tile += blockDim.x / 32) {
      float a, b;
      RowTileDot<Bits, !head>(*matrix, x, segment * 8 + tile, lane, a, b);
      if (lane % 4 == 0) {
        const auto col = tile * 16 + lane / 4;
        if constexpr (head) {
          segment_values[col] = a;
          segment_values[col + 8] = b;
        } else {
          auto* dest = output + std::size_t{row} * width;
          dest[col] = static_cast<Out>(a);
          dest[col + 8] = static_cast<Out>(b);
        }
      }
    }
    if constexpr (head) {
      __syncthreads();
      if (wave == 0) {
        const auto first = lane * 4;
        float v[4];
        __builtin_memcpy(v, segment_values + first, sizeof(v));
        arithmetic::RestoreOutputValues(
            v, lane,
            reinterpret_cast<const _Float16*>(matrix->svh) + segment * 128 +
                first);
        const auto at = std::size_t{row} * 128 + first;
        __builtin_memcpy(output + at, v, sizeof(v));
        if (row < layout.prefix_segments)
          __builtin_memcpy(layout.logits + at, v, sizeof(v));
      }
      return;
    }
  }
}

template<class Rows>
__global__ void RestoreExpertRows(const ex::DeviceLinear* bank, Rows rows,
                                  const int* exponents, float* raw,
                                  unsigned width, float* scattered) {
  const unsigned lane = threadIdx.x, first = blockIdx.x * 128 + lane * 4;
  for (unsigned row = blockIdx.y; row < rows.Count(); row += gridDim.y) {
    const auto offset = std::size_t{row} * width + first;
    const auto* svh =
        reinterpret_cast<const _Float16*>(bank[rows.Expert(row)].svh);
    const int exponent = exponents ? exponents[row] : 0;
    const float scale =
        exponent > 0 ? __builtin_bit_cast(float, unsigned(127 - exponent) << 23)
                     : 1.F;
    float v[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
      v[j] = raw[offset + j] * scale;
    arithmetic::RestoreOutputValues(v, lane, svh + first);
    auto* dest = scattered
                     ? scattered + std::size_t{rows.Slot(row)} * width + first
                     : raw + offset;
    __builtin_memcpy(dest, v, sizeof(v));
  }
}
__global__ void SelectSegments(const std::int32_t* ids, unsigned extras,
                               unsigned prefix, unsigned n, unsigned* list) {
  if (threadIdx.x != 0)
    return;
  unsigned count = 0;
  for (unsigned i = 0; i < extras; ++i) {
    const int id = ids[i];
    if (id < static_cast<int>(prefix) || id >= static_cast<int>(n))
      continue;
    const unsigned segment = static_cast<unsigned>(id) / 128;
    bool seen = false;
    for (unsigned j = 0; j < count; ++j)
      seen |= list[1 + j] == segment;
    if (!seen)
      list[1 + count++] = segment;
  }
  list[0] = count;
}

__global__ void GatherHead(const float* values, float* logits, unsigned prefix,
                           const std::int32_t* ids, unsigned extras, unsigned n,
                           const unsigned* selected) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= extras)
    return;
  const int id = ids[i];
  float value = -INFINITY;
  if (id >= 0 && static_cast<unsigned>(id) < n) {
    if (static_cast<unsigned>(id) < prefix)
      value = logits[id];
    else
      for (unsigned j = 0; j < selected[0]; ++j)
        if (selected[1 + j] == static_cast<unsigned>(id) / 128)
          value = values[(std::size_t{prefix / 128} + j) * 128 + id % 128];
  }
  logits[prefix + i] = value;
}

}  // namespace

namespace {
// Blocks in y of a routed decode launch over `assignments` route tiles or
// assignment rows; its blocks stride the rest.
unsigned RoutedGridRows(unsigned assignments, const Exl3Scratch& scratch) {
  const unsigned cap = scratch.routed_grid_rows != 0 ? scratch.routed_grid_rows
                                                     : kExl3RoutedGridRows;
  return std::max(1U, std::min(assignments, cap));
}

template<int Bits, bool FullPrecision, bool Scaled = false, unsigned Tiles = 1>
void LaunchRouted(const ex::DeviceLinear* gate, const ex::DeviceLinear* up,
                  const std::uint16_t* input, float* gate_y, float* up_y,
                  unsigned k, unsigned n, unsigned assignments,
                  unsigned projections, unsigned tile_rows,
                  const Exl3Scratch& scratch, hipStream_t stream) {
  const auto launch = [&]<unsigned R>() {
    // The eight-row kernel keeps one tile: its widest row body would
    // need 125-146 VGPRs with two.
    constexpr unsigned kTiles = R <= 4 ? Tiles : 1;
    constexpr unsigned kBlockTiles = kRoutedWaves * kTiles;
    hipLaunchKernelGGL((RoutedGemv<Bits, FullPrecision, R, Scaled, kTiles>),
                       dim3((n / 16 + kBlockTiles - 1) / kBlockTiles,
                            RoutedGridRows(assignments, scratch), projections),
                       dim3(32 * kRoutedWaves), 0, stream, gate, up,
                       scratch.tiles, scratch.tile_count, input, gate_y, up_y,
                       k, n, assignments, scratch.down_exponents);
  };
  switch (tile_rows) {
    case 1:
      launch.template operator()<1>();
      break;
    case 2:
      launch.template operator()<2>();
      break;
    case 3:
    case 4:  // Live count selects the exact R3 or R4 body within this grid.
      launch.template operator()<4>();
      break;
    default:
      launch.template operator()<8>();
      break;
  }
}
}  // namespace

namespace {
// Output tiles per down-projection wave. Its K (the expert width, 640) is
// a quarter of gate/up's: with one tile a wave issued only 40 trellis
// loads after a serial route/descriptor/staging preamble, and the
// 160-tile x 10-expert R=1 grid (1600 waves) overran one resident round.
// Two tiles halve the waves (one round), double the loads in flight per
// group and share each staged activation read.
constexpr unsigned kDownTiles = 2;

template<int Bits>
void Fallback(const ExpertBank& down, unsigned assignments,
              const Exl3PrefillScratch& scratch, bool raw_only,
              unsigned* counts, hipStream_t stream) {
  const UnsafeRows work{down.device,
                        {scratch.offsets, nullptr, down.experts},
                        scratch.down_exponents,
                        counts};
  const auto launch = [&](auto* output) {
    ProjectRowTiles<Bits><<<std::min(assignments, 256U), 256, 0, stream>>>(
        work, scratch.input, output, assignments);
  };
  if (raw_only)
    launch(reinterpret_cast<_Float16*>(scratch.out));
  else
    launch(scratch.out);
}

template<int Bits>
void LaunchHead(const DeviceLinear& l, const Exl3Scratch& s, unsigned prefix,
                unsigned extras, float* logits, hipStream_t stream) {
  const auto rows = prefix / 128 + extras;
  ProjectRowTiles<Bits><<<rows, 256, 0, stream>>>(
      SelectedHead{l, s.head_segments, logits, prefix / 128},
      s.projection.fast_input, s.head_values, rows);
}
}  // namespace

struct ExpertFormat {
  using Routed = decltype(&LaunchRouted<1, false>);
  Routed gate, wide, down_scaled, down_wide;
  decltype(&Fallback<1>) fallback;
  decltype(&LaunchHead<1>) head;
  gufo::hip::Exl3BucketLaunch half, full;
};

const ExpertFormat* ResolveExpertFormat(const DeviceLinear& linear) {
  if (!arithmetic::TrellisSupported(linear.codebook, linear.rate))
    throw std::invalid_argument("unsupported EXL3 expert format");
  const ExpertFormat* format = nullptr;
  arithmetic::DispatchTrellisCode(
      linear.codebook, linear.rate, [&]<int Bits>() {
        static const ExpertFormat ops{
            LaunchRouted<Bits, false>,
            LaunchRouted<Bits, true>,
            LaunchRouted<Bits, false, true, kDownTiles>,
            LaunchRouted<Bits, true, false, kDownTiles>,
            Fallback<Bits>,
            LaunchHead<Bits>,
            gufo::hip::ResolveExl3BucketLaunch(linear.rate, linear.codebook,
                                               true),
            gufo::hip::ResolveExl3BucketLaunch(linear.rate, linear.codebook,
                                               false)};
        format = &ops;
      });
  return format;
}

namespace {
const ExpertFormat& Kernels(const ExpertBank& bank) {
  if (!bank.format)
    throw std::invalid_argument("EXL3 expert bank has no bound format");
  return *bank.format;
}
// Each bank was checked and bound at upload. A caller may substitute an
// independent raw FP32 inner product when qualifying the remaining stages.
void BucketProjection(const ExpertBank& bank, const Exl3PrefillScratch& scratch,
                      unsigned tile_rows, const std::uint16_t* input,
                      float* out, bool half, const std::int32_t* exponents,
                      Exl3BucketGemm control, hipStream_t stream) {
  if (scratch.max_buckets > 65535 || bank.cols == 0 || bank.rows == 0 ||
      bank.cols % 128 || bank.rows % 128 || !bank.device)
    throw std::invalid_argument("unsupported EXL3 expert GEMM shape");
  if (!half && control != Exl3PrefillBucketInner) {
    if (!control || !bank.host)
      throw std::invalid_argument(
          "missing EXL3 bucket control or host descriptor");
    control(bank.device, scratch.buckets, scratch.bucket_count,
            scratch.max_buckets, tile_rows, input, out, bank.cols, bank.rows,
            bank.host->rate, bank.host->codebook, stream);
    return;
  }
  const auto& kernels = Kernels(bank);
  const auto launch = half ? kernels.half : kernels.full;
  launch(bank.device, scratch.buckets, scratch.bucket_count,
         scratch.max_buckets, tile_rows, input, out, bank.cols, bank.rows,
         stream, exponents);
  Check();
}
// prescaled: RestoreActivateScale already scaled the input and wrote the
// exponents (the ScaleDownRows pass is folded into it).
void RoutedDown(const ExpertBank& down, std::uint16_t* input, float* out,
                std::uint32_t assignments, std::uint32_t max_tile_rows,
                const Exl3Scratch& scratch, hipStream_t stream,
                bool prescaled) {
  if (assignments == 0)
    return;
  if (max_tile_rows == 0 || max_tile_rows > 8)
    throw std::invalid_argument("EXL3 down tile rows must be 1..8");
  if (scratch.down_exponents != nullptr) {
    if (!prescaled)
      hipLaunchKernelGGL(ScaleDownRows, dim3(assignments), dim3(256), 0, stream,
                         input, scratch.down_exponents, down.cols);
    Kernels(down).down_scaled(
        down.device, down.device, input, out, out, down.cols, down.rows,
        assignments, 1, Exl3RouteTileRows(max_tile_rows), scratch, stream);
  } else {
    Kernels(down).down_wide(down.device, down.device, input, out, out,
                            down.cols, down.rows, assignments, 1,
                            Exl3RouteTileRows(max_tile_rows), scratch, stream);
  }
  Check();
}
}  // namespace

void Exl3RoutedDown(const ExpertBank& down, std::uint16_t* input, float* out,
                    std::uint32_t assignments, std::uint32_t max_tile_rows,
                    const Exl3Scratch& scratch, hipStream_t stream) {
  RoutedDown(down, input, out, assignments, max_tile_rows, scratch, stream,
             false);
}

void Exl3BuildExpertBuckets(const std::int32_t* ids, std::uint32_t assignments,
                            std::uint32_t experts, std::uint32_t tile_rows,
                            std::uint32_t* offsets, std::int32_t* slots,
                            Exl3ExpertBucket* buckets,
                            std::uint32_t* bucket_count,
                            std::uint32_t max_buckets, hipStream_t stream,
                            std::int32_t* inverse, void* temp,
                            std::size_t temp_bytes) {
  if (experts == 0 || (tile_rows != 16 && tile_rows != 32 && tile_rows != 64))
    throw std::invalid_argument("EXL3 buckets need experts and 16/32/64 rows");
  const auto status = hip::moe::BuildBuckets(
      ids, assignments, experts, tile_rows, offsets, slots,
      {buckets, nullptr, nullptr, nullptr, bucket_count, max_buckets}, stream,
      inverse, temp, temp_bytes, true);
  if (status != hipSuccess)
    throw std::invalid_argument(hipGetErrorString(status));
}
std::size_t Exl3BucketChunkBytes(unsigned assignments, unsigned experts) {
  return hip::moe::BucketChunkBytes(assignments, experts);
}

void Exl3RotateExpertBuckets(const ex::DeviceLinear* bank, const float* input,
                             std::uint16_t* rotated,
                             const std::uint32_t* offsets,
                             const std::int32_t* slots, std::uint32_t experts,
                             std::uint32_t assignments, std::uint32_t width,
                             std::uint32_t used, bool down,
                             hipStream_t stream) {
  if (assignments == 0)
    return;
  if (experts == 0 || used == 0 || width == 0 || width % 128 != 0)
    throw std::invalid_argument("EXL3 bucket rotation has invalid dimensions");
  RotateExpertRows<false><<<dim3(width / 128, assignments), 32, 0, stream>>>(
      bank, nullptr, bucket::PackedRows{offsets, slots, experts}, input,
      rotated, nullptr, width, down ? 1 : used);
  Check();
}

void Exl3ScatterExpertBuckets(const float* packed, const std::int32_t* slots,
                              float* out, std::uint32_t assignments,
                              std::uint32_t width, hipStream_t stream) {
  if (assignments != 0 && width != 0) {
    hip::embedding::CopyIndexedRows<float, std::int32_t, true>
        <<<assignments, 256, 0, stream>>>(packed, slots, out, width,
                                          assignments);
    Check();
  }
}

namespace {
void Snapshot(void* destination, const void* source, std::size_t bytes,
              hipStream_t stream) {
  if (destination != nullptr &&
      hipMemcpyAsync(destination, source, bytes, hipMemcpyDeviceToDevice,
                     stream) != hipSuccess)
    throw std::runtime_error("EXL3 prefill trace copy failed");
}
}  // namespace

void Exl3PrefillBucketInner(const ex::DeviceLinear* bank,
                            const Exl3ExpertBucket* buckets,
                            const std::uint32_t* bucket_count,
                            std::uint32_t max_buckets, std::uint32_t tile_rows,
                            const std::uint16_t* input, float* inner,
                            std::uint32_t k, std::uint32_t n, ex::BitRate rate,
                            ex::Codebook codebook, hipStream_t stream) {
  if (max_buckets > 65535 || k == 0 || n == 0 || k % 128 || n % 128 ||
      bank == nullptr || buckets == nullptr || bucket_count == nullptr ||
      input == nullptr || inner == nullptr ||
      (tile_rows != 16 && tile_rows != 32 && tile_rows != 64))
    throw std::invalid_argument("invalid EXL3 bucket shape");
  // The shared X3 bucket WMMA takes every format.
  gufo::hip::LaunchExl3PrefillBucketInner(bank, buckets, bucket_count,
                                          max_buckets, tile_rows, input, inner,
                                          k, n, rate, codebook, stream);
  Check();
}

void Exl3PrefillExperts(const ExpertMlp& layer, const float* x,
                        const std::int32_t* ids, float* out, std::uint32_t rows,
                        std::uint32_t used, std::uint32_t tile_rows,
                        const Exl3PrefillScratch& scratch, hipStream_t stream,
                        const Exl3PrefillTrace* trace) {
  Exl3PrefillExperts(layer, x, ids, out, rows, used, tile_rows, scratch,
                     Exl3PrefillBucketInner, stream, trace);
}

void Exl3PrefillDown(const ExpertBank& down, std::uint32_t assignments,
                     std::uint32_t tile_rows, const Exl3PrefillScratch& scratch,
                     Exl3BucketGemm gemm, hipStream_t stream,
                     const Exl3PrefillTrace* trace, float* scatter_out,
                     bool raw_only) {
  if (assignments == 0)
    return;
  if (assignments > scratch.max_assignments || gemm == nullptr ||
      scratch.input == nullptr || scratch.out == nullptr ||
      scratch.down_exponents == nullptr || scratch.offsets == nullptr ||
      scratch.buckets == nullptr || scratch.bucket_count == nullptr ||
      (scatter_out != nullptr && scratch.slots == nullptr) ||
      (tile_rows != 16 && tile_rows != 32 && tile_rows != 64))
    throw std::invalid_argument(
        "EXL3 prefill down needs bucket scratch and adapter");
  if (trace != nullptr)
    Snapshot(trace->down_input, scratch.input,
             std::size_t{assignments} * down.cols * sizeof(std::uint16_t),
             stream);
  if (!raw_only)
    hipLaunchKernelGGL(ScaleDownRows, dim3(assignments), dim3(256), 0, stream,
                       scratch.input, scratch.down_exponents, down.cols);
  BucketProjection(down, scratch, tile_rows, scratch.input, scratch.out,
                   raw_only, raw_only ? scratch.down_exponents : nullptr, gemm,
                   stream);
  auto* counts = trace == nullptr ? nullptr : trace->fallback_counts;
  if (counts != nullptr &&
      hipMemsetAsync(counts, 0, 2 * sizeof(unsigned), stream) != hipSuccess)
    throw std::runtime_error("EXL3 fallback trace reset failed");
  Kernels(down).fallback(down, assignments, scratch, raw_only, counts, stream);
  if (raw_only) {
    Check();
    return;
  }
  RestoreExpertRows<<<dim3(down.rows / 128, assignments), 32, 0, stream>>>(
      down.device,
      bucket::PackedRows{scratch.offsets, scratch.slots, down.experts},
      scratch.down_exponents, scratch.out, down.rows, scatter_out);
  Check();
}

namespace {
void PrefillExperts(const ExpertMlp& layer, const float* x,
                    const std::int32_t* ids, float* out, std::uint32_t rows,
                    std::uint32_t used, std::uint32_t tile_rows,
                    const Exl3PrefillScratch& scratch, Exl3BucketGemm gemm,
                    hipStream_t stream, const Exl3PrefillTrace* trace,
                    bool raw_only);
}  // namespace

void Exl3PrefillExperts(const ExpertMlp& layer, const float* x,
                        const std::int32_t* ids, float* out, std::uint32_t rows,
                        std::uint32_t used, std::uint32_t tile_rows,
                        const Exl3PrefillScratch& scratch, Exl3BucketGemm gemm,
                        hipStream_t stream, const Exl3PrefillTrace* trace) {
  PrefillExperts(layer, x, ids, out, rows, used, tile_rows, scratch, gemm,
                 stream, trace, false);
}

void Exl3PrefillExpertsRaw(const ExpertMlp& layer, const float* x,
                           const std::int32_t* ids, std::uint32_t rows,
                           std::uint32_t used, std::uint32_t tile_rows,
                           const Exl3PrefillScratch& scratch,
                           hipStream_t stream) {
  if (scratch.inverse == nullptr)
    throw std::invalid_argument("EXL3 raw prefill needs the inverse slot map");
  PrefillExperts(layer, x, ids, nullptr, rows, used, tile_rows, scratch,
                 Exl3PrefillBucketInner, stream, nullptr, true);
}

void Exl3RotateGateUpTokens(const ex::DeviceLinear* gate,
                            const ex::DeviceLinear* up, const float* x,
                            std::uint16_t* gate_out, std::uint16_t* up_out,
                            const std::int32_t* ids,
                            const std::int32_t* inverse, std::uint32_t rows,
                            std::uint32_t width, std::uint32_t used,
                            hipStream_t stream) {
  if (rows == 0)
    return;
  if (used == 0 || width == 0 || width % 128 != 0)
    throw std::invalid_argument("EXL3 gate/up rotation: unsupported shape");
  hipLaunchKernelGGL((bucket::RotateGateUpTokens<true>),
                     dim3((width / 128 + 7) / 8, rows), dim3(256), 0, stream,
                     gate, up, x, gate_out, up_out, ids, inverse, width, used);
  Check();
}

void Exl3RestoreActivateScale(
    const ex::DeviceLinear* gate, const ex::DeviceLinear* up,
    const ex::DeviceLinear* down, const std::uint32_t* offsets,
    std::uint32_t experts, const std::uint16_t* gate_y,
    const std::uint16_t* up_y, std::uint16_t* output, std::int32_t* exponents,
    std::uint32_t assignments, std::uint32_t width, hipStream_t stream) {
  if (assignments == 0)
    return;
  if (width == 0 || width % 128 != 0 || width > 4096)
    throw std::invalid_argument("EXL3 prefill down width unsupported");
  bucket::ActivateExpertRows<true, true>
      <<<assignments, 32 * (width / 128), 0, stream>>>(
          gate, up, down, bucket::PackedRows{offsets, nullptr, experts},
          reinterpret_cast<const _Float16*>(gate_y),
          reinterpret_cast<const _Float16*>(up_y), output, exponents, width,
          nullptr);
  Check();
}

namespace {
void PrefillExperts(const ExpertMlp& layer, const float* x,
                    const std::int32_t* ids, float* out, std::uint32_t rows,
                    std::uint32_t used, std::uint32_t tile_rows,
                    const Exl3PrefillScratch& scratch, Exl3BucketGemm gemm,
                    hipStream_t stream, const Exl3PrefillTrace* trace,
                    bool raw_only) {
  const std::uint64_t assignments = std::uint64_t{rows} * used;
  if (assignments == 0)
    return;
  if (assignments > scratch.max_assignments || gemm == nullptr ||
      scratch.offsets == nullptr || scratch.slots == nullptr ||
      scratch.buckets == nullptr || scratch.bucket_count == nullptr ||
      scratch.input == nullptr || scratch.gate == nullptr ||
      scratch.up == nullptr || scratch.out == nullptr ||
      scratch.down_exponents == nullptr)
    throw std::invalid_argument(
        "EXL3 prefill needs bucket scratch and X3 adapter");
  const auto& g = layer.gate;
  const auto& u = layer.up;
  const auto& d = layer.down;
  // Shape checks come before the bucket build overwrites the scratch. The up
  // rows go to scratch.out, which holds assignments x hidden floats: twice
  // the FP16 width of the down input.
  if (g.cols != u.cols)
    throw std::invalid_argument("EXL3 prefill gate/up widths differ");
  if (u.cols > d.rows * 2)
    throw std::invalid_argument(
        "EXL3 prefill up width exceeds the output scratch");
  // The gate/up slab is written only by the rotation that follows: until
  // then it holds the bucket build's chunk histograms (stream order).
  Exl3BuildExpertBuckets(
      ids, assignments, g.experts, tile_rows, scratch.offsets, scratch.slots,
      scratch.buckets, scratch.bucket_count, scratch.max_buckets, stream,
      scratch.inverse, scratch.input,
      std::size_t{assignments} * g.cols * sizeof(std::uint16_t));
  // One gathered read of x feeds both rotations. The up rows go to
  // scratch.out, free until the down projection writes it.
  auto* up_input = reinterpret_cast<std::uint16_t*>(scratch.out);
  if (raw_only)
    Exl3RotateGateUpTokens(g.device, u.device, x, scratch.input, up_input, ids,
                           scratch.inverse, rows, g.cols, used, stream);
  else
    RotateExpertRows<true><<<dim3(g.cols / 128, assignments), 32, 0, stream>>>(
        g.device, u.device,
        bucket::PackedRows{scratch.offsets, scratch.slots, g.experts}, x,
        scratch.input, up_input, g.cols, used);
  if (trace != nullptr)
    Snapshot(trace->gate_up_input, scratch.input,
             std::size_t{assignments} * g.cols * sizeof(std::uint16_t), stream);
  BucketProjection(g, scratch, tile_rows, scratch.input, scratch.gate, raw_only,
                   nullptr, gemm, stream);
  if (trace != nullptr)
    Snapshot(trace->gate_inner, scratch.gate,
             std::size_t{assignments} * g.rows * sizeof(float), stream);
  if (trace != nullptr && trace->gate_up_input != nullptr)
    Snapshot(trace->gate_up_input + assignments * g.cols, up_input,
             std::size_t{assignments} * u.cols * sizeof(std::uint16_t), stream);
  BucketProjection(u, scratch, tile_rows, up_input, scratch.up, raw_only,
                   nullptr, gemm, stream);
  if (trace != nullptr)
    Snapshot(trace->up_inner, scratch.up,
             std::size_t{assignments} * u.rows * sizeof(float), stream);
  if (raw_only) {
    // Activation, down-input rotation and the down rows' power-of-two
    // scaling in one pass (Exl3PrefillDown skips ScaleDownRows for it).
    Exl3RestoreActivateScale(
        g.device, u.device, d.device, scratch.offsets, d.experts,
        reinterpret_cast<const std::uint16_t*>(scratch.gate),
        reinterpret_cast<const std::uint16_t*>(scratch.up), scratch.input,
        scratch.down_exponents, static_cast<std::uint32_t>(assignments), d.cols,
        stream);
  } else
    bucket::ActivateExpertRows<false, false>
        <<<dim3(d.cols / 128, assignments), 32, 0, stream>>>(
            g.device, u.device, d.device,
            bucket::PackedRows{scratch.offsets, scratch.slots, d.experts},
            scratch.gate, scratch.up, scratch.input, nullptr, d.cols,
            trace && trace->activation ? scratch.gate : nullptr);
  if (trace != nullptr)
    Snapshot(trace->activation, scratch.gate,
             std::size_t{assignments} * g.rows * sizeof(float), stream);
  // The restore writes each row to its slot: no separate scatter pass. Raw:
  // scratch.out keeps the packed raw dots for Exl3PrefillCombine.
  Exl3PrefillDown(d, assignments, tile_rows, scratch, gemm, stream, trace,
                  raw_only ? nullptr : out, raw_only);
  Check();
}
}  // namespace

namespace {
// RestoreDownBuckets' arithmetic for each of a token's slots, then
// MoeEpilogueKernel's weighted sum, straight from the packed raw rows
// (Exl3PrefillMoeSegment, shared with the fused HC combine): neither the
// restored rows nor their slot-ordered copy reach memory. One wave per
// 128-wide segment; the fallback when the HC combine does not fuse it.
template<class Raw, bool Packed>
__global__ __launch_bounds__(256) void CombineRows(Exl3PrefillMoeRows rows,
                                                   float* out) {
  const unsigned t = blockIdx.y, lane = threadIdx.x % 32;
  const unsigned segment = blockIdx.x * 8 + threadIdx.x / 32;
  if (segment * 128 >= rows.width)
    return;
  float o[4];
  Exl3MoeSegment<Raw, Packed>(rows, t, segment, lane, o);
  const auto first = std::size_t{t} * rows.width + segment * 128 + lane * 4;
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    out[first + j] = o[j];
}
}  // namespace

void Exl3PrefillCombine(const ExpertMlp& layer,
                        const Exl3PrefillScratch& scratch,
                        const std::int32_t* ids, std::uint32_t rows,
                        std::uint32_t used, const float* weights,
                        const float* shared, const float* gate,
                        std::uint32_t gate_stride, float* out,
                        hipStream_t stream) {
  const auto& d = layer.down;
  if (rows == 0)
    return;
  if (ids == nullptr || used == 0 || d.rows % 128 != 0 ||
      scratch.inverse == nullptr || scratch.out == nullptr)
    throw std::invalid_argument("EXL3 prefill combine: unsupported call");
  const Exl3PrefillMoeRows moe{
      d.device, ids,  scratch.inverse, scratch.out, weights,
      shared,   gate, gate_stride,     used,        d.rows};
  hipLaunchKernelGGL((CombineRows<_Float16, true>),
                     dim3((d.rows / 128 + 7) / 8, rows), dim3(256), 0, stream,
                     moe, out);
  Check();
}

void Exl3RoutedGate(const ExpertMlp& l, const float* x, const std::int32_t* ids,
                    float* gate, float* up, unsigned rows, unsigned used,
                    const Exl3Scratch& s, hipStream_t stream,
                    const Exl3RoutedTrace* trace, bool tiles_ready) {
  const unsigned assignments = rows * used;
  if (assignments == 0)
    return;
  const unsigned tile_rows = Exl3RouteTileRows(rows);
  const auto& g = l.gate;
  const auto& u = l.up;
  if (!tiles_ready) {
    const auto status = hip::moe::BuildRouteTiles(
        ids, assignments, s.tiles, s.tile_count, g.experts, tile_rows, stream);
    if (status != hipSuccess)
      throw std::runtime_error(hipGetErrorString(status));
  }
  // The assignment-row launches stride their rows like LaunchRouted.
  const unsigned grid_rows = RoutedGridRows(assignments, s);
  RotateExpertRows<true><<<dim3(g.cols / 128, grid_rows), 32, 0, stream>>>(
      g.device, u.device, bucket::AssignedRows{ids, assignments}, x,
      s.routed_input, s.routed_input + std::size_t{assignments} * g.cols,
      g.cols, used);
  if (trace != nullptr)
    Snapshot(trace->gate_up_input, s.routed_input,
             std::size_t{2} * assignments * g.cols * sizeof(std::uint16_t),
             stream);
  if (g.format == u.format) {
    Kernels(g).gate(g.device, u.device, s.routed_input, gate, up, g.cols,
                    g.rows, assignments, 2, tile_rows, s, stream);
  } else {
    Kernels(g).gate(g.device, g.device, s.routed_input, gate, gate, g.cols,
                    g.rows, assignments, 1, tile_rows, s, stream);
    Kernels(u).gate(u.device, u.device,
                    s.routed_input + std::size_t{assignments} * g.cols, up, up,
                    u.cols, u.rows, assignments, 1, tile_rows, s, stream);
  }
  if (trace != nullptr) {
    Snapshot(trace->gate_inner, gate,
             std::size_t{assignments} * g.rows * sizeof(float), stream);
    Snapshot(trace->up_inner, up,
             std::size_t{assignments} * g.rows * sizeof(float), stream);
  }
  Check();
}

void Exl3RoutedDown(const ExpertMlp& l, const std::int32_t* ids, float* gate,
                    float* up, float* out, unsigned rows, unsigned used,
                    const Exl3Scratch& s, hipStream_t stream,
                    const Exl3RoutedTrace* trace, bool activation) {
  const unsigned assignments = rows * used;
  if (!assignments)
    return;
  const auto tile_rows = Exl3RouteTileRows(rows),
             grid_rows = RoutedGridRows(assignments, s);
  const auto& g = l.gate;
  const auto& u = l.up;
  const auto& d = l.down;
  // Without a trace the down rows' power-of-two scaling joins the restore
  // (RestoreActivateScale); RoutedDown then skips ScaleDownRows.
  const bool prescaled = trace == nullptr && !activation &&
                         s.down_exponents != nullptr && g.rows == d.cols &&
                         d.cols % 128 == 0 && d.cols <= 4096;
  if (prescaled)
    bucket::ActivateExpertRows<true, false>
        <<<assignments, 32 * (d.cols / 128), 0, stream>>>(
            g.device, u.device, d.device,
            bucket::AssignedRows{ids, assignments}, gate, up, s.routed_input,
            s.down_exponents, d.cols, nullptr);
  else
    bucket::ActivateExpertRows<false, false>
        <<<dim3(g.rows / 128, grid_rows), 32, 0, stream>>>(
            g.device, u.device, d.device,
            bucket::AssignedRows{ids, assignments}, gate, up, s.routed_input,
            nullptr, g.rows, gate);
  if (trace != nullptr)
    Snapshot(trace->activation, gate,
             std::size_t{assignments} * g.rows * sizeof(float), stream);
  if (trace != nullptr)
    Snapshot(trace->down_input, s.routed_input,
             std::size_t{assignments} * d.cols * sizeof(std::uint16_t), stream);
  if (trace != nullptr && trace->down_packed_inner != nullptr) {
    Kernels(d).gate(d.device, d.device, s.routed_input,
                    trace->down_packed_inner, trace->down_packed_inner, d.cols,
                    d.rows, assignments, 1, tile_rows, s, stream);
  }
  if (trace != nullptr && trace->down_widened_inner != nullptr)
    Kernels(d).wide(d.device, d.device, s.routed_input,
                    trace->down_widened_inner, trace->down_widened_inner,
                    d.cols, d.rows, assignments, 1, tile_rows, s, stream);
  RoutedDown(d, s.routed_input, out, assignments, tile_rows, s, stream,
             prescaled);
  if (trace != nullptr)
    Snapshot(trace->down_inner, out,
             std::size_t{assignments} * d.rows * sizeof(float), stream);
  Check();
}

void Exl3RestoreRows(const ExpertMlp& l, const std::int32_t* ids, float* out,
                     unsigned assignments, const Exl3Scratch& s,
                     hipStream_t stream) {
  if (!assignments)
    return;
  const auto& d = l.down;
  RestoreExpertRows<<<dim3(d.rows / 128, RoutedGridRows(assignments, s)), 32, 0,
                      stream>>>(d.device,
                                bucket::AssignedRows{ids, assignments}, nullptr,
                                out, d.rows, nullptr);
  Check();
}

void Exl3RoutedMlp(const ExpertMlp& l, const float* x, const std::int32_t* ids,
                   float* gate, float* up, float* out, std::uint32_t rows,
                   std::uint32_t used, const Exl3Scratch& s, hipStream_t stream,
                   const Exl3RoutedTrace* trace, bool tiles_ready,
                   bool raw_down) {
  Exl3RoutedGate(l, x, ids, gate, up, rows, used, s, stream, trace,
                 tiles_ready);
  Exl3RoutedDown(l, ids, gate, up, out, rows, used, s, stream, trace, false);
  if (!raw_down)
    Exl3RestoreRows(l, ids, out, rows * used, s, stream);
}

void Exl3RoutedCombine(const ExpertMlp& layer, const std::int32_t* ids,
                       std::uint32_t rows, std::uint32_t used, const float* raw,
                       const float* weights, const float* shared,
                       const float* gate, std::uint32_t gate_stride, float* out,
                       hipStream_t stream) {
  const auto& d = layer.down;
  if (rows == 0)
    return;
  if (ids == nullptr || raw == nullptr || used == 0 || d.rows % 128 != 0)
    throw std::invalid_argument("EXL3 routed combine: unsupported call");
  const Exl3PrefillMoeRows moe{d.device, ids,  nullptr,     raw,  weights,
                               shared,   gate, gate_stride, used, d.rows};
  hipLaunchKernelGGL((CombineRows<float, false>),
                     dim3((d.rows / 128 + 7) / 8, rows), dim3(256), 0, stream,
                     moe, out);
  Check();
}

void Exl3DraftHead(const ExpertFormat& format, const DeviceLinear& l,
                   const float* x, float* logits, std::uint32_t prefix,
                   const std::int32_t* ids, std::uint32_t extras,
                   const Exl3Scratch& s, hipStream_t stream) {
  if (prefix % 128 != 0 || prefix > l.n)
    throw std::runtime_error(
        "EXL3 draft head needs a complete prefix of a supported format");
  if (prefix == 0 && extras == 0)
    return;
  if (x == nullptr || logits == nullptr || (extras != 0 && ids == nullptr) ||
      s.head_segments == nullptr || s.head_values == nullptr ||
      s.projection.fast_input == nullptr)
    throw std::invalid_argument("EXL3 draft head: missing buffers");
  hipLaunchKernelGGL(SelectSegments, dim3(1), dim3(1), 0, stream, ids, extras,
                     prefix, l.n, s.head_segments);
  gufo::hip::LaunchExl3RotateRows(x, l.k, 1, l.k, l.suh,
                                  s.projection.fast_input, stream);
  format.head(l, s, prefix, extras, logits, stream);
  if (extras != 0)
    hipLaunchKernelGGL(GatherHead, dim3((extras + 255) / 256), dim3(256), 0,
                       stream, s.head_values, logits, prefix, ids, extras, l.n,
                       s.head_segments);
  Check();
}

// Loaded at executor creation (code_objects.hpp).
hipError_t PrepareExperts() {
  if (auto status = hip::moe::PrepareGrouping(); status != hipSuccess)
    return status;
  hipFuncAttributes attributes{};
  return hipFuncGetAttributes(&attributes,
                              reinterpret_cast<const void*>(ScaleDownRows));
}

}  // namespace gufo::quant::exl3

namespace gufo::hip::moe {
namespace {
template<class Word>
__global__ void CopyRows2DKernel(const Word* __restrict__ src,
                                 std::uint32_t src_stride,
                                 Word* __restrict__ dst,
                                 std::uint32_t dst_stride, std::uint32_t rows,
                                 std::uint32_t cols) {
  const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= cols)
    return;
  for (std::uint32_t row = blockIdx.y; row < rows; row += gridDim.y)
    dst[std::size_t{row} * dst_stride + col] =
        src[std::size_t{row} * src_stride + col];
}
}  // namespace

hipError_t CopyRows2D(const float* src, std::uint32_t src_stride, float* dst,
                      std::uint32_t dst_stride, std::uint32_t rows,
                      std::uint32_t cols, hipStream_t stream) {
  if (rows == 0 || cols == 0)
    return hipSuccess;
  if (!src || !dst)
    return hipErrorInvalidValue;
  constexpr std::uint32_t kMaxGridY = 65535;
  const std::uint32_t grid_y = rows < kMaxGridY ? rows : kMaxGridY;
  const bool vec4 = ((reinterpret_cast<std::uintptr_t>(src) |
                      reinterpret_cast<std::uintptr_t>(dst)) &
                     15U) == 0 &&
                    (src_stride & 3U) == 0 && (dst_stride & 3U) == 0 &&
                    (cols & 3U) == 0;
  if (vec4) {
    const std::uint32_t vcols = cols / 4;
    hipLaunchKernelGGL(CopyRows2DKernel<float4>,
                       dim3(1 + (vcols - 1) / 256, grid_y), dim3(256), 0,
                       stream, reinterpret_cast<const float4*>(src),
                       src_stride / 4, reinterpret_cast<float4*>(dst),
                       dst_stride / 4, rows, vcols);
  } else {
    hipLaunchKernelGGL(CopyRows2DKernel<float>,
                       dim3(1 + (cols - 1) / 256, grid_y), dim3(256), 0, stream,
                       src, src_stride, dst, dst_stride, rows, cols);
  }
  return hipGetLastError();
}

}  // namespace gufo::hip::moe
