#include <algorithm>
#include <stdexcept>
#include <type_traits>

#include "src/core/quant/exl3/activation.hpp"
#include "src/core/quant/exl3/experts.hpp"
#include "src/core/quant/exl3/gemv.hpp"
#include "src/core/quant/exl3/prefill_gemm.hpp"
#include "src/core/quant/exl3/trellis.hpp"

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

__global__ void ScatterRows(const float* x, const std::int32_t* map, float* y,
                            unsigned rows, unsigned width) {
  const auto i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < std::size_t{rows} * width) {
    const auto r = i / width;
    const auto mapped =
        std::size_t{static_cast<unsigned>(map[r])} * width + i % width;
    y[mapped] = x[i];
  }
}

__global__ void BuildTiles(const std::int32_t* ids, unsigned assignments,
                           Exl3RouteTile* tiles, unsigned* count,
                           unsigned experts, unsigned tile_rows) {
  const unsigned expert = blockIdx.x * blockDim.x + threadIdx.x;
  if (expert >= experts)
    return;
  Exl3RouteTile tile{};
  tile.expert = expert;
  for (unsigned i = 0; i < assignments; ++i) {
    if (ids[i] != static_cast<int>(expert))
      continue;
    tile.slots[tile.count++] = i;
    if (tile.count == tile_rows) {
      tiles[atomicAdd(count, 1U)] = tile;
      tile.count = 0;
    }
  }
  if (tile.count != 0)
    tiles[atomicAdd(count, 1U)] = tile;
}

// FP32 scaled input -> FP32 butterfly -> FP16 RNE, matching X2b. Each
// assignment uses its own expert's scales, including independent gate/up.
__global__ void RotateAssignments(const ex::DeviceLinear* gate,
                                  const ex::DeviceLinear* up,
                                  const std::int32_t* ids, const float* x,
                                  std::uint16_t* output, unsigned used,
                                  unsigned width, unsigned assignments) {
  for (unsigned assignment = blockIdx.y; assignment < assignments;
       assignment += gridDim.y) {
    const unsigned projection = blockIdx.z;
    const auto& l = (projection == 0 ? gate : up)[ids[assignment]];
    const unsigned lane = threadIdx.x;
    const unsigned first = blockIdx.x * 128 + lane * 4;
    const auto* suh = reinterpret_cast<const _Float16*>(l.suh);
    const auto row = assignment / used;
    float v[4];
    __builtin_memcpy(v, x + size_t(row) * width + first, sizeof(v));
    auto* dest = reinterpret_cast<_Float16*>(output) +
                 (size_t(projection) * assignments + assignment) * width;
    arithmetic::RotateInputSegment(v, lane, first, suh, dest, 0, 1, true);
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
                if constexpr (arithmetic::CodeCodebook(Bits) ==
                              arithmetic::kCodebookMul1) {
                  // The mul1 decode as written before the other codebooks
                  // (DecodeLaneDwords' values; this spelling keeps the
                  // kernels' register allocation byte for byte).
                  std::uint32_t state[8];
                  arithmetic::LaneStates<Bits>(raw[u][t][0], raw[u][t][1],
                                               raw[u][t][2], lw.shift, state);
                  std::uint32_t p[8];
#pragma unroll
                  for (int j = 0; j < 8; ++j)
                    p[j] = (state[j] & 0xffffU) * arithmetic::kMul1Multiplier;
#pragma unroll
                  for (int q = 0; q < 4; ++q)
                    w[q] = arithmetic::DecodePairMul1(p[2 * q], p[2 * q + 1]);
                } else {
                  arithmetic::DecodeLaneDwords<Bits>(raw[u][t][0], raw[u][t][1],
                                                     raw[u][t][2], lw.shift, w);
                }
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
  if constexpr (!FullPrecision &&
                (MaxRows == 3 || MaxRows == 4 || MaxRows == 8)) {
    // Each live-row body runs exactly the generic body's arithmetic for the
    // tile's rows; R5-R8 verify tiles (MaxRows 8) mostly hold 1-2 rows.
    const auto exact = [&]<unsigned Rows>() __attribute__((always_inline)) {
      RoutedGemvBody<Bits, FullPrecision, Rows, Scaled, true, Tiles>(
          gate, up, tiles, tile, input, gate_y, up_y, k, n, assignments,
          exponents, stage);
    };
    switch (tiles[tile].count) {
      case 1:
        exact.template operator()<1>();
        return;
      case 2:
        exact.template operator()<2>();
        return;
      case 3:
        exact.template operator()<3>();
        return;
      case 4:
        if constexpr (MaxRows >= 4) {
          exact.template operator()<4>();
          return;
        }
        break;
      case 5:
        if constexpr (MaxRows == 8) {
          exact.template operator()<5>();
          return;
        }
        break;
      case 6:
        if constexpr (MaxRows == 8) {
          exact.template operator()<6>();
          return;
        }
        break;
      case 7:
        if constexpr (MaxRows == 8) {
          exact.template operator()<7>();
          return;
        }
        break;
      case 8:
        if constexpr (MaxRows == 8) {
          exact.template operator()<8>();
          return;
        }
        break;
      default:
        break;
    }
  }
  RoutedGemvBody<Bits, FullPrecision, MaxRows, Scaled, false, Tiles>(
      gate, up, tiles, tile, input, gate_y, up_y, k, n, assignments, exponents,
      stage);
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

__global__ void RestoreDownAssignments(const ex::DeviceLinear* down,
                                       const std::int32_t* ids, float* output,
                                       unsigned width, unsigned assignments) {
  for (unsigned row = blockIdx.y; row < assignments; row += gridDim.y) {
    const unsigned lane = threadIdx.x;
    const unsigned first = blockIdx.x * 128 + lane * 4;
    const auto* svh = reinterpret_cast<const _Float16*>(down[ids[row]].svh);
    const auto offset = std::size_t{row} * width + first;
    float v[4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
      v[j] = output[offset + j];
    arithmetic::RestoreOutputValues(v, lane, svh + first);
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
      output[offset + j] = v[j];
  }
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

// Keep the same FP32 activation store boundary as RestoreAssignments, then
// immediately consume that rounded value for the down-input rotation.
__global__ void RestoreActivateRotate(const ex::DeviceLinear* gate,
                                      const ex::DeviceLinear* up,
                                      const ex::DeviceLinear* down,
                                      const std::int32_t* ids, float* gate_y,
                                      const float* up_y, std::uint16_t* output,
                                      unsigned width, unsigned assignments) {
  const unsigned lane = threadIdx.x;
  for (unsigned row = blockIdx.y; row < assignments; row += gridDim.y) {
    const unsigned first = blockIdx.x * 128 + lane * 4;
    const auto& g = gate[ids[row]];
    const auto& u = up[ids[row]];
    const auto& d = down[ids[row]];
    const auto* gs = reinterpret_cast<const _Float16*>(g.svh);
    const auto* us = reinterpret_cast<const _Float16*>(u.svh);
    const auto* ds = reinterpret_cast<const _Float16*>(d.suh);
    const auto offset = std::size_t{row} * width + first;
    float gv[4];
    bucket::RotateActivation(gate_y + offset, up_y + offset, gs, us, ds, lane,
                             first, gv, gate_y + offset);
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      float scaled = gv[j];
      asm volatile("" : "+v"(scaled));
      reinterpret_cast<_Float16*>(output)[offset + j] =
          static_cast<_Float16>(scaled);
    }
  }
}

// RestoreActivateRotate and ScaleDownRows in one pass: one block per
// assignment (a wave per 128-wide segment) forms the FP16 down input in
// registers with RestoreActivateRotate's expressions, reduces its magnitude
// range over the row exactly as ScaleDownRows does on the stored halves, and
// stores the scaled halves once. The FP32 activation has no reader here.
__global__ __launch_bounds__(1024) void RestoreActivateScale(
    const ex::DeviceLinear* gate, const ex::DeviceLinear* up,
    const ex::DeviceLinear* down, const std::int32_t* ids, const float* gate_y,
    const float* up_y, std::uint16_t* output, std::int32_t* exponents,
    unsigned width) {
  const unsigned row = blockIdx.x, lane = threadIdx.x % 32;
  const unsigned wave = threadIdx.x / 32;
  const unsigned first = wave * 128 + lane * 4;
  const auto& g = gate[ids[row]];
  const auto& u = up[ids[row]];
  const auto& d = down[ids[row]];
  const auto* gs = reinterpret_cast<const _Float16*>(g.svh);
  const auto* us = reinterpret_cast<const _Float16*>(u.svh);
  const auto* ds = reinterpret_cast<const _Float16*>(d.suh);
  const auto offset = std::size_t{row} * width + first;
  float gv[4];
  bucket::RotateActivation(gate_y + offset, up_y + offset, gs, us, ds, lane,
                           first, gv);
  std::uint16_t bits[4];
  const int exponent = bucket::ScaleRotatedValues(gv, bits);
  if (threadIdx.x == 0)
    exponents[row] = exponent;
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    output[offset + j] =
        exponent > 0 ? bucket::ScaleHalf(bits[j], exponent) : bits[j];
}

// Bucket construction, all on the device and atomic-free, so it is
// deterministic and graph-replay safe. One 256-thread block per expert scans
// the IDs (L2-resident) to count, then again to emit its slots in assignment
// order; one block turns the counts into offsets and descriptors and zeroes
// the inactive tail. (A thread per expert over all IDs, the former shape,
// left the GPU nearly idle: 0.55 + 0.87 ms per layer at pp2048.)
__global__ __launch_bounds__(256) void CountBuckets(const std::int32_t* ids,
                                                    unsigned assignments,
                                                    unsigned* offsets) {
  const unsigned expert = blockIdx.x;
  unsigned count = 0;
  for (unsigned slot = threadIdx.x; slot < assignments; slot += 256)
    count += ids[slot] == static_cast<int>(expert);
  for (unsigned offset = 16; offset != 0; offset >>= 1)
    count += __shfl_xor(count, offset, 32);
  __shared__ unsigned partial[8];
  if (threadIdx.x % 32 == 0)
    partial[threadIdx.x / 32] = count;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned total = 0;
    for (unsigned w = 0; w < 8; ++w)
      total += partial[w];
    offsets[expert + 1] = total;
  }
}

// A hot expert's rows (more than 64, with 64-row tiles) are split evenly
// into buckets of at most 128 rows for the 128-token X3 tile: fewer
// re-decodes of its weights. The bucket a row lands in never changes its
// value (every tile keeps each output's K order).
__device__ __forceinline__ unsigned BucketRows(unsigned rows,
                                               unsigned tile_rows) {
  return tile_rows == 64 && rows > 64 ? 128 : tile_rows;
}

__global__ __launch_bounds__(1024) void DescribeBuckets(
    unsigned* offsets, unsigned experts, unsigned tile_rows,
    Exl3ExpertBucket* buckets, unsigned* bucket_count, unsigned capacity) {
  // Exclusive scans of rows and buckets per expert, 1024 experts at a time.
  __shared__ unsigned rows_scan[1024], tiles_scan[1024];
  __shared__ unsigned carry_rows, carry_tiles;
  const unsigned tid = threadIdx.x;
  if (tid == 0) {
    carry_rows = 0;
    carry_tiles = 0;
  }
  __syncthreads();
  for (unsigned base = 0; base < experts; base += 1024) {
    const unsigned expert = base + tid;
    const unsigned rows = expert < experts ? offsets[expert + 1] : 0;
    const unsigned size = BucketRows(rows, tile_rows);
    const unsigned tiles = (rows + size - 1) / size;
    rows_scan[tid] = rows;
    tiles_scan[tid] = tiles;
    __syncthreads();
    // Hillis-Steele inclusive scan (exact integer sums).
    for (unsigned step = 1; step < 1024; step <<= 1) {
      const unsigned r = tid >= step ? rows_scan[tid - step] : 0;
      const unsigned t = tid >= step ? tiles_scan[tid - step] : 0;
      __syncthreads();
      rows_scan[tid] += r;
      tiles_scan[tid] += t;
      __syncthreads();
    }
    const unsigned first = carry_rows + rows_scan[tid] - rows;
    unsigned bucket = carry_tiles + tiles_scan[tid] - tiles;
    if (expert < experts) {
      offsets[expert + 1] = first + rows;
      if (size == tile_rows)
        for (unsigned row = 0; row < rows; row += tile_rows)
          buckets[bucket++] = {expert, min(tile_rows, rows - row), first + row};
      else
        for (unsigned t = 0, row = 0; t < tiles; ++t) {
          const unsigned count = (rows - row) / (tiles - t);
          buckets[bucket++] = {expert, count, first + row};
          row += count;
        }
    }
    __syncthreads();
    if (tid == 1023) {
      carry_rows += rows_scan[1023];
      carry_tiles += tiles_scan[1023];
    }
    __syncthreads();
  }
  if (tid == 0) {
    offsets[0] = 0;
    *bucket_count = carry_tiles;
  }
  for (unsigned i = carry_tiles + tid; i < capacity; i += 1024)
    buckets[i] = {};
}

__global__ __launch_bounds__(256) void FillBucketSlots(const std::int32_t* ids,
                                                       unsigned assignments,
                                                       const unsigned* offsets,
                                                       std::int32_t* slots,
                                                       std::int32_t* inverse) {
  // Stable compaction of this expert's slots, 256 IDs per step: a wave
  // ballot ranks the lanes, the eight wave totals rank the waves.
  const unsigned expert = blockIdx.x, tid = threadIdx.x;
  const unsigned lane = tid % 32, wave = tid / 32;
  __shared__ unsigned wave_counts[8];
  unsigned next = offsets[expert];
  for (unsigned base = 0; base < assignments; base += 256) {
    const unsigned slot = base + tid;
    const bool hit =
        slot < assignments && ids[slot] == static_cast<int>(expert);
    const auto mask = static_cast<unsigned>(__ballot(hit));
    const unsigned before = __popc(mask & ((1U << lane) - 1U));
    if (lane == 0)
      wave_counts[wave] = __popc(mask);
    __syncthreads();
    unsigned wave_base = 0, total = 0;
    for (unsigned w = 0; w < 8; ++w) {
      wave_base += w < wave ? wave_counts[w] : 0;
      total += wave_counts[w];
    }
    if (hit) {
      const unsigned packed = next + wave_base + before;
      slots[packed] = static_cast<std::int32_t>(slot);
      if (inverse != nullptr)
        inverse[slot] = static_cast<std::int32_t>(packed);
    }
    next += total;
    __syncthreads();
  }
}

// The same buckets and slots in O(assignments) work (counting sort), for a
// caller-supplied scratch of kBucketChunkSlots-slot chunk histograms. Every
// kernel is atomic-free in its results: LDS atomics only count, and each
// slot's place is its expert's offset, the expert's rows in earlier chunks
// and its rank among the chunk's earlier slots, which is the per-expert
// assignment order FillBucketSlots emits. The per-expert-scan kernels above
// reread all IDs once per expert (0.08 + 0.26 ms per layer at pp2048).
constexpr unsigned kBucketChunkSlots = 256;
constexpr unsigned kBucketChunkMaxExperts = 1024;

__global__ __launch_bounds__(256) void CountBucketChunks(
    const std::int32_t* ids, unsigned assignments, unsigned experts,
    unsigned* chunk_counts) {
  __shared__ unsigned histogram[kBucketChunkMaxExperts];
  for (unsigned e = threadIdx.x; e < experts; e += 256)
    histogram[e] = 0;
  __syncthreads();
  const unsigned slot = blockIdx.x * kBucketChunkSlots + threadIdx.x;
  if (slot < assignments) {
    const int expert = ids[slot];
    if (expert >= 0 && static_cast<unsigned>(expert) < experts)
      atomicAdd(&histogram[expert], 1U);
  }
  __syncthreads();
  for (unsigned e = threadIdx.x; e < experts; e += 256)
    chunk_counts[std::size_t{blockIdx.x} * experts + e] = histogram[e];
}

// Thread per expert: chunk counts become the expert's rows in earlier
// chunks (exclusive), and offsets[expert + 1] its total, as CountBuckets
// leaves it for DescribeBuckets.
__global__ __launch_bounds__(256) void ScanBucketChunks(unsigned* chunk_counts,
                                                        unsigned chunks,
                                                        unsigned experts,
                                                        unsigned* offsets) {
  const unsigned expert = blockIdx.x * 256 + threadIdx.x;
  if (expert >= experts)
    return;
  unsigned total = 0;
  for (unsigned c = 0; c < chunks; ++c) {
    unsigned* count = chunk_counts + std::size_t{c} * experts + expert;
    const unsigned rows = *count;
    *count = total;
    total += rows;
  }
  offsets[expert + 1] = total;
}

__global__ __launch_bounds__(256) void FillBucketChunks(
    const std::int32_t* ids, unsigned assignments, unsigned experts,
    const unsigned* offsets, const unsigned* chunk_counts, std::int32_t* slots,
    std::int32_t* inverse) {
  __shared__ int chunk_ids[kBucketChunkSlots];
  const unsigned first = blockIdx.x * kBucketChunkSlots;
  const unsigned slot = first + threadIdx.x;
  chunk_ids[threadIdx.x] = slot < assignments ? ids[slot] : -1;
  __syncthreads();
  const int expert = chunk_ids[threadIdx.x];
  if (slot >= assignments || expert < 0 ||
      static_cast<unsigned>(expert) >= experts)
    return;
  unsigned rank = 0;
  for (unsigned j = 0; j < threadIdx.x; ++j)
    rank += chunk_ids[j] == expert;
  const unsigned packed =
      offsets[expert] +
      chunk_counts[std::size_t{blockIdx.x} * experts + expert] + rank;
  slots[packed] = static_cast<std::int32_t>(slot);
  if (inverse != nullptr)
    inverse[slot] = static_cast<std::int32_t>(packed);
}

__global__ void RotateBuckets(const ex::DeviceLinear* bank, const float* input,
                              std::uint16_t* output, const unsigned* offsets,
                              const std::int32_t* slots, unsigned experts,
                              unsigned width, unsigned used, bool down) {
  const unsigned packed = blockIdx.y;
  if (packed >= offsets[experts])
    return;
  const unsigned lo = bucket::BucketExpert(offsets, experts, packed);
  const auto& l = bank[lo];
  const unsigned row = down ? slots[packed] : slots[packed] / used;
  const unsigned lane = threadIdx.x, first = blockIdx.x * 128 + lane * 4;
  const auto* suh = reinterpret_cast<const _Float16*>(l.suh);
  float v[4];
  __builtin_memcpy(v, input + size_t(row) * width + first, sizeof(v));
  arithmetic::RotateInputSegment(
      v, lane, first, suh,
      reinterpret_cast<_Float16*>(output) + size_t(packed) * width, 0, 1, true);
}

// Gate and up rotations of the same gathered rows in one pass: each input
// element is read once and rotated with both banks' suh, the arithmetic of
// two RotateBuckets launches.
__global__ void RotateGateUpBuckets(const ex::DeviceLinear* gate,
                                    const ex::DeviceLinear* up,
                                    const float* input, std::uint16_t* gate_out,
                                    std::uint16_t* up_out,
                                    const unsigned* offsets,
                                    const std::int32_t* slots, unsigned experts,
                                    unsigned width, unsigned used) {
  const unsigned packed = blockIdx.y;
  if (packed >= offsets[experts])
    return;
  const unsigned lo = bucket::BucketExpert(offsets, experts, packed);
  const unsigned row = slots[packed] / used;
  const unsigned lane = threadIdx.x, first = blockIdx.x * 128 + lane * 4;
  const auto* gs = reinterpret_cast<const _Float16*>(gate[lo].suh);
  const auto* us = reinterpret_cast<const _Float16*>(up[lo].suh);
  float g[4], u[4];
  __builtin_memcpy(g, input + size_t(row) * width + first, sizeof(g));
  __builtin_memcpy(u, g, sizeof(u));
  arithmetic::RotateInputSegment(
      g, lane, first, gs,
      reinterpret_cast<_Float16*>(gate_out) + size_t(packed) * width, 0, 1,
      true);
  arithmetic::RotateInputSegment(
      u, lane, first, us,
      reinterpret_cast<_Float16*>(up_out) + size_t(packed) * width, 0, 1, true);
}

// InT: float (Exl3PrefillExperts) or _Float16 (the FP16 raw path); the
// activation itself is kept only in the float form.
template<typename InT>
__global__ void RestoreActivateRotateBuckets(
    const ex::DeviceLinear* gate, const ex::DeviceLinear* up,
    const ex::DeviceLinear* down, const unsigned* offsets, unsigned experts,
    InT* gate_y, const InT* up_y, std::uint16_t* output, unsigned width,
    bool keep_activation) {
  const unsigned row = blockIdx.y, lane = threadIdx.x;
  if (row >= offsets[experts])
    return;
  const unsigned lo = bucket::BucketExpert(offsets, experts, row);
  const unsigned first = blockIdx.x * 128 + lane * 4;
  const auto& g = gate[lo];
  const auto& u = up[lo];
  const auto& d = down[lo];
  const auto* gs = reinterpret_cast<const _Float16*>(g.svh);
  const auto* us = reinterpret_cast<const _Float16*>(u.svh);
  const auto* ds = reinterpret_cast<const _Float16*>(d.suh);
  const auto offset = std::size_t{row} * width + first;
  float gv[4];
  float* trace = nullptr;
  if constexpr (std::is_same_v<InT, float>)
    if (keep_activation)
      trace = gate_y + offset;
  bucket::RotateActivation(gate_y + offset, up_y + offset, gs, us, ds, lane,
                           first, gv, trace);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    float scaled = gv[j];
    asm volatile("" : "+v"(scaled));
    reinterpret_cast<_Float16*>(output)[offset + j] =
        static_cast<_Float16>(scaled);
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

// WMMA returns raw inner dots. Rows with no safe normal FP16 scaling are
// overwritten by the same widened FMA/reduction order as routed decode.
// A bounded block grid checks each row before assigning its output tiles to
// the block's eight waves. The all-safe case launches <= 256 blocks, rather
// than one block for every (assignment, output tile) pair.
template<int Bits, typename OutT = float>
__global__ void BucketDownFallback(const ex::DeviceLinear* bank,
                                   const unsigned* offsets, unsigned experts,
                                   const std::int32_t* exponents,
                                   const std::uint16_t* input, OutT* output,
                                   unsigned k, unsigned n, unsigned assignments,
                                   unsigned* counts) {
  if (counts != nullptr && threadIdx.x == 0)
    atomicAdd(counts, 1U);
  const unsigned lane = threadIdx.x % 32;

  for (unsigned row = blockIdx.x; row < assignments; row += gridDim.x) {
    if (row >= offsets[experts] || exponents[row] >= 0)
      continue;
    if (counts != nullptr && threadIdx.x == 0)
      atomicAdd(counts + 1, 1U);
    const unsigned expert = bucket::BucketExpert(offsets, experts, row);
    const auto& l = bank[expert];
    const auto* x =
        reinterpret_cast<const _Float16*>(input) + std::size_t{row} * k;

    for (unsigned nt = threadIdx.x / 32; nt < n / 16; nt += blockDim.x / 32) {
      float a, b;
      RowTileDot<Bits, true>(l, x, nt, lane, a, b);
      if (lane % 4 == 0) {
        output[std::size_t{row} * n + nt * 16 + lane / 4] =
            static_cast<OutT>(a);
        output[std::size_t{row} * n + nt * 16 + lane / 4 + 8] =
            static_cast<OutT>(b);
      }
    }
  }
}

// destination == nullptr restores in place (packed order); otherwise the
// restored row goes to destination row slots[row] (the bucket scatter fused).
__global__ void RestoreDownBuckets(const ex::DeviceLinear* bank,
                                   const unsigned* offsets, unsigned experts,
                                   const std::int32_t* exponents, float* output,
                                   unsigned width, float* destination,
                                   const std::int32_t* slots) {
  const unsigned row = blockIdx.y, lane = threadIdx.x;
  if (row >= offsets[experts])
    return;
  const unsigned lo = bucket::BucketExpert(offsets, experts, row);
  const unsigned first = blockIdx.x * 128 + lane * 4;
  const auto offset = std::size_t{row} * width + first;
  const auto* svh = reinterpret_cast<const _Float16*>(bank[lo].svh);
  const int exponent = exponents[row];
  const float scale =
      exponent > 0 ? __builtin_bit_cast(float, unsigned(127 - exponent) << 23)
                   : 1.0F;
  float v[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    v[j] = output[offset + j] * scale;
    asm volatile("" : "+v"(v[j]));
  }
  arithmetic::RestoreOutputValues(v, lane, svh + first);
  float* target =
      destination == nullptr
          ? output + offset
          : destination +
                std::size_t{static_cast<unsigned>(slots[row])} * width + first;
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    target[j] = v[j];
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

// Prefix and selected segments use the original N stride. Segment grid is
// bounded by extras, and its inactive blocks read neither weights nor input.
template<int Bits>
__global__ void HeadGemv(ex::DeviceLinear l, const std::uint16_t* input,
                         float* output, unsigned prefix_segments,
                         const unsigned* selected) {
  const unsigned index = blockIdx.y;
  if (index >= prefix_segments && index - prefix_segments >= selected[0])
    return;
  const unsigned segment =
      index < prefix_segments ? index : selected[1 + index - prefix_segments];
  const unsigned lane = threadIdx.x;
  const unsigned nt = segment * 8 + blockIdx.x;
  float a, b;
  RowTileDot<Bits, false>(l, reinterpret_cast<const _Float16*>(input), nt, lane,
                          a, b);
  if (lane % 4 == 0) {
    const auto offset = std::size_t{index} * 128 + blockIdx.x * 16 + lane / 4;
    output[offset] = a;
    output[offset + 8] = b;
  }
}

__global__ void RestoreHead(ex::DeviceLinear l, float* values, float* logits,
                            unsigned prefix, const unsigned* selected) {
  const unsigned index = blockIdx.x;
  const unsigned prefix_segments = prefix / 128;
  if (index >= prefix_segments && index - prefix_segments >= selected[0])
    return;
  const unsigned segment =
      index < prefix_segments ? index : selected[1 + index - prefix_segments];
  const unsigned lane = threadIdx.x;
  const auto* svh = reinterpret_cast<const _Float16*>(l.svh);
  float v[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    v[j] = values[std::size_t{index} * 128 + lane * 4 + j];
  arithmetic::RestoreOutputValues(v, lane, svh + segment * 128 + lane * 4);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const unsigned col = lane * 4 + j;
    const float y = v[j];
    values[std::size_t{index} * 128 + col] = y;
    if (index < prefix_segments)
      logits[index * 128 + col] = y;
  }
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

void Exl3Scatter(const float* x, const std::int32_t* slots, float* out,
                 std::uint32_t count, std::uint32_t width, hipStream_t stream) {
  hipLaunchKernelGGL(ScatterRows,
                     dim3((std::size_t{count} * width + 255) / 256), dim3(256),
                     0, stream, x, slots, out, count, width);
  Check();
}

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
      launch.template operator()<3>();
      break;
    case 4:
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
  if (raw_only)
    hipLaunchKernelGGL((BucketDownFallback<Bits, _Float16>),
                       dim3(std::min(assignments, 256U)), dim3(256), 0, stream,
                       down.device, scratch.offsets, down.experts,
                       scratch.down_exponents, scratch.input,
                       reinterpret_cast<_Float16*>(scratch.out), down.cols,
                       down.rows, assignments, counts);
  else
    hipLaunchKernelGGL((BucketDownFallback<Bits>),
                       dim3(std::min(assignments, 256U)), dim3(256), 0, stream,
                       down.device, scratch.offsets, down.experts,
                       scratch.down_exponents, scratch.input, scratch.out,
                       down.cols, down.rows, assignments, counts);
}

template<int Bits>
void LaunchHead(const DeviceLinear& l, const Exl3Scratch& s, unsigned prefix,
                unsigned extras, hipStream_t stream) {
  hipLaunchKernelGGL((HeadGemv<Bits>), dim3(8, prefix / 128 + extras), dim3(32),
                     0, stream, l, s.projection.fast_input, s.head_values,
                     prefix / 128, s.head_segments);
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
  const auto bound = std::min<std::uint64_t>(
      assignments, std::uint64_t{experts} + assignments / tile_rows);
  if (max_buckets < bound)
    throw std::invalid_argument("EXL3 bucket descriptor capacity too small");
  const unsigned chunks =
      (assignments + kBucketChunkSlots - 1) / kBucketChunkSlots;
  if (assignments != 0 && experts <= kBucketChunkMaxExperts &&
      temp != nullptr &&
      temp_bytes >= Exl3BucketChunkBytes(assignments, experts)) {
    auto* chunk_counts = static_cast<unsigned*>(temp);
    hipLaunchKernelGGL(CountBucketChunks, dim3(chunks), dim3(kBucketChunkSlots),
                       0, stream, ids, assignments, experts, chunk_counts);
    hipLaunchKernelGGL(ScanBucketChunks, dim3((experts + 255) / 256), dim3(256),
                       0, stream, chunk_counts, chunks, experts, offsets);
    hipLaunchKernelGGL(DescribeBuckets, dim3(1), dim3(1024), 0, stream, offsets,
                       experts, tile_rows, buckets, bucket_count, max_buckets);
    hipLaunchKernelGGL(FillBucketChunks, dim3(chunks), dim3(kBucketChunkSlots),
                       0, stream, ids, assignments, experts, offsets,
                       chunk_counts, slots, inverse);
    Check();
    return;
  }
  hipLaunchKernelGGL(CountBuckets, dim3(experts), dim3(256), 0, stream, ids,
                     assignments, offsets);
  hipLaunchKernelGGL(DescribeBuckets, dim3(1), dim3(1024), 0, stream, offsets,
                     experts, tile_rows, buckets, bucket_count, max_buckets);
  hipLaunchKernelGGL(FillBucketSlots, dim3(experts), dim3(256), 0, stream, ids,
                     assignments, offsets, slots, inverse);
  Check();
}

std::size_t Exl3BucketChunkBytes(std::uint32_t assignments,
                                 std::uint32_t experts) {
  const std::size_t chunks =
      (std::size_t{assignments} + kBucketChunkSlots - 1) / kBucketChunkSlots;
  return chunks * experts * sizeof(unsigned);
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
  hipLaunchKernelGGL(RotateBuckets, dim3(width / 128, assignments), dim3(32), 0,
                     stream, bank, input, rotated, offsets, slots, experts,
                     width, used, down);
  Check();
}

void Exl3ScatterExpertBuckets(const float* packed, const std::int32_t* slots,
                              float* out, std::uint32_t assignments,
                              std::uint32_t width, hipStream_t stream) {
  if (assignments != 0)
    Exl3Scatter(packed, slots, out, assignments, width, stream);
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
  hipLaunchKernelGGL(RestoreDownBuckets, dim3(down.rows / 128, assignments),
                     dim3(32), 0, stream, down.device, scratch.offsets,
                     down.experts, scratch.down_exponents, scratch.out,
                     down.rows, scatter_out, scratch.slots);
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
  hipLaunchKernelGGL(
      (bucket::RestoreActivateScaleBuckets<true>), dim3(assignments),
      dim3(32 * (width / 128)), 0, stream, gate, up, down, offsets, experts,
      reinterpret_cast<const _Float16*>(gate_y),
      reinterpret_cast<const _Float16*>(up_y), output, exponents, width);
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
    hipLaunchKernelGGL(RotateGateUpBuckets, dim3(g.cols / 128, assignments),
                       dim3(32), 0, stream, g.device, u.device, x,
                       scratch.input, up_input, scratch.offsets, scratch.slots,
                       g.experts, g.cols, used);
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
    hipLaunchKernelGGL(RestoreActivateRotateBuckets<float>,
                       dim3(d.cols / 128, assignments), dim3(32), 0, stream,
                       g.device, u.device, d.device, scratch.offsets, d.experts,
                       scratch.gate, scratch.up, scratch.input, d.cols,
                       trace != nullptr && trace->activation != nullptr);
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
    if (hipMemsetAsync(s.tile_count, 0, sizeof(unsigned), stream) != hipSuccess)
      throw std::runtime_error("EXL3 route counter reset failed");
    hipLaunchKernelGGL(BuildTiles, dim3((g.experts + 63) / 64), dim3(64), 0,
                       stream, ids, assignments, s.tiles, s.tile_count,
                       g.experts, tile_rows);
  }
  // The assignment-row launches stride their rows like LaunchRouted.
  const unsigned grid_rows = RoutedGridRows(assignments, s);
  hipLaunchKernelGGL(RotateAssignments, dim3(g.cols / 128, grid_rows, 2),
                     dim3(32), 0, stream, g.device, u.device, ids, x,
                     s.routed_input, used, g.cols, assignments);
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
    hipLaunchKernelGGL(RestoreActivateScale, dim3(assignments),
                       dim3(32 * (d.cols / 128)), 0, stream, g.device, u.device,
                       d.device, ids, gate, up, s.routed_input,
                       s.down_exponents, d.cols);
  else
    hipLaunchKernelGGL(RestoreActivateRotate, dim3(g.rows / 128, grid_rows),
                       dim3(32), 0, stream, g.device, u.device, d.device, ids,
                       gate, up, s.routed_input, g.rows, assignments);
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
  hipLaunchKernelGGL(RestoreDownAssignments,
                     dim3(d.rows / 128, RoutedGridRows(assignments, s)),
                     dim3(32), 0, stream, d.device, ids, out, d.rows,
                     assignments);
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
  format.head(l, s, prefix, extras, stream);
  hipLaunchKernelGGL(RestoreHead, dim3(prefix / 128 + extras), dim3(32), 0,
                     stream, l, s.head_values, logits, prefix, s.head_segments);
  if (extras != 0)
    hipLaunchKernelGGL(GatherHead, dim3((extras + 255) / 256), dim3(256), 0,
                       stream, s.head_values, logits, prefix, ids, extras, l.n,
                       s.head_segments);
  Check();
}

// Loaded at executor creation (code_objects.hpp).
hipError_t PrepareExperts() {
  hipFuncAttributes attributes{};
  return hipFuncGetAttributes(&attributes,
                              reinterpret_cast<const void*>(BuildTiles));
}

}  // namespace gufo::quant::exl3
