#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::gemm {
// Leave 32 KiB of the 2 MiB gfx1151 L2 for results and other traffic.
inline constexpr std::size_t kGfx1151L2Budget = (2048 - 32) * 1024;

struct TileRaster {
  unsigned rows, tokens, group_rows;

  __host__ __device__ constexpr uint2 Get(unsigned index) const {
    if (tokens == 1)
      return {index, 0};
    const unsigned span = group_rows * tokens;
    const unsigned group = index / span;
    const unsigned first = group * group_rows;
    const unsigned width = std::min(group_rows, rows - first);
    const unsigned offset = index - group * span;
    return {first + offset % width, offset / width};
  }
};

using Fragment = float __attribute__((ext_vector_type(8)));
using HalfFragment = _Float16 __attribute__((ext_vector_type(16)));
using Bf16Fragment = short __attribute__((ext_vector_type(16)));

template<bool BF16, class T>
__device__ __forceinline__ std::uint16_t MatrixBits(T x) {
  if constexpr (BF16 && std::is_same_v<T, hip_bfloat16>)
    return __builtin_bit_cast(std::uint16_t, x);
  else if constexpr (BF16)
    return __builtin_bit_cast(std::uint16_t, hip_bfloat16(float(x)));
  else
    return __builtin_bit_cast(std::uint16_t, _Float16(float(x)));
}

template<bool BF16>
__device__ __forceinline__ Fragment Accumulate(HalfFragment a, HalfFragment b,
                                               Fragment c) {
  if constexpr (BF16)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
        __builtin_bit_cast(Bf16Fragment, a),
        __builtin_bit_cast(Bf16Fragment, b), c);
  else {
#if __clang_major__ >= 24
    asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
    return c;
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
  }
}

template<bool BF16, bool IsWeight, unsigned Width = 8, class Tile>
__device__ __forceinline__ auto MatrixStrip(const Tile& tile, unsigned term,
                                            unsigned row, unsigned k0,
                                            unsigned k) {
  if constexpr (requires { tile.template FetchWeight<8>(row, k0); }) {
    // Packed tiles cover whole K32 blocks. Clamp ragged fetches so the
    // loads can stay live in registers until LDS commit.
    if constexpr (IsWeight)
      return tile.template FetchWeight<Width>(row, k0);
    else
      return tile.Activation8(term, min(row, tile.tokens - 1), k0);
  } else {
    if (row >= unsigned(IsWeight ? tile.rows : tile.tokens))
      return uint4{};
    if (k0 + 8 <= k) {
      if constexpr (IsWeight && requires { tile.Weight8(row, k0); })
        return tile.Weight8(row, k0);
      if constexpr (!IsWeight && requires { tile.Activation8(term, row, k0); })
        return tile.Activation8(term, row, k0);
    }
    std::uint16_t bits[8]{};
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
      if (k0 + i < k) {
        if constexpr (IsWeight)
          bits[i] = MatrixBits<BF16>(tile.Weight(row, k0 + i));
        else
          bits[i] = MatrixBits<BF16>(tile.Activation(term, row, k0 + i));
      }
    return __builtin_bit_cast(uint4, bits);
  }
}

// Cooperative K32 panels reuse each weight across all token waves. Native
// BF16 uses a fresh partial every K64, then adds it on the F32 VALU to avoid
// the bias of a long WMMA accumulator chain. The same weight panel serves
// all residual activation planes before the next panel is loaded.
template<bool BF16, int Rows, int Tokens, int RowWaves, int TokenWaves,
         int Terms = 1, class Map>
__global__ __launch_bounds__(32 * RowWaves *
                             TokenWaves) void TiledGemm(Map map, unsigned k,
                                                        TileRaster raster) {
  constexpr int lanes = 32 * RowWaves * TokenWaves;
  constexpr int nr = Rows / (16 * RowWaves), nt = Tokens / (16 * TokenWaves);
  static_assert(nr > 0 && nt > 0 && Rows % (16 * RowWaves) == 0 &&
                Tokens % (16 * TokenWaves) == 0);
  const auto coords = raster.Get(blockIdx.x);
  const unsigned t0 = coords.y * Tokens;
  const auto tile = map.Get(coords.x * Rows, t0);
  using Tile = std::remove_cv_t<decltype(tile)>;
  const unsigned r0 = tile.first_row;
  constexpr unsigned pitch = 32;
  constexpr unsigned stage = [] {
    if constexpr (requires { Tile::kStoreTokens; })
      return unsigned(Tile::kStoreTokens);
    else
      return 0u;
  }();
  constexpr bool lane_weights =
      !BF16 && Terms == 1 && nr == 2 && TokenWaves == 1 &&
      requires { tile.template FetchWeight<32>(0, 0); };
  // Reuse the former weight panel's budget for a second activation panel.
  constexpr unsigned panels = lane_weights && Rows >= Tokens ? 2 : 1;
  struct NoWeightPanel {};
  struct Panels {
    [[no_unique_address]] std::conditional_t<lane_weights, NoWeightPanel,
                                             std::uint16_t[Rows][pitch]> w;
    std::uint16_t a[panels][Tokens][pitch];
  };
  constexpr std::size_t result_bytes = [] {
    if constexpr (stage) {
      static_assert(Tile::kStorePitch >= Rows);
      return sizeof(float) * stage * Tile::kStorePitch;
    } else {
      return std::size_t{0};
    }
  }();
  alignas(16) __shared__ unsigned char
      storage[result_bytes > sizeof(Panels) ? result_bytes : sizeof(Panels)];
  auto& [w, a] = *reinterpret_cast<Panels*>(storage);
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const unsigned wr = (wave % RowWaves) * nr * 16,
                 wt = (wave / RowWaves) * nt * 16;
  constexpr bool split_bf16 = BF16 && !requires { Tile::kContinuous; };
  constexpr bool raw_weights = requires { tile.template FetchWeight<8>(0, 0); };
  constexpr bool prefetch =
      !BF16 && Terms == 1 && (raw_weights || Tokens >= 128);
  constexpr unsigned weight_width = raw_weights ? 16 : 8;
  constexpr unsigned w_strips =
      (Rows * (32 / weight_width) + lanes - 1) / lanes;
  constexpr unsigned a_strips = (Tokens * 4 + lanes - 1) / lanes;
  Fragment sums[nt][nr]{}, parts[nt][nr]{};
  decltype(MatrixStrip<BF16, true, weight_width>(tile, 0, r0, 0,
                                                 k)) next_w[w_strips];
  uint4 next_a[panels][a_strips];
  // Adjacent pairs of rows rotate the four 16-byte strips across LDS banks.
  const auto swizzle = [](unsigned row, unsigned col) {
    return (col ^ ((row / 2) & 3)) * 8;
  };
  const auto fetch = [&]<bool Weight, unsigned Strips>(
                         auto(&panel)[Strips], unsigned k0, unsigned term) {
    constexpr unsigned height = Weight ? Rows : Tokens;
    const unsigned start = Weight ? r0 : t0;
    constexpr unsigned width = Weight ? weight_width : 8;
    constexpr unsigned per_row = pitch / width;
#pragma unroll
    for (unsigned i = 0; i < Strips; ++i) {
      const unsigned strip = tid + i * lanes;
      if ((raw_weights && height * per_row % lanes == 0) ||
          strip < height * per_row)
        panel[i] = MatrixStrip<BF16, Weight, width>(
            tile, term, start + strip / per_row, k0 + strip % per_row * width,
            k);
    }
  };
  const auto commit = [&]<bool Weight, unsigned Height, unsigned Strips>(
                          std::uint16_t (&panel)[Height][pitch],
                          const auto(&data)[Strips]) {
    constexpr unsigned width = Weight ? weight_width : 8;
    constexpr unsigned per_row = pitch / width;
#pragma unroll
    for (unsigned i = 0; i < Strips; ++i) {
      const unsigned strip = tid + i * lanes;
      if ((raw_weights && Height * per_row % lanes == 0) ||
          strip < Height * per_row) {
        const unsigned row = strip / per_row;
        const unsigned first = (strip % per_row) * (width / 8);
        if constexpr (raw_weights && Weight) {
          // Two LDS strips share one block scale in this lane.
          const auto decoded = data[i].Decode();
          uint4 bits[2];
          __builtin_memcpy(bits, &decoded, sizeof(bits));
          __builtin_memcpy(&panel[row][swizzle(row, first)], &bits[0],
                           sizeof(uint4));
          __builtin_memcpy(&panel[row][swizzle(row, first + 1)], &bits[1],
                           sizeof(uint4));
        } else {
          uint4 bits = data[i];
          if constexpr (raw_weights)
            if (row + t0 >= tile.tokens)
              bits = {};
          __builtin_memcpy(&panel[row][swizzle(row, first)], &bits,
                           sizeof(bits));
        }
      }
    }
  };
  const auto fragment = [&](const std::uint16_t (&row)[pitch], unsigned r,
                            unsigned col) {
    uint4 bits[2];
    __builtin_memcpy(bits, &row[swizzle(r, col)], sizeof(uint4));
    __builtin_memcpy(bits + 1, &row[swizzle(r, col + 1)], sizeof(uint4));
    return __builtin_bit_cast(HalfFragment, bits);
  };
  using Words = unsigned __attribute__((ext_vector_type(8)));
  struct RowHalves {
    Words parts[2];
  };
  const auto fetch_lane_weight = [&](unsigned at) {
    if constexpr (lane_weights)
      return tile.template FetchWeight<32>(r0 + wr + lane, at);
    else
      return NoWeightPanel{};
  };
  auto next_lane_w =
      k ? fetch_lane_weight(0) : decltype(fetch_lane_weight(0)){};
  const auto fetch_activations = [&](unsigned at) {
#pragma unroll
    for (unsigned p = 0; p < panels; ++p)
      if (p == 0 || at + 32 * p < k)
        fetch.template operator()<false>(next_a[p], at + 32 * p, 0);
  };
  if constexpr (prefetch) {
    if (k) {
      if constexpr (!lane_weights)
        fetch.template operator()<true>(next_w, 0, 0);
      fetch_activations(0);
    }
  }
  for (unsigned k0 = 0; k0 < k; k0 += 32 * panels) {
    if constexpr (!lane_weights) {
      if constexpr (!prefetch)
        fetch.template operator()<true>(next_w, k0, 0);
      commit.template operator()<true>(w, next_w);
    }
#pragma unroll
    for (unsigned term = 0; term < Terms; ++term) {
#pragma unroll
      for (unsigned p = 0; p < panels; ++p) {
        const unsigned at = k0 + 32 * p;
        if (lane_weights && at >= k)
          break;
        if constexpr (!prefetch)
          fetch.template operator()<false>(next_a[p], at, term);
        commit.template operator()<false>(a[p], next_a[p]);
      }
      __syncthreads();
      if constexpr (prefetch) {
        const unsigned next = k0 + 32 * panels;
        if (next < k) {
          if constexpr (!lane_weights)
            fetch.template operator()<true>(next_w, k0 + 32, 0);
          fetch_activations(next);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
      // Roll one raw weight block through the register buffer per K32.
#pragma unroll 1
      for (unsigned p = 0; p < panels; ++p) {
        RowHalves own;
        if constexpr (lane_weights) {
          const unsigned at = k0 + 32 * p;
          if (at >= k)
            break;
          own = __builtin_bit_cast(RowHalves, next_lane_w.Decode());
          if (at + 32 < k)
            next_lane_w = fetch_lane_weight(at + 32);
          __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int k16 = 0; k16 < 32; k16 += 16) {
          HalfFragment weights[nr];
          if constexpr (lane_weights) {
            const auto here = own.parts[k16 / 16];
            Words peer;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
              peer[i] = XorLane(here[i], 16);
            weights[0] =
                __builtin_bit_cast(HalfFragment, lane < 16 ? here : peer);
            weights[1] =
                __builtin_bit_cast(HalfFragment, lane < 16 ? peer : here);
          } else {
#pragma unroll
            for (int r = 0; r < nr; ++r) {
              const unsigned row = wr + r * 16 + lane % 16;
              weights[r] = fragment(w[row], row, k16 / 8);
            }
          }
#pragma unroll
          for (int t = 0; t < nt; ++t) {
            const unsigned row = wt + t * 16 + lane % 16;
            const auto activation = fragment(a[p][row], row, k16 / 8);
#pragma unroll
            for (int r = 0; r < nr; ++r) {
              auto& acc = split_bf16 ? parts[t][r] : sums[t][r];
              acc = Accumulate<BF16>(activation, weights[r], acc);
            }
          }
        }
      }
      __syncthreads();
    }
    if constexpr (split_bf16)
      if ((k0 & 32) || k0 + 32 >= k) {
#pragma unroll
        for (int t = 0; t < nt; ++t)
#pragma unroll
          for (int r = 0; r < nr; ++r) {
            sums[t][r] += parts[t][r];
            parts[t][r] = Fragment{};
          }
      }
  }
  if constexpr (stage) {
    static_assert(stage % 16 == 0 && Tokens % stage == 0);
    // The contraction's last barrier retires the input panels. Reuse those
    // LDS bytes for groups of full projected rows.
    auto* result = reinterpret_cast<float*>(storage);
#pragma unroll
    for (unsigned base = 0; base < Tokens; base += stage) {
#pragma unroll
      for (int t = 0; t < nt; ++t) {
        const unsigned local = wt + t * 16;
        if (local < base || local >= base + stage)
          continue;
#pragma unroll
        for (int r = 0; r < nr; ++r)
          tile.Write(sums[t][r], local - base, wr + r * 16, result);
      }
      __syncthreads();
      tile.Finish(t0 + base, r0, result);
      if (base + stage < Tokens)
        __syncthreads();
    }
  } else {
#pragma unroll
    for (int t = 0; t < nt; ++t)
#pragma unroll
      for (int r = 0; r < nr; ++r)
        tile.Store(sums[t][r], t0 + wt + t * 16, r0 + wr + r * 16);
  }
}

template<bool BF16, int Rows, int Tokens, int RowWaves, int TokenWaves,
         int Terms = 1, class Map>
void LaunchTileGemm(Map map, unsigned k, std::size_t weight_row_bytes,
                    std::size_t activation_row_bytes, hipStream_t stream,
                    unsigned batches = 1) {
  if (!map.rows || !map.tokens || !batches)
    return;
  const unsigned rows = (map.rows - 1) / Rows + 1;
  const unsigned tokens = (map.tokens - 1) / Tokens + 1;
  const std::size_t activation = Tokens * Terms * activation_row_bytes;
  const std::size_t weights = Rows * weight_row_bytes;
  const auto fit = weights && activation < kGfx1151L2Budget
                       ? (kGfx1151L2Budget - activation) / weights
                       : 0;
  const TileRaster raster{rows, tokens,
                          unsigned(std::clamp<std::size_t>(fit, 1, rows))};
  TiledGemm<BF16, Rows, Tokens, RowWaves, TokenWaves, Terms>
      <<<dim3(rows * tokens, 1, batches), 32 * RowWaves * TokenWaves, 0,
         stream>>>(map, k, raster);
}

struct FloatOutput {
  float* y;
  size_t ldy;
  __device__ void Write(Fragment acc, unsigned t, unsigned r, unsigned tokens,
                        unsigned rows) const {
    const unsigned col = r + threadIdx.x % 16;
    if (col >= rows)
      return;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const unsigned token = t + 2 * i + (threadIdx.x % 32) / 16;
      if (token < tokens)
        y[size_t(token) * ldy + col] = acc[i];
    }
  }
};

template<bool BF16, class W, class X, class Output = FloatOutput>
struct LinearTile {
  const W* w;
  const X* x;
  size_t ldw, ldx, plane_stride;
  unsigned tokens, rows, first_row;
  Output output;
  __device__ LinearTile Get(unsigned row, unsigned) const {
    auto tile = *this;
    tile.first_row = row;
    return tile;
  }
  __device__ auto Weight(unsigned row, unsigned c) const {
    return w[size_t(row) * ldw + c];
  }
  __device__ auto Activation(unsigned term, unsigned tok, unsigned c) const {
    return x[size_t(term) * plane_stride + size_t(tok) * ldx + c];
  }
  template<class T>
  __device__ static uint4 Strip(const T* p) {
    if constexpr ((BF16 && std::is_same_v<T, hip_bfloat16>) ||
                  (!BF16 && (std::is_same_v<T, __half> ||
                             std::is_same_v<T, _Float16>))) {
      uint4 bits;
      __builtin_memcpy(&bits, p, sizeof(bits));
      return bits;
    } else {
      std::uint16_t bits[8];
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        bits[i] = MatrixBits<BF16>(p[i]);
      return __builtin_bit_cast(uint4, bits);
    }
  }
  __device__ uint4 Weight8(unsigned row, unsigned c) const {
    return Strip(w + size_t(row) * ldw + c);
  }
  __device__ uint4 Activation8(unsigned term, unsigned tok, unsigned c) const {
    return Strip(x + size_t(term) * plane_stride + size_t(tok) * ldx + c);
  }
  __device__ void Store(Fragment acc, unsigned t, unsigned r) const {
    output.Write(acc, t, r, tokens, rows);
  }
};

// Wide prompts amortize K-panel fetches across 128 tokens. A small
// output needs narrower workgroups to expose enough independent tiles.
template<class Launch>
void DispatchHalfPrefill(unsigned tokens, unsigned rows, Launch launch) {
  if (tokens <= 32 || rows < 64)
    launch.template operator()<64, 32, 4, 2>();
  else if (tokens < 96)
    launch.template operator()<128, 64, 4, 2>();
  else if (rows <= 512)
    launch.template operator()<64, 128, 2, 4>();
  else
    launch.template operator()<256, 128, 4, 2>();
}

template<bool BF16, class W, class X>
void LaunchTiled(const W* w, const X* x, float* y, unsigned tokens,
                 unsigned rows, unsigned k, size_t ldw, size_t ldx, size_t ldy,
                 hipStream_t stream) {
  LinearTile<BF16, W, X> map{w, x, ldw, ldx, 0, tokens, rows, 0, {y, ldy}};
  const auto launch =
      [&]<int Rows, int Tokens, int RowWaves, int TokenWaves>() {
        LaunchTileGemm<BF16, Rows, Tokens, RowWaves, TokenWaves>(
            map, k, sizeof(W) * k, sizeof(X) * k, stream);
      };
  if constexpr (!BF16) {
    DispatchHalfPrefill(tokens, rows, launch);
  } else if (tokens <= 32 || rows < 64) {
    launch.template operator()<64, 32, 4, 2>();
  } else {
    launch.template operator()<128, 64, 4, 2>();
  }
}
}  // namespace gufo::hip::gemm
