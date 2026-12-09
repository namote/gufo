#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "src/kernels/rocm/gemm/raster.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::gemm {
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

template<bool BF16, bool IsWeight, int Width = 8, class Tile>
__device__ __forceinline__ auto MatrixStrip(const Tile& tile, unsigned term,
                                            unsigned row, unsigned k0,
                                            unsigned k) {
  if constexpr (requires { tile.template FetchWeight<8>(row, k0); }) {
    // Packed tiles cover whole K32 blocks. Clamp ragged fetches so the
    // loads can stay live in registers until LDS commit.
    if constexpr (IsWeight)
      return tile.template FetchWeight<Width>(row, k0);
    else
      return tile.template FetchActivation<Width>(min(row, tile.tokens - 1),
                                                  k0);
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

// A staged tile that reads its own per-token inputs for each result group
// (epilogue operands beside the contraction).
template<class Tile>
concept StagedInputs = requires(const Tile& tile) {
  Tile::kStoreTokens;
  tile.Inputs(0u, 0u);
};

// A weight panel serves all token waves and residual activation planes.
// Native BF16 uses a fresh partial every K64 to avoid the bias of a long
// WMMA accumulator chain.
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
  constexpr unsigned stage = [] {
    if constexpr (requires { Tile::kStoreTokens; })
      return unsigned(Tile::kStoreTokens);
    return 0u;
  }();
  constexpr bool raw_weights = requires { tile.template FetchWeight<8>(0, 0); };
  constexpr bool packed = raw_weights && !BF16 && Terms == 1;
  constexpr bool wide = packed && Rows >= lanes;
  constexpr bool lane_weights = packed && nr == 2 && TokenWaves == 1;
  constexpr unsigned panels = wide || (lane_weights && Rows >= Tokens) ? 2 : 1;
  constexpr unsigned pitch = 32, weight_strips = wide ? 1 : 4,
                     activation_strips = wide && !lane_weights ? 2 : 4;
  struct NoWeightPanel {};
  struct Panels {
    [[no_unique_address]] std::conditional_t<
        lane_weights, NoWeightPanel, std::uint16_t[panels][Rows][pitch]> w;
    std::uint16_t a[panels][Tokens][pitch];
  };
  constexpr std::size_t result_bytes = []() -> std::size_t {
    if constexpr (stage) {
      static_assert(Tile::kStorePitch >= Rows);
      return sizeof(float) * stage * Tile::kStorePitch;
    }
    return 0;
  }();
  alignas(16) __shared__ unsigned char
      storage[result_bytes > sizeof(Panels) ? result_bytes : sizeof(Panels)];
  auto& [w, a] = *reinterpret_cast<Panels*>(storage);
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const unsigned wr = (wave % RowWaves) * nr * 16,
                 wt = (wave / RowWaves) * nt * 16;
  constexpr bool split_bf16 = BF16 && !requires { Tile::kContinuous; };
  constexpr bool prefetch =
      !BF16 && Terms == 1 && (raw_weights || Tokens >= 128);
  Fragment sums[nt][nr]{}, parts[nt][nr]{};
  decltype(MatrixStrip<BF16, true, pitch / weight_strips>(
      tile, 0, r0, 0,
      k)) next_w[panels][(Rows * weight_strips + lanes - 1) / lanes];
  decltype(MatrixStrip<BF16, false, pitch / activation_strips>(
      tile, 0, t0, 0,
      k)) next_a[panels][(Tokens * activation_strips + lanes - 1) / lanes];
  // Adjacent pairs of rows rotate the four 16-byte strips across LDS banks.
  const auto swizzle = [](unsigned row, unsigned col) {
    return (col ^ ((row / 2) & 3)) * 8;
  };
  const auto each_strip = [&]<bool Weight, unsigned Strips>(auto(&data)[Strips],
                                                            auto transfer) {
    constexpr unsigned height = Weight ? Rows : Tokens;
    constexpr unsigned per_row = Weight ? weight_strips : activation_strips;
#pragma unroll
    for (unsigned i = 0; i < Strips; ++i) {
      const unsigned strip = tid + i * lanes;
      if (height * per_row % lanes == 0 || strip < height * per_row)
        transfer.template operator()<pitch / per_row>(
            data[i], strip / per_row, strip % per_row * (pitch / per_row));
    }
  };
  const auto fetch = [&]<bool Weight>(auto& data, unsigned k0, unsigned term) {
    each_strip.template operator()<Weight>(
        data, [&]<unsigned Width>(auto& raw, unsigned row, unsigned c) {
          raw = MatrixStrip<BF16, Weight, Width>(
              tile, term, (Weight ? r0 : t0) + row, k0 + c, k);
        });
  };
  const auto commit = [&]<bool Weight>(auto& panel, const auto& data) {
    each_strip.template operator()<Weight>(
        data, [&]<unsigned Width>(const auto& raw, unsigned row, unsigned c) {
          std::array<uint4, Width / 8> bits;
          if constexpr (requires { raw.Decode(); })
            bits = __builtin_bit_cast(decltype(bits), raw.Decode());
          else
            bits = __builtin_bit_cast(decltype(bits), raw);
          if (raw_weights && !Weight && row + t0 >= tile.tokens)
            bits = {};
#pragma unroll
          for (unsigned j = 0; j < bits.size(); ++j)
            __builtin_memcpy(&panel[row][swizzle(row, c / 8 + j)], &bits[j],
                             sizeof(uint4));
        });
  };
  const auto fragment = [&](const std::uint16_t (&row)[pitch], unsigned r,
                            unsigned col) {
    uint4 bits[2];
    __builtin_memcpy(bits, &row[swizzle(r, col)], sizeof(uint4));
    __builtin_memcpy(bits + 1, &row[swizzle(r, col + 1)], sizeof(uint4));
    return __builtin_bit_cast(HalfFragment, bits);
  };
  using Words = unsigned __attribute__((ext_vector_type(8)));
  using RowHalves = std::array<Words, 2>;
  const auto fetch_lane_weight = [&](unsigned at) {
    if constexpr (lane_weights)
      return tile.template FetchWeight<32>(r0 + wr + lane, at);
    else
      return NoWeightPanel{};
  };
  auto next_lane_w =
      k ? fetch_lane_weight(0) : decltype(fetch_lane_weight(0)){};
  const auto fetch_panels = [&](unsigned k0) {
#pragma unroll
    for (unsigned p = 0; p < panels && 32 * p < k - k0; ++p) {
      const unsigned at = k0 + 32 * p;
      if constexpr (!lane_weights)
        fetch.template operator()<true>(next_w[p], at, 0);
      fetch.template operator()<false>(next_a[p], at, 0);
    }
  };
  // A staged tile may read its own inputs for each result group (Inputs).
  // The first group's reads are issued before the contraction and each next
  // group's before the current group's barriers (K 256, 8192 tokens, all
  // row tiles grouped: 1774 -> 1680 us).
  constexpr bool staged_inputs = StagedInputs<Tile>;
  const auto stage_inputs = [&](unsigned base) {
    if constexpr (staged_inputs)
      return tile.Inputs(t0 + base, r0);
    else
      return NoWeightPanel{};
  };
  auto inputs = stage_inputs(0);
  if (prefetch && k)
    fetch_panels(0);
  for (unsigned k0 = 0; k0 < k; k0 += 32 * panels) {
#pragma unroll
    for (unsigned term = 0; term < Terms; ++term) {
#pragma unroll
      for (unsigned p = 0; p < panels && 32 * p < k - k0; ++p) {
        const unsigned at = k0 + 32 * p;
        if constexpr (!lane_weights)
          if (term == 0) {
            if constexpr (!prefetch)
              fetch.template operator()<true>(next_w[p], at, 0);
            commit.template operator()<true>(w[p], next_w[p]);
          }
        if constexpr (!prefetch)
          fetch.template operator()<false>(next_a[p], at, term);
        commit.template operator()<false>(a[p], next_a[p]);
      }
      __syncthreads();
      if constexpr (prefetch) {
        const unsigned next = k0 + 32 * panels;
        if (next < k)
          fetch_panels(next);
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll 1
      for (unsigned p = 0; p < panels; ++p) {
        const unsigned at = k0 + 32 * p;
        if (p && at >= k)
          break;
        RowHalves own;
        if constexpr (lane_weights) {
          own = __builtin_bit_cast(RowHalves, next_lane_w.Decode());
          next_lane_w = fetch_lane_weight(min(at + 32, k - 32));
          __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int k16 = 0; k16 < 32; k16 += 16) {
          HalfFragment weights[nr];
          if constexpr (lane_weights) {
            const auto here = own[k16 / 16];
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
              weights[r] = fragment(w[p][row], row, k16 / 8);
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
      SyncLds();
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
      decltype(inputs) next{};
      if (base + stage < Tokens)
        next = stage_inputs(base + stage);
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
      if constexpr (staged_inputs)
        tile.Finish(t0 + base, r0, result, inputs);
      else
        tile.Finish(t0 + base, r0, result);
      inputs = next;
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
  auto raster = TileRaster::For(rows, tokens, Rows * weight_row_bytes,
                                Tokens * Terms * activation_row_bytes);
  // Staged inputs are each token's row, sliced by row tile: one group of
  // all row tiles reads every row whole while it is open (32 row tiles,
  // K 256, 8192 tokens: group 28 2320 us, 32 1673 us; token tiles first
  // 11822 us).
  if constexpr (StagedInputs<Map>)
    raster.group_rows = rows;
  TiledGemm<BF16, Rows, Tokens, RowWaves, TokenWaves, Terms>
      <<<dim3(rows * tokens, 1, batches), 32 * RowWaves * TokenWaves, 0,
         stream>>>(map, k, raster);
}

template<class T>
struct LinearOutput {
  T* y;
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
        y[size_t(token) * ldy + col] = T(acc[i]);
    }
  }
};

template<bool BF16, class W, class X, class Output = LinearOutput<float>>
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
