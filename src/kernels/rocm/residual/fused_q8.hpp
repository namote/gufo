#pragma once
#include "src/kernels/rocm/residual/hc.hpp"
#include "src/kernels/rocm/w8a8/packed_gemm.hpp"
namespace gufo::hip::residual {
using activation::SiluF;
using attention::FusedClear;
using attention::FusedDone;
using attention::FusedWait;
using w8a8::Q8_1Block;
// Down and up share the packed Q8 row dot with standalone GEMV. Work
// counters order the combine, down and mix phases within a single launch.
static_assert(sizeof(Q8_1Block) == kPackedRankBytes);
constexpr unsigned kFusedMaxTokens =
    kFusedWaves;  // one epilogue wave per token
constexpr unsigned kFusedMoeSlots = kHcMixFusedMoeSlots;

struct HcFusedState {
  unsigned taken[5];  ///< items taken: combine rows, down tiles, mix units,
                      ///< next-weight chunks, MoE epilogue chunks
  unsigned done[3];   ///< combine rows, down tiles and MoE epilogue chunks
                      ///< finished
  unsigned exited;    ///< blocks finished
  unsigned parts[kRegisterChunks];
};

/// The next item of a phase, for the whole block.
__device__ __forceinline__ unsigned FusedTake(unsigned* counter,
                                              unsigned* item) {
  __syncthreads();  // readers of the previous item
  if (threadIdx.x == 0) {
    *item = atomicAdd(counter, 1u);
  }
  __syncthreads();
  return *item;
}

template<int kTokens>
__launch_bounds__(kThreads) __global__
    void HcMixQ8FusedKernel(HcFusedMix a, HcFusedState* st) {
  const unsigned kFusedHidden = a.hidden, kFusedRank = a.rank;
  float* down_scratch = reinterpret_cast<float*>(st + 1);
  float* dots = down_scratch + std::size_t(kFusedMaxTokens) * a.rank;
  const unsigned kFusedDim = kFusedStreams * kFusedHidden;
  const unsigned kFusedDimBlocks = kFusedDim / 32;
  const unsigned kFusedRankBlocks = kFusedRank / 32;
  const unsigned kFusedParts = kFusedHidden / kThreads;
  const unsigned kFusedUnits = kFusedHidden / 32;
  const unsigned kFusedDownTiles = kFusedRank / kFusedWaves;

  __shared__ float shared[32];
  __shared__ unsigned item;
  __shared__ unsigned last;
  extern __shared__ Q8_1Block lo_s[];
  __shared__ float gate_s[kTokens][kFusedStreams][32];
  const auto* down = static_cast<const Q8_0Block*>(a.down);
  const auto* up = static_cast<const Q8_0Block*>(a.up);
  const int lane = static_cast<int>(threadIdx.x % 32);
  const unsigned wave = threadIdx.x / 32;
  constexpr unsigned kRows = kTokens * kFusedStreams;

  // MoeEpilogueKernel, grid (t, hidden / kThreads), its k <= 16 route: the
  // block_out rows the combine reads.
  const unsigned kMoeChunks = kFusedHidden / kThreads;
  if (a.moe_out != nullptr) {
    for (unsigned e;
         (e = FusedTake(&st->taken[4], &item)) < kTokens * kMoeChunks;) {
      const std::uint32_t t = e / kMoeChunks;
      const std::uint32_t i = (e % kMoeChunks) * kThreads + threadIdx.x;
      const std::uint32_t k = a.moe_k;
      const std::uint32_t dim = kFusedHidden;
      const float* rows = a.moe_out + static_cast<std::size_t>(t) * k * dim + i;
      float acc[1];
      ::gufo::hip::moe::CombineRow(rows, a.moe_weights + size_t(t) * k, k, dim,
                                   acc);
      const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
      const float g = a.moe_gate[std::size_t(t) * a.moe_gate_stride];
      ::gufo::hip::moe::AddShared(acc, a.moe_shared + idx, SigmoidF(g));
      a.moe_block_out[idx] = acc[0];
      FusedDone(&st->done[2]);
    }
  }

  // HcCombineKernel, grid (t, s), its held-row route (hidden <= 10 x 256).
  for (unsigned u; (u = FusedTake(&st->taken[0], &item)) < kRows;) {
    if (a.moe_out != nullptr) {
      FusedWait(&st->done[2], kTokens * kMoeChunks);
    }
    CombineStream(a.res, a.block_out, a.inject, a.inject_parts, a.gamma, a.xn,
                  nullptr, a.hidden, kFusedStreams, a.eps, a.xn_q8,
                  u / kFusedStreams, u % kFusedStreams, shared);
    FusedDone(&st->done[0]);
  }

  namespace q8 = ::gufo::hip::w8a8;
  for (unsigned tile;
       (tile = FusedTake(&st->taken[1], &item)) < kFusedDownTiles;) {
    FusedWait(&st->done[0], kRows);
    const unsigned row = tile * kFusedWaves + wave;
    const q8::PackedInput input{static_cast<const Q8_1Block*>(a.xn_q8),
                                kFusedDimBlocks};
    float sums[kTokens];
    q8::PackedRowDot(down + std::size_t{row} * kFusedDimBlocks, input, 0,
                     kTokens, kFusedDimBlocks, sums);
    if (!lane)
      for (int t = 0; t < kTokens; ++t)
        down_scratch[t * kFusedRank + row] = sums[t];
    FusedDone(&st->done[1]);
  }

  // A mix unit owns 32 channels in each stream.
  bool lo_ready = false;
  bool took_unit = false;
  for (unsigned unit; (unit = FusedTake(&st->taken[2], &item)) < kFusedUnits;) {
    took_unit = true;
    const unsigned s = wave / 2, e0 = (wave % 2) * 16;
    const Q8_0Block* rows =
        up +
        (std::size_t{s} * kFusedHidden + unit * 32 + e0) * kFusedRankBlocks;
    FusedWait(&st->done[0], kRows);
    // Start the up reads while the down phase produces their activations.
    const unsigned b = unsigned(lane) / 2;
    q8::PackedWeight first[4]{};
    if (b < kFusedRankBlocks) {
#pragma unroll
      for (unsigned r = 0; r < std::size(first); ++r)
        first[r] = q8::FetchPackedWeight(rows[r * kFusedRankBlocks + b],
                                         unsigned(lane) % 2);
      asm volatile(""
                   :
                   : "v"(first[0].codes), "v"(first[0].scale),
                     "v"(first[1].codes), "v"(first[1].scale),
                     "v"(first[2].codes), "v"(first[2].scale),
                     "v"(first[3].codes), "v"(first[3].scale));
    }
    // The epilogue's operands: wave t's norm and inject weights.
    const std::uint32_t hidden = kFusedHidden;
    const std::uint32_t i = unit * 32 + lane;
    float v[kFusedStreams];
    float wv[kFusedStreams][kFusedStreams];
    if (wave < kTokens) {
      const float* x = a.xn + static_cast<std::size_t>(wave) * kFusedDim;
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        v[q] = x[static_cast<std::size_t>(q) * hidden + i];
      }
#pragma unroll
      for (std::uint32_t o = 0; o < kFusedStreams; ++o) {
#pragma unroll
        for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
          wv[o][q] = a.inject_w != nullptr
                         ? a.inject_w[o * kFusedDim +
                                      static_cast<std::size_t>(q) * hidden + i]
                         : 0.0f;
        }
      }
    }
    if (!lo_ready) {
      FusedWait(&st->done[1], kFusedDownTiles);
      // Rank alignment keeps each 32-lane group inside one row.
      for (std::uint32_t k = threadIdx.x; k < kTokens * kFusedRank;
           k += kThreads) {
        const float lo = SiluF(down_scratch[k] * a.scale);
        QuantizeQ8_1Lane(lo, lo_s, k);
        if (unit == 0) {
          a.lo[k] = lo;
          QuantizeQ8_1Lane(lo, a.lo_q8,
                           (k / kFusedRank) * a.lo_q8_cols + k % kFusedRank);
        }
      }
      __syncthreads();
      lo_ready = true;
    }
    const q8::PackedInput low{lo_s, kFusedRankBlocks};
    const auto mix_row = [&](unsigned r, const q8::PackedWeight* prefetched) {
      float sums[kTokens];
      q8::PackedRowDot(rows + r * kFusedRankBlocks, low, 0, kTokens,
                       kFusedRankBlocks, sums, prefetched);
      if (!lane)
        for (int t = 0; t < kTokens; ++t)
          gate_s[t][s][e0 + r] = sums[t];
    };
#pragma unroll
    for (unsigned r = 0; r < std::size(first); ++r)
      mix_row(r, &first[r]);
    for (unsigned r = std::size(first); r < 16; ++r)
      mix_row(r, nullptr);
    __syncthreads();
    if (wave < kTokens) {
      const std::uint32_t t = wave;
      float gv[kFusedStreams];
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        gv[q] = gate_s[t][q][lane];
      }
      float acc = 0.0f;
#pragma unroll
      for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
        acc = Materialize(acc + v[q] * SigmoidF(gv[q]));
      }
      const float out = acc / static_cast<float>(kFusedStreams);
      a.mixed[static_cast<std::size_t>(t) * hidden + i] = out;
      if (a.mixed_q8 != nullptr) {
        QuantizeQ8_1Lane(out, a.mixed_q8,
                         static_cast<std::size_t>(t) * hidden + i);
      }
      if (a.inject_w != nullptr) {
#pragma unroll
        for (std::uint32_t o = 0; o < kFusedStreams; ++o) {
          float dot = 0.0f;
#pragma unroll
          for (std::uint32_t q = 0; q < kFusedStreams; ++q) {
            dot = Materialize(dot + wv[o][q] * v[q]);
          }
          dot = WaveSum(dot);
          if (lane == 0) {
            dots[(t * kFusedStreams + o) * kFusedUnits + unit] = dot;
          }
        }
      }
    }
    if (a.inject_w == nullptr) {
      continue;
    }
    // The part's last unit totals its eight waves in order, as the
    // epilogue block's thread per logit does.
    const unsigned p = unit / kFusedWaves;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      last =
          __hip_atomic_fetch_add(&st->parts[p], 1u, __ATOMIC_ACQ_REL,
                                 __HIP_MEMORY_SCOPE_AGENT) == kFusedWaves - 1;
    }
    __syncthreads();
    if (last) {
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
      if (threadIdx.x < kRows) {
        const float* wave_dots =
            dots + threadIdx.x * kFusedUnits + p * kFusedWaves;
        // Pinned in order: the constant trip count must not reassociate.
        float total = Materialize(0.0f);
        for (std::uint32_t q = 0; q < kFusedWaves; ++q) {
          total = Materialize(total + wave_dots[q]);
        }
        a.inject_out[threadIdx.x * kFusedParts + p] = total;
      }
      if (threadIdx.x == 0) {
        FusedClear(&st->parts[p]);
      }
    }
  }

  // Blocks without a mix unit idle through the SiLU, up products and
  // epilogue, which read nothing from DRAM: once the down tiles are done
  // they warm the cache with the head of the weights the next kernel reads.
  if (!took_unit && a.next_bytes != 0) {
    FusedWait(&st->done[1], kFusedDownTiles);
    constexpr unsigned kChunk = kThreads * 16 * 4;
    const auto* next = static_cast<const uint4*>(a.next);
    unsigned acc = 0;
    for (unsigned chunk;
         (chunk = FusedTake(&st->taken[3], &item)) * kChunk < a.next_bytes;) {
      const std::size_t base = std::size_t{chunk} * (kChunk / 16);
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        const std::size_t i = base + j * kThreads + threadIdx.x;
        if (i * 16 < a.next_bytes) {
          const uint4 v = next[i];
          acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
      }
    }
    asm volatile("" : : "v"(acc));  // keeps the loads
  }
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
    for (unsigned& counter : st->taken) {
      FusedClear(&counter);
    }
    for (unsigned& counter : st->done) {
      FusedClear(&counter);
    }
    FusedClear(&st->exited);
  }
}

template<int kTokens = 1>
void LaunchHcMixQ8Fused(const HcFusedMix& mix, HcFusedState* state,
                        std::uint32_t n_tokens, hipStream_t stream) {
  if (n_tokens == kTokens) {
    // A block per down tile and mix unit, so every unit can load its
    // weights early; the first blocks take the combine rows before units.
    hipLaunchKernelGGL(
        (HcMixQ8FusedKernel<kTokens>),
        dim3(mix.rank / kFusedWaves + mix.hidden / 32), dim3(kThreads),
        kTokens * (mix.rank / 32) * sizeof(Q8_1Block), stream, mix, state);
  } else if constexpr (kTokens < static_cast<int>(kFusedMaxTokens)) {
    LaunchHcMixQ8Fused<kTokens + 1>(mix, state, n_tokens, stream);
  }
}

}  // namespace gufo::hip::residual
