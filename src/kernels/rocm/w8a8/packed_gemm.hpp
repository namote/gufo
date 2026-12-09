#pragma once
#include <bit>

#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/w8a8/block_dot.hpp"
#include "src/kernels/rocm/w8a8/projection.hpp"
#include "src/kernels/rocm/w8a8/row_q8.hpp"

namespace gufo::hip::w8a8 {
struct PackedInput {
  const Q8_1Block* rows;
  std::size_t stride;
  static constexpr bool kHalfScales = false;
  __device__ int planes() const { return 1; }
  __device__ Words Codes(int, unsigned t, unsigned b, int,
                         unsigned half) const {
    Words words;
    __builtin_memcpy(&words, rows[std::size_t{t} * stride + b].qs + half * 16,
                     sizeof(words));
    return words;
  }
  __device__ float Scale(int, unsigned t, unsigned b, int, unsigned) const {
    return __half2float(__low2half(rows[std::size_t{t} * stride + b].ds));
  }
};

struct PackedWeight {
  Words codes;
  std::uint32_t scale_bits;
};

__device__ __forceinline__ PackedWeight
FetchPackedWeight(const Q8_0Block& block, unsigned half) {
  PackedWeight weight{{}, __half_as_ushort(block.d)};
  __builtin_memcpy(&weight.codes, block.qs + half * 16, sizeof(Words));
  return weight;
}

__device__ __forceinline__ int PackedDot16(Words w, Words x) {
  int dot = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    dot = __builtin_amdgcn_sudot4(true, w[i], true, x[i], dot, false);
  return dot;
}

template<unsigned Tokens>
inline constexpr unsigned kPackedTokenLanes = 32 / std::bit_ceil(Tokens);

// Two lanes own a K32 block. Each token's sum ends in its contiguous lane
// group, with the same wave butterfly order and one writer per token.
template<unsigned Tokens, unsigned Rows = 1, bool WholeStrips = false>
__device__ __forceinline__ void PackedRowDot(
    const Q8_0Block* weights, PackedInput input, unsigned first,
    unsigned active, unsigned blocks, float (&result)[Rows],
    const PackedWeight* prefetched = nullptr,
    const Q8_0Block* paired = nullptr) {
#pragma clang fp reassociate(off)
  static_assert(Tokens > 0 && Tokens <= 32);
  constexpr unsigned lanes = kPackedTokenLanes<Tokens>;
  const unsigned lane = threadIdx.x % 32, half = lane % 2;
  constexpr unsigned slots = std::bit_ceil(Tokens);
  float tile[Rows * slots];
  float* sums = Tokens == 1 ? result : tile;
#pragma unroll
  for (unsigned i = 0; i < Rows * slots; ++i)
    sums[i] = 0;
  const auto accumulate = [&](unsigned b, const PackedWeight* ahead) {
#pragma clang fp reassociate(off) contract(off)
    PackedWeight w[Rows];
    float scale[Rows];
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
      const auto* row = r == 1 && paired ? paired : weights + r * blocks;
      w[r] = ahead ? ahead[r] : FetchPackedWeight(row[b], half);
      scale[r] = __half2float(__ushort_as_half(w[r].scale_bits));
    }
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
      if (t >= active)
        break;
      const auto q = input.Codes(0, first + t, b, 0, half);
      const float dx = input.Scale(0, first + t, b, 0, 0);
#pragma unroll
      for (unsigned r = 0; r < Rows; ++r) {
        auto& sum = sums[r * slots + t];
        sum = __builtin_fmaf(scale[r] * dx, PackedDot16(w[r].codes, q), sum);
      }
    }
  };
  constexpr unsigned kStep = 16, kGroup = WholeStrips && Tokens == 1 ? 2 : 1;
  if constexpr (WholeStrips)
    __builtin_assume(prefetched == nullptr && blocks % (kStep * kGroup) == 0);
  const unsigned lane_block = lane / 2;
  // Multi-token rows of at least eight lane steps (K >= 4096) load a lane's
  // next weight half while the current one is dotted: the same block order,
  // so each token's sum equals the one-token instance. Shorter rows lose to
  // the extra live registers (4 tokens: 2048x4096 50.0 -> 43.8 us,
  // 9216x2048 88.2 -> 89.6 us).
  constexpr unsigned kPipelinedBlocks = 8 * kStep;
  bool pipelined = false;
  if constexpr (!WholeStrips && Tokens > 1 && Rows == 1) {
    pipelined = !prefetched && !paired && blocks >= kPipelinedBlocks;
    if (pipelined) {
      PackedWeight next[1]{};
      if (lane_block < blocks)
        next[0] = FetchPackedWeight(weights[lane_block], half);
      for (unsigned b = lane_block; b < blocks; b += kStep) {
        const PackedWeight current[1]{next[0]};
        if (b + kStep < blocks)
          next[0] = FetchPackedWeight(weights[b + kStep], half);
        accumulate(b, current);
      }
    }
  }
  if (!pipelined) {
    if (prefetched && lane_block < blocks)
      accumulate(lane_block, prefetched);
#pragma clang loop unroll_count(!WholeStrips && Tokens == 1 && Rows == 1 ? 2 \
                                                                         : 1)
    for (unsigned b = (prefetched ? kStep : 0) + lane_block;
         (WholeStrips ? b - lane_block : b) < blocks; b += kStep * kGroup)
#pragma unroll
      for (unsigned j = 0; j < kGroup; ++j)
        accumulate(b + j * kStep, nullptr);
  }
#pragma unroll
  for (unsigned r = 0; r < Rows; ++r) {
    auto* row = sums + r * slots;
#pragma unroll
    for (unsigned d = 16; d >= lanes; d >>= 1) {
      const unsigned middle = d / lanes;
#pragma unroll
      for (unsigned t = 0; t < middle; ++t) {
        const float low = row[t], high = row[t + middle];
        row[t] = (lane & d ? high : low) + XorLane(lane & d ? low : high, d);
      }
    }
    if (Tokens > 1 || active)
      result[r] = WaveSum<lanes>(row[0]);
  }
}

enum class PackedOutput { kPlain, kSwiGlu, kSiluQ8 };

// Every wave finishes one row. A Q8 output block gathers 32 finished rows.
template<PackedOutput Output>
struct PackedProjection {
  static constexpr unsigned kChannels =
      Output == PackedOutput::kSiluQ8 ? 32 : 8;
  const Q8_0Block *weights, *gate;
  PackedInput input;
  float* out;
  void* quantized;
  unsigned rows, padded;
  float scale;

  template<unsigned Tokens>
  __device__ void Project(unsigned row, unsigned first, unsigned count,
                          unsigned blocks, float* group = nullptr) const {
#pragma clang fp reassociate(off)
    const unsigned t = threadIdx.x % 32 / kPackedTokenLanes<Tokens>;
    constexpr bool gated = Output == PackedOutput::kSwiGlu;
    constexpr bool share = gated && Tokens > 1;
    float dots[share ? 2 : 1], gate_dot[1];
    const auto offset = std::size_t{row} * blocks;
    PackedRowDot<Tokens>(weights + offset, input, first, count, blocks, dots,
                         nullptr, share && gate ? gate + offset : nullptr);
    if constexpr (gated && !share)
      PackedRowDot<Tokens>(gate + offset, input, first, count, blocks,
                           gate_dot);
    if (threadIdx.x % kPackedTokenLanes<Tokens> || t >= count)
      return;
    float v = dots[0];
    if constexpr (gated) {
      const float g = share ? dots[1] : gate_dot[0];
      v = activation::SiluF(g, v);
    }
    if constexpr (Output == PackedOutput::kSiluQ8) {
      v = activation::SiluF(scale * v);
      group[t * 32 + row % 32] = v;
    }
    out[std::size_t{first + t} * rows + row] = v;
  }

  template<unsigned Tokens>
  __device__ void ProjectGroup(unsigned row, unsigned first, unsigned count,
                               unsigned blocks) const {
    __shared__ float group[Tokens * 32];
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    for (unsigned sub = wave; sub < 32; sub += 8)
      Project<Tokens>(row + sub, first, count, blocks, group);
    __syncthreads();
    if (wave < count)
      QuantizeQ8_1Lane(group[wave * 32 + lane], quantized,
                       std::size_t{first + wave} * padded + row + lane);
  }
};
}  // namespace gufo::hip::w8a8
