#pragma once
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

// Two lanes own a K32 block and share each Q8_1 strip across output rows.
// WholeStrips requires a complete strip group at each step and no prefetch.
template<unsigned Rows = 1, bool WholeStrips = false, unsigned Count>
__device__ __forceinline__ void PackedRowDot(
    const Q8_0Block* weights, PackedInput input, unsigned first,
    unsigned active, unsigned blocks, float (&sums)[Count],
    const PackedWeight* prefetched = nullptr) {
  static_assert(Count % Rows == 0);
  constexpr unsigned Tokens = Count / Rows;
  const unsigned lane = threadIdx.x % 32, half = lane % 2;
#pragma unroll
  for (auto& sum : sums)
    sum = 0;
  const auto accumulate = [&](unsigned b, const PackedWeight* ahead) {
    PackedWeight w[Rows];
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r)
      w[r] =
          ahead ? ahead[r] : FetchPackedWeight(weights[r * blocks + b], half);
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
      if (t >= active)
        break;
      const auto q = input.Codes(0, first + t, b, 0, half);
      const float dx = input.Scale(0, first + t, b, 0, 0);
#pragma unroll
      for (unsigned r = 0; r < Rows; ++r)
        sums[r * Tokens + t] +=
            (__half2float(__ushort_as_half(w[r].scale_bits)) * dx) *
            PackedDot16(w[r].codes, q);
    }
  };
  constexpr unsigned kStep = 16, kGroup = WholeStrips && Tokens == 1 ? 2 : 1;
  if constexpr (WholeStrips)
    __builtin_assume(prefetched == nullptr && blocks % (kStep * kGroup) == 0);
  const unsigned lane_block = lane / 2;
  if (prefetched && lane_block < blocks)
    accumulate(lane_block, prefetched);
#pragma clang loop unroll_count(!WholeStrips && Tokens == 1 && Rows == 1 ? 2 \
                                                                         : 1)
  for (unsigned b = (prefetched ? kStep : 0) + lane_block;
       (WholeStrips ? b - lane_block : b) < blocks; b += kStep * kGroup)
#pragma unroll
    for (unsigned j = 0; j < kGroup; ++j)
      accumulate(b + j * kStep, nullptr);
#pragma unroll
  for (unsigned t = 0; t < Tokens; ++t)
    if (t < active)
#pragma unroll
      for (unsigned r = 0; r < Rows; ++r)
        sums[r * Tokens + t] = WaveSum(sums[r * Tokens + t]);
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
    float value[Tokens], gate_value[Tokens];
    const auto offset = std::size_t{row} * blocks;
    PackedRowDot(weights + offset, input, first, count, blocks, value);
    if constexpr (Output == PackedOutput::kSwiGlu)
      PackedRowDot(gate + offset, input, first, count, blocks, gate_value);
    if (threadIdx.x % 32 != 0)
      return;
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
      if (t >= count)
        break;
      float v = value[t];
      if constexpr (Output == PackedOutput::kSwiGlu)
        v *= activation::GatedValue<true>(gate_value[t], gate_value[t]);
      if constexpr (Output == PackedOutput::kSiluQ8) {
        v = activation::GatedValue<true>(scale * v, scale * v);
        group[t * 32 + row % 32] = v;
      }
      out[std::size_t{first + t} * rows + row] = v;
    }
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
