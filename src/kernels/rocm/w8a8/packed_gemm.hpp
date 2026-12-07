#pragma once
#include "src/kernels/rocm/activation/sigmoid.hpp"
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
  float scale;
};

__device__ __forceinline__ PackedWeight
FetchPackedWeight(const Q8_0Block& block, unsigned half) {
  PackedWeight weight;
  __builtin_memcpy(&weight.codes, block.qs + half * 16, sizeof(Words));
  weight.scale = __half2float(block.d);
  return weight;
}

__device__ __forceinline__ int PackedDot16(Words w, Words x) {
  int dot = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    dot = __builtin_amdgcn_sudot4(true, w[i], true, x[i], dot, false);
  return dot;
}

// A wave streams one Q8_0 row against several Q8_1 inputs. Two lanes
// own a K32 block and each reads a contiguous strip of sixteen codes.
template<unsigned Tokens>
__device__ __forceinline__ void PackedRowDot(
    const Q8_0Block* weights, PackedInput input, unsigned first,
    unsigned active, unsigned blocks, float (&sums)[Tokens],
    const PackedWeight* prefetched = nullptr) {
  const unsigned lane = threadIdx.x % 32;
  const unsigned half = lane % 2;
#pragma unroll
  for (unsigned t = 0; t < Tokens; ++t)
    sums[t] = 0;
  const auto accumulate = [&](unsigned b, const PackedWeight& weight) {
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
      if (t >= active)
        break;
      const auto q = input.Codes(0, first + t, b, 0, half);
      const float dx = input.Scale(0, first + t, b, 0, 0);
      sums[t] += (weight.scale * dx) * PackedDot16(weight.codes, q);
    }
  };
  unsigned b = lane / 2;
  if (prefetched) {
    if (b < blocks)
      accumulate(b, *prefetched);
    b += 16;
  }
  for (; b < blocks; b += 16)
    accumulate(b, FetchPackedWeight(weights[b], half));
#pragma unroll
  for (unsigned t = 0; t < Tokens; ++t) {
    if (t >= active)
      break;
    for (int d = 16; d; d /= 2)
      sums[t] += XorLane(sums[t], d);
  }
}

enum class PackedOutput { kPlain, kSwiGlu, kSiluQ8 };

template<PackedOutput Output>
constexpr unsigned kPackedChannels = Output == PackedOutput::kSiluQ8 ? 32 : 8;

// One wave finishes a projection row. If the output is packed, eight
// waves cooperate to produce all 32 codes and the scale of each Q8 block.
template<PackedOutput Output, unsigned Tokens>
__global__ __launch_bounds__(256) void PackedRows(
    const Q8_0Block* weights, const Q8_0Block* gate, PackedInput input,
    float* out, void* quantized, unsigned tokens, unsigned m, unsigned blocks,
    unsigned padded, float scale) {
  const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const unsigned first = blockIdx.y * Tokens;
  __shared__ float group[Tokens][32];
  constexpr unsigned channels = kPackedChannels<Output>;
  for (unsigned sub = wave; sub < channels; sub += 8) {
    const unsigned row = blockIdx.x * channels + sub;
    if (row >= m)
      break;
    float value[Tokens];
    const auto active = min(Tokens, tokens - first);
    PackedRowDot(weights + std::size_t{row} * blocks, input, first, active,
                 blocks, value);
    float gate_value[Tokens];
    if constexpr (Output == PackedOutput::kSwiGlu)
      PackedRowDot(gate + std::size_t{row} * blocks, input, first, active,
                   blocks, gate_value);
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
      if (t >= active)
        break;
      if (!lane) {
        float v = value[t];
        if constexpr (Output == PackedOutput::kSwiGlu) {
          const float g = gate_value[t];
          v *= activation::GatedValue<true>(g, g);
        } else if constexpr (Output == PackedOutput::kSiluQ8) {
          const float z = scale * v;
          v = activation::GatedValue<true>(z, z);
          group[t][sub] = v;
        }
        out[std::size_t{first + t} * m + row] = v;
      }
    }
  }
  if constexpr (Output == PackedOutput::kSiluQ8) {
    __syncthreads();
    if (wave < Tokens && first + wave < tokens) {
      const std::size_t offset =
          std::size_t{first + wave} * padded + blockIdx.x * 32 + lane;
      QuantizeQ8_1Lane(group[wave][lane], quantized, offset);
    }
  }
}
}  // namespace gufo::hip::w8a8
