#pragma once
#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/w8a8/block_dot.hpp"
#include "src/kernels/rocm/w8a8/projection.hpp"
#include "src/kernels/rocm/w8a8/row_q8.hpp"

namespace gufo::hip::w8a8 {
struct PackedStrip {
  Words codes;
  float scale;
};

template<class Block>
__device__ __forceinline__ PackedStrip FetchPackedStrip(const Block& block,
                                                        unsigned half) {
  PackedStrip strip;
  __builtin_memcpy(&strip.codes, block.qs + half * 16, sizeof(Words));
  if constexpr (requires { block.ds; })
    strip.scale = __low2float(block.ds);
  else
    strip.scale = __half2float(block.d);
  return strip;
}

struct PackedInput {
  const Q8_1Block* rows;
  std::size_t stride;
  static constexpr bool kHalfScales = false;
  __device__ int planes() const { return 1; }
  __device__ Words Codes(int, unsigned t, unsigned b, int,
                         unsigned half) const {
    return FetchPackedStrip(rows[std::size_t{t} * stride + b], half).codes;
  }
  __device__ float Scale(int, unsigned t, unsigned b, int, unsigned) const {
    return __low2float(rows[std::size_t{t} * stride + b].ds);
  }
};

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
    const PackedStrip* prefetched = nullptr,
    const PackedStrip* cached_input = nullptr) {
  const unsigned lane = threadIdx.x % 32;
  const unsigned half = lane % 2;
#pragma unroll
  for (unsigned t = 0; t < Tokens; ++t)
    sums[t] = 0;
  const auto accumulate = [&](unsigned b, const PackedStrip& weight,
                              const PackedStrip* cached) {
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
      if (t >= active)
        break;
      const auto x =
          cached ? cached[t]
                 : FetchPackedStrip(
                       input.rows[std::size_t{first + t} * input.stride + b],
                       half);
      sums[t] += (weight.scale * x.scale) * PackedDot16(weight.codes, x.codes);
    }
  };
  unsigned b = lane / 2;
  if ((prefetched || cached_input) && b < blocks)
    accumulate(b, prefetched ? *prefetched : FetchPackedStrip(weights[b], half),
               cached_input);
#pragma clang loop unroll_count(Tokens == 1 ? 2 : 1)
  for (b += prefetched || cached_input ? 16 : 0; b < blocks; b += 16)
    accumulate(b, FetchPackedStrip(weights[b], half), nullptr);
#pragma unroll
  for (unsigned t = 0; t < Tokens; ++t) {
    if (t >= active)
      break;
    for (int d = 16; d; d /= 2)
      sums[t] += XorLane(sums[t], d);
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
    float value[Tokens], gate_value[Tokens];
    const auto offset = std::size_t{row} * blocks;
    PackedRowDot(weights + offset, input, first, count, blocks, value);
    if constexpr (Output == PackedOutput::kSwiGlu)
      PackedRowDot(gate + offset, input, first, count, blocks, gate_value);
    if (threadIdx.x % 32 != 0)
      return;
#pragma unroll
    for (unsigned t = 0; t < Tokens && t < count; ++t) {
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
