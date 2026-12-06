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

// A wave streams one Q8_0 row against several Q8_1 inputs. Four lanes
// share a K32 block; even the short rank projections use every lane.
template<unsigned Tokens>
__device__ __forceinline__ void PackedRowDot(const Q8_0Block* weights,
                                             PackedInput input, unsigned first,
                                             unsigned active, unsigned blocks,
                                             float (&sums)[Tokens]) {
  const unsigned lane = threadIdx.x % 32;
  const unsigned offset = (lane % 4) * 8;
#pragma unroll
  for (unsigned t = 0; t < Tokens; ++t)
    sums[t] = 0;
  for (unsigned b = lane / 4; b < blocks; b += 8) {
    int w[2];
    __builtin_memcpy(w, weights[b].qs + offset, sizeof(w));
    const float dw = __half2float(weights[b].d);
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
      if (t >= active)
        break;
      const auto& x = input.rows[std::size_t{first + t} * input.stride + b];
      int q[2];
      __builtin_memcpy(q, x.qs + offset, sizeof(q));
      int dot = __builtin_amdgcn_sudot4(true, w[0], true, q[0], 0, false);
      dot = __builtin_amdgcn_sudot4(true, w[1], true, q[1], dot, false);
      sums[t] += (dw * __low2float(x.ds)) * dot;
    }
  }
#pragma unroll
  for (unsigned t = 0; t < Tokens; ++t) {
    if (t >= active)
      break;
    for (int d = 16; d; d /= 2)
      sums[t] += XorLane(sums[t], d);
  }
}

enum class PackedOutput { kPlain, kSwiGlu, kSiluQ8 };

// One block finishes 32 output channels, including both the block scale and
// its codes when consumed by another Q8 projection. Adjacent lanes stream
// adjacent K32 weight blocks; up to four input tokens share each weight load.
template<PackedOutput Output, unsigned Tokens>
__global__ __launch_bounds__(256) void PackedRows(
    const Q8_0Block* weights, const Q8_0Block* gate, PackedInput input,
    float* out, void* quantized, unsigned tokens, unsigned m, unsigned blocks,
    unsigned padded, float scale) {
  const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const unsigned first = blockIdx.y * Tokens;
  __shared__ float group[Tokens][32];
  for (unsigned sub = wave; sub < 32; sub += 8) {
    const unsigned row = blockIdx.x * 32 + sub;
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
