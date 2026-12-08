#pragma once

#include <hip/hip_fp16.h>

#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::w8a8 {

// Tiled activations carry F32 scales. A row of serialized Q8_0 weights
// carries an F16 scale per K32.
enum class Layout { kInline, kInlineWithSum, kWeight, kReciprocalScale };

template<Layout Format, typename Input>
__global__ void QuantizeTiles(const Input* x, void* out, std::size_t tokens,
                              std::size_t blocks) {
  const auto group = (std::size_t{blockIdx.x} * blockDim.x + threadIdx.x) / 8;
  const auto token = group / blocks;
  const bool live = token < tokens;
  if (token >= (Format == Layout::kWeight ? tokens : ((tokens + 15) / 16) * 16))
    return;
  const auto block = group % blocks;
  const unsigned lane = threadIdx.x % 8;
  float values[4];
  float peak = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    values[i] = live ? static_cast<float>(x[group * 32 + lane * 4 + i]) : 0.0F;
    peak = fmaxf(peak, fabsf(values[i]));
  }
#pragma unroll
  for (int off = 4; off; off >>= 1)
    peak = fmaxf(peak, XorLane(peak, off));
  const StrictQ8<Format == Layout::kReciprocalScale> quant(peak);
  unsigned word = 0;
  int sum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int code = quant.Code(values[i]);
    word |= unsigned(static_cast<std::uint8_t>(code)) << (8 * i);
    if constexpr (Format == Layout::kInlineWithSum)
      sum += code;
  }
  if constexpr (Format == Layout::kWeight) {
    auto* weight = static_cast<std::uint8_t*>(out) + group * 34;
    __builtin_memcpy(weight + 2 + lane * 4, &word, sizeof(word));
    if (lane == 0)
      *reinterpret_cast<__half*>(weight) = __float2half_rn(quant.scale);
  } else {
    const auto tile = (token / 16) * blocks + block;
    auto* base = static_cast<std::uint8_t*>(out) + tile * kQ8ActTileBytes;
    const auto slot = (lane / 4) * 256 + (token % 16) * 16 + (lane % 4) * 4;
    *reinterpret_cast<unsigned*>(base + slot) = word;
    if constexpr (Format == Layout::kInlineWithSum) {
      for (int off = 4; off; off >>= 1)
        sum += XorLane(sum, off);
      if (lane == 0)
        Q8ActSumSidecar(out, tokens, blocks * 32)[tile * 16 + token % 16] =
            quant.scale * sum;
    }
    if (lane == 0)
      reinterpret_cast<float*>(base + kQ8ActScaleOffset)[token % 16] =
          quant.scale;
  }
}

template<Layout Format, typename Input>
void QuantizeTiled(const Input* x, void* out, std::size_t tokens, std::size_t k,
                   hipStream_t stream) {
  if (!tokens || !k)
    return;
  const auto rows =
      Format == Layout::kWeight ? tokens : ((tokens + 15) / 16) * 16;
  const auto groups = rows * (k / 32);
  QuantizeTiles<Format>
      <<<(groups + 31) / 32, 256, 0, stream>>>(x, out, tokens, k / 32);
}
}  // namespace gufo::hip::w8a8
