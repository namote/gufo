#pragma once

#include <hip/hip_fp16.h>

#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::w8a8 {

// Tiled activations carry F32 scales. A row of serialized Q8_0 weights
// carries an F16 scale per K32. Split activations use nearest-even codes.
enum class Layout {
  kInline,
  kInlineWithSum,
  kSplit,
  kWeight,
  kReciprocalScale
};

template<Layout Format, typename Input>
__global__ void QuantizeTiles(const Input* x, void* out, float* scales,
                              std::size_t tokens, std::size_t blocks) {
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
  // Some packed projections take both the codes and the stored F32
  // scale from a single reciprocal; the other layouts store peak / 127.
  float scale = __fdiv_rn(peak, 127.0F);
  float inv = 0;
  if constexpr (Format == Layout::kReciprocalScale) {
    inv = peak ? __fdiv_rn(127.0F, peak) : 0.0F;
    if (isfinite(inv) && inv != 0.0F)
      scale = __fdiv_rn(1.0F, inv);
  } else if (scale) {
    inv = Format == Layout::kSplit ? 127.0F / peak : __fdiv_rn(1.0F, scale);
  }
  unsigned word = 0;
  int sum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float v = isfinite(inv) ? __fmul_rn(values[i], inv)
                                  : __fdiv_rn(values[i], peak) * 127.0F;
    const int code = Format == Layout::kSplit
                         ? __float2int_rn(v)
                         : int(fminf(127.0F, fmaxf(-127.0F, roundf(v))));
    word |= unsigned(static_cast<std::uint8_t>(code)) << (8 * i);
    if constexpr (Format == Layout::kInlineWithSum)
      sum += code;
  }
  if constexpr (Format == Layout::kWeight) {
    auto* weight = static_cast<std::uint8_t*>(out) + group * 34;
    __builtin_memcpy(weight + 2 + lane * 4, &word, sizeof(word));
    if (lane == 0)
      *reinterpret_cast<__half*>(weight) = __float2half_rn(scale);
  } else {
    const auto tile = (token / 16) * blocks + block;
    constexpr auto bytes =
        Format == Layout::kSplit ? kQ8ActScaleOffset : kQ8ActTileBytes;
    auto* base = static_cast<std::uint8_t*>(out) + tile * bytes;
    const auto slot = (lane / 4) * 256 + (token % 16) * 16 + (lane % 4) * 4;
    *reinterpret_cast<unsigned*>(base + slot) = word;
    if constexpr (Format == Layout::kInlineWithSum) {
      for (int off = 4; off; off >>= 1)
        sum += XorLane(sum, off);
      if (lane == 0)
        Q8ActSumSidecar(out, tokens, blocks * 32)[tile * 16 + token % 16] =
            scale * sum;
    }
    if (lane == 0) {
      if constexpr (Format == Layout::kSplit)
        scales[tile * 16 + token % 16] = scale;
      else
        reinterpret_cast<float*>(base + kQ8ActScaleOffset)[token % 16] = scale;
    }
  }
}

template<Layout Format, typename Input>
void QuantizeTiled(const Input* x, void* out, float* scales, std::size_t tokens,
                   std::size_t k, hipStream_t stream) {
  if (!tokens || !k)
    return;
  const auto rows =
      Format == Layout::kWeight ? tokens : ((tokens + 15) / 16) * 16;
  const auto groups = rows * (k / 32);
  QuantizeTiles<Format>
      <<<(groups + 31) / 32, 256, 0, stream>>>(x, out, scales, tokens, k / 32);
}
}  // namespace gufo::hip::w8a8
