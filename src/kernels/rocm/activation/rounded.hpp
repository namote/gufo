#pragma once
#include <hip/hip_bfloat16.h>

#include "src/kernels/rocm/activation/functions.hpp"
#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/elementwise/rows.hpp"
#include "src/kernels/rocm/norm/affine.hpp"

namespace gufo::hip::activation {
__device__ inline float RoundBF(float x) {
  return float(hip_bfloat16(x));
}
__device__ inline void StoreBF(float v, float* wide, hip_bfloat16* narrow,
                               size_t i) {
  const hip_bfloat16 x(v);
  if (wide)
    wide[i] = float(x);
  if (narrow)
    narrow[i] = x;
}
template<bool FastExp = false>
__device__ inline float RoundedSwiGluValue(float gate, float up) {
  const float g = RoundBF(gate);
  return RoundBF(GatedValue<FastExp>(g, g)) * RoundBF(up);
}
inline void RoundedSwiGlu(const float* gate, const float* up, float* wide,
                          hip_bfloat16* narrow, size_t n, hipStream_t stream) {
  elementwise::Transform(n, stream, [=] __device__(size_t i) {
    StoreBF(RoundedSwiGluValue(gate[i], up[i]), wide, narrow, i);
  });
}
enum class BiasFunction { None, Gelu, Silu };
template<BiasFunction F, bool RoundInput = false, class Input>
void RoundedBias(const Input* x, const hip_bfloat16* bias, float* wide,
                 hip_bfloat16* narrow, size_t n, size_t channels,
                 size_t spatial, hipStream_t stream) {
  elementwise::Transform(n, stream, [=] __device__(size_t i) {
    const float value = RoundInput ? RoundBF(float(x[i])) : float(x[i]);
    float v = RoundBF(value + float(bias[i / spatial % channels]));
    if constexpr (F == BiasFunction::Gelu)
      v = GeluErf(v);
    if constexpr (F == BiasFunction::Silu)
      v = GatedValue(v, v);
    StoreBF(v, wide, narrow, i);
  });
}
inline void RoundedRms(const float* x, const float* weight, float* wide,
                       hip_bfloat16* narrow, size_t rows, size_t width,
                       float eps, hipStream_t stream) {
  norm::AffineRows(
      rows, width, eps, false, stream,
      [=] __device__(size_t r, size_t c) { return RoundBF(x[r * width + c]); },
      [=] __device__(size_t r, size_t c, float unit) {
        StoreBF(RoundBF(unit) * (weight ? weight[c] : 1.F), wide, narrow,
                r * width + c);
      });
}
inline void RoundedResidualRms(float* hidden, const float* update,
                               const float* weight, hip_bfloat16* out,
                               size_t rows, size_t width, float eps,
                               hipStream_t stream) {
  const auto read = [=] __device__(size_t r, size_t d) {
    const auto i = r * width + d;
    const float v = RoundBF(hidden[i]);
    return update ? RoundBF(v + RoundBF(update[i])) : v;
  };
  norm::AffineRows(rows, width, eps, false, stream, read,
                   [=] __device__(size_t r, size_t d, float unit) {
                     hidden[r * width + d] = read(r, d);
                     out[r * width + d] = hip_bfloat16(
                         RoundBF(unit) * (weight ? weight[d] : 1.F));
                   });
}
inline void RoundInPlace(float* values, size_t count, hipStream_t stream) {
  elementwise::Transform(count, stream, [=] __device__(size_t i) {
    values[i] = RoundBF(values[i]);
  });
}
inline void Widen(const void* input, float* out, size_t count,
                  hipStream_t stream) {
  elementwise::Convert(static_cast<const hip_bfloat16*>(input), out, count,
                       stream);
}
}  // namespace gufo::hip::activation
