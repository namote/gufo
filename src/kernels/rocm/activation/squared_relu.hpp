#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::hip::activation {

/// Clamped squared ReLU: (max(0, c * tanh(x / c)))^2 with clamp c > 0. A
/// NaN input stays NaN. Ungated MLPs (routed, shared and dense) apply it
/// between up and down.
__host__ __device__ inline float ClampedSquaredRelu(float x, float clamp) {
  const float t = clamp * tanhf(x / clamp);
  const float r = t <= 0.F ? 0.F : t;
  return r * r;
}

/// out[r][c] = ClampedSquaredRelu(in[r * input_stride + c], clamp) for
/// `rows` rows of `width`, into F32 `out` and/or F16 `half` (tight rows).
/// Throws std::invalid_argument unless clamp > 0 and input_stride >= width.
void ClampedSquaredReluRows(const float* in, float* out, __half* half,
                            std::size_t rows, std::size_t width,
                            std::size_t input_stride, float clamp,
                            hipStream_t stream);

}  // namespace gufo::hip::activation
