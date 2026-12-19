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
/// `rows` rows of `width`, into F32 `out`, F16 `half` (tight rows) and/or
/// packed Q8_1 rows `q8_rows` (ggml::PackRows' layout, as a row projection
/// reads; width % 32 == 0). Throws std::invalid_argument unless clamp > 0,
/// input_stride >= width and, with `q8_rows`, width is whole 32-value blocks.
void ClampedSquaredReluRows(const float* in, float* out, __half* half,
                            std::size_t rows, std::size_t width,
                            std::size_t input_stride, float clamp,
                            hipStream_t stream, void* q8_rows = nullptr);

}  // namespace gufo::hip::activation
