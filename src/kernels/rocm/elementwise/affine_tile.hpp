#pragma once
#include "src/kernels/rocm/elementwise/transform.hpp"

namespace gufo::hip::elementwise {
// Convert a channel-major volume to a row-major cuboid and denormalize each
// channel.
inline void AffineTile(const float* source, const float* weight,
                       const float* bias, float* output, size_t frames,
                       size_t height, size_t width, size_t channels, size_t t0,
                       size_t y0, size_t x0, size_t nt, size_t ny, size_t nx,
                       hipStream_t stream) {
  Transform(nt * ny * nx * channels, stream, [=] __device__(size_t i) {
    const size_t c = i % channels, pixel = i / channels, x = pixel % nx,
                 y = pixel / nx % ny, t = pixel / (nx * ny);
    const size_t src =
        (((c * frames + t0 + t) * height + y0 + y) * width + x0 + x);
    output[i] = fmaf(source[src], weight[c], bias[c]);
  });
}
}  // namespace gufo::hip::elementwise
