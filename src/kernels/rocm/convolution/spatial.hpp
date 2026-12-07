#pragma once
#include <algorithm>

#include "src/kernels/rocm/elementwise/transform.hpp"
#include "src/kernels/rocm/gemm/tiled.hpp"

namespace gufo::hip::convolution {
// Im2col reduction index is channel, kernel y, kernel x. Addressing is shared
// by the explicit row expansion and the implicit WMMA input tile.
struct Spatial {
  int height, width, channels, kernel, stride, padding, upscale, out_width;
  template<bool Planar, class T>
  __device__ T Sample(const T* input, unsigned pixel, unsigned k) const {
    const int c = k / (kernel * kernel);
    const int iy =
        int(pixel / out_width) * stride - padding + int(k / kernel) % kernel;
    const int ix = int(pixel % out_width) * stride - padding + int(k) % kernel;
    if (iy < 0 || ix < 0 || iy >= height * upscale || ix >= width * upscale)
      return T{};
    const size_t p = size_t(iy / upscale) * width + ix / upscale;
    return input[Planar ? size_t(c) * height * width + p : p * channels + c];
  }
};

struct SpatialSubsample {
  Spatial input;
  unsigned out_height;
};

constexpr SpatialSubsample Subsample3x3(int height, int width, int channels) {
  return {{height, width, channels, 3, 2, 1, 1, width / 2 + width % 2},
          static_cast<unsigned>(height / 2 + height % 2)};
}

template<class T>
__global__ void Expand(const T* x, T* y, Spatial shape, int start, int count) {
  const int k = shape.channels * shape.kernel * shape.kernel;
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size_t(count) * k)
    y[i] = shape.Sample<false>(x, start + i / k, i % k);
}

inline void ConvRows(const float* x, const float* weights, const float* bias,
                     float* output, Spatial shape, unsigned out_height,
                     unsigned output_channels, unsigned valid_height,
                     hipStream_t stream) {
  const unsigned k = shape.channels * shape.kernel * shape.kernel;
  shape.height = std::min(unsigned(shape.height), valid_height);
  elementwise::Transform(size_t(out_height) * shape.out_width * output_channels,
                         stream, [=] __device__(size_t i) {
                           const unsigned row = i / output_channels,
                                          ch = i % output_channels;
                           float sum = 0;
                           for (unsigned j = 0; j < k; ++j)
                             sum = fmaf(shape.Sample<false>(x, row, j),
                                        weights[size_t(ch) * k + j], sum);
                           output[i] = bias ? sum + bias[ch] : sum;
                         });
}
template<bool Planar>
struct SpatialTile {
  Spatial shape;
  const hip_bfloat16 *input, *weight, *bias;
  hip_bfloat16* output;
  unsigned tokens, rows, first_row;
  bool packed;
  unsigned rotate, first_k;
  static constexpr bool kContinuous = true;
  __device__ SpatialTile Get(unsigned row, unsigned token) const {
    auto tile = *this;
    tile.first_row = row;
    tile.input +=
        size_t(blockIdx.z) * shape.height * shape.width * shape.channels;
    tile.output += size_t(blockIdx.z) * tokens * rows;
    tile.first_k = rotate ? (token / rotate) * rotate : 0;
    return tile;
  }
  __device__ unsigned Reduction(unsigned k) const {
    return (first_k + k) % (shape.channels * 9);
  }
  __device__ auto Weight(unsigned r, unsigned k) const {
    k = Reduction(k);
    return weight[packed ? (size_t(k / 16) * rows + r) * 16 + k % 16
                         : size_t(r) * shape.channels * 9 + k];
  }
  __device__ auto Activation(unsigned, unsigned pixel, unsigned k) const {
    return shape.Sample<Planar>(input, pixel, Reduction(k));
  }
  __device__ void Store(gemm::Fragment acc, unsigned t, unsigned r) const {
    const unsigned ch = r + threadIdx.x % 16;
    if (ch >= rows)
      return;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const unsigned p = t + 2 * i + (threadIdx.x % 32) / 16;
      if (p < tokens) {
        hip_bfloat16 value(acc[i]);
        if (bias)
          value = hip_bfloat16(float(value) + float(bias[ch]));
        output[Planar ? size_t(ch) * tokens + p : size_t(p) * rows + ch] =
            value;
      }
    }
  }
};
template<bool Planar>
void Convolve3(const void* input, const void* weights, const void* bias,
               void* output, Spatial shape, unsigned out_height,
               unsigned out_channels, unsigned batch, bool packed,
               unsigned rotate, hipStream_t stream) {
  const unsigned pixels = out_height * shape.out_width;
  if (!pixels || !batch || !out_channels)
    return;
  SpatialTile<Planar> tile{shape,
                           static_cast<const hip_bfloat16*>(input),
                           static_cast<const hip_bfloat16*>(weights),
                           static_cast<const hip_bfloat16*>(bias),
                           static_cast<hip_bfloat16*>(output),
                           pixels,
                           out_channels,
                           0,
                           packed,
                           rotate,
                           0};
  const unsigned k = shape.channels * 9;
  gemm::LaunchTileGemm<true, 128, 32, 4, 2>(tile, k, sizeof(hip_bfloat16) * k,
                                            sizeof(hip_bfloat16) * k, stream,
                                            batch);
}
}  // namespace gufo::hip::convolution
