#pragma once
#include "src/kernels/rocm/norm/rows.hpp"

namespace gufo::hip::norm {
// The read and store functions describe tensor layout, affine parameters and
// storage precision. A block owns the entire row, including its reduction:
// read(c) and store(c, unit) of the calling block's row, `waves` eight
// floats of shared scratch. Centred rows subtract their mean first
// (LayerNorm); otherwise the unit row is x / RMS(x).
template<class Read, class Store>
__device__ void AffineRow(size_t width, float epsilon, bool centered,
                          float* waves, Read read, Store store,
                          float l2_floor = -1.F) {
  float mean = 0;
  if (centered) {
    for (size_t c = threadIdx.x; c < width; c += blockDim.x)
      mean += read(c);
    mean = attention::BlockSum(mean, waves) / float(width);
  }
  NormalizeValues(
      width, epsilon, nullptr, waves, [&](size_t c) { return read(c) - mean; },
      [&](size_t c, float, float unit) { store(c, unit); }, l2_floor);
}

template<class Read, class Store>
__global__ void AffineRowKernel(size_t width, float epsilon, bool centered,
                                Read read, Store store, float l2_floor = -1.F) {
  __shared__ float waves[8];
  const size_t row = blockIdx.x;
  AffineRow(
      width, epsilon, centered, waves, [&](size_t c) { return read(row, c); },
      [&](size_t c, float unit) { store(row, c, unit); }, l2_floor);
}

template<class Read, class Store>
void AffineRows(size_t rows, size_t width, float epsilon, bool centered,
                hipStream_t stream, Read read, Store store,
                float l2_floor = -1.F) {
  if (rows && width)
    AffineRowKernel<<<rows, 256, 0, stream>>>(width, epsilon, centered, read,
                                              store, l2_floor);
}
template<class T>
void AffineLayerNorm(const float* input, const float* weight, const float* bias,
                     T* output, size_t rows, size_t width, size_t stride,
                     float epsilon, hipStream_t stream) {
  AffineRows(
      rows, width, epsilon, true, stream,
      [=] __device__(size_t row, size_t col) {
        return input[row * width + col];
      },
      [=] __device__(size_t row, size_t col, float normalized) {
        output[row * stride + col] = T(normalized * weight[col] + bias[col]);
      });
}
template<class T>
void WeightedRms(const T* x, const T* weight, T* y, size_t rows, size_t width,
                 float eps, hipStream_t stream) {
  AffineRows(
      rows, width, eps, false, stream,
      [=] __device__(size_t r, size_t c) { return float(x[r * width + c]); },
      [=] __device__(size_t r, size_t c, float v) {
        y[r * width + c] = T(v * float(weight[c]));
      });
}
}  // namespace gufo::hip::norm
