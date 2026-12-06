#pragma once
#include "src/kernels/rocm/norm/rows.hpp"

namespace gufo::hip::norm {
// The read and store functions describe tensor layout, affine parameters and
// storage precision. A block owns the entire row, including its reduction.
template<class Read, class Store>
__global__ void AffineRowKernel(size_t width, float epsilon, bool centered,
                                Read read, Store store, float l2_floor = -1.F) {
  __shared__ float waves[8];
  const size_t row = blockIdx.x;
  float mean = 0;
  if (centered) {
    for (size_t c = threadIdx.x; c < width; c += blockDim.x)
      mean += read(row, c);
    mean = attention::BlockSum(mean, waves) / float(width);
  }
  NormalizeValues(
      width, epsilon, nullptr, waves,
      [&](size_t c) { return read(row, c) - mean; },
      [&](size_t c, float, float unit) { store(row, c, unit); }, l2_floor);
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
