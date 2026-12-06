#pragma once
#include "src/kernels/rocm/attention/softmax_in_place.hpp"

namespace gufo::hip::norm {
// Channel statistics over a time-major matrix, with optional normalized
// weights. A single block reduces one channel, then broadcasts the moments if
// requested.
enum class Moments { Mean, Weighted, Augment };
template<Moments Mode>
__global__ void ColumnMoments(const float* input, const float* weights,
                              float* output, size_t rows, size_t columns,
                              float epsilon) {
  size_t c = blockIdx.x;
  __shared__ float scratch[8];
  float mean = 0, second = 0;
  for (size_t r = threadIdx.x; r < rows; r += blockDim.x) {
    const size_t i = r * columns + c;
    const float v = input[i];
    if constexpr (Mode == Moments::Weighted) {
      mean = fmaf(weights[i], v, mean);
      second = fmaf(weights[i], v * v, second);
    } else {
      mean += v;
      if constexpr (Mode == Moments::Augment)
        second = fmaf(v, v, second);
    }
  }
  mean = attention::BlockSum(mean, scratch);
  if constexpr (Mode != Moments::Weighted)
    mean /= float(rows);
  if constexpr (Mode == Moments::Mean) {
    if (threadIdx.x == 0)
      output[c] = mean;
  } else {
    second = attention::BlockSum(second, scratch);
    if constexpr (Mode == Moments::Augment)
      second /= float(rows);
    const float sd = sqrtf(fmaxf(second - mean * mean, 0.F) + epsilon);
    if constexpr (Mode == Moments::Weighted) {
      if (threadIdx.x == 0) {
        output[c] = mean;
        output[columns + c] = sd;
      }
    } else
      for (size_t r = threadIdx.x; r < rows; r += blockDim.x) {
        float* out = output + 3 * r * columns + c;
        out[0] = input[r * columns + c];
        out[columns] = mean;
        out[2 * columns] = sd;
      }
  }
}
template<unsigned Threads>
__global__ void SoftmaxColumns(float* values, size_t rows, size_t columns) {
  const size_t c = blockIdx.x;
  __shared__ float scratch[Threads / 32];
  attention::SoftmaxInPlace(
      rows, scratch,
      [&](size_t r) -> float& { return values[r * columns + c]; },
      [](float probability) { return probability; });
}
}  // namespace gufo::hip::norm
