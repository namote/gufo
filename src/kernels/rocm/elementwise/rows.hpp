#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <type_traits>

namespace gufo::hip::elementwise {

template<class T>
__global__ void ConvertKernel(const float* input, T* output, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    output[i] = static_cast<T>(input[i]);
}

template<class T>
void Convert(const float* input, T* output, std::size_t n, hipStream_t stream) {
  if (n)
    ConvertKernel<<<(n + 255) / 256, 256, 0, stream>>>(input, output, n);
}

// b supplies either a matching row or one vector repeated across streams.
template<bool Broadcast, class T>
__global__ void AddKernel(const T* a, const T* b, T* output,
                          std::size_t row_size, std::size_t width = 0) {
  const auto column = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (column >= row_size)
    return;
  const auto index = blockIdx.y * row_size + column;
  const auto j = Broadcast ? blockIdx.y * width + column % width : index;
  const T lhs = a[index], rhs = b[j];
  if constexpr (std::is_same_v<T, float>)
    output[index] = lhs + rhs;
  else
    output[index] =
        float4{lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z, lhs.w + rhs.w};
}

template<class T>
inline void BroadcastAdd(const T* embedding, T* residual, std::size_t rows,
                         std::size_t width, std::size_t streams,
                         hipStream_t stream) {
  const auto row_size = width * streams;
  if (rows && row_size)
    AddKernel<true><<<dim3((row_size + 255) / 256, rows), 256, 0, stream>>>(
        residual, embedding, residual, row_size, width);
}

inline void Add(const float* a, const float* b, float* output, std::size_t n,
                hipStream_t stream) {
  if (n)
    AddKernel<false><<<(n + 255) / 256, 256, 0, stream>>>(a, b, output, n);
}
}  // namespace gufo::hip::elementwise
