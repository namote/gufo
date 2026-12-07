#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "src/kernels/rocm/elementwise/transform.hpp"

namespace gufo::hip::elementwise {

__device__ inline float Bf16ToFloat(std::uint16_t bits) {
  return float(__builtin_bit_cast(hip_bfloat16, bits));
}
__device__ inline std::uint16_t FloatToBf16(float value) {
  return __builtin_bit_cast(std::uint16_t, hip_bfloat16(value));
}

template<bool Pad = false, class Out, class In>
void Convert(const In* input, Out* output, std::size_t n, hipStream_t stream,
             std::size_t valid = 0) {
  Transform(n, stream, [=] __device__(size_t i) {
    if constexpr (Pad) {
      if (i >= valid) {
        output[i] = Out{};
        return;
      }
    }
    output[i] = static_cast<Out>(input[i]);
  });
}

// b supplies either a matching row or one vector repeated across streams.
template<bool Broadcast, bool Accumulate = false, class T>
__global__ void AddKernel(const T* a, const T* b, T* output,
                          std::size_t row_size, std::size_t width = 0) {
  const auto column = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (column >= row_size)
    return;
  const auto index = blockIdx.y * row_size + column;
  const auto j = Broadcast ? blockIdx.y * width + column % width : index;
  const T lhs = a[index], rhs = b[j];
  if constexpr (Accumulate)
    output[index] += lhs + rhs;
  else if constexpr (std::is_same_v<T, float>)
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

template<bool Accumulate = false>
inline void Add(const float* a, const float* b, float* output, std::size_t n,
                hipStream_t stream) {
  if (n)
    AddKernel<false, Accumulate>
        <<<(n + 255) / 256, 256, 0, stream>>>(a, b, output, n);
}
}  // namespace gufo::hip::elementwise
