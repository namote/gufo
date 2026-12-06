#pragma once

#include <hipblas/hipblas.h>

#include <cstddef>
#include <limits>
#include <stdexcept>

#include "src/core/hip/hip_utils.hpp"

namespace gufo::hip::gemm {
// Row-major X[t,k] W[r,k]^T, with both inputs in the specified storage type.
inline void BlasProjection(hipblasHandle_t handle, hipDataType type,
                           const void* weights, const void* input,
                           float* output, std::size_t tokens, std::size_t rows,
                           std::size_t k, hipStream_t stream) {
  if (!tokens || !rows || !k)
    return;
  constexpr auto limit = std::numeric_limits<int>::max();
  if (tokens > limit || rows > limit || k > limit)
    throw std::length_error(
        "projection dimensions exceed the hipBLAS integer interface");
  if (stream)
    HIPBLAS_CHECK(hipblasSetStream(handle, stream));
  const float alpha = 1, beta = 0;
  HIPBLAS_CHECK(hipblasGemmEx(
      handle, HIPBLAS_OP_T, HIPBLAS_OP_N, static_cast<int>(rows),
      static_cast<int>(tokens), static_cast<int>(k), &alpha, weights, type,
      static_cast<int>(k), input, type, static_cast<int>(k), &beta, output,
      HIP_R_32F, static_cast<int>(rows), HIPBLAS_COMPUTE_32F,
      HIPBLAS_GEMM_DEFAULT));
}
}  // namespace gufo::hip::gemm
