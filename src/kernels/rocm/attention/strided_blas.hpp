#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <type_traits>

namespace gufo::hip::attention {
namespace blas_detail {
constexpr unsigned kThreads = 256;
template<class T>
__device__ float ScaledScore(float score, float scale) {
  if constexpr (std::is_same_v<T, hip_bfloat16>)
    return float(T(float(T(score)) * scale));
  return score * scale;
}
// Keep bounded rows in registers through normalization. Larger rows retain
// the streaming path; caching them would spill and reread private memory.
template<unsigned kValues, class T>
__global__ void Softmax(const float* scores, T* probabilities, unsigned length,
                        float scale) {
  const unsigned row = blockIdx.x;
  __shared__ float reduce[kThreads];
  float values[kValues != 0 ? kValues : 1];
  float maximum = -INFINITY;
  if constexpr (kValues != 0) {
#pragma unroll
    for (unsigned j = 0; j < kValues; ++j) {
      const unsigned i = threadIdx.x + j * kThreads;
      values[j] = i < length ? ScaledScore<T>(scores[row * length + i], scale)
                             : -INFINITY;
      maximum = fmaxf(maximum, values[j]);
    }
  } else {
    for (unsigned i = threadIdx.x; i < length; i += kThreads) {
      maximum = fmaxf(maximum, ScaledScore<T>(scores[row * length + i], scale));
    }
  }
  reduce[threadIdx.x] = maximum;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] =
          fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + stride]);
    __syncthreads();
  }
  maximum = reduce[0];
  __syncthreads();
  float sum = 0;
  if constexpr (kValues != 0) {
#pragma unroll
    for (unsigned j = 0; j < kValues; ++j) {
      if (threadIdx.x + j * kThreads < length) {
        values[j] = expf(values[j] - maximum);
        sum += values[j];
        // Limit overlapping exponential temporaries without changing their
        // order. Wider shapes otherwise spill registers on gfx1151.
        if constexpr (kValues > 16)
          __builtin_amdgcn_sched_barrier(0);
      }
    }
  } else {
    for (unsigned i = threadIdx.x; i < length; i += kThreads)
      sum += expf(ScaledScore<T>(scores[row * length + i], scale) - maximum);
  }
  reduce[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] += reduce[threadIdx.x + stride];
    __syncthreads();
  }
  const float inverse = 1.0F / reduce[0];
  if constexpr (kValues != 0) {
#pragma unroll
    for (unsigned j = 0; j < kValues; ++j) {
      const unsigned i = threadIdx.x + j * kThreads;
      if (i < length)
        probabilities[row * length + i] = T(values[j] * inverse);
    }
  } else {
    for (unsigned i = threadIdx.x; i < length; i += kThreads) {
      probabilities[row * length + i] =
          T(expf(ScaledScore<T>(scores[row * length + i], scale) - maximum) *
            inverse);
    }
  }
}

template<class T>
__global__ void AttentionRows(const float* input, T* output, unsigned begin,
                              unsigned rows, unsigned heads, unsigned width) {
  const unsigned kHidden = heads * width, kHeadDim = width;
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * kHidden)
    return;
  const unsigned token = i / kHidden;
  const unsigned head = (i % kHidden) / kHeadDim;
  const unsigned d = i % kHeadDim;
  output[(begin + token) * kHidden + head * kHeadDim + d] =
      T(input[(head * rows + token) * kHeadDim + d]);
}

}  // namespace blas_detail

// Strided head-major Q/K/V, token-major output. The materialized probability
// storage preserves the selected activation precision between the two GEMMs.
template<class T>
hipblasStatus_t StridedBlas(hipblasHandle_t blas, hipStream_t stream,
                            const T* q, const T* k, const T* v, T* out,
                            float* scores, T* prob, float* tile, unsigned count,
                            unsigned heads, unsigned width, unsigned begin,
                            unsigned rows, float scale) {
  using namespace blas_detail;
  constexpr auto type = std::is_same_v<T, __half> ? HIP_R_16F : HIP_R_16BF;
  constexpr float one = 1.F, zero = 0.F;
  const size_t stride = size_t(count) * width, elements = size_t(rows) * count;
  auto status = hipblasGemmStridedBatchedEx(
      blas, HIPBLAS_OP_T, HIPBLAS_OP_N, count, rows, width, &one, k, type,
      width, stride, q + begin * size_t(width), type, width, stride, &zero,
      scores, HIP_R_32F, count, elements, heads, HIPBLAS_COMPUTE_32F,
      HIPBLAS_GEMM_DEFAULT);
  if (status != HIPBLAS_STATUS_SUCCESS)
    return status;
  const auto softmax = [&]<unsigned Values>() {
    Softmax<Values, T>
        <<<heads * rows, kThreads, 0, stream>>>(scores, prob, count, scale);
  };
  if (count <= 4 * kThreads)
    softmax.template operator()<4>();
  else if (count <= 8 * kThreads)
    softmax.template operator()<8>();
  else if (count <= 16 * kThreads)
    softmax.template operator()<16>();
  else if (count <= 32 * kThreads)
    softmax.template operator()<32>();
  else
    softmax.template operator()<0>();
  status = hipblasGemmStridedBatchedEx(
      blas, HIPBLAS_OP_N, HIPBLAS_OP_N, width, rows, count, &one, v, type,
      width, stride, prob, type, count, elements, &zero, tile, HIP_R_32F, width,
      size_t(rows) * width, heads, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
  if (status != HIPBLAS_STATUS_SUCCESS)
    return status;
  AttentionRows<<<(size_t(rows) * heads * width + kThreads - 1) / kThreads,
                  kThreads, 0, stream>>>(tile, out, begin, rows, heads, width);
  return HIPBLAS_STATUS_SUCCESS;
}
}  // namespace gufo::hip::attention
