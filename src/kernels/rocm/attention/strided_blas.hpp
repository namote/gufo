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
                        float scale, unsigned query_count = 0,
                        unsigned query_start = 0, const int* limits = nullptr) {
  const unsigned row = blockIdx.x;
  const unsigned valid =
      limits ? unsigned(limits[query_start + row % query_count]) : length;
  __shared__ float reduce[kThreads];
  float values[kValues != 0 ? kValues : 1];
  float maximum = -INFINITY;
  if constexpr (kValues != 0) {
#pragma unroll
    for (unsigned j = 0; j < kValues; ++j) {
      const unsigned i = threadIdx.x + j * kThreads;
      values[j] = i < valid ? ScaledScore<T>(scores[row * length + i], scale)
                            : -INFINITY;
      maximum = fmaxf(maximum, values[j]);
    }
  } else {
    for (unsigned i = threadIdx.x; i < valid; i += kThreads) {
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
      if (threadIdx.x + j * kThreads < valid) {
        values[j] = expf(values[j] - maximum);
        sum += values[j];
        // Limit overlapping exponential temporaries without changing their
        // order. Wider shapes otherwise spill registers on gfx1151.
        if constexpr (kValues > 16)
          __builtin_amdgcn_sched_barrier(0);
      }
    }
  } else {
    for (unsigned i = threadIdx.x; i < valid; i += kThreads)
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
        probabilities[row * length + i] =
            i < valid ? T(values[j] * inverse) : T(0.F);
    }
  } else {
    for (unsigned i = threadIdx.x; i < length; i += kThreads) {
      probabilities[row * length + i] =
          i >= valid ? T(0.F)
                     : T(expf(ScaledScore<T>(scores[row * length + i], scale) -
                              maximum) *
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

template<class T>
void SoftmaxRows(const float* scores, T* prob, unsigned count, float scale,
                 unsigned rows, unsigned heads, unsigned begin,
                 const int* limits, hipStream_t stream) {
  using namespace blas_detail;
  const auto softmax = [&]<unsigned Values>() {
    Softmax<Values, T><<<heads * rows, blas_detail::kThreads, 0, stream>>>(
        scores, prob, count, scale, rows, begin, limits);
  };
  if (count <= 4 * blas_detail::kThreads)
    softmax.template operator()<4>();
  else if (count <= 8 * blas_detail::kThreads)
    softmax.template operator()<8>();
  else if (count <= 16 * blas_detail::kThreads)
    softmax.template operator()<16>();
  else if (count <= 32 * blas_detail::kThreads)
    softmax.template operator()<32>();
  else
    softmax.template operator()<0>();
}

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
  SoftmaxRows(scores, prob, count, scale, rows, heads, begin, nullptr, stream);
  status = hipblasGemmStridedBatchedEx(
      blas, HIPBLAS_OP_N, HIPBLAS_OP_N, width, rows, count, &one, v, type,
      width, stride, prob, type, count, elements, &zero, tile, HIP_R_32F, width,
      size_t(rows) * width, heads, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
  if (status != HIPBLAS_STATUS_SUCCESS)
    return status;
  AttentionRows<<<(size_t(rows) * heads * width + blas_detail::kThreads - 1) /
                      blas_detail::kThreads,
                  blas_detail::kThreads, 0, stream>>>(tile, out, begin, rows,
                                                      heads, width);
  return HIPBLAS_STATUS_SUCCESS;
}
}  // namespace gufo::hip::attention
