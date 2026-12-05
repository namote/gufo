#if defined(ENGINE_ENABLE_HIP)
#include "src/kernels/rocm/sampling/argmax.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace gufo::hip {
namespace {

constexpr std::size_t kArgmaxTile = 4096;

}  // namespace

__global__ void ArgmaxKernel(const float* __restrict__ logits,
                             std::uint32_t* __restrict__ out_token,
                             std::size_t vocab_size) {
  const std::size_t tid = threadIdx.x;
  const std::size_t block_size = blockDim.x;

  float max_val = -INFINITY;
  std::uint32_t max_idx = kInvalidSampleToken;

  for (std::size_t i = tid; i < vocab_size; i += block_size) {
    const float val = logits[i];
    if (isfinite(val) && val > max_val) {
      max_val = val;
      max_idx = static_cast<std::uint32_t>(i);
    }
  }

  __shared__ float s_max[256];
  __shared__ std::uint32_t s_idx[256];
  s_max[tid] = max_val;
  s_idx[tid] = max_idx;
  __syncthreads();

  for (std::size_t stride = block_size / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      if (s_max[tid + stride] > s_max[tid] ||
          (s_max[tid + stride] == s_max[tid] &&
           s_idx[tid + stride] < s_idx[tid])) {
        s_max[tid] = s_max[tid + stride];
        s_idx[tid] = s_idx[tid + stride];
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    *out_token = s_idx[0];
  }
}

void LaunchGPUArgmax(const float* logits, std::uint32_t* out_token,
                     std::size_t vocab_size, hipStream_t stream) {
  ArgmaxKernel<<<1, 256, 0, stream>>>(logits, out_token, vocab_size);
}

template<bool Partial = false, bool MapIndices = false>
__global__ void BatchedArgmaxKernel(const float* __restrict__ logits,
                                    std::uint32_t* __restrict__ out_tokens,
                                    std::size_t vocab_size,
                                    std::size_t row_stride,
                                    float* partial_values = nullptr,
                                    std::uint32_t* partial_tokens = nullptr) {
  const std::size_t row = Partial ? blockIdx.y : blockIdx.x;
  const std::size_t tid = threadIdx.x;
  const float* row_logits = logits + (row * row_stride);
  const std::size_t begin = Partial ? blockIdx.x * kArgmaxTile : 0;
  const std::size_t end = Partial && begin + kArgmaxTile < vocab_size
                              ? begin + kArgmaxTile
                              : vocab_size;

  float max_val = -INFINITY;
  std::uint32_t max_idx = kInvalidSampleToken;
  for (std::size_t index = begin + tid; index < end; index += blockDim.x) {
    const float value = row_logits[index];
    if constexpr (MapIndices) {
      const auto candidate = partial_tokens[row * vocab_size + index];
      if (isfinite(value) &&
          (value > max_val || (value == max_val && candidate < max_idx))) {
        max_val = value;
        max_idx = candidate;
      }
    } else {
      if (isfinite(value) && value > max_val) {
        max_val = value;
        max_idx = static_cast<std::uint32_t>(index);
      }
    }
  }

  __shared__ float shared_max[256];
  __shared__ std::uint32_t shared_index[256];
  shared_max[tid] = max_val;
  shared_index[tid] = max_idx;
  __syncthreads();

  for (std::size_t stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (tid < stride && (shared_max[tid + stride] > shared_max[tid] ||
                         (shared_max[tid + stride] == shared_max[tid] &&
                          shared_index[tid + stride] < shared_index[tid]))) {
      shared_max[tid] = shared_max[tid + stride];
      shared_index[tid] = shared_index[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    if constexpr (Partial) {
      const auto offset = row * gridDim.x + blockIdx.x;
      partial_values[offset] = shared_max[0];
      partial_tokens[offset] = shared_index[0];
    } else {
      out_tokens[row] = shared_index[0];
    }
  }
}

hipError_t PrepareBatchedGPUArgmax() {
  for (const void* kernel :
       {reinterpret_cast<const void*>(BatchedArgmaxKernel<true>),
        reinterpret_cast<const void*>(BatchedArgmaxKernel<false, true>),
        reinterpret_cast<const void*>(BatchedArgmaxKernel<>)}) {
    hipFuncAttributes attributes{};
    const auto status = hipFuncGetAttributes(&attributes, kernel);
    if (status != hipSuccess)
      return status;
  }
  return hipSuccess;
}

void LaunchBatchedGPUArgmax(const float* logits, std::uint32_t* out_tokens,
                            std::size_t batch_size, std::size_t vocab_size,
                            std::span<float> scratch, hipStream_t stream,
                            std::size_t row_stride) {
  if (row_stride == 0)
    row_stride = vocab_size;
  if (row_stride < vocab_size)
    throw std::invalid_argument("argmax row stride is shorter than vocabulary");
  if (batch_size == 0 || vocab_size == 0) {
    return;
  }
  const auto partials = (vocab_size - 1) / kArgmaxTile + 1;
  if (partials > 1 && batch_size <= scratch.size() / (2 * partials)) {
    // FFN output scratch is free after the head projection. Parallel vocabulary
    // tiles keep large rows from serializing their reads in one workgroup.
    auto* const indices = reinterpret_cast<std::uint32_t*>(
        scratch.data() + batch_size * partials);
    BatchedArgmaxKernel<true><<<dim3(static_cast<unsigned>(partials),
                                     static_cast<unsigned>(batch_size)),
                                256, 0, stream>>>(
        logits, out_tokens, vocab_size, row_stride, scratch.data(), indices);
    BatchedArgmaxKernel<false, true>
        <<<static_cast<unsigned>(batch_size), 256, 0, stream>>>(
            scratch.data(), out_tokens, partials, partials, nullptr, indices);
  } else {
    BatchedArgmaxKernel<>
        <<<static_cast<unsigned int>(batch_size), 256, 0, stream>>>(
            logits, out_tokens, vocab_size, row_stride);
  }
}

}  // namespace gufo::hip
#endif
