#ifndef GUFO_KERNELS_ROCM_TEXT_BF16_TEXT_BF16_HPP_
#define GUFO_KERNELS_ROCM_TEXT_BF16_TEXT_BF16_HPP_

// Qwen3 BF16 text-decoder kernels shared by the Qwen3-ASR text decoder and
// the Qwen3-TTS talker. Device code only; include from one HIP source per
// model. Every kernel keeps the official model's BF16 rounding points.
//
// The definitions have internal linkage, so each including translation unit
// compiles and registers its own copy with its own flags, exactly as when
// each model kept a private copy.
//
// A model passes a policy type with these members:
//   static constexpr bool kOptionalOperands;  // null weight reads as 1 and a
//                                             // null update adds nothing
//   static constexpr bool kWeightFirst;       // statement order of a norm's
//                                             // weight read (see WeighUnit)
//   static __device__ void Rotate(const float* first, const float* second,
//                                 float angle, float* first_out,
//                                 float* second_out);  // one RoPE pair
// The two models spell the same arithmetic differently (RotateBfloat16 and
// RotateBfloat16Negated, the weight read before or after the normalized
// value). The values are the same, but the generated code is not, so each
// model keeps its own spelling and its device code stays byte-identical.

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::kernels::rocm::text_bf16 {
namespace {

// Preserve the descending shared-memory sum tree. Once only the first wave
// remains, register shuffles replace five workgroup barriers and LDS rounds.
__device__ __forceinline__ void FinishNormSum(float* sums) {
  const auto thread = threadIdx.x;
  for (unsigned int stride = blockDim.x / 2; stride >= 32; stride /= 2) {
    if (thread < stride)
      sums[thread] += sums[thread + stride];
    __syncthreads();
  }
  if (thread < 32) {
    float sum = sums[thread];
    for (int offset = 16; offset != 0; offset /= 2)
      sum += __shfl_down(sum, offset, 32);
    if (thread == 0)
      sums[0] = sum;
  }
  __syncthreads();
}

/// One RoPE pair with BF16 cosine, sine, products and sums.
__device__ __forceinline__ float2 RotateBfloat16(float first, float second,
                                                 float angle) {
  const float cosine = static_cast<float>(hip_bfloat16(cosf(angle)));
  const float sine = static_cast<float>(hip_bfloat16(sinf(angle)));
  const float first_cos = static_cast<float>(hip_bfloat16(first * cosine));
  const float second_sin = static_cast<float>(hip_bfloat16(second * sine));
  const float second_cos = static_cast<float>(hip_bfloat16(second * cosine));
  const float first_sin = static_cast<float>(hip_bfloat16(first * sine));
  return make_float2(static_cast<float>(hip_bfloat16(first_cos - second_sin)),
                     static_cast<float>(hip_bfloat16(second_cos + first_sin)));
}

/// RotateBfloat16 spelled with the negated second product rounded and added,
/// reading the pair after its cosine and sine and storing it in place.
__device__ __forceinline__ void RotateBfloat16Negated(const float* first_in,
                                                      const float* second_in,
                                                      float angle,
                                                      float* first_out,
                                                      float* second_out) {
  const float cosine = static_cast<float>(hip_bfloat16(cosf(angle)));
  const float sine = static_cast<float>(hip_bfloat16(sinf(angle)));
  const float first = *first_in;
  const float second = *second_in;
  const float first_cosine = static_cast<float>(hip_bfloat16(first * cosine));
  const float negative_second_sine =
      static_cast<float>(hip_bfloat16(-second * sine));
  const float second_cosine = static_cast<float>(hip_bfloat16(second * cosine));
  const float first_sine = static_cast<float>(hip_bfloat16(first * sine));
  *first_out =
      static_cast<float>(hip_bfloat16(first_cosine + negative_second_sine));
  *second_out = static_cast<float>(hip_bfloat16(second_cosine + first_sine));
}

/// The weighted normalized value unit * weight before its final BF16 rounding,
/// unit = bf16(load() * inverse_rms), in the policy's statement order.
template<class Policy, class Load, class Index>
__device__ __forceinline__ float WeighUnit(Load load, float inverse_rms,
                                           const float* weight, Index index) {
  if constexpr (Policy::kWeightFirst) {
    const float scale =
        !Policy::kOptionalOperands || weight != nullptr ? weight[index] : 1.0F;
    const float unit = static_cast<float>(hip_bfloat16(load() * inverse_rms));
    return unit * scale;
  } else {
    const float unit = static_cast<float>(hip_bfloat16(load() * inverse_rms));
    const float scale =
        !Policy::kOptionalOperands || weight != nullptr ? weight[index] : 1.0F;
    return unit * scale;
  }
}

/// Normalizes one attention head and rotates it without a round trip through
/// memory between the two steps. Reproduces the standalone per-head RMSNorm and
/// RoPE kernels exactly, including every intermediate BF16 rounding.
template<class Policy>
__device__ void NormalizeAndRotateHead(float* head_values, const float* weight,
                                       std::uint32_t head_dim, float epsilon,
                                       std::uint32_t position, float rope_theta,
                                       float* shared_sum, float* normalized) {
  const std::uint32_t thread = threadIdx.x;
  float sum_squared = 0.0F;
  for (std::uint32_t index = thread; index < head_dim; index += blockDim.x) {
    const float value = static_cast<float>(hip_bfloat16(head_values[index]));
    sum_squared += value * value;
  }
  shared_sum[thread] = sum_squared;
  __syncthreads();
  FinishNormSum(shared_sum);
  const float mean_squared = shared_sum[0] / static_cast<float>(head_dim);
  const float inverse_rms = rsqrtf(mean_squared + epsilon);
  for (std::uint32_t index = thread; index < head_dim; index += blockDim.x) {
    const float value = static_cast<float>(hip_bfloat16(head_values[index]));
    normalized[index] = static_cast<float>(hip_bfloat16(WeighUnit<Policy>(
        [value] { return value; }, inverse_rms, weight, index)));
  }
  __syncthreads();

  const std::uint32_t half_rotary = head_dim / 2;
  for (std::uint32_t dimension = thread; dimension < half_rotary;
       dimension += blockDim.x) {
    const float frequency =
        1.0F / powf(rope_theta, static_cast<float>(2 * dimension) /
                                    static_cast<float>(head_dim));
    const float angle = static_cast<float>(position) * frequency;
    Policy::Rotate(&normalized[dimension], &normalized[dimension + half_rotary],
                   angle, &head_values[dimension],
                   &head_values[dimension + half_rotary]);
  }
  __syncthreads();
}

/// Per-head QK RMSNorm and RoPE of `batch_size` rows, BF16-rounds V, and
/// with a cache writes the rotated K and rounded V at their positions.
/// One block per (head, row); head_dim <= Threads.
template<std::uint32_t Threads, class Policy>
__launch_bounds__(Threads) __global__
    void QkNormRoPEKernel(float* query, float* key, float* value,
                          const float* query_weight, const float* key_weight,
                          std::size_t batch_size, std::uint32_t num_heads,
                          std::uint32_t num_key_value_heads,
                          std::uint32_t head_dim, std::uint32_t start_position,
                          float rope_theta, float epsilon, float* key_cache,
                          float* value_cache, std::uint32_t layer_index,
                          std::uint32_t max_context) {
  const std::size_t batch = blockIdx.y;
  const std::uint32_t head = blockIdx.x;
  if (batch >= batch_size) {
    return;
  }
  __shared__ float shared_sum[Threads];
  __shared__ float normalized[Threads];
  const std::uint32_t position =
      start_position + static_cast<std::uint32_t>(batch);

  // Both branches are uniform across the workgroup, so the barriers inside the
  // helper stay collective.
  if (head < num_heads) {
    const std::size_t stride = static_cast<std::size_t>(num_heads) * head_dim;
    NormalizeAndRotateHead<Policy>(
        query + (batch * stride) + (static_cast<std::size_t>(head) * head_dim),
        query_weight, head_dim, epsilon, position, rope_theta, shared_sum,
        normalized);
  }
  if (head < num_key_value_heads) {
    const std::size_t stride =
        static_cast<std::size_t>(num_key_value_heads) * head_dim;
    const std::size_t offset =
        (batch * stride) + (static_cast<std::size_t>(head) * head_dim);
    NormalizeAndRotateHead<Policy>(key + offset, key_weight, head_dim, epsilon,
                                   position, rope_theta, shared_sum,
                                   normalized);
    const std::size_t cache_offset =
        ((((static_cast<std::size_t>(layer_index) * num_key_value_heads) +
           head) *
              max_context +
          position) *
         head_dim);
    for (std::uint32_t index = threadIdx.x; index < head_dim;
         index += blockDim.x) {
      const float rounded =
          static_cast<float>(hip_bfloat16(value[offset + index]));
      value[offset + index] = rounded;
      if (key_cache != nullptr) {
        key_cache[cache_offset + index] = key[offset + index];
        value_cache[cache_offset + index] = rounded;
      }
    }
  }
}

/// Fuses residual addition and RMSNorm while retaining the upstream BF16
/// boundaries at the addition, normalized value and weighted output. One
/// 256-thread block per row; `hidden` receives the sum.
template<class Policy>
__launch_bounds__(256) __global__
    void ResidualAddRMSNormKernel(float* __restrict__ hidden,
                                  const float* __restrict__ update,
                                  const float* __restrict__ weight,
                                  hip_bfloat16* __restrict__ output,
                                  std::size_t batch_size, std::size_t dimension,
                                  float epsilon) {
  const std::size_t batch = blockIdx.x;
  if (batch >= batch_size) {
    return;
  }
  const std::size_t thread = threadIdx.x;
  float* row = hidden + (batch * dimension);
  const float* update_row = Policy::kOptionalOperands && update == nullptr
                                ? nullptr
                                : update + (batch * dimension);
  hip_bfloat16* output_row = output + (batch * dimension);

  float sum_squared = 0.0F;
  for (std::size_t index = thread; index < dimension; index += blockDim.x) {
    const float left = static_cast<float>(hip_bfloat16(row[index]));
    const float sum =
        Policy::kOptionalOperands && update_row == nullptr
            ? left
            : static_cast<float>(hip_bfloat16(
                  left + static_cast<float>(hip_bfloat16(update_row[index]))));
    row[index] = sum;
    sum_squared += sum * sum;
  }

  __shared__ float shared_sum[256];
  shared_sum[thread] = sum_squared;
  __syncthreads();
  FinishNormSum(shared_sum);
  const float mean_squared = shared_sum[0] / static_cast<float>(dimension);
  const float inverse_rms = rsqrtf(mean_squared + epsilon);
  for (std::size_t index = thread; index < dimension; index += blockDim.x) {
    output_row[index] = hip_bfloat16(WeighUnit<Policy>(
        [row, index] { return row[index]; }, inverse_rms, weight, index));
  }
}

// Templated on the policy only so each model's copy keeps its own name.
template<class Policy>
__global__ void RoundBfloat16Kernel(float* values, std::size_t count) {
  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index < count) {
    values[index] = static_cast<float>(hip_bfloat16(values[index]));
  }
}

// Templated on the policy only so each model's copy keeps its own name.
template<class Policy>
__global__ void Bfloat16ToFloatKernel(const hip_bfloat16* input, float* output,
                                      std::size_t count) {
  const std::size_t index = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (index < count) {
    output[index] = static_cast<float>(input[index]);
  }
}

}  // namespace
}  // namespace gufo::kernels::rocm::text_bf16

#endif  // GUFO_KERNELS_ROCM_TEXT_BF16_TEXT_BF16_HPP_
