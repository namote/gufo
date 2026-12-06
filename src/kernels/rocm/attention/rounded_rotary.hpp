#pragma once
#include "src/kernels/rocm/activation/rounded.hpp"
#include "src/kernels/rocm/attention/normalize_head.hpp"
namespace gufo::hip::attention {
__device__ inline float2 RotateRoundedPair(float first, float second,
                                           RotaryPhase phase) {
  using activation::RoundBF;
  const float cosine = RoundBF(phase.cosine), sine = RoundBF(phase.sine);
  return {RoundBF(RoundBF(first * cosine) - RoundBF(second * sine)),
          RoundBF(RoundBF(second * cosine) + RoundBF(first * sine))};
}
struct RoundedPhase {
  RotaryPhase phase;
  __device__ float2 Rotate(float lo, float hi) const {
    return RotateRoundedPair(lo, hi, phase);
  }
};
__device__ inline void NormalizeAndRotateHead(float* x, const float* weight,
                                              unsigned width, float eps,
                                              unsigned position, float theta,
                                              float* waves) {
  const auto round = [](float v) { return activation::RoundBF(v); };
  NormalizeHead(
      width, width / 2, eps, waves, [&](unsigned c) { return round(x[c]); },
      [&](unsigned c) { return weight ? weight[c] : 1.F; },
      [&](unsigned i) {
        return RoundedPhase{HeadPhase(theta, width, i, position, nullptr)};
      },
      [&](unsigned c, float v) { x[c] = v; }, 0, round);
}
template<std::uint32_t Threads>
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
  __shared__ float shared_sum[Threads / 32];
  const std::uint32_t position =
      start_position + static_cast<std::uint32_t>(batch);

  // Both branches are uniform across the workgroup, so the barriers inside the
  // helper stay collective.
  if (head < num_heads) {
    const std::size_t stride = static_cast<std::size_t>(num_heads) * head_dim;
    NormalizeAndRotateHead(
        query + (batch * stride) + (static_cast<std::size_t>(head) * head_dim),
        query_weight, head_dim, epsilon, position, rope_theta, shared_sum);
  }
  if (head < num_key_value_heads) {
    const std::size_t stride =
        static_cast<std::size_t>(num_key_value_heads) * head_dim;
    const std::size_t offset =
        (batch * stride) + (static_cast<std::size_t>(head) * head_dim);
    NormalizeAndRotateHead(key + offset, key_weight, head_dim, epsilon,
                           position, rope_theta, shared_sum);
    __syncthreads();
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

inline bool RoundedQkNormRotary(float* query, float* key, float* value,
                                const float* query_weight,
                                const float* key_weight, size_t rows,
                                unsigned q_heads, unsigned kv_heads,
                                unsigned width, unsigned position, float theta,
                                float epsilon, float* key_cache,
                                float* value_cache, unsigned layer,
                                unsigned capacity, hipStream_t stream) {
  constexpr unsigned threads = 128;
  if (!rows || !q_heads || !kv_heads || !width || width % 2 ||
      width > threads ||
      (key_cache &&
       (!value_cache || position > capacity || rows > capacity - position)))
    return false;
  QkNormRoPEKernel<threads>
      <<<dim3(std::max(q_heads, kv_heads), rows), threads, 0, stream>>>(
          query, key, value, query_weight, key_weight, rows, q_heads, kv_heads,
          width, position, theta, epsilon, key_cache, value_cache, layer,
          capacity);
  return true;
}
}  // namespace gufo::hip::attention
