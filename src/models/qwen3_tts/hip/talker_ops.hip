#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "src/kernels/rocm/activation/rounded.hpp"
#include "src/kernels/rocm/attention/rounded_rotary.hpp"
#include "src/kernels/rocm/attention/rounded_rows.hpp"
#include "src/kernels/rocm/gemm/bf16_rows.hpp"
#include "src/models/qwen3_tts/hip/talker_ops.hpp"

namespace gufo::models::qwen3_tts::hip {
namespace g = ::gufo::hip;

void LaunchBfloat16Attention(const float* query, const float* key,
                             const float* value, float* key_cache,
                             float* value_cache, void* output_bfloat16,
                             std::size_t layer, std::size_t position,
                             std::size_t tokens, std::size_t capacity,
                             std::size_t heads, std::size_t kv_heads,
                             std::size_t head_dim, hipStream_t stream,
                             bool cache_written) {
  if (tokens == 0 || position > capacity || tokens > capacity - position ||
      kv_heads == 0 || heads == 0 || heads % kv_heads != 0 || head_dim == 0 ||
      head_dim > 256 || head_dim % 4 != 0)
    throw std::invalid_argument("unsupported Qwen3-TTS attention shape");
  const auto layer_offset = layer * kv_heads * capacity * head_dim;
  if (!cache_written) {
    g::elementwise::Transform(
        tokens * kv_heads * head_dim, stream, [=] __device__(size_t i) {
          const size_t head = i / head_dim % kv_heads,
                       t = i / (kv_heads * head_dim);
          const size_t dst = layer_offset +
                             (head * capacity + position + t) * head_dim +
                             i % head_dim;
          key_cache[dst] = key[i];
          value_cache[dst] = value[i];
        });
  }
  g::attention::RoundProbabilityAttention(
      {query, key_cache + layer_offset, value_cache + layer_offset, nullptr,
       static_cast<hip_bfloat16*>(output_bfloat16), heads, kv_heads, head_dim,
       capacity, capacity * head_dim, head_dim, position, 0},
      tokens, stream);
}

void LaunchBfloat16PerHeadRMSNorm(float* values, const float* weight,
                                  std::size_t batch_size,
                                  std::uint32_t num_heads,
                                  std::uint32_t head_dim, float epsilon,
                                  hipStream_t stream) {
  g::activation::RoundedRms(values, weight, values, nullptr,
                            batch_size * num_heads, head_dim, epsilon, stream);
}

void LaunchBfloat16RoPEAndRoundV(float* query, float* key, float* value,
                                 std::size_t batch_size,
                                 std::uint32_t num_heads,
                                 std::uint32_t num_key_value_heads,
                                 std::uint32_t head_dim,
                                 std::uint32_t start_position, float rope_theta,
                                 hipStream_t stream) {
  const size_t half = head_dim / 2,
               heads = std::max(num_heads, num_key_value_heads);
  g::elementwise::Transform(
      batch_size * heads * head_dim, stream, [=] __device__(size_t i) {
        const auto h = i / head_dim % heads, r = i / (heads * head_dim),
                   d = i % head_dim;
        if (h < num_key_value_heads) {
          const auto off = (r * num_key_value_heads + h) * head_dim + d;
          value[off] = g::activation::RoundBF(value[off]);
        }
        if (d >= half)
          return;
        const auto phase = g::attention::HeadPhase(rope_theta, head_dim, d,
                                                   start_position + r, nullptr);
        const auto rotate = [&](float* x, size_t nh) {
          if (h >= nh)
            return;
          auto* p = x + (r * nh + h) * head_dim + d;
          const float2 pair =
              g::attention::RotateRoundedPair(p[0], p[half], phase);
          p[0] = pair.x;
          p[half] = pair.y;
        };
        rotate(query, num_heads);
        rotate(key, num_key_value_heads);
      });
}

bool LaunchBfloat16QkNormRoPE(
    float* query, float* key, float* value, const float* query_weight,
    const float* key_weight, std::size_t batch_size, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    std::uint32_t start_position, float rope_theta, float epsilon,
    float* key_cache, float* value_cache, std::uint32_t layer_index,
    std::uint32_t max_context, hipStream_t stream) {
  return g::attention::RoundedQkNormRotary(
      query, key, value, query_weight, key_weight, batch_size, num_heads,
      num_key_value_heads, head_dim, start_position, rope_theta, epsilon,
      key_cache, value_cache, layer_index, max_context, stream);
}

void LaunchBfloat16ResidualAddRMSNorm(float* hidden, const float* update,
                                      const float* weight,
                                      void* output_bfloat16,
                                      std::size_t batch_size,
                                      std::size_t dimension, float epsilon,
                                      hipStream_t stream) {
  g::activation::RoundedResidualRms(hidden, update, weight,
                                    static_cast<hip_bfloat16*>(output_bfloat16),
                                    batch_size, dimension, epsilon, stream);
}

void LaunchRoundBfloat16InPlace(float* values, std::size_t count,
                                hipStream_t stream) {
  g::activation::RoundInPlace(values, count, stream);
}

void LaunchBfloat16ToFloat(const void* input_bfloat16, float* output,
                           std::size_t count, hipStream_t stream) {
  g::activation::Widen(input_bfloat16, output, count, stream);
}

void LaunchBfloat16ResidualAdd(const float* residual, const float* update,
                               float* output, std::size_t count,
                               hipStream_t stream) {
  g::elementwise::Transform(count, stream, [=] __device__(size_t i) {
    output[i] = g::activation::RoundBF(g::activation::RoundBF(residual[i]) +
                                       g::activation::RoundBF(update[i]));
  });
}

void LaunchBfloat16SwiGlu(const float* gate, const float* up, float* output,
                          void* output_bfloat16, std::size_t count,
                          hipStream_t stream) {
  g::activation::RoundedSwiGlu(gate, up, output,
                               static_cast<hip_bfloat16*>(output_bfloat16),
                               count, stream);
}

void LaunchBfloat16BiasSilu(const float* input, const void* bias_bfloat16,
                            float* output, void* output_bfloat16,
                            std::size_t rows, std::size_t columns,
                            hipStream_t stream) {
  g::activation::RoundedBias<g::activation::BiasFunction::Silu>(
      input, static_cast<const hip_bfloat16*>(bias_bfloat16), output,
      static_cast<hip_bfloat16*>(output_bfloat16), rows * columns, columns, 1,
      stream);
}

void LaunchBfloat16Bias(const float* input, const void* bias_bfloat16,
                        float* output, std::size_t rows, std::size_t columns,
                        hipStream_t stream) {
  g::activation::RoundedBias<g::activation::BiasFunction::None>(
      input, static_cast<const hip_bfloat16*>(bias_bfloat16), output, nullptr,
      rows * columns, columns, 1, stream);
}

void LaunchBatchedCodecEmbeddingSum(
    const void* const* embedding_tables_bfloat16, const std::uint32_t* codes,
    const float* text_embedding, float* output, std::size_t frames,
    std::size_t groups, std::size_t hidden_size, hipStream_t stream) {
  if (!groups)
    return;
  const auto tables =
      reinterpret_cast<const hip_bfloat16* const*>(embedding_tables_bfloat16);
  g::elementwise::Transform(
      frames * hidden_size, stream, [=] __device__(size_t i) {
        const size_t t = i / hidden_size, d = i % hidden_size;
        float sum = 0;
        for (size_t gidx = 0; gidx < groups; ++gidx)
          sum += float(
              tables[gidx][size_t(codes[t * groups + gidx]) * hidden_size + d]);
        if (text_embedding)
          sum = g::activation::RoundBF(sum) + text_embedding[d];
        output[i] = g::activation::RoundBF(sum);
      });
}

bool LaunchBfloat16Gemv(const void* weights_bfloat16,
                        const void* inputs_bfloat16, float* output,
                        std::size_t batch, std::size_t rows,
                        std::size_t columns, hipStream_t stream) {
  Bfloat16GemvGroup group{weights_bfloat16, output, rows};
  return batch <= 4 && g::gemm::ProjectBf16Groups<1>(&group, 1, inputs_bfloat16,
                                                     batch, columns, stream);
}

bool LaunchBfloat16GemvGrouped(const Bfloat16GemvGroup* groups,
                               std::size_t group_count,
                               const void* inputs_bfloat16, std::size_t batch,
                               std::size_t columns, hipStream_t stream) {
  return batch <= 4 && group_count >= 2 &&
         group_count <= kBfloat16GemvMaxGroups &&
         g::gemm::ProjectBf16Groups<kBfloat16GemvMaxGroups>(
             groups, group_count, inputs_bfloat16, batch, columns, stream);
}

}  // namespace gufo::models::qwen3_tts::hip

#endif  // defined(ENGINE_ENABLE_HIP)
