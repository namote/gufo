#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "src/kernels/rocm/activation/rounded.hpp"
#include "src/kernels/rocm/attention/rounded_rotary.hpp"
#include "src/kernels/rocm/attention/rounded_rows.hpp"
#include "src/kernels/rocm/embedding/lookup.hpp"
#include "src/kernels/rocm/gemm/bf16_rows.hpp"
#include "src/kernels/rocm/sampling/argmax.hpp"
#include "src/models/qwen3_asr/hip/text_ops.hpp"

namespace gufo::models::qwen3_asr::hip {
namespace g = ::gufo::hip;

bool LaunchTextQkNormRoPE(float* query, float* key, float* value,
                          const float* query_weight, const float* key_weight,
                          std::size_t batch_size, std::uint32_t num_heads,
                          std::uint32_t num_key_value_heads,
                          std::uint32_t head_dim, std::uint32_t start_position,
                          float rope_theta, float epsilon, float* key_cache,
                          float* value_cache, std::uint32_t layer_index,
                          std::uint32_t max_context, hipStream_t stream) {
  return g::attention::RoundedQkNormRotary(
      query, key, value, query_weight, key_weight, batch_size, num_heads,
      num_key_value_heads, head_dim, start_position, rope_theta, epsilon,
      key_cache, value_cache, layer_index, max_context, stream);
}

void LaunchTextRMSNorm(const float* input, const float* weight,
                       void* output_bfloat16, std::size_t batch_size,
                       std::size_t dimension, float epsilon,
                       hipStream_t stream) {
  g::activation::RoundedRms(input, weight, nullptr,
                            static_cast<hip_bfloat16*>(output_bfloat16),
                            batch_size, dimension, epsilon, stream);
}

void LaunchTextResidualAddRMSNorm(float* hidden, const float* update,
                                  const float* weight, void* output_bfloat16,
                                  std::size_t batch_size, std::size_t dimension,
                                  float epsilon, hipStream_t stream) {
  g::activation::RoundedResidualRms(hidden, update, weight,
                                    static_cast<hip_bfloat16*>(output_bfloat16),
                                    batch_size, dimension, epsilon, stream);
}

void LaunchTextSwiGLU(const float* gate, const float* up, void* output_bfloat16,
                      std::size_t count, hipStream_t stream) {
  g::activation::RoundedSwiGlu(gate, up, nullptr,
                               static_cast<hip_bfloat16*>(output_bfloat16),
                               count, stream);
}

void LaunchTextRoundBfloat16(float* values, std::size_t count,
                             hipStream_t stream) {
  g::activation::RoundInPlace(values, count, stream);
}

void LaunchTextBfloat16ToFloat(const void* input_bfloat16, float* output,
                               std::size_t count, hipStream_t stream) {
  g::activation::Widen(input_bfloat16, output, count, stream);
}

void LaunchTextEmbeddingLookup(const void* table_bfloat16,
                               const std::uint32_t* token_ids, float* output,
                               std::size_t batch_size, std::size_t hidden_size,
                               hipStream_t stream) {
  g::embedding::Lookup(table_bfloat16, core::GgmlType::kBF16, token_ids, 0,
                       output, hidden_size, batch_size, hidden_size, 1, stream);
}

void LaunchTextRowGemv(const void* weights_bfloat16, const float* input,
                       float* output, std::size_t rows, std::size_t columns,
                       hipStream_t stream) {
  g::gemm::LaunchRows(static_cast<const hip_bfloat16*>(weights_bfloat16), input,
                      output, 1, rows, columns, columns, rows, stream);
}

void LaunchTextBatchedAttention(
    const float* query, const float* key_cache, const float* value_cache,
    float* out_context, void* out_context_bfloat16, std::uint32_t layer_index,
    std::uint32_t start_position, std::size_t tokens, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_key_value_heads,
    std::uint32_t head_dim, hipStream_t stream) {
  const auto layer =
      size_t(layer_index) * num_key_value_heads * max_context * head_dim;
  g::attention::RoundProbabilityAttention(
      {query, key_cache + layer, value_cache + layer, out_context,
       static_cast<hip_bfloat16*>(out_context_bfloat16), num_heads,
       num_key_value_heads, head_dim, max_context,
       size_t(max_context) * head_dim, head_dim, start_position, 0},
      tokens, stream);
}

bool LaunchTextDecodeAttention(
    const float* query, const float* key_cache, const float* value_cache,
    float* out_context, void* out_context_bfloat16, std::uint32_t layer_index,
    std::uint32_t position, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_key_value_heads, std::uint32_t head_dim,
    hipStream_t stream) {
  if (!query || !key_cache || !value_cache || !out_context || !num_heads ||
      !num_key_value_heads || !head_dim || head_dim % 4 || head_dim > 256 ||
      num_heads % num_key_value_heads || position >= max_context ||
      position + 1 < 64)
    return false;
  LaunchTextBatchedAttention(query, key_cache, value_cache, out_context,
                             out_context_bfloat16, layer_index, position, 1,
                             max_context, num_heads, num_key_value_heads,
                             head_dim, stream);
  return true;
}

bool LaunchTextDecodeGemv(const TextDecodeGemvTensor* tensors,
                          std::uint32_t count, const void* input_bfloat16,
                          std::size_t columns, hipStream_t stream) {
  return g::gemm::ProjectBf16Groups<kTextDecodeGemvMaxTensors>(
      tensors, count, input_bfloat16, 1, columns, stream);
}

void LaunchTextArgmax(const float* logits, std::uint32_t* output_token,
                      std::size_t count, float* scratch, hipStream_t stream) {
  g::LaunchCheckedArgmax(logits, output_token, count,
                         {scratch, scratch ? TextArgmaxScratchElements() : 0},
                         stream);
}

std::size_t TextArgmaxScratchElements() {
  return 2048;  // Existing workspace capacity in floats.
}

}  // namespace gufo::models::qwen3_asr::hip

#endif
