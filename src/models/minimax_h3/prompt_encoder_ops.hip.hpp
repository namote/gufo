#ifndef GUFO_MODELS_MINIMAX_H3_PROMPT_ENCODER_OPS_HIP_HPP_
#define GUFO_MODELS_MINIMAX_H3_PROMPT_ENCODER_OPS_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/attention/dense_rows.hpp"
#include "src/kernels/rocm/attention/rotary_phase.hpp"
#include "src/kernels/rocm/elementwise/rows.hpp"
#include "src/kernels/rocm/embedding/gather.hpp"
#include "src/kernels/rocm/norm/affine.hpp"

namespace gufo::minimax_h3::ops {

using ::gufo::hip::elementwise::Bf16ToFloat;
using ::gufo::hip::elementwise::FloatToBf16;

inline void LaunchEmbedding(const std::uint16_t* weight,
                            const std::uint32_t* token_ids,
                            std::uint16_t* output, std::uint32_t tokens,
                            std::uint32_t vocabulary, std::uint32_t width,
                            hipStream_t stream) {
  if (tokens && width)
    ::gufo::hip::embedding::CopyIndexedRows<std::uint16_t, std::uint32_t>
        <<<tokens, 256, 0, stream>>>(weight, token_ids, output, width,
                                     vocabulary);
}

inline void LaunchRmsNorm(const std::uint16_t* input,
                          const std::uint16_t* weight, std::uint16_t* output,
                          std::uint32_t rows, std::uint32_t width,
                          float epsilon, hipStream_t stream) {
  ::gufo::hip::norm::WeightedRms(reinterpret_cast<const hip_bfloat16*>(input),
                                 reinterpret_cast<const hip_bfloat16*>(weight),
                                 reinterpret_cast<hip_bfloat16*>(output), rows,
                                 width, epsilon, stream);
}

inline void LaunchHeadRmsNorm(std::uint16_t* tensor,
                              const std::uint16_t* weight,
                              std::uint32_t sequence, std::uint32_t heads,
                              std::uint32_t head_dimension, float epsilon,
                              hipStream_t stream) {
  LaunchRmsNorm(tensor, weight, tensor, sequence * heads, head_dimension,
                epsilon, stream);
}

inline void LaunchPrepareRope(float* cosine, float* sine,
                              std::uint32_t sequence,
                              std::uint32_t head_dimension, float theta,
                              hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      size_t(sequence) * (head_dimension / 2), stream,
      [=] __device__(size_t i) {
        const unsigned half = head_dimension / 2;
        const auto phase = ::gufo::hip::attention::HeadPhase(
            theta, head_dimension, i % half, i / half, nullptr);
        cosine[i] = phase.cosine;
        sine[i] = phase.sine;
      });
}

inline void LaunchRope(std::uint16_t* query, std::uint16_t* key,
                       const float* cosine, const float* sine,
                       std::uint32_t sequence, std::uint32_t query_heads,
                       std::uint32_t key_value_heads,
                       std::uint32_t head_dimension, hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      size_t(sequence) * (query_heads + key_value_heads) * (head_dimension / 2),
      stream, [=] __device__(size_t i) {
        const unsigned half = head_dimension / 2, d = i % half,
                       h = (i / half) % (query_heads + key_value_heads);
        const size_t row = i / half / (query_heads + key_value_heads);
        auto* pair = h < query_heads
                         ? query + (row * query_heads + h) * head_dimension + d
                         : key +
                               (row * key_value_heads + h - query_heads) *
                                   head_dimension +
                               d;
        const auto pos = row * half + d;
        const auto rotated =
            ::gufo::hip::attention::RotaryPhase{sine[pos], cosine[pos]}.Rotate(
                Bf16ToFloat(pair[0]), Bf16ToFloat(pair[half]));
        pair[0] = FloatToBf16(rotated.x);
        pair[half] = FloatToBf16(rotated.y);
      });
}

inline void LaunchCausalGqa(const std::uint16_t* query,
                            const std::uint16_t* key,
                            const std::uint16_t* value, std::uint16_t* output,
                            std::uint32_t sequence, std::uint32_t query_heads,
                            std::uint32_t key_value_heads,
                            std::uint32_t head_dimension, float scale,
                            hipStream_t stream) {
  using namespace ::gufo::hip::attention;
  if (!key_value_heads)
    return;
  const auto qstride = query_heads * head_dimension,
             kstride = key_value_heads * head_dimension;
  DenseRows<hip_bfloat16> map{reinterpret_cast<const hip_bfloat16*>(query),
                              reinterpret_cast<const hip_bfloat16*>(key),
                              reinterpret_cast<const hip_bfloat16*>(value),
                              reinterpret_cast<hip_bfloat16*>(output),
                              sequence,
                              head_dimension,
                              query_heads / key_value_heads,
                              qstride,
                              kstride,
                              kstride,
                              1,
                              head_dimension,
                              qstride,
                              scale};
  map.causal = true;
  map.prescale_query = true;
  if (head_dimension == 128)
    LaunchPerQuery<128>(map, sequence, query_heads, 1, stream);
  else
    LaunchPerQuery<0>(map, sequence, query_heads, 1, stream, head_dimension);
}

inline void LaunchAdd(const std::uint16_t* left, const std::uint16_t* right,
                      std::uint16_t* output, std::size_t elements,
                      hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      elements, stream, [=] __device__(size_t i) {
        output[i] = FloatToBf16(Bf16ToFloat(left[i]) + Bf16ToFloat(right[i]));
      });
}

inline void LaunchSwiGlu(const std::uint16_t* gate, const std::uint16_t* up,
                         std::uint16_t* output, std::size_t elements,
                         hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      elements, stream, [=] __device__(size_t i) {
        const auto g = Bf16ToFloat(gate[i]);
        output[i] = FloatToBf16(::gufo::hip::activation::GatedValue(g, g) *
                                Bf16ToFloat(up[i]));
      });
}

}  // namespace gufo::minimax_h3::ops

#endif  // GUFO_MODELS_MINIMAX_H3_PROMPT_ENCODER_OPS_HIP_HPP_
