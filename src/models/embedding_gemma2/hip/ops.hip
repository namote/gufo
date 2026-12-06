#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/kernels/rocm/activation/functions.hpp"
#include "src/kernels/rocm/attention/dense_rows.hpp"
#include "src/kernels/rocm/attention/normalized_qkv.hpp"
#include "src/kernels/rocm/elementwise/rows.hpp"
#include "src/kernels/rocm/elementwise/transform.hpp"
#include "src/kernels/rocm/elementwise/transpose.hpp"
#include "src/kernels/rocm/embedding/lookup.hpp"
#include "src/kernels/rocm/norm/affine.hpp"
#include "src/models/embedding_gemma2/hip/ops.hpp"

namespace gufo::models::embedding_gemma2::hip {
namespace {
namespace device = ::gufo::hip;
using BF = hip_bfloat16;
const BF* B(const void* p) {
  return static_cast<const BF*>(p);
}
BF* B(void* p) {
  return static_cast<BF*>(p);
}

struct SegmentMap : device::attention::DenseRows<BF> {
  using Base = device::attention::DenseRows<BF>;
  const uint32_t *begin, *end;
  unsigned window;
  struct Row : Base::Row {
    static constexpr bool kRoundProbSum = true;
    int first, last;
    __device__ int Begin() const { return first; }
    __device__ int End() const { return last; }
  };
  __device__ Row operator()(unsigned token, unsigned head,
                            unsigned split) const {
    unsigned first = begin[token], last = end[token];
    if (window) {
      first = max(first, token - min(token, window));
      last = min(size_t(last), size_t(token) + window + 1);
    }
    return {Base::operator()(token, head, split), int(first), int(last)};
  }
};
void GeluProduct(const float* gate, const float* up, BF* out, size_t rows,
                 size_t width, size_t stride, hipStream_t stream) {
  device::elementwise::Transform(
      rows * width, stream, [=] __device__(size_t i) {
        const auto j = i / width * stride + i % width;
        out[i] = BF(device::activation::GeluTanh(gate[j]) * up[j]);
      });
}

}  // namespace

void LaunchEmbeddingLookup(const void* table_bf16,
                           const std::uint32_t* token_ids, float* state,
                           void* embeddings_bf16, std::size_t tokens,
                           std::size_t hidden, float scale,
                           hipStream_t stream) {
  device::embedding::Lookup(table_bf16, core::GgmlType::kBF16, token_ids, 0,
                            state, hidden, tokens, hidden, 1, stream, scale,
                            B(embeddings_bf16));
}

void LaunchRmsNormToBf16(const float* input, const void* weight_bf16,
                         void* output_bf16, std::size_t rows, std::size_t width,
                         float epsilon, hipStream_t stream) {
  const auto* w = B(weight_bf16);
  auto* out = B(output_bf16);
  device::norm::AffineRows(
      rows, width, epsilon, false, stream,
      [=] __device__(size_t r, size_t c) { return input[r * width + c]; },
      [=] __device__(size_t r, size_t c, float unit) {
        out[r * width + c] = BF(unit * float(w[c]));
      });
}

void LaunchRmsNormResidual(const float* update, const void* weight_bf16,
                           float* state, std::size_t rows, std::size_t width,
                           float epsilon, hipStream_t stream) {
  LaunchPleResidual(update, weight_bf16, nullptr, state, rows, width, epsilon,
                    stream);
}

void LaunchScaledRmsNorm(float* values, const void* weight_bf16,
                         std::size_t rows, std::size_t width, float scale,
                         float epsilon, hipStream_t stream) {
  const auto* w = B(weight_bf16);
  device::norm::AffineRows(
      rows, width, epsilon, false, stream,
      [=] __device__(size_t r, size_t c) {
        return values[r * width + c] * scale;
      },
      [=] __device__(size_t r, size_t c, float unit) {
        values[r * width + c] = unit * float(w[c]);
      });
}

void LaunchFloatToBf16(const float* input, void* output_bf16, std::size_t count,
                       hipStream_t stream) {
  device::elementwise::Convert(input, B(output_bf16), count, stream);
}

void LaunchQkvNormRope(const float* qkv, const void* query_norm_bf16,
                       const void* key_norm_bf16, void* query_bf16,
                       void* key_bf16, void* value_bf16,
                       const std::uint32_t* positions, std::size_t tokens,
                       const QkvLayout& layout, const float* rope_cos,
                       const float* rope_sin, float epsilon,
                       hipStream_t stream) {
  const auto heads = layout.num_heads, kv = layout.num_key_value_heads,
             width = layout.head_dim;
  device::attention::
      NormalizedQkv<<<dim3(tokens, heads + 2 * kv), 256, 0, stream>>>(
          qkv, B(query_norm_bf16), B(key_norm_bf16), B(query_bf16), B(key_bf16),
          B(value_bf16), heads, kv, width, width, epsilon,
          [=] __device__(size_t t, unsigned pair) {
            const auto i = size_t(positions[t]) * (width / 2) + pair;
            return device::attention::RotaryPhase{rope_sin[i], rope_cos[i]};
          });
}

void LaunchTransposeValues(const void* value_bf16, void* value_t_bf16,
                           std::size_t tokens, std::uint32_t columns,
                           hipStream_t stream) {
  const unsigned stride = ValueStride(tokens);
  device::elementwise::TransposeKernel<<<dim3((columns + 31) / 32, stride / 32),
                                         dim3(32, 8), 0, stream>>>(
      static_cast<const uint16_t*>(value_bf16),
      static_cast<uint16_t*>(value_t_bf16), tokens, columns, stride);
}

bool LaunchAttention(const void* query_bf16, const void* key_bf16,
                     const void* value_t_bf16, void* context_bf16,
                     const std::uint32_t* sequence_begin,
                     const std::uint32_t* sequence_end, std::size_t tokens,
                     const QkvLayout& layout, std::uint32_t window,
                     hipStream_t stream) {
  const auto heads = layout.num_heads, kv = layout.num_key_value_heads,
             width = layout.head_dim;
  if (!kv || heads % kv || !tokens)
    return false;
  const unsigned stride = ValueStride(tokens);
  SegmentMap map{{B(query_bf16), B(key_bf16), B(value_t_bf16), B(context_bf16),
                  unsigned(tokens), width, heads / kv, heads * width,
                  kv * width, 1, stride, width * stride, heads * width, 1.F},
                 sequence_begin,
                 sequence_end,
                 window};
  if (width == 256)
    device::attention::LaunchWmmaRows<256, true>(map, tokens, heads, stream);
  else if (width == 512)
    device::attention::LaunchWmmaRows<512, true>(map, tokens, heads, stream);
  else
    return false;
  return true;
}

void LaunchGeglu(const float* gate_up, void* output_bf16, std::size_t rows,
                 std::size_t width, hipStream_t stream) {
  GeluProduct(gate_up, gate_up + width, B(output_bf16), rows, width, 2 * width,
              stream);
}

void LaunchPleGate(const float* gate, const float* per_layer_input,
                   void* output_bf16, std::size_t count, hipStream_t stream) {
  GeluProduct(gate, per_layer_input, B(output_bf16), 1, count, count, stream);
}

void LaunchPleResidual(const float* update, const void* weight_bf16,
                       const void* layer_scalar_bf16, float* state,
                       std::size_t rows, std::size_t width, float epsilon,
                       hipStream_t stream) {
  const auto *w = B(weight_bf16), *scale = B(layer_scalar_bf16);
  device::norm::AffineRows(
      rows, width, epsilon, false, stream,
      [=] __device__(size_t r, size_t c) { return update[r * width + c]; },
      [=] __device__(size_t r, size_t c, float unit) {
        auto& y = state[r * width + c];
        y = (y + unit * float(w[c])) * (scale ? float(*scale) : 1.F);
      });
}

void LaunchMeanPoolNormalize(const float* projected,
                             const std::uint32_t* sequence_offsets,
                             float* output, std::size_t sequences,
                             std::size_t width, hipStream_t stream) {
  device::norm::AffineRows(
      sequences, width, 0.F, false, stream,
      [=] __device__(size_t row, size_t c) {
        const unsigned begin = sequence_offsets[row],
                       end = sequence_offsets[row + 1];
        float sum = 0;
        for (unsigned t = begin; t < end; ++t)
          sum += projected[size_t(t) * width + c];
        return end > begin ? sum / float(end - begin) : 0.F;
      },
      [=] __device__(size_t row, size_t c, float unit) {
        output[row * width + c] = unit;
      },
      0.F);
}

}  // namespace gufo::models::embedding_gemma2::hip

#endif  // defined(ENGINE_ENABLE_HIP)
