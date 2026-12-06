#ifndef GUFO_MODELS_MINIMAX_H3_DIT_OPS_HIP_HPP_
#define GUFO_MODELS_MINIMAX_H3_DIT_OPS_HIP_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/attention/dense_rows.hpp"
#include "src/kernels/rocm/attention/normalize_head.hpp"
#include "src/kernels/rocm/elementwise/rows.hpp"
#include "src/kernels/rocm/elementwise/transform.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/norm/affine.hpp"
#include "src/kernels/rocm/norm/statistics.hpp"

namespace gufo::minimax_h3::dit_ops {

using ::gufo::hip::elementwise::Bf16ToFloat;
using ::gufo::hip::elementwise::FloatToBf16;

inline void LaunchF32ToBf16(const float* input, std::uint16_t* output,
                            std::size_t elements, hipStream_t stream) {
  ::gufo::hip::elementwise::Convert(
      input, reinterpret_cast<hip_bfloat16*>(output), elements, stream);
}

inline void LaunchBf16ToF32(const std::uint16_t* input, float* output,
                            std::size_t elements, hipStream_t stream) {
  ::gufo::hip::elementwise::Convert(
      reinterpret_cast<const hip_bfloat16*>(input), output, elements, stream);
}

inline void LaunchAddBiasF32(float* values, const float* bias,
                             std::uint32_t rows, std::uint32_t width,
                             hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      size_t(rows) * width, stream,
      [=] __device__(size_t i) { values[i] += bias[i % width]; });
}

inline void LaunchAddBiasF32ToBf16(const float* input, const float* bias,
                                   std::uint16_t* output, std::uint32_t rows,
                                   std::uint32_t width, hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      size_t(rows) * width, stream, [=] __device__(size_t i) {
        output[i] = FloatToBf16(input[i] + bias[i % width]);
      });
}

inline void LaunchFirstMismatch(const std::uint16_t* left,
                                const std::uint16_t* right,
                                std::size_t elements, unsigned long long* first,
                                hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      elements, stream, [=] __device__(size_t i) {
        if (left[i] != right[i])
          atomicMin(first, static_cast<unsigned long long>(i));
      });
}

inline void LaunchFillBf16Pattern(std::uint16_t* output, std::size_t elements,
                                  std::uint32_t seed, hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      elements, stream, [=] __device__(size_t i) {
        uint32_t x = uint32_t(i) ^ seed;
        x ^= x >> 16;
        x *= 0x7FEB352DU;
        x ^= x >> 15;
        x *= 0x846CA68BU;
        x ^= x >> 16;
        output[i] = FloatToBf16((float(x & 65535U) / 32767.5F - 1.F) * .75F);
      });
}

inline void LaunchAddSubtract(const std::uint16_t* left,
                              const std::uint16_t* right, std::uint16_t* output,
                              std::size_t elements, bool subtract,
                              hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      elements, stream, [=] __device__(size_t i) {
        const float b = Bf16ToFloat(right[i]);
        output[i] = FloatToBf16(Bf16ToFloat(left[i]) + (subtract ? -b : b));
      });
}

inline void LaunchSilu(const std::uint16_t* input, std::uint16_t* output,
                       std::size_t elements, hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      elements, stream, [=] __device__(size_t i) {
        const float g = Bf16ToFloat(input[i]);
        output[i] = FloatToBf16(::gufo::hip::activation::GatedValue(g, g));
      });
}

inline void LaunchSiluF32(const float* input, float* output,
                          std::size_t elements, hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      elements, stream, [=] __device__(size_t i) {
        output[i] = ::gufo::hip::activation::GatedValue(input[i], input[i]);
      });
}

inline void LaunchAddBiasBf16(std::uint16_t* values, const std::uint16_t* bias,
                              std::uint32_t rows, std::uint32_t width,
                              hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      size_t(rows) * width, stream, [=] __device__(size_t i) {
        values[i] =
            FloatToBf16(Bf16ToFloat(values[i]) + Bf16ToFloat(bias[i % width]));
      });
}

inline void LaunchF32Projection(const float* input, const float* weight,
                                const float* bias, float* output,
                                std::uint32_t rows, std::uint32_t input_width,
                                std::uint32_t output_width,
                                hipStream_t stream) {
  ::gufo::hip::gemm::LaunchRows(weight, input, output, rows, output_width,
                                input_width, input_width, output_width, stream,
                                [=] __device__(unsigned column, float dot) {
                                  return bias ? dot + bias[column] : dot;
                                });
}

inline void LaunchPatchProjection(const float* input, const float* weight,
                                  const float* bias, std::uint16_t* output,
                                  std::uint32_t rows, std::uint32_t input_width,
                                  std::uint32_t output_width,
                                  hipStream_t stream) {
  ::gufo::hip::gemm::LaunchRows(
      weight, input, reinterpret_cast<hip_bfloat16*>(output), rows,
      output_width, input_width, input_width, output_width, stream,
      [=] __device__(unsigned column, float dot) {
        return bias ? dot + bias[column] : dot;
      });
}

inline void LaunchFinalProjection(const std::uint16_t* input,
                                  const float* weight, const float* bias,
                                  float* output, std::uint32_t rows,
                                  std::uint32_t input_width,
                                  std::uint32_t output_width,
                                  hipStream_t stream) {
  ::gufo::hip::gemm::LaunchRows(
      weight, reinterpret_cast<const hip_bfloat16*>(input), output, rows,
      output_width, input_width, input_width, output_width, stream,
      [=] __device__(unsigned column, float dot) {
        return bias ? dot + bias[column] : dot;
      });
}

inline void LaunchBf16SiluLookup(float* lookup, hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      1U << 16, stream, [=] __device__(size_t i) {
        const float x = Bf16ToFloat(uint16_t(i));
        lookup[i] = ::gufo::hip::activation::GatedValue<true>(x, x);
      });
}

__device__ __forceinline__ std::uint16_t ApplySwiGluLookup(
    std::uint16_t gate, std::uint16_t up, const float* silu_lookup) {
  return FloatToBf16(silu_lookup[gate] * Bf16ToFloat(up));
}

inline void LaunchSwiGlu(const std::uint16_t* fused, std::uint16_t* output,
                         std::uint32_t rows, std::uint32_t width,
                         hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      size_t(rows) * width, stream, [=] __device__(size_t i) {
        const size_t base = i + (i / width) * width;
        const float g = Bf16ToFloat(fused[base]);
        output[i] = FloatToBf16(::gufo::hip::activation::GatedValue(g, g) *
                                Bf16ToFloat(fused[base + width]));
      });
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

inline void LaunchLayerNorm(const std::uint16_t* input,
                            const std::uint16_t* weight,
                            const std::uint16_t* bias, std::uint16_t* output,
                            std::uint32_t rows, std::uint32_t width,
                            float epsilon, hipStream_t stream) {
  ::gufo::hip::norm::AffineRows(
      rows, width, epsilon, true, stream,
      [=] __device__(size_t r, size_t c) {
        return Bf16ToFloat(input[r * width + c]);
      },
      [=] __device__(size_t r, size_t c, float v) {
        output[r * width + c] = FloatToBf16(
            v * Bf16ToFloat(weight[c]) + (bias ? Bf16ToFloat(bias[c]) : 0.F));
      });
}

inline void LaunchFinalAdaLn(const std::uint16_t* input,
                             const std::uint16_t* weight,
                             const std::uint16_t* modulation,
                             std::uint32_t modulation_row, float* output,
                             std::uint32_t rows, std::uint32_t width,
                             std::uint32_t slots, std::uint32_t shift_slot,
                             std::uint32_t scale_slot, float epsilon,
                             hipStream_t stream) {
  ::gufo::hip::norm::AffineRows(
      rows, width, epsilon, false, stream,
      [=] __device__(size_t r, size_t c) {
        return Bf16ToFloat(input[r * width + c]);
      },
      [=] __device__(size_t r, size_t c, float v) {
        const size_t m = size_t(modulation_row) * slots * width + c;
        const float x = v * Bf16ToFloat(weight[c]);
        output[r * width + c] = Bf16ToFloat(FloatToBf16(
            x * (1.F +
                 Bf16ToFloat(modulation[m + size_t(scale_slot) * width])) +
            Bf16ToFloat(modulation[m + size_t(shift_slot) * width])));
      });
}

inline void ApplyModulation(const uint16_t* x, const uint16_t* weight,
                            const uint16_t* modulation, const uint32_t* map,
                            const float* inverse, uint16_t* output,
                            unsigned rows, unsigned width, unsigned slots,
                            unsigned shift, unsigned scale, bool packed,
                            hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      size_t(rows) * width, stream, [=] __device__(size_t i) {
        const size_t r = i / width, c = i % width,
                     m = size_t(map[r]) * slots * width + c;
        const float unit =
            Bf16ToFloat(x[i]) * inverse[r] * Bf16ToFloat(weight[c]);
        const auto dst = packed ? (c / 16 * rows + r) * 16 + c % 16 : i;
        output[dst] = FloatToBf16(
            unit * (1.F + Bf16ToFloat(modulation[m + size_t(scale) * width])) +
            Bf16ToFloat(modulation[m + size_t(shift) * width]));
      });
}

__device__ inline uint16_t GatedResidual(uint16_t a, uint16_t b, uint16_t g) {
  return FloatToBf16(Bf16ToFloat(a) + Bf16ToFloat(b) * Bf16ToFloat(g));
}

inline void LaunchAttentionRmsInverse(const std::uint16_t* input,
                                      float* inverse, std::uint32_t rows,
                                      std::uint32_t width, float epsilon,
                                      hipStream_t stream) {
  ::gufo::hip::norm::InverseRows(rows, width, epsilon, inverse, stream,
                                 [=] __device__(size_t r, size_t c) {
                                   return Bf16ToFloat(input[r * width + c]);
                                 });
}

inline void LaunchAdaLnApplyPrepared(
    const std::uint16_t* input, const std::uint16_t* weight,
    const std::uint16_t* modulation, const std::uint32_t* row_map,
    const float* inverse, std::uint16_t* output, std::uint32_t rows,
    std::uint32_t width, std::uint32_t slots, std::uint32_t shift_slot,
    std::uint32_t scale_slot, hipStream_t stream) {
  ApplyModulation(input, weight, modulation, row_map, inverse, output, rows,
                  width, slots, shift_slot, scale_slot, false, stream);
}

inline void LaunchAdaLnSplit(const std::uint16_t* input,
                             const std::uint16_t* weight,
                             const std::uint16_t* modulation,
                             const std::uint32_t* row_map, float* inverse,
                             std::uint16_t* output, std::uint32_t rows,
                             std::uint32_t width, std::uint32_t slots,
                             std::uint32_t shift_slot, std::uint32_t scale_slot,
                             float epsilon, hipStream_t stream) {
  LaunchAttentionRmsInverse(input, inverse, rows, width, epsilon, stream);
  LaunchAdaLnApplyPrepared(input, weight, modulation, row_map, inverse, output,
                           rows, width, slots, shift_slot, scale_slot, stream);
}

// Residual and output may be identical: each element is read before its
// sole writer updates it. Do not promise non-aliasing for these pointers.
inline void LaunchGateRmsInverse(const std::uint16_t* residual,
                                 const std::uint16_t* branch,
                                 const std::uint16_t* modulation,
                                 const std::uint32_t* row_map,
                                 std::uint16_t* output, float* inverse,
                                 std::uint32_t rows, std::uint32_t width,
                                 std::uint32_t slots, std::uint32_t gate_slot,
                                 float epsilon, hipStream_t stream) {
  ::gufo::hip::norm::InverseRows(
      rows, width, epsilon, inverse, stream,
      [=] __device__(size_t r, size_t c) {
        const size_t i = r * width + c;
        const auto x = GatedResidual(
            residual[i], branch[i],
            modulation[(size_t(row_map[r]) * slots + gate_slot) * width + c]);
        output[i] = x;
        return Bf16ToFloat(x);
      });
}

inline void LaunchGate(const std::uint16_t* residual,
                       const std::uint16_t* branch,
                       const std::uint16_t* modulation,
                       const std::uint32_t* row_map, std::uint16_t* output,
                       std::uint32_t rows, std::uint32_t width,
                       std::uint32_t slots, std::uint32_t gate_slot,
                       hipStream_t stream) {
  ::gufo::hip::elementwise::Transform(
      size_t(rows) * width, stream, [=] __device__(size_t i) {
        const auto r = i / width, c = i % width;
        output[i] = GatedResidual(
            residual[i], branch[i],
            modulation[(size_t(row_map[r]) * slots + gate_slot) * width + c]);
      });
}

inline void LaunchGroupedQkvNormRope(
    const std::uint16_t* qkv, const std::uint16_t* query_weight,
    const std::uint16_t* key_weight, const std::uint16_t* rope_cos,
    const std::uint16_t* rope_sin, std::uint16_t* query, std::uint16_t* key,
    std::uint16_t* value, std::uint32_t sequence, std::uint32_t heads,
    std::uint32_t head_dimension, std::uint32_t rope_half, float epsilon,
    hipStream_t stream, bool head_major = false) {
  using B = hip_bfloat16;
  ::gufo::hip::attention::NormalizeQkvHeads<B>(
      {reinterpret_cast<const B*>(qkv), nullptr,
       reinterpret_cast<const B*>(query_weight),
       reinterpret_cast<const B*>(key_weight),
       reinterpret_cast<const B*>(rope_cos),
       reinterpret_cast<const B*>(rope_sin), reinterpret_cast<B*>(query),
       reinterpret_cast<B*>(key), reinterpret_cast<B*>(value), sequence, heads,
       head_dimension, rope_half, epsilon, head_major},
      stream);
}

inline void LaunchFullAttention(const std::uint16_t* query,
                                const std::uint16_t* key,
                                const std::uint16_t* value,
                                std::uint16_t* output, std::uint32_t sequence,
                                std::uint32_t heads,
                                std::uint32_t head_dimension, float scale,
                                hipStream_t stream) {
  using namespace ::gufo::hip::attention;
  const unsigned stride = heads * head_dimension;
  DenseRows<hip_bfloat16> map{reinterpret_cast<const hip_bfloat16*>(query),
                              reinterpret_cast<const hip_bfloat16*>(key),
                              reinterpret_cast<const hip_bfloat16*>(value),
                              reinterpret_cast<hip_bfloat16*>(output),
                              sequence,
                              head_dimension,
                              1,
                              stride,
                              stride,
                              stride,
                              1,
                              head_dimension,
                              stride,
                              scale};
  if (head_dimension == 128)
    LaunchPerQuery<128>(map, sequence, heads, 1, stream);
  else
    LaunchPerQuery<0>(map, sequence, heads, 1, stream, head_dimension);
}

}  // namespace gufo::minimax_h3::dit_ops

#endif  // GUFO_MODELS_MINIMAX_H3_DIT_OPS_HIP_HPP_
