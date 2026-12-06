#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/kernels/rocm/gemm/packed_projection.hpp"
#include "src/models/minimax_h3/dense.hip.hpp"
#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/dit_ops.hip.hpp"
namespace gufo::minimax_h3::dit_ops {
namespace {
struct HiddenOutput {
  uint16_t* values;
  __device__ void Finish(unsigned t, unsigned c, const float (&p)[1]) const {
    values[size_t(t) * kDitHiddenSize + c] = FloatToBf16(p[0]);
  }
};
struct GatedOutput {
  uint16_t* values;
  const float* silu;
  unsigned rows;
  __device__ void Finish(unsigned t, unsigned c, const float (&p)[2]) const {
    const size_t offset = (size_t(c / 16) * rows + t) * 16 + c % 16;
    values[offset] =
        ApplySwiGluLookup(FloatToBf16(p[0]), FloatToBf16(p[1]), silu);
  }
};
struct QkvOutput {
  uint16_t *query, *key, *value;
  unsigned rows;
  __device__ void Finish(unsigned t, unsigned c, const float (&p)[1]) const {
    const unsigned d = c % kDitHeadDimension, kind = c / kDitHeadDimension % 3,
                   head = c / (kDitHeadDimension * 3);
    const auto v = FloatToBf16(p[0]);
    if (kind == 2) {
      const unsigned padded = (rows + 31) / 32 * 32;
      const size_t first = (size_t(head) * kDitHeadDimension + d) * padded;
      value[first + t] = v;
      if (t == rows - 1)
        for (unsigned i = rows; i < padded; ++i)
          value[first + i] = 0;
    } else {
      (kind ? key : query)[(size_t(head) * rows + t) * kDitHeadDimension + d] =
          v;
    }
  }
};

void LaunchHiddenProjection(const std::uint16_t* packed_weight,
                            const std::uint16_t* packed_input,
                            std::uint16_t* output, std::uint32_t rows,
                            int width, hipStream_t stream) {
  ::gufo::hip::gemm::ProjectPacked<1>(packed_input, {packed_weight},
                                      HiddenOutput{output}, rows,
                                      kDitHiddenSize, width, stream);
}

}  // namespace

void LaunchPackDense(const std::uint16_t* input, std::uint16_t* output,
                     std::uint32_t rows, std::uint32_t columns,
                     hipStream_t stream) {
  ::gufo::hip::gemm::PackRows16(input, output, rows, columns, stream);
}

void LaunchUnpackDense(const std::uint16_t* input, std::uint16_t* output,
                       std::uint32_t rows, std::uint32_t columns,
                       hipStream_t stream) {
  ::gufo::hip::gemm::PackRows16<false>(input, output, rows, columns, stream);
}

void LaunchPackFfnUpWeights(const std::uint16_t* input, std::uint16_t* output,
                            hipStream_t stream) {
  constexpr std::size_t half =
      std::size_t(kDitFeedForwardSize) * kDitHiddenSize;
  LaunchPackDense(input, output, kDitFeedForwardSize, kDitHiddenSize, stream);
  LaunchPackDense(input + half, output + half, kDitFeedForwardSize,
                  kDitHiddenSize, stream);
}

void LaunchPackedMlpAdaLn(const std::uint16_t* input,
                          const std::uint16_t* weight,
                          const std::uint16_t* modulation,
                          const std::uint32_t* row_map, const float* inverse,
                          std::uint16_t* output, std::uint32_t rows,
                          hipStream_t stream) {
  ApplyModulation(input, weight, modulation, row_map, inverse, output, rows,
                  kDitHiddenSize, kDitModulationSlots, 3, 4, true, stream);
}

void LaunchPackedAttentionAdaLn(const std::uint16_t* input,
                                const std::uint16_t* weight,
                                const std::uint16_t* modulation,
                                const std::uint32_t* row_map,
                                const float* inverse, std::uint16_t* output,
                                std::uint32_t rows, hipStream_t stream) {
  ApplyModulation(input, weight, modulation, row_map, inverse, output, rows,
                  kDitHiddenSize, kDitModulationSlots, 0, 1, true, stream);
}

void LaunchQkv(const std::uint16_t* packed_weight,
               const std::uint16_t* packed_input,
               const std::uint16_t* query_weight,
               const std::uint16_t* key_weight, const std::uint16_t* rope_cos,
               const std::uint16_t* rope_sin, std::uint16_t* query,
               std::uint16_t* key, std::uint16_t* packed_value,
               std::uint32_t rows, hipStream_t stream) {
  ::gufo::hip::gemm::ProjectPacked<1>(
      packed_input, {packed_weight}, QkvOutput{query, key, packed_value, rows},
      rows, 3 * kDitAttentionWidth, kDitHiddenSize, stream);
  using B = hip_bfloat16;
  ::gufo::hip::attention::NormalizeQkvHeads<B>(
      {nullptr, nullptr, reinterpret_cast<const B*>(query_weight),
       reinterpret_cast<const B*>(key_weight),
       reinterpret_cast<const B*>(rope_cos),
       reinterpret_cast<const B*>(rope_sin), reinterpret_cast<B*>(query),
       reinterpret_cast<B*>(key), nullptr, rows, kDitAttentionHeads,
       kDitHeadDimension, kDitRopeHalf, kDitNormEpsilon, true},
      stream);
}

void LaunchFfnUp(const std::uint16_t* packed_weight,
                 const std::uint16_t* packed_input, std::uint16_t* output,
                 const float* silu_lookup, std::uint32_t rows,
                 hipStream_t stream) {
  const auto half = kDitFeedForwardSize * kDitHiddenSize;
  ::gufo::hip::gemm::ProjectPacked<2>(
      packed_input, {packed_weight, packed_weight + half},
      GatedOutput{output, silu_lookup, rows}, rows, kDitFeedForwardSize,
      kDitHiddenSize, stream);
}

void LaunchFfnDown(const std::uint16_t* packed_weight,
                   const std::uint16_t* packed_input, std::uint16_t* output,
                   std::uint32_t rows, hipStream_t stream) {
  LaunchHiddenProjection(packed_weight, packed_input, output, rows,
                         kDitFeedForwardSize, stream);
}

void LaunchAttentionOutput(const std::uint16_t* packed_weight,
                           const std::uint16_t* packed_input,
                           std::uint16_t* output, std::uint32_t rows,
                           hipStream_t stream) {
  LaunchHiddenProjection(packed_weight, packed_input, output, rows,
                         kDitAttentionWidth, stream);
}
}  // namespace gufo::minimax_h3::dit_ops
