#ifndef GUFO_CORE_QUANT_GGML_GEMM_HPP_
#define GUFO_CORE_QUANT_GGML_GEMM_HPP_

#include <cstddef>
#include <span>

#include "src/core/gguf_reader.hpp"

namespace gufo::quant {

[[nodiscard]] constexpr bool SupportsBlockDot(core::GgmlType type) noexcept {
  switch (type) {
    case core::GgmlType::kQ5_0:
    case core::GgmlType::kQ5_1:
    case core::GgmlType::kQ3_K:
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ6_K:
    case core::GgmlType::kQ8_K:
    case core::GgmlType::kQ8_0:
    case core::GgmlType::kIQ4_NL:
    case core::GgmlType::kIQ4_XS:
    case core::GgmlType::kIQ3_S:
      return true;
    default:
      return false;
  }
}

/// True when the unified dispatch can dequant/dot this type.
[[nodiscard]] bool IsSupported(core::GgmlType type) noexcept;

/// Dequantize one logical row of `k` elements from packed `src` into `dst`.
/// Quantized rows use the CPU block definitions in ggml_dequant.cpp.
void Dequantize(core::GgmlType type, const void* src, float* dst,
                std::size_t k);

/// Dot-product of one row against `x`. F32/F16/BF16 are computed natively;
/// quantized types route to DotProductQ*. Unsupported types assert (loud fail).
float Dot(core::GgmlType type, const void* row, std::span<const float> x,
          std::size_t k);

}  // namespace gufo::quant

#endif  // GUFO_CORE_QUANT_GGML_GEMM_HPP_
