#pragma once

#include "src/core/gguf_reader.hpp"

namespace gufo::hip::detail {
/// Low-bit weight formats supported by the shared FP16 activation WMMA path.
[[nodiscard]] constexpr bool IsHalfPrefillLowBit(core::GgmlType type) noexcept {
  switch (type) {
    case core::GgmlType::kQ4_K:
    case core::GgmlType::kQ5_K:
    case core::GgmlType::kQ6_K:
    case core::GgmlType::kQ3_K:
    case core::GgmlType::kIQ4_NL:
    case core::GgmlType::kIQ4_XS:
    case core::GgmlType::kIQ3_S:
      return true;
    default:
      return false;
  }
}

}  // namespace gufo::hip::detail
