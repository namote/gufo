#pragma once

#include <cstdint>
#include <optional>

#include "src/core/gguf_reader.hpp"

namespace gufo::hip::gemm {

/// GGUF type ids the runtime accepts for the small-matrix and lookup paths.
enum class WeightType : std::uint32_t {
  kF32 = 0,
  kF16 = 1,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ4_K = 12,
  kQ5_K = 13,
  kBF16 = 30,
};

constexpr std::optional<WeightType> PlainWeightType(
    std::optional<core::GgmlType> format) {
  using T = core::GgmlType;
  if (format == T::kF32)
    return WeightType::kF32;
  if (format == T::kF16)
    return WeightType::kF16;
  if (format == T::kBF16)
    return WeightType::kBF16;
  return std::nullopt;
}

}  // namespace gufo::hip::gemm
