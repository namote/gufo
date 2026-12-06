// How Engine::Create stores the target's BF16 dense matrices
// (--inkling-dense-precision): as the file holds them (the exact BF16
// kernels), or quantized to Q8_0 at load and run on the integer kernels
// UD-Q4_K_XL's Q8_0 matrices take. The quantized set is the one Unsloth
// stores as Q8_0 (weights.hpp ForEachDenseMatrix): the q, k, v, gate, rel
// and output projections of every layer and the LM head. The sink and
// conv-tap projections, the token embedding, the controllers and the experts
// stay as stored. Q8_0 uses llama.cpp's rule (dspark_layout.hpp
// QuantizeBf16ToQ8_0), byte for byte the tensors of Unsloth's Q8_0 files.
// A matrix already stored as Q8_0 is used as it is. The default keeps the
// file's types; docs/GFX1151-KNOWHOW.md "Inkling I16" has the measurements.
#pragma once

#include <optional>
#include <string_view>

namespace gufo::models::inkling2 {

enum class DensePrecision { kAsStored, kQ8_0 };

[[nodiscard]] constexpr std::string_view DensePrecisionName(
    DensePrecision precision) {
  return precision == DensePrecision::kQ8_0 ? "q8_0" : "stored";
}

[[nodiscard]] constexpr std::optional<DensePrecision> ParseDensePrecision(
    std::string_view name) {
  if (name == "stored")
    return DensePrecision::kAsStored;
  if (name == "q8_0")
    return DensePrecision::kQ8_0;
  return std::nullopt;
}

}  // namespace gufo::models::inkling2
