#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace gufo::models::qwen {

/// The output projection keeps every physical row. A complete GGUF token-type
/// table can identify an unused suffix without renumbering any token IDs.
inline std::optional<std::uint32_t> GgufGenerationVocabSize(
    const core::GgufReader& reader, std::uint32_t rows, std::string* error) {
  const auto* entry = reader.FindMetadata("tokenizer.ggml.token_type");
  if (!entry)
    return rows;
  const auto trim = [rows](const auto& types) {
    auto end = rows;
    if (types.size() == rows) {
      constexpr auto kUnused = 5;  // GGML_TOKEN_TYPE_UNUSED
      while (end && types[end - 1] == kUnused)
        --end;
    }
    return end;
  };
  auto end = rows;
  if (const auto* types = std::get_if<std::vector<std::int64_t>>(&entry->value))
    end = trim(*types);
  else if (const auto* types =
               std::get_if<std::vector<std::uint64_t>>(&entry->value))
    end = trim(*types);
  if (end == 0) {
    if (error)
      *error = "Qwen GGUF has no usable output token";
    return std::nullopt;
  }
  return end;
}

}  // namespace gufo::models::qwen
