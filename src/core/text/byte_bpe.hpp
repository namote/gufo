#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/core/text/ranked_bpe.hpp"

namespace gufo::tokenization {

// ByteLevel BPE with vocabulary IDs assigned after merging. Intermediate
// symbols may participate in further merges without having a vocabulary ID.
class ByteBpe {
public:
  using Vocabulary = std::unordered_map<std::string, std::uint32_t>;
  using Pair = std::pair<std::string, std::string>;

  // Returns false for repeated or empty pairs.
  [[nodiscard]] bool Load(const Vocabulary& vocabulary,
                          std::span<const Pair> pairs);

  // Appends token IDs and returns false if a final symbol has no ID.
  [[nodiscard]] bool EncodePiece(std::string_view piece,
                                 std::vector<std::uint32_t>* ids) const;

private:
  std::array<std::uint32_t, 256> byte_symbols_{};
  std::vector<std::optional<std::uint32_t>> token_ids_;
  std::unordered_map<std::uint64_t, MergeRule> merges_;
};

}  // namespace gufo::tokenization
