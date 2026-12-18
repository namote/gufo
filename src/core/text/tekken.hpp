#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/core/text/piece_regex.hpp"
#include "src/core/text/ranked_bytes.hpp"
#include "src/core/text/special_spans.hpp"

namespace gufo::tokenization {

// A tekken.json vocabulary: special tokens take the first IDs and the
// tiktoken-form ranked byte vocabulary follows them, rank r at ID
// special_count + r, truncated to the declared total vocabulary size.
// Ordinary text is split by the file's pre-tokenizer pattern and each piece
// is encoded by rank merging.
class TekkenTokenizer {
public:
  struct Special {
    std::string spelling;
    bool control = true;
  };

  // How special-token spellings inside text are treated. Chat framing
  // inserts control tokens by ID, so text is ordinary by default.
  enum class SpecialText { kOrdinary, kParse };
  // How decoding renders special tokens: by their spelling, or without
  // control tokens (non-control ones such as reasoning delimiters remain).
  enum class SpecialRender { kSpelling, kOmitControl };

  // Throws std::invalid_argument on an empty or repeated special spelling.
  TekkenTokenizer(PieceRegex pieces, RankedBytes ranked,
                  std::vector<Special> specials);
  // Throw std::runtime_error or std::invalid_argument on malformed input.
  static TekkenTokenizer FromFile(const std::filesystem::path& path);
  static TekkenTokenizer FromJson(std::string_view json);

  [[nodiscard]] std::uint32_t vocab_size() const noexcept {
    return special_count() + ranked_.size();
  }
  [[nodiscard]] std::uint32_t special_count() const noexcept {
    return static_cast<std::uint32_t>(specials_.size());
  }
  [[nodiscard]] const Special& special(std::uint32_t id) const {
    return specials_.at(id);
  }
  [[nodiscard]] std::optional<std::uint32_t> SpecialId(
      std::string_view spelling) const;

  // Appends the IDs of `text`.
  void Encode(std::string_view text, std::vector<std::uint32_t>* ids,
              SpecialText specials = SpecialText::kOrdinary) const;
  // Appends the bytes of `ids`; throws std::out_of_range for an ID outside
  // the vocabulary.
  void Decode(std::span<const std::uint32_t> ids, std::string* text,
              SpecialRender render) const;

private:
  void EncodeOrdinary(std::string_view text,
                      std::vector<std::uint32_t>* ids) const;

  PieceRegex pieces_;
  RankedBytes ranked_;
  std::vector<Special> specials_;
  std::vector<SpecialSpelling> spellings_;
  std::string spelling_initials_;
  std::unordered_map<std::string, std::uint32_t> special_ids_;
};

}  // namespace gufo::tokenization
