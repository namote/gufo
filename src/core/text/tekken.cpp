#include "src/core/text/tekken.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/core/base64.hpp"
#include "src/core/json.hpp"
#include "src/core/json_file.hpp"

namespace gufo::tokenization {
namespace {

const json::Value& Member(const json::Value& object, std::string_view name) {
  const json::Value* value = object.find(name);
  if (value == nullptr)
    throw std::invalid_argument("tekken vocabulary lacks \"" +
                                std::string(name) + "\"");
  return *value;
}

std::uint32_t Count(const json::Value& object, std::string_view name) {
  const std::uint64_t value = Member(object, name).require_uint64();
  if (value >= std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("tekken vocabulary \"" + std::string(name) +
                                "\" is too large");
  return static_cast<std::uint32_t>(value);
}

void RequireRank(const json::Value& entry, std::size_t expected) {
  if (Member(entry, "rank").require_uint64() != expected)
    throw std::invalid_argument("tekken vocabulary entry " +
                                std::to_string(expected) +
                                " is out of rank order");
}

TekkenTokenizer FromDocument(const json::Value& root) {
  const json::Value& config = Member(root, "config");
  const std::uint32_t special_count =
      Count(config, "default_num_special_tokens");
  const std::uint32_t vocab_size = Count(config, "default_vocab_size");
  if (vocab_size < special_count)
    throw std::invalid_argument(
        "tekken vocabulary is smaller than its special tokens");

  const auto& listed_specials = Member(root, "special_tokens").require_array();
  if (listed_specials.size() > special_count)
    throw std::invalid_argument(
        "tekken vocabulary lists " + std::to_string(listed_specials.size()) +
        " special tokens, more than " + std::to_string(special_count));
  std::vector<TekkenTokenizer::Special> specials;
  specials.reserve(special_count);
  for (const json::Value& entry : listed_specials) {
    RequireRank(entry, specials.size());
    const json::Value& control = Member(entry, "is_control");
    if (!control.is_bool())
      throw std::invalid_argument("tekken is_control is not a boolean");
    specials.push_back(
        {Member(entry, "token_str").require_string(), control.as_bool()});
  }
  // Unlisted special IDs are reserved control tokens.
  while (specials.size() < special_count)
    specials.push_back(
        {"<SPECIAL_" + std::to_string(specials.size()) + ">", true});

  const std::uint32_t ranked_count = vocab_size - special_count;
  const auto& vocab = Member(root, "vocab").require_array();
  if (vocab.size() < ranked_count)
    throw std::invalid_argument(
        "tekken vocabulary has " + std::to_string(vocab.size()) +
        " ranked entries, fewer than " + std::to_string(ranked_count));
  std::vector<char> bytes;
  std::vector<std::uint32_t> ends;
  ends.reserve(ranked_count);
  for (std::uint32_t rank = 0; rank < ranked_count; ++rank) {
    const json::Value& entry = vocab[rank];
    RequireRank(entry, rank);
    if (!DecodeBase64(Member(entry, "token_bytes").require_string(), bytes) ||
        bytes.size() > std::numeric_limits<std::uint32_t>::max())
      throw std::invalid_argument("tekken token_bytes of rank " +
                                  std::to_string(rank) + " is invalid");
    ends.push_back(static_cast<std::uint32_t>(bytes.size()));
  }

  return TekkenTokenizer(PieceRegex(Member(config, "pattern").require_string()),
                         RankedBytes(std::move(bytes), std::move(ends)),
                         std::move(specials));
}

}  // namespace

TekkenTokenizer TekkenTokenizer::FromFile(const std::filesystem::path& path) {
  return FromDocument(json::parse_file(
      path, std::numeric_limits<std::size_t>::max(), json::ParseMode::kUtf8));
}

TekkenTokenizer TekkenTokenizer::FromJson(std::string_view text) {
  return FromDocument(json::parse(text, json::ParseMode::kUtf8));
}

TekkenTokenizer::TekkenTokenizer(PieceRegex pieces, RankedBytes ranked,
                                 std::vector<Special> specials)
    : pieces_(std::move(pieces)),
      ranked_(std::move(ranked)),
      specials_(std::move(specials)) {
  spellings_.reserve(specials_.size());
  special_ids_.reserve(specials_.size());
  for (std::uint32_t id = 0; id < specials_.size(); ++id) {
    const std::string& spelling = specials_[id].spelling;
    if (spelling.empty() || !special_ids_.emplace(spelling, id).second)
      throw std::invalid_argument("tekken special token " + std::to_string(id) +
                                  " is empty or repeated");
    spellings_.emplace_back(spelling, id);
  }
  spelling_initials_ = SpecialInitials(spellings_);
}

std::optional<std::uint32_t> TekkenTokenizer::SpecialId(
    std::string_view spelling) const {
  const auto found = special_ids_.find(std::string(spelling));
  if (found == special_ids_.end())
    return std::nullopt;
  return found->second;
}

void TekkenTokenizer::EncodeOrdinary(std::string_view text,
                                     std::vector<std::uint32_t>* ids) const {
  const std::size_t first = ids->size();
  pieces_.Split(
      text, [&](std::string_view piece) { ranked_.EncodePiece(piece, ids); });
  const std::uint32_t offset = special_count();
  for (std::size_t i = first; i < ids->size(); ++i)
    (*ids)[i] += offset;
}

void TekkenTokenizer::Encode(std::string_view text,
                             std::vector<std::uint32_t>* ids,
                             SpecialText specials) const {
  if (specials == SpecialText::kOrdinary) {
    EncodeOrdinary(text, ids);
    return;
  }
  VisitSpecialSpans(
      text, spellings_, spelling_initials_,
      [&](std::string_view ordinary) { EncodeOrdinary(ordinary, ids); },
      [&](std::uint32_t id) { ids->push_back(id); });
}

void TekkenTokenizer::Decode(std::span<const std::uint32_t> ids,
                             std::string* text, SpecialRender render) const {
  const std::uint32_t offset = special_count();
  for (const std::uint32_t id : ids) {
    if (id >= vocab_size())
      throw std::out_of_range("token ID " + std::to_string(id) +
                              " is outside the vocabulary");
    if (id >= offset) {
      text->append(ranked_.Bytes(id - offset));
      continue;
    }
    const Special& special = specials_[id];
    if (render == SpecialRender::kSpelling || !special.control)
      text->append(special.spelling);
  }
}

}  // namespace gufo::tokenization
