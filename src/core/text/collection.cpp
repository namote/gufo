#include "src/core/text/collection.hpp"

#include <stdexcept>

namespace gufo::server {

std::optional<CollectionMode> ParseCollectionMode(
    std::string_view name) noexcept {
  if (name == "collect")
    return CollectionMode::kCollect;
  if (name == "answers")
    return CollectionMode::kAnswers;
  if (name == "segments")
    return CollectionMode::kSegments;
  return std::nullopt;
}

std::string_view CollectionModeName(CollectionMode mode) noexcept {
  switch (mode) {
    case CollectionMode::kCollect:
      return "collect";
    case CollectionMode::kAnswers:
      return "answers";
    case CollectionMode::kSegments:
      return "segments";
  }
  return "collect";
}

void ValidateCollectionRecord(CollectionMode mode, const json::Value& record,
                              std::string* split) {
  const auto require = [](bool ok, const char* error) {
    if (!ok)
      throw std::invalid_argument(error);
  };
  const bool segments = mode == CollectionMode::kSegments;
  const bool answers = segments || mode == CollectionMode::kAnswers;
  require(record.is_object(), "a record is a JSON object");
  if (split->empty())
    *split = record.member_str("split");
  require(record.member_str("split") == *split, "mixed dataset splits");
  const auto id = record.member_str("id");
  require(!id.empty() && id.find_first_not_of("0123456789abcdef-plainthk") ==
                             std::string::npos,
          "invalid record ID");
  if (segments) {
    const auto* parts = record.find("segments");
    const auto* select = record.find("select");
    require(parts && parts->is_array() && parts->size() >= 2 && select &&
                select->is_array() && select->size() >= 1,
            "segments need a segments array (>= 2) and a select array");
    for (const auto& part : parts->items())
      require(part.is_string() && !part.str().empty(),
              "segments must be non-empty strings");
    for (const auto& k : select->items())
      require(k.is_number() && k.as_size(parts->size()) + 1 < parts->size(),
              "select indexes must name a segment followed by another");
  }
  if (answers)
    require((record.member_str("group") == "exemplar" ||
             record.member_str("group") == "own") &&
                !record.member_str("pair").empty() &&
                !record.member_str("text").empty() &&
                (segments || !record.member_str("answer").empty()),
            "answers need group exemplar|own, pair, text and answer");
  else
    require(record.member_str("group") == "refusal" ||
                record.member_str("group") == "ordinary",
            "invalid record class");
  require(answers ||
              (record.find("thinking") && record.find("thinking")->is_bool()),
          "missing thinking mode");
}

}  // namespace gufo::server
