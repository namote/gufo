#ifndef GUFO_MODELS_QWEN_CONTINUATION_FRONTIER_HPP_
#define GUFO_MODELS_QWEN_CONTINUATION_FRONTIER_HPP_

#include <algorithm>
#include <array>
#include <cstdint>

#include "src/models/qwen/continuation_layout.hpp"

namespace gufo::models::qwen {

/// Fixed prefix of the persisted kFrontier component, followed by raw logits.
struct FrontierMetadata {
  std::uint32_t version{1}, has_token{}, token{}, published{}, logits{},
      pending{};
  std::array<std::uint32_t, 2> reserved{};
  std::array<std::uint32_t, kContinuationPendingTokens> tokens{};

  [[nodiscard]] bool Valid(const ContinuationMetadata& metadata,
                           const core::ModelConfig& config) const noexcept {
    const auto vocab = config.GenerationVocabSize();
    return version == 1 && has_token <= 1 && published <= 1 &&
           pending <= tokens.size() &&
           (!logits || logits == config.vocab_size) &&
           (!metadata.has_next || metadata.next < vocab) &&
           (!has_token || token < vocab) &&
           std::all_of(tokens.begin(), tokens.begin() + pending,
                       [vocab](auto id) { return id < vocab; });
  }
};
static_assert(sizeof(FrontierMetadata) <= kContinuationFrontierMetadataBytes);

}  // namespace gufo::models::qwen

#endif  // GUFO_MODELS_QWEN_CONTINUATION_FRONTIER_HPP_
