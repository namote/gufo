#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <vector>

namespace gufo::tokenization {

struct MergeRule {
  uint32_t rank, token;
};

enum class RankedMergeMode { kSingle, kBatchRank };

template<RankedMergeMode mode = RankedMergeMode::kSingle, class Find>
std::vector<uint32_t> MergeRanked(std::vector<uint32_t> word_tokens,
                                  uint32_t invalid, Find find) {
  using TokenId = uint32_t;
  if (word_tokens.size() <= 1) {
    return word_tokens;
  }

  // Merge the lowest-ranked adjacent pair repeatedly, leftmost first on a
  // tie. Rescanning the whole word per merge is quadratic in the piece, and
  // pre-tokenizer pieces are unbounded (a run of letters or of spaces is one
  // piece), so hold the symbols in a linked list and the candidate pairs in a
  // heap. Stale entries are discarded when popped.
  constexpr std::size_t kNoSymbol = std::numeric_limits<std::size_t>::max();
  const std::size_t count = word_tokens.size();
  std::vector<std::size_t> previous(count);
  std::vector<std::size_t> following(count);
  for (std::size_t i = 0; i < count; ++i) {
    previous[i] = i == 0 ? kNoSymbol : i - 1;
    following[i] = i + 1 < count ? i + 1 : kNoSymbol;
  }

  struct Candidate {
    std::uint32_t rank;
    std::size_t index;  ///< Left symbol; also the left-to-right tie-break.
    TokenId left;
    TokenId right;
    TokenId result;
  };
  const auto later = [](const Candidate& a, const Candidate& b) {
    return a.rank != b.rank ? a.rank > b.rank : a.index > b.index;
  };
  std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)>
      candidates(later);

  const auto offer = [&](std::size_t index, std::size_t right) {
    const auto* merge = find(word_tokens[index], word_tokens[right]);
    if (merge)
      candidates.push({merge->rank, index, word_tokens[index],
                       word_tokens[right], merge->token});
  };

  for (std::size_t i = 0; i + 1 < count; ++i) {
    offer(i, i + 1);
  }

  const auto apply = [&](const Candidate& best) {
    const std::size_t right = following[best.index];
    if (word_tokens[best.index] != best.left || right == kNoSymbol ||
        word_tokens[right] != best.right)
      return true;  // A neighbouring merge already replaced this pair.

    if (best.result == invalid)
      return false;
    word_tokens[best.index] = best.result;
    const std::size_t after = following[right];
    following[best.index] = after;
    if (after != kNoSymbol) {
      previous[after] = best.index;
    }
    word_tokens[right] = invalid;

    if (previous[best.index] != kNoSymbol) {
      offer(previous[best.index], best.index);
    }
    if (after != kNoSymbol) {
      offer(best.index, after);
    }
    return true;
  };

  std::vector<Candidate> batch;
  while (!candidates.empty()) {
    const Candidate best = candidates.top();
    candidates.pop();
    if constexpr (mode == RankedMergeMode::kBatchRank) {
      // This merge table assigns a distinct rank to each pair. Apply all
      // current occurrences before any newly eligible pair can run.
      batch.clear();
      while (!candidates.empty() && candidates.top().rank == best.rank) {
        batch.push_back(candidates.top());
        candidates.pop();
      }
    }
    if (!apply(best))
      break;
    if constexpr (mode == RankedMergeMode::kBatchRank) {
      bool valid = true;
      for (const auto& candidate : batch) {
        if (!apply(candidate)) {
          valid = false;
          break;
        }
      }
      if (!valid)
        break;
    }
  }

  std::vector<TokenId> merged;
  merged.reserve(count);
  for (std::size_t i = 0; i != kNoSymbol; i = following[i]) {
    merged.push_back(word_tokens[i]);
  }
  return merged;
}
}  // namespace gufo::tokenization
