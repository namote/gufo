#include "src/core/text/ranked_bytes.hpp"

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/core/text/ranked_bpe.hpp"

namespace gufo::tokenization {

RankedBytes::RankedBytes(std::vector<char> bytes,
                         std::vector<std::uint32_t> ends)
    : bytes_(std::move(bytes)), ends_(std::move(ends)) {
  if (ends_.size() >= std::numeric_limits<std::uint32_t>::max() ||
      (!ends_.empty() && ends_.back() != bytes_.size()))
    throw std::invalid_argument("ranked byte vocabulary is inconsistent");
  constexpr auto kUnlisted = std::numeric_limits<std::uint32_t>::max();
  byte_ranks_.fill(kUnlisted);
  ranks_.reserve(ends_.size());
  std::uint32_t begin = 0;
  for (std::uint32_t rank = 0; rank < ends_.size(); ++rank) {
    if (ends_[rank] <= begin)
      throw std::invalid_argument("ranked byte vocabulary has an empty entry");
    const std::string_view entry(bytes_.data() + begin, ends_[rank] - begin);
    if (!ranks_.emplace(entry, rank).second)
      throw std::invalid_argument(
          "ranked byte vocabulary repeats the string of rank " +
          std::to_string(rank));
    if (entry.size() == 1)
      byte_ranks_[static_cast<unsigned char>(entry.front())] = rank;
    begin = ends_[rank];
  }
  for (std::size_t value = 0; value < byte_ranks_.size(); ++value)
    if (byte_ranks_[value] == kUnlisted)
      throw std::invalid_argument("ranked byte vocabulary lacks byte " +
                                  std::to_string(value));
}

void RankedBytes::EncodePiece(std::string_view piece,
                              std::vector<std::uint32_t>* ranks) const {
  if (piece.empty())
    return;
  if (const auto whole = ranks_.find(piece); whole != ranks_.end()) {
    ranks->push_back(whole->second);
    return;
  }
  std::vector<std::uint32_t> symbols;
  symbols.reserve(piece.size());
  for (const unsigned char byte : piece)
    symbols.push_back(byte_ranks_[byte]);
  std::string joined;
  MergeRule rule{};
  const auto merged = MergeRanked(
      std::move(symbols), std::numeric_limits<std::uint32_t>::max(),
      [&](std::uint32_t left, std::uint32_t right) -> const MergeRule* {
        joined.assign(Bytes(left));
        joined.append(Bytes(right));
        const auto found = ranks_.find(joined);
        if (found == ranks_.end())
          return nullptr;
        rule = {found->second, found->second};
        return &rule;
      });
  ranks->insert(ranks->end(), merged.begin(), merged.end());
}

}  // namespace gufo::tokenization
