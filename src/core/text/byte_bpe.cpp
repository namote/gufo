#include "src/core/text/byte_bpe.hpp"

#include <limits>
#include <stdexcept>
#include <unordered_set>

#include "src/core/text/byte_alphabet.hpp"

namespace gufo::tokenization {
namespace {

std::uint64_t PairKey(std::uint32_t left, std::uint32_t right) {
  return (std::uint64_t{left} << 32) | right;
}

}  // namespace

bool ByteBpe::Load(const Vocabulary& vocabulary, std::span<const Pair> pairs) {
  if (pairs.size() > std::numeric_limits<std::uint32_t>::max())
    throw std::length_error("tokenizer has too many merge ranks");
  ByteBpe loaded;
  Vocabulary symbols;
  symbols.reserve(vocabulary.size());
  const auto intern = [&](const std::string& spelling) {
    if (symbols.size() == std::numeric_limits<std::uint32_t>::max())
      throw std::length_error("tokenizer has too many symbols");
    const auto [entry, inserted] = symbols.try_emplace(
        spelling, static_cast<std::uint32_t>(symbols.size()));
    if (inserted) {
      const auto found = vocabulary.find(spelling);
      loaded.token_ids_.emplace_back(found == vocabulary.end()
                                         ? std::nullopt
                                         : std::optional{found->second});
    }
    return entry->second;
  };

  const auto& alphabet = ByteAlphabet::Get().spellings;
  for (std::size_t byte = 0; byte < alphabet.size(); ++byte)
    loaded.byte_symbols_[byte] = intern(alphabet[byte]);

  loaded.merges_.reserve(pairs.size());
  // NUL is outside the ByteLevel alphabet. Keep the input duplicate check
  // for these unreachable pairs, including its delimiter collision behavior.
  std::unordered_set<std::string> unreachable;
  for (std::uint32_t rank = 0; rank < pairs.size(); ++rank) {
    const auto& [left, right] = pairs[rank];
    if (left.empty() || right.empty())
      return false;
    if (left.find('\0') != std::string::npos ||
        right.find('\0') != std::string::npos) {
      if (!unreachable.emplace(left + '\0' + right).second)
        return false;
      continue;
    }
    const auto key = PairKey(intern(left), intern(right));
    if (!loaded.merges_.emplace(key, MergeRule{rank, intern(left + right)})
             .second)
      return false;
  }

  *this = std::move(loaded);
  return true;
}

bool ByteBpe::EncodePiece(std::string_view piece,
                          std::vector<std::uint32_t>* ids) const {
  if (token_ids_.empty())
    return true;
  std::vector<std::uint32_t> symbols;
  symbols.reserve(piece.size());
  for (const unsigned char byte : piece)
    symbols.push_back(byte_symbols_[byte]);
  const auto merged = MergeRanked<RankedMergeMode::kBatchRank>(
      std::move(symbols), std::numeric_limits<std::uint32_t>::max(),
      [this](std::uint32_t left, std::uint32_t right) -> const MergeRule* {
        const auto found = merges_.find(PairKey(left, right));
        return found == merges_.end() ? nullptr : &found->second;
      });
  for (const auto symbol : merged) {
    const auto id = token_ids_[symbol];
    if (!id)
      return false;
    ids->push_back(*id);
  }
  return true;
}

}  // namespace gufo::tokenization
