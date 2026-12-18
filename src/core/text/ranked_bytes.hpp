#pragma once

#include <array>
#include <cstdint>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::tokenization {

// Byte-level BPE in the tiktoken form: byte strings listed in rank order.
// A piece that is itself listed is that one rank. Otherwise it starts as
// single bytes, and adjacent symbols merge while their concatenation is
// listed, the lowest rank first and the leftmost pair on a tie.
class RankedBytes {
public:
  RankedBytes() = default;
  // `bytes` holds the strings back to back and `ends[r]` is the offset where
  // rank r ends. Throws std::invalid_argument on an empty or repeated string
  // or when a single byte value is not listed.
  RankedBytes(std::vector<char> bytes, std::vector<std::uint32_t> ends);
  RankedBytes(const RankedBytes&) = delete;
  RankedBytes& operator=(const RankedBytes&) = delete;
  RankedBytes(RankedBytes&&) noexcept = default;
  RankedBytes& operator=(RankedBytes&&) noexcept = default;

  [[nodiscard]] std::uint32_t size() const noexcept {
    return static_cast<std::uint32_t>(ends_.size());
  }
  [[nodiscard]] std::string_view Bytes(std::uint32_t rank) const {
    const std::uint32_t begin = rank == 0 ? 0 : ends_[rank - 1];
    return {bytes_.data() + begin, ends_[rank] - begin};
  }

  // Appends the ranks of one pre-tokenized piece.
  void EncodePiece(std::string_view piece,
                   std::vector<std::uint32_t>* ranks) const;

private:
  // The map's keys view `bytes_`; moving a vector keeps its buffer.
  std::vector<char> bytes_;
  std::vector<std::uint32_t> ends_;
  std::unordered_map<std::string_view, std::uint32_t> ranks_;
  std::array<std::uint32_t, 256> byte_ranks_{};
};

}  // namespace gufo::tokenization
