#ifndef GUFO_CORE_QUANT_EXL3_NGRAM_TABLE_HPP_
#define GUFO_CORE_QUANT_EXL3_NGRAM_TABLE_HPP_

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/platform/mapped_file.hpp"
#include "src/core/weights/row_shards.hpp"

namespace gufo::quant::exl3 {

// Native embedding rings are not EXL3 matrix tiles: no Hadamard rotation.
// Keep compressed rows on disk, including non-contiguous shard tensors and
// tables split over several safetensors files.
struct NgramTable {
  using Segment = core::weights::RowShard;  ///< `file` indexes `files`
  std::vector<platform::ReadOnlyMappedFile> files;
  std::string prefix;
  unsigned bits{0};
  std::uint32_t dim{0};
  std::uint64_t rows{0};
  std::vector<Segment> segments;
  std::vector<float> bias;
  std::vector<std::uint64_t> offsets, vocab, multipliers;

  /// The table files of a native pack directory: ngram_embedding.safetensors,
  /// or every part ngram_embedding-NNNNN-of-MMMMM.safetensors (1..M, all
  /// present). Throws when neither form is complete or both are present.
  static std::vector<std::filesystem::path> PackFiles(
      const std::filesystem::path& directory);
  /// Opens one table from `files` (one or more parts with identical codec
  /// metadata). The hash metadata lives in exactly one part; row shards may
  /// lie in any part but must be unique and cover every row in order.
  static NgramTable Open(std::span<const std::filesystem::path> files,
                         std::size_t capacity);
  void Validate(std::string_view tensor, std::uint64_t expected_rows,
                std::uint32_t width,
                std::span<const std::uint32_t> head_offsets,
                std::span<const std::uint32_t> head_vocab,
                std::span<const std::uint64_t> layer_multipliers) const;
};

}  // namespace gufo::quant::exl3
#endif
