#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace gufo::core::weights {

/// One run of table rows stored contiguously in one file: rows
/// [first, first + rows) start at byte `offset` of files[file].
struct RowShard {
  std::uint64_t first, rows, offset;
  std::uint32_t file;
};

/// A row table stored as safetensors tensors, in row order.
struct RowShards {
  std::vector<std::filesystem::path> files;
  std::vector<RowShard> shards;
  GgmlType type{GgmlType::kF32};
  std::uint64_t width{0};
  std::uint64_t rows{0};
};

/// The tensor names of the row table `name` in row order: `name + suffix`
/// alone, else `name.shard_0 + suffix`, `name.shard_1 + suffix`, ... while
/// `has(tensor)` finds them. Empty when neither form exists; a caller that
/// must refuse gaps compares the count with the tensors it holds.
template<class Has>
std::vector<std::string> ShardNames(std::string_view name,
                                    std::string_view suffix, Has has) {
  const std::string stem(name);
  if (has(stem + std::string(suffix)))
    return {stem + std::string(suffix)};
  std::vector<std::string> names;
  for (;;) {
    auto tensor =
        stem + ".shard_" + std::to_string(names.size()) + std::string(suffix);
    if (!has(tensor))
      return names;
    names.push_back(std::move(tensor));
  }
}

/// Locates the table `name`: the tensor `name.weight`, or the tensors
/// `name.shard_0.weight`, `name.shard_1.weight`, ... stacked in index order.
/// `source` is a `*.safetensors.index.json`, a safetensors file (its
/// directory's model.safetensors.index.json when present) or a directory
/// holding either. Every tensor must be a BF16 matrix of one width lying
/// inside its file. Throws on anything else, including a gap in the shards.
RowShards FindRowShards(const std::filesystem::path& source,
                        std::string_view name);

}  // namespace gufo::core::weights
