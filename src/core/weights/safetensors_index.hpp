#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/safetensors_reader.hpp"
#include "src/core/weight_tensors.hpp"

namespace gufo::core::weights {

/// Tensor name -> shard file name of a `*.safetensors.index.json`. Every
/// shard is a plain file name in the index's directory; an empty map, a
/// missing weight_map or a path-like shard name throws.
std::map<std::string, std::string, std::less<>> ReadSafetensorsIndex(
    const std::filesystem::path& index);

/// The header of one safetensors file, read without mapping or reading its
/// payload.
SafetensorsReader ReadSafetensorsHeader(const std::filesystem::path& path,
                                        std::uint64_t header_limit = 256U
                                                                     << 20);

/// One tensor of an indexed checkpoint as its shard header declares it.
struct IndexedTensor {
  std::uint32_t file{};  ///< Position in IndexedTensors::files.
  DType dtype{DType::kUnknown};
  std::vector<std::uint64_t> shape;
  std::uint64_t begin{}, end{};  ///< Byte range in the shard payload.
};

/// Every tensor of an indexed checkpoint, from the shard headers alone.
/// Each tensor is in the shard the index names and in no other; each
/// shard tensor is indexed; each byte range matches its dtype and shape.
/// Payload bounds are checked when a shard is mapped.
struct IndexedTensors {
  std::vector<std::filesystem::path> files;
  std::map<std::string, IndexedTensor, std::less<>> tensors;

  static IndexedTensors Read(const std::filesystem::path& index);
};

/// One tensor a weight map expects.
struct ExpectedTensor {
  std::string name;
  DType dtype{DType::kUnknown};
  std::vector<std::uint64_t> shape;
};

/// Matches a weight map against a checkpoint: each expected tensor exists
/// with its dtype and shape, no name is expected twice, and every checkpoint
/// tensor is claimed. Returns one line per problem, empty when they match.
std::vector<std::string> CheckClaims(const IndexedTensors& checkpoint,
                                     std::span<const ExpectedTensor> expected);

}  // namespace gufo::core::weights
