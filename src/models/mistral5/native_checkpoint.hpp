#ifndef GUFO_MODELS_MISTRAL5_NATIVE_CHECKPOINT_HPP_
#define GUFO_MODELS_MISTRAL5_NATIVE_CHECKPOINT_HPP_

// A Mistral-native checkpoint directory: params.json (architecture),
// tekken.json (tokenizer) and consolidated.safetensors.index.json with the
// shards it names. The package reads its config from params() and matches
// its weight map against Tensors().

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/core/weights/safetensors_index.hpp"

namespace gufo::models::mistral5 {

inline constexpr std::string_view kParams = "params.json";
inline constexpr std::string_view kTokenizer = "tekken.json";
inline constexpr std::string_view kIndex =
    "consolidated.safetensors.index.json";

class NativeCheckpoint {
public:
  /// Reads params.json and the index, and requires tekken.json and every
  /// indexed shard to be files. Throws std::runtime_error naming the problem.
  static NativeCheckpoint Open(const std::filesystem::path& directory);

  [[nodiscard]] const std::filesystem::path& directory() const noexcept {
    return directory_;
  }
  [[nodiscard]] const json::Value& params() const noexcept { return params_; }
  [[nodiscard]] std::filesystem::path tokenizer() const {
    return directory_ / kTokenizer;
  }

  /// The checkpoint's files (params, tokenizer, index and shards), sorted:
  /// what its content identity hashes (core::FileSetIdentityHex).
  [[nodiscard]] const std::vector<std::string>& Files() const noexcept {
    return files_;
  }

  /// Every indexed tensor as the shard headers declare it.
  [[nodiscard]] core::weights::IndexedTensors Tensors() const;

  /// Metadata naming the registry entry (general.architecture) and the
  /// checkpoint (general.name, the directory name) and its native context.
  [[nodiscard]] std::unique_ptr<core::GgufReader> Metadata(
      std::string_view architecture, std::uint32_t context) const;

private:
  std::filesystem::path directory_;
  json::Value params_;
  std::vector<std::string> files_;
};

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_NATIVE_CHECKPOINT_HPP_
