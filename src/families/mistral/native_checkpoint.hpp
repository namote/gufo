#ifndef GUFO_FAMILIES_MISTRAL_NATIVE_CHECKPOINT_HPP_
#define GUFO_FAMILIES_MISTRAL_NATIVE_CHECKPOINT_HPP_

// A Mistral-native checkpoint directory: params.json (architecture),
// tekken.json (tokenizer) and consolidated.safetensors.index.json with the
// shards it names. Models of the lineage read their config from params() and
// match their weight map against Tensors().

#include <filesystem>
#include <memory>
#include <string_view>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/core/weights/safetensors_index.hpp"

namespace gufo::families::mistral {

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

  /// Every indexed tensor as the shard headers declare it.
  [[nodiscard]] core::weights::IndexedTensors Tensors() const;

  /// Metadata naming the registry entry (general.architecture) and the
  /// checkpoint (general.name, the directory name). No tensors.
  [[nodiscard]] std::unique_ptr<core::GgufReader> Metadata(
      std::string_view architecture) const;

private:
  std::filesystem::path directory_;
  json::Value params_;
};

}  // namespace gufo::families::mistral

#endif  // GUFO_FAMILIES_MISTRAL_NATIVE_CHECKPOINT_HPP_
