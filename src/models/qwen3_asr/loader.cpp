#include "src/models/qwen3_asr/loader.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace gufo::models::qwen3_asr {

LoadResult LoadModelDirectory(const std::string& model_dir) {
  LoadResult result;
  const auto config = LoadModelConfigFromPath(model_dir);
  if (!config.has_value()) {
    result.error = "qwen3_asr: cannot parse " + model_dir + "/config.json";
    return result;
  }
  result.config = *config;
  if (!IsSupportedModelConfig(result.config)) {
    result.error = "qwen3_asr: expected the Qwen3-ASR-1.7B BF16 configuration";
    return result;
  }

  const std::filesystem::path root(model_dir);
  for (const std::string_view shard : {"model-00001-of-00002.safetensors",
                                       "model-00002-of-00002.safetensors"}) {
    const std::filesystem::path path = root / shard;
    try {
      result.LoadShard(path, {.hint = platform::MapHint::kSequential,
                              .skip_invalid_entries = true});
    } catch (const std::exception& e) {
      result.error =
          "qwen3_asr: cannot load " + path.string() + ": " + e.what();
      return result;
    }
  }
  result.ok = true;
  return result;
}

bool LooksLikeQwen3Asr(const std::string& model_dir) {
  const auto config = LoadModelConfigFromPath(model_dir);
  return config.has_value() && IsSupportedModelConfig(*config);
}

}  // namespace gufo::models::qwen3_asr
