#include "src/models/qwen3_tts/loader.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace gufo::models::qwen3_tts {

LoadResult LoadModelDirectory(const std::string& model_dir) {
  LoadResult result;

  const auto config = LoadModelConfigFromPath(model_dir);
  if (!config.has_value()) {
    result.error = "qwen3_tts: cannot parse " + model_dir + "/config.json";
    return result;
  }
  result.config = *config;
  if (!IsSupportedModelConfig(result.config)) {
    result.error =
        "qwen3_tts: expected a supported 12Hz 1.7B CustomVoice, "
        "VoiceDesign, or Base model configuration";
    return result;
  }

  const std::filesystem::path root(model_dir);
  for (const auto* shard :
       {"model.safetensors", "speech_tokenizer/model.safetensors"}) {
    const auto path = root / shard;
    try {
      result.LoadShard(path, {.allow_lowercase_dtype = true,
                              .allow_duplicates = true,
                              .skip_invalid_entries = true});
    } catch (const std::exception& e) {
      result.error =
          "qwen3_tts: cannot load " + path.string() + ": " + e.what();
      return result;
    }
  }
  result.ok = true;
  return result;
}

bool LooksLikeQwen3Tts(const std::string& model_dir) {
  const auto config = LoadModelConfigFromPath(model_dir);
  return config.has_value() && IsSupportedModelConfig(*config);
}

}  // namespace gufo::models::qwen3_tts
