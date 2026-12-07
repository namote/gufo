#ifndef GUFO_MODELS_QWEN3_ASR_LOADER_HPP_
#define GUFO_MODELS_QWEN3_ASR_LOADER_HPP_

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen3_asr/config.hpp"
#include "src/models/qwen3_asr/tensor.hpp"

namespace gufo::models::qwen3_asr {

using core::weights::MappedRegion;

struct LoadResult : core::weights::MappedWeights {
  bool ok{false};
  std::string error;
  ModelConfig config;
};

[[nodiscard]] LoadResult LoadModelDirectory(const std::string& model_dir);
[[nodiscard]] bool LooksLikeQwen3Asr(const std::string& model_dir);

}  // namespace gufo::models::qwen3_asr

#endif  // GUFO_MODELS_QWEN3_ASR_LOADER_HPP_
