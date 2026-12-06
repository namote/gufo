#ifndef GUFO_MODELS_QWEN4EXP_TEXT_ENTRY_HPP_
#define GUFO_MODELS_QWEN4EXP_TEXT_ENTRY_HPP_

#include "src/core/text/model_registry.hpp"
#include "src/models/qwen4exp/hc_mode.hpp"
#include "src/models/qwen4exp/native_metadata.hpp"

namespace gufo::server::qwen4exp_factory {
bool Open(TextModelReader, const TextModelSpec&, LoadedTextModel&,
          std::string*);
inline constexpr TextModelFactory entry{
    .storage = {"qwen4exp", "Qwen3.8-Flash-Next", "FP16", true, false, true,
                true, true, cli::KvCacheType::kFp16, true, true, false},
    .native_type = "qwen4_exp_text",
    .open_native = models::qwen4exp::OpenArtifactMetadata,
    .options = std::span(&models::qwen4exp::kHcModeOption, 1),
    .allow_unsized = false,
#if defined(ENGINE_ENABLE_HIP)
    .load = Open,
#endif
};
}  // namespace gufo::server::qwen4exp_factory

#endif  // GUFO_MODELS_QWEN4EXP_TEXT_ENTRY_HPP_
