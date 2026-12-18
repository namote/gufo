#ifndef GUFO_MODELS_QWEN4EXP_TEXT_ENTRY_HPP_
#define GUFO_MODELS_QWEN4EXP_TEXT_ENTRY_HPP_

#include "src/core/text/model_registry.hpp"
#include "src/models/qwen4exp/hc_mode.hpp"
#include "src/models/qwen4exp/native_metadata.hpp"

namespace gufo::server::qwen4exp_factory {
bool Open(TextModelReader, const TextModelSpec&, LoadedTextModel&,
          std::string*);
inline constexpr TextModelOption kOptions[]{
    models::qwen4exp::kHcModeOption,
    {"--ngram-table",
     "Read Qwen4's PLE n-gram table from the original safetensors instead "
     "of the model file: model.safetensors.index.json, one of its shard "
     "files, or their directory (default: the model file's own table)",
     "--ngram-table needs a path",
     [](std::string_view v) { return !v.empty(); }, "PATH"}};
inline constexpr TextModelFactory entry{
    .storage = {"qwen4exp", "Qwen3.8-Flash-Next", "FP16", true, false, true,
                true, true, cli::KvCacheType::kFp16, true, true, false},
    .native = {"config.json",
               [](const json::Value& config) {
                 return cli::HfTextModelType(config) == "qwen4_exp_text";
               },
               models::qwen4exp::OpenArtifactMetadata},
    .options = kOptions,
#if defined(ENGINE_ENABLE_HIP)
    .load = Open,
#endif
};
}  // namespace gufo::server::qwen4exp_factory

#endif  // GUFO_MODELS_QWEN4EXP_TEXT_ENTRY_HPP_
