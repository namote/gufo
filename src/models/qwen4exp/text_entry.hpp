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
    {"--mtp-vocab",
     "MTP proposal vocabulary, adaptive (default) or full (all generation "
     "tokens on every neural draft step)",
     "--mtp-vocab expects adaptive or full",
     [](std::string_view v) { return v == "adaptive" || v == "full"; }, "MODE"},
    {"--dflash-tap",
     "Target feature used to train the DFlash-2 drafter, hc-mean (mean "
     "of the residual streams) or next-input (next block input, default)",
     "--dflash-tap expects hc-mean or next-input",
     [](std::string_view v) { return v == "hc-mean" || v == "next-input"; },
     "FEATURE"},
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
