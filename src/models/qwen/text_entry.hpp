#ifndef GUFO_MODELS_QWEN_TEXT_ENTRY_HPP_
#define GUFO_MODELS_QWEN_TEXT_ENTRY_HPP_

#include "src/core/text/model_registry.hpp"
#include "src/models/qwen/native_metadata.hpp"

namespace gufo::server::qwen_factory {
bool OpenCpu(TextModelReader, const TextModelSpec&, LoadedTextModel&,
             std::string*);
bool Open(TextModelReader, const TextModelSpec&, LoadedTextModel&,
          std::string*);
inline constexpr TextModelFactory entry{
    .storage = {"qwen35", "Qwen3.8-27B", "FP16", true, true, true, false, false,
                cli::KvCacheType::kKvarnK4V2, true, true, true},
    .native = {"config.json",
               [](const json::Value& config) {
                 return cli::HfTextModelType(config) == "qwen3_5_text";
               },
               models::qwen::OpenNativeMetadata},
    .options = {},
    .load_cpu = OpenCpu,
#if defined(ENGINE_ENABLE_HIP)
    .load = Open,
#endif
};
}  // namespace gufo::server::qwen_factory

#endif  // GUFO_MODELS_QWEN_TEXT_ENTRY_HPP_
