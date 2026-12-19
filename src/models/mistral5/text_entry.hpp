#ifndef GUFO_MODELS_MISTRAL5_TEXT_ENTRY_HPP_
#define GUFO_MODELS_MISTRAL5_TEXT_ENTRY_HPP_

#include "src/core/text/model_registry.hpp"
#include "src/models/mistral5/artifact.hpp"

namespace gufo::server::mistral5_factory {
bool Open(TextModelReader, const TextModelSpec&, LoadedTextModel&,
          std::string*);
/// Mistral 5 serves FP16 or symmetric KVarN K/V and FP32 recurrent state, with
/// MTP speculative decoding and continuation checkpoints (RAM and disk).
inline constexpr TextModelFactory entry{
    .storage = {models::mistral5::kArchitecture, "Mistral 5", "FP16", true,
                false, true, true, true, cli::KvCacheType::kFp16, true, false,
                false},
    .native = models::mistral5::kNativeArtifact,
#if defined(ENGINE_ENABLE_HIP)
    .load = Open,
#endif
};
}  // namespace gufo::server::mistral5_factory

#endif  // GUFO_MODELS_MISTRAL5_TEXT_ENTRY_HPP_
