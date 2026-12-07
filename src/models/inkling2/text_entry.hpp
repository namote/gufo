#ifndef GUFO_MODELS_INKLING2_TEXT_ENTRY_HPP_
#define GUFO_MODELS_INKLING2_TEXT_ENTRY_HPP_

#include "src/core/text/model_registry.hpp"
#include "src/models/inkling2/model_option.hpp"

namespace gufo::server::inkling2_factory {
extern const tokenization::BlockToolDialect block_tool_dialect;
bool Open(TextModelReader, const TextModelSpec&, LoadedTextModel&,
          std::string*);
inline constexpr TextModelFactory entry{
    .storage = {"inkling2_loop", "Inkling 2 Mini", "FP16", true, true, true,
                true, false, cli::KvCacheType::kKvarnK6V6, false, false, false},
    .native_type = "",
    .options = std::span(&models::inkling2::kDensePrecisionOption, 1),
    .allow_unsized = true,
    .block_tool_dialect = &block_tool_dialect,
#if defined(ENGINE_ENABLE_HIP)
    .load = Open,
#endif
};
}  // namespace gufo::server::inkling2_factory

#endif  // GUFO_MODELS_INKLING2_TEXT_ENTRY_HPP_
