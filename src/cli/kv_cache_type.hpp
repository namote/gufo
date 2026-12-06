#ifndef GUFO_CLI_KV_CACHE_TYPE_HPP_
#define GUFO_CLI_KV_CACHE_TYPE_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "src/cli/arg_parser.hpp"
#include "src/core/text/storage.hpp"

namespace gufo::cli {

/// Registers `--kv-cache-type`; an absent option leaves `*target` empty so
/// the model default applies.
void RegisterKvCacheTypeOption(ArgParser& parser,
                               std::optional<KvCacheType>* target,
                               std::string_view group);

/// Registers `--recurrent-state` (GDN/DeltaNet state storage); an absent
/// option leaves `*target` empty, which stores fp32.
void RegisterRecurrentStateOption(ArgParser& parser,
                                  std::optional<RecurrentStateType>* target,
                                  std::string_view group);

}  // namespace gufo::cli

#endif  // GUFO_CLI_KV_CACHE_TYPE_HPP_
