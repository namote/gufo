#ifndef GUFO_CLI_LORA_OPTION_HPP_
#define GUFO_CLI_LORA_OPTION_HPP_

#include <string>
#include <string_view>
#include <vector>

#include "src/cli/arg_parser.hpp"
#include "src/core/adapt/session_adaptation.hpp"

namespace gufo::cli {

/// Registers `--lora name=path[:scale]` (repeatable): a llama.cpp GGUF LoRA
/// or a PEFT adapter directory loaded under `name`; `scale` (default 1) is
/// its default run-time scale. Models without LoRA support reject it.
inline void RegisterLoraOption(ArgParser& parser,
                               std::vector<adapt::LoraSpec>* target,
                               std::string_view group) {
  parser.AddCustomOption(
      "", "--lora", "NAME=PATH[:SCALE]",
      "Load a LoRA adapter (llama.cpp GGUF or PEFT directory) under NAME, "
      "selectable per request by the 'lora' field (repeatable)",
      group,
      [target](std::string_view, std::string_view value, std::string* error) {
        auto spec = adapt::ParseLoraSpec(value, error);
        if (!spec)
          return false;
        target->push_back(std::move(*spec));
        return true;
      });
}

}  // namespace gufo::cli

#endif  // GUFO_CLI_LORA_OPTION_HPP_
