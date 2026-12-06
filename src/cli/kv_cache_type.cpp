#include "src/cli/kv_cache_type.hpp"

#include <stdexcept>

namespace gufo::cli {
void RegisterKvCacheTypeOption(ArgParser& parser,
                               std::optional<KvCacheType>* target,
                               std::string_view group) {
  parser.AddCustomOption(
      "", "--kv-cache-type", "TYPE",
      "Attention KV storage: fp16, kvarn-k4v2, kvarn-k4v4, kvarn-k6v6 or "
      "kvarn-k8v8 (default and supported formats depend on the model)",
      group,
      [target](std::string_view, std::string_view value, std::string* error) {
        const auto type = ParseKvCacheType(value);
        if (!type) {
          if (error != nullptr)
            *error =
                "--kv-cache-type must be fp16, kvarn-k4v2, kvarn-k4v4, "
                "kvarn-k6v6 or kvarn-k8v8";
          return false;
        }
        *target = type;
        return true;
      });
}

void RegisterRecurrentStateOption(ArgParser& parser,
                                  std::optional<RecurrentStateType>* target,
                                  std::string_view group) {
  parser.AddCustomOption(
      "", "--recurrent-state", "TYPE",
      "GDN/DeltaNet recurrent state storage: fp32, fp16 or bf16 where "
      "supported "
      "(default: fp32)",
      group,
      [target](std::string_view, std::string_view value, std::string* error) {
        const auto type = ParseRecurrentState(value);
        if (!type) {
          if (error != nullptr)
            *error = "--recurrent-state must be fp32, fp16 or bf16";
          return false;
        }
        *target = type;
        return true;
      });
}

}  // namespace gufo::cli
