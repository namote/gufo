#ifndef GUFO_CLI_BENCH_HPP_
#define GUFO_CLI_BENCH_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/kv_cache_type.hpp"
#include "src/cli/text_options.hpp"
#include "src/core/adapt/session_adaptation.hpp"
#include "src/core/sampling.hpp"
#include "src/core/text/benchmark.hpp"

namespace gufo::cli {

struct BenchOptions : TextDraftOptions<>, bench::Workload {
  std::string model_path;
  bool enable_yarn{false};
  // Empty: the model default.
  std::optional<KvCacheType> kv_cache_type;
  std::optional<RecurrentStateType> recurrent_state;
  std::map<std::string, std::string> model_options;
  std::vector<adapt::LoraSpec> lora;
};

void PrintBenchHelp(std::string_view program_name);
std::optional<BenchOptions> ParseBenchOptions(std::span<const char* const> args,
                                              std::string* error_msg = nullptr);
int RunBench(std::span<const char* const> args);

}  // namespace gufo::cli

#endif  // GUFO_CLI_BENCH_HPP_
