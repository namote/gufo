#include "src/cli/bench/bench.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/arg_parser.hpp"
#include "src/cli/lora_option.hpp"
#include "src/cli/sampling_options.hpp"
#include "src/core/text/model_load.hpp"

namespace gufo::cli {

namespace {

void PrintModelLoadTime(std::chrono::steady_clock::time_point start,
                        bool success = true) {
  const double load_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  auto& output = success ? std::cout : std::cerr;
  output << "[Model Load]: " << load_seconds << " s";
  if (!success) {
    output << " (failed)";
  }
  output << '\n';
}

std::optional<std::vector<std::size_t>> ParseCommaSeparatedSizes(
    std::string_view text, bool keep_zero = false) {
  if (text.empty() || text.back() == ',')
    return std::nullopt;
  std::vector<std::size_t> result;
  for (std::size_t start = 0; start < text.size();) {
    const auto comma = text.find(',', start);
    const auto end = comma == std::string_view::npos ? text.size() : comma;
    const auto part = text.substr(start, end - start);
    std::size_t value = 0;
    const auto [ptr, ec] =
        std::from_chars(part.data(), part.data() + part.size(), value);
    if (ec != std::errc{} || ptr != part.data() + part.size())
      return std::nullopt;
    if (value != 0 || keep_zero)
      result.push_back(value);
    start = end + 1;
  }
  return result;
}

void RegisterBenchOptions(ArgParser& parser, BenchOptions& opt,
                          bool& explicit_p, bool& explicit_n) {
  RegisterTextModelPath(parser, opt.model_path);

  parser.AddCustomOption(
      "-p", "--n-prompt", "n,n,...",
      "Prompt token lengths to benchmark (default: 2048)", "Workload",
      [&opt, &explicit_p](std::string_view flag, std::string_view val,
                          std::string* error) -> bool {
        auto sizes = ParseCommaSeparatedSizes(val);
        if (!sizes) {
          if (error)
            *error = "Invalid token counts for " + std::string(flag);
          return false;
        }
        opt.n_prompts = std::move(*sizes);
        explicit_p = true;
        return true;
      });

  parser.AddCustomOption(
      "-n", "--n-gen", "n,n,...",
      "Number of text generation tokens to benchmark (default: 128)",
      "Workload",
      [&opt, &explicit_n](std::string_view flag, std::string_view val,
                          std::string* error) -> bool {
        auto sizes = ParseCommaSeparatedSizes(val);
        if (!sizes) {
          if (error)
            *error = "Invalid token counts for " + std::string(flag);
          return false;
        }
        opt.n_gens = std::move(*sizes);
        explicit_n = true;
        return true;
      });

  parser.AddCustomOption(
      "-d", "--n-depth", "n,n,...",
      "Context depths prepared before timed region (default: 0)", "Workload",
      [&opt](std::string_view flag_name, std::string_view val,
             std::string* err) -> bool {
        auto sizes = ParseCommaSeparatedSizes(val, true);
        if (!sizes) {
          if (err != nullptr) {
            *err = "Invalid argument for " + std::string(flag_name);
          }
          return false;
        }
        opt.n_depths = std::move(*sizes);
        return true;
      });

  parser.AddOption(
      "-r", "--repetitions", "N",
      "Repetitions per test point for variance reduction (default: 1)",
      "Workload", &opt.repetitions);

  parser.AddCustomOption(
      "", "--validate-prefill", "N",
      "Compare batched prefill logits against sequential reference",
      "Validation",
      [&opt](std::string_view, std::string_view val, std::string* err) -> bool {
        std::size_t num = 0;
        const auto [ptr, ec] =
            std::from_chars(val.data(), val.data() + val.size(), num);
        if (ec != std::errc{} || ptr != val.data() + val.size() || num == 0) {
          if (err != nullptr) {
            *err = "Invalid argument for --validate-prefill";
          }
          return false;
        }
        opt.validate_prefill_tokens = num;
        return true;
      });

  RegisterDraftOptions(parser, opt, DraftCommand::kBench);
  RegisterSamplingOptions(parser, &opt.sampling, "Sampling", false);
  RegisterYarn(parser, opt.enable_yarn);
  RegisterKvCacheTypeOption(parser, &opt.kv_cache_type, "Model");
  RegisterRecurrentStateOption(parser, &opt.recurrent_state, "Model");
  RegisterModelOptions(parser, opt.model_options);
  RegisterLoraOption(parser, &opt.lora, "Model");
  RegisterTimingOutput(parser, opt.verbose);

  parser.SetPositionalHandler(
      [&opt](std::string_view arg, std::string*) -> bool {
        opt.model_path = std::string(arg);
        return true;
      });
}

}  // namespace

void PrintBenchHelp(std::string_view program_name) {
  BenchOptions opt;
  bool explicit_p = false;
  bool explicit_n = false;
  ArgParser parser(
      std::string(program_name) + " bench",
      "Benchmark prompt processing (pp) and token generation (tg) throughput.");
  RegisterBenchOptions(parser, opt, explicit_p, explicit_n);
  parser.PrintHelp();
}

std::optional<BenchOptions> ParseBenchOptions(std::span<const char* const> args,
                                              std::string* error_msg) {
  BenchOptions opt;
  bool explicit_p = false;
  bool explicit_n = false;

  gufo::cli::ArgParser parser(
      "gufo bench",
      "Benchmark prompt processing (pp) and token generation (tg) "
      "throughput.");
  RegisterBenchOptions(parser, opt, explicit_p, explicit_n);

  if (!parser.Parse(args, error_msg)) {
    return std::nullopt;
  }
  if (parser.IsHelpRequested()) {
    return std::nullopt;
  }

  if (explicit_p && !explicit_n) {
    opt.n_gens.clear();
  } else if (!explicit_p && explicit_n) {
    opt.n_prompts.clear();
  }

  if (opt.repetitions == 0 || (opt.n_prompts.empty() && opt.n_gens.empty() &&
                               opt.validate_prefill_tokens == 0)) {
    if (error_msg)
      *error_msg =
          "Benchmark needs positive repetitions and at least one workload";
    return std::nullopt;
  }

  if (opt.draft_tokens == 0 || opt.min_draft_tokens == 0 ||
      opt.min_draft_tokens > opt.draft_tokens) {
    if (error_msg != nullptr) {
      *error_msg = "min-draft-tokens cannot exceed draft-tokens";
    }
    return std::nullopt;
  }
  try {
    opt.sampling.Validate();
    if (opt.sampling.seed < 0) {
      throw std::invalid_argument("benchmark seed must be non-negative");
    }
  } catch (const std::invalid_argument& error) {
    if (error_msg)
      *error_msg = error.what();
    return std::nullopt;
  }
  if (!opt.draft_policy.empty() &&
      ((opt.draft_policy != "fixed" && opt.draft_policy != "adaptive") ||
       (opt.speculative_backend != "dflash2" &&
        opt.speculative_backend != "mtp"))) {
    if (error_msg != nullptr)
      *error_msg =
          "--draft-policy requires a speculative backend and fixed or adaptive";
    return std::nullopt;
  }
  if (opt.min_draft_tokens != 1 && opt.speculative_backend == "dflash2") {
    if (error_msg != nullptr)
      *error_msg =
          "DFlash2 requires --min-draft-tokens 1; bound blocks with "
          "--draft-tokens";
    return std::nullopt;
  }

  return opt;
}

int RunBench(std::span<const char* const> args) {
  std::string parse_err;
  const auto opt_res = ParseBenchOptions(args, &parse_err);
  if (!opt_res.has_value()) {
    if (!parse_err.empty()) {
      std::cerr << "Error: " << parse_err << "\n";
      PrintBenchHelp("gufo");
      return 2;
    }
    PrintBenchHelp("gufo");
    return 0;
  }

  const auto& opt = *opt_res;
  if (opt.model_path.empty()) {
    std::cerr << "Error: --model <PATH> is required\n";
    return 2;
  }

  const auto model_load_start = std::chrono::steady_clock::now();
  std::string err;
  try {
    server::TextModelSpec spec{.path = opt.model_path,
                               .max_context = opt.Context(false),
                               .speculative_config = StandaloneDraft(opt),
                               .enable_yarn = opt.enable_yarn,
                               .kv_cache_type = opt.kv_cache_type,
                               .recurrent_state = opt.recurrent_state,
                               .model_options = opt.model_options,
                               .lora = opt.lora,
                               .standalone = true,
                               .benchmark = opt};
    server::LoadedTextModel model;
    if (!server::LoadTextModel(spec, model, &err)) {
      PrintModelLoadTime(model_load_start, false);
      std::cerr << "Error: " << err << '\n';
      return 1;
    }
    if (!model.benchmark)
      throw std::invalid_argument("model has no standalone benchmark workload");
    PrintModelLoadTime(model_load_start);
    return model.benchmark();
  } catch (const std::exception& e) {
    std::cerr << "Benchmark failed: " << e.what() << '\n';
    return 1;
  }
}

}  // namespace gufo::cli
