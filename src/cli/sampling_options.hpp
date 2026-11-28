#ifndef GUFO_CLI_SAMPLING_OPTIONS_HPP_
#define GUFO_CLI_SAMPLING_OPTIONS_HPP_

#include <stdexcept>
#include <string>
#include <string_view>

#include "src/cli/arg_parser.hpp"
#include "src/core/sampling.hpp"
#include "src/core/text_sampling_defaults.hpp"

namespace gufo::cli {

inline sampling::SamplingOverrides SamplingOptionsSupplied(
    const ArgParser& parser) {
  return {
      parser.WasSupplied("--temperature"),
      parser.WasSupplied("--top-k"),
      parser.WasSupplied("--top-p"),
      parser.WasSupplied("--min-p"),
      parser.WasSupplied("--min-keep"),
      parser.WasSupplied("--seed"),
      parser.WasSupplied("--repeat-penalty"),
      parser.WasSupplied("--repeat-last-n"),
      parser.WasSupplied("--frequency-penalty"),
      parser.WasSupplied("--presence-penalty"),
  };
}

/// Registers the complete model-independent sampling control surface.
///
/// New text-generation CLIs should use this helper instead of defining a
/// model-specific subset. Short aliases can be disabled when a parent command
/// already owns -t or -s.
inline void RegisterSamplingOptions(ArgParser& parser,
                                    sampling::SamplingConfig* config,
                                    std::string_view group = "Sampling",
                                    bool register_short_aliases = true,
                                    bool model_defaults = false) {
  if (config == nullptr) {
    throw std::invalid_argument("sampling CLI config must not be null");
  }
  parser.AddOption(
      register_short_aliases ? "-t" : "", "--temperature", "T",
      model_defaults
          ? "Randomness scale; 0 selects greedy (default: model/thinking "
            "preset)"
          : "Randomness scale; 0.0 selects greedy argmax (default: 0.0)",
      group, &config->temperature);
  parser.AddOption(
      "", "--top-k", "K",
      model_defaults
          ? "Highest-logit token limit; 0 disables (default: model preset)"
          : "Keep only the K highest-logit tokens (default: 0 = disabled)",
      group, &config->top_k);
  parser.AddOption(
      "", "--top-p", "P",
      model_defaults
          ? "Cumulative probability cutoff (default: model/thinking preset)"
          : "Keep the smallest token set whose cumulative probability reaches "
            "P "
            "(default: 1.0 = disabled)",
      group, &config->top_p);
  parser.AddOption(
      "", "--min-p", "P",
      "Keep tokens with probability at least P times the best token "
      "(default: 0.0 = disabled)",
      group, &config->min_p);
  parser.AddOption("", "--min-keep", "N",
                   "Minimum candidates retained by enabled sampling filters "
                   "(default: 0)",
                   group, &config->min_keep);
  parser.AddOption(
      register_short_aliases ? "-s" : "", "--seed", "N",
      "RNG seed for reproducible generation (default: -1 = random)", group,
      &config->seed);
  parser.AddOption("", "--repeat-penalty", "N",
                   "Multiplicative penalty for recently used tokens "
                   "(default: 1.0 = disabled)",
                   group, &config->repeat_penalty);
  parser.AddOption("", "--repeat-last-n", "N",
                   "Trailing token window used by repetition penalties "
                   "(default: 64; 0 = disabled)",
                   group, &config->repeat_last_n);
  parser.AddOption(
      "", "--frequency-penalty", "N",
      "Penalty multiplied by each token's generated occurrence count "
      "(default: 0.0 = disabled)",
      group, &config->frequency_penalty);
  parser.AddOption(
      "", "--presence-penalty", "N",
      model_defaults
          ? "Generated-token presence penalty (default: model/thinking preset)"
          : "One-time penalty for tokens already generated in this response "
            "(default: 0.0 = disabled)",
      group, &config->presence_penalty);
}

/// The serve-only Han-script scale and its scope. It needs a model's Han token
/// set, which only the Qwen server runners build (SamplingConfig::han_tokens).
inline void RegisterHanScaleOption(ArgParser& parser,
                                   sampling::SamplingConfig* config,
                                   std::string_view group = "Sampling") {
  if (config == nullptr) {
    throw std::invalid_argument("sampling CLI config must not be null");
  }
  parser.AddOption(
      "", "--han-scale", "X",
      "Multiply the probability of tokens that write CJK ideographs (Han) "
      "by X in (0, 1]; Qwen 27B and Flash-Next (default: 1.0 = disabled)",
      group, &config->han_scale);
  parser.AddCustomOption(
      "", "--han-scale-scope", "SCOPE",
      "Where --han-scale applies: all (every token) or answer (none while "
      "the reply reasons, before </think>) (default: all)",
      group,
      [config](std::string_view flag, std::string_view value,
               std::string* error) {
        const auto scope = sampling::ParseHanScaleScope(value);
        if (!scope) {
          if (error != nullptr)
            *error = "Invalid value for " + std::string(flag) + ": " +
                     std::string(value) + " (expected all or answer)";
          return false;
        }
        config->han_scale_scope = *scope;
        return true;
      });
}

/// The serve-only typical acceptance of sampled Flash-Next MTP and Inkling
/// DSpark drafts (SamplingConfig::typical_acceptance). Off keeps the exact
/// rule.
inline void RegisterTypicalAcceptanceOption(
    ArgParser& parser, sampling::SamplingConfig* config,
    std::string_view group = "Sampling") {
  if (config == nullptr) {
    throw std::invalid_argument("sampling CLI config must not be null");
  }
  parser.AddCustomOption(
      "", "--typical-acceptance", "MODE",
      "Sampled speculative decoding also keeps typical rejected drafts "
      "after the reply's thinking: faster, but outputs no longer follow the "
      "exact sampling distribution (Flash-Next MTP, Inkling DSpark): on or "
      "off (default: off)",
      group,
      [config](std::string_view, std::string_view value, std::string* error) {
        if (value == "on" || value == "off") {
          config->typical_acceptance = value == "on";
          return true;
        }
        if (error != nullptr)
          *error = "--typical-acceptance must be on or off";
        return false;
      });
}

/// The serve-only loop guard (SamplingConfig::loop_guard). Detection and its
/// log line run either way; this chooses whether the server acts.
inline void RegisterLoopGuardOption(ArgParser& parser,
                                    sampling::SamplingConfig* config,
                                    std::string_view group = "Sampling") {
  if (config == nullptr) {
    throw std::invalid_argument("sampling CLI config must not be null");
  }
  parser.AddCustomOption(
      "", "--loop-guard", "MODE",
      "On a detected generation loop, close an open thinking block or end "
      "the answer (finish reason loop_detected); loops are logged either "
      "way: on or off (default: off)",
      group,
      [config](std::string_view, std::string_view value, std::string* error) {
        if (value == "on" || value == "off") {
          config->loop_guard = value == "on";
          return true;
        }
        if (error != nullptr)
          *error = "--loop-guard must be on or off";
        return false;
      });
}

}  // namespace gufo::cli

#endif  // GUFO_CLI_SAMPLING_OPTIONS_HPP_
