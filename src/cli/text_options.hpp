#pragma once

#include "src/cli/arg_parser.hpp"
#include "src/core/text/model_registry.hpp"

namespace gufo::cli {

template<typename Count = std::uint32_t>
struct TextDraftOptions {
  std::string speculative_backend;
  std::string mtp_model_path;
  std::string dflash_model_path;
  std::string draft_policy;
  Count draft_tokens{core::speculative::kDefaultDraftTokens};
  Count min_draft_tokens{1};
};

inline void RegisterTextModelPath(ArgParser& parser, std::string& path) {
  parser.AddOption("-m", "--model", "PATH",
                   "Path to GGUF model file (required) or native model pack",
                   "Model", &path);
}

struct ServedTextModel {
  std::string path;
  std::vector<std::string> names;
};

inline void RegisterServedTextModels(ArgParser& parser,
                                     std::vector<ServedTextModel>& models) {
  parser.AddCustomOption(
      "-m", "--model", "PATH",
      "GGUF file or native pack (repeatable; load all before serving)", "Model",
      [&models](std::string_view, std::string_view path, std::string* error) {
        if (path.empty()) {
          *error = "--model <PATH> is required";
          return false;
        }
        if (models.empty() || !models.back().path.empty())
          models.emplace_back();
        models.back().path = path;
        return true;
      });
  parser.AddCustomOption(
      "", "--served-model-name", "ID",
      "API ID for the preceding --model (repeatable; the first "
      "is primary)",
      "Model",
      [&models](std::string_view, std::string_view value, std::string* err) {
        if (models.empty())
          models.emplace_back();
        auto& served_model_names = models.back().names;
        if (std::ranges::find(served_model_names, value) !=
            served_model_names.end()) {
          *err = "duplicate --served-model-name";
          return false;
        }
        if (!value.empty())
          served_model_names.emplace_back(value);
        return true;
      });
}

inline void RegisterVisionSidecar(ArgParser& parser, std::string& path) {
  parser.AddOption("", "--mmproj", "PATH",
                   "Vision sidecar (auto-discovered beside model)", "Model",
                   &path);
}

inline void RegisterYarn(ArgParser& parser, bool& enabled) {
  parser.AddFlag("", "--enable-yarn",
                 "Enable static YaRN for context beyond the native limit; it "
                 "applies to every request",
                 "Model", &enabled);
}

inline void RegisterTimingOutput(ArgParser& parser, bool& verbose) {
  parser.AddFlag("-v", "--verbose",
                 "Print detailed timing, latency breakdown, and tok/s metrics",
                 "General", &verbose);
}

template<typename T>
void RegisterMaxTokens(ArgParser& parser, T& limit, std::string_view group,
                       std::string_view help) {
  parser.AddOption("-n", "--max-tokens", "N", help, group, &limit);
}

inline void RegisterReasoningOptions(ArgParser& parser, std::string& mode,
                                     std::string& effort, std::string& preserve,
                                     std::string_view group) {
  parser.AddOption("", "--think", "MODE",
                   "Reasoning mode: on, off, or auto (default: model)", group,
                   &mode);
  parser.AddOption("", "--reasoning-effort", "LEVEL",
                   "Effort: auto, minimal, low, medium, high, xhigh, or max",
                   group, &effort);
  parser.AddOption("", "--preserve-thinking", "MODE",
                   "Replay prior reasoning: on, off, or auto", group,
                   &preserve);
}

template<class Set>
void RegisterModelOption(ArgParser& parser,
                         const server::TextModelOption& option, Set set) {
  parser.AddCustomOption(
      "", option.flag, option.metavar, option.help, "Model",
      [&option, set](std::string_view, std::string_view value,
                     std::string* error) {
        if (!option.accepts(value)) {
          if (error)
            *error = option.invalid_value;
          return false;
        }
        set(value);
        return true;
      });
}

inline void RegisterModelOptions(ArgParser& parser,
                                 std::map<std::string, std::string>& values) {
  for (const auto& entry : server::TextModelEntries())
    for (const auto& option : entry.options)
      RegisterModelOption(
          parser, option,
          [&values, flag = option.flag](std::string_view value) {
            values[std::string(flag.substr(2))] = value;
          });
}

inline server::TextSpeculativeConfig StandaloneDraft(
    const TextDraftOptions<>& options) {
  server::TextSpeculativeConfig draft;
  if (options.speculative_backend == "mtp") {
    draft.backend = server::TextSpeculativeBackend::kMtp;
    draft.draft_model_path = options.mtp_model_path;
  } else if (options.speculative_backend == "dflash2") {
    draft.backend = server::TextSpeculativeBackend::kDFlash;
    draft.draft_model_path = options.dflash_model_path;
  }
  draft.width_mode = core::speculative::ParseWidthMode(options.draft_policy);
  draft.max_draft_tokens = options.draft_tokens;
  draft.min_draft_tokens = options.min_draft_tokens;
  return draft;
}

enum class DraftCommand { kBench, kPrompt, kServe };

template<typename Count>
void RegisterDraftOptions(ArgParser& parser, TextDraftOptions<Count>& opt,
                          DraftCommand command) {
  const bool serving = command == DraftCommand::kServe;
  parser.AddCustomOption(
      "", "--speculative", "MODE",
      serving ? "HTTP draft backend: dflash2, mtp, or off"
              : "Draft backend: dflash2, mtp, or off",
      "Speculative",
      [&opt, serving](std::string_view, std::string_view value,
                      std::string* error) {
        if (serving || value == "dflash2" || value == "mtp") {
          opt.speculative_backend = value;
        } else if (value == "off") {
          opt.speculative_backend.clear();
        } else {
          if (error)
            *error = "Unknown speculative backend: " + std::string(value);
          return false;
        }
        return true;
      });
  parser.AddOption("", "--dflash-model", "PATH",
                   "DFlash2 drafter GGUF or supported HF checkpoint",
                   "Speculative", &opt.dflash_model_path);
  parser.AddOption("", "--draft-policy", "POLICY",
                   "Draft length: fixed or adaptive (default: adaptive)",
                   "Speculative", &opt.draft_policy);
  parser.AddOption("", "--mtp-model", "PATH", "MTP draft head GGUF file",
                   "Speculative", &opt.mtp_model_path);
  const auto count_option = [&](std::string_view short_name,
                                std::string_view flag, std::string_view help,
                                Count& target) {
    if (serving) {
      parser.AddOption(short_name, flag, "N", help, "Speculative", &target);
      return;
    }
    parser.AddCustomOption(
        short_name, flag, "N", help, "Speculative",
        [flag, &target, command](std::string_view, std::string_view value,
                                 std::string* error) {
          Count count = 0;
          const auto [ptr, ec] =
              std::from_chars(value.data(), value.data() + value.size(), count);
          if (ec == std::errc{} && ptr == value.data() + value.size() &&
              count > 0) {
            target = count;
            return true;
          }
          if (error) {
            *error = command == DraftCommand::kBench
                         ? "Invalid argument for " + std::string(flag)
                         : "Invalid integer for " +
                               std::string(flag.substr(2)) + ": " +
                               std::string(value);
          }
          return false;
        });
  };
  count_option(command == DraftCommand::kBench ? "" : "-d", "--draft-tokens",
               "Maximum model draft tokens per step (default: 7)",
               opt.draft_tokens);
  count_option("", "--min-draft-tokens", "Adaptive draft floor (default: 1)",
               opt.min_draft_tokens);
}

}  // namespace gufo::cli
