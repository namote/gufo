#ifndef GUFO_CLI_PROMPT_HPP_
#define GUFO_CLI_PROMPT_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/kv_cache_type.hpp"
#include "src/core/adapt/session_adaptation.hpp"
#include "src/core/sampling.hpp"
#include "src/core/text_sampling_defaults.hpp"
#include "src/models/qwen4exp/hc_mode.hpp"

namespace gufo::cli {

/// Options for `gufo prompt` and `gufo chat` execution.
struct PromptOptions {
  std::string model_path;
  std::string vision_model_path;
  std::vector<std::string> image_paths;
  bool add_vision_id{false};
  std::string prompt_text;
  std::string prompt_file;
  std::string system_prompt;
  std::size_t max_tokens = 128;
  sampling::SamplingConfig sampling;
  sampling::SamplingOverrides sampling_supplied;
  std::string reasoning_mode = "auto";
  std::string reasoning_effort = "auto";
  std::string preserve_thinking = "auto";
  bool display_prompt = true;
  bool use_chat_template = true;
  bool verbose = false;
  bool force_cpu = false;
  std::string speculative_backend;
  std::string mtp_model_path;
  std::string dflash_model_path;
  std::string draft_policy;
  std::uint32_t draft_tokens = 7;
  std::uint32_t min_draft_tokens = 1;
  // Empty: the model default.
  std::optional<KvCacheType> kv_cache_type;
  // Flash-Next `--hc-mode`; empty: fp16. Other models reject a value.
  std::optional<models::qwen4exp::HcMode> hc_mode;
  // Flash-Next `--lora name=path[:scale]`: every adapter stacks on the
  // session at its scale. Other models reject it.
  std::vector<adapt::LoraSpec> lora;
};

/// Prints help for `gufo prompt`.
void PrintPromptHelp(std::string_view program_name);

/// Prints help for `gufo chat`.
void PrintChatHelp(std::string_view program_name);

/// Parses command line options for `gufo prompt`.
[[nodiscard]] std::optional<PromptOptions> ParsePromptOptions(
    std::span<const char* const> args, std::string* error_msg = nullptr);

/// Executes the prompt CLI workflow.
[[nodiscard]] int RunPrompt(std::span<const char* const> args);

/// Executes the interactive multi-turn terminal chat workflow.
[[nodiscard]] int RunChat(std::span<const char* const> args);

}  // namespace gufo::cli

#endif  // GUFO_CLI_PROMPT_HPP_
