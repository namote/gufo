#pragma once

#include <map>

#include "src/core/adapt/abliteration.hpp"
#include "src/core/adapt/session_adaptation.hpp"
#include "src/core/chat/message.hpp"
#include "src/core/reasoning.hpp"

namespace gufo::sampling {
class JsonConstraint;
}

namespace gufo::server {

/// A request's dynamic abliteration (`abliteration` in its response): the
/// profiles detection turned ON, the detector scores and where it switched.
struct AbliterationReport {
  /// Every profile turned ON: the crossing ones and their companions.
  std::vector<std::string> triggered;
  /// The profiles whose detectors crossed.
  std::vector<std::string> crossed;
  /// Per dynamic profile: the score of the row that turned it ON, else of
  /// the last prompt row.
  std::vector<std::pair<std::string, float>> scores;
  /// Per dynamic profile: the largest score of any committed row.
  std::vector<std::pair<std::string, float>> max_scores;
  /// The first token position computed ON: 0 after a prefill detection
  /// (A2: the whole request ran ON), the switch point of a decode one;
  /// empty while OFF.
  std::optional<std::size_t> position;
  /// "prefill" or "decode"; empty while OFF.
  std::string phase;
  /// Prompt tokens prefilled again ON after a prefill detection (A2); the
  /// rest came from an ON checkpoint.
  std::size_t reprefill_tokens{0};
  /// Why a prefill detection did not readmit the request ON
  /// ("reprefill_cap"); empty otherwise.
  std::string skipped;
};

enum class OutputPhase : std::uint8_t {
  kAuto,
  kReasoning,
  kContent,
};

/// Most assistant-content tokens one `score_assistant` request may score.
inline constexpr std::size_t kMaxScoredTokens = 1024;

/// Loaded chat controls, independent of the name used to serve the model.
struct ChatCapabilities {
  bool structured_output{};
  bool stop_sequences{};
  bool can_disable_reasoning{true};
  std::vector<std::string> reasoning_efforts;
  std::string default_reasoning_effort;
};

struct ChatRequest {
  enum class ToolChoice : std::uint8_t {
    kAuto,
    kNone,
    kRequired,
  };

  ChatRequest() = default;
  explicit ChatRequest(std::vector<tokenization::ChatMessage> chat_messages)
      : messages(std::move(chat_messages)) {}

  std::vector<tokenization::ChatMessage> messages;
  std::optional<std::string> raw_prompt;
  std::vector<tokenization::ChatTool> tools;
  std::string client_id{"anonymous"};
  ToolChoice tool_choice{ToolChoice::kAuto};
  std::string forced_tool_name;
  /// Responses namespace of each flattened function, echoed on its calls.
  std::map<std::string, std::string> tool_namespaces;
  bool constrained_tools{false};
  bool parallel_tool_calls{true};
  ReasoningOptions reasoning;
  bool add_vision_id{false};
  /// Resume the final assistant turn; its text is part of the prompt.
  bool continue_final_message{false};
  bool continue_final_reasoning{false};
  [[nodiscard]] std::string_view ContinuationText() const {
    if (!continue_final_message || messages.empty())
      return {};
    return continue_final_reasoning ? messages.back().thought
                                    : messages.back().content;
  }
  /// Target-model execution transform, independent of sampling/thinking.
  bool abliteration{false};
  /// Whether the request carried an `abliteration` member: an explicit ON or
  /// OFF overrides dynamic detection.
  bool abliteration_specified{false};
  /// Per-request settings while `abliteration` is ON; empty members keep the
  /// profile defaults.
  adapt::AbliterationOverrides abliteration_overrides;
  /// Several profiles ON together (`abliteration.profile` an array): one
  /// entry per named profile with its own settings; empty for one profile,
  /// whose settings are `abliteration_overrides`.
  std::vector<adapt::AbliterationOverrides> abliteration_profiles;
  /// Stacked LoRA adapters (`lora`: loaded names with optional scales, in
  /// order); empty runs none. Their identity salts the cache keys.
  std::vector<adapt::LoraChoice> lora;
  /// Bypass prompt reuse for this request; its completed state may be retained.
  bool cache_prompt{true};
  /// False keeps this request's checkpoints out of the disk cache; it may
  /// still read existing disk checkpoints and use the RAM cache.
  bool cache_persist{true};
  /// Score the final assistant message's content token by token (teacher
  /// forcing) instead of generating; see score_assistant.hpp.
  bool score_assistant{false};
  /// With score_assistant: score only the first this many content tokens
  /// (1..kMaxScoredTokens); unset scores all of them.
  std::optional<std::size_t> score_max_tokens;
  /// With score_assistant: the scored content continues the scored message's
  /// reasoning_content inside the thinking block instead of answering after
  /// it (see score_assistant.hpp).
  bool score_reasoning{false};
  /// Optional streaming prompt progress; never changes prompt or cache
  /// identity.
  bool return_progress{false};
  std::vector<std::string> stop_sequences;
  std::shared_ptr<const sampling::JsonConstraint> response_format;
  std::string response_format_description;
};

}  // namespace gufo::server
