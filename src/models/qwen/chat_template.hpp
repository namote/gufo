#ifndef GUFO_TOKENIZATION_QWEN_CHAT_TEMPLATE_HPP_
#define GUFO_TOKENIZATION_QWEN_CHAT_TEMPLATE_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/reasoning.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace gufo::tokenization {

/// Chat message roles supported by the Qwen chat template.
enum class ChatRole : std::uint8_t {
  kSystem = 0,
  kDeveloper = 1,
  kUser = 2,
  kAssistant = 3,
  kTool = 4,
};

[[nodiscard]] constexpr std::string_view ToString(ChatRole role) noexcept {
  switch (role) {
    case ChatRole::kSystem:
    case ChatRole::kDeveloper:
      return "system";
    case ChatRole::kUser:
      return "user";
    case ChatRole::kAssistant:
      return "assistant";
    case ChatRole::kTool:
      return "tool";
  }
  return "user";
}

/// A structured input message for chat formatting.
struct ChatMessage {
  ChatMessage() = default;
  ChatMessage(ChatRole message_role, std::string message_content,
              std::string message_name = {}, std::string message_thought = {})
      : role(message_role),
        content(std::move(message_content)),
        name(std::move(message_name)),
        thought(std::move(message_thought)) {}

  ChatRole role{ChatRole::kUser};
  std::string content;
  /// Internal server-authored instructions following system/developer content.
  /// These bytes are template framing, never supplied by the HTTP message API.
  std::string framing_suffix;
  std::string name;     ///< Optional function/tool name
  std::string thought;  ///< Optional thinking/reasoning prefix
  std::string tool_call_id;
  /// `kLow` fits the resized image within 512 pixels per side unless the
  /// model's minimum size is larger; the other OpenAI `image_url.detail`
  /// values behave as `kAuto`.
  enum class ImageDetail : std::uint8_t { kAuto, kLow };
  struct ImagePart {
    /// Insert an image before this byte of content. Equal offsets preserve
    /// input order; image-only messages use offset zero.
    std::size_t offset{0};
    std::shared_ptr<const std::vector<std::uint8_t>> bytes;
    ImageDetail detail{ImageDetail::kAuto};
  };
  std::vector<ImagePart> images;

  struct ToolArgument {
    std::string name;
    std::string value;
    bool is_string{true};
  };

  struct ToolCall {
    std::string id;
    std::string name;
    std::vector<ToolArgument> arguments;
  };

  std::vector<ToolCall> tool_calls;

  /// The text and thought parts in the order the client sent them (upstream
  /// #1427): a text part ends at `end` bytes of `content`, a thought part at
  /// `end` bytes of `thought`. Request parsers record one per content-array
  /// part; `content` and `thought` still hold the parts joined, so renderers
  /// that know one thought before the text (Qwen, DeepSeek) ignore this.
  /// OrderedParts() says whether the order says more than that legacy shape.
  struct Part {
    bool thought{false};
    std::size_t end{0};

    friend bool operator==(const Part&, const Part&) = default;
  };
  std::vector<Part> parts;

  /// Appends one text part.
  void AppendTextPart(std::string_view text) {
    content.append(text);
    parts.push_back({.thought = false, .end = content.size()});
  }
  /// Appends one thought part.
  void AppendThoughtPart(std::string_view text) {
    thought.append(text);
    parts.push_back({.thought = true, .end = thought.size()});
  }
  /// Gives the message the parts of its legacy shape (its thought, then its
  /// text) unless it records them already.
  void LegacyParts() {
    if (!parts.empty())
      return;
    if (!thought.empty())
      parts.push_back({.thought = true, .end = thought.size()});
    if (!content.empty())
      parts.push_back({.thought = false, .end = content.size()});
  }
  /// Whether `parts` say more than a thought before the text, each one part
  /// at most (several text parts, or a thought after text), and still cover
  /// `content` and `thought` exactly: ends grow, each kind's last end is its
  /// string's size, and a non-empty string has parts. A message edited after
  /// parsing so that its parts no longer cover it reads as the legacy shape.
  [[nodiscard]] bool OrderedParts() const {
    const bool legacy =
        parts.size() < 2 ||
        (parts.size() == 2 && parts[0].thought && !parts[1].thought);
    if (legacy)
      return false;
    std::size_t text_end = 0, thought_end = 0;
    bool any_text = false, any_thought = false;
    for (const auto& part : parts) {
      auto& at = part.thought ? thought_end : text_end;
      const auto size = part.thought ? thought.size() : content.size();
      if (part.end < at || part.end > size)
        return false;
      at = part.end;
      (part.thought ? any_thought : any_text) = true;
    }
    return text_end == content.size() && thought_end == thought.size() &&
           (any_text || content.empty()) && (any_thought || thought.empty());
  }
};

struct ChatTool {
  std::string name;
  std::string description;
  std::string parameters_json{"{}"};
  /// Complete validated HTTP tool object, preserving field order/extensions.
  std::string definition_json;
};

/// The literals that frame a native Qwen tool call. QwenChatTemplate renders
/// historical calls with these, and ScanQwenToolCall reads the same bytes
/// back, so the wire format cannot change in one direction only (#290).
struct QwenToolSyntax {
  static constexpr std::string_view kCallOpen = "<tool_call>";
  static constexpr std::string_view kCallClose = "</tool_call>";
  static constexpr std::string_view kFunctionOpen = "<function=";
  static constexpr std::string_view kFunctionClose = "</function>";
  static constexpr std::string_view kParameterOpen = "<parameter=";
  static constexpr std::string_view kParameterClose = "</parameter>";
  /// The exact canonical opener the renderer writes. Requests constrained to
  /// the native dialect admit this spelling as an implicit reasoning boundary.
  static constexpr std::string_view kNativeCallOpen = "<tool_call>\n<function=";
};

/// One parameter exactly as the model wrote it, before the API surface decides
/// whether it is a string or JSON.
struct QwenToolCallParameter {
  std::string name;    ///< Spelled between "<parameter=" and ">".
  std::string value;   ///< Canonical framing newlines removed; all else kept.
  bool framed{false};  ///< The opening newline frame was present.
  /// Bytes of the scanned text consumed through this parameter. Recovery
  /// resumes here when the API surface rejects this parameter.
  std::size_t progress{0};
};

/// One call exactly as written, before schema interpretation.
struct QwenToolCallSyntax {
  std::string name;
  std::vector<QwenToolCallParameter> parameters;
  /// The parameter whose value ran to the end of the scan without a closing
  /// delimiter. `value` holds back a possible partial closing delimiter.
  std::optional<QwenToolCallParameter> unfinished;
  /// False for the "<tool_call>{json}</tool_call>" compatibility form.
  bool native{true};
  /// Payload of a JSON-form call whose closing envelope was found.
  std::string json_payload;
  /// Opened as the canonical QwenToolSyntax::kNativeCallOpen form.
  bool canonical_header{false};
  /// Both closing tags and every parameter delimiter were present.
  bool complete{false};
};

/// One scan step over a response. The caller keeps quote state and schema
/// interpretation; this result carries only the dialect bytes.
struct QwenToolCallScan {
  bool matched{false};  ///< `text` begins with QwenToolSyntax::kCallOpen.
  /// Bytes of `text` consumed before scanning resumes when the call is not
  /// accepted into the API output.
  std::size_t progress{0};
  /// Bytes of `text` belonging to a complete envelope.
  std::size_t end{0};
  std::optional<QwenToolCallSyntax> call;  ///< Absent when nothing parsed.
};

/// Scans the Qwen call beginning at `text[0]`, if any. Schema interpretation,
/// argument coercion and OpenAI shaping stay with the API surface.
[[nodiscard]] QwenToolCallScan ScanQwenToolCall(std::string_view text);

/// Which compiled prompt formatter renders a conversation. Qwen3.8 is the
/// default and the only one that existed before Qwen4; Qwen4 follows the
/// official encoding_qwen4.py reference (see chat_template_qwen4.cpp).
enum class ChatTemplateFamily : std::uint8_t {
  kQwen38,
  kQwen4,
};

/// Qwen3.8 renders kLow/kMedium/kXHigh. Qwen4 renders kLow/kHigh/kXHigh and
/// treats kMedium as kHigh; its "off" is `enable_thinking == false`.
enum class QwenReasoningEffort : std::uint8_t {
  kLow,
  kMedium,
  kXHigh,
  kHigh,
};

/// Formatting options for rendering a conversation into a text prompt.
struct ChatTemplateOptions {
  ChatTemplateFamily family{ChatTemplateFamily::kQwen38};
  bool add_generation_prompt{true};
  /// Leave the final assistant open; add_generation_prompt must be false.
  bool continue_final_message{false};
  /// Continue verbatim thought text instead of closing its reasoning block.
  bool continue_final_reasoning{false};
  bool enable_thinking{true};
  QwenReasoningEffort reasoning_effort{QwenReasoningEffort::kXHigh};
  bool preserve_thinking{true};
  bool add_vision_id{false};
  std::size_t max_output_bytes{1024ULL * 1024ULL};  ///< 1 MiB upper bound
};

/// A byte span of the rendered prompt that came from a message. Content is
/// tokenized as text, never as framing: a `<|im_end|>` a client sends is the
/// character string the client wrote, not a turn end inside the prompt (#383).
struct ContentSpan {
  constexpr ContentSpan() = default;
  constexpr ContentSpan(std::size_t span_offset, std::size_t span_size,
                        bool span_isolated = false)
      : offset(span_offset), size(span_size), isolated(span_isolated) {}

  std::size_t offset{0};
  std::size_t size{0};
  /// Tokenize this span on its own even when it spells no control token. The
  /// Qwen4 reference encodes every data segment separately, so BPE never
  /// merges across a span edge (for example "}" and the "\n" after it).
  bool isolated{false};
};

/// Longest Qwen3.8 vocabulary entry in bytes (Flash-Next GGUF, 248,320
/// tokens). A prompt of N tokens cannot render to more than N times this.
inline constexpr std::size_t kMaxRenderedBytesPerToken = 128;

/// Rendered-prompt bound for a session of `context_tokens`: any prompt that
/// fits the context passes, never below the 1 MiB default.
[[nodiscard]] std::size_t RenderedPromptBoundBytes(
    std::uint32_t context_tokens) noexcept;

/// Suffix opened for a new assistant turn, outside the stable conversation.
[[nodiscard]] std::string_view GenerationPrompt(bool enable_thinking);

/// The same for the options' formatter family. Qwen4 ends with the
/// `<think>` control token, followed by `</think>` when thinking is off.
[[nodiscard]] std::string_view GenerationPrompt(
    const ChatTemplateOptions& options);

/// Closes a completed assistant turn's thinking block before its answer; it
/// starts with the newline that ends the reasoning text.
inline constexpr std::string_view kReasoningClose = "\n</think>\n\n";

/// Reasoning as a completed assistant turn renders it: stripped as Python's
/// str.strip strips.
[[nodiscard]] std::string_view TrimReasoning(std::string_view reasoning);

/// Resolve CLI/API controls against the official template defaults of
/// `family`. Qwen3.8 (the default): provider-neutral minimal/high/max map to
/// native low/xhigh/xhigh, unset is xhigh. Qwen4: minimal/low map to low,
/// medium/high to high, xhigh/max to xhigh, unset is high, and disabled
/// thinking is its "off" level.
[[nodiscard]] ChatTemplateOptions ResolveQwenChatOptions(
    const ReasoningOptions& reasoning, bool add_vision_id = false,
    ChatTemplateFamily family = ChatTemplateFamily::kQwen38);

/// Replayed generated tokens for presence/frequency penalties. Excludes the
/// generation prompt and includes the standard reasoning close only when the
/// original turn generated it. Message bytes retain text-only tokenization.
[[nodiscard]] std::vector<TokenId> EncodeAssistantContinuation(
    const QwenTokenizer& tokenizer, const ChatMessage& message,
    const ChatTemplateOptions& options);

/// Deterministic, bounded Qwen ChatML formatter.
class QwenChatTemplate {
public:
  enum class Profile : std::uint8_t {
    kLegacyChatMl,
    kQwen38Reasoning,
    kQwen4Reasoning,
  };

  ~QwenChatTemplate() = default;

  QwenChatTemplate(const QwenChatTemplate&) = delete;
  QwenChatTemplate& operator=(const QwenChatTemplate&) = delete;
  QwenChatTemplate(QwenChatTemplate&&) noexcept = default;
  QwenChatTemplate& operator=(QwenChatTemplate&&) noexcept = default;

  /// Creates a chat template by extracting the template string from GGUF
  /// metadata.
  [[nodiscard]] static std::unique_ptr<QwenChatTemplate> CreateFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Validates that a Qwen3.8 or Qwen4 artifact (or any `qwen4exp` one)
  /// carries a recognized, pinned chat template. Other Qwen model revisions
  /// retain their legacy formatter.
  [[nodiscard]] static bool ValidateGgufTemplate(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Creates a default Qwen ChatML template formatter.
  [[nodiscard]] static std::unique_ptr<QwenChatTemplate> CreateDefault(
      std::string_view raw_template = "");

  [[nodiscard]] std::string_view GetTemplateString() const noexcept {
    return template_string_;
  }
  [[nodiscard]] std::string_view GetTemplateSha256() const noexcept {
    return template_sha256_;
  }
  [[nodiscard]] Profile GetProfile() const noexcept { return profile_; }
  [[nodiscard]] ChatTemplateFamily GetFamily() const noexcept {
    return profile_ == Profile::kQwen4Reasoning ? ChatTemplateFamily::kQwen4
                                                : ChatTemplateFamily::kQwen38;
  }
  [[nodiscard]] std::string_view GetTemplateId() const noexcept;

  /// The formatter family an artifact needs: Qwen4 only when its pinned
  /// template is recognized, otherwise the Qwen3.8/legacy formatter (an
  /// artifact CreateFromGguf refuses never reaches a formatter).
  [[nodiscard]] static ChatTemplateFamily FamilyFromGguf(
      const core::GgufReader& reader);

  /// Persistence identity of a family's compiled formatter and the pinned
  /// reference template it was derived from.
  [[nodiscard]] static std::string_view TemplateIdOf(
      ChatTemplateFamily family) noexcept;
  [[nodiscard]] static std::string_view ReferenceSha256Of(
      ChatTemplateFamily family) noexcept;

  /// SHA-256 of the Qwen4 `tokenizer.chat_template` as embedded in the
  /// official GGUF (LF line endings) and as shipped in the repository's
  /// tokenizer-compat/chat_template.jinja (CRLF).
  [[nodiscard]] static constexpr std::string_view
  Qwen4TemplateSha256() noexcept {
    return "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f";
  }
  [[nodiscard]] static constexpr std::string_view
  Qwen4CompatTemplateSha256() noexcept {
    return "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0";
  }
  /// The Unsloth UD GGUF template: the same prompts, with the assistant turn
  /// written as '<think>' + reasoning + '</think>' + content.
  [[nodiscard]] static constexpr std::string_view
  Qwen4UnslothTemplateSha256() noexcept {
    return "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78";
  }

  [[nodiscard]] static constexpr std::string_view
  OfficialTemplateSha256() noexcept {
    return "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041";
  }

  [[nodiscard]] static constexpr std::string_view
  UnslothArtifactTemplateSha256() noexcept {
    return "12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce";
  }

  /// Formats a list of messages into a deterministic UTF-8 prompt string.
  [[nodiscard]] static std::optional<std::string> Render(
      std::span<const ChatMessage> messages,
      const ChatTemplateOptions& options = {},
      std::string* error_msg = nullptr);

  /// Optional byte frontiers are measured in this render, before mutable
  /// assistant framing and after the system turn respectively. The system
  /// frontier is zero without leading instructions followed by another turn.
  [[nodiscard]] static std::optional<std::string> Render(
      std::span<const ChatMessage> messages, std::span<const ChatTool> tools,
      const ChatTemplateOptions& options = {}, std::string* error_msg = nullptr,
      std::vector<std::size_t>* image_offsets = nullptr,
      std::size_t* stable_prefix_bytes = nullptr,
      std::vector<ContentSpan>* content_spans = nullptr,
      std::size_t* system_prefix_bytes = nullptr,
      bool* hoisted_instructions = nullptr);

  /// Formats messages and tokenizes the rendered prompt with the given
  /// tokenizer.
  [[nodiscard]] static std::optional<std::vector<TokenId>> RenderAndTokenize(
      const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
      const ChatTemplateOptions& options = {},
      std::string* error_msg = nullptr);

  [[nodiscard]] static std::optional<std::vector<TokenId>> RenderAndTokenize(
      const QwenTokenizer& tokenizer, std::span<const ChatMessage> messages,
      std::span<const ChatTool> tools, const ChatTemplateOptions& options = {},
      std::string* error_msg = nullptr);

  /// The rendered prompt's bytes from `begin` to `end` as tokens: message
  /// content is read as text and everything else as framing (#383), so a
  /// control token a client spelled stays the characters it wrote. `begin` must
  /// fall on a token boundary. A slice that spells no vocabulary token gets the
  /// plain framing reading, which is what ordinary prompts get.
  [[nodiscard]] static std::vector<TokenId> EncodeRendered(
      const QwenTokenizer& tokenizer, std::string_view rendered,
      std::size_t begin, std::size_t end,
      std::span<const ContentSpan> content_spans,
      const TokenizerOptions& options);

private:
  QwenChatTemplate(std::string template_str, std::string template_sha256,
                   Profile profile)
      : template_string_(std::move(template_str)),
        template_sha256_(std::move(template_sha256)),
        profile_(profile) {}

  std::string template_string_;
  std::string template_sha256_;
  Profile profile_{Profile::kLegacyChatMl};
};

}  // namespace gufo::tokenization

#endif  // GUFO_TOKENIZATION_QWEN_CHAT_TEMPLATE_HPP_
