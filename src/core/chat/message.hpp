#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::tokenization {

/// Roles of structured chat messages.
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
  /// One visual part, an image or a video, in input order.
  struct ImagePart {
    /// Insert an image before this byte of content. Equal offsets preserve
    /// input order; image-only messages use offset zero.
    std::size_t offset{0};
    std::shared_ptr<const std::vector<std::uint8_t>> bytes;
    ImageDetail detail{ImageDetail::kAuto};
    /// The bytes are a video container rather than one image.
    bool video{false};
    /// Requested video sampling rate in frames per second; zero selects the
    /// model's default.
    double fps{0};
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
  /// that render one thought before the text can ignore this.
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

}  // namespace gufo::tokenization
