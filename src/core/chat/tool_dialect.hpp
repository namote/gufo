#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/chat/message.hpp"

namespace gufo::tokenization {

/// The tagged-parameter wire format, shared by prompt renderers and response
/// scanners.
struct TaggedToolSyntax {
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
struct TaggedToolCallParameter {
  std::string name;    ///< Spelled between "<parameter=" and ">".
  std::string value;   ///< Canonical framing newlines removed; all else kept.
  bool framed{false};  ///< The opening newline frame was present.
  /// Bytes of the scanned text consumed through this parameter. Recovery
  /// resumes here when the API surface rejects this parameter.
  std::size_t progress{0};
};

/// One call exactly as written, before schema interpretation.
struct TaggedToolCallSyntax {
  std::string name;
  std::vector<TaggedToolCallParameter> parameters;
  /// The parameter whose value ran to the end of the scan without a closing
  /// delimiter. `value` holds back a possible partial closing delimiter.
  std::optional<TaggedToolCallParameter> unfinished;
  /// False for the "<tool_call>{json}</tool_call>" compatibility form.
  bool native{true};
  /// Payload of a JSON-form call whose closing envelope was found.
  std::string json_payload;
  /// Opened as the canonical TaggedToolSyntax::kNativeCallOpen form.
  bool canonical_header{false};
  /// Both closing tags and every parameter delimiter were present.
  bool complete{false};
};

/// One scan step over a response. The caller keeps quote state and schema
/// interpretation; this result carries only the dialect bytes.
struct TaggedToolCallScan {
  bool matched{false};  ///< `text` begins with TaggedToolSyntax::kCallOpen.
  /// Bytes of `text` consumed before scanning resumes when the call is not
  /// accepted into the API output.
  std::size_t progress{0};
  /// Bytes of `text` belonging to a complete envelope.
  std::size_t end{0};
  std::optional<TaggedToolCallSyntax> call;  ///< Absent when nothing parsed.
};

/// Scans the tagged call beginning at `text[0]`, if any. Schema interpretation,
/// argument coercion and OpenAI shaping stay with the API surface.
[[nodiscard]] TaggedToolCallScan ScanTaggedToolCall(std::string_view text);

struct ScannedToolCall {
  std::string name;
  std::vector<ChatMessage::ToolArgument> arguments;
  std::optional<ChatMessage::ToolArgument> unfinished;
  bool valid{false};
  bool complete{false};
};

/// Framing for named blocks with compact JSON arguments. The stream carries
/// the call opener and JSON, while the full turn also carries a role and name.
struct BlockToolDialect {
  std::string_view call_open, call_close, thought_open, thought_close,
      reasoning_header;
  std::string_view message_header;
  std::size_t max_argument_nesting;
};

using ToolCallSpans = std::vector<std::pair<std::size_t, std::size_t>>;

void ScanNamedToolBlocks(std::string_view text, const BlockToolDialect& syntax,
                         bool partial, std::vector<ScannedToolCall>* calls,
                         ToolCallSpans* spans);

void ScanStreamedToolBlocks(std::string_view text,
                            const BlockToolDialect& syntax, bool partial,
                            std::vector<ScannedToolCall>* calls,
                            ToolCallSpans* spans);

}  // namespace gufo::tokenization
