#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/chat/message.hpp"

namespace gufo::tokenization {

/// How a model writes tool calls in its generated text. The model supplies
/// its form (TextModelRunner::ToolFormat); response scanners and the
/// constraint grammar read every spelling and rule from ToolDialect::Of.
enum class ToolFormat : std::uint8_t {
  /// "<tool_call>{"name":N,"arguments":{...}}</tool_call>": this server's
  /// form for a model without a native one, taught by a prompt instruction.
  kJson,
  /// TaggedToolSyntax: "<tool_call>\n<function=N>\n<parameter=K>\nV\n
  /// </parameter>\n</function>\n</tool_call>" per call.
  kTaggedParameters,
  /// NamedJsonToolSyntax: "[TOOL_CALLS]N[ARGS]{...}" per call. A call ends
  /// where its JSON object closes; a further call repeats the opener.
  kNamedJson,
};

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

/// The named-JSON wire format. Models write both markers as special tokens;
/// their runners decode them by these spellings.
struct NamedJsonToolSyntax {
  static constexpr std::string_view kCallOpen = "[TOOL_CALLS]";
  static constexpr std::string_view kArgumentsOpen = "[ARGS]";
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
struct ToolCallSyntax {
  /// How the arguments were written.
  enum class Arguments : std::uint8_t {
    kTaggedParameters,  ///< `parameters` and `unfinished`.
    kJsonEnvelope,      ///< `json_payload` holds {"name":..,"arguments":..}.
    kJsonObject,        ///< `name`; `json_payload` holds the arguments.
  };
  std::string name;
  std::vector<TaggedToolCallParameter> parameters;
  /// The parameter whose value ran to the end of the scan without a closing
  /// delimiter. `value` holds back a possible partial closing delimiter.
  std::optional<TaggedToolCallParameter> unfinished;
  Arguments arguments{Arguments::kTaggedParameters};
  /// The JSON text of a complete JSON-form call, as `arguments` says.
  std::string json_payload;
  /// Opened as the canonical TaggedToolSyntax::kNativeCallOpen form.
  bool canonical_header{false};
  /// The call's closing framing was present: both closing tags and every
  /// parameter delimiter, the envelope close, or the closing brace.
  bool complete{false};
};

/// One scan step over a response. The caller keeps quote state and schema
/// interpretation; this result carries only the dialect bytes.
struct ToolCallScan {
  bool matched{false};  ///< `text` begins with the dialect's call opener.
  /// Bytes of `text` consumed before scanning resumes when the call is not
  /// accepted into the API output.
  std::size_t progress{0};
  /// Bytes of `text` belonging to a complete envelope.
  std::size_t end{0};
  std::optional<ToolCallSyntax> call;  ///< Absent when nothing parsed.
};

/// The rules of one ToolFormat that response scanners need. Schema
/// interpretation, argument coercion and API shaping stay with the caller.
class ToolDialect {
public:
  [[nodiscard]] static const ToolDialect& Of(ToolFormat format);

  [[nodiscard]] ToolFormat format() const noexcept { return format_; }
  /// The bytes that begin every call.
  [[nodiscard]] std::string_view call_open() const noexcept {
    return call_open_;
  }
  /// A complete call header that also ends an unclosed reasoning phase, as
  /// the native grammar admits; empty when only the explicit close does.
  [[nodiscard]] std::string_view reasoning_call_open() const noexcept {
    return reasoning_call_open_;
  }
  /// Closing framing a model echoes right after a call, removed only there.
  /// The client's "</invoke>" envelope, which no form admits and every one
  /// parses, is included.
  [[nodiscard]] std::span<const std::string_view> closers() const noexcept {
    return closers_;
  }
  /// Bytes skipped between an explicit end of reasoning and the answer.
  [[nodiscard]] std::string_view reasoning_separator() const noexcept {
    return reasoning_separator_;
  }
  /// Whether calls are reported while generation continues. A form taught
  /// only by instruction is recognised once the response is complete.
  [[nodiscard]] bool incremental() const noexcept { return incremental_; }
  /// Prompt instruction that teaches the form; empty for a native form.
  [[nodiscard]] std::string_view instruction() const noexcept {
    return instruction_;
  }
  /// Scans the call beginning at `text[0]`, if any.
  [[nodiscard]] ToolCallScan Scan(std::string_view text) const {
    return scan_(text);
  }

private:
  struct Rules {
    ToolFormat format;
    std::string_view call_open;
    std::string_view reasoning_call_open;
    std::span<const std::string_view> closers;
    std::string_view reasoning_separator;
    bool incremental;
    std::string_view instruction;
    ToolCallScan (*scan)(std::string_view);
  };
  explicit ToolDialect(const Rules& rules)
      : format_(rules.format),
        call_open_(rules.call_open),
        reasoning_call_open_(rules.reasoning_call_open),
        closers_(rules.closers),
        reasoning_separator_(rules.reasoning_separator),
        incremental_(rules.incremental),
        instruction_(rules.instruction),
        scan_(rules.scan) {}

  ToolFormat format_;
  std::string_view call_open_;
  std::string_view reasoning_call_open_;
  std::span<const std::string_view> closers_;
  std::string_view reasoning_separator_;
  bool incremental_;
  std::string_view instruction_;
  ToolCallScan (*scan_)(std::string_view);
};

}  // namespace gufo::tokenization
