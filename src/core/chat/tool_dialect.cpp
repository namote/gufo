#include "src/core/chat/tool_dialect.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <stdexcept>

namespace gufo::tokenization {

namespace {

// The API surface trims framing with ASCII whitespace; the scanner keeps the
// same reading so parser decisions do not depend on Unicode table updates.
std::string_view TrimAscii(std::string_view value) {
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.front())) != 0)
    value.remove_prefix(1);
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.back())) != 0)
    value.remove_suffix(1);
  return value;
}

// A tagged parameter has the form "<parameter=name>\nVALUE\n</parameter>": one
// newline on each side is framing, everything else (a file's final newline,
// indentation, blank lines) belongs to the value.
std::string_view StripFramingNewlines(std::string_view value) {
  const std::string_view frame = value.starts_with("\r\n") ? "\r\n" : "\n";
  if (value.starts_with(frame)) {
    value.remove_prefix(frame.size());
    if (value.ends_with(frame))
      value.remove_suffix(frame.size());
  }
  return value;
}

// Hold a possible closing delimiter until its next byte disambiguates it.
std::string_view BeforePartialDelimiter(std::string_view value,
                                        std::string_view delimiter) {
  for (auto size = std::min(value.size(), delimiter.size()); size > 0; --size)
    if (delimiter.starts_with(value.substr(value.size() - size)))
      return value.substr(0, value.size() - size);
  return value;
}

// Advance over one quoted string, keeping incomplete escapes with the string.
bool ConsumeQuoted(std::string_view& text) {
  for (std::size_t i = 1; i < text.size(); ++i) {
    const auto byte = static_cast<unsigned char>(text[i]);
    if (byte == '"') {
      text.remove_prefix(i + 1);
      return true;
    }
    if (byte == '\\') {
      if (++i == text.size())
        break;
    }
  }
  return false;
}

// The tagged form and the JSON envelope share the "<tool_call>" opener: both
// readings are scanned so a JSON-envelope call parses under either format.
ToolCallScan ScanTaggedToolCall(std::string_view text) {
  ToolCallScan result;
  if (!text.starts_with(TaggedToolSyntax::kCallOpen))
    return result;
  result.matched = true;
  const std::size_t begin = TaggedToolSyntax::kCallOpen.size();
  result.progress = begin;
  result.end = begin;

  ToolCallSyntax call;
  call.canonical_header = text.starts_with(TaggedToolSyntax::kNativeCallOpen);
  std::string_view body = text.substr(begin);
  const auto consume = [&](std::string_view tag) {
    body = TrimAscii(body);
    if (!body.starts_with(tag))
      return false;
    body.remove_prefix(tag.size());
    return true;
  };
  body = TrimAscii(body);
  if (consume(TaggedToolSyntax::kFunctionOpen)) {
    const auto name_end = body.find('>');
    if (name_end == std::string_view::npos)
      return result;
    call.name = std::string(TrimAscii(body.substr(0, name_end)));
    body.remove_prefix(name_end + 1);
    if (call.name.empty())
      return result;
    bool valid = true;
    bool canonical_parameters = call.canonical_header;
    while (consume(TaggedToolSyntax::kParameterOpen)) {
      const auto parameter_name_end = body.find('>');
      if (parameter_name_end == std::string_view::npos) {
        valid = false;
        break;
      }
      const std::string spelled(body.substr(0, parameter_name_end));
      body.remove_prefix(parameter_name_end + 1);
      auto close = body.find(TaggedToolSyntax::kParameterClose);
      const bool framed_value =
          body.starts_with('\n') || body.starts_with("\r\n");
      canonical_parameters &= framed_value;
      if (framed_value) {
        // The canonical delimiter includes the following newline. A line
        // such as "</parameter> is literal" is argument data. After a
        // canonical header, the opening frame newline cannot also begin the
        // closer: as in llama.cpp's tool grammar and parser, the value runs
        // to the first "\n</parameter>\n" after it. Reading
        // "<parameter=v>\n</parameter>\n" as an empty value would split one
        // constrained call into several (#1096).
        const std::size_t frame =
            canonical_parameters ? (body.starts_with("\r\n") ? 2 : 1) : 0;
        auto framed = body.find("\n</parameter>", frame);
        while (framed != std::string_view::npos) {
          const auto tail =
              body.substr(framed + std::string_view("\n</parameter>").size());
          // Compact legacy headers also admit compact closers. A canonical
          // header uses the complete delimiter: apparent tags on the same
          // line remain argument data, as in llama.cpp.
          if (tail.starts_with('\n') || tail.starts_with("\r\n") ||
              (!canonical_parameters &&
               (TrimAscii(tail).starts_with(TaggedToolSyntax::kFunctionClose) ||
                TrimAscii(tail).starts_with(TaggedToolSyntax::kParameterOpen))))
            break;
          framed = body.find("\n</parameter>", framed + 1);
        }
        close = framed == std::string_view::npos ? framed : framed + 1;
        // Never recover a nested example from inside an unfinished value.
        result.progress =
            close == std::string_view::npos
                ? text.size()
                : static_cast<std::size_t>(body.data() - text.data()) + close +
                      TaggedToolSyntax::kParameterClose.size();
        result.end = result.progress;
      }
      if (close == std::string_view::npos || spelled.empty()) {
        if (framed_value && !spelled.empty()) {
          auto value = body;
          const auto frame = body.starts_with("\r\n") ? std::string_view("\r\n")
                                                      : std::string_view("\n");
          value.remove_prefix(frame.size());
          value = BeforePartialDelimiter(value, "\n</parameter>\n");
          value = BeforePartialDelimiter(value, "\n</parameter>\r\n");
          if (frame == "\r\n" && value.ends_with('\r'))
            value.remove_suffix(1);
          call.unfinished =
              TaggedToolCallParameter{.name = spelled,
                                      .value = std::string(value),
                                      .framed = true,
                                      .progress = result.progress};
        }
        valid = false;
        break;
      }
      const auto nested = body.find(TaggedToolSyntax::kCallOpen);
      if (!body.starts_with('\n') && !body.starts_with("\r\n") &&
          nested < close &&
          TrimAscii(body.substr(nested + TaggedToolSyntax::kCallOpen.size()))
              .starts_with(TaggedToolSyntax::kFunctionOpen)) {
        // Recover an unframed, unterminated legacy call at the next complete
        // opener. A literal <tool_call> alone is always argument data.
        valid = false;
        break;
      }
      const auto value = StripFramingNewlines(body.substr(0, close));
      call.parameters.push_back(
          TaggedToolCallParameter{.name = spelled,
                                  .value = std::string(value),
                                  .framed = framed_value,
                                  .progress = result.progress});
      body.remove_prefix(close + TaggedToolSyntax::kParameterClose.size());
    }
    call.complete = valid && consume(TaggedToolSyntax::kFunctionClose) &&
                    consume(TaggedToolSyntax::kCallClose);
    if (call.complete)
      result.end = static_cast<std::size_t>(body.data() - text.data());
  } else {
    // Recovery boundaries belong to the envelope, not quoted JSON data. An
    // unfinished string owns the remaining bytes, including tool tags.
    std::size_t close = 0;
    while (close < body.size()) {
      auto remaining = body.substr(close);
      if (remaining.starts_with('"')) {
        if (!ConsumeQuoted(remaining)) {
          close = body.size();
          break;
        }
        close = body.size() - remaining.size();
      } else if (remaining.starts_with(TaggedToolSyntax::kCallClose) ||
                 remaining.starts_with(TaggedToolSyntax::kCallOpen)) {
        break;
      } else {
        ++close;
      }
    }
    result.progress =
        static_cast<std::size_t>(body.data() - text.data()) + close;
    result.end = result.progress;
    if (body.substr(close).starts_with(TaggedToolSyntax::kCallClose)) {
      result.progress += TaggedToolSyntax::kCallClose.size();
      result.end = result.progress;
      call.arguments = ToolCallSyntax::Arguments::kJsonEnvelope;
      call.json_payload = std::string(TrimAscii(body.substr(0, close)));
      call.complete = true;
    }
  }
  result.call = std::move(call);
  return result;
}

// "[TOOL_CALLS]NAME[ARGS]{...}": the call ends where its JSON object closes.
// Whether the object is valid JSON is the caller's reading; the scan only
// finds its extent, so a brace inside a string never ends it.
ToolCallScan ScanNamedJsonToolCall(std::string_view text) {
  ToolCallScan result;
  if (!text.starts_with(NamedJsonToolSyntax::kCallOpen))
    return result;
  result.matched = true;
  const std::size_t begin = NamedJsonToolSyntax::kCallOpen.size();
  result.progress = begin;
  result.end = begin;
  const auto rest = text.substr(begin);
  const auto arguments_open = rest.find(NamedJsonToolSyntax::kArgumentsOpen);
  // A name never spans another opener: that is a malformed call, and the
  // scan resumes at the next one.
  if (rest.substr(0, arguments_open).find(NamedJsonToolSyntax::kCallOpen) !=
      std::string_view::npos)
    return result;
  ToolCallSyntax call;
  call.arguments = ToolCallSyntax::Arguments::kJsonObject;
  if (arguments_open == std::string_view::npos) {
    // The name may still be arriving: nothing after the opener is prose.
    result.progress = text.size();
    return result;
  }
  call.name = std::string(TrimAscii(rest.substr(0, arguments_open)));
  const std::size_t body_begin =
      begin + arguments_open + NamedJsonToolSyntax::kArgumentsOpen.size();
  if (call.name.empty()) {
    result.progress = body_begin;
    return result;
  }
  auto body = text.substr(body_begin);
  const auto object = body.find_first_not_of(" \t\r\n");
  if (object == std::string_view::npos) {
    result.progress = text.size();
    result.call = std::move(call);
    return result;
  }
  if (body[object] != '{') {
    result.progress = body_begin;
    return result;
  }
  std::size_t depth = 0;
  auto cursor = body.substr(object);
  while (!cursor.empty()) {
    const char byte = cursor.front();
    if (byte == '"') {
      if (!ConsumeQuoted(cursor))
        break;
      continue;
    }
    cursor.remove_prefix(1);
    if (byte == '{' || byte == '[') {
      ++depth;
    } else if ((byte == '}' || byte == ']') && --depth == 0) {
      const auto close = text.size() - cursor.size();
      call.json_payload = std::string(
          text.substr(body_begin + object, close - body_begin - object));
      call.complete = true;
      result.progress = close;
      result.end = close;
      result.call = std::move(call);
      return result;
    }
  }
  // An unfinished object owns the remaining bytes, including openers.
  result.progress = text.size();
  result.call = std::move(call);
  return result;
}

// Framing echoed after a call: the tagged closers, then the client's
// envelope, whose block rules already strip it whole.
constexpr std::array<std::string_view, 4> kTaggedClosers{
    TaggedToolSyntax::kParameterClose,
    TaggedToolSyntax::kFunctionClose,
    TaggedToolSyntax::kCallClose,
    "</invoke>",
};
constexpr std::array<std::string_view, 1> kEnvelopeClosers{"</invoke>"};

}  // namespace

const ToolDialect& ToolDialect::Of(ToolFormat format) {
  // The tagged-parameter PEG uses `reasoning << content`: `<<` consumes
  // space(). The other forms keep the line-break rule.
  static const ToolDialect json{Rules{
      .format = ToolFormat::kJson,
      .call_open = TaggedToolSyntax::kCallOpen,
      .reasoning_call_open = {},
      .closers = kTaggedClosers,
      .reasoning_separator = "\r\n",
      .incremental = false,
      .instruction =
          "If a tool is needed, respond using the JSON tool-call form "
          "<tool_call>{\"name\":\"function_name\",\"arguments\":{...}}"
          "</tool_call>. Tool arguments must follow the chosen function's "
          "schema.",
      .scan = ScanTaggedToolCall,
  }};
  static const ToolDialect tagged{Rules{
      .format = ToolFormat::kTaggedParameters,
      .call_open = TaggedToolSyntax::kCallOpen,
      .reasoning_call_open = TaggedToolSyntax::kNativeCallOpen,
      .closers = kTaggedClosers,
      .reasoning_separator = " \t\r\n\f\v",
      .incremental = true,
      .instruction = {},
      .scan = ScanTaggedToolCall,
  }};
  static const ToolDialect named_json{Rules{
      .format = ToolFormat::kNamedJson,
      .call_open = NamedJsonToolSyntax::kCallOpen,
      .reasoning_call_open = {},
      .closers = kEnvelopeClosers,
      .reasoning_separator = "\r\n",
      .incremental = true,
      .instruction = {},
      .scan = ScanNamedJsonToolCall,
  }};
  switch (format) {
    case ToolFormat::kJson:
      return json;
    case ToolFormat::kTaggedParameters:
      return tagged;
    case ToolFormat::kNamedJson:
      return named_json;
  }
  throw std::invalid_argument("unknown tool format");
}

}  // namespace gufo::tokenization
