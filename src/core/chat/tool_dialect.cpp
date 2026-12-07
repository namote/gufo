#include "src/core/chat/tool_dialect.hpp"

#include <algorithm>
#include <cctype>

#include "src/core/json.hpp"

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

enum class ScanStatus { kComplete, kPartial, kInvalid, kOtherBlock };
enum class StringMode { kBoundaryOnly, kCompactJson };

// Advance over one quoted string, keeping incomplete escapes with the string.
ScanStatus ConsumeQuoted(std::string_view& text, StringMode mode) {
  for (std::size_t i = 1; i < text.size(); ++i) {
    const auto byte = static_cast<unsigned char>(text[i]);
    if (byte == '"') {
      text.remove_prefix(i + 1);
      return ScanStatus::kComplete;
    }
    if (byte < 0x20 && mode == StringMode::kCompactJson)
      return ScanStatus::kInvalid;
    if (byte == '\\') {
      if (++i == text.size())
        break;
      if (text[i] == 'u' && mode == StringMode::kCompactJson) {
        if (text.size() - i <= 4)
          break;
        i += 4;
      }
    }
  }
  return ScanStatus::kPartial;
}

class CompactJson {
public:
  CompactJson(std::string_view text, std::size_t nesting_limit)
      : text(text), nesting_limit_(nesting_limit) {}

  bool Take(std::string_view token) {
    if (text.starts_with(token)) {
      text.remove_prefix(token.size());
      return true;
    }
    status =
        token.starts_with(text) ? ScanStatus::kPartial : ScanStatus::kInvalid;
    return false;
  }

  bool String() {
    if (text.empty()) {
      status = ScanStatus::kPartial;
      return false;
    }
    status = text.front() == '"' ? ConsumeQuoted(text, StringMode::kCompactJson)
                                 : ScanStatus::kInvalid;
    return status == ScanStatus::kComplete;
  }

  bool Value(std::size_t depth = 0) {
    if (text.empty()) {
      status = ScanStatus::kPartial;
      return false;
    }
    const char byte = text.front();
    switch (byte) {
      case '"':
        return String();
      case '{':
      case '[':
        return Container(byte == '{', depth);
      case 't':
        return Take("true");
      case 'f':
        return Take("false");
      case 'n':
        return Take("null");
      default:
        break;
    }
    if (byte != '-' && (byte < '0' || byte > '9')) {
      status = ScanStatus::kInvalid;
      return false;
    }
    // Numbers are passed through for schema validation. Without a following
    // delimiter a prefix might still grow.
    const auto end = text.find_first_not_of("0123456789-+.eE");
    if (end == std::string_view::npos) {
      status = ScanStatus::kPartial;
      return false;
    }
    text.remove_prefix(end);
    return true;
  }

  std::string_view text;
  ScanStatus status{ScanStatus::kComplete};

private:
  bool Container(bool object, std::size_t depth) {
    if (depth > nesting_limit_) {
      status = ScanStatus::kInvalid;
      return false;
    }
    text.remove_prefix(1);
    const std::string_view close = object ? "}" : "]";
    if (text.starts_with(close))
      return Take(close);
    do {
      if (object && (!String() || !Take(":")))
        return false;
      if (!Value(depth + 1))
        return false;
      if (text.starts_with(close))
        return Take(close);
    } while (Take(","));
    return false;
  }

  std::size_t nesting_limit_;
};

std::string ReadPartialString(std::string_view text) {
  std::string result;
  while (!text.empty()) {
    const auto escape = text.find('\\');
    result.append(text.substr(0, escape));
    if (escape == std::string_view::npos)
      break;
    text.remove_prefix(escape);
    if (text.size() < 2)
      break;
    const std::size_t length = text[1] == 'u' ? 6 : 2;
    if (text.size() < length)
      break;
    const auto escape_text = text.substr(0, length);
    json::Value decoded;
    if (json::try_parse('"' + std::string(escape_text) + '"', &decoded))
      result.append(decoded.str());
    else if (length == 2)
      result.push_back(text[1]);
    text.remove_prefix(length);
  }
  return result;
}

ScanStatus ReadNamedCall(CompactJson& input, const BlockToolDialect& syntax,
                         bool partial, ScannedToolCall& call) {
  const auto header_end = input.text.find(syntax.call_open.front());
  if (header_end == std::string_view::npos)
    return ScanStatus::kPartial;
  const auto name = input.text.substr(0, header_end);
  input.text.remove_prefix(header_end);
  if (name.empty())
    return input.text.size() < syntax.call_open.size() &&
                   syntax.call_open.starts_with(input.text)
               ? ScanStatus::kPartial
               : ScanStatus::kOtherBlock;
  if (!input.Take(syntax.call_open) || !input.Take("{\"name\":") ||
      !input.Take(json::Value::quote(name)) || !input.Take(",\"args\":"))
    return input.status;
  call.name = name;
  if (!input.Take("{"))
    return input.status;
  if (!input.text.starts_with('}')) {
    for (;;) {
      const auto key = input.text;
      if (!input.String())
        return input.status;
      json::Value argument_name;
      if (!json::try_parse(key.substr(0, key.size() - input.text.size()),
                           &argument_name))
        return ScanStatus::kInvalid;
      if (!input.Take(":"))
        return input.status;
      const auto value = input.text;
      const bool quoted = value.starts_with('"');
      if (!input.Value()) {
        if (partial && quoted && input.status == ScanStatus::kPartial)
          call.unfinished = ChatMessage::ToolArgument{
              argument_name.str(), ReadPartialString(value.substr(1)), true};
        return input.status;
      }
      auto raw = value.substr(0, value.size() - input.text.size());
      json::Value decoded;
      if (quoted && !json::try_parse(raw, &decoded))
        return ScanStatus::kInvalid;
      call.arguments.push_back({argument_name.str(),
                                quoted ? decoded.str() : std::string(raw),
                                quoted});
      if (input.text.starts_with('}'))
        break;
      if (!input.Take(","))
        return input.status;
    }
  }
  return input.Take("}}") && input.Take(syntax.call_close)
             ? ScanStatus::kComplete
             : input.status;
}

}  // namespace

TaggedToolCallScan ScanTaggedToolCall(std::string_view text) {
  TaggedToolCallScan result;
  if (!text.starts_with(TaggedToolSyntax::kCallOpen))
    return result;
  result.matched = true;
  const std::size_t begin = TaggedToolSyntax::kCallOpen.size();
  result.progress = begin;
  result.end = begin;

  TaggedToolCallSyntax call;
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
        if (ConsumeQuoted(remaining, StringMode::kBoundaryOnly) !=
            ScanStatus::kComplete) {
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
      call.native = false;
      call.json_payload = std::string(TrimAscii(body.substr(0, close)));
      call.complete = true;
    }
  }
  result.call = std::move(call);
  return result;
}

void ScanNamedToolBlocks(std::string_view text, const BlockToolDialect& syntax,
                         bool partial, std::vector<ScannedToolCall>* calls,
                         ToolCallSpans* spans) {
  if (syntax.message_header.empty() || syntax.call_open.empty() ||
      syntax.call_close.empty())
    return;
  std::size_t cursor = 0;
  for (;;) {
    const auto start = text.find(syntax.message_header, cursor);
    if (start == std::string_view::npos)
      return;
    cursor = start + syntax.message_header.size();
    CompactJson input(text.substr(cursor), syntax.max_argument_nesting);
    ScannedToolCall call;
    switch (ReadNamedCall(input, syntax, partial, call)) {
      case ScanStatus::kComplete:
        cursor = text.size() - input.text.size();
        call.complete = true;
        call.valid = true;
        calls->push_back(std::move(call));
        if (spans)
          spans->emplace_back(start, cursor);
        break;
      case ScanStatus::kPartial:
        if (partial && !call.name.empty()) {
          call.valid = true;
          calls->push_back(std::move(call));
        }
        return;
      case ScanStatus::kOtherBlock:
        cursor = text.find(syntax.call_close, cursor);
        if (cursor == std::string_view::npos)
          return;
        cursor += syntax.call_close.size();
        break;
      case ScanStatus::kInvalid:
        break;  // The next message header can recover the scan.
    }
  }
}

void ScanStreamedToolBlocks(std::string_view text,
                            const BlockToolDialect& syntax, bool partial,
                            std::vector<ScannedToolCall>* calls,
                            ToolCallSpans* spans) {
  if (syntax.call_open.empty())
    return;
  constexpr std::string_view kNameKey = R"json({"name":)json";
  std::string full_blocks;
  std::vector<std::pair<std::size_t, std::size_t>> inserted;
  std::size_t cursor = 0;
  // Restore the message name before each streamed invocation, recording
  // the inserted byte ranges so complete blocks retain their stream offsets.
  for (;;) {
    const auto opener = text.find(syntax.call_open, cursor);
    if (opener == std::string_view::npos)
      break;
    full_blocks.append(text.substr(cursor, opener - cursor));
    cursor = opener + syntax.call_open.size();
    auto name = text.substr(cursor);
    if (name.starts_with(kNameKey) &&
        name.substr(kNameKey.size()).starts_with('"')) {
      name.remove_prefix(kNameKey.size());
      auto tail = name;
      if (ConsumeQuoted(tail, StringMode::kBoundaryOnly) ==
          ScanStatus::kComplete) {
        const auto offset = full_blocks.size();
        full_blocks.append(syntax.message_header);
        full_blocks.append(name.substr(1, name.size() - tail.size() - 2));
        inserted.emplace_back(offset, full_blocks.size() - offset);
      }
    }
    full_blocks.append(syntax.call_open);
  }
  full_blocks.append(text.substr(cursor));
  ToolCallSpans complete;
  ScanNamedToolBlocks(full_blocks, syntax, partial, calls,
                      spans ? &complete : nullptr);
  if (!spans)
    return;
  const auto stream_offset = [&](std::size_t offset) {
    std::size_t removed = 0;
    for (const auto& [start, size] : inserted) {
      if (offset <= start)
        break;
      removed += std::min(size, offset - start);
    }
    return offset - removed;
  };
  for (const auto& [begin, end] : complete)
    spans->emplace_back(stream_offset(begin), stream_offset(end));
}

}  // namespace gufo::tokenization
