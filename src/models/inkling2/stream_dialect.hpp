// Tool-call dialect of the text the runner streams (see framing.hpp, Piece()).
// From upstream src/models/inkling2/stream_dialect.hpp; this fork has no
// dialect registry, so the server's built-in JsonConstraint::ToolFormat::
// kInkling2 (src/core/json_constraint.cpp Syntax()) carries the grammar
// description and openai_chat.cpp calls Scan() below directly.
//
// The model writes a call as
// <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME",
// "args":{...}}<|end_message|>; the name is written twice. The grammar
// description (open + name_prefix + NAME + name_suffix + arguments + close)
// can express the name only once, so the runner does not stream the header and
// the first name: the call reaches the host as
// <|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>,
// which the description covers exactly (open = the invoke token, name_prefix =
// {"name":", name_suffix = ","args":, close = }<|end_message|>). The scanner
// below rebuilds the canonical text and reuses the parser of the text
// front-end (text/tool_dialect.cpp).
#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/models/inkling2/text/tool_dialect.hpp"

namespace gufo::models::inkling2::stream_dialect {

namespace d = ::inkling2::text::dialect;

/// The streamed reasoning delimiters (upstream's ReasoningDelimiters()): a
/// thought streams as its own control tokens' spelling, the header and
/// <|content_thinking|>, then the <|end_message|> that closes the block (the
/// text block's own header is dropped, so nothing follows the close). The
/// HTTP splitter ends reasoning only there: a literal "</think>" the model
/// writes inside a thought stays reasoning.
inline constexpr std::string_view kThoughtOpen = d::kReasoningOpen;
inline constexpr std::string_view kThoughtClose = d::kEndMessage;
/// The streamed call opener (the syntax's open).
inline constexpr std::string_view kCallOpen = d::kInvokeJson;
/// What closes a call block (the syntax's close ends with it).
inline constexpr std::string_view kCallClose = d::kEndMessage;
inline constexpr std::string_view kNamePrefix = "{\"name\":\"";
/// The complete call header of the streamed dialect (syntax open +
/// name_prefix).
inline constexpr std::string_view kReasoningHeader =
    "<|content_invoke_tool_json|>{\"name\":\"";

/// The JSON string starting after the opening quote at `from`: its decoded end
/// position (just past the closing quote) or npos when the text ends first.
inline std::size_t NameEnd(std::string_view text, std::size_t from) {
  for (std::size_t i = from; i < text.size(); ++i) {
    if (text[i] == '\\')
      ++i;
    else if (text[i] == '"')
      return i + 1;
  }
  return std::string_view::npos;
}

/// The calls of streamed text `text` (which starts at a call opener), and
/// the [begin, end) range in `text` of each complete call. With `partial`,
/// the text may end inside a call: the one unfinished call later text could
/// still complete is appended last with complete=false.
inline void Scan(std::string_view text, std::vector<d::Call>* calls,
                 std::vector<std::pair<std::size_t, std::size_t>>* spans,
                 bool partial) {
  // canonical text with "<|message_model|>NAME" before each invoke token
  std::string canon;
  struct Ins {
    std::size_t canon_at, orig_at, len;
  };
  std::vector<Ins> ins;
  std::size_t at = 0;
  while (true) {
    const auto m = text.find(d::kInvokeJson, at);
    if (m == std::string_view::npos)
      break;
    canon.append(text.substr(at, m - at));
    const auto name_at = m + d::kInvokeJson.size();
    std::string header;
    if (text.substr(name_at).starts_with(kNamePrefix)) {
      const auto s = name_at + kNamePrefix.size();
      const auto e = NameEnd(text, s);
      if (e != std::string_view::npos) {
        header =
            std::string(d::kHeader) + std::string(text.substr(s, e - 1 - s));
      }
    }
    ins.push_back({canon.size(), m, header.size()});
    canon += header;
    canon.append(d::kInvokeJson);
    at = name_at;
  }
  canon.append(text.substr(at));
  std::vector<std::pair<std::size_t, std::size_t>> cspans;
  d::ScanToolCalls(canon, partial, calls, &cspans);
  const auto back = [&](std::size_t c) {
    std::size_t sub = 0;
    for (const auto& i : ins) {
      if (c >= i.canon_at + i.len)
        sub += i.len;
      else if (c >= i.canon_at)
        return i.orig_at;
    }
    return c - sub;
  };
  if (spans != nullptr)
    for (const auto& s : cspans)
      spans->emplace_back(back(s.first), back(s.second));
}

}  // namespace gufo::models::inkling2::stream_dialect
