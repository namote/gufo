// Block framing of Inkling 2 Mini's output as this fork streams it: what each
// generated token adds to the published text, and the block it leaves the
// turn in. Host-only (no HIP), so the CPU tests drive it with token ids.
//
// The model writes a turn as blocks:
// <|message_model|><|content_thinking|>R<|end_message|> then either
// <|message_model|><|content_text|>A<|end_message|> or a tool block
// <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>.
// Gufo's response parsers know one reasoning span and "content", so the
// framing the host does not need is not streamed. This fork's HTTP layer
// splits reasoning by <think> and </think>, so the text reads
// "<think>R</think>" for the first thought (if no answer text came first), then
// A for a text block, or
// "<|content_invoke_tool_json|>{...}<|end_message|>" for a call (upstream's
// spelling). Our splitter knows one reasoning span: a later thought (the
// model may think again after an answer) streams nothing, where upstream
// joins it to the reasoning; it never reaches the content. The decision uses
// only committed state, so previewing a token twice is harmless.
//
// An ordinary token after a header is a function name only when it continues
// a declared one, or, with `header_names`, any text at all (ContinuesName());
// otherwise it opens a text block. A held header ends as llama.cpp, vLLM and
// SGLang read it: the invoke token makes it a call's header, which is dropped
// (the JSON names the call), and so does a block opener; <|end_message|> or
// another header shows it was the block's text. A call written after a text
// block's words (the invoke token) still ends that block as a call.
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/inkling2/state_layout.hpp"

namespace gufo::models::inkling2 {

/// The streamed reasoning delimiters our HTTP layer splits by.
inline constexpr std::string_view kThinkOpen = "<think>";
inline constexpr std::string_view kThinkClose = "</think>";

/// The framing control tokens of the vocabulary.
struct FramingTokens {
  std::uint32_t header{0xFFFFFFFFu}, text{0xFFFFFFFFu}, thinking{0xFFFFFFFFu},
      end_message{0xFFFFFFFFu}, invoke{0xFFFFFFFFu};

  [[nodiscard]] bool IsFraming(std::uint32_t t) const {
    return t == header || t == text || t == thinking || t == invoke ||
           t == end_message;
  }
};

/// The per-request text state framing reads (the runner's request state
/// holds these members).
struct FramingState {
  Block block{Block::kIdle};
  /// A thought of this turn closed.
  bool thought_closed{false};
  /// A text block of this turn opened (answer text may have streamed).
  bool content_streamed{false};
  /// Any text after a header may head a call.
  bool header_names{false};
  /// Token ids of each declared function name.
  std::vector<std::vector<std::uint32_t>> call_names;
  /// The name tokens written since the last header.
  std::vector<std::uint32_t> call_prefix;
};

/// Whether a thought opening now streams nothing: one already closed, or
/// answer text already streamed (our splitter would put it in the content).
template<class State>
[[nodiscard]] bool ThoughtHidden(const State& st) {
  return st.thought_closed || st.content_streamed;
}

/// Whether `token`, after the tokens written since the header
/// (`call_prefix`), still belongs to the header: it continues a declared
/// name, or (`header_names`) it is not framing.
template<class State>
[[nodiscard]] bool ContinuesName(const FramingTokens& t, const State& st,
                                 std::uint32_t token) {
  const auto& prefix = st.call_prefix;
  for (const auto& name : st.call_names)
    if (name.size() > prefix.size() &&
        std::equal(prefix.begin(), prefix.end(), name.begin()) &&
        name[prefix.size()] == token)
      return true;
  return st.header_names && !t.IsFraming(token);
}

/// The header tokens held back since the last header, as text.
template<class State, class Bytes>
[[nodiscard]] std::string HeldName(const State& st, const Bytes& bytes) {
  std::string out;
  for (const auto id : st.call_prefix)
    out += bytes(id);
  return out;
}

/// What `token` adds to the streamed text; `bytes(id)` is a token's spelling.
template<class State, class Bytes>
[[nodiscard]] std::string Piece(const FramingTokens& t, const State& st,
                                std::uint32_t token, const Bytes& bytes) {
  if (token == t.header)
    return st.block == Block::kTool ? HeldName(st, bytes) : std::string{};
  switch (st.block) {
    case Block::kAfterHeader:
    case Block::kTool:
      // A block opener drops held header text (vLLM and SGLang read it as
      // the header's metadata).
      if (token == t.text)
        return {};
      if (token == t.thinking)
        return ThoughtHidden(st) ? std::string{} : std::string(kThinkOpen);
      // The invoke token after a header, with or without a function name
      // before it: the call starts here, and the JSON names it.
      if (token == t.invoke)
        return std::string(bytes(token));
      if (ContinuesName(t, st, token))
        return {};  // a name, or header text held back
      if (st.block == Block::kAfterHeader)
        return token == t.end_message ? std::string{}  // an empty block
                                      : std::string(bytes(token));
      // Not a name after all: the held words are text. A block that ends
      // here was the answer (a response written right after the header).
      return token == t.end_message
                 ? HeldName(st, bytes)
                 : HeldName(st, bytes) + std::string(bytes(token));
    case Block::kText:
      if (token == t.end_message)
        return {};
      break;
    case Block::kThinking:
      // A call header written straight inside a thought (the grammar's
      // reasoning phase ends at it, as upstream's reasoning_header): the
      // thought ends there and the call streams, even from a hidden thought.
      if (token == t.invoke && !st.call_names.empty())
        return (ThoughtHidden(st) ? std::string{} : std::string(kThinkClose)) +
               std::string(bytes(token));
      // A later thought streams nothing (see the file comment).
      if (ThoughtHidden(st))
        return {};
      if (token == t.end_message)
        return std::string(kThinkClose);
      break;
    default:
      break;
  }
  return std::string(bytes(token));
}

/// The block `token` leaves the turn in.
template<class State>
[[nodiscard]] Block NextBlock(const FramingTokens& t, const State& st,
                              std::uint32_t token) {
  if (token == t.header)
    return Block::kAfterHeader;
  switch (st.block) {
    case Block::kAfterHeader:
    case Block::kTool:
      if (token == t.text)
        return Block::kText;
      if (token == t.thinking)
        return Block::kThinking;
      if (token == t.invoke)
        return Block::kToolBody;
      if (token == t.end_message)
        return Block::kIdle;
      return ContinuesName(t, st, token) ? Block::kTool : Block::kText;
    case Block::kText:
    case Block::kThinking:
      // The invoke token ends the block's words (or thought) as a call's
      // header, and the call itself follows.
      if (token == t.invoke && !st.call_names.empty())
        return Block::kToolBody;
      return token == t.end_message ? Block::kIdle : st.block;
    default:
      return token == t.end_message ? Block::kIdle : st.block;
  }
}

/// Header text still held back when generation ends (upstream #1451,
/// TextModelRunner::HeldText): name tokens after a header that no later token
/// settled are the block's text. `unadvanced` is a selected token whose piece
/// was published but which was never committed.
template<class State, class Bytes>
[[nodiscard]] std::string HeldText(const FramingTokens& t, const State& st,
                                   std::optional<std::uint32_t> unadvanced,
                                   const Bytes& bytes) {
  if (!unadvanced)
    return st.block == Block::kTool ? HeldName(st, bytes) : std::string{};
  // Otherwise the token's own piece settled the header.
  if ((st.block != Block::kAfterHeader && st.block != Block::kTool) ||
      *unadvanced == t.header || NextBlock(t, st, *unadvanced) != Block::kTool)
    return {};
  return HeldName(st, bytes) + std::string(bytes(*unadvanced));
}

/// Commits `token` to the framing state (after Piece() read it).
template<class State>
void CommitFraming(const FramingTokens& t, State& st, std::uint32_t token) {
  if (st.block == Block::kThinking &&
      (token == t.end_message || (token == t.invoke && !st.call_names.empty())))
    st.thought_closed = true;
  // NextBlock() reads `call_prefix` as Piece() did: the name tokens before
  // `token`.
  const Block next = NextBlock(t, st, token);
  if (token == t.header)
    st.call_prefix.clear();
  else if ((st.block == Block::kAfterHeader || st.block == Block::kTool) &&
           token != t.invoke)
    st.call_prefix.push_back(token);
  if (next == Block::kText)
    st.content_streamed = true;
  st.block = next;
}

}  // namespace gufo::models::inkling2
