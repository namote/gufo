// Streaming actions for model-message blocks. The tokenizer defines the
// control IDs and the stream dialect defines the emitted delimiters.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/inkling2/state_layout.hpp"
#include "src/models/inkling2/text/tool_dialect.hpp"

namespace gufo::models::inkling2 {

/// The streamed reasoning delimiters our HTTP layer splits by.
inline constexpr std::string_view kThinkOpen =
    ::inkling2::text::dialect::kReasoningOpen;
inline constexpr std::string_view kThinkClose =
    ::inkling2::text::dialect::kEndMessage;

/// The framing control tokens of the vocabulary.
struct FramingTokens {
  std::uint32_t header{0xFFFFFFFFu}, text{0xFFFFFFFFu}, thinking{0xFFFFFFFFu},
      end_message{0xFFFFFFFFu}, invoke{0xFFFFFFFFu};

  [[nodiscard]] bool IsFraming(std::uint32_t t) const {
    return t == header || t == text || t == thinking || t == invoke ||
           t == end_message;
  }
};

[[nodiscard]] inline std::size_t ThoughtTokens(
    const FramingTokens& tokens, std::span<const std::uint32_t> generated) {
  bool opens_block = true;
  for (std::size_t i = 0; i < generated.size(); ++i) {
    if (opens_block && generated[i] == tokens.thinking) {
      const auto thought = generated.subspan(i + 1);
      const auto end = std::ranges::find_if(thought, [&](auto id) {
        return id == tokens.end_message || id == tokens.header ||
               id == tokens.invoke;
      });
      return static_cast<std::size_t>(end - thought.begin());
    }
    opens_block = generated[i] == tokens.header;
  }
  return 0;
}

/// State shared by the token transition and stream projection.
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

constexpr bool HeaderBlock(Block block) {
  return block == Block::kAfterHeader || block == Block::kTool;
}

template<class State>
[[nodiscard]] bool ContinuesName(const FramingTokens& tokens,
                                 const State& state, std::uint32_t token) {
  if (state.header_names && !tokens.IsFraming(token))
    return true;
  return std::ranges::any_of(state.call_names, [&](const auto& name) {
    return name.size() > state.call_prefix.size() &&
           name[state.call_prefix.size()] == token &&
           std::equal(state.call_prefix.begin(), state.call_prefix.end(),
                      name.begin());
  });
}

enum FramingEmission : unsigned {
  kHeld = 1,
  kToken = 2,
  kThoughtOpen = 4,
  kThoughtClose = 8
};

struct FramingTransition {
  Block next;
  unsigned emit;
};

template<class State>
[[nodiscard]] FramingTransition ClassifyFrame(const FramingTokens& tokens,
                                              const State& state,
                                              std::uint32_t token) {
  const auto block = state.block;
  const unsigned held = block == Block::kTool ? kHeld : 0U;
  if (token == tokens.header)
    return {Block::kAfterHeader, held};
  if (HeaderBlock(block)) {
    if (token == tokens.text)
      return {Block::kText, 0};
    if (token == tokens.thinking)
      return {Block::kThinking, kThoughtOpen};
    if (token == tokens.invoke)
      return {Block::kToolBody, kToken};
    if (token == tokens.end_message)
      return {Block::kIdle, ContinuesName(tokens, state, token) ? 0U : held};
    if (ContinuesName(tokens, state, token))
      return {Block::kTool, 0};
    return {Block::kText, held | kToken};
  }
  const bool thought = block == Block::kThinking;
  if (token == tokens.end_message)
    return {Block::kIdle, thought                 ? kThoughtClose
                          : block == Block::kText ? 0U
                                                  : kToken};
  if (token == tokens.invoke && !state.call_names.empty() &&
      (thought || block == Block::kText))
    return {Block::kToolBody, kToken | (thought ? kThoughtClose : 0U)};
  return {block, kToken};
}

template<class State, class Bytes>
[[nodiscard]] std::string HeldName(const State& state, const Bytes& bytes) {
  std::string output;
  for (auto id : state.call_prefix)
    output += bytes(id);
  return output;
}

template<class State, class Bytes>
[[nodiscard]] std::string Piece(const FramingTokens& tokens, const State& state,
                                std::uint32_t token, const Bytes& bytes) {
  const auto emission = ClassifyFrame(tokens, state, token).emit;
  auto result = emission & kHeld ? HeldName(state, bytes) : std::string{};
  if (emission & kThoughtOpen)
    result += kThinkOpen;
  if (emission & kThoughtClose)
    result += kThinkClose;
  if (emission & kToken)
    result += bytes(token);
  return result;
}

template<class State, class Bytes>
[[nodiscard]] std::string HeldText(const FramingTokens& tokens,
                                   const State& state,
                                   std::optional<std::uint32_t> unadvanced,
                                   const Bytes& bytes) {
  if (unadvanced && HeaderBlock(state.block) &&
      ClassifyFrame(tokens, state, *unadvanced).next == Block::kTool)
    return HeldName(state, bytes) + std::string(bytes(*unadvanced));
  if (!unadvanced && state.block == Block::kTool)
    return HeldName(state, bytes);
  return {};
}

template<class State>
void CommitFraming(const FramingTokens& tokens, State& state,
                   std::uint32_t token) {
  const auto transition = ClassifyFrame(tokens, state, token);
  if (transition.emit & kThoughtClose)
    state.thought_closed = true;
  if (token == tokens.header)
    state.call_prefix.clear();
  else if (HeaderBlock(state.block) && token != tokens.invoke)
    state.call_prefix.push_back(token);
  if (transition.next == Block::kText)
    state.content_streamed = true;
  state.block = transition.next;
}

}  // namespace gufo::models::inkling2
