// Block framing (framing.hpp): the text each token streams.
#include "src/models/inkling2/framing.hpp"

#include <cstdio>
#include <optional>
#include <string>
#include <vector>

namespace i2 = gufo::models::inkling2;

namespace {

int g_failed = 0;
#define CHECK_EQ(a, b)                                                        \
  do {                                                                        \
    const auto& x = (a);                                                      \
    const auto& y = (b);                                                      \
    if (x != y) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d: \"%s\" != \"%s\"\n", __FILE__,        \
                   __LINE__, std::string(x).c_str(), std::string(y).c_str()); \
      ++g_failed;                                                             \
    }                                                                         \
  } while (0)

// Ids: 1 header, 2 text, 3 thinking, 4 end_message, 5 invoke; 10+ words.
const i2::FramingTokens kT{
    .header = 1, .text = 2, .thinking = 3, .end_message = 4, .invoke = 5};
std::string Bytes(std::uint32_t id) {
  switch (id) {
    case 1:
      return "<|message_model|>";
    case 2:
      return "<|content_text|>";
    case 3:
      return "<|content_thinking|>";
    case 4:
      return "<|end_message|>";
    case 5:
      return "<|content_invoke_tool_json|>";
    case 40:  // a literal tag the model writes in a thought (ordinary tokens)
      return "\"<think>literal</think>\" ";
    default:
      return "w" + std::to_string(id) + " ";
  }
}

std::string Stream(i2::FramingState st, const std::vector<std::uint32_t>& ids) {
  std::string out;
  for (const auto id : ids) {
    out += i2::Piece(kT, st, id, Bytes);
    i2::CommitFraming(kT, st, id);
  }
  return out;
}

void ThoughtThenAnswer() {
  // The prompt ends with the assistant header.
  i2::FramingState st{.block = i2::Block::kAfterHeader};
  CHECK_EQ(
      Stream(st, {3, 10, 11, 4, 1, 2, 12, 4}),
      std::string(
          "<|message_model|><|content_thinking|>w10 w11 <|end_message|>w12 "));
}

void LiteralTagStaysInTheThought() {
  // The thought streams its control tokens' spelling, so a quoted </think>
  // is thought text and only <|end_message|> closes it (I11 N2).
  i2::FramingState st{.block = i2::Block::kAfterHeader};
  CHECK_EQ(Stream(st, {3, 10, 40, 11, 4, 1, 2, 12, 4}),
           std::string(i2::kThinkOpen) + "w10 \"<think>literal</think>\" w11 " +
               std::string(i2::kThinkClose) + "w12 ");
  CHECK_EQ(std::string(i2::kThinkOpen),
           std::string("<|message_model|><|content_thinking|>"));
  CHECK_EQ(std::string(i2::kThinkClose), std::string("<|end_message|>"));
}

void LaterThoughtStreamsInPlace() {
  // thought, text, thought, text: the later thought streams its delimiters
  // in place, and the splitter joins it to the reasoning (#1427).
  i2::FramingState st{.block = i2::Block::kAfterHeader};
  CHECK_EQ(
      Stream(st, {3, 10, 4, 1, 2, 11, 4, 1, 3, 12, 13, 4, 1, 2, 14, 4}),
      std::string("<|message_model|><|content_thinking|>w10 <|end_message|>"
                  "w11 <|message_model|><|content_thinking|>w12 w13 "
                  "<|end_message|>w14 "));
}

void ThoughtAfterAnswerStreamsInPlace() {
  // answer, then a first thought: it streams after the answer text.
  i2::FramingState st{.block = i2::Block::kAfterHeader};
  CHECK_EQ(Stream(st, {2, 10, 4, 1, 3, 11, 12, 4, 1, 2, 13, 4}),
           std::string("w10 <|message_model|><|content_thinking|>w11 w12 "
                       "<|end_message|>w13 "));
  // A bare answer (no <|content_text|>) counts as content too.
  i2::FramingState bare{.block = i2::Block::kAfterHeader};
  CHECK_EQ(Stream(bare, {10, 4, 1, 3, 11, 4}),
           std::string("w10 <|message_model|><|content_thinking|>w11 "
                       "<|end_message|>"));
}

void AnswerWithoutThought() {
  i2::FramingState st{.block = i2::Block::kAfterHeader};
  CHECK_EQ(Stream(st, {2, 10, 11, 4}), std::string("w10 w11 "));
  // A response written right after the header, no <|content_text|>.
  i2::FramingState bare{.block = i2::Block::kAfterHeader};
  CHECK_EQ(Stream(bare, {10, 11, 4}), std::string("w10 w11 "));
}

void CallHeaderHeldAndDropped() {
  // A declared name (tokens 20 21) is held and dropped at the invoke token.
  i2::FramingState st{.block = i2::Block::kAfterHeader};
  st.call_names = {{20, 21}};
  CHECK_EQ(Stream(st, {20, 21, 5, 30, 4}),
           std::string("<|content_invoke_tool_json|>w30 <|end_message|>"));
  // Not a name after all: the held words are text.
  i2::FramingState text{.block = i2::Block::kAfterHeader};
  text.call_names = {{20, 21}};
  CHECK_EQ(Stream(text, {20, 31, 4}), std::string("w20 w31 "));
}

void CallInsideAThought() {
  // A call header straight inside a thought ends it (the grammar allows it):
  // the thought closes and the call streams whole, with its closer.
  i2::FramingState st{.block = i2::Block::kAfterHeader};
  st.call_names = {{20}};
  CHECK_EQ(Stream(st, {3, 10, 5, 30, 4}),
           std::string("<|message_model|><|content_thinking|>w10 "
                       "<|end_message|><|content_invoke_tool_json|>w30 "
                       "<|end_message|>"));
  // Inside a later thought the call closes it the same way.
  i2::FramingState later{.block = i2::Block::kAfterHeader};
  later.call_names = {{20}};
  CHECK_EQ(
      Stream(later, {3, 10, 4, 1, 2, 11, 4, 1, 3, 12, 5, 30, 4}),
      std::string("<|message_model|><|content_thinking|>w10 <|end_message|>w11 "
                  "<|message_model|><|content_thinking|>w12 <|end_message|>"
                  "<|content_invoke_tool_json|>w30 <|end_message|>"));
  // Without declared tools the invoke token is thought text.
  i2::FramingState plain{.block = i2::Block::kAfterHeader};
  CHECK_EQ(Stream(plain, {3, 10, 5, 4}),
           std::string("<|message_model|><|content_thinking|>w10 "
                       "<|content_invoke_tool_json|><|end_message|>"));
}

void HeldHeaderEndsTheReply() {
  // Generation stops while a declared name's tokens are held: they are text.
  i2::FramingState st{.block = i2::Block::kAfterHeader};
  st.call_names = {{20, 21}};
  CHECK_EQ(Stream(st, {20}), std::string());
  i2::FramingState held = st;
  for (const auto id : {20U})
    i2::CommitFraming(kT, held, id);
  CHECK_EQ(i2::HeldText(kT, held, std::nullopt, Bytes), std::string("w20 "));
  // A selected token not committed yet that continues the name counts too.
  CHECK_EQ(i2::HeldText(kT, held, std::optional<std::uint32_t>(21), Bytes),
           std::string("w20 w21 "));
  // One that settled the header (here: not a name, streamed as text) adds
  // nothing more.
  CHECK_EQ(i2::HeldText(kT, held, std::optional<std::uint32_t>(31), Bytes),
           std::string());
  CHECK_EQ(i2::HeldText(kT, held, std::optional<std::uint32_t>(5), Bytes),
           std::string());
  // Nothing is held outside a header, or after one with no name yet.
  i2::FramingState after{.block = i2::Block::kAfterHeader};
  CHECK_EQ(i2::HeldText(kT, after, std::nullopt, Bytes), std::string());
  i2::FramingState text{.block = i2::Block::kText};
  CHECK_EQ(i2::HeldText(kT, text, std::optional<std::uint32_t>(10), Bytes),
           std::string());
}

// usage reasoning_tokens: the first thought, without its delimiters.
void CountsThoughtTokens() {
  const auto n = [](std::vector<std::uint32_t> g) {
    return std::to_string(i2::ThoughtTokens(kT, g));
  };
  CHECK_EQ(n({3, 10, 11, 12, 4, 1, 2, 20, 4}), "3");           // R then A
  CHECK_EQ(n({1, 3, 10, 4, 1, 2, 20, 4}), "1");                // header first
  CHECK_EQ(n({2, 20, 4, 1, 3, 10, 11, 4, 1, 2, 21, 4}), "2");  // after text
  CHECK_EQ(n({3, 10, 4, 1, 2, 20, 4, 1, 3, 11, 12, 4}), "1");  // first only
  CHECK_EQ(n({3, 10, 11}), "2");                               // cut in thought
  CHECK_EQ(n({3, 10, 5, 30, 4}), "1");  // a call ends the thought
  CHECK_EQ(n({1, 3, 10, 5, 30, 4}), "1");
  CHECK_EQ(n({3, 10, 1, 2, 20, 4}), "1");  // a header ends it
  CHECK_EQ(n({2, 20, 3, 4}), "0");         // no opener
  CHECK_EQ(n({}), "0");
}

}  // namespace

int main() {
  CountsThoughtTokens();
  ThoughtThenAnswer();
  LiteralTagStaysInTheThought();
  LaterThoughtStreamsInPlace();
  ThoughtAfterAnswerStreamsInPlace();
  AnswerWithoutThought();
  CallHeaderHeldAndDropped();
  HeldHeaderEndsTheReply();
  CallInsideAThought();
  std::puts(g_failed == 0 ? "inkling2 framing test: OK"
                          : "inkling2 framing test: FAILED");
  return g_failed == 0 ? 0 : 1;
}
