// Block framing (framing.hpp): the text each token streams.
#include "src/models/inkling2/framing.hpp"

#include <cstdio>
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
  CHECK_EQ(Stream(st, {3, 10, 11, 4, 1, 2, 12, 4}),
           std::string("<think>w10 w11 </think>w12 "));
}

void LaterThoughtStaysOutOfContent() {
  // text, thought, text: the later thought streams nothing.
  i2::FramingState st{.block = i2::Block::kAfterHeader};
  CHECK_EQ(Stream(st, {3, 10, 4, 1, 2, 11, 4, 1, 3, 12, 13, 4, 1, 2, 14, 4}),
           std::string("<think>w10 </think>w11 w14 "));
}

void ThoughtAfterAnswerStaysOutOfContent() {
  // answer, then a first thought: it streams nothing.
  i2::FramingState st{.block = i2::Block::kAfterHeader};
  CHECK_EQ(Stream(st, {2, 10, 4, 1, 3, 11, 12, 4, 1, 2, 13, 4}),
           std::string("w10 w13 "));
  // A bare answer (no <|content_text|>) counts as content too.
  i2::FramingState bare{.block = i2::Block::kAfterHeader};
  CHECK_EQ(Stream(bare, {10, 4, 1, 3, 11, 4}), std::string("w10 "));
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

}  // namespace

int main() {
  ThoughtThenAnswer();
  LaterThoughtStaysOutOfContent();
  ThoughtAfterAnswerStaysOutOfContent();
  AnswerWithoutThought();
  CallHeaderHeldAndDropped();
  std::puts(g_failed == 0 ? "inkling2 framing test: OK"
                          : "inkling2 framing test: FAILED");
  return g_failed == 0 ? 0 : 1;
}
