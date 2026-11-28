// Typical acceptance of DSpark proposals (typical.hpp, host only): the rule
// and its guards on Inkling's blocks, that it never runs (nor touches the
// draw state) when off, greedy or guarded, and the exact window its
// repetition guard opens (plan/inkling2/I7B-DESIGN.md §3).
#include "src/models/inkling2/typical.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace i2 = gufo::models::inkling2;
namespace s = gufo::sampling;

namespace {

int g_failed = 0;
void Require(bool ok, const char* what, int line) {
  if (!ok) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
    ++g_failed;
  }
}
#define REQUIRE(x) Require((x), #x, __LINE__)

constexpr std::size_t kVocab = 16;

s::SamplingConfig Sampled(bool typical) {
  s::SamplingConfig c;
  c.temperature = 1.0F;
  c.seed = 7;
  c.typical_acceptance = typical;
  return c;
}

// Logits whose softmax gives `p` to `token` and spreads the rest evenly.
std::vector<float> Logits(s::TokenId token, double p) {
  std::vector<float> l(kVocab, 0.0F);
  const double rest = (1.0 - p) / (kVocab - 1);
  l[token] = static_cast<float>(std::log(p / rest));
  return l;
}

// KeepTypicalDraft with a counting target over `logits`.
bool Keep(s::SamplerState& w, i2::Block b, bool framing, s::TokenId d,
          const std::vector<float>& logits, int* calls) {
  return i2::KeepTypicalDraft(w, b, framing, d, [&] {
    ++*calls;
    return w.Distribution(logits);
  });
}

void TestBlocks() {
  using B = i2::Block;
  REQUIRE(i2::TypicalBlock(B::kText));
  REQUIRE(i2::TypicalBlock(B::kToolBody));
  for (B b : {B::kIdle, B::kAfterHeader, B::kThinking, B::kTool})
    REQUIRE(!i2::TypicalBlock(b));
}

void TestRule() {
  const auto logits = Logits(3, 0.3);  // p 0.3 >= 0.09: typical
  for (i2::Block b : {i2::Block::kText, i2::Block::kToolBody}) {
    s::SamplerState w(Sampled(true), {});
    int calls = 0;
    REQUIRE(Keep(w, b, false, 3, logits, &calls));
    REQUIRE(calls == 1);
  }
  // guarded blocks and framing / stop tokens: no distribution is built
  for (i2::Block b : {i2::Block::kIdle, i2::Block::kAfterHeader,
                      i2::Block::kThinking, i2::Block::kTool}) {
    s::SamplerState w(Sampled(true), {});
    int calls = 0;
    REQUIRE(!Keep(w, b, false, 3, logits, &calls));
    REQUIRE(calls == 0);
  }
  {
    s::SamplerState w(Sampled(true), {});
    int calls = 0;
    REQUIRE(!Keep(w, i2::Block::kText, true, 3, logits, &calls));
    REQUIRE(calls == 0);
  }
  // an atypical draft: p below min(0.09, 0.3 exp(-H)) (H ~ ln 15)
  {
    s::SamplerState w(Sampled(true), {});
    int calls = 0;
    const auto low = Logits(5, 0.001);
    const double h = std::log(15.0);  // about the entropy of the rest
    REQUIRE(0.001 <
            std::min(s::kTypicalEpsilon, s::kTypicalDelta * std::exp(-h)));
    REQUIRE(!Keep(w, i2::Block::kText, false, 5, low, &calls));
    REQUIRE(calls == 1);
    REQUIRE(w.TypicalAcceptanceOpen());  // no repetition signal
  }
  // a filtered draft (top-k 2 keeps the two best tokens): never kept
  {
    auto c = Sampled(true);
    c.top_k = 2;
    s::SamplerState w(c, {});
    auto l = Logits(3, 0.5);
    l[4] = l[3] - 0.1F;  // the second token; the draft 9 is filtered
    int calls = 0;
    REQUIRE(!Keep(w, i2::Block::kText, false, 9, l, &calls));
    REQUIRE(calls == 1);
  }
}

// Off, greedy and seeded greedy: never relaxed, and the draw state (RNG, the
// exact window) is untouched, so verification stays exact.
void TestExactWhenOff() {
  const auto logits = Logits(3, 0.3);
  for (int mode = 0; mode < 3; ++mode) {
    auto c = Sampled(mode != 0);
    if (mode >= 1)
      c.temperature = 0.0F;  // greedy (mode 2 also seeded)
    if (mode == 2)
      c.seed = 11;
    s::SamplerState w(c, {});
    const auto before = w.SaveDrawState();
    int calls = 0;
    for (i2::Block b : {i2::Block::kText, i2::Block::kToolBody})
      REQUIRE(!Keep(w, b, false, 3, logits, &calls));
    REQUIRE(calls == 0);
    const auto after = w.SaveDrawState();
    REQUIRE(after.rng == before.rng && after.pending == before.pending &&
            after.typical == before.typical);
  }
}

// A typical draft that would complete a 12-gram the reply generated twice in
// its last 2,048 tokens is refused and opens a 512-token exact window, which
// CopyDrawStateFrom publishes to the request's sampler.
void TestRepetitionGuard() {
  std::vector<s::TokenId> reply;
  constexpr s::TokenId kNext = 11;
  for (int copy = 0; copy < 3; ++copy) {
    for (s::TokenId t = 0; t < 11; ++t)
      reply.push_back(t);
    if (copy < 2)
      reply.push_back(kNext);
  }
  s::SamplerState request(Sampled(true), {});
  request.Accept(reply);
  s::SamplerState w = request;
  const auto logits = Logits(kNext, 0.3);
  int calls = 0;
  REQUIRE(w.TypicalAcceptanceOpen());
  REQUIRE(!Keep(w, i2::Block::kText, false, kNext, logits, &calls));
  REQUIRE(calls == 1);
  REQUIRE(!w.TypicalAcceptanceOpen());
  REQUIRE(w.typical_guard().cooldown().signals == 1);
  REQUIRE(w.typical_guard().cooldown().exact_until ==
          reply.size() + s::TypicalGuard::kExactWindow);
  // inside the window: refused before any distribution is built
  REQUIRE(!Keep(w, i2::Block::kText, false, 3, Logits(3, 0.3), &calls));
  REQUIRE(calls == 1);
  // the cycle publishes its draw state: the request is exact too
  REQUIRE(request.TypicalAcceptanceOpen());
  request.CopyDrawStateFrom(w);
  REQUIRE(!request.TypicalAcceptanceOpen());
  // a fresh token after the window: open again
  std::vector<s::TokenId> filler(s::TypicalGuard::kExactWindow, 15);
  request.Accept(filler);
  REQUIRE(request.TypicalAcceptanceOpen());
}

}  // namespace

int main() {
  TestBlocks();
  TestRule();
  TestExactWhenOff();
  TestRepetitionGuard();
  if (g_failed != 0) {
    std::fprintf(stderr, "inkling2 typical test: %d failed\n", g_failed);
    return 1;
  }
  std::printf("inkling2 typical test: OK\n");
  return 0;
}
