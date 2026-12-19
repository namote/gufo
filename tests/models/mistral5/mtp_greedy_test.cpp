// Greedy MTP decoding on the device equals autoregressive decoding: the same
// prompt, decoded token by token on one session and by MTP cycles (drafts
// from the model's MTP module, one verification pass per cycle, recurrent
// rollback and attention truncation on rejection) on another, commits the
// same tokens, in dense and sparse contexts and at three and seven drafts
// (both selection row widths). Reads the checkpoint named by
// GUFO_MISTRAL5_MODEL and skips (77) without it. Runs on the GPU.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/mistral5/mtp_cycle.hpp"
#include "src/models/mistral5/runtime/executor.hpp"

namespace m5 = gufo::models::mistral5;
namespace rt = gufo::models::mistral5::runtime;
namespace sampling = gufo::sampling;

namespace {

constexpr std::size_t kTokens = 96;

/// Fixed token ids (BOS first); the decode runs long enough to cross
/// several rejections.
const std::vector<std::int32_t> kPrompt{
    1,    1091, 1268, 6106, 1307, 1278, 18779, 1044, 1321, 1636,
    2425, 1278, 9478, 1307, 1278, 9106, 1046,  1785, 1349, 1032};

/// kPrompt repeated past `positions`: its decode runs in the sparse regime
/// (each query sees more positions than the indexer keeps).
std::vector<std::int32_t> LongPrompt(std::size_t positions) {
  std::vector<std::int32_t> out{1};
  while (out.size() <= positions)
    out.insert(out.end(), kPrompt.begin() + 1, kPrompt.end());
  return out;
}

/// Greedy decoding of kTokens tokens one row per pass.
std::vector<std::int32_t> Autoregressive(
    const std::shared_ptr<const rt::DeviceModel>& model, hipStream_t stream,
    const std::vector<std::int32_t>& prompt) {
  const auto vocab = rt::ConfigOf(*model).vocab;
  rt::Session session(model, stream);
  std::vector<float> logits(vocab);
  const auto chunk = session.chunk_rows();
  for (std::size_t first = 0; first < prompt.size(); first += chunk) {
    const auto n = std::min<std::size_t>(chunk, prompt.size() - first);
    session.Forward(std::span(prompt).subspan(first, n),
                    {.logits = logits.data()});
  }
  sampling::SamplerState sampler;
  std::vector<std::int32_t> out;
  while (out.size() < kTokens) {
    const auto t = static_cast<std::int32_t>(sampler.Sample(logits));
    sampler.Accept(static_cast<sampling::TokenId>(t));
    out.push_back(t);
    session.Advance(t, logits);
  }
  return out;
}

/// The same decode by MTP cycles of up to `drafts` drafts; false and a
/// message on the first differing token.
bool Cycles(const std::shared_ptr<const rt::DeviceModel>& model,
            hipStream_t stream, const std::vector<std::int32_t>& prompt,
            std::uint32_t drafts, gufo::core::speculative::WidthMode mode,
            const std::vector<std::int32_t>& want, const std::string& tag) {
  const auto vocab = rt::ConfigOf(*model).vocab;
  rt::Session session(model, stream);
  std::vector<float> frontier(vocab);
  const auto chunk = session.chunk_rows();
  for (std::size_t first = 0; first < prompt.size(); first += chunk) {
    const auto n = std::min<std::size_t>(chunk, prompt.size() - first);
    session.Forward(std::span(prompt).subspan(first, n),
                    {.logits = frontier.data()});
  }
  m5::MtpMeasures measures;
  m5::MtpChainState chain(drafts, mode, measures);
  sampling::SamplerState sampler;
  std::vector<std::int32_t> got;
  std::size_t drafted = 0, accepted = 0;
  while (got.size() < kTokens) {
    auto working = sampler;
    const auto result =
        m5::RunMtpCycle(session, chain, frontier, working,
                        {.max_tokens = kTokens - got.size(), .eos = -1});
    sampler.CopyDrawStateFrom(working);
    for (const auto t : result.tokens) {
      sampler.Accept(static_cast<sampling::TokenId>(t));
      got.push_back(t);
    }
    drafted += result.drafts;
    accepted += result.accepted;
  }
  std::cout << "mistral5 mtp greedy (" << tag << "): " << accepted << "/"
            << drafted << " drafts accepted\n";
  if (got != want) {
    std::size_t i = 0;
    while (i < got.size() && got[i] == want[i])
      ++i;
    std::cerr << "mistral5 mtp greedy (" << tag << "): token " << i
              << " differs (mtp " << got[i] << ", autoregressive " << want[i]
              << ")\n";
    return false;
  }
  if (drafted == 0)
    throw std::runtime_error(tag + ": no drafts were verified");
  return true;
}

/// Nine rows cross the packed projection's split-K threshold. Pair a
/// full verification with a decode row, then verify both lanes and reject
/// a suffix on the peer. Check each prediction against the isolated AR
/// sequence, including rows after each commit and change of leader.
bool BatchedVerification(const std::shared_ptr<const rt::DeviceModel>& model,
                         hipStream_t stream) {
  // "List the first forty prime numbers and explain how you found them."
  // At nine combined rows the old projection changed token eight.
  const std::vector<std::int32_t> prompt{
      1,     36,    3745, 69242, 1322, 7435, 1719, 1449,   1557, 1418,
      34037, 23665, 37,   3,     2550, 1327, 3682, 105280, 7891, 10329,
      1413,  26787, 4087, 2072,  5183, 4360, 1046, 4};
  const auto want = Autoregressive(model, stream, prompt);
  static_assert(kTokens % 8 == 0);
  for (const auto width : {8U, 4U}) {
    rt::Session target(model, stream), peer(model, stream);
    target.Forward(prompt, {});
    peer.Forward(std::span(kPrompt).first(9), {});
    const auto peer_rows = 9U - width;
    const auto vocab = target.vocab();
    std::vector<float> rows(std::size_t{width} * vocab),
        other(std::size_t{peer_rows} * vocab);
    for (std::size_t first = 0; first < want.size(); first += width) {
      const auto tokens = std::span(want).subspan(first, width);
      const auto step = first / width;
      rt::Session::BatchRows lanes[]{
          {&target, tokens, rows, true},
          {&peer,
           std::span(kPrompt).subspan(step % (kPrompt.size() - peer_rows + 1),
                                      peer_rows),
           other, peer_rows > 1}};
      if (step % 2)
        std::swap(lanes[0], lanes[1]);
      rt::Session::ForwardBatch(lanes);
      target.Commit(width);
      if (peer_rows > 1)
        peer.Commit(1);
      for (std::size_t i = 0; i < width && first + i + 1 < want.size(); ++i) {
        const auto row = std::span(rows).subspan(i * vocab, vocab);
        const auto got = std::max_element(row.begin(), row.end()) - row.begin();
        if (got != want[first + i + 1]) {
          std::cerr << "mistral5 batched verification: token " << first + i + 1
                    << " differs (batched " << got << ", autoregressive "
                    << want[first + i + 1] << ")\n";
          return false;
        }
      }
    }
  }
  return true;
}

}  // namespace

int main() {
  const char* path = std::getenv("GUFO_MISTRAL5_MODEL");
  if (!path || !*path) {
    std::cout << "mistral5 mtp greedy: skip (GUFO_MISTRAL5_MODEL unset)\n";
    return 77;
  }
  try {
    using gufo::core::speculative::WidthMode;
    rt::LoadOptions options;
    options.chunk_rows = 512;
    options.draft_tokens = 7;
    options.batch_sessions = 2;
    // Room for a prompt past the indexer's keep and its decode.
    options.context = 8192;
    bool ok = true;
    for (const int bits : {0, 4, 6, 8}) {
      options.kvarn_bits = bits;
      std::cout << "MTP greedy kvarn=" << bits << std::endl;
      const auto model = rt::LoadDeviceModel(path, options);
      const auto top_k = rt::ConfigOf(*model).attention.indexer.top_k;
      hipStream_t stream{};
      if (hipStreamCreate(&stream) != hipSuccess)
        throw std::runtime_error("cannot create a stream");
      // Dense contexts: up to three drafts (the narrow selection rows) and
      // seven (the wide ones), fixed and adaptive widths.
      const auto want = Autoregressive(model, stream, kPrompt);
      for (const auto mode : {WidthMode::kFixed, WidthMode::kAdaptive})
        for (const std::uint32_t drafts : {3U, 7U})
          ok = Cycles(model, stream, kPrompt, drafts, mode, want,
                      std::string(mode == WidthMode::kFixed ? "fixed"
                                                            : "adaptive") +
                          ", " + std::to_string(drafts) + " drafts") &&
               ok;
      ok = BatchedVerification(model, stream) && ok;
      // The boundary: verification passes whose earlier rows still see at
      // most top-k positions while their last row sees more.
      auto boundary = LongPrompt(top_k);
      boundary.resize(top_k - 3);
      ok = Cycles(model, stream, boundary, 7, WidthMode::kFixed,
                  Autoregressive(model, stream, boundary),
                  "top-k boundary, 7 drafts") &&
           ok;
      // Sparse contexts: verification rows past the indexer's keep.
      auto prompt = LongPrompt(top_k);
      if (prompt.size() + kTokens + 8 > options.context)
        throw std::runtime_error("the sparse case needs a larger context");
      ok = Cycles(model, stream, prompt, 7, WidthMode::kFixed,
                  Autoregressive(model, stream, prompt), "sparse, 7 drafts") &&
           ok;
      (void)hipStreamDestroy(stream);
    }
    if (!ok)
      return 1;
    std::cout << "mistral5 mtp greedy: ok\n";
  } catch (const std::exception& e) {
    std::cerr << "mistral5 mtp greedy: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
