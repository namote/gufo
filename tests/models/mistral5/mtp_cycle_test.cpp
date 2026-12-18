// The Mistral 5 MTP cycle (mtp_cycle.hpp) over a scripted target: greedy
// decoding through drafts and verification commits exactly the tokens
// autoregressive decoding selects, under penalties, every width mode and
// draft budget; a stop ends the request at the same token; a draft failure
// restores the request's draws, width history and MTP frontier; sampled
// cycles commit only verified rows. A draft head over a subset of the
// vocabulary proposes only its tokens and leaves greedy output unchanged.

#include "src/models/mistral5/mtp_cycle.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace m5 = gufo::models::mistral5;
namespace sampling = gufo::sampling;
namespace spec = gufo::core::speculative;

namespace {

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

constexpr std::uint32_t kVocab = 24;

/// A deterministic "model": the logits after a prefix depend on its last
/// two tokens and its length.
void Logits(std::span<const std::int32_t> prefix, std::span<float> out) {
  const std::uint32_t a = prefix.empty() ? 7 : prefix.back();
  const std::uint32_t b = prefix.size() < 2 ? 3 : prefix[prefix.size() - 2];
  const std::uint32_t n = static_cast<std::uint32_t>(prefix.size());
  for (std::uint32_t t = 0; t < kVocab; ++t)
    out[t] =
        static_cast<float>((a * 37 + b * 11 + t * 29 + n * 5) % 101) / 10.0F;
}

/// The session contract RunMtpCycle drives: committed tokens, a draft head
/// that agrees with the target except on every `miss`-th draft, recorded
/// verification and its commit.
struct Target {
  std::vector<std::int32_t> tokens;
  std::uint32_t context{4096}, verify{4}, mtp{}, draws{}, miss{3};
  std::vector<std::int32_t> drafting, verifying;
  /// The draft head's token ids (empty: the whole vocabulary).
  std::vector<std::int32_t> ids;
  std::size_t outside{};  ///< verified drafts outside `ids`
  bool fail_draft{}, fail_commit{};
  std::size_t resets{};
  std::size_t verifications{}, rewinds{};

  std::uint32_t vocab() const { return kVocab; }
  std::uint32_t position() const {
    return static_cast<std::uint32_t>(tokens.size());
  }
  std::uint32_t room() const { return context - position(); }
  std::uint32_t verify_rows() const { return verify; }
  std::uint32_t mtp_position() const { return mtp; }
  std::uint32_t draft_rows() const {
    return ids.empty() ? kVocab : static_cast<std::uint32_t>(ids.size());
  }
  std::span<const std::int32_t> draft_ids() const { return ids; }
  void MtpRewind(std::uint32_t p) {
    ++rewinds;
    mtp = p;
  }
  void Advance(std::int32_t token, std::span<float> logits) {
    Require(verifying.empty(), "advance during a verification");
    tokens.push_back(token);
    drafting.clear();
    Logits(tokens, logits);
  }
  void Draft(std::int32_t token, std::span<float> logits) {
    if (fail_draft)
      throw std::runtime_error("draft failure");
    if (drafting.empty())
      drafting = tokens;
    drafting.push_back(token);
    mtp = static_cast<std::uint32_t>(drafting.size());
    std::vector<float> all(kVocab);
    Logits(drafting, all);
    if (++draws % miss == 0) {
      // A wrong draft: the best token moves.
      const auto best = std::max_element(all.begin(), all.end());
      const auto other = (best - all.begin() + 5) % kVocab;
      std::swap(*best, all[other]);
    }
    Require(logits.size() == draft_rows(), "one draft row");
    for (std::size_t i = 0; i < logits.size(); ++i)
      logits[i] = all[ids.empty() ? i : static_cast<std::size_t>(ids[i])];
  }
  void Verify(std::span<const std::int32_t> chain, std::span<float> rows) {
    Require(verifying.empty(), "verification without a commit");
    Require(chain.size() >= 2 && chain.size() <= verify, "verification width");
    ++verifications;
    for (std::size_t i = 1; i < chain.size(); ++i)
      outside += !ids.empty() &&
                 std::find(ids.begin(), ids.end(), chain[i]) == ids.end();
    verifying.assign(chain.begin(), chain.end());
    auto prefix = tokens;
    for (std::size_t i = 0; i < chain.size(); ++i) {
      prefix.push_back(chain[i]);
      Logits(prefix, rows.subspan(i * kVocab, kVocab));
    }
  }
  void Reset() {
    ++resets;
    tokens.clear();
    verifying.clear();
    drafting.clear();
    mtp = 0;
  }
  void Commit(std::uint32_t keep) {
    if (fail_commit)
      throw std::runtime_error("commit failure");
    Require(keep >= 1 && keep <= verifying.size(), "commit range");
    tokens.insert(tokens.end(), verifying.begin(), verifying.begin() + keep);
    verifying.clear();
    drafting.clear();
  }
};

sampling::SamplingConfig Greedy(float repeat) {
  sampling::SamplingConfig c;
  c.repeat_penalty = repeat;
  return c;
}

/// Autoregressive greedy decoding: `count` tokens, or up to the stop.
std::vector<std::int32_t> Autoregressive(const std::vector<std::int32_t>& p,
                                         const sampling::SamplingConfig& c,
                                         std::size_t count, std::int32_t eos,
                                         bool* stopped) {
  sampling::SamplerState sampler(c);
  auto prefix = p;
  std::vector<float> logits(kVocab);
  std::vector<std::int32_t> out;
  *stopped = false;
  while (out.size() < count) {
    Logits(prefix, logits);
    const auto t = static_cast<std::int32_t>(sampler.Sample(logits));
    if (t == eos) {
      *stopped = true;
      break;
    }
    sampler.Accept(static_cast<sampling::TokenId>(t));
    prefix.push_back(t);
    out.push_back(t);
  }
  return out;
}

struct Run {
  std::vector<std::int32_t> tokens;
  bool stopped{};
  std::size_t drafts{}, accepted{}, verifications{}, outside{};
};

/// Every token but each third: a draft head that cannot propose a third of
/// the vocabulary.
std::vector<std::int32_t> Subset() {
  std::vector<std::int32_t> ids;
  for (std::int32_t t = 0; t < static_cast<std::int32_t>(kVocab); ++t)
    if (t % 3 != 1)
      ids.push_back(t);
  return ids;
}

/// The runner's loop: one cycle per step on a working sampler, the draws
/// published and the committed tokens accepted on the request's sampler.
Run Cycles(const std::vector<std::int32_t>& prompt,
           const sampling::SamplingConfig& c, std::size_t count,
           std::int32_t eos, std::uint32_t drafts, spec::WidthMode mode,
           std::uint32_t miss, std::vector<std::int32_t> ids = {}) {
  Target target;
  target.ids = std::move(ids);
  target.tokens = prompt;
  target.verify = drafts + 1;
  target.miss = miss;
  m5::MtpChainState chain(drafts, mode);
  sampling::SamplerState sampler(c);
  std::vector<float> frontier(kVocab);
  Logits(prompt, frontier);
  Run run;
  while (run.tokens.size() < count) {
    auto working = sampler;
    const auto result =
        m5::RunMtpCycle(target, chain, frontier, working,
                        {.max_tokens = count - run.tokens.size(),
                         .eos = eos,
                         .stop_at_eos = true});
    sampler.CopyDrawStateFrom(working);
    for (const auto t : result.tokens) {
      sampler.Accept(static_cast<sampling::TokenId>(t));
      run.tokens.push_back(t);
    }
    run.drafts += result.drafts;
    run.accepted += result.accepted;
    Require(target.position() == prompt.size() + run.tokens.size(),
            "the session advances by the committed tokens");
    if (result.stop) {
      run.stopped = true;
      break;
    }
    Require(!result.tokens.empty(), "a cycle without a stop commits a token");
  }
  run.verifications = target.verifications;
  run.outside = target.outside;
  return run;
}

void GreedyEqualsAutoregressive() {
  const std::vector<std::int32_t> prompt{1, 4, 9, 16};
  std::size_t verified = 0, accepted = 0;
  for (const float repeat : {1.0F, 1.3F})
    for (const auto mode :
         {spec::WidthMode::kFixed, spec::WidthMode::kAdaptive})
      for (const std::uint32_t drafts : {1U, 3U, 7U})
        for (const std::uint32_t miss : {2U, 3U, 1000U})
          for (const bool subset : {false, true}) {
            bool stopped = false;
            const auto want =
                Autoregressive(prompt, Greedy(repeat), 64, -1, &stopped);
            const auto got =
                Cycles(prompt, Greedy(repeat), 64, -1, drafts, mode, miss,
                       subset ? Subset() : std::vector<std::int32_t>{});
            Require(got.tokens == want,
                    "greedy MTP output equals autoregressive decoding "
                    "(drafts " +
                        std::to_string(drafts) + ", miss " +
                        std::to_string(miss) + ", subset " +
                        std::to_string(subset) + ")");
            Require(got.accepted <= got.drafts, "accepted drafts were drafted");
            Require(got.outside == 0,
                    "a subset draft head proposes only its tokens");
            verified += got.verifications;
            accepted += got.accepted;
          }
  Require(verified > 0 && accepted > 0,
          "the cycles drafted and verified and kept drafts");
}

void StopMatchesAutoregressive() {
  const std::vector<std::int32_t> prompt{2, 3};
  // A stop token the greedy chain reaches: the autoregressive run's tenth.
  bool stopped = false;
  const auto plain = Autoregressive(prompt, Greedy(1.0F), 40, -1, &stopped);
  const auto eos = plain[9];
  const auto want = Autoregressive(prompt, Greedy(1.0F), 40, eos, &stopped);
  Require(stopped, "the autoregressive run stops");
  for (const std::uint32_t drafts : {1U, 4U}) {
    const auto got = Cycles(prompt, Greedy(1.0F), 40, eos, drafts,
                            spec::WidthMode::kFixed, 1000);
    Require(got.stopped && got.tokens == want,
            "MTP stops where autoregressive decoding stops");
  }
}

void DraftFailureRestores() {
  Target target;
  target.tokens = {5, 6, 7};
  target.verify = 4;
  target.mtp = 2;
  target.fail_draft = true;
  m5::MtpChainState chain(3, spec::WidthMode::kFixed);
  auto c = Greedy(1.0F);
  c.temperature = 0.8F;
  c.seed = 42;
  sampling::SamplerState sampler(c);
  sampling::SamplerState reference(c);
  std::vector<float> frontier(kVocab);
  Logits(target.tokens, frontier);
  bool threw = false;
  try {
    (void)m5::RunMtpCycle(target, chain, frontier, sampler,
                          {.max_tokens = 8, .eos = -1});
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Require(threw, "the draft failure propagates");
  Require(target.rewinds == 1 && target.mtp == 2,
          "the MTP frontier is rewound to the cycle's start");
  Require(target.position() == 3 && target.verifications == 0,
          "nothing reached the target");
  // The failed cycle left the request's sampler where it started: its
  // next draws are those of an untouched sampler.
  for (int i = 0; i < 8; ++i) {
    std::vector<float> a(frontier), b(frontier);
    Require(sampler.Sample(a) == reference.Sample(b),
            "the request's draws are restored");
  }
}

void CommitFailureResets() {
  Target target;
  target.tokens = {5, 6, 7};
  target.verify = 4;
  target.fail_commit = true;
  m5::MtpChainState chain(3, spec::WidthMode::kFixed);
  sampling::SamplerState sampler(Greedy(1.0F));
  std::vector<float> frontier(kVocab);
  Logits(target.tokens, frontier);
  bool threw = false;
  try {
    (void)m5::RunMtpCycle(target, chain, frontier, sampler,
                          {.max_tokens = 8, .eos = -1});
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Require(threw && target.verifications == 1,
          "the commit failure propagates after a verification");
  Require(target.resets == 1 && target.verifying.empty(),
          "a failure between verification and commit resets the target");
}

void SampledCommitsVerifiedRows() {
  const std::vector<std::int32_t> prompt{8, 1};
  auto c = Greedy(1.0F);
  c.temperature = 0.7F;
  c.seed = 7;
  const auto run = Cycles(prompt, c, 48, -1, 3, spec::WidthMode::kFixed, 1000);
  Require(run.tokens.size() == 48, "sampled cycles fill the budget");
  Require(run.accepted > 0,
          "sampled drafts from the target's own logits are "
          "accepted");
  // Seeded sampling is reproducible.
  const auto again =
      Cycles(prompt, c, 48, -1, 3, spec::WidthMode::kFixed, 1000);
  Require(again.tokens == run.tokens, "seeded MTP decoding is reproducible");
  // Proposals drawn over a subset head: only its tokens, still accepted.
  const auto subset =
      Cycles(prompt, c, 48, -1, 3, spec::WidthMode::kFixed, 1000, Subset());
  Require(
      subset.tokens.size() == 48 && subset.accepted > 0 && subset.outside == 0,
      "sampled subset proposals are its tokens and are accepted");
}

}  // namespace

int main() {
  try {
    GreedyEqualsAutoregressive();
    StopMatchesAutoregressive();
    DraftFailureRestores();
    CommitFailureResets();
    SampledCommitsVerifiedRows();
    std::cout << "mistral5 mtp cycle: ok\n";
  } catch (const std::exception& e) {
    std::cerr << "mistral5 mtp cycle: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
