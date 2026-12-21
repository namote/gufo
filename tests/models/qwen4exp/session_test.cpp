#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <functional>
#include <future>
#include <iostream>
#include <latch>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/cli/serve/inference_backend.hpp"
#include "src/core/hip/kv_block_pool.hpp"
#include "src/core/text/runner_pool.hpp"
#include "src/families/qwen/chat_template.hpp"
#include "src/models/qwen4exp/draft_vocab.hpp"
#include "src/models/qwen4exp/engine.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/runtime/executor.hpp"
#include "src/models/qwen4exp/text_runner.hpp"
#include "tests/models/qwen4exp/mtp_replay.hpp"
#include "tests/support/sampling_cases.hpp"

namespace qfn = gufo::models::qwen4exp;
namespace sampling = gufo::sampling;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

void RequireExact(std::span<const float> expected,
                  std::span<const float> actual, const std::string& message) {
  Require(expected.size() == actual.size() &&
              std::memcmp(expected.data(), actual.data(),
                          expected.size_bytes()) == 0,
          message);
}

void CheckSnapshotDuringDecode(const std::shared_ptr<qfn::Model>& model,
                               bool warm_storage, bool protect_rows = false) {
  std::string error;
  const auto mode = gufo::core::SessionMode::kAutoregressive;
  auto decoding = model->CreateSession(mode, 128, &error);
  auto reference = model->CreateSession(mode, 128, &error);
  auto frozen = model->CreateSession(mode, 128, &error);
  Require(decoding && reference && frozen, error);
  const auto prompt = model->Tokenize("Continue: red, blue, red, blue,");
  for (auto* session : {decoding.get(), reference.get(), frozen.get()})
    Require(session->Sync(prompt, &error), error);
  auto expected_snapshot =
      (warm_storage ? frozen : reference)->SaveSnapshot(&error);
  Require(expected_snapshot != nullptr, error);
  std::unique_ptr<qfn::SessionSnapshot> prefix_checkpoint;
  if (protect_rows) {
    prefix_checkpoint = frozen->SaveSnapshot(&error);
    Require(prefix_checkpoint != nullptr, error);
    auto extended = prompt;
    extended.push_back(prompt.front());
    Require(frozen->Sync(extended, &error), error);
    expected_snapshot =
        frozen->SaveSnapshot(&error, qfn::Session::SnapshotMode::kMaterialized);
    Require(expected_snapshot != nullptr, error);
  }

  // Warm the one-token shape before testing capture or eager execution.
  Require(decoding->Evaluate(prompt.front(), &error) &&
              reference->Evaluate(prompt.front(), &error),
          error);
  std::unique_ptr<qfn::SessionSnapshot> concurrent_snapshot;
  std::string snapshot_error;
  unsigned checkpoints = 0;
  decoding->SetCancellationCheck([&] {
    // Forward checks once before capture and again at its first layer.
    if (++checkpoints == 2) {
      try {
        concurrent_snapshot = std::async(std::launch::async, [&] {
                                return frozen->SaveSnapshot(&snapshot_error);
                              }).get();
      } catch (const std::exception& e) {
        snapshot_error = e.what();
        throw;
      }
    }
    return false;
  });
  const bool evaluated = decoding->Evaluate(prompt.back(), &error);
  Require(evaluated, error + "; peer snapshot: " + snapshot_error);
  decoding->SetCancellationCheck({});
  Require(concurrent_snapshot != nullptr, snapshot_error);
  // Restore shares the executor's stream and follows its completed forward.
  // The captured checkpoint must preserve its suffix before the rewind.
  if (prefix_checkpoint)
    Require(frozen->RestoreSnapshot(*prefix_checkpoint, &error), error);
  Require(concurrent_snapshot->bytes().size() ==
                  expected_snapshot->bytes().size() &&
              std::memcmp(concurrent_snapshot->bytes().data(),
                          expected_snapshot->bytes().data(),
                          expected_snapshot->bytes().size()) == 0,
          "decode graph capture changed a peer snapshot");
  Require(reference->Evaluate(prompt.back(), &error), error);
  RequireExact(reference->Logits(), decoding->Logits(),
               "snapshot capture changed decode logits");
  Require(decoding->Evaluate(prompt.front(), &error) &&
              reference->Evaluate(prompt.front(), &error),
          error);
  RequireExact(reference->Logits(), decoding->Logits(),
               "snapshot capture changed graph replay logits");
  Require((decoding->Memory().graph_count != 0) ==
              (model->DecodeConcurrency() == 1),
          "decode graph policy disagrees with serving capacity");
  std::cout << "peer snapshot bytes and decode logits exact\n";
}

void CheckFailureRecovery(const std::shared_ptr<qfn::Model>& model) {
  std::string error;
  auto session = model->CreateSession(
      model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                      : gufo::core::SessionMode::kAutoregressive,
      4096, &error);
  Require(session != nullptr, error);
  const auto initial_bytes = session->AllocatedBytes();
  const auto& c = model->config();
  // Rollback rows are reserved on the first speculative forward, so a fresh
  // session holds none and its text-state bound still includes them. With
  // the deferred GDN verify, the first row per linear layer is its conv
  // history plus two GDN update records, not a full recurrent state.
  Require(session->Memory().rollback_bytes == 0,
          "unused deep rollback state was allocated eagerly");
  const auto first_rollback_row_bytes =
      std::size_t{c.num_layers - c.num_layers / c.full_attention_interval} *
      (std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels() +
       qfn::rocm::GdnRollbackRowFloats(0, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                       c.ssm_head_dim)) *
      sizeof(float);
  Require(model->BaseSessionBytes(gufo::core::SessionMode::kSpeculative, 4096) >
              initial_bytes + first_rollback_row_bytes,
          "unused deep rollback state was allocated eagerly");
  const auto pattern =
      model->Tokenize("Explain virtual memory in a short sentence.");
  std::vector<std::int32_t> prompt(2048);
  for (std::size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = pattern[i % pattern.size()];
  Require(session->Sync(prompt, &error), error);
  const std::vector<float> expected(session->Logits().begin(),
                                    session->Logits().end());
  const auto snapshot = session->SaveSnapshot(&error);
  Require(snapshot != nullptr, error);
  Require(snapshot->SizeBytes() < 200ULL * 1024 * 1024,
          "short prompt snapshot retains a full prefill hidden buffer");

  auto peer = model->CreateSession(gufo::core::SessionMode::kAutoregressive, 64,
                                   &error);
  Require(peer && peer->Sync(pattern, &error), error);
  const std::vector<float> peer_expected(peer->Logits().begin(),
                                         peer->Logits().end());
  unsigned checks = 0;
  for (const unsigned stop_at : {3U, 4U, 6U}) {
    peer->Reset();
    checks = 0;
    // Exercise both sides of PLE and reuse its mapped reader buffer in
    // another request immediately after cancellation.
    session->SetCancellationCheck([&] { return ++checks >= stop_at; });
    Require(!session->Evaluate(prompt.front(), &error) && !session->IsValid(),
            "cancelled mutation left a reusable session");
    Require(session->Tokens().empty() && session->Logits().empty() &&
                !session->SaveSnapshot(&error),
            "poisoned state exposed reusable tokens, logits or a snapshot");
    session->SetCancellationCheck({});
    Require(peer->Sync(pattern, &error), error);
    RequireExact(peer_expected, peer->Logits(),
                 "cancelled forward left pinned inputs in use");
    Require(session->Sync(prompt, &error) && session->IsValid(), error);
    RequireExact(expected, session->Logits(),
                 "Sync reused partially mutated state");
  }

  checks = 0;
  session->SetCancellationCheck([&] { return ++checks >= 3; });
  Require(!session->RestoreSnapshot(*snapshot, &error),
          "snapshot restoration ignored cancellation");
  session->SetCancellationCheck({});
  Require(session->Sync(prompt, &error), error);
  RequireExact(expected, session->Logits(),
               "cancelled restore leaked device state");
  Require(session->AllocatedBytes() == initial_bytes,
          "reset retained rollback allocations");
  std::cout
      << "cancelled forward/restore recover exactly; rollback starts empty\n";
}

// A pass cancelled part-way can stop between a decode combine and the fused
// HC mixer that would have run it (HcMixQ8Fused, item 5c), with a deferred
// MoE epilogue pending as well. That leftover must never run in the next
// pass: batch decode, MTP batch decode and score passes on peers right after
// the cancel give the uncancelled results exactly, and the cancelled session
// resyncs to the uncancelled logits.
namespace gufo::models::qwen4exp::rocm {
// Turns the chained recurrent state (GdnChainWords) off for reference runs
// and reads the chain's length.
struct ExecutorTestAccess {
  static void SetGdnChain(Model& model, bool on) {
    model.executor_->gdn_chain_enabled_ = on;
  }
  static std::uint32_t ChainRows(const qwen4exp::Session& session) {
    const std::lock_guard lock(session.session_->chain_.mutex);
    return session.session_->chain_.rows;
  }
  static std::size_t DraftHeadCopyBytes(const Model& model) {
    return model.device_->DraftHeadCopyBytes();
  }
  static bool HasDraftExtras(const Model& model) {
    return model.device_->has_draft_table() ||
           model.device_->draft_sketch().codes != nullptr;
  }
};
}  // namespace gufo::models::qwen4exp::rocm

/// Every reader of the recurrent states while a decode chain is pending:
/// session A decodes chained, B with
/// chaining off, from the same prompt, and each reader must see the same
/// bytes or logits. A reader that forgot to store the chain would read A's
/// stale states. Readers: snapshot payloads (also restored into a chained
/// session), scoring passes, a batch pass with a peer, a prefill extension,
/// MTP verifications with rejected suffixes (when the model has MTP), and a
/// reset.
void CheckChainedReaders(const std::shared_ptr<qfn::Model>& model) {
  using Access = qfn::rocm::ExecutorTestAccess;
  struct Restore {
    qfn::Model& model;
    ~Restore() { Access::SetGdnChain(model, true); }
  } restore_chain{*model};
  std::string error;
  const auto mode = model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                                    : gufo::core::SessionMode::kAutoregressive;
  const auto prompt = model->Tokenize(
      "Continue the list with one color per item: red, blue, green, red,");
  auto a = model->CreateSession(mode, 512, &error);
  auto b = model->CreateSession(mode, 512, &error);
  auto c = model->CreateSession(mode, 512, &error);
  Require(a && b && c && a->Sync(prompt, &error) && b->Sync(prompt, &error),
          error);
  // Run `step` on A chained, then on B unchained.
  const auto both = [&](const auto& step) {
    Access::SetGdnChain(*model, true);
    step(*a);
    Access::SetGdnChain(*model, false);
    step(*b);
    Access::SetGdnChain(*model, true);
  };
  const auto same_logits = [&](const std::string& what) {
    RequireExact(b->Logits(), a->Logits(), "chained " + what + " logits");
  };
  const auto same_snapshot = [&](const std::string& what) {
    std::unique_ptr<qfn::SessionSnapshot> sa, sb;
    both([&](qfn::Session& s) {
      auto& out = &s == a.get() ? sa : sb;
      out = s.SaveSnapshot(&error);
      Require(out != nullptr, error);
    });
    Require(sa->bytes().size() == sb->bytes().size() &&
                std::memcmp(sa->bytes().data(), sb->bytes().data(),
                            sa->bytes().size()) == 0,
            "chained snapshot differs: " + what);
    return sa;
  };
  const auto evaluate = [&](std::uint32_t count, std::uint32_t seed) {
    for (std::uint32_t i = 0; i < count; ++i) {
      const auto token = prompt[(seed + i * 7) % prompt.size()];
      both([&](qfn::Session& s) { Require(s.Evaluate(token, &error), error); });
      same_logits("decode");
    }
  };
  // Three rows: a short chain.
  evaluate(3, 1);
  Require(Access::ChainRows(*a) == 3 && Access::ChainRows(*b) == 0,
          "decode passes did not chain as expected");
  auto snapshot = same_snapshot("after three rows");
  // Past a flush (16 rows).
  evaluate(17, 5);
  Require(Access::ChainRows(*a) != 0, "no chain after the flush");
  same_snapshot("after a flush");
  // A snapshot restored into a session with a pending chain drops it.
  Access::SetGdnChain(*model, true);
  Require(c->Sync(prompt, &error) && c->Evaluate(prompt[2], &error), error);
  Require(Access::ChainRows(*c) != 0, "peer did not chain");
  Require(c->RestoreSnapshot(*snapshot, &error), error);
  Require(c->Evaluate(prompt[4], &error), error);
  {
    auto reference = model->CreateSession(mode, 512, &error);
    Access::SetGdnChain(*model, false);
    Require(reference && reference->RestoreSnapshot(*snapshot, &error) &&
                reference->Evaluate(prompt[4], &error),
            error);
    Access::SetGdnChain(*model, true);
    RequireExact(reference->Logits(), c->Logits(),
                 "restore into a chained session");
  }
  // MTP verifications (rejected suffixes roll the chain back).
  if (model->HasMtp()) {
    int chained_cycles = 0;
    for (int cycle = 0; cycle < 6; ++cycle) {
      std::vector<std::int32_t> ta, tb;
      both([&](qfn::Session& s) {
        sampling::SamplerState sampler(sampling::SamplingConfig{});
        qfn::Session::DecodeResult result;
        Require(s.DecodeStep(6, sampler, &result, &error, false), error);
        (&s == a.get() ? ta : tb) = result.tokens;
      });
      Require(ta == tb, "chained MTP tokens differ");
      // A wide copy verification (ForwardWide) stores the chain instead.
      chained_cycles += Access::ChainRows(*a) != 0;
      same_logits("MTP");
    }
    Require(chained_cycles != 0, "no MTP cycle chained");
    same_snapshot("after MTP cycles");
  }
  evaluate(2, 3);
  // A batch pass with a peer reads the states as they are.
  {
    auto pa = model->CreateSession(mode, 512, &error);
    auto pb = model->CreateSession(mode, 512, &error);
    Require(pa && pb && pa->RestoreSnapshot(*snapshot, &error) &&
                pb->RestoreSnapshot(*snapshot, &error),
            error);
    const auto token = prompt[3];
    Access::SetGdnChain(*model, true);
    const std::array chained{qfn::Session::AdvanceRequest{a.get(), token},
                             qfn::Session::AdvanceRequest{pa.get(), token}};
    Require(qfn::Session::EvaluateBatch(chained, &error), error);
    Access::SetGdnChain(*model, false);
    const std::array plain{qfn::Session::AdvanceRequest{b.get(), token},
                           qfn::Session::AdvanceRequest{pb.get(), token}};
    Require(qfn::Session::EvaluateBatch(plain, &error), error);
    Access::SetGdnChain(*model, true);
    same_logits("batch");
  }
  evaluate(4, 2);
  // Scoring passes.
  {
    const auto answer = model->Tokenize(" yellow, blue, red.");
    std::vector<sampling::TokenLogprobs> la, lb;
    both([&](qfn::Session& s) {
      Require(s.ScoreTokens(answer, &s == a.get() ? &la : &lb, &error), error);
    });
    Require(la.size() == lb.size(), "chained scoring rows differ");
    for (std::size_t i = 0; i < la.size(); ++i)
      Require(la[i].selected.token == lb[i].selected.token &&
                  la[i].selected.logprob == lb[i].selected.logprob,
              "chained scoring logprobs differ");
    same_logits("scoring");
  }
  evaluate(5, 4);
  // A prefill extension.
  {
    std::vector<std::int32_t> extended(a->Tokens().begin(), a->Tokens().end());
    for (int i = 0; i < 12; ++i)
      extended.push_back(prompt[(i * 5) % prompt.size()]);
    both([&](qfn::Session& s) { Require(s.Sync(extended, &error), error); });
    same_logits("prefill extension");
  }
  evaluate(6, 6);
  same_snapshot("final");
  // A chained peer's snapshot taken on another thread while a session
  // records its decode graph on the executor stream: the chain is stored on
  // its own stream, outside the capture.
  {
    evaluate(2, 7);
    Require(Access::ChainRows(*a) != 0, "no chain before the peer snapshot");
    auto d = model->CreateSession(mode, 512, &error);
    Require(d && d->Sync(prompt, &error) && d->Evaluate(prompt[0], &error),
            error);
    std::unique_ptr<qfn::SessionSnapshot> concurrent;
    std::string snapshot_error;
    unsigned checks = 0;
    d->SetCancellationCheck([&] {
      // Forward checks once before capture and again at its first layer.
      if (++checks == 2)
        concurrent = std::async(std::launch::async, [&] {
                       return a->SaveSnapshot(&snapshot_error);
                     }).get();
      return false;
    });
    const bool evaluated = d->Evaluate(prompt[1], &error);
    d->SetCancellationCheck({});
    Require(evaluated, error + "; peer snapshot: " + snapshot_error);
    Require(concurrent != nullptr, snapshot_error);
    Access::SetGdnChain(*model, false);
    const auto expected = b->SaveSnapshot(&error);
    Access::SetGdnChain(*model, true);
    Require(
        expected != nullptr &&
            expected->bytes().size() == concurrent->bytes().size() &&
            std::memcmp(expected->bytes().data(), concurrent->bytes().data(),
                        expected->bytes().size()) == 0,
        "a chained peer snapshot during graph capture differs");
    auto reference = model->CreateSession(mode, 512, &error);
    Access::SetGdnChain(*model, false);
    Require(reference && reference->Sync(prompt, &error) &&
                reference->Evaluate(prompt[0], &error) &&
                reference->Evaluate(prompt[1], &error),
            error);
    Access::SetGdnChain(*model, true);
    RequireExact(reference->Logits(), d->Logits(),
                 "peer snapshot changed the recorded decode graph");
  }
  // A reset drops the chain.
  both([&](qfn::Session& s) {
    s.Reset();
    Require(s.Sync(prompt, &error) && s.Evaluate(prompt[1], &error), error);
  });
  same_logits("after reset");
  std::cout << "chained recurrent state: every reader exact\n";
}

void CheckCancelledFusedMixer(const std::shared_ptr<qfn::Model>& model) {
  std::string error;
  const auto mode = model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                                    : gufo::core::SessionMode::kAutoregressive;
  const auto prompt =
      model->Tokenize("Summarize why caches matter for decode speed.");
  auto a = model->CreateSession(mode, 256, &error);
  auto b = model->CreateSession(mode, 256, &error);
  auto c = model->CreateSession(mode, 256, &error);
  Require(a && b && c && a->Sync(prompt, &error), error);
  const std::vector<float> a_expected(a->Logits().begin(), a->Logits().end());
  const auto snapshot = a->SaveSnapshot(&error);
  Require(snapshot != nullptr, error);
  const auto restore = [&](qfn::Session* s) {
    Require(s->RestoreSnapshot(*snapshot, &error), error);
  };
  restore(b.get());
  restore(c.get());
  const auto token = prompt.front();
  const std::array advance{qfn::Session::AdvanceRequest{b.get(), token},
                           qfn::Session::AdvanceRequest{c.get(), token}};
  const auto evaluate = [&](std::vector<float>* b_logits,
                            std::vector<float>* c_logits) {
    Require(qfn::Session::EvaluateBatch(advance, &error), error);
    b_logits->assign(b->Logits().begin(), b->Logits().end());
    c_logits->assign(c->Logits().begin(), c->Logits().end());
  };
  struct Decoded {
    std::vector<std::int32_t> b_tokens, c_tokens;
    std::vector<float> b_logits, c_logits;
  };
  const auto decode = [&](Decoded* d) {
    sampling::SamplerState sb(sampling::SamplingConfig{}),
        sc(sampling::SamplingConfig{});
    qfn::Session::DecodeResult rb, rc;
    const std::array requests{
        qfn::Session::DecodeRequest{b.get(), 4, &sb, &rb, false},
        qfn::Session::DecodeRequest{c.get(), 4, &sc, &rc, false}};
    Require(qfn::Session::DecodeBatch(requests, &error), error);
    d->b_tokens = rb.tokens;
    d->c_tokens = rc.tokens;
    d->b_logits.assign(b->Logits().begin(), b->Logits().end());
    d->c_logits.assign(c->Logits().begin(), c->Logits().end());
  };
  const auto answer = model->Tokenize(" They avoid slow memory reads.");
  const auto score = [&](std::vector<sampling::TokenLogprobs>* scored) {
    std::string score_error;
    bool ok = false;
    scored->clear();
    const std::array requests{qfn::Session::ScoreRequest{
        c.get(), prompt, answer, scored, &score_error, &ok}};
    qfn::Session::ScoreBatch(requests);
    Require(ok, score_error);
  };
  const auto same_scores = [](const std::vector<sampling::TokenLogprobs>& x,
                              const std::vector<sampling::TokenLogprobs>& y) {
    if (x.size() != y.size())
      return false;
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (x[i].selected.token != y[i].selected.token ||
          std::memcmp(&x[i].selected.logprob, &y[i].selected.logprob,
                      sizeof(double)) != 0 ||
          x[i].top.size() != y[i].top.size())
        return false;
      for (std::size_t j = 0; j < x[i].top.size(); ++j)
        if (x[i].top[j].token != y[i].top[j].token ||
            std::memcmp(&x[i].top[j].logprob, &y[i].top[j].logprob,
                        sizeof(double)) != 0)
          return false;
    }
    return true;
  };
  // Peers are restored before each run (and before A's cancel below), so the
  // run is the next executor pass after the cancelled one.
  const auto peers = [&] {
    restore(b.get());
    restore(c.get());
  };
  std::vector<float> b_eval, c_eval;
  peers();
  evaluate(&b_eval, &c_eval);
  Decoded decoded;
  peers();
  decode(&decoded);
  std::vector<sampling::TokenLogprobs> scored;
  peers();
  score(&scored);
  // Cancels A's next forward at check k: with one check per layer, these
  // land after some layers' combines, before the next mixer. In speculative
  // mode the MTP catch-up adds checks first (one between the MTP combine and
  // its mixer), so the range is wide enough to reach target layers 1..8 in
  // both modes. Only the GGUF Q8_0 mixer geometry takes the fused mixer.
  const auto cancel = [&](unsigned k) {
    restore(a.get());
    peers();
    unsigned checks = 0;
    a->SetCancellationCheck([&] { return ++checks >= k; });
    const bool advanced = a->Evaluate(token, &error);
    a->SetCancellationCheck({});
    Require(!advanced && !a->IsValid(), "forward ignored cancellation");
  };
  for (unsigned k = 2; k <= 12; ++k) {
    const std::string at = " after a cancel at check " + std::to_string(k);
    std::vector<float> b_now, c_now;
    cancel(k);
    evaluate(&b_now, &c_now);
    RequireExact(b_eval, b_now, "batch evaluate changed" + at);
    RequireExact(c_eval, c_now, "batch evaluate changed" + at);
    cancel(k);
    Decoded now;
    decode(&now);
    Require(
        now.b_tokens == decoded.b_tokens && now.c_tokens == decoded.c_tokens,
        "batch decode tokens changed" + at);
    RequireExact(decoded.b_logits, now.b_logits, "batch decode changed" + at);
    RequireExact(decoded.c_logits, now.c_logits, "batch decode changed" + at);
    cancel(k);
    std::vector<sampling::TokenLogprobs> scored_now;
    score(&scored_now);
    Require(same_scores(scored, scored_now), "score pass changed" + at);
    cancel(k);
    Require(a->Sync(prompt, &error) && a->IsValid(), error);
    RequireExact(a_expected, a->Logits(), "resync changed" + at);
  }
  std::cout << "cancelled passes leave no fused-mixer work to peers, scoring "
               "or the resync\n";
}

void CheckRollbackReuse(const std::shared_ptr<qfn::Model>& model) {
  std::string error;
  const auto prompt = model->Tokenize("Continue: red, blue, red, blue,");
  const auto context = static_cast<std::uint32_t>(prompt.size() + 4);
  auto session = model->CreateSession(
      model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                      : gufo::core::SessionMode::kAutoregressive,
      context, &error);
  Require(session != nullptr, error);
  const auto empty_bytes = session->AllocatedBytes();
  Require(session->Sync(prompt, &error), error);
  sampling::SamplerState sampler(
      {.seed = 73},
      std::vector<sampling::TokenId>(prompt.begin(), prompt.end()));
  qfn::Session::DecodeResult step;
  Require(session->DecodeStep(2, sampler, &step, &error, false), error);
  const auto warm_bytes = session->AllocatedBytes();
  Require(warm_bytes > empty_bytes &&
              warm_bytes <= model->SessionBytes(
                                gufo::core::SessionMode::kSpeculative, context),
          "rollback allocation exceeded its configured bound");
  session->ResetDraftPolicy();
  const auto warm = session->SaveSnapshot(&error);
  Require(warm && session->RestoreSnapshot(*warm, &error), error);
  Require(session->AllocatedBytes() == warm_bytes,
          "restore discarded reusable rollback or allocated deeper rows");
  auto replay_sampler = sampler;
  qfn::Session::DecodeResult expected, actual;
  Require(session->DecodeStep(2, sampler, &expected, &error, false), error);
  const std::vector<float> logits(session->Logits().begin(),
                                  session->Logits().end());
  Require(session->RestoreSnapshot(*warm, &error) &&
              session->DecodeStep(2, replay_sampler, &actual, &error, false),
          error);
  Require(actual.tokens == expected.tokens &&
              sampler.rng_state() == replay_sampler.rng_state(),
          "reused rollback changed continuation replay");
  RequireExact(logits, session->Logits(), "reused rollback changed logits");
  while (session->Position() < context)
    Require(session->Evaluate(prompt.front(), &error), error);
  const auto full = session->SaveSnapshot(&error);
  Require(full && session->RestoreSnapshot(*full, &error), error);
  Require(session->AllocatedBytes() == empty_bytes,
          "restore kept rollback that the restored context cannot use");
  session->Reset();
  Require(session->AllocatedBytes() == empty_bytes,
          "explicit reset retained rollback");
  std::cout
      << "rollback restore is bounded, reuses warm rows and replays exactly\n";
}

/// The load-time warm-up (Model::WarmUp) runs on a temporary session: a
/// session created after it computes the same logits and drafts the same
/// tokens as one that ran cold, before it.
void CheckWarmUp(const std::shared_ptr<qfn::Model>& model) {
  std::string error;
  const auto prompt = model->Tokenize("Name three colors of the rainbow:");
  const auto mode = model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                                    : gufo::core::SessionMode::kAutoregressive;
  struct Run {
    std::vector<float> prompt_logits, step_logits;
    std::vector<std::int32_t> tokens;
  };
  const auto run = [&] {
    auto session = model->CreateSession(mode, 256, &error);
    Require(session && session->Sync(prompt, &error), error);
    Run out;
    out.prompt_logits.assign(session->Logits().begin(),
                             session->Logits().end());
    sampling::SamplerState sampler(sampling::SamplingConfig{});
    qfn::Session::DecodeResult step;
    Require(session->DecodeStep(6, sampler, &step, &error, false), error);
    out.step_logits.assign(session->Logits().begin(), session->Logits().end());
    out.tokens = step.tokens;
    return out;
  };
  const auto cold = run();
  Require(model->WarmUp(&error), error);
  const auto warm = run();
  RequireExact(cold.prompt_logits, warm.prompt_logits,
               "warm-up changed prompt logits");
  Require(cold.tokens == warm.tokens, "warm-up changed decoded tokens");
  RequireExact(cold.step_logits, warm.step_logits,
               "warm-up changed decode logits");
  std::cout << "load warm-up leaves later sessions bit-identical\n";
}

/// Serving order on fresh models: the warm-up's temporary session must not
/// keep ReleaseDraftHeadCopy from freeing the copy, and a session created
/// after warm-up and release samples exactly as one on a model that only
/// released (the warm-up's sampled settings and seed).
void CheckWarmUpRelease(
    const std::function<std::shared_ptr<qfn::Model>()>& load) {
  using Access = qfn::rocm::ExecutorTestAccess;
  std::string error;
  struct Run {
    std::vector<float> prompt_logits, step_logits;
    std::vector<std::int32_t> tokens;
  };
  const auto run = [&](qfn::Model& model, bool warm) {
    if (warm)
      Require(model.WarmUp(&error), error);
    const auto copy = Access::DraftHeadCopyBytes(model);
    Require(model.ReleaseDraftHeadCopy() == copy,
            "draft head copy not released after warm-up");
    Require(Access::DraftHeadCopyBytes(model) == 0, "draft head copy kept");
    const auto prompt = model.Tokenize("Name three colors of the rainbow:");
    auto session = model.CreateSession(
        model.HasMtp() ? gufo::core::SessionMode::kSpeculative
                       : gufo::core::SessionMode::kAutoregressive,
        256, &error);
    Require(session && session->Sync(prompt, &error), error);
    Run out;
    out.prompt_logits.assign(session->Logits().begin(),
                             session->Logits().end());
    sampling::SamplingConfig config;
    config.temperature = 0.7F;
    config.top_k = 20;
    config.top_p = 0.8F;
    config.seed = 1;
    sampling::SamplerState sampler(config);
    qfn::Session::DecodeResult step;
    Require(session->DecodeStep(6, sampler, &step, &error, false), error);
    out.step_logits.assign(session->Logits().begin(), session->Logits().end());
    out.tokens = step.tokens;
    return out;
  };
  auto model = load();
  const auto warm = run(*model, true);
  model.reset();
  model = load();
  const auto cold = run(*model, false);
  RequireExact(cold.prompt_logits, warm.prompt_logits,
               "warm-up and release changed prompt logits");
  Require(cold.tokens == warm.tokens,
          "warm-up and release changed sampled tokens");
  RequireExact(cold.step_logits, warm.step_logits,
               "warm-up and release changed decode logits");
  std::cout << "warm-up keeps the draft head copy releasable and sampling "
               "bit-identical\n";
}

void CheckImageSnapshotAttachment(const std::shared_ptr<qfn::Model>& model) {
  namespace vision = gufo::models::qwen::vision;
  if (!model->VisionEncoder()) {
    std::cout
        << "image snapshot attachment: matching vision sidecar unavailable\n";
    return;
  }
  const auto image = [](bool blue) {
    auto prompt = std::make_shared<vision::Prompt>();
    const vision::ImageGrid grid{0, 2, 2};
    prompt->tokens = {vision::kImageToken, vision::kImageToken,
                      vision::kImageToken, vision::kImageToken, 42};
    prompt->rope.images.push_back(grid);
    gufo::core::Image pixels;
    pixels.width = pixels.height = 64;
    pixels.pixels.resize(64 * 64 * 3);
    for (std::size_t i = blue ? 2 : 0; i < pixels.pixels.size(); i += 3)
      pixels.pixels[i] = 255;
    prompt->images.push_back(
        {std::make_shared<const gufo::core::Image>(std::move(pixels)), grid});
    prompt->images.back().prefix_identity.fill(blue ? 2 : 1);
    prompt->cache_identity.assign(32, blue ? 2 : 1);
    return prompt;
  };
  const auto red = image(false), blue = image(true);
  const std::vector<std::int32_t> tokens(red->tokens.begin(),
                                         red->tokens.end());
  std::string error;
  auto origin = model->CreateSession(
      model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                      : gufo::core::SessionMode::kAutoregressive,
      64, &error);
  auto restored = model->CreateSession(
      model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                      : gufo::core::SessionMode::kAutoregressive,
      64, &error);
  auto text = model->CreateSession(
      model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                      : gufo::core::SessionMode::kAutoregressive,
      64, &error);
  Require(origin && restored && text, error);
  origin->ConfigureVision(red);
  Require(origin->Sync(std::span(tokens).first(2), &error), error);
  const auto snapshot = origin->SaveSnapshot(&error);
  Require(snapshot != nullptr, error);
  Require(!restored->RestoreSnapshot(*snapshot, &error),
          "image snapshot restored without pixels");
  restored->ConfigureVision(blue);
  Require(restored->Sync(std::span(tokens).first(2), &error), error);
  Require(!restored->RestoreSnapshot(*snapshot, &error),
          "image snapshot inherited another image's pixels");
  restored->ConfigureVision(red);
  Require(restored->RestoreSnapshot(*snapshot, &error) &&
              restored->Sync(tokens, &error) && origin->Sync(tokens, &error),
          error);
  RequireExact(origin->Logits(), restored->Logits(),
               "attached image snapshot changed continuation logits");

  const std::array<std::int32_t, 2> plain{42, 43};
  Require(text->Sync(plain, &error), error);
  const auto text_snapshot = text->SaveSnapshot(&error);
  Require(text_snapshot && restored->RestoreSnapshot(*text_snapshot, &error),
          error);
  Require(text->Evaluate(44, &error) && restored->Evaluate(44, &error), error);
  RequireExact(text->Logits(), restored->Logits(),
               "text snapshot retained stale image input");
  std::cout
      << "image snapshot attachment, replacement and text restore exact\n";
}

void CheckPrefillChunks(const std::shared_ptr<qfn::Model>& model) {
  std::string error;
  const auto pattern = model->Tokenize(
      "Virtual memory maps pages to physical storage. "
      "A train travels sixty kilometers per hour. "
      "Continue red, green, blue, red, green, blue. ");
  Require(!pattern.empty(), "empty chunk fixture");
  for (const auto [length, boundary] :
       {std::pair{136U, 94U}, std::pair{136U, 103U}, std::pair{136U, 104U},
        std::pair{136U, 127U}, std::pair{136U, 128U}, std::pair{136U, 135U},
        std::pair{2048U, 1025U}, std::pair{4096U, 2048U}}) {
    std::vector<std::int32_t> tokens(length);
    for (std::size_t i = 0; i < tokens.size(); ++i)
      tokens[i] = pattern[i % pattern.size()];
    auto bulk = model->CreateSession(
        model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                        : gufo::core::SessionMode::kAutoregressive,
        6145, &error);
    auto split = model->CreateSession(
        model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                        : gufo::core::SessionMode::kAutoregressive,
        6145, &error);
    Require(bulk && split, error);
    Require(bulk->Sync(tokens, &error) &&
                split->Sync(std::span(tokens).first(boundary), &error) &&
                split->Sync(tokens, &error),
            error);
    std::vector<sampling::TokenId> history(tokens.begin(), tokens.end());
    for (unsigned step = 0; step < 4; ++step) {
      const auto logits = bulk->Logits();
      RequireExact(
          logits, split->Logits(),
          "prefill chunking changed logits: length=" + std::to_string(length) +
              " boundary=" + std::to_string(boundary) +
              " step=" + std::to_string(step));
      const auto eligible = logits.first(model->config().GenerationVocabSize());
      const auto token = static_cast<std::int32_t>(
          std::ranges::max_element(eligible) - eligible.begin());
      Require(bulk->Evaluate(token, &error) && split->Evaluate(token, &error),
              error);
      history.push_back(token);
    }
    if (model->HasMtp()) {
      const sampling::SamplingConfig config{
          .temperature = 0.8F, .top_k = 20, .top_p = 0.95F, .seed = 73};
      sampling::SamplerState a(config, history), b(config, history);
      for (unsigned generated = 0; generated < 16;) {
        qfn::Session::DecodeResult first, second;
        Require(
            bulk->DecodeStep(16 - generated, a, &first, &error, false) &&
                split->DecodeStep(16 - generated, b, &second, &error, false),
            error);
        Require(!first.tokens.empty() && first.tokens == second.tokens &&
                    a.rng_state() == b.rng_state(),
                "prefill chunking changed sampled MTP replay: length=" +
                    std::to_string(length) +
                    " boundary=" + std::to_string(boundary));
        RequireExact(bulk->Logits(), split->Logits(),
                     "prefill chunking changed MTP target logits");
        generated += first.tokens.size();
      }
    }
    std::cout << "prefill chunks: length=" << length << " boundary=" << boundary
              << " four logit rows and sampled MTP replay exact\n"
              << std::flush;
  }
}

// A continuation of a decoded frontier off the selection block, longer than
// one prefill pass, ends its capacity-limited steps on the block (#1015).
// Those steps then continue the prompt as one Sync from that frontier does.
void CheckUnalignedContinuationPasses(
    const std::shared_ptr<qfn::Model>& model) {
  namespace server = gufo::server;
  std::string error;
  const std::size_t ratio = model->config().compress_ratio;
  server::TextRunnerPool pool(
      server::CreateQwenFlashNextTextRunner(model, 6145), 1);
  const auto pattern = model->Tokenize(
      "Virtual memory maps pages to physical storage. "
      "A train travels sixty kilometers per hour. ");
  Require(pattern.size() > 5, "short continuation fixture");
  std::size_t unaligned = 0;
  for (std::size_t generate = 1; generate <= 3; ++generate) {
    std::vector<std::int32_t> prompt(pattern.begin(), pattern.begin() + 5);
    prompt.front() += static_cast<std::int32_t>(generate);
    const std::vector<std::int32_t> head = prompt;
    auto first = pool.Acquire({prompt.begin(), prompt.end()},
                              sampling::SamplingConfig{});
    while (!first.prefill_complete())
      (void)first.Prefill(prompt.size());
    for (std::size_t i = 0; i < generate; ++i) {
      prompt.push_back(static_cast<std::int32_t>(first.SelectNext().token));
      first.Advance();
    }
    (void)first.Commit();
    const auto decoded = prompt.size();
    for (std::size_t i = 0; prompt.size() < 5000; ++i)
      prompt.push_back(pattern[i % pattern.size()]);
    auto second = pool.Acquire({prompt.begin(), prompt.end()},
                               sampling::SamplingConfig{});
    auto position = second.cached_prompt_tokens();
    Require(position > head.size() && position <= decoded,
            "continuation did not reuse the decoded frontier");
    const auto frontier = position;
    unaligned += position % ratio != 0;
    std::vector<std::size_t> ends;
    while (!second.prefill_complete()) {
      position += second.Prefill(prompt.size()).consumed_tokens;
      Require(position == prompt.size() || position % ratio == 0,
              "capacity-limited prefill step ended off the selection block: " +
                  std::to_string(position));
      ends.push_back(position);
    }
    second.Invalidate();
    Require(ends.size() > 1, "continuation fit one prefill pass");
    auto bulk = model->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                     6145, &error);
    auto split = model->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      6145, &error);
    Require(bulk && split, error);
    for (auto* session : {bulk.get(), split.get()}) {
      Require(session->Sync(head, &error), error);
      for (std::size_t i = head.size(); i < frontier; ++i)
        Require(session->Evaluate(prompt[i], &error), error);
    }
    Require(bulk->Sync(prompt, &error), error);
    for (const auto end : ends)
      Require(split->Sync(std::span(prompt).first(end), &error), error);
    RequireExact(bulk->Logits(), split->Logits(),
                 "aligned continuation steps changed logits: frontier=" +
                     std::to_string(frontier));
  }
  Require(unaligned > 0, "fixture never reused an unaligned frontier");
  std::cout << "unaligned continuation: aligned steps exact, frontiers="
            << unaligned << '\n'
            << std::flush;
}

// A prefetched chunk serves the next chunk's leading tokens when a cache
// frontier or step budget ends that chunk before or after the hint.
void CheckPrefetchHints(const std::shared_ptr<qfn::Model>& model) {
  const auto& c = model->config();
  if (c.ple_layer < 0)
    return;
  std::string error;
  const auto pattern = model->Tokenize(
      "Virtual memory maps pages to physical storage. "
      "A train travels sixty kilometers per hour. ");
  std::vector<std::int32_t> tokens(2048), other(2048);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = pattern[i % pattern.size()];
    other[i] = pattern[(i + 1025) % pattern.size()];
  }
  Require(other[0] != tokens[1024], "diverging hint shares its first token");
  const auto mode = model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                                    : gufo::core::SessionMode::kAutoregressive;
  auto bulk = model->CreateSession(mode, 6145, &error);
  Require(bulk && bulk->Sync(tokens, &error), error);
  const std::span all(tokens);
  struct Case {
    const char* name;
    std::span<const std::int32_t> hint;
    std::size_t middle;  ///< a frontier before the full prompt, or 0
    std::size_t wasted;  ///< hinted tokens no chunk claims
  };
  for (const auto& [name, hint, middle, wasted] : {
           Case{"exact", all.subspan(1024), 0, 0},
           Case{"shorter", all.subspan(1024, 512), 0, 0},
           Case{"longer", all.subspan(1024), 1536, 512},
           Case{"diverging", std::span<const std::int32_t>(other).first(1024),
                0, 1024},
       }) {
    auto split = model->CreateSession(mode, 6145, &error);
    Require(split != nullptr, error);
    Require(split->Sync(all.first(1024), &error, hint), error);
    if (middle != 0)
      Require(split->Sync(all.first(middle), &error), error);
    Require(split->Sync(tokens, &error), error);
    const auto rows = split->NgramRowTotals();
    Require(
        rows.rows == (tokens.size() + wasted) * c.ple_heads &&
            rows.rows == rows.dedup_rows + rows.cache_hits + rows.disk_reads,
        std::string("prefetch hint read unexpected rows: ") + name);
    RequireExact(bulk->Logits(), split->Logits(),
                 std::string("prefetch hint changed logits: ") + name);
    std::cout << "prefetch hint: " << name << " exact\n" << std::flush;
  }
}

void CheckMtpCacheReplay(const std::shared_ptr<qfn::Model>& model) {
  namespace qt = gufo::tokenization;
  std::string error;
  for (const auto seed : {1U, 2U}) {
    std::string system = "Case " + std::to_string(seed) + ". ";
    for (unsigned i = 0; i < 32; ++i)
      system += "Follow the user instruction carefully and answer accurately. ";
    const std::array messages{
        qt::ChatMessage{qt::ChatRole::kSystem, system},
        qt::ChatMessage{qt::ChatRole::kUser,
                        "Name three rivers in Europe and one fact about each."},
        qt::ChatMessage{qt::ChatRole::kAssistant,
                        "The Danube, the Rhine and the Loire."},
        qt::ChatMessage{qt::ChatRole::kUser,
                        "Now write a short story about one of them."}};
    const auto encoded = qt::QwenChatTemplate::RenderAndTokenize(
        model->tokenizer(), messages, {.enable_thinking = false}, &error);
    Require(encoded.has_value(), error);
    const std::vector<std::int32_t> prompt(encoded->begin(), encoded->end());
    Require(prompt.size() == 355, "MTP cache replay fixture changed");
    const sampling::SamplingConfig config{
        .temperature = 0.8F, .top_k = 20, .top_p = 0.95F, .seed = seed};
    const std::vector<sampling::TokenId> history(prompt.begin(), prompt.end());
    std::vector<std::int32_t> expected;
    std::vector<std::size_t> expected_widths;
    std::uint64_t expected_rng = 0;
    // The server's immutable frontier excludes the seven-token generation
    // suffix. Rebuilding the same prompt must not depend on whether a
    // previous turn already supplied its first 320 tokens.
    for (const auto boundary : {320U, 348U}) {
      auto session = model->CreateSession(gufo::core::SessionMode::kSpeculative,
                                          6145, &error);
      Require(session &&
                  session->Sync(std::span(prompt).first(boundary), &error) &&
                  session->Sync(prompt, &error),
              error);
      const auto snapshot = session->SaveSnapshot(&error);
      Require(snapshot != nullptr, error);
      for (unsigned restore = 0; restore < 2; ++restore) {
        if (restore)
          Require(session->RestoreSnapshot(*snapshot, &error), error);
        session->ResetDraftPolicy();
        sampling::SamplerState sampler(config, history);
        std::vector<std::int32_t> tokens;
        std::vector<std::size_t> widths;
        while (tokens.size() < 200) {
          qfn::Session::DecodeResult step;
          Require(session->DecodeStep(200 - tokens.size(), sampler, &step,
                                      &error, false),
                  error);
          Require(!step.tokens.empty(), "MTP replay made no progress");
          tokens.insert(tokens.end(), step.tokens.begin(), step.tokens.end());
          widths.push_back(step.tokens.size());
        }
        if (expected.empty()) {
          expected = tokens;
          expected_widths = widths;
          expected_rng = sampler.rng_state();
        } else {
          Require(tokens == expected && widths == expected_widths &&
                      sampler.rng_state() == expected_rng,
                  "MTP cache replay changed tokens, acceptance or RNG: seed=" +
                      std::to_string(seed) +
                      " boundary=" + std::to_string(boundary) +
                      " restore=" + std::to_string(restore));
        }
        std::cout << "MTP cache replay seed=" << seed
                  << " boundary=" << boundary << " restore=" << restore
                  << " tokens=200 exact=1\n"
                  << std::flush;
      }
    }
  }
}

void CheckDraftPolicySnapshots(const std::shared_ptr<qfn::Model>& model) {
  if (!model->HasMtp())
    return;
  namespace qt = gufo::tokenization;
  std::string error;
  struct Case {
    const char* name;
    bool thinking;
    sampling::SamplingConfig config;
  };
  // Explicit model presets keep this fixture independent of their resolver.
  const std::array cases{
      Case{"greedy", false, {.temperature = 0.0F, .seed = 1}},
      Case{"thinking-default",
           true,
           {.temperature = 1.0F, .top_k = 20, .top_p = 0.95F, .seed = 1}},
      Case{"nonthinking-default",
           false,
           {.temperature = 0.7F,
            .top_k = 20,
            .top_p = 0.8F,
            .seed = 1,
            .presence_penalty = 1.5F}}};
  for (const auto& test : cases) {
    for (const std::string text :
         {"Write a detailed story about a traveller finding a lost map in "
          "a library. Include a puzzle and its solution.",
          "เล่าเรื่องสั้นภาษาไทยเกี่ยวกับแมวสีส้มที่พบแผนที่"
          "ในห้องสมุดและออกเดินทางตามหาเมืองที่หายไป"}) {
      const std::array messages{
          qt::ChatMessage{qt::ChatRole::kSystem,
                          "Follow the instruction and answer accurately."},
          qt::ChatMessage{qt::ChatRole::kUser, text}};
      const auto encoded = qt::QwenChatTemplate::RenderAndTokenize(
          model->tokenizer(), messages, {.enable_thinking = test.thinking},
          &error);
      Require(encoded.has_value(), error);
      const std::vector<std::int32_t> prompt(encoded->begin(), encoded->end());
      auto live = model->CreateSession(gufo::core::SessionMode::kSpeculative,
                                       4096, &error);
      Require(live && live->Sync(prompt, &error), error);
      sampling::SamplerState sampler(
          test.config,
          std::vector<sampling::TokenId>(prompt.begin(), prompt.end()));
      // Train the actual controller before saving. Comparing two restored
      // sessions would miss a restore that resets their learned state equally.
      const auto trained = gufo::test::DecodeMtpReplay(*live, sampler, 128);
      Require(trained.drafted > 0, "policy snapshot did not exercise MTP");
      const auto snapshot = live->SaveSnapshot(&error);
      Require(snapshot != nullptr, error);
      std::vector<std::uint8_t> bytes(snapshot->SizeBytes());
      Require(snapshot->CopyTo(bytes), "serialize learned MTP policy");
      auto saved_sampler = sampler;
      const auto expected = gufo::test::DecodeMtpReplay(*live, sampler, 64);
      const std::vector<float> expected_logits(live->Logits().begin(),
                                               live->Logits().end());
      for (const bool serialized : {false, true}) {
        auto restored = model->CreateSession(
            gufo::core::SessionMode::kSpeculative, 4096, &error);
        Require(restored != nullptr, error);
        Require(serialized ? restored->RestoreSnapshot(bytes, &error)
                           : restored->RestoreSnapshot(*snapshot, &error),
                error);
        auto replay_sampler = saved_sampler;
        Require(gufo::test::DecodeMtpReplay(*restored, replay_sampler, 64) ==
                    expected,
                "restored MTP policy differs from uninterrupted generation");
        RequireExact(expected_logits, restored->Logits(),
                     "restored MTP policy changed final target logits");
      }
    }
    std::cout << "policy snapshot preset=" << test.name
              << " uninterrupted_RAM_serialized_exact=1\n";
  }
  std::cout << "learned MTP policy: uninterrupted, RAM and serialized "
               "greedy and default-sampled continuation are exact\n";
}

void CheckBatchFailureIsolation(const std::shared_ptr<qfn::Model>& model) {
  std::string error;
  const auto prompt = model->Tokenize("Repeat red, blue, red, blue,");
  for (const auto mode : {gufo::core::SessionMode::kAutoregressive,
                          gufo::core::SessionMode::kSpeculative}) {
    auto first = model->CreateSession(mode, 256, &error);
    auto second = model->CreateSession(mode, 256, &error);
    Require(first && second && first->Sync(prompt, &error), error);
    const auto snapshot = first->SaveSnapshot(&error);
    Require(snapshot && second->RestoreSnapshot(*snapshot, &error), error);
    const auto token = prompt.front();
    const std::array baseline{
        qfn::Session::AdvanceRequest{first.get(), token},
        qfn::Session::AdvanceRequest{second.get(), token}};
    Require(qfn::Session::EvaluateBatch(baseline, &error), error);
    const std::vector<float> expected(second->Logits().begin(),
                                      second->Logits().end());
    Require(first->RestoreSnapshot(*snapshot, &error) &&
                second->RestoreSnapshot(*snapshot, &error),
            error);
    unsigned checks = 0;
    first->SetCancellationCheck([&] { return ++checks >= 12; });
    std::array<qfn::Session::BatchOutcome, 2> outcomes;
    const std::array cancelled{
        qfn::Session::AdvanceRequest{first.get(), token, &outcomes[0]},
        qfn::Session::AdvanceRequest{second.get(), token, &outcomes[1]}};
    Require(!qfn::Session::EvaluateBatch(cancelled, &error),
            "batch cancellation not reported");
    Require(!outcomes[0].completed && !outcomes[0].error.empty() &&
                outcomes[1].completed && second->IsValid() && !first->IsValid(),
            "cancellation must invalidate only the partially executed session");
    RequireExact(expected, second->Logits(),
                 "cancelled peer changed target logits");
    first->SetCancellationCheck({});
    Require(first->RestoreSnapshot(*snapshot, &error) &&
                second->RestoreSnapshot(*snapshot, &error),
            error);
    const std::array invalid{
        qfn::Session::AdvanceRequest{first.get(), -1, &outcomes[0]},
        qfn::Session::AdvanceRequest{second.get(), token, &outcomes[1]}};
    Require(!qfn::Session::EvaluateBatch(invalid, &error) && first->IsValid() &&
                second->IsValid() && outcomes[1].completed,
            "invalid preparation poisoned a peer or the untouched session");
    RequireExact(expected, second->Logits(),
                 "invalid peer changed target logits");
    Require(first->RestoreSnapshot(*snapshot, &error) &&
                second->RestoreSnapshot(*snapshot, &error),
            error);
    const sampling::SamplingConfig config{
        .temperature = 0.7F, .top_p = 0.9F, .seed = 73};
    sampling::SamplerState control(config), a(config), b(config);
    qfn::Session::DecodeResult reference, ignored, actual;
    Require(second->DecodeStep(3, control, &reference, &error, false), error);
    const std::vector<float> speculative_logits(second->Logits().begin(),
                                                second->Logits().end());
    Require(second->RestoreSnapshot(*snapshot, &error), error);
    const std::array invalid_decode{
        qfn::Session::DecodeRequest{first.get(), 0, &a, &ignored, false,
                                    &outcomes[0]},
        qfn::Session::DecodeRequest{second.get(), 3, &b, &actual, false,
                                    &outcomes[1]}};
    Require(!qfn::Session::DecodeBatch(invalid_decode, &error) &&
                first->IsValid() && outcomes[1].completed &&
                actual.tokens == reference.tokens &&
                b.rng_state() == control.rng_state(),
            "invalid decode peer changed sampling replay");
    RequireExact(speculative_logits, second->Logits(),
                 "invalid decode peer changed logits");
    if (mode == gufo::core::SessionMode::kSpeculative) {
      Require(first->RestoreSnapshot(*snapshot, &error) &&
                  second->RestoreSnapshot(*snapshot, &error),
              error);
      a = sampling::SamplerState(config);
      b = sampling::SamplerState(config);
      checks = 0;
      first->SetCancellationCheck([&] { return ++checks >= 6; });
      const std::array mtp_cancel{
          qfn::Session::DecodeRequest{first.get(), 3, &a, &ignored, false,
                                      &outcomes[0]},
          qfn::Session::DecodeRequest{second.get(), 3, &b, &actual, false,
                                      &outcomes[1]}};
      Require(!qfn::Session::DecodeBatch(mtp_cancel, &error) &&
                  !outcomes[0].completed && outcomes[1].completed &&
                  second->IsValid() && actual.tokens == reference.tokens &&
                  b.rng_state() == control.rng_state(),
              "cancelled MTP peer changed sampling replay");
      RequireExact(speculative_logits, second->Logits(),
                   "cancelled MTP peer changed logits");
    }
  }
  std::cout << "batch preparation and mid-execution cancellation isolate peers "
               "and sampling replay\n";
}

// A shared-pool session that cannot map its cycle's rows leaves an MTP
// cohort before any peer's state changes: the peer completes exactly as it
// decodes alone, the starved session fails only with its own pool error and
// decodes once the pool has room again. The old failure (every peer failed)
// needs the cohort to draft; run it first on a fresh model (--pool-only),
// whose batch policy drafts on this repeating prompt.
void CheckPoolExhaustionInMtpCohort(const std::shared_ptr<qfn::Model>& model) {
  if (!model->HasMtp())
    return;
  std::string error;
  const auto mode = gufo::core::SessionMode::kSpeculative;
  constexpr std::uint32_t kContext = 1024;
  const auto geometry = model->KvGeometry(mode, kContext);
  auto pool = std::make_shared<gufo::hip::KvBlockPool>(
      std::vector<gufo::hip::KvBlockPlane>(geometry.planes().begin(),
                                           geometry.planes().end()),
      geometry.blocks() * 3);
  const auto pattern = model->Tokenize("Repeat red, blue, red, blue, red,");
  Require(!pattern.empty(), "empty prompt pattern");
  // The trunk maps rows + kKvPooledRatio: at 251 tokens the anchor's MTP
  // catch-up row still fits the first 256-token block and every later row
  // (drafts, verification) needs the second one.
  std::vector<std::int32_t> long_prompt(gufo::hip::kKvBlockTokens -
                                        qfn::rocm::kKvPooledRatio - 1);
  for (std::size_t i = 0; i < long_prompt.size(); ++i)
    long_prompt[i] = pattern[i % pattern.size()];
  const auto short_prompt = std::span(long_prompt).first(17);
  // Two chains of this budget fit one decode pass of kDecodeRows rows, whose
  // greedy rows equal their solo runs, so the peer's one batched step must
  // be a prefix of the reference's tokens.
  constexpr std::size_t kTokens = qfn::rocm::kDecodeRows / 2;
  std::vector<std::int32_t> expected;
  {
    auto reference = model->CreateSession(mode, kContext, &error, pool);
    Require(reference && reference->Sync(short_prompt, &error), error);
    sampling::SamplerState sampler(sampling::SamplingConfig{});
    while (expected.size() < kTokens) {
      qfn::Session::DecodeResult result;
      Require(reference->DecodeStep(kTokens - expected.size(), sampler, &result,
                                    &error, false) &&
                  !result.tokens.empty(),
              error);
      expected.insert(expected.end(), result.tokens.begin(),
                      result.tokens.end());
    }
  }
  auto starved = model->CreateSession(mode, kContext, &error, pool);
  auto peer = model->CreateSession(mode, kContext, &error, pool);
  Require(starved && peer && starved->Sync(long_prompt, &error) &&
              peer->Sync(short_prompt, &error),
          error);
  auto filler = pool->Allocate(pool->free_blocks());
  sampling::SamplerState a(sampling::SamplingConfig{}),
      b(sampling::SamplingConfig{});
  qfn::Session::DecodeResult ra, rb;
  std::array<qfn::Session::BatchOutcome, 2> outcomes;
  const std::array requests{
      qfn::Session::DecodeRequest{starved.get(), kTokens, &a, &ra, false,
                                  &outcomes[0]},
      qfn::Session::DecodeRequest{peer.get(), kTokens, &b, &rb, false,
                                  &outcomes[1]}};
  // The starved session is retried alone (it may complete if its own cycle
  // fits the mapped block); a failure must be its own pool error
  // (KvBlockAllocator::Allocate).
  (void)qfn::Session::DecodeBatch(requests, &error);
  Require(
      outcomes[0].completed ||
          outcomes[0].error.find("KV block pool") != std::string::npos,
      "the starved session failed for another reason: " + outcomes[0].error);
  Require(outcomes[1].completed && peer->IsValid() && !rb.tokens.empty() &&
              std::ranges::equal(
                  rb.tokens, std::span(expected).first(
                                 std::min(rb.tokens.size(), expected.size()))),
          "pool exhaustion of one session failed or changed its MTP peer: " +
              outcomes[1].error);
  pool->Release(filler);
  sampling::SamplerState again(sampling::SamplingConfig{});
  qfn::Session::DecodeResult more;
  Require(
      starved->Sync(long_prompt, &error) &&
          starved->DecodeStep(kTokens, again, &more, &error, false) &&
          !more.tokens.empty(),
      "the starved session did not decode after the pool had room: " + error);
  std::cout << "pool exhaustion inside an MTP cohort drops only that session\n";
}

// Batched MTP drafting may round the draft model's own state (MTP K/V,
// indexer, residual) about one ulp off solo drafting: a known, accepted
// difference (docs/GFX1151-KNOWHOW.md; equal draft state cost concurrent MTP
// serving about 10 %). The target state and every greedy row stay exact. A
// sampled row tests target against draft probabilities, so a draft that
// differs by an ulp can change how many proposals it accepts, and with that
// how many draws it takes from its RNG: from that cycle on its tokens, RNG,
// logits and state legitimately differ from the solo reference. Such a row
// leaves the exact comparison and is only checked for valid output. Equal
// counts do not imply equal tokens: draws against other draft probabilities
// can pick another proposal or residual correction.
bool DraftStatsDiffer(const qfn::Session::SpeculativeStats& a,
                      const qfn::Session::SpeculativeStats& b) {
  return a.cycles != b.cycles || a.drafted != b.drafted ||
         a.accepted != b.accepted ||
         a.small_head_cycles != b.small_head_cycles || a.lookup != b.lookup ||
         a.lookup_accepted != b.lookup_accepted;
}

void RequireValidRow(const qfn::Model& model, const qfn::Session& session,
                     std::span<const std::int32_t> tokens,
                     const std::string& where) {
  const auto vocab = model.config().GenerationVocabSize();
  Require(std::ranges::all_of(tokens,
                              [&](std::int32_t token) {
                                return token >= 0 &&
                                       static_cast<std::size_t>(token) < vocab;
                              }),
          "sampled row produced a token outside the vocabulary at " + where);
  Require(std::ranges::all_of(session.Logits().first(vocab),
                              [](float v) { return std::isfinite(v); }),
          "sampled row has non-finite logits at " + where);
  const auto& stats = session.Statistics();
  Require(stats.accepted <= stats.drafted && stats.lookup <= stats.drafted &&
              stats.lookup_accepted <= stats.lookup &&
              stats.lookup_accepted <= stats.accepted,
          "sampled row accepted more than it drafted at " + where);
}

// Size, layout and every target byte of two snapshots; the draft model's
// own ranges are excluded (see DraftStatsDiffer).
void RequireSameTargetSnapshot(qfn::Session& serial, qfn::Session& batched,
                               const std::string& what) {
  std::string error;
  const auto a = serial.SaveSnapshot(&error);
  const auto b = batched.SaveSnapshot(&error);
  Require(a && b && a->bytes().size() == b->bytes().size(),
          what + " snapshot size differs");
  const auto draft = serial.SnapshotDraftRanges();
  Require(draft == batched.SnapshotDraftRanges(),
          what + " snapshot layout differs");
  std::vector<std::uint8_t> left(a->bytes().begin(), a->bytes().end());
  std::vector<std::uint8_t> right(b->bytes().begin(), b->bytes().end());
  for (const auto& [offset, bytes] : draft) {
    Require(offset + bytes <= left.size(), "draft range past the snapshot");
    std::fill_n(left.begin() + offset, bytes, std::uint8_t{0});
    std::fill_n(right.begin() + offset, bytes, std::uint8_t{0});
  }
  Require(left == right, what + " snapshot target state differs");
}

// A batched target pass of more than kDecodeRows rows takes the matrix
// routes, whose reduction order differs from a solo pass's: its greedy rows
// may differ from their solo runs by rounding (accepted 2026-12-11,
// docs/GFX1151-KNOWHOW.md; splitting such cohorts re-read the weights per
// group and cost fng 4-session MTP serving 13.7 %). Rows of such a cohort
// are checked for valid output only; exactness holds up to kDecodeRows rows.
constexpr std::size_t kExactCohortRows = qfn::rocm::kDecodeRows;

// Rows a decode cohort verified in one pass: each member's chain (one row
// plus its proposals), from its statistics before and after the cycle.
std::size_t CohortRows(std::span<const qfn::Session::SpeculativeStats> before,
                       std::span<const qfn::Session::SpeculativeStats> after) {
  std::size_t rows = 0;
  for (std::size_t i = 0; i < before.size(); ++i)
    rows += 1 + (after[i].drafted - before[i].drafted);
  return rows;
}

// A wide cohort's row whose tokens equal its solo run's: its frontier logits
// differ only by the matrix routes' arithmetic. Measured 2026-12-11 (q4,
// fng): up to 3.93 logits; past kWideLogitBound the arithmetic is wrong,
// not reordered. The largest difference is returned so a run reports it.
constexpr float kWideLogitBound = 8.0F;
float RequireCloseRow(const qfn::Model& model, const qfn::Session& serial,
                      const qfn::Session& batched, const std::string& where) {
  if (!std::ranges::equal(serial.Tokens(), batched.Tokens()))
    return 0.0F;
  const auto vocab = model.config().GenerationVocabSize();
  const auto a = serial.Logits().first(vocab),
             b = batched.Logits().first(vocab);
  float worst = 0.0F;
  for (std::size_t i = 0; i < vocab; ++i)
    worst = std::max(worst, std::abs(a[i] - b[i]));
  Require(worst <= kWideLogitBound, "wide cohort row " + where +
                                        " logits differ by " +
                                        std::to_string(worst));
  return worst;
}

// After a cohort wider than kExactCohortRows: the solo reference's state
// becomes both sessions' state again (one snapshot restored into each, so
// both drop the same caches), so later cohorts compare exactly.
void Realign(qfn::Session& serial, qfn::Session& batched,
             const sampling::SamplerState& serial_sampler,
             sampling::SamplerState& batch_sampler, const std::string& what) {
  std::string error;
  const auto snapshot = serial.SaveSnapshot(&error);
  Require(snapshot && serial.RestoreSnapshot(*snapshot, &error) &&
              batched.RestoreSnapshot(*snapshot, &error),
          what + " realign: " + error);
  batch_sampler = serial_sampler;
}

void CheckBatchedSessions(const std::shared_ptr<qfn::Model>& model) {
  std::string error;
  std::size_t sampled_rejections = 0;
  std::size_t sampled_acceptances = 0;
  std::size_t sampled_small_head = 0;
  const auto mixed_kv_only_before = model->MixedKvOnlyCohorts();
  std::vector<std::unique_ptr<qfn::Session>> serial, batched;
  std::vector<sampling::SamplerState> serial_samplers, batch_samplers;
  const auto cases = gufo::test::QwenSamplingCases();
  for (std::size_t i = 0; i < 8; ++i) {
    serial.push_back(model->CreateSession(
        model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                        : gufo::core::SessionMode::kAutoregressive,
        6145, &error));
    batched.push_back(model->CreateSession(
        model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                        : gufo::core::SessionMode::kAutoregressive,
        6145, &error));
    Require(serial.back() && batched.back(), error);
    // Thai members start on the full head (their prompts bring new tokens
    // above the draft prefix) and table those tokens, while the others use
    // the small draft head from the start, so cohorts mix both heads.
    const bool thai = i == 3 || i == 6;
    auto prompt = model->Tokenize(
        thai ? "\u0e04\u0e33\u0e02\u0e2d " + std::to_string(i) +
                   ": \u0e15\u0e48\u0e2d\u0e44\u0e1b \u0e41\u0e14\u0e07, "
                   "\u0e19\u0e49\u0e33\u0e40\u0e07\u0e34\u0e19, "
                   "\u0e19\u0e49\u0e33\u0e40\u0e07\u0e34\u0e19, "
                   "\u0e41\u0e14\u0e07,"
             : "Batch request " + std::to_string(i) +
                   ": Continue red, blue, blue, red,");
    if (thai) {
      Require(std::ranges::any_of(prompt,
                                  [](std::int32_t token) {
                                    return token >= static_cast<std::int32_t>(
                                                        qfn::kMtpDraftVocab);
                                  }),
              "Thai batch prompt stays inside the draft vocabulary");
    }
    // One member crosses the sparse-attention boundary while the others
    // remain short; interleaving must not share positions or pooling state.
    if (i == 1) {
      const auto pattern = prompt;
      prompt.resize(4095);
      for (std::size_t t = pattern.size(); t < prompt.size(); ++t) {
        prompt[t] = pattern[t % pattern.size()];
      }
    }
    Require(serial.back()->Sync(prompt, &error), error);
    auto snapshot = serial.back()->SaveSnapshot(&error);
    Require(snapshot && batched.back()->RestoreSnapshot(*snapshot, &error),
            error);
    std::vector<sampling::TokenId> history(prompt.begin(), prompt.end());
    auto config = cases[(i * 3) % cases.size()].config;
    if (i % 2 == 0) {
      config.temperature = 0;
      config.repeat_penalty = i == 0 ? 0.7F : 1.3F;
      config.repeat_last_n = 3;
      config.frequency_penalty = i == 0 ? -0.4F : 0.2F;
      config.presence_penalty = i == 0 ? -1.5F : 1.5F;
    }
    serial_samplers.emplace_back(config, history);
    batch_samplers.emplace_back(config, history);
  }
  // Sampled rows that left the solo reference (DraftStatsDiffer).
  std::vector<bool> diverged(serial.size(), false);
  // Cohorts that verified proposals within kExactCohortRows rows (compared
  // exactly) and cohorts wider than that (valid output, then realigned).
  std::size_t exact_draft_cohorts = 0, wide_cohorts = 0;
  // Within exact cohorts: sampled proposals and cohorts mixing two KV-only
  // catch-ups with proposals; across wide cohorts: the largest logit
  // difference of a row with its solo tokens.
  std::size_t exact_sampled_drafts = 0, exact_mixed_kv_only = 0;
  float wide_worst = 0.0F;
  // Exercise the AR serving entrypoint, including a session crossing 4K.
  for (const std::size_t width : {2, 4, 6, 8}) {
    // Reuse cohorts with different tokens and positions in the same
    // allocations.
    for (unsigned replay = 0; replay < 2; ++replay) {
      std::vector<qfn::Session::AdvanceRequest> advances;
      for (std::size_t i = 0; i < width; ++i) {
        const auto eligible =
            serial[i]->Logits().first(model->config().GenerationVocabSize());
        const auto token = static_cast<std::int32_t>(
            std::ranges::max_element(eligible) - eligible.begin());
        Require(serial[i]->Evaluate(token, &error), error);
        advances.push_back({batched[i].get(), token});
        serial_samplers[i].Accept(token);
        batch_samplers[i].Accept(token);
      }
      Require(qfn::Session::EvaluateBatch(advances, &error), error);
      for (std::size_t i = 0; i < width; ++i) {
        const auto where =
            "C" + std::to_string(width) + " row " + std::to_string(i);
        if (diverged[i]) {
          RequireValidRow(*model, *batched[i], {}, where);
          continue;
        }
        RequireExact(serial[i]->Logits(), batched[i]->Logits(),
                     "batched AR frontier differs at " + where);
      }
    }
    // Different budgets create ragged chains and include ordinary one-token
    // decoding in the same batch as speculative verification. A budget of
    // one only catches up the draft KV: rows 2 and 3 of cycle 0 both do, so
    // whenever a peer proposes, C4..C8 run a catch-up cohort mixing two
    // KV-only sessions with proposing ones (row 4 of cycle 1 adds one).
    // Cycle 2 splits kExactCohortRows rows over the cohort, so its
    // proposals are verified in one pass compared exactly.
    for (unsigned cycle = 0; cycle < 3; ++cycle) {
      std::vector<qfn::Session::DecodeResult> expected(width), actual(width);
      std::vector<qfn::Session::DecodeRequest> requests;
      std::vector<qfn::Session::SpeculativeStats> before, batch_before;
      for (std::size_t i = 0; i < width; ++i) {
        const std::size_t budget =
            cycle == 2
                ? kExactCohortRows / width + (i < kExactCohortRows % width)
            : cycle == 0 && i == 2 ? 1
                                   : 1 + (i * 3 + cycle * 5 + 7) % 8;
        before.push_back(serial[i]->Statistics());
        batch_before.push_back(batched[i]->Statistics());
        // Unplanned greedy rows price drafts at the cohort width.
        Require(serial[i]->DecodeStep(budget, serial_samplers[i], &expected[i],
                                      &error, false,
                                      static_cast<std::uint32_t>(width)),
                error);
        requests.push_back(
            {batched[i].get(), budget, &batch_samplers[i], &actual[i], false});
      }
      if (cycle % 2 != 0) {
        std::reverse(requests.begin(), requests.end());
      }
      const auto mixed_before = model->MixedKvOnlyCohorts();
      Require(qfn::Session::DecodeBatch(requests, &error), error);
      const auto mixed_now = model->MixedKvOnlyCohorts() - mixed_before;
      std::vector<qfn::Session::SpeculativeStats> batch_after;
      for (std::size_t i = 0; i < width; ++i)
        batch_after.push_back(batched[i]->Statistics());
      const auto rows = CohortRows(batch_before, batch_after);
      const bool exact = rows <= kExactCohortRows;
      if (exact && rows > width)
        ++exact_draft_cohorts;
      wide_cohorts += !exact;
      if (exact)
        exact_mixed_kv_only += mixed_now;
      for (std::size_t i = 0; i < width; ++i) {
        const auto a = serial[i]->Statistics();
        const auto b = batched[i]->Statistics();
        const auto where = "C" + std::to_string(width) + " cycle " +
                           std::to_string(cycle) + " row " + std::to_string(i);
        const bool sampled = serial_samplers[i].config().uses_random_sampling();
        if (sampled && exact)
          exact_sampled_drafts += b.drafted - batch_before[i].drafted;
        if (sampled && exact && !diverged[i] && DraftStatsDiffer(a, b)) {
          diverged[i] = true;
          std::cout << "batch " << where
                    << " sampled row left the solo reference: accepted "
                    << a.accepted << "/" << b.accepted << " drafted "
                    << a.drafted << "/" << b.drafted << '\n';
        }
        if (sampled) {
          const auto drafted = a.drafted - before[i].drafted;
          const auto accepted = a.accepted - before[i].accepted;
          sampled_acceptances += accepted;
          sampled_small_head +=
              a.small_head_cycles - before[i].small_head_cycles;
          if (accepted < drafted) {
            ++sampled_rejections;
            // stop_at_eos is false: a sampled rejection always defers its
            // correction. Retrieving it must not draw again from p.
            auto serial_next = serial_samplers[i];
            (void)serial_next.Sample(serial[i]->Logits().first(
                model->config().GenerationVocabSize()));
            Require(serial_next.rng_state() == serial_samplers[i].rng_state(),
                    "sampled rejection lost its deferred correction");
          }
        }
        if (diverged[i] || !exact) {
          RequireValidRow(*model, *serial[i], expected[i].tokens, where);
          RequireValidRow(*model, *batched[i], actual[i].tokens, where);
          // A wide cohort: rows close to the solo run, then both sessions
          // back on the solo state.
          if (!diverged[i]) {
            wide_worst = std::max(
                wide_worst,
                RequireCloseRow(*model, *serial[i], *batched[i], where));
            Realign(*serial[i], *batched[i], serial_samplers[i],
                    batch_samplers[i], where);
          }
          continue;
        }
        Require(expected[i].tokens == actual[i].tokens &&
                    expected[i].stop == actual[i].stop &&
                    serial_samplers[i].rng_state() ==
                        batch_samplers[i].rng_state() &&
                    a.cycles == b.cycles && a.drafted == b.drafted &&
                    a.accepted == b.accepted &&
                    a.small_head_cycles == b.small_head_cycles &&
                    a.lookup == b.lookup &&
                    a.lookup_accepted == b.lookup_accepted &&
                    std::equal(serial[i]->Tokens().begin(),
                               serial[i]->Tokens().end(),
                               batched[i]->Tokens().begin(),
                               batched[i]->Tokens().end()),
                "batched decode tokens, RNG or acceptance differ");
        RequireExact(serial[i]->Logits(), batched[i]->Logits(),
                     "batched MTP frontier differs at " + where);
        Require(std::equal(serial_samplers[i].history().begin(),
                           serial_samplers[i].history().end(),
                           batch_samplers[i].history().begin(),
                           batch_samplers[i].history().end()),
                "batched sampling history differs");
        // Probe a copy so the test also compares pending residual draws at
        // the final cycle, without consuming either request's real state.
        auto serial_next = serial_samplers[i];
        auto batch_next = batch_samplers[i];
        Require(serial_next.Sample(serial[i]->Logits().first(
                    model->config().GenerationVocabSize())) ==
                        batch_next.Sample(batched[i]->Logits().first(
                            model->config().GenerationVocabSize())) &&
                    serial_next.rng_state() == batch_next.rng_state(),
                "batched next draw or deferred residual differs");
      }
    }
    std::cout << "batch C" << width << " AR_MTP_logits_RNG_exact=1\n"
              << std::flush;
  }
  // At least one cohort verified proposals in one exactly compared pass.
  Require(
      !model->HasMtp() || (exact_draft_cohorts > 0 &&
                           exact_sampled_drafts > 0 && exact_mixed_kv_only > 0),
      "batch test never verified proposals, sampled proposals or a mixed "
      "KV-only catch-up within " +
          std::to_string(kExactCohortRows) + " rows");
  std::cout << "batch exact_draft_cohorts=" << exact_draft_cohorts
            << " exact_sampled_drafts=" << exact_sampled_drafts
            << " exact_mixed_kv_only=" << exact_mixed_kv_only
            << " wide_cohorts=" << wide_cohorts
            << " wide_max_logit_diff=" << wide_worst << '\n'
            << std::flush;
  Require(
      sampled_acceptances > 0 && sampled_rejections > 0,
      "batch test must exercise sampled acceptance and residual correction");
  // Sampled members draft through the small head on this eight-session model.
  Require(sampled_small_head > 0,
          "batched sampled members never used the small draft head");
  std::cout << "batch sampled_accepted=" << sampled_acceptances
            << " rejected_cycles=" << sampled_rejections
            << " sampled_small_head_cycles=" << sampled_small_head
            << " history_and_residual_exact=1\n"
            << std::flush;
  // The exact comparisons above cover a catch-up cohort with several
  // KV-only sessions only if one ran.
  const auto mixed_kv_only = model->MixedKvOnlyCohorts() - mixed_kv_only_before;
  Require(!model->HasMtp() || mixed_kv_only > 0,
          "batch test never mixed two KV-only catch-ups with proposals");
  std::cout << "batch mixed_kv_only_cohorts=" << mixed_kv_only << '\n'
            << std::flush;
  // A complete target-state comparison catches recurrent/hidden differences
  // that a short output comparison could miss (draft ranges excluded, see
  // DraftStatsDiffer). A diverged sampled row has another history.
  for (std::size_t i = 0; i < serial.size(); ++i) {
    if (!diverged[i])
      RequireSameTargetSnapshot(*serial[i], *batched[i],
                                "batched row " + std::to_string(i));
  }
  // At least one sampled row must keep the exact path, so a fault only
  // sampled verification shows cannot hide behind divergence.
  const auto sampled_rows = std::ranges::count_if(
      serial_samplers,
      [](const auto& s) { return s.config().uses_random_sampling(); });
  Require(std::ranges::count(diverged, true) < sampled_rows,
          "every sampled batch row left the solo reference");
  std::cout << "batch sampled_rows_diverged="
            << std::ranges::count(diverged, true) << '\n';
  std::cout << "batch independent_state_exact=1\n" << std::flush;
}

void CheckLookupBatch(const std::shared_ptr<qfn::Model>& model) {
  namespace qt = gufo::tokenization;
  std::string error;
  std::vector<std::unique_ptr<qfn::Session>> serial, batched;
  std::vector<sampling::SamplerState> samplers, twins;
  for (std::size_t i = 0; i < 8; ++i) {
    std::string text =
        "Repeat the following text exactly, without an introduction or a "
        "code fence:\n\n";
    for (unsigned n = 0; n < 24; ++n)
      text += i % 2 ? "Monday, Tuesday, Wednesday, Thursday, Friday, "
                    : "red, blue, green, yellow, orange, purple, ";
    const std::array messages{qt::ChatMessage{qt::ChatRole::kUser, text}};
    const auto encoded = qt::QwenChatTemplate::RenderAndTokenize(
        model->tokenizer(), messages, {.enable_thinking = false}, &error);
    Require(encoded.has_value(), error);
    const std::vector<std::int32_t> prompt(encoded->begin(), encoded->end());
    serial.push_back(model->CreateSession(gufo::core::SessionMode::kSpeculative,
                                          2048, &error));
    batched.push_back(model->CreateSession(
        gufo::core::SessionMode::kSpeculative, 2048, &error));
    Require(
        serial.back() && batched.back() && serial.back()->Sync(prompt, &error),
        error);
    const auto snapshot = serial.back()->SaveSnapshot(&error);
    Require(snapshot && batched.back()->RestoreSnapshot(*snapshot, &error),
            error);
    sampling::SamplingConfig config;
    config.temperature = i % 2 ? 0.7F : 0.0F;
    config.seed = 19 + i;
    config.repeat_penalty = 1;
    config.frequency_penalty = 0;
    config.presence_penalty = 0;
    if (i % 4 == 1) {
      // Mix default sampled verification with unbounded sampling and greedy
      // peers, retaining exact per-session logits and replay across C2..C8.
      config.top_k = 20;
      config.top_p = 0.8F;
      config.presence_penalty = 1.5F;
    }
    samplers.emplace_back(
        config, std::vector<sampling::TokenId>(prompt.begin(), prompt.end()));
    twins.push_back(samplers.back());
  }
  // Sampled rows that left the solo reference (DraftStatsDiffer).
  std::vector<bool> diverged(serial.size(), false);
  // Exactly compared cohorts that verified proposals, wider cohorts
  // (kExactCohortRows), and accepted copies of the solo sessions.
  std::size_t exact_draft_cohorts = 0, wide_cohorts = 0;
  std::uint64_t sampled_copies = 0, greedy_copies = 0, exact_copies = 0;
  float wide_worst = 0.0F;
  for (const std::size_t width : {2, 4, 6, 8}) {
    // Cycle 4 splits kExactCohortRows rows over the cohort, so its
    // proposals are verified in one pass compared exactly.
    for (unsigned cycle = 0; cycle < 5; ++cycle) {
      std::vector<qfn::Session::DecodeResult> expected(width), actual(width);
      std::vector<qfn::Session::DecodeRequest> requests;
      std::vector<qfn::Session::SpeculativeStats> before, batch_before;
      for (std::size_t i = 0; i < width; ++i) {
        const std::size_t budget =
            cycle == 4
                ? kExactCohortRows / width + (i < kExactCohortRows % width)
            : cycle == 2 && i % 3 == 0 ? 3
                                       : 8;
        before.push_back(serial[i]->Statistics());
        batch_before.push_back(batched[i]->Statistics());
        // Unplanned greedy rows price drafts at the cohort width.
        Require(serial[i]->DecodeStep(budget, samplers[i], &expected[i], &error,
                                      false, static_cast<std::uint32_t>(width)),
                error);
        requests.push_back(
            {batched[i].get(), budget, &twins[i], &actual[i], false});
      }
      if (cycle % 2)
        std::reverse(requests.begin(), requests.end());
      Require(qfn::Session::DecodeBatch(requests, &error), error);
      std::vector<qfn::Session::SpeculativeStats> batch_after;
      for (std::size_t i = 0; i < width; ++i)
        batch_after.push_back(batched[i]->Statistics());
      const auto rows = CohortRows(batch_before, batch_after);
      const bool exact = rows <= kExactCohortRows;
      if (exact && rows > width)
        ++exact_draft_cohorts;
      wide_cohorts += !exact;
      for (std::size_t i = 0; i < width; ++i) {
        const auto a = serial[i]->Statistics();
        const auto b = batched[i]->Statistics();
        const auto where = "C" + std::to_string(width) + " cycle " +
                           std::to_string(cycle) + " row " + std::to_string(i);
        (i % 2 ? sampled_copies : greedy_copies) +=
            a.lookup_accepted - before[i].lookup_accepted;
        if (exact)
          exact_copies += b.lookup - batch_before[i].lookup;
        if (samplers[i].config().uses_random_sampling() && exact &&
            !diverged[i] && DraftStatsDiffer(a, b)) {
          diverged[i] = true;
          std::cout << "lookup " << where
                    << " sampled row left the solo reference: accepted "
                    << a.accepted << "/" << b.accepted << " drafted "
                    << a.drafted << "/" << b.drafted << '\n';
        }
        if (diverged[i] || !exact) {
          RequireValidRow(*model, *serial[i], expected[i].tokens, where);
          RequireValidRow(*model, *batched[i], actual[i].tokens, where);
          // A wide cohort: rows close to the solo run, then both sessions
          // back on the solo state.
          if (!diverged[i]) {
            wide_worst = std::max(
                wide_worst,
                RequireCloseRow(*model, *serial[i], *batched[i], where));
            Realign(*serial[i], *batched[i], samplers[i], twins[i], where);
          }
          continue;
        }
        Require(expected[i].tokens == actual[i].tokens &&
                    expected[i].stop == actual[i].stop &&
                    samplers[i].rng_state() == twins[i].rng_state() &&
                    a.drafted == b.drafted && a.accepted == b.accepted &&
                    a.lookup == b.lookup &&
                    a.lookup_accepted == b.lookup_accepted,
                "lookup changed tokens, RNG or proposals with batch peers at " +
                    where + " (accepted " + std::to_string(a.accepted) + "/" +
                    std::to_string(b.accepted) + ")");
        RequireExact(serial[i]->Logits(), batched[i]->Logits(),
                     "lookup changed batched target logits");
        auto left = samplers[i], right = twins[i];
        Require(left.Sample(serial[i]->Logits().first(
                    model->config().GenerationVocabSize())) ==
                        right.Sample(batched[i]->Logits().first(
                            model->config().GenerationVocabSize())) &&
                    left.rng_state() == right.rng_state(),
                "lookup changed the deferred sampled correction");
      }
    }
    std::cout << "lookup C" << width << " tokens_logits_RNG_exact=1\n"
              << std::flush;
  }
  // At least one exactly compared cohort verified lookup copies.
  Require(exact_draft_cohorts > 0 && exact_copies > 0,
          "lookup test never verified copies within " +
              std::to_string(kExactCohortRows) + " rows");
  std::cout << "lookup exact_draft_cohorts=" << exact_draft_cohorts
            << " exact_copies=" << exact_copies
            << " wide_cohorts=" << wide_cohorts
            << " wide_max_logit_diff=" << wide_worst << '\n';
  for (std::size_t i = 0; i < serial.size(); ++i) {
    if (!diverged[i])
      RequireSameTargetSnapshot(*serial[i], *batched[i],
                                "lookup batched row " + std::to_string(i));
  }
  Require(sampled_copies != 0 && greedy_copies != 0,
          "lookup batch check did not accept sampled and greedy copies");
  // At least one sampled row must keep the exact path (see the batch check).
  Require(std::ranges::count(diverged, true) <
              std::ranges::count_if(samplers,
                                    [](const auto& s) {
                                      return s.config().uses_random_sampling();
                                    }),
          "every sampled lookup row left the solo reference");
  std::cout << "lookup sampled_copies=" << sampled_copies
            << " greedy_copies=" << greedy_copies
            << " sampled_rows_diverged=" << std::ranges::count(diverged, true)
            << " snapshots_exact=1\n"
            << std::flush;
  // Serving can reuse the entire prefix without another Sync. Resetting
  // request policy must skip lookup for exactly the first speculative step.
  serial[0]->ResetDraftPolicy();
  batched[0]->ResetDraftPolicy();
  bool resumed_lookup = false;
  for (unsigned step = 0; step < 32; ++step) {
    const auto before = serial[0]->Statistics().lookup;
    qfn::Session::DecodeResult a, b;
    Require(serial[0]->DecodeStep(8, samplers[0], &a, &error, false) &&
                batched[0]->DecodeStep(8, twins[0], &b, &error, false),
            error);
    Require(
        a.tokens == b.tokens && samplers[0].rng_state() == twins[0].rng_state(),
        "lookup request reset changed replay");
    const auto copied = serial[0]->Statistics().lookup - before;
    if (step == 0)
      Require(copied == 0, "reused request copied " + std::to_string(copied) +
                               " tokens on its first step");
    else if (copied != 0) {
      resumed_lookup = true;
      break;
    }
  }
  Require(resumed_lookup, "request reset permanently disabled lookup");
  // Reuse a session whose old lookup index contains a different passage,
  // then rewind both sessions into the middle of a sampled copy. Restoring
  // only into a fresh session would miss stale index and resume state.
  const auto checkpoint = serial[1]->SaveSnapshot(&error);
  Require(checkpoint != nullptr, error);
  const auto saved_sampler = samplers[1];
  for (unsigned replay = 0; replay < 2; ++replay) {
    Require(serial[1]->RestoreSnapshot(*checkpoint, &error) &&
                batched[0]->RestoreSnapshot(*checkpoint, &error),
            error);
    auto left = saved_sampler, right = saved_sampler;
    for (const std::size_t budget : {1, 2, 8, 3, 8}) {
      qfn::Session::DecodeResult a, b;
      Require(serial[1]->DecodeStep(budget, left, &a, &error, false) &&
                  batched[0]->DecodeStep(budget, right, &b, &error, false),
              error);
      Require(a.tokens == b.tokens && a.stop == b.stop &&
                  left.rng_state() == right.rng_state(),
              "lookup restore into a used session changed sampled replay");
      RequireExact(serial[1]->Logits(), batched[0]->Logits(),
                   "lookup restore changed target logits");
    }
  }
  std::cout << "lookup restore_used_session_and_rewind_exact=1\n" << std::flush;
}

// The draft table's lifecycle on the device: rare tokens join it, the small
// head comes back once a window passes without a miss, tabled rare drafts map
// back to real IDs, a restore into a session with a populated table matches a
// fresh one, and a mixed batch matches isolated sessions.
std::vector<std::int32_t> RepeatTokens(std::vector<std::int32_t> pattern,
                                       std::size_t size) {
  std::vector<std::int32_t> out(size);
  for (std::size_t t = 0; t < size; ++t)
    out[t] = pattern[t % pattern.size()];
  return out;
}

std::size_t RareTokens(std::span<const std::int32_t> tokens) {
  return static_cast<std::size_t>(
      std::ranges::count_if(tokens, [](std::int32_t token) {
        return token >= static_cast<std::int32_t>(qfn::kMtpDraftVocab);
      }));
}

// One session lets even English greedy decoding use the reduced head in
// adaptive mode. A full-vocabulary load must skip it across cache restores.
void CheckFullMtpVocab(const std::shared_ptr<qfn::Model>& model) {
  using gufo::core::SessionMode;
  using Access = qfn::rocm::ExecutorTestAccess;
  Require(model->HasMtp() && !model->HasMtpDraftSubset(),
          "expected MTP with no draft subset");
  Require(
      !Access::HasDraftExtras(*model) &&
          model->HasFullDraftCopy() == (Access::DraftHeadCopyBytes(*model) > 0),
      "full projection must not allocate a table or sketch");
  std::string error;
  const auto korean =
      model->Tokenize("서울에 첫눈이 내리던 날, 소녀는 낡은 편지를");
  Require(RareTokens(korean) > 0, "Korean prompt needs a high token ID");
  for (const auto& prompt :
       {model->Tokenize("def merge_sort(values):\n    if len(values)"),
        korean}) {
    const auto start = [&](SessionMode mode) {
      auto session = model->CreateSession(mode, 256, &error);
      Require(session && session->Sync(prompt, &error), error);
      return session;
    };
    // Test proposals before target verification can hide a padding error.
    const auto logical = model->config().GenerationVocabSize();
    const auto valid = [logical](auto id) {
      return static_cast<std::uint32_t>(id) < logical;
    };
    {
      auto session = start(SessionMode::kSpeculative);
      sampling::SamplerState greedy;
      const auto anchor = greedy.Sample(session->Logits().first(logical));
      qfn::Session::DraftProbe probe;
      Require(session->ProbeDraftChain(anchor, 7, &probe, &error), error);
      Require(!probe.small_head && probe.depth == 7 &&
                  std::ranges::all_of(probe.tokens, valid),
              "full MTP proposed a padded token");
      for (const auto& row : probe.candidates) {
        Require(
            row.size > 0 && row.size <= row.ids.size() &&
                std::ranges::all_of(std::span(row.ids).first(row.size), valid),
            "full MTP candidates include padding");
      }
    }
    for (float temperature : {0.0F, 0.8F}) {
      sampling::SamplerState sampler(
          {.temperature = temperature, .top_k = 20, .seed = 11},
          std::vector<sampling::TokenId>(prompt.begin(), prompt.end()));
      auto session = start(SessionMode::kSpeculative);
      const auto snapshot = session->SaveSnapshot(&error);
      Require(snapshot != nullptr, error);
      auto live = sampler;
      const auto expected = gufo::test::DecodeMtpReplay(*session, live, 32);
      Require(std::ranges::all_of(expected.tokens, valid),
              "full projection emitted a padded token");
      Require(expected.drafted > session->Statistics().lookup &&
                  session->Statistics().small_head_cycles == 0,
              "full MTP must exercise the neural head without a subset");
      Require(session->RestoreSnapshot(*snapshot, &error), error);
      auto replay = sampler;
      Require(gufo::test::DecodeMtpReplay(*session, replay, 32) == expected &&
                  session->Statistics().small_head_cycles == 0,
              "full MTP replay changed after restore");
      if (temperature == 0) {
        session.reset();
        auto ar = start(SessionMode::kAutoregressive);
        Require(gufo::test::DecodeMtpReplay(*ar, sampler, 32).tokens ==
                    expected.tokens,
                "full MTP greedy output differs from AR");
      }
    }
  }
  std::cout << "Full MTP vocabulary, greedy AR and snapshot replay passed\n";
}

// Even a correct proposal can change a greedy answer if the target pass
// switches to matrix reductions. Check every committed token as peers leave.
void CheckGreedyMtpTiles(const std::shared_ptr<qfn::Model>& model) {
  using gufo::core::SessionMode;
  using Session = qfn::Session;
  constexpr std::size_t lanes = qfn::rocm::kBatchSessions;
  constexpr std::size_t tile = qfn::rocm::kDecodeRows;
  std::string error;
  const auto prompt = model->Tokenize("겨울 바닷가 마을에 폭설이 내리던 밤,");
  auto start = [&](SessionMode mode) {
    auto s = model->CreateSession(mode, 256, &error);
    Require(s && s->Sync(prompt, &error), error);
    return s;
  };
  sampling::SamplerState greedy({.temperature = 0, .seed = 42});
  auto reference = greedy;
  const auto ar = gufo::test::DecodeMtpReplay(
                      *start(SessionMode::kAutoregressive), reference, 96)
                      .tokens;
  std::vector<std::unique_ptr<Session>> sessions;
  std::vector<sampling::SamplerState> samplers(lanes, greedy);
  for (std::size_t i = 0; i < lanes; ++i)
    sessions.push_back(start(SessionMode::kSpeculative));
  std::size_t verified = 0;
  for (std::size_t n = lanes; n > 1; --n) {
    std::vector<unsigned> trials(n);
    for (int step = 0; step < 4; ++step) {
      std::vector<Session::DecodeResult> out(n);
      std::vector<Session::DecodeRequest> requests;
      std::vector<Session::SpeculativeStats> before;
      for (std::size_t i = 0; i < n; ++i) {
        before.push_back(sessions[i]->Statistics());
        const auto budget = step == 3 && i + 1 == n ? 1U : tile;
        requests.push_back(
            {sessions[i].get(), budget, &samplers[i], &out[i], false});
      }
      Require(Session::DecodeBatch(requests, &error), error);
      std::size_t pass_end = 0, pass_width = 0, pass_rows = 0;
      for (std::size_t i = 0; i < n; ++i) {
        const auto stats = sessions[i]->Statistics();
        const auto rows = 1 + stats.drafted - before[i].drafted;
        const auto width = out[i].physical_width;
        if (i == pass_end) {
          pass_width = width;
          pass_end = i + width;
          pass_rows = 0;
        }
        pass_rows += rows;
        Require(width > 0 && width == pass_width && pass_end <= n &&
                    pass_rows <= tile,
                "greedy MTP exceeded a target tile");
        if (n == tile && step == 0)
          Require(width < n && rows == 2, "missing initial MTP probe");
        if (n == tile && step == 1)
          Require(width == n && rows == 1, "missing full MTP anchor pass");
        if (n > tile / 2 && n < tile && step < 3) {
          Require(width == n && rows <= 2 && (i + 1 != n || pass_rows == tile),
                  "greedy MTP did not fill the remaining rows");
          trials[i] += rows - 1;
        }
        const auto tokens = sessions[i]->Tokens().subspan(prompt.size());
        Require(!out[i].tokens.empty() &&
                    out[i].tokens.size() <= requests[i].max_tokens &&
                    tokens.size() <= ar.size() &&
                    std::equal(tokens.begin(), tokens.end(), ar.begin()),
                "concurrent greedy MTP differs from AR");
        verified += out[i].tokens.size();
      }
    }
    if (3 * (tile - n) == n)
      Require(std::ranges::all_of(trials, [](auto v) { return v == 1; }),
              "spare MTP rows did not rotate over the group");
  }
  // A long seeded neighbor keeps its isolated draws, including when the
  // two requests arrive in reverse order. The greedy lane stays on AR.
  auto peer = start(SessionMode::kSpeculative);
  auto serial = start(SessionMode::kSpeculative);
  sampling::SamplerState random({.temperature = 0.8F, .top_k = 20, .seed = 43});
  auto solo = random;
  bool mixed_split = false;
  for (int step = 0; step < 4; ++step) {
    std::array<Session::DecodeResult, lanes> out;
    Session::DecodeResult expected;
    std::vector<Session::DecodeRequest> requests;
    for (std::size_t i = 0; i + 1 < lanes; ++i)
      requests.push_back(
          {sessions[i].get(), tile, &samplers[i], &out[i], false});
    requests.push_back({peer.get(), tile, &random, &out.back(), false});
    if (step % 2)
      std::ranges::reverse(requests);
    Require(serial->DecodeStep(tile, solo, &expected, &error, false) &&
                Session::DecodeBatch(requests, &error),
            error);
    mixed_split |= out.back().physical_width < lanes;
    Require(out.back().tokens == expected.tokens &&
                random.rng_state() == solo.rng_state(),
            "mixed MTP batch changed seeded draws");
    for (std::size_t i = 0; i + 1 < lanes; ++i) {
      const auto tokens = sessions[i]->Tokens().subspan(prompt.size());
      Require(!out[i].tokens.empty() && tokens.size() <= ar.size() &&
                  std::equal(tokens.begin(), tokens.end(), ar.begin()),
              "mixed MTP batch changed greedy output");
      verified += out[i].tokens.size();
    }
  }
  Require(mixed_split, "mixed MTP group never split verification");
  // One spare row and only two eligible peers. A reused slot must
  // forget the wait it accumulated before the new request.
  const auto narrow = tile - 1;
  for (std::size_t i = 2; i < narrow; ++i)
    sessions[i] = start(SessionMode::kAutoregressive);
  for (int step = 0; step < 5; ++step) {
    if (step <= 1)
      for (std::size_t i = 0; i < 2; ++i)
        sessions[i]->ResetDraftPolicy();
    std::vector<Session::DecodeResult> out(narrow);
    std::vector<Session::DecodeRequest> requests;
    std::array<std::uint64_t, 2> before{};
    for (std::size_t i = 0; i < narrow; ++i) {
      if (i < before.size())
        before[i] = sessions[i]->Statistics().drafted;
      requests.push_back(
          {sessions[i].get(), tile, &samplers[i], &out[i], false});
    }
    Require(Session::DecodeBatch(requests, &error), error);
    for (std::size_t i = 0; i < narrow; ++i) {
      const auto tokens = sessions[i]->Tokens().subspan(prompt.size());
      Require(out[i].physical_width == narrow && tokens.size() <= ar.size() &&
                  std::equal(tokens.begin(), tokens.end(), ar.begin()),
              "ordinary neighbors changed greedy MTP verification");
      if (i < before.size()) {
        const auto granted = step == 0 ? 0U : (step - 1) % 2;
        Require(sessions[i]->Statistics().drafted == before[i] + (i == granted),
                "ordinary neighbors or stale waits skewed MTP rotation");
      }
      verified += out[i].tokens.size();
    }
  }
  std::cout << "Greedy MTP tiles matched AR on " << verified << " tokens\n";
}

// The full projection is optional at admission. A materialized prefix from
// a packed run must still be valid when a fresh load releases the copy.
void CheckFullDraftRelease(
    std::shared_ptr<qfn::Model>& model,
    const std::function<std::shared_ptr<qfn::Model>()>& reload) {
  if (!model->HasFullDraftCopy())
    return;
  using gufo::core::SessionMode;
  using Access = qfn::rocm::ExecutorTestAccess;
  std::string error;
  const auto prompt = model->Tokenize("보고서 제목과 주요 내용을 작성하세요.");
  auto session = model->CreateSession(SessionMode::kSpeculative, 256, &error);
  Require(session && session->Sync(prompt, &error), error);
  sampling::SamplerState greedy({.temperature = 0, .seed = 42});
  (void)gufo::test::DecodeMtpReplay(*session, greedy, 8);
  const auto snapshot =
      session->SaveSnapshot(&error, qfn::Session::SnapshotMode::kMaterialized);
  Require(snapshot != nullptr, error);
  auto replay = greedy;
  const auto expected = gufo::test::DecodeMtpReplay(*session, greedy, 32);
  Require(model->ReleaseDraftHeadCopy() == 0, "freed a bound draft copy");
  session.reset();
  model.reset();
  model = reload();
  const auto bytes = Access::DraftHeadCopyBytes(*model);
  Require(model->WarmUp(&error), error);
  Require(bytes && model->ReleaseDraftHeadCopy() == bytes &&
              !model->HasFullDraftCopy() && !Access::HasDraftExtras(*model),
          "failed to release full projection before serving");
  session = model->CreateSession(SessionMode::kSpeculative, 256, &error);
  Require(session && session->RestoreSnapshot(*snapshot, &error), error);
  const auto restored = gufo::test::DecodeMtpReplay(*session, replay, 32);
  Require(restored.drafted > session->Statistics().lookup &&
              restored.tokens == expected.tokens,
          "greedy continuation changed after full projection release");
  std::cout << "Full draft release and cross-load restore passed\n";
}

// The reduced draft head serves one-session greedy requests (and planned
// batches); on a multi-session model an unplanned greedy request keeps the
// full head, so this check needs a one-session model. Greedy prompt lookup can
// supply a whole chain without any draft head, so head use is judged per cycle,
// for the cycles that draft through the MTP head.
void CheckDraftVocabLifecycle(const std::shared_ptr<qfn::Model>& model) {
  if (!model->HasMtp())
    return;
  Require(model->DecodeConcurrency() == 1,
          "the draft-vocabulary lifecycle needs a one-session model");
  std::string error;
  const auto create = [&] {
    auto session = model->CreateSession(gufo::core::SessionMode::kSpeculative,
                                        6145, &error);
    Require(session != nullptr, error);
    return session;
  };
  // Continue an assistant's requested repetition. Raw repeated text can be
  // interpreted as a user turn and answered with an English explanation.
  // Every rare token appears in the first copy; the complete copies after
  // it run well past the window without a miss.
  const auto repeated = [&](const std::string& text) {
    namespace qt = gufo::tokenization;
    const auto pattern = model->Tokenize(text);
    Require(!pattern.empty() && RareTokens(pattern) * 3 >= pattern.size(),
            "lifecycle pattern is not mostly rare tokens");
    const std::array messages{qt::ChatMessage{
        qt::ChatRole::kUser,
        "Repeat the following text exactly 100 times. Output only the "
        "repetitions, with no explanation or numbering:\n" +
            text}};
    const auto encoded = qt::QwenChatTemplate::RenderAndTokenize(
        model->tokenizer(), messages, {.enable_thinking = false}, &error);
    Require(encoded.has_value(), error);
    std::vector<std::int32_t> prompt(encoded->begin(), encoded->end());
    const auto copies =
        2 +
        (qfn::kMtpDraftVocabWindow + 64 + pattern.size() - 1) / pattern.size();
    const auto continuation = RepeatTokens(pattern, copies * pattern.size());
    prompt.insert(prompt.end(), continuation.begin(), continuation.end());
    Require(prompt.size() + 64 < 2048,
            "lifecycle fixture is not a short prompt");
    return prompt;
  };
  const auto thai = repeated(
      "แมวสีส้มนอน"
      "บนหลังคา สุน"
      "ัขสีดำวิ่งใ"
      "นสวน ");
  const auto hindi = repeated(
      "नारंगी बिल्ल"
      "ी छत पर सोती ह"
      "ै, काला कुत्त"
      "ा बगीचे में द"
      "ौड़ता है। ");
  const auto decode = [&](qfn::Session& session,
                          sampling::SamplerState& sampler, unsigned cycles) {
    std::vector<std::int32_t> out;
    for (unsigned c = 0; c < cycles; ++c) {
      qfn::Session::DecodeResult step;
      Require(session.DecodeStep(8, sampler, &step, &error, false), error);
      out.insert(out.end(), step.tokens.begin(), step.tokens.end());
    }
    return out;
  };
  // Cycles whose chain starts with an MTP draft, and how many of those used
  // the small head. A cycle of prompt-lookup copies alone drafts nothing.
  struct HeadUse {
    std::uint64_t drafting{0};
    std::uint64_t small_head{0};
  };
  const auto decode_counted = [&](qfn::Session& session,
                                  sampling::SamplerState& sampler,
                                  unsigned cycles, HeadUse* use) {
    std::vector<std::int32_t> out;
    for (unsigned c = 0; c < cycles; ++c) {
      const auto before = session.Statistics();
      qfn::Session::DecodeResult step;
      Require(session.DecodeStep(8, sampler, &step, &error, false), error);
      out.insert(out.end(), step.tokens.begin(), step.tokens.end());
      const auto& after = session.Statistics();
      if (after.drafted - before.drafted > after.lookup - before.lookup) {
        ++use->drafting;
        use->small_head += after.small_head_cycles - before.small_head_cycles;
      }
    }
    return out;
  };
  const auto history = [](std::span<const std::int32_t> tokens) {
    return std::vector<sampling::TokenId>(tokens.begin(), tokens.end());
  };

  // Rare tokens in the prompt were misses, but the window has passed, so the
  // greedy continuation drafts its rare tokens through the table. It also
  // repeats the prompt, so lookup copies supply some of its chains.
  auto t = create();
  Require(t->Sync(thai, &error), error);
  sampling::SamplerState greedy({}, history(thai));
  HeadUse tabled;
  const auto thai_out = decode_counted(*t, greedy, 8, &tabled);
  const auto& ts = t->Statistics();
  Require(tabled.drafting > 0, "no tabled cycle drafted through the MTP head");
  Require(tabled.small_head == tabled.drafting,
          "tabled text did not return to the small head");
  if (RareTokens(thai_out) * 3 < thai_out.size()) {
    // Keep the coverage requirement below strict, but distinguish a fixture
    // continuation assumption from speculative decoding changing the target.
    auto ar = model->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                   6145, &error);
    Require(ar && ar->Sync(thai, &error), error);
    sampling::SamplerState ar_greedy({}, history(thai));
    std::vector<std::int32_t> reference;
    while (reference.size() < thai_out.size()) {
      qfn::Session::DecodeResult step;
      Require(ar->DecodeStep(1, ar_greedy, &step, &error, false), error);
      Require(step.tokens.size() == 1, "empty Thai AR diagnostic step");
      reference.push_back(step.tokens.front());
    }
    std::cout << "draft table Thai coverage: prompt_tokens=" << thai.size()
              << " generated=" << thai_out.size()
              << " rare=" << RareTokens(thai_out)
              << " AR_tokens_exact=" << (reference == thai_out)
              << "\nMTP text: " << model->Decode(thai_out)
              << "\nAR text: " << model->Decode(reference) << "\nMTP IDs:";
    for (const auto token : thai_out)
      std::cout << ' ' << token;
    std::cout << "\nAR IDs:";
    for (const auto token : reference)
      std::cout << ' ' << token;
    std::cout << '\n' << std::flush;
    Require(reference == thai_out,
            "Thai continuation differs between AR and speculative decoding");
  }
  Require(RareTokens(thai_out) * 3 >= thai_out.size(),
          "the repeated Thai continuation has too few rare tokens");
  // Wrong table IDs would reject every drafted rare token. Accepted copies
  // are not drafts of the head, so they are left out.
  Require((ts.accepted - ts.lookup_accepted) * 2 >= ts.drafted - ts.lookup,
          "small-head drafts of tabled tokens were rejected");
  // Later restores into this session replace its statistics.
  const auto tabled_copies = ts.lookup;

  // A second request with its own table, then a restore of each into the
  // other's populated session against a restore into a fresh one.
  auto h = create();
  Require(h->Sync(hindi, &error), error);
  sampling::SamplerState hindi_greedy({}, history(hindi));
  (void)decode(*h, hindi_greedy, 4);
  const auto thai_snapshot = t->SaveSnapshot(&error);
  const auto hindi_snapshot = h->SaveSnapshot(&error);
  Require(thai_snapshot && hindi_snapshot, error);
  for (const bool sampled : {false, true}) {
    for (auto* pair : {&thai_snapshot, &hindi_snapshot}) {
      auto& used = pair == &thai_snapshot ? h : t;
      auto fresh = create();
      Require(used->RestoreSnapshot(**pair, &error) &&
                  fresh->RestoreSnapshot(**pair, &error),
              error);
      const auto restored = used->Tokens();
      const sampling::SamplingConfig config{
          .temperature = sampled ? 0.8F : 0.0F, .seed = 91};
      sampling::SamplerState a(config, history(restored));
      sampling::SamplerState b(config, history(restored));
      HeadUse use;
      const auto expected = decode_counted(*fresh, a, 4, &use);
      const auto actual = decode(*used, b, 4);
      const auto& fs = fresh->Statistics();
      const auto& us = used->Statistics();
      Require(expected == actual && a.rng_state() == b.rng_state() &&
                  fs.drafted == us.drafted && fs.accepted == us.accepted &&
                  fs.small_head_cycles == us.small_head_cycles,
              "restore into a populated draft table differs from a fresh "
              "session");
      // The restored Thai table keeps drafting through the small head.
      // Greedy lookup may copy every chain; sampled cycles always draft.
      Require(pair != &thai_snapshot || (use.small_head == use.drafting &&
                                         (!sampled || use.drafting > 0)),
              "a restored draft table left the small head");
      RequireExact(fresh->Logits(), used->Logits(),
                   "restore into a populated draft table changed logits");
    }
  }

  // Switching to penalties preserves the target/predictor checkpoint.
  // Greedy and sampled penalized proposals may both use the table. Both must
  // replay exactly in populated and fresh sessions.
  for (const float temperature : {0.0F, 0.8F}) {
    auto fresh = create();
    Require(t->RestoreSnapshot(*thai_snapshot, &error) &&
                fresh->RestoreSnapshot(*thai_snapshot, &error),
            error);
    t->ResetDraftPolicy();
    fresh->ResetDraftPolicy();
    const sampling::SamplingConfig config{
        .temperature = temperature, .seed = 73, .presence_penalty = 1.5F};
    sampling::SamplerState a(config, history(t->Tokens()));
    auto b = a;
    const auto expected = gufo::test::DecodeMtpReplay(*fresh, a, 32);
    const auto actual = gufo::test::DecodeMtpReplay(*t, b, 32);
    Require(expected == actual && actual.drafted > 0,
            "penalized replay differs after a populated draft table");
    Require(t->Statistics().small_head_cycles > 0 &&
                fresh->Statistics().small_head_cycles > 0,
            "penalized replay did not exercise the reduced head");
    RequireExact(fresh->Logits(), t->Logits(),
                 "penalized replay changed target logits");
  }

  // A mixed batch: two members on the small head (one with rare rows
  // tabled, one with specials only) and one whose new rare tokens keep it on
  // the full head. Every member must match its isolated twin.
  const auto english = model->Tokenize("Continue the list: red, blue, blue,");
  auto fresh_script = model->Tokenize(
      "คำขอ: ต่อไป "
      "แดง, น้ำเงิน,");
  Require(RareTokens(fresh_script) > 0, "full-head member has no rare token");
  std::vector<std::unique_ptr<qfn::Session>> serial, batched;
  std::vector<sampling::SamplerState> serial_samplers, batch_samplers;
  for (std::size_t i = 0; i < 3; ++i) {
    serial.push_back(create());
    batched.push_back(create());
    if (i == 0) {
      Require(serial[i]->RestoreSnapshot(*thai_snapshot, &error) &&
                  batched[i]->RestoreSnapshot(*thai_snapshot, &error),
              error);
    } else {
      const auto& prompt = i == 1 ? english : fresh_script;
      Require(
          serial[i]->Sync(prompt, &error) && batched[i]->Sync(prompt, &error),
          error);
    }
    const sampling::SamplingConfig config{
        .temperature = i < 2 ? 0.0F : 0.3F,
        .seed = static_cast<std::int64_t>(17 + i)};
    serial_samplers.emplace_back(config, history(serial[i]->Tokens()));
    batch_samplers.emplace_back(config, history(batched[i]->Tokens()));
  }
  // Members whose draft statistics left the isolated twin's: batched
  // drafting may round draft state an ulp off (DraftStatsDiffer), which can
  // change a greedy member's acceptance and so where its steps end, not its
  // tokens. Their streams are compared as they grow and at equal length below.
  std::array<bool, 3> diverged{};
  for (unsigned cycle = 0; cycle < 3; ++cycle) {
    const auto tabled_before = batched[0]->Statistics();
    std::vector<qfn::Session::DecodeResult> expected(3), actual(3);
    std::vector<qfn::Session::DecodeRequest> requests;
    for (std::size_t i = 0; i < 3; ++i) {
      // Budgets 3 + 3 + 2 keep the cohort within kExactCohortRows rows, so
      // every member is compared exactly.
      const std::size_t budget = i < 2 ? 3 : 2;
      static_assert(3 + 3 + 2 <= kExactCohortRows);
      // Unplanned greedy rows price drafts at the cohort width.
      Require(serial[i]->DecodeStep(budget, serial_samplers[i], &expected[i],
                                    &error, false, 3),
              error);
      requests.push_back(
          {batched[i].get(), budget, &batch_samplers[i], &actual[i], false});
    }
    Require(qfn::Session::DecodeBatch(requests, &error), error);
    for (std::size_t i = 0; i < 3; ++i) {
      const auto& a = serial[i]->Statistics();
      const auto& b = batched[i]->Statistics();
      const auto where = "mixed-head member " + std::to_string(i) + " cycle " +
                         std::to_string(cycle);
      if (!diverged[i] && DraftStatsDiffer(a, b)) {
        diverged[i] = true;
        std::cout << where << " left its isolated twin's acceptance: accepted "
                  << a.accepted << "/" << b.accepted << " drafted " << a.drafted
                  << "/" << b.drafted << '\n';
      }
      if (diverged[i]) {
        RequireValidRow(*model, *serial[i], expected[i].tokens, where);
        RequireValidRow(*model, *batched[i], actual[i].tokens, where);
        if (!serial_samplers[i].config().uses_random_sampling()) {
          const auto left = serial[i]->Tokens(), right = batched[i]->Tokens();
          const auto n = std::min(left.size(), right.size());
          Require(std::ranges::equal(left.first(n), right.first(n)),
                  "greedy " + where + " tokens differ from its isolated twin");
        }
        continue;
      }
      Require(
          expected[i].tokens == actual[i].tokens &&
              serial_samplers[i].rng_state() == batch_samplers[i].rng_state() &&
              a.drafted == b.drafted && a.accepted == b.accepted &&
              a.small_head_cycles == b.small_head_cycles,
          "mixed-head batch member " + std::to_string(i) +
              " differs from its isolated session at cycle " +
              std::to_string(cycle) + ": tokens " +
              std::to_string(expected[i].tokens == actual[i].tokens) + " rng " +
              std::to_string(serial_samplers[i].rng_state() ==
                             batch_samplers[i].rng_state()) +
              " drafted " + std::to_string(a.drafted) + "/" +
              std::to_string(b.drafted) + " accepted " +
              std::to_string(a.accepted) + "/" + std::to_string(b.accepted) +
              " small_head " + std::to_string(a.small_head_cycles) + "/" +
              std::to_string(b.small_head_cycles));
      RequireExact(
          serial[i]->Logits(), batched[i]->Logits(),
          "mixed-head batch changed logits of member " + std::to_string(i));
    }
    // The tabled member repeats its prompt, so lookup may copy its whole
    // chain; a chain it drafts must use the small head.
    const auto& tabled_after = batched[0]->Statistics();
    Require(tabled_after.drafted - tabled_before.drafted ==
                    tabled_after.lookup - tabled_before.lookup ||
                tabled_after.small_head_cycles ==
                    tabled_before.small_head_cycles + 1,
            "the tabled batch member drafted over the full head");
    if (cycle == 0) {
      Require(batched[1]->Statistics().small_head_cycles == 1 &&
                  batched[2]->Statistics().small_head_cycles == 0,
              "the batch did not mix small-head and full-head members");
    }
  }
  // A diverged greedy member: bring the shorter side to the same length with
  // one-token steps; tokens and target logits must then be equal.
  for (std::size_t i = 0; i < 2; ++i) {
    if (!diverged[i])
      continue;
    for (unsigned guard = 0;
         serial[i]->Tokens().size() != batched[i]->Tokens().size(); ++guard) {
      Require(guard < 64, "diverged greedy member did not catch up");
      const bool serial_short =
          serial[i]->Tokens().size() < batched[i]->Tokens().size();
      auto& session = serial_short ? serial[i] : batched[i];
      auto& sampler = serial_short ? serial_samplers[i] : batch_samplers[i];
      qfn::Session::DecodeResult step;
      Require(session->DecodeStep(1, sampler, &step, &error, false), error);
    }
    Require(std::ranges::equal(serial[i]->Tokens(), batched[i]->Tokens()),
            "greedy mixed-head member " + std::to_string(i) +
                " tokens differ from its isolated twin");
    RequireExact(serial[i]->Logits(), batched[i]->Logits(),
                 "greedy mixed-head member " + std::to_string(i) +
                     " logits differ from its isolated twin at equal length");
  }
  std::cout << "draft table: small head returns after the window ("
            << tabled.small_head << "/" << tabled.drafting
            << " drafting cycles, " << tabled_copies
            << " lookup copies), tabled rare drafts map back, restores into "
               "used tables and mixed batches are exact\n";
}

// On a two-session model, sampled requests draft through the small head
// alone and in batches, and each request's head choice and table stay its
// own: an isolated run, peers joining and leaving, and reordered pairs give
// identical tokens (reasoning included), RNG, acceptance, head use and
// logits. Restores into used sessions match fresh ones. Plain greedy uses
// the small head alone and in a jointly planned batch, keeps the full head
// beside a sampled peer, and its text is the same either way.
void CheckSampledDraftHead(const std::shared_ptr<qfn::Model>& model) {
  namespace qt = gufo::tokenization;
  if (!model->HasMtp())
    return;
  Require(model->DecodeConcurrency() == 2,
          "the sampled draft-head check needs a two-session model");
  std::string error;
  // A pair of this budget fits kExactCohortRows rows, so batched members
  // compare exactly with their isolated runs.
  constexpr std::size_t kPairBudget = kExactCohortRows / 2;
  const auto create = [&] {
    auto session = model->CreateSession(gufo::core::SessionMode::kSpeculative,
                                        6145, &error);
    Require(session != nullptr, error);
    return session;
  };
  const auto chat = [&](const std::string& user, bool thinking) {
    const std::array messages{qt::ChatMessage{qt::ChatRole::kUser, user}};
    const auto encoded = qt::QwenChatTemplate::RenderAndTokenize(
        model->tokenizer(), messages, {.enable_thinking = thinking}, &error);
    Require(encoded.has_value(), error);
    return std::vector<std::int32_t>(encoded->begin(), encoded->end());
  };
  auto json = std::make_shared<sampling::TokenConstraint>();
  json->grammar = sampling::JsonConstraint::Compile(
      gufo::json::parse(R"({"type":"object","properties":{"summary":)"
                        R"({"type":"string"}},"required":["summary"],)"
                        R"("additionalProperties":false})"),
      true);
  json->vocabulary = std::make_shared<sampling::ConstraintVocabulary>(
      model->config().GenerationVocabSize(), [&](std::uint32_t id) {
        const auto& tokenizer = model->tokenizer();
        return sampling::ConstraintVocabulary::Piece{
            tokenizer.DecodeTokenCopy(id), tokenizer.IsStopToken(id)};
      });
  // Pi-like defaults, sampled penalties, a Thai request that starts on the
  // full head, and a constrained JSON request.
  struct Member {
    std::vector<std::int32_t> prompt;
    sampling::SamplingConfig config;
  };
  const std::array<Member, 4> members{{
      {chat("Write a Python function that merges overlapping intervals, "
            "then explain its complexity.",
            true),
       {.temperature = 1.0F, .top_k = 20, .top_p = 0.95F, .seed = 11}},
      {chat("List practical tips for reviewing a pull request.", true),
       {.temperature = 0.8F,
        .seed = 12,
        .frequency_penalty = 0.2F,
        .presence_penalty = 1.5F}},
      {chat("เขียนกลอน"
            "สั้นๆ เกี่"
            "ยวกับฝนที"
            "่ตกในเมือ"
            "ง",
            true),
       {.temperature = 0.8F, .top_k = 20, .seed = 13}},
      {chat("Summarize the benefits of unit tests as JSON.", false),
       {.temperature = 0.8F, .seed = 14, .constraint = json}},
  }};
  Require(RareTokens(members[2].prompt) > 0, "Thai member has no rare token");
  constexpr std::size_t kCycles = 8;
  struct Run {
    std::vector<std::unique_ptr<qfn::Session>> sessions;
    std::vector<sampling::SamplerState> samplers;
    std::vector<std::vector<std::int32_t>> generated;
    std::vector<std::size_t> full_head_drafts;
  };
  const auto start = [&] {
    Run run;
    for (const auto& member : members) {
      run.sessions.push_back(create());
      Require(run.sessions.back()->Sync(member.prompt, &error), error);
      run.samplers.emplace_back(
          member.config, std::vector<sampling::TokenId>(member.prompt.begin(),
                                                        member.prompt.end()));
      run.generated.emplace_back();
      run.full_head_drafts.push_back(0);
    }
    return run;
  };
  // Small-head batches and mixed small/full-head batches seen in a schedule.
  struct BatchUse {
    std::size_t all_small{0};
    std::size_t mixed{0};
  };
  const auto step = [&](Run& run, std::span<const std::size_t> group,
                        BatchUse* use) {
    std::vector<qfn::Session::SpeculativeStats> before;
    std::vector<qfn::Session::DecodeResult> results(group.size());
    std::vector<qfn::Session::DecodeRequest> requests;
    for (std::size_t g = 0; g < group.size(); ++g) {
      const auto i = group[g];
      before.push_back(run.sessions[i]->Statistics());
      requests.push_back({run.sessions[i].get(), kPairBudget, &run.samplers[i],
                          &results[g], false});
    }
    if (requests.size() == 1) {
      Require(
          run.sessions[group[0]]->DecodeStep(
              kPairBudget, run.samplers[group[0]], &results[0], &error, false),
          error);
    } else {
      Require(qfn::Session::DecodeBatch(requests, &error), error);
    }
    std::size_t drafting = 0, small = 0;
    for (std::size_t g = 0; g < group.size(); ++g) {
      const auto i = group[g];
      const auto& after = run.sessions[i]->Statistics();
      Require(!results[g].tokens.empty(), "sampled step made no progress");
      run.generated[i].insert(run.generated[i].end(), results[g].tokens.begin(),
                              results[g].tokens.end());
      if (after.drafted - before[g].drafted > after.lookup - before[g].lookup) {
        ++drafting;
        const auto used_small =
            after.small_head_cycles - before[g].small_head_cycles;
        small += used_small;
        run.full_head_drafts[i] += used_small == 0;
      }
    }
    if (use && group.size() > 1 && drafting == group.size()) {
      use->all_small += small == drafting;
      use->mixed += small != 0 && small != drafting;
    }
  };
  // Each member decodes kCycles steps in every schedule.
  using Group = std::vector<std::size_t>;
  const std::vector<Group> isolated = [&] {
    std::vector<Group> groups;
    for (std::size_t i = 0; i < members.size(); ++i)
      for (std::size_t c = 0; c < kCycles; ++c)
        groups.push_back({i});
    return groups;
  }();
  // Peers join and leave: member 0 starts alone, the Thai member joins and
  // leaves, then member 1; later pairs mix penalties, the constraint and
  // the Thai member, and some members finish alone.
  const std::vector<Group> overlapping{{0},    {0},    {0, 2}, {0, 2}, {0, 2},
                                       {0, 1}, {0, 1}, {0},    {1, 3}, {1, 3},
                                       {1, 2}, {1, 2}, {1},    {1, 3}, {3},
                                       {2, 3}, {2, 3}, {2},    {3},    {3}};
  const std::vector<Group> reordered = [&] {
    std::vector<Group> groups;
    for (std::size_t c = 0; c < kCycles; ++c) {
      groups.push_back(c % 2 ? Group{1, 0} : Group{0, 1});
      groups.push_back(c % 2 ? Group{2, 3} : Group{3, 2});
    }
    return groups;
  }();
  const auto play = [&](const std::vector<Group>& schedule, BatchUse* use) {
    std::array<std::size_t, 4> count{};
    for (const auto& group : schedule)
      for (const auto i : group)
        ++count[i];
    Require(std::ranges::all_of(count, [](auto c) { return c == kCycles; }),
            "schedule gives a member the wrong number of cycles");
    auto run = start();
    for (const auto& group : schedule)
      step(run, group, use);
    return run;
  };
  const auto reference = play(isolated, nullptr);
  BatchUse overlap_use, reordered_use;
  for (const auto* schedule : {&overlapping, &reordered}) {
    const auto run = play(
        *schedule, schedule == &overlapping ? &overlap_use : &reordered_use);
    std::size_t moved = 0;
    for (std::size_t i = 0; i < members.size(); ++i) {
      const auto& a = reference.sessions[i]->Statistics();
      const auto& b = run.sessions[i]->Statistics();
      // A member whose acceptance moved with its peers takes other draws
      // (DraftStatsDiffer): only valid output is checked. Equal acceptance
      // does not pin its tokens: the batched draft probabilities can move a
      // proposal or a rejected draft's correction (max(0, p - q)), and with
      // it the later draws.
      if (DraftStatsDiffer(a, b) ||
          reference.generated[i] != run.generated[i]) {
        const auto where = "overlap member " + std::to_string(i);
        RequireValidRow(*model, *run.sessions[i], run.generated[i], where);
        std::cout << where << " draws moved with its peers: accepted "
                  << a.accepted << "/" << b.accepted << " drafted " << a.drafted
                  << "/" << b.drafted << '\n';
        ++moved;
        continue;
      }
      Require(reference.generated[i] == run.generated[i] &&
                  reference.samplers[i].rng_state() ==
                      run.samplers[i].rng_state() &&
                  std::ranges::equal(reference.samplers[i].history(),
                                     run.samplers[i].history()) &&
                  a.cycles == b.cycles && a.drafted == b.drafted &&
                  a.accepted == b.accepted &&
                  a.small_head_cycles == b.small_head_cycles &&
                  a.lookup == b.lookup &&
                  a.lookup_accepted == b.lookup_accepted,
              "sampled member " + std::to_string(i) +
                  " depends on its overlap schedule");
      RequireExact(
          reference.sessions[i]->Logits(), run.sessions[i]->Logits(),
          "overlap schedule changed logits of member " + std::to_string(i));
    }
    Require(moved < members.size(),
            "every sampled member's acceptance moved with its schedule");
  }
  // The small head served every sampled kind alone, the Thai member also
  // drafted over the full head, and batches of both kinds ran.
  std::array<std::uint64_t, 4> small_cycles{};
  for (std::size_t i = 0; i < members.size(); ++i) {
    const auto& stats = reference.sessions[i]->Statistics();
    small_cycles[i] = stats.small_head_cycles;
    Require(stats.drafted > stats.lookup, "a sampled member never drafted");
  }
  Require(small_cycles[0] > 0 && small_cycles[1] > 0 && small_cycles[3] > 0,
          "a sampled member never used the small head on two sessions");
  Require(reference.full_head_drafts[2] > 0,
          "the Thai member never drafted over the full head");
  Require(overlap_use.all_small > 0 && overlap_use.mixed > 0 &&
              reordered_use.mixed + reordered_use.all_small > 0,
          "overlapping schedules did not run small-head and mixed batches");

  // Restore each table into the other's used session and into a fresh one,
  // then decode the used pair as a batch and the fresh pair alone.
  const auto english_snapshot = reference.sessions[0]->SaveSnapshot(&error);
  const auto thai_snapshot = reference.sessions[2]->SaveSnapshot(&error);
  Require(english_snapshot && thai_snapshot, error);
  const std::array snapshots{english_snapshot.get(), thai_snapshot.get()};
  std::array<std::unique_ptr<qfn::Session>, 2> fresh{create(), create()};
  std::array<qfn::Session*, 2> used{reference.sessions[2].get(),
                                    reference.sessions[0].get()};
  std::vector<sampling::SamplerState> fresh_samplers, used_samplers;
  for (std::size_t k = 0; k < 2; ++k) {
    Require(fresh[k]->RestoreSnapshot(*snapshots[k], &error) &&
                used[k]->RestoreSnapshot(*snapshots[k], &error),
            error);
    const auto tokens = fresh[k]->Tokens();
    const std::vector<sampling::TokenId> history(tokens.begin(), tokens.end());
    fresh_samplers.emplace_back(members[k * 2].config, history);
    used_samplers.emplace_back(members[k * 2].config, history);
  }
  const auto restored_small = fresh[0]->Statistics().small_head_cycles;
  for (std::size_t c = 0; c < 4; ++c) {
    std::array<qfn::Session::DecodeResult, 2> expected, actual;
    std::vector<qfn::Session::DecodeRequest> requests;
    for (std::size_t k = 0; k < 2; ++k) {
      Require(fresh[k]->DecodeStep(kPairBudget, fresh_samplers[k], &expected[k],
                                   &error, false),
              error);
      requests.push_back(
          {used[k], kPairBudget, &used_samplers[k], &actual[k], false});
    }
    Require(qfn::Session::DecodeBatch(requests, &error), error);
    for (std::size_t k = 0; k < 2; ++k) {
      const auto& a = fresh[k]->Statistics();
      const auto& b = used[k]->Statistics();
      Require(
          expected[k].tokens == actual[k].tokens &&
              fresh_samplers[k].rng_state() == used_samplers[k].rng_state() &&
              a.drafted == b.drafted && a.accepted == b.accepted &&
              a.small_head_cycles == b.small_head_cycles,
          "restore into a used session differs from a fresh one");
      RequireExact(fresh[k]->Logits(), used[k]->Logits(),
                   "restore into a used session changed logits");
    }
  }
  Require(fresh[0]->Statistics().small_head_cycles > restored_small,
          "the restored English member left the small head");

  // Alone, plain greedy drafts through the small head on two sessions as on
  // one; beside a sampled peer it keeps the full head and makes the same
  // text; a jointly planned greedy pair uses the small head.
  const auto english = chat("Count from one to thirty in words.", false);
  std::array<std::unique_ptr<qfn::Session>, 3> greedy{create(), create(),
                                                      create()};
  std::vector<sampling::SamplerState> greedy_samplers;
  for (auto& session : greedy) {
    Require(session->Sync(english, &error), error);
    greedy_samplers.emplace_back(
        sampling::SamplingConfig{},
        std::vector<sampling::TokenId>(english.begin(), english.end()));
  }
  std::vector<std::int32_t> alone_tokens, mixed_tokens;
  for (std::size_t c = 0; c < 4; ++c) {
    qfn::Session::DecodeResult alone;
    Require(greedy[0]->DecodeStep(kPairBudget, greedy_samplers[0], &alone,
                                  &error, false),
            error);
    alone_tokens.insert(alone_tokens.end(), alone.tokens.begin(),
                        alone.tokens.end());
  }
  const auto& alone = greedy[0]->Statistics();
  Require(alone.drafted > alone.lookup && alone.small_head_cycles > 0,
          "plain greedy kept the full head alone on two sessions");
  auto sampled_peer = create();
  Require(sampled_peer->Sync(members[0].prompt, &error), error);
  sampling::SamplerState sampled_peer_sampler(
      members[0].config,
      std::vector<sampling::TokenId>(members[0].prompt.begin(),
                                     members[0].prompt.end()));
  while (mixed_tokens.size() < alone_tokens.size()) {
    std::array<qfn::Session::DecodeResult, 2> results;
    std::array<qfn::Session::DecodeRequest, 2> requests{{
        {greedy[2].get(), kPairBudget, &greedy_samplers[2], &results[0], false},
        {sampled_peer.get(), kPairBudget, &sampled_peer_sampler, &results[1],
         false},
    }};
    Require(qfn::Session::DecodeBatch(requests, &error), error);
    Require(!results[0].tokens.empty(), "mixed greedy step made no progress");
    mixed_tokens.insert(mixed_tokens.end(), results[0].tokens.begin(),
                        results[0].tokens.end());
  }
  const auto& mixed = greedy[2]->Statistics();
  Require(mixed.drafted > mixed.lookup && mixed.small_head_cycles == 0,
          "plain greedy reached the small head beside a sampled peer");
  Require(std::equal(alone_tokens.begin(), alone_tokens.end(),
                     mixed_tokens.begin()),
          "the small head changed greedy text");
  auto peer = create();
  Require(peer->Sync(english, &error), error);
  sampling::SamplerState peer_sampler(
      sampling::SamplingConfig{},
      std::vector<sampling::TokenId>(english.begin(), english.end()));
  for (std::size_t c = 0; c < 4; ++c) {
    std::array<qfn::Session::DecodeResult, 2> results;
    std::array<qfn::Session::DecodeRequest, 2> requests{{
        {greedy[1].get(), kPairBudget, &greedy_samplers[1], &results[0], false},
        {peer.get(), kPairBudget, &peer_sampler, &results[1], false},
    }};
    Require(qfn::Session::DecodeBatch(requests, &error), error);
  }
  Require(greedy[1]->Statistics().small_head_cycles > 0,
          "a jointly planned greedy pair left the small head");
  std::cout << "sampled draft head: two sessions small_head_cycles="
            << small_cycles[0] << "," << small_cycles[1] << ","
            << small_cycles[2] << "," << small_cycles[3]
            << " thai_full_head_drafts=" << reference.full_head_drafts[2]
            << " overlap all_small=" << overlap_use.all_small
            << " mixed=" << overlap_use.mixed
            << " reordered all_small=" << reordered_use.all_small
            << " mixed=" << reordered_use.mixed
            << " schedules_and_restores_exact=1 greedy_alone_small_head="
            << alone.small_head_cycles << " greedy_text_exact=1\n"
            << std::flush;
}

void CheckExecutionModes(const std::shared_ptr<qfn::Model>& model,
                         std::uint32_t prompt_tokens = 4096,
                         bool with_image = false) {
  using gufo::core::SessionMode;
  namespace vision = gufo::models::qwen::vision;
  std::string error;
  auto ar = model->CreateSession(SessionMode::kAutoregressive,
                                 prompt_tokens + 16, &error);
  auto mtp = model->CreateSession(SessionMode::kSpeculative, prompt_tokens + 16,
                                  &error);
  Require(ar && mtp, error);
  Require(ar->AllocatedBytes() < mtp->AllocatedBytes(),
          "AR allocated predictor state");
  const auto pattern = model->Tokenize(
      "Review this transaction log and identify the failed request.\n"
      "def retry(items):\n"
      "    return [item for item in items if item['status'] != 200]\n"
      "{\"request\":\"tools.read\",\"status\":503,\"retry_after\":2.5}\n"
      "The train travels 60 km in 45 minutes. Explain the calculation.\n"
      "Café, e\u0301, 日本語, العربية. Keep Unicode and literal <tags> "
      "intact.\n");
  Require(!pattern.empty(), "empty execution-mode fixture");
  std::vector<std::int32_t> prompt(prompt_tokens);
  for (std::size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = pattern[i % pattern.size()];
  // A model without a vision encoder (a text-only GGUF such as Flash-Next)
  // cannot take image input at all: only the image case is skipped, the
  // text execution modes below still run.
  if (with_image && model->VisionEncoder() == nullptr) {
    std::cout << "execution modes image case: model has no vision encoder, "
                 "text prompt only\n";
    with_image = false;
  }
  if (with_image) {
    Require(prompt_tokens >= 4, "image prefill requires four image tokens");
    auto image = std::make_shared<vision::Prompt>();
    const vision::ImageGrid grid{0, 2, 2};
    std::fill_n(prompt.begin(), 4, vision::kImageToken);
    image->tokens.assign(prompt.begin(), prompt.end());
    image->rope.images.push_back(grid);
    gufo::core::Image pixels;
    pixels.width = pixels.height = 64;
    pixels.pixels.resize(64 * 64 * 3);
    for (std::size_t i = 0; i < pixels.pixels.size(); ++i)
      pixels.pixels[i] = static_cast<std::uint8_t>((i * 37 + i / 64) % 256);
    image->images.push_back(
        {std::make_shared<const gufo::core::Image>(std::move(pixels)), grid});
    image->images.back().prefix_identity.fill(3);
    image->cache_identity.assign(32, 3);
    ar->ConfigureVision(image);
    mtp->ConfigureVision(image);
  }
  Require(ar->Sync(prompt, &error) && mtp->Sync(prompt, &error), error);
  RequireExact(ar->Logits(), mtp->Logits(),
               "execution mode changes target prefill logits");
  const auto ar_snapshot = ar->SaveSnapshot(&error);
  const auto mtp_snapshot = mtp->SaveSnapshot(&error);
  Require(ar_snapshot && mtp_snapshot &&
              ar_snapshot->SizeBytes() < mtp_snapshot->SizeBytes(),
          "AR snapshot includes predictor state");
  const auto eligible =
      ar->Logits().first(model->config().GenerationVocabSize());
  const auto anchor = static_cast<std::int32_t>(
      std::ranges::max_element(eligible) - eligible.begin());
  const std::array<qfn::Session::AdvanceRequest, 2> mixed{
      {{ar.get(), anchor}, {mtp.get(), anchor}}};
  Require(qfn::Session::EvaluateBatch(mixed, &error), error);
  RequireExact(ar->Logits(), mtp->Logits(),
               "mixed execution modes contaminate target logits");
  const sampling::SamplingConfig config{
      .temperature = 0.8F, .top_k = 20, .top_p = 0.95F, .seed = 73};
  sampling::SamplerState sampler(config);
  qfn::Session::DecodeResult step;
  Require(ar->DecodeStep(8, sampler, &step, &error, false), error);
  Require(step.tokens.size() == 1 && ar->Statistics().drafted == 0,
          "AR session with a resident sidecar executed speculative decoding");
  const std::vector<float> expected(ar->Logits().begin(), ar->Logits().end());
  for (bool serialized : {false, true}) {
    if (serialized) {
      std::vector<std::uint8_t> bytes(ar_snapshot->SizeBytes());
      Require(ar_snapshot->CopyTo(bytes), "serialize AR frontier");
      Require(ar->RestoreSnapshot(bytes, &error), error);
    } else {
      Require(ar->RestoreSnapshot(*ar_snapshot, &error), error);
    }
    Require(ar->Evaluate(anchor, &error), error);
    sampling::SamplerState replay(config);
    qfn::Session::DecodeResult resumed;
    Require(ar->DecodeStep(8, replay, &resumed, &error, false), error);
    Require(resumed.tokens == step.tokens &&
                replay.rng_state() == sampler.rng_state(),
            "AR frontier changed sampled replay");
    RequireExact(expected, ar->Logits(),
                 "AR frontier changed resumed target logits");
  }
  Require(!mtp->RestoreSnapshot(*ar_snapshot, &error) &&
              !ar->RestoreSnapshot(*mtp_snapshot, &error),
          "snapshots crossed execution modes");
  std::cout << "execution_tokens=" << prompt_tokens << " image=" << with_image
            << " execution_modes=independent AR_predictor_bytes=0 "
               "mixed_batch_exact=1 RAM_serialized_sampled_replay=1\n"
            << std::flush;
}

void CheckServingEos(const std::shared_ptr<qfn::Model>& model) {
  namespace server = gufo::server;
  using Backend = server::InferenceBackend;
  Backend backend;
  std::string error;
  server::TextSpeculativeConfig options;
  options.backend = server::TextSpeculativeBackend::kMtp;
  Require(backend.load(gufo::server::BindTextModel(model),
                       {.max_context = 128,
                        .session_count = 2,
                        .speculative_config = options},
                       &error),
          error);
  // Synthetic grammar pieces make the boundary deterministic: any ordinary
  // first token completes the empty JSON object; only stop tokens may follow.
  // Actual token IDs, EOS recognition, GPU execution and checkpoints stay real.
  auto constraint = std::make_shared<sampling::TokenConstraint>();
  constraint->grammar = sampling::JsonConstraint::Compile(
      gufo::json::parse(
          R"({"type":"object","properties":{},"additionalProperties":false})"),
      true);
  constraint->vocabulary = std::make_shared<sampling::ConstraintVocabulary>(
      model->config().GenerationVocabSize(), [&](std::uint32_t token) {
        return sampling::ConstraintVocabulary::Piece{
            .text = model->IsStopToken(token) ? "" : "{}",
            .stop = model->IsStopToken(token),
        };
      });
  sampling::SamplingConfig config;
  config.constraint = std::move(constraint);
  config.logprobs = 2;
  const std::array<std::string, 2> prompts{
      "EOS fixture one: continue red, blue,",
      "EOS fixture two: continue green, yellow,"};
  std::array<Backend::Result, 2> references;
  for (std::size_t row = 0; row < prompts.size(); ++row) {
    references[row] = backend.complete(prompts[row], 8, config);
    Require(references[row].logprobs.size() == 2 &&
                model->IsStopToken(
                    references[row].logprobs.back().entries.front().id),
            "constrained EOS must retain its raw token probability");
    Require(
        references[row].tokens.size() == 1 &&
            !model->IsStopToken(references[row].tokens.front()),
        "scalar MTP executed EOS or trailing work after the forced boundary");
    const auto replay = backend.complete(prompts[row], 8, config);
    // This backend has no disk cache. Its live frontier is past the prompt,
    // so the slot's held prompt end (taken after the first token, bounded by
    // held_capture_bytes) serves the unchanged replay: the whole prompt is
    // restored from host memory and nothing is prefilled again.
    Require(references[row].prefill_tokens > 0 &&
                replay.tokens == references[row].tokens &&
                replay.prompt_tokens == references[row].prompt_tokens &&
                replay.cached_prompt_tokens == replay.prompt_tokens &&
                replay.prefill_tokens == 0,
            "scalar EOS replay from the held prompt end changed tokens or "
            "prefill work");
  }
  std::array<std::future<Backend::Result>, 2> pending;
  std::latch ready(pending.size());
  for (std::size_t row = 0; row < pending.size(); ++row) {
    pending[row] = std::async(
        std::launch::async, [&backend, &ready, &prompts, &config, row] {
          ready.arrive_and_wait();
          return backend.complete(prompts[row], 8, config);
        });
  }
  std::size_t batched = 0;
  for (std::size_t row = 0; row < pending.size(); ++row) {
    const auto result = pending[row].get();
    Require(result.logprobs.size() == 2 &&
                model->IsStopToken(result.logprobs.back().entries.front().id),
            "batched EOS must retain token metadata");
    Require(result.tokens == references[row].tokens,
            "batched EOS accounting differs from scalar replay");
    batched += result.physical_execution_width > 1;
  }
  Require(batched > 0, "EOS fixture did not exercise batched MTP");
  // Completions explicitly ignoring EOS must retain their requested budget.
  const auto ignored_request =
      backend.start_complete(prompts.front(), 8, config, {}, false, true);
  const auto ignored = ignored_request->Wait({}, {});
  Require(
      ignored.tokens.size() == 8 &&
          std::all_of(ignored.tokens.begin() + 1, ignored.tokens.end(),
                      [&](auto token) { return model->IsStopToken(token); }),
      "MTP ignored the request's explicit ignore_eos policy");
  std::latch mixed_ready(pending.size());
  for (std::size_t row = 0; row < pending.size(); ++row) {
    pending[row] = std::async(
        std::launch::async, [&backend, &mixed_ready, &prompts, &config, row] {
          mixed_ready.arrive_and_wait();
          const auto request = backend.start_complete(prompts[row], 8, config,
                                                      {}, false, row == 1);
          return request->Wait({}, {});
        });
  }
  const auto stopped = pending[0].get();
  const auto continuing = pending[1].get();
  std::cout << "mixed_eos stopped_tokens=" << stopped.tokens.size()
            << " reference_equal=" << (stopped.tokens == references[0].tokens)
            << " continuing_tokens=" << continuing.tokens.size()
            << " continuing_tail_all_eos="
            << std::all_of(
                   continuing.tokens.begin() +
                       std::min<std::size_t>(1, continuing.tokens.size()),
                   continuing.tokens.end(),
                   [&](auto token) { return model->IsStopToken(token); })
            << " widths=" << stopped.physical_execution_width << ','
            << continuing.physical_execution_width << std::endl;

  Require(
      stopped.tokens == references[0].tokens && continuing.tokens.size() == 8 &&
          std::all_of(continuing.tokens.begin() + 1, continuing.tokens.end(),
                      [&](auto token) { return model->IsStopToken(token); }) &&
          (stopped.physical_execution_width > 1 ||
           continuing.physical_execution_width > 1),
      "mixed MTP batch did not respect each row's EOS policy");
  std::cout << "serving_eos scalar_and_batch_exact=1 checkpoint_replay=1 "
               "ignore_eos_budget=8 batched_requests="
            << batched << '\n'
            << std::flush;
}

void CheckServingSampling(const std::shared_ptr<qfn::Model>& model) {
  namespace server = gufo::server;
  using Backend = server::InferenceBackend;
  Backend ar, mtp;
  std::string error;
  Require(ar.load(gufo::server::BindTextModel(model),
                  {.max_context = 6145, .session_count = 2}, &error),
          error);
  server::TextSpeculativeConfig options;
  options.backend = server::TextSpeculativeBackend::kMtp;
  Require(mtp.load(gufo::server::BindTextModel(model),
                   {.max_context = 6145,
                    .session_count = 2,
                    .speculative_config = options},
                   &error),
          error);
  struct Reference {
    gufo::test::SamplingCase test;
    std::string prompt;
    Backend::Result ar, mtp;
  };
  std::vector<Reference> references;
  for (const auto& test : gufo::test::QwenSamplingCases()) {
    const std::string prompt = "Sampling " + std::string(test.name) +
                               ": Continue red, blue, blue, red,";
    auto ordinary = ar.complete(prompt, 8, test.config);
    auto speculative = mtp.complete(prompt, 8, test.config);
    // Exercise the serving handoff against the model session directly.
    // Replaying HTTP alone would not detect a consistently dropped residual.
    auto direct = model->CreateSession(
        model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                        : gufo::core::SessionMode::kAutoregressive,
        6145, &error);
    const auto encoded = model->Tokenize(prompt);
    Require(direct && direct->Sync(encoded, &error), error);
    const std::vector<sampling::TokenId> history(encoded.begin(),
                                                 encoded.end());
    sampling::SamplerState direct_sampler(test.config, history);
    std::vector<sampling::TokenId> direct_tokens;
    while (direct_tokens.size() < 8) {
      qfn::Session::DecodeResult step;
      Require(direct->DecodeStep(8 - direct_tokens.size(), direct_sampler,
                                 &step, &error),
              error);
      direct_tokens.insert(direct_tokens.end(), step.tokens.begin(),
                           step.tokens.end());
      if (step.stop)
        break;
      Require(!step.tokens.empty(),
              "direct serving reference made no progress");
    }
    const auto direct_stats = direct->Statistics();
    Require(direct_tokens == speculative.tokens &&
                direct_stats.drafted == speculative.draft_tokens &&
                direct_stats.accepted == speculative.draft_accepted_tokens,
            "serving lost sampling state: " + std::string(test.name));
    Require(!ordinary.tokens.empty() && ordinary.draft_tokens == 0 &&
                speculative.draft_tokens > 0,
            "sampling strategy did not exercise AR and MTP");
    Require(ordinary.physical_execution_width == 1 &&
                speculative.physical_execution_width == 1,
            "serial completion reported a batched execution");
    if (!test.config.uses_random_sampling()) {
      Require(ordinary.tokens == speculative.tokens,
              "serving greedy AR/MTP mismatch: " + std::string(test.name));
    }
    for (const bool use_mtp : {false, true}) {
      auto& backend = use_mtp ? mtp : ar;
      const auto& expected = use_mtp ? speculative : ordinary;
      const auto replay = backend.complete(prompt, 8, test.config);
      Require(
          replay.tokens == expected.tokens &&
              replay.draft_tokens == expected.draft_tokens &&
              replay.draft_accepted_tokens == expected.draft_accepted_tokens,
          "serving replay changed sampling or draft acceptance");
    }
    references.push_back(
        {test, prompt, std::move(ordinary), std::move(speculative)});
    std::cout << "serving sampling=" << test.name << " replay_exact=1\n"
              << std::flush;
  }
  // Every strategy also runs with shared projections in a concurrent pair.
  for (const bool use_mtp : {false, true}) {
    auto& backend = use_mtp ? mtp : ar;
    std::size_t batched_requests = 0, sampled_left = 0;
    for (std::size_t offset = 0; offset < references.size(); offset += 2) {
      std::array<std::future<Backend::Result>, 2> pending;
      std::latch ready(pending.size());
      for (std::size_t row = 0; row < pending.size(); ++row) {
        const auto* saved = &references[(offset + row) % references.size()];
        pending[row] =
            std::async(std::launch::async, [&backend, &ready, saved] {
              ready.arrive_and_wait();
              return backend.complete(saved->prompt, 8, saved->test.config);
            });
      }
      for (std::size_t row = 0; row < pending.size(); ++row) {
        const auto& saved = references[(offset + row) % references.size()];
        const auto& expected = use_mtp ? saved.mtp : saved.ar;
        const auto actual = pending[row].get();
        // A sampled MTP request whose acceptance moved with its peer may
        // take other draws (DraftStatsDiffer), and one batched in a pass
        // wider than kExactCohortRows rows (two chains of up to eight rows)
        // samples from logits that differ by rounding: only valid output is
        // checked.
        if (use_mtp && saved.test.config.uses_random_sampling() &&
            (actual.draft_tokens != expected.draft_tokens ||
             actual.draft_accepted_tokens != expected.draft_accepted_tokens ||
             (actual.physical_execution_width > 1 &&
              actual.tokens != expected.tokens))) {
          const auto vocab = model->config().GenerationVocabSize();
          Require(!actual.tokens.empty() &&
                      actual.draft_accepted_tokens <= actual.draft_tokens &&
                      std::ranges::all_of(actual.tokens,
                                          [&](auto token) {
                                            return static_cast<std::size_t>(
                                                       token) < vocab;
                                          }),
                  "interleaved sampled request produced invalid output");
          ++sampled_left;
        } else
          Require(actual.tokens == expected.tokens &&
                      (!saved.test.config.uses_random_sampling() ||
                       (actual.draft_tokens == expected.draft_tokens &&
                        actual.draft_accepted_tokens ==
                            expected.draft_accepted_tokens)),
                  "interleaving changed serving sampling or acceptance: " +
                      std::string(saved.test.name) + " mtp " +
                      std::to_string(use_mtp) + " sampled " +
                      std::to_string(saved.test.config.uses_random_sampling()) +
                      " tokens " +
                      std::to_string(actual.tokens == expected.tokens) +
                      " drafted " + std::to_string(actual.draft_tokens) + "/" +
                      std::to_string(expected.draft_tokens) + " accepted " +
                      std::to_string(actual.draft_accepted_tokens) + "/" +
                      std::to_string(expected.draft_accepted_tokens) +
                      " width " +
                      std::to_string(actual.physical_execution_width));
        if (actual.physical_execution_width > 1) {
          Require(actual.physical_execution_width == 2 &&
                      actual.execution_plan == "batched-w2",
                  "paired completion reported an incorrect execution plan");
          ++batched_requests;
        }
      }
    }
    Require(batched_requests > 0,
            "concurrent sampling checks did not report batched execution");
    // At least one sampled request keeps the exact comparison.
    Require(sampled_left == 0 ||
                sampled_left <
                    static_cast<std::size_t>(std::ranges::count_if(
                        references,
                        [](const auto& saved) {
                          return saved.test.config.uses_random_sampling();
                        })),
            "every interleaved sampled request left its reference");
    if (sampled_left != 0)
      std::cout << "serving interleaved sampled requests whose acceptance "
                   "moved with a peer: "
                << sampled_left << '\n';
    // Greedy/AR prefixes are budget-independent. Sampled MTP consumes
    // proposal/rejection draws, so each budget must replay its own result.
    for (const auto index : {std::size_t{0}, references.size() - 2}) {
      const auto& saved = references[index];
      for (const auto budget : {1U, 2U, 3U}) {
        const auto actual =
            backend.complete(saved.prompt, budget, saved.test.config);
        if (use_mtp && saved.test.config.uses_random_sampling()) {
          const auto replay =
              backend.complete(saved.prompt, budget, saved.test.config);
          Require(
              actual.tokens.size() <= budget &&
                  actual.tokens == replay.tokens &&
                  actual.draft_tokens == replay.draft_tokens &&
                  actual.draft_accepted_tokens == replay.draft_accepted_tokens,
              "sampled MTP budget or replay differs");
        } else {
          Require(actual.tokens.size() == std::min<std::size_t>(
                                              budget, saved.ar.tokens.size()) &&
                      std::equal(actual.tokens.begin(), actual.tokens.end(),
                                 saved.ar.tokens.begin()),
                  "output budget changed the AR/greedy prefix");
        }
      }
    }
    std::cout << "serving strategies=" << references.size()
              << " mtp=" << use_mtp << " batched_requests=" << batched_requests
              << " C2_and_budgets_exact=1\n"
              << std::flush;
  }
}

void CheckLogprobs(const std::shared_ptr<qfn::Model>& model) {
  std::string error;
  const auto prompt = model->Tokenize(
      "Continue this list: red blue green red blue green red blue green");
  const std::vector<sampling::TokenId> history(prompt.begin(), prompt.end());
  for (const bool mtp : {false, true}) {
    for (const auto [temperature, top_k] :
         {std::pair{0.F, 20}, std::pair{0.7F, 20}, std::pair{0.7F, 65}}) {
      // A top-k beyond the compact verification width exercises full-row MTP.
      if (!mtp && top_k == 65)
        continue;
      const auto mode = mtp ? gufo::core::SessionMode::kSpeculative
                            : gufo::core::SessionMode::kAutoregressive;
      auto observed = model->CreateSession(mode, 256, &error);
      auto plain = model->CreateSession(mode, 256, &error);
      auto reference = model->CreateSession(
          gufo::core::SessionMode::kAutoregressive, 256, &error);
      Require(observed && plain && reference, error);
      Require(observed->Sync(prompt, &error) && plain->Sync(prompt, &error) &&
                  reference->Sync(prompt, &error),
              error);
      sampling::SamplingConfig config;
      config.temperature = temperature;
      config.top_k = top_k;
      config.seed = 73;
      sampling::SamplerState a(config, history);
      config.logprobs = 5;
      sampling::SamplerState b(config, history);
      std::size_t generated = 0;
      while (generated < 32) {
        qfn::Session::DecodeResult expected, actual;
        const auto budget = std::min<std::size_t>(mtp ? 8 : 1, 32 - generated);
        Require(plain->DecodeStep(budget, a, &expected, &error, false) &&
                    observed->DecodeStep(budget, b, &actual, &error, false),
                error);
        Require(
            expected.tokens == actual.tokens && a.rng_state() == b.rng_state(),
            "logprobs changed selected tokens or RNG");
        Require(actual.logprobs.size() == actual.tokens.size(),
                "missing accepted-token probabilities");
        for (std::size_t i = 0; i < actual.tokens.size(); ++i) {
          const auto logits = reference->Logits();
          const double maximum =
              *std::max_element(logits.begin(), logits.end());
          double sum = 0;
          for (const float value : logits)
            sum += std::exp(double(value) - maximum);
          const auto check = [&](const sampling::TokenLogprob& entry) {
            Require(entry.token < model->config().GenerationVocabSize(),
                    "generated probabilities include a padded token");
            const double expected_lp =
                (double(logits[entry.token]) - maximum) - std::log(sum);
            Require(std::abs(entry.logprob - expected_lp) < 1e-5,
                    "reported probability disagrees with teacher-forced target "
                    "logits");
          };
          Require(actual.logprobs[i].selected.token ==
                      static_cast<sampling::TokenId>(actual.tokens[i]),
                  "probability token order differs");
          check(actual.logprobs[i].selected);
          for (const auto& entry : actual.logprobs[i].top)
            check(entry);
          Require(reference->Evaluate(actual.tokens[i], &error), error);
        }
        generated += actual.tokens.size();
      }
      const auto x = observed->Statistics(), y = plain->Statistics();
      Require(x.drafted == y.drafted && x.accepted == y.accepted,
              "observation changed speculative acceptance");
      if (mtp)
        Require(x.drafted > 0, "logprob fixture must execute drafts");
      if (top_k == 65)
        Require(x.accepted > 0, "full-row logprob fixture must accept drafts");
      std::cout << "logprobs mtp=" << mtp << " temperature=" << temperature
                << " top_k=" << top_k << " tokens=" << generated
                << " drafted=" << x.drafted << '\n';
    }
  }
}

int main(int argc, char** argv) {
  const bool draft_vocab_only =
      argc == 6 && std::string_view(argv[5]) == "--draft-vocab-only";
  const bool full_vocab_only =
      argc == 6 && std::string_view(argv[5]) == "--full-vocab-only";
  const bool logprobs_only =
      argc == 6 && std::string_view(argv[5]) == "--logprobs-only";
  const bool lookup_only =
      argc == 6 && std::string_view(argv[5]) == "--lookup-only";
  const bool execution_only =
      argc == 7 && std::string_view(argv[5]) == "--execution-only";
  std::uint32_t execution_tokens = 4096;
  const bool batch_only =
      argc == 6 && std::string_view(argv[5]) == "--batch-only";
  const bool prefill_only =
      argc == 6 && std::string_view(argv[5]) == "--prefill-only";
  const bool sampling_only =
      argc == 6 && std::string_view(argv[5]) == "--sampling-only";
  const bool cache_only =
      argc == 6 && std::string_view(argv[5]) == "--cache-only";
  const bool serving_sampling_only =
      argc == 6 && std::string_view(argv[5]) == "--serving-sampling-only";
  const bool eos_only = argc == 6 && std::string_view(argv[5]) == "--eos-only";
  const bool graph_only =
      argc == 6 && std::string_view(argv[5]) == "--graph-only";
  const bool pool_only =
      argc == 6 && std::string_view(argv[5]) == "--pool-only";
  if ((argc != 5 && !batch_only && !prefill_only && !sampling_only &&
       !cache_only && !eos_only && !serving_sampling_only && !execution_only &&
       !lookup_only && !draft_vocab_only && !logprobs_only && !pool_only &&
       !graph_only && !full_vocab_only) ||
      std::string_view(argv[1]) != "--model" ||
      std::string_view(argv[3]) != "--mtp-model") {
    std::cerr << "Usage: session_test --model FIRST.gguf --mtp-model MTP.gguf "
                 "[--batch-only | --prefill-only | --sampling-only | "
                 "--cache-only | --eos-only | --serving-sampling-only | "
                 "--lookup-only | --draft-vocab-only | --full-vocab-only | "
                 "--logprobs-only | "
                 "--pool-only | --graph-only | --execution-only TOKENS]\n";
    return 77;
  }
  if (execution_only) {
    const std::string_view value(argv[6]);
    const auto [end, ec] = std::from_chars(
        value.data(), value.data() + value.size(), execution_tokens);
    if (ec != std::errc{} || end != value.data() + value.size() ||
        execution_tokens == 0 || execution_tokens > 262128) {
      std::cerr << "--execution-only requires 1..262128 prompt tokens\n";
      return 2;
    }
  }
  try {
    std::string error;
    const qfn::ModelOptions initial_options{
        .max_context = execution_only ? execution_tokens + 16 : 6145,
        .mtp_model_path = argv[4],
        .mtp_vocab = full_vocab_only ? qfn::MtpVocabMode::kFull
                                     : qfn::MtpVocabMode::kAdaptive,
        .max_draft_tokens = 7,
        .decode_concurrency = (draft_vocab_only || full_vocab_only) ? 1U : 8U};
    const auto initial_load = [&] {
      auto loaded = qfn::Model::Load(argv[2], initial_options, &error);
      Require(loaded != nullptr, error);
      return loaded;
    };
    auto model = initial_load();
    if (full_vocab_only) {
      CheckFullMtpVocab(model);
      CheckGreedyMtpTiles(model);
      CheckFullDraftRelease(model, initial_load);
      return 0;
    }
    const auto load = [&](std::uint32_t decode_concurrency) {
      model.reset();
      model = qfn::Model::Load(argv[2],
                               {.max_context = 6145,
                                .mtp_model_path = argv[4],
                                .max_draft_tokens = 7,
                                .decode_concurrency = decode_concurrency},
                               &error);
      Require(model != nullptr, error);
    };
    const auto check_graphs = [&] {
      CheckSnapshotDuringDecode(model, false);
      CheckSnapshotDuringDecode(model, true);
      CheckSnapshotDuringDecode(model, true, true);
      CheckChainedReaders(model);
    };
    if (graph_only) {
      check_graphs();
      load(1);
      check_graphs();
      return 0;
    }
    if (logprobs_only) {
      CheckLogprobs(model);
      CheckServingEos(model);
      return 0;
    }
    if (draft_vocab_only) {
      CheckDraftVocabLifecycle(model);
      model.reset();
      model = qfn::Model::Load(argv[2],
                               {.max_context = 6145,
                                .mtp_model_path = argv[4],
                                .max_draft_tokens = 7,
                                .decode_concurrency = 2},
                               &error);
      Require(model != nullptr, error);
      CheckSampledDraftHead(model);
      model.reset();
      CheckWarmUpRelease([&] {
        auto fresh = qfn::Model::Load(argv[2],
                                      {.max_context = 6145,
                                       .mtp_model_path = argv[4],
                                       .max_draft_tokens = 7,
                                       .decode_concurrency = 1},
                                      &error);
        Require(fresh != nullptr, error);
        return fresh;
      });
      return 0;
    }
    if (lookup_only) {
      CheckLookupBatch(model);
      return 0;
    }
    if (pool_only) {
      CheckPoolExhaustionInMtpCohort(model);
      return 0;
    }
    if (execution_only) {
      CheckExecutionModes(model, execution_tokens);
      return 0;
    }
    if (serving_sampling_only) {
      CheckServingSampling(model);
      return 0;
    }
    if (eos_only) {
      CheckServingEos(model);
      return 0;
    }
    if (cache_only) {
      CheckMtpCacheReplay(model);
      CheckDraftPolicySnapshots(model);
      return 0;
    }
    // First on the freshly loaded model: its cold run is the first use.
    CheckWarmUp(model);
    CheckSnapshotDuringDecode(model, false);
    CheckSnapshotDuringDecode(model, true);
    CheckSnapshotDuringDecode(model, true, true);
    CheckExecutionModes(model);
    if (sampling_only) {
      CheckServingEos(model);
      CheckServingSampling(model);
      return 0;
    }
    if (!batch_only) {
      CheckExecutionModes(model, 2048, true);
      CheckPrefillChunks(model);
      // A lone session takes wide passes that hold the whole 6,145-token
      // context, so the continuation must run on narrow passes to span
      // several capacity-limited steps.
      model.reset();
      model = qfn::Model::Load(argv[2],
                               {.max_context = 6145,
                                .mtp_model_path = argv[4],
                                .max_draft_tokens = 7,
                                .decode_concurrency = 8U,
                                .wide_pass_rows = 0},
                               &error);
      Require(model != nullptr, error);
      CheckUnalignedContinuationPasses(model);
      model.reset();
      model = qfn::Model::Load(argv[2],
                               {.max_context = 6145,
                                .mtp_model_path = argv[4],
                                .max_draft_tokens = 7,
                                .decode_concurrency = 8U},
                               &error);
      Require(model != nullptr, error);
      CheckPrefetchHints(model);
    }
    if (prefill_only)
      return 0;
    if (!batch_only) {
      CheckMtpCacheReplay(model);
      CheckDraftPolicySnapshots(model);
    }
    CheckFailureRecovery(model);
    CheckChainedReaders(model);
    CheckCancelledFusedMixer(model);
    CheckRollbackReuse(model);
    CheckImageSnapshotAttachment(model);
    CheckBatchFailureIsolation(model);
    CheckPoolExhaustionInMtpCohort(model);
    CheckBatchedSessions(model);
    CheckLookupBatch(model);
    // The checks above batch up to eight sessions; the draft-vocabulary
    // lifecycle needs one (see CheckDraftVocabLifecycle) and the sampled
    // draft-head check two.
    load(1);
    check_graphs();
    CheckDraftVocabLifecycle(model);
    load(2);
    CheckSampledDraftHead(model);
    if (batch_only)
      return 0;
    load(8);
    CheckServingEos(model);
    const auto pattern = model->Tokenize(
        "The quick brown fox jumps over the lazy dog. "
        "Strix Halo executes this deterministic benchmark sequence. ");
    Require(!pattern.empty(), "empty prompt pattern");
    std::vector<std::int32_t> prompt(4096);
    for (std::size_t i = 0; i < prompt.size(); ++i)
      prompt[i] = pattern[i % pattern.size()];
    const std::array<sampling::SamplingConfig, 4> configs{{
        {.seed = 1},
        {.temperature = 0.7F, .seed = 1},
        {.temperature = 1.0F, .top_p = 0.95F, .seed = 73},
        {.temperature = 0.8F,
         .top_k = 40,
         .top_p = 0.9F,
         .min_p = 0.01F,
         .min_keep = 2,
         .seed = 1,
         .repeat_penalty = 1.1F,
         .repeat_last_n = 16,
         .frequency_penalty = 0.2F,
         .presence_penalty = 0.1F},
    }};
    struct Replay {
      unsigned depth;
      std::size_t config;
      std::vector<float> prefill_logits;
      std::vector<float> final_logits;
      std::vector<std::int32_t> tokens;
      std::uint64_t rng;
    };
    std::vector<Replay> replays;
    for (const auto depth : {16U, 4096U}) {
      const auto prefix = std::span(prompt).first(depth);
      const std::vector<sampling::TokenId> history(prefix.begin(),
                                                   prefix.end());
      for (std::size_t c = 0; c < configs.size(); ++c) {
        const bool sampled = configs[c].uses_random_sampling();
        auto ar = model->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                       6145, &error);
        auto mtp = model->CreateSession(
            model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                            : gufo::core::SessionMode::kAutoregressive,
            6145, &error);
        Require(ar && mtp, error);
        Require(ar->Sync(prefix, &error), error);
        // Prefill the other session before decoding either: retained target
        // hidden rows must remain private to their session.
        Require(mtp->Sync(prefix, &error), error);
        RequireExact(ar->Logits(), mtp->Logits(),
                     "interleaving changed prefill logits");
        Replay saved{depth, c,  {ar->Logits().begin(), ar->Logits().end()},
                     {},    {}, 0};
        sampling::SamplerState a(configs[c], history), b(configs[c], history);
        std::vector<std::int32_t> reference, candidate;
        std::vector<std::size_t> interleaved_widths;
        const std::size_t token_count = c <= 1 ? 32 : 8;
        while (candidate.size() < token_count) {
          qfn::Session::DecodeResult decoded;
          Require(mtp->DecodeStep(token_count - candidate.size(), b, &decoded,
                                  &error, false),
                  error);
          Require(!decoded.tokens.empty(), "empty MTP step");
          interleaved_widths.push_back(decoded.tokens.size());
          candidate.insert(candidate.end(), decoded.tokens.begin(),
                           decoded.tokens.end());
          while (reference.size() < candidate.size()) {
            if (sampled) {
              // Independent target replay checks every committed token's
              // recurrent/cache state, including residual corrections.
              const auto token = candidate[reference.size()];
              Require(ar->Evaluate(token, &error), error);
              reference.push_back(token);
              a.Accept(static_cast<sampling::TokenId>(token));
              continue;
            }
            qfn::Session::DecodeResult single;
            Require(ar->DecodeStep(1, a, &single, &error, false), error);
            reference.insert(reference.end(), single.tokens.begin(),
                             single.tokens.end());
          }
          double squared = 0.0;
          float max_diff = 0.0F;
          for (std::size_t i = 0; i < ar->Logits().size(); ++i) {
            Require(std::isfinite(ar->Logits()[i]) &&
                        std::isfinite(mtp->Logits()[i]),
                    "non-finite logits");
            const float d = ar->Logits()[i] - mtp->Logits()[i];
            squared += static_cast<double>(d) * d;
            max_diff = std::max(max_diff, std::abs(d));
          }
          std::cout << "frontier depth=" << depth << " config=" << c
                    << " tokens=" << candidate.size()
                    << " width=" << decoded.tokens.size()
                    << " max_diff=" << max_diff
                    << " rmse=" << std::sqrt(squared / ar->Logits().size())
                    << " ar_rng=" << a.rng_state()
                    << " mtp_rng=" << b.rng_state() << '\n';
          if (reference != candidate) {
            std::cout << "AR:";
            for (auto t : reference)
              std::cout << ' ' << t;
            std::cout << "\nMTP:";
            for (auto t : candidate)
              std::cout << ' ' << t;
            std::cout << '\n';
          }
          std::cout << std::flush;
          Require(reference == candidate,
                  "AR/MTP token mismatch at depth " + std::to_string(depth) +
                      " config " + std::to_string(c) + " token " +
                      std::to_string(reference.size()));
          Require(max_diff == 0.0F, "AR/MTP frontier logits differ");
          if (!sampled) {
            Require(a.rng_state() == b.rng_state(),
                    "greedy AR/MTP RNG mismatch");
          }
          Require(ar->Position() == mtp->Position(),
                  "AR/MTP position mismatch");
        }
        saved.final_logits.assign(ar->Logits().begin(), ar->Logits().end());
        saved.tokens = reference;
        saved.rng = b.rng_state();
        // Greedy and seeded sampling exercise fresh-load determinism; the
        // remaining configurations cover filters and penalties above.
        if (c <= 1)
          replays.push_back(std::move(saved));
        const auto stats = mtp->Statistics();
        Require(mtp->Sync(prefix, &error), error);
        Require(mtp->Position() == depth, "prefix reset failed");
        sampling::SamplerState replay_sampler(configs[c], history);
        std::vector<std::int32_t> replay;
        std::vector<std::size_t> isolated_widths;
        while (replay.size() < token_count) {
          qfn::Session::DecodeResult decoded;
          Require(mtp->DecodeStep(token_count - replay.size(), replay_sampler,
                                  &decoded, &error, false),
                  error);
          Require(!decoded.tokens.empty(), "empty replay step");
          isolated_widths.push_back(decoded.tokens.size());
          replay.insert(replay.end(), decoded.tokens.begin(),
                        decoded.tokens.end());
        }
        const auto after = mtp->Statistics();
        Require(replay == candidate && isolated_widths == interleaved_widths &&
                    after.drafted - stats.drafted == stats.drafted &&
                    after.accepted - stats.accepted == stats.accepted,
                "interleaving changed MTP proposals or acceptance");
        std::cout << "depth=" << depth << " config=" << c
                  << " tokens=" << token_count
                  << " exact=1 drafted=" << stats.drafted
                  << " accepted=" << stats.accepted << '\n'
                  << std::flush;
      }
    }
    // Recreate device weights, executor and plans. Reverse request order so
    // a previous shape cannot silently determine this request's arithmetic.
    model.reset();
    model = qfn::Model::Load(argv[2],
                             {.max_context = 6145,
                              .mtp_model_path = argv[4],
                              .max_draft_tokens = 7,
                              .decode_concurrency = 8},
                             &error);
    Require(model != nullptr, error);
    std::reverse(replays.begin(), replays.end());
    for (const auto& saved : replays) {
      const auto prefix = std::span(prompt).first(saved.depth);
      const std::vector<sampling::TokenId> history(prefix.begin(),
                                                   prefix.end());
      for (const bool speculative : {false, true}) {
        const bool sampled = configs[saved.config].uses_random_sampling();
        auto session = model->CreateSession(
            model->HasMtp() ? gufo::core::SessionMode::kSpeculative
                            : gufo::core::SessionMode::kAutoregressive,
            6145, &error);
        Require(session && session->Sync(prefix, &error), error);
        RequireExact(saved.prefill_logits, session->Logits(),
                     "fresh load changed prefill logits");
        sampling::SamplerState sampler(configs[saved.config], history);
        std::vector<std::int32_t> tokens;
        constexpr std::array<std::size_t, 4> budgets{2, 8, 1, 4};
        std::size_t step = 0;
        while (tokens.size() < saved.tokens.size()) {
          if (sampled && !speculative) {
            const auto token = saved.tokens[tokens.size()];
            Require(session->Evaluate(token, &error), error);
            tokens.push_back(token);
            continue;
          }
          const auto budget = sampled ? saved.tokens.size() - tokens.size()
                              : speculative ? budgets[step++ % budgets.size()]
                                            : 1;
          qfn::Session::DecodeResult decoded;
          Require(session->DecodeStep(
                      std::min(budget, saved.tokens.size() - tokens.size()),
                      sampler, &decoded, &error, false),
                  error);
          Require(!decoded.tokens.empty(), "empty fresh-load replay step");
          tokens.insert(tokens.end(), decoded.tokens.begin(),
                        decoded.tokens.end());
        }
        Require(tokens == saved.tokens,
                "fresh load or draft width changed tokens");
        RequireExact(saved.final_logits, session->Logits(),
                     "fresh load or draft width changed final logits");
        if (!sampled || speculative) {
          Require(sampler.rng_state() == saved.rng,
                  "fresh load or draft width changed RNG");
        }
        std::cout << "fresh_load depth=" << saved.depth
                  << " config=" << saved.config << " mtp=" << speculative
                  << " tokens=" << tokens.size() << " bitwise_exact=1\n"
                  << std::flush;
      }
    }
    CheckServingSampling(model);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
