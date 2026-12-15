#include "src/families/qwen/draft_artifact.hpp"
// DFlash-2 on the Qwen4 (qwen4exp) target, on the GPU:
//   0. the target's taps (tap layer L's output as layer L + 1's block
//      input, the HC-mixed row its mixer reads) against the scalar F32
//      reference model, for a prompt pass and a one-row pass;
//   1. the shared drafter's block forward against the scalar F32 reference
//      (dflash_reference.hpp) on the real drafter, with and without a
//      history gap;
//   2. greedy DFlash decoding equal to greedy AR decoding (a prefilled
//      continuation and a restored snapshot included);
//   3. a mixed batch (DFlash greedy and sampled, AR greedy) whose greedy rows
//      equal their AR decodes while every cohort fits kDecodeRows rows (a
//      wider pass takes the matrix routes, KNOWHOW 2026-12-10: a narrow
//      DFlash + AR cohort is compared exactly), and decode valid tokens;
//   4. a speculative continuation slot plans and takes an in-pass prefill
//      checkpoint (a DFlash-2 slot has no draft frontier);
//   5. with --lora ADAPTER (an output-head LoRA): the drafter's block logits
//      take the session's head delta (F32 CPU reference), and greedy DFlash
//      with the adapter equals greedy AR with it.
// Usage: qwen4exp_dflash_test --model TARGET.gguf --dflash-model DRAFTER
//        [--lora ADAPTER]
// (DRAFTER: the Q8_0 GGUF, or the Hugging Face directory / model.safetensors;
// ADAPTER: a llama.cpp GGUF LoRA or a PEFT directory).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/adapt/lora_reference.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/sampling.hpp"
#include "src/families/qwen/dflash/executor.hpp"
#include "src/models/qwen4exp/continuation_adapter.hpp"
#include "src/models/qwen4exp/engine.hpp"
#include "src/models/qwen4exp/native_metadata.hpp"
#include "src/models/qwen4exp/ngram.hpp"
#include "src/models/qwen4exp/reference.hpp"
#include "src/models/qwen4exp/runtime/executor.hpp"
#include "tests/models/qwen4exp/dflash_reference.hpp"

namespace qfn = gufo::models::qwen4exp;

namespace gufo::models::qwen4exp::rocm {
struct ExecutorTestAccess {
  static std::shared_ptr<const hip::QwenDFlashGpuModel> DFlash(
      const Model& model) {
    return model.dflash_;
  }
  static const hip::QwenDFlashGpuExecutor* Drafter(
      const qwen4exp::Session& session) {
    return session.dflash_.get();
  }
  static hip::QwenDFlashGpuExecutor* MutableDrafter(
      qwen4exp::Session& session) {
    return session.dflash_.get();
  }
  static const Executor& Target(const Model& model) { return *model.executor_; }
};
}  // namespace gufo::models::qwen4exp::rocm

namespace {

using Access = qfn::rocm::ExecutorTestAccess;
int failures = 0;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

/// Relative L2 error and cosine of `actual` against `expected`.
struct Agreement {
  double relative{0};
  double cosine{0};
};

Agreement Compare(std::span<const float> expected,
                  std::span<const float> actual) {
  double dot = 0, ee = 0, aa = 0, diff = 0;
  for (std::size_t i = 0; i < expected.size() && i < actual.size(); ++i) {
    dot += static_cast<double>(expected[i]) * actual[i];
    ee += static_cast<double>(expected[i]) * expected[i];
    aa += static_cast<double>(actual[i]) * actual[i];
    const double d = static_cast<double>(expected[i]) - actual[i];
    diff += d * d;
  }
  if (expected.size() != actual.size())
    return {INFINITY, 0};
  return {std::sqrt(diff / std::max(ee, 1e-30)),
          dot / std::sqrt(std::max(ee * aa, 1e-30))};
}

std::vector<float> Features(std::size_t rows, std::size_t width,
                            std::size_t salt) {
  std::vector<float> f(rows * width);
  for (std::size_t i = 0; i < f.size(); ++i)
    f[i] = std::sin(static_cast<float>(i * 7 + salt * 131 + 3)) * 2.0F;
  return f;
}

/// Test 0. The taps a speculative session's passes capture equal, for each
/// tap layer L, layer L + 1's block input in the scalar F32 reference: a
/// prompt pass of several rows, then a one-row pass. The cosine against
/// layer L's own block input is printed beside it to show the check tells
/// layers apart.
void TestTaps(qfn::Model& model, const std::string& path,
              std::span<const std::int32_t> prompt) {
  std::string error;
  auto reader = qfn::OpenArtifactMetadata(path, &error);
  Expect(reader != nullptr, "reference metadata: " + error);
  if (!reader)
    return;
  auto weights = qfn::ModelWeights::Bind(*reader, &error);
  Expect(weights.has_value(), "reference weights: " + error);
  if (!weights)
    return;
  const auto& c = weights->config;
  std::unique_ptr<qfn::NgramTable> ngram;
  if (c.ple_layer >= 0) {
    ngram = qfn::NgramTable::ForModel(path, *reader, *weights, {}, &error);
    Expect(ngram != nullptr, "reference n-gram table: " + error);
    if (!ngram)
      return;
  }
  const auto drafter = Access::DFlash(model);
  if (!drafter)
    return;
  const auto& layers = drafter->GetDFlashConfig().target_layer_ids;
  const std::size_t hidden = c.hidden_size;
  const std::size_t width = layers.size() * hidden;

  // Reference rows: the block input of every layer at every position.
  qfn::ReferenceModel ref(*weights, ngram.get(),
                          static_cast<std::uint32_t>(prompt.size()));
  std::vector<std::vector<float>> blocks(prompt.size());
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    blocks[i].resize(std::size_t{c.num_layers} * hidden);
    std::string ref_error;
    Expect(ref.Step(prompt[i], {}, {}, &ref_error, {}, blocks[i]),
           "reference step: " + ref_error);
  }

  auto session =
      model.CreateSession(gufo::core::SessionMode::kSpeculative, 4096, &error);
  Expect(session != nullptr, "tap session: " + error);
  if (!session)
    return;
  const auto& exec = Access::Target(model);
  const auto check = [&](std::size_t first_position, std::size_t rows,
                         std::string_view label) {
    Expect(exec.DFlashTapRows() >= rows, std::string(label) + ": taps kept");
    if (exec.DFlashTapRows() < rows)
      return;
    std::vector<float> taps(rows * width);
    const auto skip = exec.DFlashTapRows() - rows;
    Expect(hipMemcpy(taps.data(), exec.DFlashTaps() + skip * width,
                     taps.size() * sizeof(float),
                     hipMemcpyDeviceToHost) == hipSuccess,
           "tap download");
    double worst = 1.0, neighbour = -1.0;
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t slot = 0; slot < layers.size(); ++slot) {
        const auto expected = std::span<const float>(
            blocks[first_position + r].data() + (layers[slot] + 1) * hidden,
            hidden);
        const auto actual = std::span<const float>(
            taps.data() + r * width + slot * hidden, hidden);
        const auto a = Compare(expected, actual);
        worst = std::min(worst, a.cosine);
        neighbour = std::max(
            neighbour,
            Compare(std::span<const float>(blocks[first_position + r].data() +
                                               layers[slot] * hidden,
                                           hidden),
                    actual)
                .cosine);
        Expect(a.cosine > 0.99 && a.relative < 0.15,
               std::string(label) + ": tap row " + std::to_string(r) +
                   " layer " + std::to_string(layers[slot]) +
                   " equals the reference input of the next block (cos " +
                   std::to_string(a.cosine) + ")");
      }
    std::cout << "  " << label << ": " << rows
              << " rows, worst tap cos vs reference block input " << worst
              << " (best vs the tap layer's own " << neighbour << ")\n";
  };
  const auto head = prompt.first(prompt.size() - 1);
  Expect(session->Sync(head, &error), "tap prompt sync: " + error);
  check(0, head.size(), "prompt pass");
  Expect(session->Sync(prompt, &error), "tap one-row sync: " + error);
  check(head.size(), 1, "one-row pass");
}

/// Test 1. A real drafter block against the scalar reference: the GPU's own
/// embedding rows feed the reference (the lookup belongs to the target), and
/// the GPU's logits feed the reference selector.
void TestDraftForward(const qfn::Model& model, const std::string& path) {
  const auto drafter_model = Access::DFlash(model);
  Expect(drafter_model != nullptr, "the model holds the DFlash-2 drafter");
  if (!drafter_model)
    return;
  std::string error;
  std::unique_ptr<gufo::core::GgufReader> reader;
  std::optional<gufo::speculative::QwenDFlashWeights> host;
  if (gufo::speculative::IsSafetensorsDraft(path)) {
    host =
        gufo::speculative::QwenDFlashWeights::LoadFromSafetensors(path, &error);
  } else {
    reader = gufo::core::GgufReader::OpenFile(path, &error);
    if (reader)
      host =
          gufo::speculative::QwenDFlashWeights::LoadFromGguf(*reader, &error);
  }
  Expect(host.has_value(), "host drafter weights load: " + error);
  if (!host)
    return;
  const auto& cfg = drafter_model->GetConfig();
  const auto& dcfg = drafter_model->GetDFlashConfig();
  Expect(dcfg.causal && dcfg.block_size == 8 && cfg.hidden_size == 2048 &&
             dcfg.target_layer_ids ==
                 std::vector<std::uint32_t>{19, 23, 27, 31, 35},
         "the Qwen4 drafter topology (causal, block 8, taps 19..35)");
  auto executor =
      gufo::hip::QwenDFlashGpuExecutor::Create(drafter_model, 4096, &error);
  Expect(executor != nullptr, "drafter executor: " + error);
  if (!executor)
    return;
  gufo::test::dflash::Drafter reference(*host, 4096);
  const std::size_t width = executor->GetTargetFeaturesSize();
  const std::size_t vocab = cfg.vocab_size;
  const auto check_block = [&](std::uint32_t position, std::int32_t anchor,
                               std::string_view label) {
    std::map<std::string, std::vector<float>, std::less<>> trace;
    const auto tokens = executor->ForwardBlock(
        anchor, position, dcfg.block_size - 1, 0.0F, {}, nullptr, nullptr,
        nullptr, [&](std::string_view name, std::span<const float> v) {
          trace[std::string(name)].assign(v.begin(), v.end());
        });
    const auto out = reference.Block(trace["embedding"], position);
    const auto hidden = Compare(out.normalized, trace["normalized"]);
    const auto selector =
        Compare(out.selector_hidden, trace["selector_hidden"]);
    std::cout << "  " << label << ": normalized rel=" << hidden.relative
              << " cos=" << hidden.cosine
              << ", selector rel=" << selector.relative
              << " cos=" << selector.cosine << '\n';
    Expect(hidden.relative < 3e-2 && hidden.cosine > 0.9995,
           std::string(label) + ": block hidden matches the F32 reference");
    Expect(selector.relative < 5e-2 && selector.cosine > 0.999,
           std::string(label) + ": selector projection matches");
    // The selector chain on the GPU's logits and projection. A different
    // choice is accepted only where both scores tie, after which the chains
    // diverge and the comparison ends.
    const auto expected = reference.GreedySelect(
        trace["logits"], trace["selector_hidden"],
        static_cast<std::uint32_t>(anchor), vocab, cfg.GenerationVocabSize());
    Expect(tokens.size() == expected.size(),
           std::string(label) + ": one proposal per draft row");
    for (std::size_t i = 0; i < tokens.size() && i < expected.size(); ++i) {
      if (static_cast<std::uint32_t>(tokens[i]) != expected[i]) {
        std::cout << "  " << label << ": row " << i << " GPU " << tokens[i]
                  << " reference " << expected[i] << '\n';
        Expect(i > 0, std::string(label) +
                          ": the first proposal equals the reference");
        break;
      }
    }
  };
  // Contiguous history, then a gap: rows before the gap leave attention.
  const auto first = Features(37, width, 1);
  Expect(executor->InjectTargetContext(first, 0, 37), "inject 0..36");
  reference.Inject(first, 0, 37);
  check_block(37, 1000, "contiguous");
  const auto later = Features(8, width, 2);
  // A gap enters through the device path (InjectTargetContextDevice), as a
  // target pass after skipped rows does; the host path requires contiguity.
  float* device_later = nullptr;
  Expect(hipMalloc(&device_later, later.size() * sizeof(float)) == hipSuccess &&
             hipMemcpy(device_later, later.data(), later.size() * sizeof(float),
                       hipMemcpyHostToDevice) == hipSuccess,
         "upload 50..57");
  Expect(!executor->InjectTargetContext(later, 50, 8),
         "the host path refuses a gap");
  Expect(executor->InjectTargetContextDevice(device_later, 50, 8),
         "inject 50..57");
  Expect(hipDeviceSynchronize() == hipSuccess, "inject 50..57 completes");
  (void)hipFree(device_later);
  Expect(executor->GetHistoryFloor() == 50,
         "the drafter floor follows the gap");
  reference.Inject(later, 50, 8);
  Expect(reference.Floor() == 50, "the reference floor follows the gap");
  check_block(58, 2024, "after a gap");
}

std::vector<std::int32_t> Decode(qfn::Session& session, std::size_t count,
                                 gufo::sampling::SamplerState& sampler) {
  std::vector<std::int32_t> out;
  std::string error;
  while (out.size() < count) {
    qfn::Session::DecodeResult result;
    if (!session.DecodeStep(count - out.size(), sampler, &result, &error)) {
      Expect(false, "decode: " + error);
      break;
    }
    out.insert(out.end(), result.tokens.begin(), result.tokens.end());
    if (result.stop)
      break;
  }
  return out;
}

std::vector<std::int32_t> GreedyAr(qfn::Model& model,
                                   std::span<const std::int32_t> prompt,
                                   std::size_t count) {
  std::string error;
  auto session = model.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                     4096, &error);
  Expect(session && session->Sync(prompt, &error), "AR sync: " + error);
  if (!session)
    return {};
  gufo::sampling::SamplerState greedy;
  return Decode(*session, count, greedy);
}

/// Test 2.
void TestGreedyEquality(qfn::Model& model,
                        std::span<const std::int32_t> prompt) {
  constexpr std::size_t kTokens = 192;
  const auto ar = GreedyAr(model, prompt, kTokens);
  std::string error;
  auto spec =
      model.CreateSession(gufo::core::SessionMode::kSpeculative, 4096, &error);
  Expect(spec && Access::Drafter(*spec) != nullptr,
         "speculative sessions draft with DFlash-2: " + error);
  if (!spec)
    return;
  Expect(spec->Sync(prompt, &error), "speculative sync: " + error);
  gufo::sampling::SamplerState greedy;
  const auto first = Decode(*spec, kTokens / 2, greedy);
  // A snapshot carries no drafter cache: the restored session drafts again
  // once a pass has re-seeded it.
  auto snapshot =
      spec->SaveSnapshot(&error, qfn::Session::SnapshotMode::kMaterialized);
  Expect(snapshot != nullptr, "snapshot: " + error);
  const auto second = Decode(*spec, kTokens - first.size(), greedy);
  std::vector<std::int32_t> dflash = first;
  dflash.insert(dflash.end(), second.begin(), second.end());
  const auto& stats = spec->Statistics();
  std::cout << "  greedy: " << dflash.size()
            << " tokens, cycles=" << stats.cycles
            << " drafted=" << stats.drafted << " accepted=" << stats.accepted
            << '\n';
  Expect(dflash == ar, "greedy DFlash equals greedy AR");
  Expect(stats.cycles > 0 && stats.drafted > 0 && stats.accepted > 0,
         "DFlash proposes and the target accepts");

  if (snapshot) {
    auto restored = model.CreateSession(gufo::core::SessionMode::kSpeculative,
                                        4096, &error);
    Expect(restored && restored->RestoreSnapshot(*snapshot, &error),
           "restore: " + error);
    if (restored) {
      gufo::sampling::SamplerState again;
      const auto resumed = Decode(*restored, second.size(), again);
      Expect(resumed == second, "a restored session continues greedily");
      Expect(restored->Statistics().accepted > 0,
             "a restored session drafts again");
    }
  }
  // A prompt that already holds part of the reply prefills in one Sync; the
  // continuation matches AR from the same prefilled prompt. (Prefill and
  // decode passes round differently, so the reference must prefill too.)
  std::vector<std::int32_t> extended(prompt.begin(), prompt.end());
  extended.insert(extended.end(), ar.begin(), ar.begin() + kTokens / 2);
  const auto ar_prefilled = GreedyAr(model, extended, kTokens - kTokens / 2);
  auto prefilled =
      model.CreateSession(gufo::core::SessionMode::kSpeculative, 4096, &error);
  Expect(prefilled && prefilled->Sync(extended, &error),
         "extended sync: " + error);
  if (prefilled) {
    gufo::sampling::SamplerState again;
    Expect(Decode(*prefilled, kTokens - kTokens / 2, again) == ar_prefilled,
           "a prefilled continuation decodes greedily");
  }
}

/// Test 3.
void TestMixedBatch(qfn::Model& model,
                    std::span<const std::vector<std::int32_t>> prompts) {
  constexpr std::size_t kTokens = 96;
  std::vector<std::vector<std::int32_t>> expected;
  for (std::size_t i = 0; i < 3; ++i)
    expected.push_back(GreedyAr(model, prompts[i], kTokens));
  std::string error;
  {
    // A narrow cohort: a DFlash greedy row and an AR greedy row, each step's
    // budget capped so the pass stays within kDecodeRows rows, decode
    // exactly as they do alone.
    constexpr std::size_t kBudget = qfn::rocm::kDecodeRows / 2;
    auto spec = model.CreateSession(gufo::core::SessionMode::kSpeculative, 4096,
                                    &error);
    auto ar = model.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                  4096, &error);
    Expect(spec && ar && spec->Sync(prompts[0], &error) &&
               ar->Sync(prompts[2], &error),
           "narrow batch sessions: " + error);
    if (!spec || !ar)
      return;
    std::vector<gufo::sampling::SamplerState> samplers(2);
    std::vector<std::vector<std::int32_t>> got(2);
    qfn::Session* members[] = {spec.get(), ar.get()};
    for (int step = 0; step < 200; ++step) {
      std::vector<qfn::Session::DecodeResult> results(2);
      std::vector<qfn::Session::BatchOutcome> outcomes(2);
      std::vector<qfn::Session::DecodeRequest> requests;
      for (std::size_t i = 0; i < 2; ++i)
        if (got[i].size() < kTokens)
          requests.push_back({members[i],
                              std::min(kBudget, kTokens - got[i].size()),
                              &samplers[i], &results[i], true, &outcomes[i]});
      if (requests.empty())
        break;
      (void)qfn::Session::DecodeBatch(requests, &error);
      bool failed = false;
      for (std::size_t i = 0; i < 2; ++i) {
        if (got[i].size() >= kTokens)
          continue;
        failed |= !outcomes[i].completed;
        got[i].insert(got[i].end(), results[i].tokens.begin(),
                      results[i].tokens.end());
        if (results[i].stop)
          got[i].resize(kTokens, -1);
      }
      Expect(!failed, "narrow batch row completes");
      if (failed)
        break;
    }
    const auto trimmed = [](std::vector<std::int32_t> v) {
      std::erase(v, -1);
      return v;
    };
    Expect(trimmed(got[0]) == expected[0],
           "narrow batch: DFlash greedy row equals AR");
    Expect(trimmed(got[1]) == expected[2],
           "narrow batch: AR greedy row equals AR alone");
    Expect(spec->Statistics().accepted > 0, "narrow batch: DFlash accepts");
  }
  std::vector<std::unique_ptr<qfn::Session>> sessions;
  const gufo::core::SessionMode modes[] = {
      gufo::core::SessionMode::kSpeculative,
      gufo::core::SessionMode::kSpeculative,
      gufo::core::SessionMode::kAutoregressive,
      gufo::core::SessionMode::kSpeculative};
  for (std::size_t i = 0; i < 4; ++i) {
    sessions.push_back(model.CreateSession(modes[i], 4096, &error));
    Expect(sessions.back() &&
               sessions.back()->Sync(prompts[i % prompts.size()], &error),
           "batch session: " + error);
    if (!sessions.back())
      return;
  }
  gufo::sampling::SamplingConfig sampled_config;
  sampled_config.temperature = 0.8F;
  sampled_config.top_p = 0.95F;
  sampled_config.seed = 7;
  std::vector<gufo::sampling::SamplerState> samplers(3);
  samplers.emplace_back(sampled_config);
  std::vector<std::vector<std::int32_t>> outputs(4);
  std::vector<bool> done(4, false);
  // Tokens each row decoded before the first cohort wider than kDecodeRows
  // rows (rows = the sum of 1 + new drafts over the members, from the
  // statistics; it overcounts only).
  std::vector<std::size_t> exact(4, kTokens);
  bool wide = false;
  for (int step = 0; step < 400; ++step) {
    std::vector<std::uint64_t> drafted(4);
    for (std::size_t i = 0; i < 4; ++i)
      drafted[i] = sessions[i]->Statistics().drafted;
    const auto before = outputs;
    std::vector<qfn::Session::DecodeResult> results(4);
    std::vector<qfn::Session::BatchOutcome> outcomes(4);
    std::vector<qfn::Session::DecodeRequest> requests;
    std::vector<std::size_t> index;
    for (std::size_t i = 0; i < 4; ++i) {
      if (done[i])
        continue;
      requests.push_back({sessions[i].get(), kTokens - outputs[i].size(),
                          &samplers[i], &results[i], true, &outcomes[i]});
      index.push_back(i);
    }
    if (requests.empty())
      break;
    (void)qfn::Session::DecodeBatch(requests, &error);
    std::uint64_t rows = 0;
    for (const auto i : index)
      rows += 1 + sessions[i]->Statistics().drafted - drafted[i];
    if (!wide && rows > qfn::rocm::kDecodeRows) {
      wide = true;
      for (std::size_t i = 0; i < 4; ++i)
        exact[i] = before[i].size();
    }
    for (const auto i : index) {
      Expect(outcomes[i].completed, "batch row: " + outcomes[i].error);
      if (!outcomes[i].completed) {
        done[i] = true;
        continue;
      }
      outputs[i].insert(outputs[i].end(), results[i].tokens.begin(),
                        results[i].tokens.end());
      done[i] = results[i].stop || outputs[i].size() >= kTokens;
    }
  }
  for (std::size_t i = 0; i < 3; ++i) {
    const auto n = std::min({exact[i], outputs[i].size(), expected[i].size()});
    Expect(std::equal(outputs[i].begin(), outputs[i].begin() + n,
                      expected[i].begin()) &&
               (wide || outputs[i] == expected[i]),
           "batched greedy row " + std::to_string(i) + " equals AR (" +
               std::to_string(n) + " tokens before a wide cohort)");
    Expect(!outputs[i].empty() && outputs[i].size() <= kTokens &&
               std::ranges::all_of(outputs[i],
                                   [&](std::int32_t t) {
                                     return t >= 0 &&
                                            static_cast<std::uint32_t>(t) <
                                                model.VocabSize();
                                   }),
           "batched greedy row " + std::to_string(i) + " decodes valid tokens");
  }
  Expect(!outputs[3].empty() &&
             std::ranges::all_of(outputs[3],
                                 [&](std::int32_t t) {
                                   return t >= 0 && static_cast<std::uint32_t>(
                                                        t) < model.VocabSize();
                                 }),
         "the sampled row decodes valid tokens");
  for (std::size_t i = 0; i < 4; ++i) {
    const auto& s = sessions[i]->Statistics();
    std::cout << "  batch row " << i << ": tokens=" << outputs[i].size()
              << " exact=" << std::min(exact[i], outputs[i].size())
              << " drafted=" << s.drafted << " accepted=" << s.accepted << '\n';
  }
  Expect(sessions[0]->Statistics().accepted > 0 &&
             sessions[2]->Statistics().drafted == 0,
         "DFlash rows draft in the batch; the AR row does not");
}

/// Test 4.
void TestInPassCheckpoint(const std::shared_ptr<qfn::Model>& model) {
  struct NoGuard final : gufo::cache::MutationGuard {
    void BeforeOverwrite(gufo::cache::ComponentId, gufo::cache::Rows,
                         gufo::cache::Rows) override {}
    void BeforeRelease(gufo::cache::ComponentId, gufo::cache::Rows,
                       gufo::cache::Rows) noexcept override {}
  } guard;
  try {
    qfn::ContinuationAdapter adapter(model,
                                     gufo::core::SessionMode::kSpeculative,
                                     4096, {'d', 'f', 'l', 'a', 's', 'h'});
    auto slot = adapter.CreateSlot(guard);
    std::vector<std::int32_t> prompt;
    for (std::int32_t i = 0; i < 2052; ++i)
      prompt.push_back(1000 + (i * 37) % 5000);
    constexpr std::uint32_t kBoundary = 2047;
    const auto predicted = adapter.PrefillCheckpointPositions(*slot, kBoundary);
    bool called = false;
    adapter.PrefillThrough(*slot, prompt, kBoundary, [&] {
      called = true;
      Expect(adapter.Positions(*slot) == predicted,
             "in-pass positions equal the admission prediction");
    });
    Expect(called, "the in-pass checkpoint callback runs");
  } catch (const std::exception& e) {
    Expect(false, std::string("DFlash in-pass checkpoint: ") + e.what());
  }
}

/// Test 5.
void TestLora(qfn::Model& model, std::span<const std::int32_t> prompt) {
  const auto registry = model.Loras();
  Expect(registry && registry->adapters().size() == 1 &&
             registry->adapters()[0].targets.size() == 1,
         "one output-head adapter is loaded");
  if (!registry || registry->adapters().size() != 1 ||
      registry->adapters()[0].targets.size() != 1)
    return;
  const auto& loaded = registry->adapters()[0];
  const auto& target = *loaded.targets[0].target;
  std::string error;
  auto with =
      model.CreateSession(gufo::core::SessionMode::kSpeculative, 4096, &error);
  auto plain =
      model.CreateSession(gufo::core::SessionMode::kSpeculative, 4096, &error);
  Expect(with && plain, "LoRA sessions: " + error);
  if (!with || !plain)
    return;
  with->ConfigureLora(model.AllLoras());
  Expect(with->Sync(prompt, &error) && plain->Sync(prompt, &error),
         "LoRA sync: " + error);
  // One block from the same drafter state, with and without the delta.
  const auto block = [&](qfn::Session& session) {
    std::map<std::string, std::vector<float>, std::less<>> trace;
    auto* drafter = Access::MutableDrafter(session);
    const auto& dcfg = drafter->GetModel().GetDFlashConfig();
    (void)drafter->ForwardBlock(
        1000, drafter->GetInjectedContextLength(), dcfg.block_size - 1, 0.0F,
        {}, nullptr, nullptr, nullptr,
        [&](std::string_view name, std::span<const float> v) {
          trace[std::string(name)].assign(v.begin(), v.end());
        });
    return trace;
  };
  auto adapted = block(*with);
  auto base = block(*plain);
  const std::size_t vocab = model.VocabSize();
  const std::size_t hidden = target.in;
  const auto rows =
      static_cast<std::uint32_t>(adapted["logits"].size() / vocab);
  Expect(rows > 0 && base["logits"].size() == adapted["logits"].size() &&
             adapted["normalized"] == base["normalized"] &&
             adapted["normalized"].size() == (rows + 1) * hidden,
         "the same drafter state on both sessions");
  if (rows == 0 || base["logits"].size() != adapted["logits"].size() ||
      adapted["normalized"].size() != (rows + 1) * hidden)
    return;
  // The head input is every normalized row after the anchor.
  const std::span<const float> x =
      std::span<const float>(adapted["normalized"]).subspan(hidden);
  std::vector<float> expected(std::size_t{rows} * vocab, 0.0F);
  gufo::adapt::LoraDeltaRows(target, loaded.default_scale, x, expected, rows);
  std::vector<float> actual(expected.size());
  for (std::size_t i = 0; i < actual.size(); ++i)
    actual[i] = adapted["logits"][i] - base["logits"][i];
  const auto delta = Compare(expected, actual);
  std::cout << "  draft head delta: rel=" << delta.relative
            << " cos=" << delta.cosine << " (" << rows << " rows)\n";
  Expect(delta.relative < 2e-2 && delta.cosine > 0.9998,
         "the drafter's block logits take the session's LoRA head delta");

  // Greedy DFlash with the adapter equals greedy AR with it.
  constexpr std::size_t kTokens = 128;
  auto ar = model.CreateSession(gufo::core::SessionMode::kAutoregressive, 4096,
                                &error);
  auto spec =
      model.CreateSession(gufo::core::SessionMode::kSpeculative, 4096, &error);
  Expect(ar && spec, "LoRA decode sessions: " + error);
  if (!ar || !spec)
    return;
  ar->ConfigureLora(model.AllLoras());
  spec->ConfigureLora(model.AllLoras());
  Expect(ar->Sync(prompt, &error) && spec->Sync(prompt, &error),
         "LoRA decode sync: " + error);
  gufo::sampling::SamplerState ar_greedy;
  gufo::sampling::SamplerState spec_greedy;
  const auto ar_tokens = Decode(*ar, kTokens, ar_greedy);
  const auto spec_tokens = Decode(*spec, kTokens, spec_greedy);
  const auto& stats = spec->Statistics();
  std::cout << "  LoRA greedy: " << spec_tokens.size()
            << " tokens, cycles=" << stats.cycles
            << " drafted=" << stats.drafted << " accepted=" << stats.accepted
            << '\n';
  Expect(spec_tokens == ar_tokens,
         "greedy DFlash with the adapter equals greedy AR with it");
  Expect(stats.drafted > 0 && stats.accepted > 0,
         "DFlash drafts and the target accepts with the adapter");
}

}  // namespace

int main(int argc, char** argv) {
  if ((argc != 5 && argc != 7) || std::string_view(argv[1]) != "--model" ||
      std::string_view(argv[3]) != "--dflash-model" ||
      (argc == 7 && std::string_view(argv[5]) != "--lora")) {
    std::cerr << "Usage: qwen4exp_dflash_test --model TARGET.gguf "
                 "--dflash-model DRAFTER [--lora ADAPTER]\n";
    return 77;
  }
  std::string error;
  qfn::ModelOptions options{.max_context = 4096, .dflash_model_path = argv[4]};
  if (argc == 7)
    options.lora.push_back({.name = "test", .path = argv[6], .scale = 1.0F});
  auto model = qfn::Model::Load(argv[2], options, &error);
  if (!model) {
    std::cerr << "load: " << error << '\n';
    return 1;
  }
  const std::vector<std::vector<std::int32_t>> prompts{
      model->Tokenize("<|im_start|>user\nWrite a C function that reverses a "
                      "singly linked list, with comments.<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n\n</think>\n\n"),
      model->Tokenize("<|im_start|>user\nList the planets of the solar system "
                      "in order, one per line.<|im_end|>\n<|im_start|>"
                      "assistant\n<think>\n\n</think>\n\n"),
      model->Tokenize("The quick brown fox jumps over the lazy dog. "
                      "Once upon a time, in a small village by the sea,"),
  };
  std::cout << "taps vs reference block inputs\n";
  {
    // A short prompt: the scalar reference decodes every weight per token.
    const auto& full = prompts[1];
    TestTaps(*model, argv[2],
             std::span(full).first(std::min<std::size_t>(full.size(), 6)));
  }
  std::cout << "draft forward vs reference\n";
  TestDraftForward(*model, argv[4]);
  std::cout << "greedy DFlash vs AR\n";
  TestGreedyEquality(*model, prompts[0]);
  std::cout << "mixed batch\n";
  TestMixedBatch(*model, prompts);
  std::cout << "in-pass prefill checkpoint\n";
  TestInPassCheckpoint(model);
  if (argc == 7) {
    std::cout << "LoRA on the drafter head\n";
    TestLora(*model,
             model->Tokenize("<|im_start|>user\n서울의 역사를 세 문장으로 "
                             "설명해 주세요.<|im_end|>\n<|im_start|>"
                             "assistant\n<think>\n\n</think>\n\n"));
  }
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "qwen4exp_dflash_test: ALL TESTS PASSED\n";
  return 0;
}
