// DFlash-2 on the Qwen4 (qwen4exp) target, on the GPU:
//   1. the shared drafter's block forward against the scalar F32 reference
//      (dflash_reference.hpp) on the real drafter, with and without a
//      history gap;
//   2. greedy DFlash decoding equal to greedy AR decoding (a prefilled
//      continuation and a restored snapshot included);
//   3. a mixed batch (DFlash greedy and sampled, AR greedy) whose greedy rows
//      equal their AR decodes.
// Usage: qwen4exp_dflash_test --model TARGET.gguf --dflash-model DRAFTER
// (DRAFTER: the Q8_0 GGUF, or the Hugging Face directory / model.safetensors).

#include "src/models/qwen/hip/dflash.hpp"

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

#include "src/core/gguf_reader.hpp"
#include "src/core/sampling.hpp"
#include "src/models/qwen4exp/engine.hpp"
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
  if (gufo::speculative::QwenDFlashWeights::IsSafetensors(path)) {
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
  Expect(executor->InjectTargetContext(later, 50, 8), "inject 50..57");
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
  // continuation still matches.
  std::vector<std::int32_t> extended(prompt.begin(), prompt.end());
  extended.insert(extended.end(), ar.begin(), ar.begin() + kTokens / 2);
  auto prefilled =
      model.CreateSession(gufo::core::SessionMode::kSpeculative, 4096, &error);
  Expect(prefilled && prefilled->Sync(extended, &error),
         "extended sync: " + error);
  if (prefilled) {
    gufo::sampling::SamplerState again;
    Expect(Decode(*prefilled, kTokens - kTokens / 2, again) ==
               std::vector<std::int32_t>(ar.begin() + kTokens / 2, ar.end()),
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
  for (int step = 0; step < 400; ++step) {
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
  for (std::size_t i = 0; i < 3; ++i)
    Expect(outputs[i] == expected[i],
           "batched greedy row " + std::to_string(i) + " equals AR");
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
              << " drafted=" << s.drafted << " accepted=" << s.accepted << '\n';
  }
  Expect(sessions[0]->Statistics().accepted > 0 &&
             sessions[2]->Statistics().drafted == 0,
         "DFlash rows draft in the batch; the AR row does not");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5 || std::string_view(argv[1]) != "--model" ||
      std::string_view(argv[3]) != "--dflash-model") {
    std::cerr << "Usage: qwen4exp_dflash_test --model TARGET.gguf "
                 "--dflash-model DRAFTER\n";
    return 77;
  }
  std::string error;
  auto model = qfn::Model::Load(
      argv[2],
      qfn::ModelOptions{.max_context = 4096, .dflash_model_path = argv[4]},
      &error);
  if (!model) {
    std::cerr << "load: " << error << '\n';
    return 1;
  }
  std::cout << "draft forward vs reference\n";
  TestDraftForward(*model, argv[4]);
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
  std::cout << "greedy DFlash vs AR\n";
  TestGreedyEquality(*model, prompts[0]);
  std::cout << "mixed batch\n";
  TestMixedBatch(*model, prompts);
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "qwen4exp_dflash_test: ALL TESTS PASSED\n";
  return 0;
}
