#include <algorithm>
#include <chrono>
#include <iostream>

#include "src/core/crypto/sha256.hpp"
#include "src/core/text/model_load.hpp"
#include "src/models/qwen4exp/engine.hpp"
namespace gufo::server::qwen4exp_factory {
using bench::ComputeStats;
using bench::MakeTestName;
namespace qfn = models::qwen4exp;
int Benchmark(std::shared_ptr<qfn::Model> model, TextModelReader reader,
              const TextModelSpec& spec,
              const std::optional<qfn::RopeScaling>& rope_scaling) {
  const auto& options = *spec.benchmark;
  const auto required_context = spec.max_context;
  const bool speculative =
      spec.speculative_config.backend != TextSpeculativeBackend::kDisabled;
  const auto qwen4exp_native_context = model->config().context_length;
  std::string error;
  // `--lora`: every adapter stacks on every benchmark session.
  std::shared_ptr<const adapt::SessionLoras> loras;
  try {
    loras = model->AllLoras();
  } catch (const std::exception& e) {
    std::cerr << "Error: --lora: " << e.what() << '\n';
    return 1;
  }
  const auto create_session = [&](core::SessionMode mode, std::uint32_t context,
                                  std::string* err) {
    auto session = model->CreateSession(mode, context, err);
    if (session)
      session->ConfigureLora(loras);
    return session;
  };
  if (loras)
    std::cout << "LoRA: " << loras->entries.size() << " adapter(s)\n";
  std::cout << "KV cache: " << model->KvCacheName() << '\n';
  std::cout << "HC mode: " << qfn::HcModeName(model->hc_mode()) << '\n';
  if (rope_scaling) {
    std::cout << "[YaRN]: factor=" << rope_scaling->factor
              << " original_context=" << qwen4exp_native_context
              << " context=" << required_context << '\n';
  }

  // Repeat a fixed token pattern for reproducible timing. It uses far fewer
  // distinct PLE rows than varied requests.
  std::vector<std::int32_t> tokens;
  {
    const auto pattern = model->Tokenize(bench::kPattern);
    if (pattern.empty()) {
      std::cerr << "Error: benchmark token pattern is empty\n";
      return 1;
    }
    tokens.resize(required_context);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      tokens[i] = pattern[i % pattern.size()];
    }
  }

  if (options.validate_prefill_tokens != 0) {
    // Batched prefill against one-token-at-a-time evaluation of the same
    // prefix; both run on the GPU, so this checks the batched kernels.
    auto sequential =
        create_session(!speculative ? gufo::core::SessionMode::kAutoregressive
                                    : gufo::core::SessionMode::kSpeculative,
                       static_cast<std::uint32_t>(required_context), &error);
    auto batched =
        create_session(!speculative ? gufo::core::SessionMode::kAutoregressive
                                    : gufo::core::SessionMode::kSpeculative,
                       static_cast<std::uint32_t>(required_context), &error);
    const auto prefix =
        std::span(tokens).first(options.validate_prefill_tokens);
    if (!sequential || !batched || !sequential->Sync(prefix.first(1), &error) ||
        !batched->Sync(prefix, &error)) {
      std::cerr << "Qwen3.8-Flash-Next prefill validation failed: " << error
                << '\n';
      return 1;
    }
    for (const std::int32_t token : prefix.subspan(1)) {
      if (!sequential->Evaluate(token, &error)) {
        std::cerr << "Qwen3.8-Flash-Next sequential reference failed: " << error
                  << '\n';
        return 1;
      }
    }
    const auto reference = sequential->Logits();
    const auto candidate = batched->Logits();
    if (!bench::ValidatePrefill(reference, candidate, prefix.size()))
      return 1;
  }

  const double size_gib = bench::ArtifactSizeGiB(*reader);
  const auto model_name = model->ModelName();
  const bench::Table results(model_name, size_gib, "ROCm (HIP)");
  for (const std::size_t depth : options.n_depths) {
    for (const std::size_t prompt_length : options.n_prompts) {
      if (depth + prompt_length >= required_context) {
        std::cerr << "Error: prompt benchmark exceeds context\n";
        return 1;
      }
      std::vector<double> runs;
      // A full aligned prefix already warms the same chunk shapes and GEMM
      // plans. Other shapes still need an untimed pass before measurement.
      // The pass width these Syncs take: wide when the scratch maps now.
      const auto chunk = model->AcquireWidePasses()
                             ? model->PassChunk()
                             : std::size_t{model->PrefillCapacity()};
      const bool warm_prefix = chunk > 0 && depth >= chunk &&
                               depth % chunk == 0 && prompt_length > 0 &&
                               prompt_length % chunk == 0;
      for (std::size_t repetition = warm_prefix ? 1 : 0;
           repetition <= options.repetitions; ++repetition) {
        auto session = create_session(
            !speculative ? gufo::core::SessionMode::kAutoregressive
                         : gufo::core::SessionMode::kSpeculative,
            static_cast<std::uint32_t>(required_context), &error);
        if (!session ||
            (depth > 0 &&
             !session->Sync(std::span(tokens).first(depth), &error))) {
          std::cerr << "Error preparing depth: " << error << '\n';
          return 1;
        }
        const auto start = std::chrono::steady_clock::now();
        if (!session->Sync(std::span(tokens).first(depth + prompt_length),
                           &error)) {
          std::cerr << "Error running prefill: " << error << '\n';
          return 1;
        }
        const double seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
        if (repetition > 0) {
          runs.push_back(static_cast<double>(prompt_length) / seconds);
        }
      }
      results.Print(MakeTestName("pp", prompt_length, depth),
                    ComputeStats(runs));
    }

    for (const std::size_t generation_length : options.n_gens) {
      const std::size_t prefix_length = depth > 0 ? depth : 16;
      if (prefix_length + generation_length >= required_context) {
        std::cerr << "Error: generation benchmark exceeds context\n";
        return 1;
      }
      std::vector<double> runs;
      for (std::size_t repetition = 0; repetition < options.repetitions;
           ++repetition) {
        auto session = create_session(
            !speculative ? gufo::core::SessionMode::kAutoregressive
                         : gufo::core::SessionMode::kSpeculative,
            static_cast<std::uint32_t>(required_context), &error);
        if (!session ||
            !session->Sync(std::span(tokens).first(prefix_length), &error)) {
          std::cerr << "Error preparing generation: " << error << '\n';
          return 1;
        }
        std::vector<std::int32_t> generated;
        const std::vector<sampling::TokenId> history(
            tokens.begin(), tokens.begin() + prefix_length);
        sampling::SamplerState sampler(options.sampling, history);
        const auto start = std::chrono::steady_clock::now();
        while (generated.size() < generation_length) {
          qfn::Session::DecodeResult decoded;
          if (!session->DecodeStep(generation_length - generated.size(),
                                   sampler, &decoded, &error, false) ||
              decoded.tokens.empty()) {
            std::cerr << "Error running Flash-Next decode: " << error << '\n';
            return 1;
          }
          generated.insert(generated.end(), decoded.tokens.begin(),
                           decoded.tokens.end());
        }
        const double seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
        runs.push_back(static_cast<double>(generation_length) / seconds);
        if (options.verbose) {
          const auto stats = session->Statistics();
          std::cerr << "Qwen3.8-Flash-Next tg depth=" << depth
                    << " cycles=" << stats.cycles
                    << " drafted=" << stats.drafted
                    << " accepted=" << stats.accepted
                    << " lookup_proposed=" << stats.lookup
                    << " lookup_accepted=" << stats.lookup_accepted
                    << " output_sha256="
                    << crypto::Sha256Hex(
                           std::span(reinterpret_cast<const std::uint8_t*>(
                                         generated.data()),
                                     generated.size() * sizeof(std::int32_t)))
                    << " text="
                    << model->Decode(std::span(generated).first(
                           std::min<std::size_t>(generated.size(), 48)))
                    << '\n';
        }
      }
      results.Print(MakeTestName("tg", generation_length, depth),
                    ComputeStats(runs));
    }
  }
  std::cout << '\n';
  return 0;
}

}  // namespace gufo::server::qwen4exp_factory
