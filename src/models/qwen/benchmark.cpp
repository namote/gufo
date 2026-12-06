#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>

#include "src/core/crypto/sha256.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/speculative/verification_loop.hpp"
#include "src/core/text/model_load.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/testing/compare/logit_comparator.hpp"
namespace gufo::server::qwen_factory {
namespace {
using bench::ComputeStats;
using bench::MakeTestName;
using BenchStats = bench::Stats;
std::vector<tokenization::TokenId> MakeBenchmarkTokens(
    std::size_t count, std::size_t start_pos = 0) {
  std::vector<tokenization::TokenId> tokens(count);
  for (std::size_t i = 0; i < count; ++i) {
    tokens[i] =
        static_cast<tokenization::TokenId>(((start_pos + i) % 1000) + 100);
  }
  return tokens;
}

bool ValidatePrefill(hip::QwenGpuExecutor& executor,
                     std::size_t prompt_length) {
  if (prompt_length == 0 || prompt_length > executor.GetMaxPromptBatch()) {
    std::cerr << "Error: --validate-prefill must be between 1 and "
              << executor.GetMaxPromptBatch() << " tokens.\n";
    return false;
  }

  const auto prompt_tokens = MakeBenchmarkTokens(prompt_length);

  executor.Reset();
  tokenization::TokenId sequential_token = 0;
  for (std::size_t i = 0; i < prompt_tokens.size(); ++i) {
    sequential_token =
        executor.ForwardToken(prompt_tokens[i], static_cast<std::uint32_t>(i),
                              i + 1 == prompt_tokens.size());
  }
  const auto sequential_logits_view = executor.CopyLastLogits();
  const std::vector<float> sequential_logits(sequential_logits_view.begin(),
                                             sequential_logits_view.end());

  executor.Reset();
  const auto batched_token = executor.ForwardPromptBatch(prompt_tokens);
  const auto batched_logits = executor.CopyLastLogits();
  const auto comparison =
      testing::CompareLogits(sequential_logits, batched_logits);

  std::cout << std::fixed << std::setprecision(8)
            << "[Prefill Validation] tokens=" << prompt_length
            << " sequential_top1=" << sequential_token
            << " batched_top1=" << batched_token
            << " top1_match=" << (comparison.top1_match ? "yes" : "no")
            << " finite=" << (comparison.finite ? "yes" : "no") << '\n'
            << "  max_abs_diff=" << comparison.max_abs_diff
            << " mean_abs_diff=" << comparison.mean_abs_diff
            << " rmse=" << comparison.root_mean_square_error
            << " cosine_similarity=" << comparison.cosine_similarity << '\n';

  return comparison.finite && comparison.top1_match &&
         sequential_token == batched_token;
}

}  // namespace
int Benchmark(std::shared_ptr<const hip::QwenGpuModel> model,
              TextModelReader reader, const TextModelSpec& spec,
              hip::QwenExecutionPolicy policy) {
  const auto& opt = *spec.benchmark;
  const auto& draft = spec.speculative_config;
  const std::string backend =
      draft.backend == TextSpeculativeBackend::kMtp      ? "mtp"
      : draft.backend == TextSpeculativeBackend::kDFlash ? "dflash2"
                                                         : "";
  const auto kv_cache_type = spec.kv_cache_type;
  const auto recurrent_state = *spec.recurrent_state;
  std::string err;
  if (!opt.sampling.can_use_unmodified_argmax()) {
    std::cerr << "Error: sampled model benchmarks support Flash-Next; "
                 "use the serving benchmark for Qwen\n";
    return 1;
  }

  int device_count = 0;
  if (hipGetDeviceCount(&device_count) != hipSuccess || device_count == 0) {
    std::cerr << "Error: No HIP GPU devices available for benchmarking.\n";
    return 1;
  }

  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  const double total_vram_mib =
      static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0);

  std::cout << "HIP: found " << device_count << " ROCm devices (Total VRAM: "
            << static_cast<std::size_t>(total_vram_mib) << " MiB):\n"
            << "  Device 0: " << prop.name << ", " << prop.gcnArchName
            << ", Wave Size: " << prop.warpSize
            << ", VRAM: " << static_cast<std::size_t>(total_vram_mib)
            << " MiB\n";

  auto gpu_exec =
      hip::QwenGpuExecutor::Create(model, &err, spec.max_context, policy);
  if (!gpu_exec)
    throw std::runtime_error(err);
  if (!spec.lora.empty())
    gpu_exec->ConfigureLora(model->AllLoras());
  // The attention KV storage in effect: the model default or the option.
  if (kv_cache_type)
    std::cout << "KV cache: " << cli::KvCacheTypeName(*kv_cache_type) << '\n';
  std::cout << "Recurrent state: "
            << cli::RecurrentStateTypeName(recurrent_state) << '\n';

  const auto& config = gpu_exec->GetConfig();
  std::optional<core::speculative::LoadedDraft> drafter;
  std::unique_ptr<core::speculative::VerificationLoop> dflash_verifier;
  if (!backend.empty()) {
    try {
      drafter = gpu_exec->LoadDraft(
          backend, draft.draft_model_path, draft.draft_model_path,
          draft.max_draft_tokens, draft.min_draft_tokens,
          speculative::DFlashDraftPolicyName(draft.dflash_policy), false);
    } catch (const std::exception& error) {
      std::cerr << error.what() << '\n';
      return 1;
    }
    if (backend == "mtp" && opt.verbose)
      std::cerr << "Packed GPU MTP view: " << drafter->packed_bytes
                << " bytes in " << drafter->pack_seconds << " s\n";
    // DFlash prefill includes feature capture and draft injection. Retain that
    // session across warmup, depth restores and token generation.
    if (backend == "dflash2")
      dflash_verifier = drafter->Bind();
  }
  const std::string model_name =
      config.model_name + " " + reader->GetQuantizationLabel();
  const double model_size_gib = bench::ArtifactSizeGiB(*reader);
  std::uint64_t parameter_count = 0;
  for (const auto& tensor : reader->GetTensors()) {
    parameter_count += tensor.ElementCount();
  }
  const double model_params_b =
      static_cast<double>(parameter_count) / 1'000'000'000.0;

  if (opt.validate_prefill_tokens > 0 &&
      !ValidatePrefill(*gpu_exec, opt.validate_prefill_tokens)) {
    return 1;
  }

  std::cout << "| " << std::left << std::setw(30) << "model"
            << " | " << std::right << std::setw(10) << "size"
            << " | " << std::right << std::setw(10) << "params"
            << " | " << std::left << std::setw(10) << "backend"
            << " | " << std::right << std::setw(15) << "test"
            << " | " << std::right << std::setw(21) << "t/s"
            << " |\n";
  std::cout << "| " << std::string(30, '-') << " | " << std::string(10, '-')
            << " | " << std::string(10, '-') << " | " << std::string(10, '-')
            << " | " << std::string(15, '-') << " | " << std::string(21, '-')
            << " |\n";

  // Warmup run
  {
    const auto warmup_tokens = MakeBenchmarkTokens(32);
    gpu_exec->Reset();
    (void)gpu_exec->ForwardPromptBatch(warmup_tokens);
    HIP_CHECK(hipDeviceSynchronize());
  }

  std::ostringstream ss_size, ss_params;
  ss_size << std::fixed << std::setprecision(2) << model_size_gib << " GiB";
  if (parameter_count)
    ss_params << std::fixed << std::setprecision(2) << model_params_b << " B";
  else
    ss_params << "n/a";

  const std::string_view backend_name = "ROCm (HIP)";
  const auto print_result = [&](std::string_view test_name,
                                const BenchStats& stats) {
    std::ostringstream ss_ts;
    ss_ts << std::fixed << std::setprecision(2) << stats.mean << " ± "
          << stats.stddev;

    std::cout << "| " << std::left << std::setw(30) << model_name << " | "
              << std::right << std::setw(10) << ss_size.str() << " | "
              << std::right << std::setw(10) << ss_params.str() << " | "
              << std::left << std::setw(10) << backend_name << " | "
              << std::right << std::setw(15) << test_name << " | " << std::right
              << std::setw(21) << ss_ts.str() << " |\n"
              << std::flush;
  };

  // Verification owns the executor's SaveState rollback slot. A benchmark
  // prefix must have an independent snapshot across speculative TG repeats.
  std::unique_ptr<hip::QwenGpuSnapshot> prepared_target;
  std::unique_ptr<core::speculative::VerificationSnapshot> prepared_draft;
  std::size_t prepared_depth = 0;
  bool has_prepared_depth = false;
  tokenization::TokenId prepared_next_token = 0;
  bool has_prepared_next_token = false;
  for (const std::size_t depth : opt.n_depths) {
    if (depth > 0) {
      if (opt.verbose) {
        std::cerr << "Preparing context depth " << depth << "...\n";
      }
      std::size_t preparation_start = 0;
      double restore_ms = 0.0;
      if (has_prepared_depth && depth >= prepared_depth) {
        const auto restore_start = std::chrono::steady_clock::now();
        gpu_exec->RestoreSnapshot(*prepared_target);
        if (dflash_verifier)
          dflash_verifier->RestoreSnapshot(*prepared_draft);
        const auto restore_end = std::chrono::steady_clock::now();
        restore_ms = std::chrono::duration<double, std::milli>(restore_end -
                                                               restore_start)
                         .count();
        preparation_start = prepared_depth;
      } else {
        gpu_exec->Reset();
      }
      HIP_CHECK(hipDeviceSynchronize());
      const auto depth_tokens =
          MakeBenchmarkTokens(depth - preparation_start, preparation_start);
      const auto preparation_begin = std::chrono::steady_clock::now();
      const bool compute_next_token = !opt.n_gens.empty();
      if (!depth_tokens.empty()) {
        const auto next_token =
            dflash_verifier
                ? (preparation_start == 0
                       ? dflash_verifier->Prime(depth_tokens,
                                                compute_next_token)
                       : dflash_verifier->ExtendPrompt(
                             depth_tokens,
                             static_cast<std::uint32_t>(preparation_start),
                             compute_next_token))
                : gpu_exec->ForwardPromptBatch(
                      depth_tokens,
                      static_cast<std::uint32_t>(preparation_start),
                      compute_next_token);
        if (compute_next_token) {
          prepared_next_token = next_token;
          has_prepared_next_token = true;
        }
      }
      HIP_CHECK(hipDeviceSynchronize());
      const auto preparation_end = std::chrono::steady_clock::now();
      const auto cache_begin = preparation_end;
      prepared_target =
          gpu_exec->SaveSnapshot(static_cast<std::uint32_t>(depth));
      if (dflash_verifier)
        prepared_draft = dflash_verifier->Snapshot();
      const auto cache_end = std::chrono::steady_clock::now();
      if (opt.verbose) {
        const double preparation_seconds =
            std::chrono::duration<double>(preparation_end - preparation_begin)
                .count();
        const double cache_ms =
            std::chrono::duration<double, std::milli>(cache_end - cache_begin)
                .count();
        std::cerr << "Prepared " << (depth - preparation_start)
                  << " new tokens in " << std::fixed << std::setprecision(3)
                  << preparation_seconds << " s; cached depth " << depth
                  << " in " << std::setprecision(2) << cache_ms << " ms";
        if (preparation_start > 0) {
          std::cerr << " after restoring depth " << preparation_start << " in "
                    << restore_ms << " ms";
        }
        std::cerr << "\n";
      }
      prepared_depth = depth;
      has_prepared_depth = true;
    }

    const auto restore_depth = [&] {
      if (depth == 0) {
        gpu_exec->Reset();
      } else {
        gpu_exec->RestoreSnapshot(*prepared_target);
        if (dflash_verifier)
          dflash_verifier->RestoreSnapshot(*prepared_draft);
      }
      HIP_CHECK(hipDeviceSynchronize());
    };

    for (const std::size_t p_len : opt.n_prompts) {
      const auto prompt_tokens = MakeBenchmarkTokens(p_len, depth);

      const auto prefill = [&] {
        if (dflash_verifier) {
          if (depth == 0) {
            (void)dflash_verifier->Prime(prompt_tokens);
          } else {
            (void)dflash_verifier->ExtendPrompt(
                prompt_tokens, static_cast<std::uint32_t>(depth));
          }
        } else {
          (void)gpu_exec->ForwardPromptBatch(prompt_tokens,
                                             static_cast<std::uint32_t>(depth));
        }
        HIP_CHECK(hipDeviceSynchronize());
      };
      restore_depth();
      prefill();

      std::vector<double> runs;
      runs.reserve(opt.repetitions);
      for (std::size_t r = 0; r < opt.repetitions; ++r) {
        restore_depth();

        const auto t0 = std::chrono::high_resolution_clock::now();
        prefill();
        const auto t1 = std::chrono::high_resolution_clock::now();

        const double elapsed_sec =
            std::chrono::duration<double>(t1 - t0).count();
        if (elapsed_sec > 0.0) {
          runs.push_back(static_cast<double>(p_len) / elapsed_sec);
        }
      }

      print_result(MakeTestName("pp", p_len, depth), ComputeStats(runs));
    }

    for (const std::size_t g_len : opt.n_gens) {
      restore_depth();
      (void)gpu_exec->ForwardToken(
          static_cast<tokenization::TokenId>((depth % 1000) + 100),
          static_cast<std::uint32_t>(depth));
      HIP_CHECK(hipDeviceSynchronize());

      std::vector<double> runs;
      runs.reserve(opt.repetitions);
      std::vector<double> acceptance_runs;
      acceptance_runs.reserve(opt.repetitions);
      for (std::size_t r = 0; r < opt.repetitions; ++r) {
        restore_depth();

        auto owned_spec_verifier =
            drafter && !dflash_verifier ? drafter->Bind() : nullptr;
        auto* spec_verifier =
            dflash_verifier ? dflash_verifier.get() : owned_spec_verifier.get();

        std::vector<tokenization::TokenId> speculative_sequence;
        tokenization::TokenId speculative_current_token = 0;
        std::uint32_t speculative_current_pos = 0;
        if (spec_verifier) {
          speculative_sequence =
              MakeBenchmarkTokens(depth > 0 ? depth : std::size_t{16});
          speculative_current_token =
              dflash_verifier && depth > 0
                  ? prepared_next_token
                  : spec_verifier->Prime(speculative_sequence);
          speculative_current_pos =
              static_cast<std::uint32_t>(speculative_sequence.size());
          speculative_sequence.push_back(speculative_current_token);
        }
        tokenization::TokenId greedy_current_token = 0;
        std::uint32_t greedy_current_pos = 0;
        if (!spec_verifier) {
          if (depth > 0) {
            if (!has_prepared_next_token) {
              throw std::logic_error(
                  "prepared generation depth has no target token");
            }
            greedy_current_token = prepared_next_token;
            greedy_current_pos = static_cast<std::uint32_t>(depth);
          } else {
            const auto prompt = MakeBenchmarkTokens(16);
            greedy_current_token = gpu_exec->ForwardPromptBatch(prompt);
            greedy_current_pos = static_cast<std::uint32_t>(prompt.size());
          }
        }
        HIP_CHECK(hipDeviceSynchronize());

        std::vector<tokenization::TokenId> generated;
        if (opt.verbose)
          generated.reserve(g_len);
        const auto t0 = std::chrono::high_resolution_clock::now();
        if (spec_verifier) {
          std::size_t emitted = 0;
          while (emitted < g_len) {
            const auto step_res = spec_verifier->VerifyStep(
                speculative_sequence, speculative_current_pos,
                speculative_current_token, 999999,
                static_cast<std::uint32_t>(g_len - emitted));
            for (const auto t : step_res.emitted_tokens) {
              speculative_sequence.push_back(t);
              if (opt.verbose)
                generated.push_back(t);
              ++speculative_current_pos;
              ++emitted;
              if (emitted >= g_len) {
                break;
              }
            }
            speculative_current_token = step_res.next_token;
          }
          acceptance_runs.push_back(spec_verifier->GetStats().AcceptanceRate());
        } else {
          for (std::size_t step = 0; step < g_len; ++step) {
            greedy_current_token = gpu_exec->ForwardToken(greedy_current_token,
                                                          greedy_current_pos);
            ++greedy_current_pos;
            if (opt.verbose)
              generated.push_back(greedy_current_token);
          }
        }
        HIP_CHECK(hipDeviceSynchronize());
        const auto t1 = std::chrono::high_resolution_clock::now();
        if (opt.verbose) {
          const auto* bytes =
              reinterpret_cast<const std::uint8_t*>(generated.data());
          std::cerr << "[QwenBenchTrace]: depth=" << depth
                    << " count=" << generated.size() << " sha256="
                    << crypto::Sha256Hex(std::span(
                           bytes,
                           generated.size() * sizeof(tokenization::TokenId)))
                    << '\n';
        }

        const double elapsed_sec =
            std::chrono::duration<double>(t1 - t0).count();
        if (elapsed_sec > 0.0) {
          runs.push_back(static_cast<double>(g_len) / elapsed_sec);
        }
      }

      std::string test_name = MakeTestName("tg", g_len, depth);
      if (!backend.empty()) {
        test_name += "-" + backend;
      }
      print_result(test_name, ComputeStats(runs));
      if (opt.verbose && !acceptance_runs.empty()) {
        const auto acceptance = ComputeStats(acceptance_runs);
        std::cerr << test_name << " acceptance=" << std::fixed
                  << std::setprecision(3) << acceptance.mean << " +/- "
                  << acceptance.stddev << '\n';
      }
    }
  }

  std::cout << "\n";
  return 0;
}
}  // namespace gufo::server::qwen_factory
