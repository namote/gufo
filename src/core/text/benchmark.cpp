#include "src/core/text/benchmark.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "src/core/crypto/sha256.hpp"
#include "src/core/quant/exl3/layout.hpp"
#include "src/core/text/text_model_runner.hpp"
#include "src/testing/compare/logit_comparator.hpp"

namespace gufo::bench {
double ArtifactSizeGiB(const core::GgufReader& reader) {
  const auto bytes =
      reader.GetSize()
          ? reader.GetSize()
          : reader.GetMetadataUint64(quant::exl3::kSourceBytesKey).value_or(0);
  return static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
}

Stats ComputeStats(const std::vector<double>& values) {
  if (values.empty()) {
    return {.mean = 0.0, .stddev = 0.0};
  }
  const double sum = std::accumulate(values.begin(), values.end(), 0.0);
  const double mean = sum / static_cast<double>(values.size());
  if (values.size() <= 1) {
    return {.mean = mean, .stddev = 0.0};
  }
  double sq_sum = 0.0;
  for (const double v : values) {
    sq_sum += (v - mean) * (v - mean);
  }
  const double variance = sq_sum / static_cast<double>(values.size() - 1);
  return {.mean = mean, .stddev = std::sqrt(variance)};
}

std::string MakeTestName(std::string_view prefix, std::size_t count,
                         std::size_t depth) {
  std::string result = std::string(prefix) + std::to_string(count);
  if (depth > 0) {
    result += " @ d" + std::to_string(depth);
  }
  return result;
}

std::uint32_t Workload::Context(bool guard_row) const {
  const auto largest = [](const auto& sizes) -> std::uint64_t {
    return sizes.empty() ? 0 : *std::ranges::max_element(sizes);
  };
  const auto depth = largest(n_depths), pp = largest(n_prompts),
             tg = largest(n_gens);
  const auto limit = std::numeric_limits<std::uint32_t>::max();
  if (std::max({depth, pp, tg, std::uint64_t(validate_prefill_tokens)}) > limit)
    throw std::length_error("benchmark workload exceeds the context range");
  const auto required =
      guard_row
          ? std::max({depth + pp, std::max<std::uint64_t>(depth, 16) + tg,
                      std::uint64_t(validate_prefill_tokens)}) +
                1
          : depth + std::max({pp, tg, std::uint64_t(validate_prefill_tokens)});
  if (required > limit)
    throw std::length_error("benchmark workload exceeds the context range");
  return static_cast<std::uint32_t>(std::max<std::uint64_t>(4096, required));
}

bool ValidatePrefill(std::span<const float> reference,
                     std::span<const float> candidate, std::size_t tokens) {
  if (reference.empty() || reference.size() != candidate.size())
    throw std::invalid_argument("inconsistent prefill logits");
  const auto comparison = testing::CompareLogits(reference, candidate);
  const std::size_t rank =
      1 + std::count_if(candidate.begin(), candidate.end(), [&](float value) {
        return value > candidate[comparison.reference_argmax];
      });
  std::cout << "[Prefill Validation] tokens=" << tokens
            << " finite=" << comparison.finite << " scalar_winner_rank=" << rank
            << " rmse=" << comparison.root_mean_square_error
            << " cosine=" << comparison.cosine_similarity
            << " max_error=" << comparison.max_abs_diff << '\n';
  if (!comparison.finite || rank > 3 ||
      comparison.root_mean_square_error > 1.12F ||
      comparison.cosine_similarity < 0.979F || comparison.max_abs_diff > 5.0F) {
    return false;
  }
  return true;
}

Table::Table(std::string_view model, double size_gib, std::string_view backend)
    : model_(model), backend_(backend) {
  std::cout << "| " << std::left << std::setw(32) << "model"
            << " | " << std::right << std::setw(10) << "size"
            << " | " << std::left << std::setw(10) << "backend"
            << " | " << std::right << std::setw(18) << "test"
            << " | " << std::right << std::setw(21) << "t/s"
            << " |\n"
            << "| " << std::string(32, '-') << " | " << std::string(10, '-')
            << " | " << std::string(10, '-') << " | " << std::string(18, '-')
            << " | " << std::string(21, '-') << " |\n";
  std::ostringstream size_text;
  size_text << std::fixed << std::setprecision(2) << size_gib << " GiB";
  size_ = size_text.str();
}
void Table::Print(std::string_view test_name, const Stats& stats) const {
  std::ostringstream throughput;
  throughput << std::fixed << std::setprecision(2) << stats.mean << " ± "
             << stats.stddev;
  std::cout << "| " << std::left << std::setw(32) << model_ << " | "
            << std::right << std::setw(10) << size_ << " | " << std::left
            << std::setw(10) << backend_ << " | " << std::right << std::setw(18)
            << test_name << " | " << std::right << std::setw(21)
            << throughput.str() << " |\n"
            << std::flush;
}

int RunText(const server::TextModelRunner& runner, const Workload& options,
            FinishPass finish, double size_gib, std::string_view backend) {
  using Clock = std::chrono::steady_clock;
  using Token = server::TextRunnerToken;
  if (!finish)
    throw std::invalid_argument("missing benchmark completion callback");
  const auto descriptor = runner.Descriptor();
  const auto pattern = runner.Tokenize(kPattern);
  if (pattern.empty() || !options.repetitions)
    throw std::invalid_argument("empty benchmark pattern or repetition count");
  const auto capacity = descriptor.max_context;
  const auto state = runner.OpenLocalState();
  std::vector<Token> tokens;
  const auto reset = [&](std::size_t size) {
    if (size > capacity)
      throw std::length_error("benchmark exceeds the loaded context");
    if (state->CheckpointPosition())
      state->Invalidate();
    state->SetStopAtEos(false);
    for (auto i = tokens.size(); i < size; ++i)
      tokens.push_back(pattern[i % pattern.size()]);
    return std::span<const Token>(tokens).first(size);
  };
  const auto prefill = [&](std::span<const Token> prompt, bool scalar = false) {
    auto at = state->CheckpointPosition();
    while (at < prompt.size()) {
      const auto budget = scalar ? 1 : prompt.size() - at;
      const auto step = runner.Prefill(*state, prompt, at, budget);
      if (!step.consumed_tokens || step.consumed_tokens > budget ||
          step.decode_ready != (at + step.consumed_tokens == prompt.size()) ||
          state->CheckpointPosition() != at + step.consumed_tokens)
        throw std::runtime_error("invalid benchmark prefill frontier");
      at += step.consumed_tokens;
    }
  };
  std::cout << "KV cache: " << descriptor.kv_cache_type << '\n';
  if (options.verbose)
    std::cerr << "context=" << capacity << " session_bytes="
              << runner.ResourceClaim().per_request_state_bytes.value_or(0)
              << '\n';
  if (const auto n = options.validate_prefill_tokens) {
    prefill(reset(n), true);
    const auto row = finish(*state);
    const std::vector<float> reference(row.begin(), row.end());
    prefill(reset(n));
    if (!ValidatePrefill(reference, finish(*state), n))
      return 1;
  }

  const Table results(descriptor.model_id, size_gib, backend);
  for (const auto depth : options.n_depths) {
    for (const auto n : options.n_prompts) {
      std::vector<double> runs;
      // Prime the exact prompt shape once. Preparing the prefix and resetting
      // the slot are outside every timed interval.
      for (std::size_t i = 0; i <= options.repetitions; ++i) {
        const auto prompt = reset(depth + n);
        if (depth) {
          prefill(prompt.first(depth));
          (void)finish(*state);
        }
        const auto start = Clock::now();
        prefill(prompt);
        (void)finish(*state);
        const std::chrono::duration<double> elapsed = Clock::now() - start;
        if (i)
          runs.push_back(n / elapsed.count());
      }
      results.Print(MakeTestName("pp", n, depth), ComputeStats(runs));
    }
    for (const auto n : options.n_gens) {
      const auto seed = depth ? depth : 16;
      if (seed > capacity || n > capacity - seed)
        throw std::length_error("generation exceeds the loaded context");
      std::vector<double> runs;
      for (std::size_t i = 0; i < options.repetitions; ++i) {
        const auto prompt = reset(seed);
        prefill(prompt);
        (void)finish(*state);
        sampling::SamplerState sampler(options.sampling, prompt);
        std::vector<Token> generated;
        generated.reserve(n);
        std::size_t rounds = 0, drafted = 0, accepted = 0;
        const auto start = Clock::now();
        while (generated.size() < n) {
          const auto left = n - generated.size();
          auto step = runner.DecodeStep(*state, left, sampler);
          if (step.failure)
            std::rethrow_exception(step.failure);
          if (step.stop || step.selections.empty() ||
              step.selections.size() > left)
            throw std::runtime_error("invalid benchmark decode progress");
          for (const auto& selection : step.selections) {
            sampler.Accept(selection.token);
            generated.push_back(selection.token);
          }
          rounds += step.draft_rounds;
          drafted += step.draft_tokens;
          accepted += step.draft_accepted_tokens;
        }
        (void)finish(*state);
        const std::chrono::duration<double> elapsed = Clock::now() - start;
        runs.push_back(n / elapsed.count());
        if (options.verbose)
          std::cerr << descriptor.model_id << " tg depth=" << depth
                    << " cycles=" << rounds << " drafted=" << drafted
                    << " accepted=" << accepted << " output_sha256="
                    << crypto::Sha256Hex({reinterpret_cast<const std::uint8_t*>(
                                              generated.data()),
                                          generated.size() * sizeof(Token)})
                    << '\n';
      }
      results.Print(MakeTestName("tg", n, depth), ComputeStats(runs));
    }
  }
  return 0;
}
}  // namespace gufo::bench
