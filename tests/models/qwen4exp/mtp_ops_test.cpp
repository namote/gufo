#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_gemm.hpp"
#include "src/core/sampling.hpp"
#include "src/families/qwen/vision/token_ops.hpp"
#include "src/kernels/rocm/ggml/encode_q4k.hpp"
#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/mtp_sampling.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

struct DeviceDelete {
  void operator()(void* pointer) const { (void)hipFree(pointer); }
};

template<typename T>
auto Allocate(std::size_t count) {
  T* pointer = nullptr;
  CheckHip(hipMalloc(&pointer, count * sizeof(T)), "allocate");
  return std::unique_ptr<T, DeviceDelete>(pointer);
}

void CheckPenaltyArgmax(std::uint32_t vocab, std::uint32_t padding = 0) {
  const auto stride = vocab + padding;
  namespace sampling = gufo::sampling;
  // Ragged vocabularies end at the allocation boundary, with every MTP width.
  for (unsigned rows = 1; rows <= 7; ++rows) {
    for (unsigned mode = 0; mode < 5; ++mode) {
      sampling::SamplingConfig config{
          .seed = 73,
          .repeat_penalty = mode == 1 ? 0.7F : 1.3F,
          .repeat_last_n = mode == 2 ? 0U : 3U,
          .frequency_penalty = mode == 1 ? -0.4F : 0.2F,
          .presence_penalty = mode == 1 ? -1.5F : 1.5F};
      if (mode >= 3) {
        config.repeat_penalty = 1;
        config.frequency_penalty = 0;
        config.presence_penalty = 1.0e-8F;
      }
      sampling::SamplerState sampler(config,
                                     std::vector<sampling::TokenId>{0, 1, 0});
      sampler.Accept(0);
      sampler.Accept(vocab - 1);
      std::vector<float> logits(std::size_t(rows) * stride, 1.0e30F);
      std::vector<sampling::TokenPenalty> counts;
      q::GreedyPenaltyRows batch{};
      std::vector<int> expected(rows, -1);
      for (unsigned row = 0; row < rows; ++row) {
        auto values =
            std::span(logits).subspan(std::size_t(row) * stride, vocab);
        for (unsigned i = 0; i < vocab; ++i)
          values[i] =
              float(int((i * 7919U + row * 31U) % 65521U) - 32768) / 32768;
        values[0] = values[vocab - 1] = mode == 2 ? -1.e35F : 1.0F;
        if (mode == 2)
          std::fill(values.begin(), values.end(), -1.e35F);
        if (mode >= 3) {
          std::fill(values.begin(), values.end(), -100.0F);
          // FP32 penalty arithmetic incorrectly picks token zero here.
          values[0] = values[1] = 1.0F;
          values[vocab - 1] = std::numeric_limits<float>::infinity();
        }
        if (mode == 4)
          std::fill(values.begin(), values.end(),
                    std::numeric_limits<float>::quiet_NaN());
        const auto penalties = sampler.penalties();
        counts.insert(counts.end(), penalties.begin(), penalties.end());
        batch.offsets[row + 1] = counts.size();
        try {
          expected[row] = sampler.Sample(values);
        } catch (const std::runtime_error&) {
          if (mode != 4)
            throw;
        }
        sampler.Accept((row + 2) % vocab);
      }
      auto device_logits = Allocate<float>(logits.size());
      auto device_counts = Allocate<sampling::TokenPenalty>(counts.size());
      auto partial =
          Allocate<q::PenaltyArgmaxCandidate>(rows * q::kArgmaxParts);
      auto output = Allocate<q::ArgmaxCandidate>(rows);
      CheckHip(hipMemcpy(device_logits.get(), logits.data(),
                         logits.size() * sizeof(float), hipMemcpyHostToDevice),
               "penalty logits");
      CheckHip(
          hipMemcpy(device_counts.get(), counts.data(),
                    counts.size() * sizeof(counts[0]), hipMemcpyHostToDevice),
          "penalty histories");
      batch.penalties = device_counts.get();
      q::PenalizedArgmax(device_logits.get(), batch, config.repeat_penalty,
                         config.frequency_penalty, config.presence_penalty,
                         partial.get(), output.get(), rows, vocab, nullptr,
                         stride);
      std::vector<q::ArgmaxCandidate> actual(rows);
      CheckHip(hipMemcpy(actual.data(), output.get(), rows * sizeof(actual[0]),
                         hipMemcpyDeviceToHost),
               "penalty predictions");
      for (unsigned row = 0; row < rows; ++row) {
        if (actual[row].index != expected[row] ||
            (expected[row] < 0 && std::isfinite(actual[row].value)))
          throw std::runtime_error("penalty argmax differs from CPU: vocab=" +
                                   std::to_string(vocab) +
                                   " row=" + std::to_string(row) +
                                   " mode=" + std::to_string(mode));
      }
      if (padding && mode == 0) {
        // Physical padding has the largest logit in every row.
        auto ids = Allocate<std::uint32_t>(rows);
        const auto scratch_size = 2 * rows * ((vocab - 1) / 4096 + 1);
        auto scratch = Allocate<float>(scratch_size);
        gufo::hip::LaunchBatchedGPUArgmax(device_logits.get(), ids.get(), rows,
                                          vocab, {scratch.get(), scratch_size},
                                          nullptr, stride);
        std::vector<std::uint32_t> greedy(rows);
        CheckHip(hipMemcpy(greedy.data(), ids.get(), rows * sizeof(greedy[0]),
                           hipMemcpyDeviceToHost),
                 "padded greedy predictions");
        for (unsigned row = 0; row < rows; ++row) {
          const auto values =
              std::span(logits).subspan(std::size_t(row) * stride, vocab);
          if (greedy[row] != gufo::sampling::SamplerState{}.Sample(values))
            throw std::runtime_error("padded greedy argmax differs from CPU");
        }
      }
      std::vector<float> retained(logits.size());
      CheckHip(
          hipMemcpy(retained.data(), device_logits.get(),
                    retained.size() * sizeof(float), hipMemcpyDeviceToHost),
          "retained logits");
      if (!std::equal(retained.begin(), retained.end(), logits.begin(),
                      [](float a, float b) {
                        return a == b || (std::isnan(a) && std::isnan(b));
                      }))
        throw std::runtime_error("penalty selection modified frontier logits");
    }
  }
  std::cout << "penalty argmax CPU exact: vocab=" << vocab << " widths=1..7\n";
}

void CheckArgmax(std::uint32_t vocab, unsigned padding = 0) {
  constexpr std::uint32_t rows = 10;
  constexpr std::int32_t guard = -1234567;
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  std::vector<float> logits(static_cast<std::size_t>(rows) * vocab);
  for (std::uint32_t t = 0; t < rows; ++t) {
    float* row = logits.data() + static_cast<std::size_t>(t) * vocab;
    for (std::uint32_t i = 0; i < vocab; ++i) {
      row[i] = -static_cast<float>((i * 7919U + t * 31U) % 65521U);
    }
    switch (t) {
      case 0:
        row[vocab - 1] = 10.0F;
        break;
      case 1:
        row[0] = row[vocab - 1] = 10.0F;
        break;
      case 2:
        row[vocab / 3] = row[vocab - 1] = inf;
        break;
      case 3:
        std::fill_n(row, vocab, -inf);
        break;
      case 4:
        row[0] = nan;
        break;
      case 5:
        row[vocab - 1] = nan;
        row[vocab / 2] = 10.0F;
        break;
      case 6:
        std::fill_n(row, vocab, nan);
        break;
      case 7:
        for (std::uint32_t i = 0; i < vocab; ++i)
          row[i] = i % 2 ? 0.0F : -0.0F;
        break;
      case 8:
        row[vocab / 2] = row[vocab - 1] = 10.0F;
        break;
      default:
        break;
    }
  }
  auto device_logits = Allocate<float>(logits.size());
  auto scratch = Allocate<q::ArgmaxCandidate>(rows * q::kArgmaxParts);
  auto output = Allocate<std::int32_t>(rows + 2);
  const auto greedy_scratch_size = 2 * rows * ((vocab - 1) / 4096 + 1);
  auto greedy_scratch = Allocate<float>(greedy_scratch_size);
  auto greedy_ids = Allocate<std::uint32_t>(rows);
  auto greedy_output = Allocate<q::ArgmaxCandidate>(rows + 2);
  std::vector<q::ArgmaxCandidate> predictions(rows + 2, {-1234567.0F, guard});
  std::vector<std::int32_t> actual(rows + 2, guard);
  CheckHip(hipMemcpy(output.get(), actual.data(),
                     actual.size() * sizeof(actual[0]), hipMemcpyHostToDevice),
           "initialize output");
  CheckHip(hipMemcpy(greedy_output.get(), predictions.data(),
                     predictions.size() * sizeof(predictions[0]),
                     hipMemcpyHostToDevice),
           "initialize greedy output");
  // Reuse the captured selection with changed logits, as the draft executor
  // does.
  hipStream_t stream = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphExec_t executable = nullptr;
  CheckHip(hipStreamCreate(&stream), "create stream");
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
           "capture");
  q::Argmax(device_logits.get(), scratch.get(), output.get() + 1, rows,
            vocab - padding, stream, vocab);
  gufo::hip::LaunchBatchedGPUArgmax(
      device_logits.get(), greedy_ids.get(), rows, vocab,
      {greedy_scratch.get(), greedy_scratch_size}, stream);
  q::GatherArgmaxCandidates(device_logits.get(), greedy_ids.get(),
                            greedy_output.get() + 1, rows, vocab, stream);
  CheckHip(hipStreamEndCapture(stream, &graph), "finish capture");
  CheckHip(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
           "instantiate");
  for (int replay = 0; replay < 2; ++replay) {
    CheckHip(hipMemcpyAsync(device_logits.get(), logits.data(),
                            logits.size() * sizeof(float),
                            hipMemcpyHostToDevice, stream),
             "upload logits");
    CheckHip(hipGraphLaunch(executable, stream), "select");
    CheckHip(hipMemcpyAsync(actual.data(), output.get(),
                            actual.size() * sizeof(actual[0]),
                            hipMemcpyDeviceToHost, stream),
             "download tokens");
    CheckHip(hipMemcpyAsync(predictions.data(), greedy_output.get(),
                            predictions.size() * sizeof(predictions[0]),
                            hipMemcpyDeviceToHost, stream),
             "download greedy predictions");
    CheckHip(hipStreamSynchronize(stream), "synchronize");
    if (actual.front() != guard || actual.back() != guard) {
      throw std::runtime_error("argmax overwrote output guard");
    }
    if (predictions.front().index != guard ||
        predictions.back().index != guard ||
        predictions.front().value != -1234567.0F ||
        predictions.back().value != -1234567.0F)
      throw std::runtime_error("greedy argmax overwrote output guard");
    for (std::uint32_t t = 0; t < rows; ++t) {
      const float* row = logits.data() + static_cast<std::size_t>(t) * vocab;
      const auto expected = static_cast<std::int32_t>(
          std::max_element(row, row + vocab - padding) - row);
      if (actual[t + 1] != expected) {
        throw std::runtime_error(
            "argmax mismatch: vocab=" + std::to_string(vocab) + " row=" +
            std::to_string(t) + " expected=" + std::to_string(expected) +
            " actual=" + std::to_string(actual[t + 1]));
      }
      const auto& prediction = predictions[t + 1];
      gufo::sampling::SamplerState sampler;
      std::uint32_t greedy = 0;
      bool finite = true;
      try {
        greedy = sampler.Sample({row, vocab});
      } catch (const std::runtime_error&) {
        finite = false;
      }
      if (!finite) {
        if (std::isfinite(prediction.value))
          throw std::runtime_error("greedy argmax accepted nonfinite row");
      } else if (prediction.index != static_cast<std::int32_t>(greedy) ||
                 prediction.value != row[greedy]) {
        throw std::runtime_error(
            "greedy argmax disagrees with sampler: vocab=" +
            std::to_string(vocab) + " row=" + std::to_string(t));
      }
    }
    std::reverse(logits.begin(), logits.end());
  }
  CheckHip(hipGraphExecDestroy(executable), "destroy executable");
  CheckHip(hipGraphDestroy(graph), "destroy graph");
  CheckHip(hipStreamDestroy(stream), "destroy stream");
  std::cout << "MTP argmax vocab=" << vocab
            << ": CPU oracle and graph replay passed\n";
}

void CheckCandidates(std::uint32_t vocab) {
  constexpr auto kCandidates = gufo::models::qwen4exp::kMtpCandidates;
  const auto workspace_size = q::MtpCandidateWorkspaceSize(vocab);
  auto device_ids = Allocate<std::uint32_t>(workspace_size + 2);
  auto scratch_ids = Allocate<std::uint32_t>(workspace_size + 2);
  // Match the executor's packed result: selection consumes the input IDs
  // before the final scores overwrite unused selection workspace.
  auto* device_scores =
      reinterpret_cast<float*>(device_ids.get() + 1 + kCandidates);
  auto device_logits = Allocate<float>(vocab);
  std::vector<float> logits(vocab);
  std::vector<std::uint32_t> expected(vocab);
  const auto count = std::min<std::size_t>(vocab, kCandidates);
  const auto result_count = std::min<std::size_t>(vocab, kCandidates);
  std::vector<float> scores(result_count);
  std::vector<std::uint32_t> ids(workspace_size + 2, UINT32_MAX);
  CheckHip(hipMemcpy(device_ids.get(), ids.data(), ids.size() * 4,
                     hipMemcpyHostToDevice),
           "candidate ID guards");
  CheckHip(hipMemcpy(scratch_ids.get(), ids.data(), ids.size() * 4,
                     hipMemcpyHostToDevice),
           "candidate scratch guards");
  hipStream_t stream = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphExec_t executable = nullptr;
  CheckHip(hipStreamCreate(&stream), "candidate stream");
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
           "candidate capture");
  q::MtpTopCandidates(device_logits.get(), device_ids.get() + 1,
                      scratch_ids.get() + 1, device_scores, vocab, stream);
  CheckHip(hipStreamEndCapture(stream, &graph), "candidate capture end");
  CheckHip(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
           "candidate graph");

  const auto score = [&](std::uint32_t id) {
    return std::isfinite(logits[id]) ? logits[id]
                                     : -std::numeric_limits<float>::infinity();
  };
  const auto better = [&](auto a, auto b) {
    return score(a) == score(b) ? a < b : score(a) > score(b);
  };
  for (unsigned mode = 0; mode < 4; ++mode) {
    for (std::uint32_t i = 0; i < vocab; ++i) {
      logits[i] = mode == 0   ? static_cast<float>((i * 7919U) % 257)
                  : mode == 1 ? (i % 2 ? 0.0F : -0.0F)
                  : mode == 2 ? std::numeric_limits<float>::quiet_NaN()
                              : (i >= vocab - count ? 10.0F : -100.0F);
    }
    if (mode == 0) {
      logits[0] = std::numeric_limits<float>::infinity();
      logits[vocab - 1] = std::numeric_limits<float>::quiet_NaN();
    }
    std::iota(expected.begin(), expected.end(), 0);
    std::sort(expected.begin(), expected.end(), better);
    CheckHip(hipMemcpyAsync(device_logits.get(), logits.data(), vocab * 4,
                            hipMemcpyHostToDevice, stream),
             "candidate upload");
    CheckHip(hipGraphLaunch(executable, stream), "candidate replay");
    CheckHip(hipMemcpyAsync(ids.data(), device_ids.get(), ids.size() * 4,
                            hipMemcpyDeviceToHost, stream),
             "candidate IDs");
    CheckHip(hipStreamSynchronize(stream), "candidate synchronization");
    if (ids.front() != UINT32_MAX || ids.back() != UINT32_MAX)
      throw std::runtime_error("MTP candidate ID guard changed");
    for (std::size_t i = 0; i < count; ++i)
      if (ids[i + 1] != expected[i])
        throw std::runtime_error("MTP candidate IDs disagree with CPU");

    CheckHip(hipMemcpyAsync(scores.data(), device_scores, scores.size() * 4,
                            hipMemcpyDeviceToHost, stream),
             "candidate scores");
    CheckHip(hipStreamSynchronize(stream), "rescoring synchronization");
    if (ids.front() != UINT32_MAX || ids.back() != UINT32_MAX)
      throw std::runtime_error("MTP candidate output guard changed");
    for (std::size_t i = 0; i < result_count; ++i) {
      if (ids[i + 1] != expected[i] || scores[i] != score(expected[i]))
        throw std::runtime_error(
            "MTP candidate scores disagree with CPU: mode=" +
            std::to_string(mode) + " rank=" + std::to_string(i) + " ID=" +
            std::to_string(ids[i + 1]) + "/" + std::to_string(expected[i]) +
            " score=" + std::to_string(scores[i]) + "/" +
            std::to_string(score(expected[i])));
    }
    CheckHip(hipMemcpy(ids.data(), scratch_ids.get(), ids.size() * 4,
                       hipMemcpyDeviceToHost),
             "candidate scratch download");
    if (ids.front() != UINT32_MAX || ids.back() != UINT32_MAX)
      throw std::runtime_error("MTP candidate scratch guard changed");
  }

  CheckHip(hipGraphExecDestroy(executable), "candidate graph destroy");
  CheckHip(hipGraphDestroy(graph), "candidate source graph destroy");
  CheckHip(hipStreamDestroy(stream), "candidate stream destroy");
  std::cout << "MTP candidates vocab=" << vocab
            << ": exact ordering, ties, guards and graph replay passed\n";
}

void CheckRemapDraftIds() {
  constexpr std::uint32_t prefix = 8, table_rows = 4;
  constexpr std::int32_t beyond = 0x7EADBEEF;
  // The table's rows (one empty slot), then memory the table does not own.
  std::vector<std::int32_t> table{100, -1, 102, 103};
  table.resize(table_rows + 60, beyond);
  const std::vector<std::uint32_t> input{
      UINT32_MAX - 1, 0,          prefix - 1,  prefix,    prefix + 1,
      prefix + 3,     prefix + 4, prefix + 63, INT32_MAX, UINT32_MAX - 1};
  const std::vector<std::uint32_t> expected{
      UINT32_MAX - 1, 0,          prefix - 1, 100,           UINT32_MAX, 103,
      UINT32_MAX,     UINT32_MAX, UINT32_MAX, UINT32_MAX - 1};
  auto device_table = Allocate<std::int32_t>(table.size());
  auto device_ids = Allocate<std::uint32_t>(input.size());
  CheckHip(hipMemcpy(device_table.get(), table.data(), table.size() * 4,
                     hipMemcpyHostToDevice),
           "draft table upload");
  CheckHip(hipMemcpy(device_ids.get(), input.data(), input.size() * 4,
                     hipMemcpyHostToDevice),
           "draft ID upload");
  // The first and last IDs are guards outside n.
  q::RemapDraftIds(device_ids.get() + 1,
                   static_cast<std::uint32_t>(input.size() - 2), prefix,
                   device_table.get(), table_rows, nullptr);
  std::vector<std::uint32_t> actual(input.size());
  CheckHip(hipMemcpy(actual.data(), device_ids.get(), actual.size() * 4,
                     hipMemcpyDeviceToHost),
           "draft ID download");
  for (std::size_t i = 0; i < actual.size(); ++i)
    if (actual[i] != expected[i])
      throw std::runtime_error(
          "draft ID remap: input=" + std::to_string(input[i]) + " expected=" +
          std::to_string(expected[i]) + " actual=" + std::to_string(actual[i]));
  std::cout << "Draft ID remap: table rows, empty slots and rows past the "
               "table passed\n";
}

// ScoreLogprobs against sampling::CollectLogprobs' FP64 reduction: rows of
// mixed magnitude within 1e-5, and rows CollectLogprobs refuses (NaN, +inf,
// all -inf) or an out-of-range target flagged non-finite.
void CheckScoreLogprobs(std::uint32_t vocab) {
  namespace sampling = gufo::sampling;
  constexpr std::uint32_t kRows = 7;
  std::vector<float> logits(std::size_t{kRows} * vocab);
  std::vector<std::int32_t> targets(kRows);
  std::uint64_t state = 0x9e3779b97f4a7c15ULL ^ vocab;
  const auto next = [&] {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>((state >> 40) & 0xFFFFFF) / 16777216.0F;
  };
  for (std::uint32_t r = 0; r < kRows; ++r) {
    auto row = std::span(logits).subspan(std::size_t{r} * vocab, vocab);
    const float scale = r == 0 ? 0.0F : r == 1 ? 40.0F : 8.0F;
    for (auto& value : row)
      value = scale * (next() - 0.5F) - (r == 2 ? 30.0F : 0.0F);
    targets[r] = static_cast<std::int32_t>((r * 7919U) % vocab);
  }
  // Refused rows: NaN, +inf, every value -inf, and a target past the vocab.
  logits[std::size_t{3} * vocab + vocab / 2] =
      std::numeric_limits<float>::quiet_NaN();
  logits[std::size_t{4} * vocab] = std::numeric_limits<float>::infinity();
  std::fill_n(logits.begin() + std::size_t{5} * vocab, vocab,
              -std::numeric_limits<float>::infinity());
  targets[6] = static_cast<std::int32_t>(vocab);
  auto device_logits = Allocate<float>(logits.size());
  auto device_targets = Allocate<std::int32_t>(kRows);
  auto device_out = Allocate<q::ScoredLogprob>(kRows);
  CheckHip(hipMemcpy(device_logits.get(), logits.data(),
                     logits.size() * sizeof(float), hipMemcpyHostToDevice),
           "score logits");
  CheckHip(hipMemcpy(device_targets.get(), targets.data(),
                     kRows * sizeof(std::int32_t), hipMemcpyHostToDevice),
           "score targets");
  q::ScoreLogprobs(device_logits.get(), device_targets.get(), device_out.get(),
                   kRows, vocab, nullptr);
  std::vector<q::ScoredLogprob> actual(kRows);
  CheckHip(hipMemcpy(actual.data(), device_out.get(),
                     kRows * sizeof(q::ScoredLogprob), hipMemcpyDeviceToHost),
           "score results");
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const bool refused = r >= 3;
    if ((actual[r].nonfinite != 0) != refused)
      throw std::runtime_error("score row " + std::to_string(r) +
                               ": wrong non-finite flag");
    if (refused)
      continue;
    const auto expected = sampling::CollectLogprobs(
        std::span<const float>(logits).subspan(std::size_t{r} * vocab, vocab),
        static_cast<sampling::TokenId>(targets[r]), 0U);
    const double error =
        std::abs(actual[r].logprob - expected->selected.logprob);
    if (!(error <= 1e-5))
      throw std::runtime_error("score row " + std::to_string(r) +
                               ": expected " +
                               std::to_string(expected->selected.logprob) +
                               " actual " + std::to_string(actual[r].logprob));
  }
  std::cout << "Score log-softmax vocab=" << vocab << " passed\n";
}

// Deterministic values in [-1, 1).
struct DraftRandom {
  std::uint64_t state;
  float Next() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>(state >> 40) / static_cast<float>(1 << 23) - 1.0F;
  }
};

// Decode the GPU and CPU Q4_K blocks and compare their reconstruction
// errors against the source Q8_0 weights in F32, one 32-weight group at a time.
void CheckQ8_0DraftCopy() {
  namespace q4k = gufo::hip::ggml::q4k;
  constexpr std::uint32_t kRows = 97, kCols = 2560;
  constexpr std::size_t kQ8Block = 34;
  constexpr std::size_t kBlocks = std::size_t{kRows} * kCols / 32;
  std::vector<std::uint8_t> q8(kBlocks * kQ8Block);
  DraftRandom random{3};
  for (std::size_t b = 0; b < kBlocks; ++b) {
    std::uint8_t* block = q8.data() + b * kQ8Block;
    // Scales over several binades, a zero block and a few all-max blocks.
    const float d =
        b % 41 == 7 ? 0.0F : std::ldexp(1.0F, static_cast<int>(b % 9) - 14);
    const std::uint16_t h = q4k::HalfBits(d);
    block[0] = static_cast<std::uint8_t>(h & 0xFF);
    block[1] = static_cast<std::uint8_t>(h >> 8);
    for (int i = 0; i < 32; ++i) {
      int code = static_cast<int>(random.Next() * 127.0F);
      if (b % 53 == 11)
        code = i % 2 == 0 ? 127 : -127;
      if (b % 29 == 5)
        code = std::abs(code);  // all positive: a nonzero minimum
      block[2 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(code));
    }
  }
  constexpr std::size_t count = kBlocks / 8;
  auto device_q8 = Allocate<std::uint8_t>(q8.size());
  auto device_q4k = Allocate<q4k::Block>(count);
  CheckHip(
      hipMemcpy(device_q8.get(), q8.data(), q8.size(), hipMemcpyHostToDevice),
      "Q8_0 head upload");
  q::QuantizeQ8_0ToQ4K(device_q8.get(), device_q4k.get(), kRows, kCols,
                       nullptr);
  std::vector<q4k::Block> actual(count);
  CheckHip(hipMemcpy(actual.data(), device_q4k.get(),
                     actual.size() * sizeof(q4k::Block), hipMemcpyDeviceToHost),
           "Q4_K copy download");
  for (std::size_t sb = 0; sb < actual.size(); ++sb) {
    float source[256], gpu[256], cpu[256];
    q4k::Block reference{};
    gufo::quant::Dequantize(gufo::core::GgmlType::kQ8_0,
                            q8.data() + sb * 8 * kQ8Block, source, 256);
    q4k::QuantizeSuperblock(source, 1, &reference);
    gufo::quant::Dequantize(gufo::core::GgmlType::kQ4_K, &reference, cpu, 256);
    gufo::quant::Dequantize(gufo::core::GgmlType::kQ4_K, &actual[sb], gpu, 256);
    for (unsigned first = 0; first < 256; first += 32) {
      float gpu_error = 0, cpu_error = 0;
      for (unsigned i = first; i < first + 32; ++i) {
        const float a = gpu[i] - source[i], b = cpu[i] - source[i];
        gpu_error = std::fma(a, a, gpu_error);
        cpu_error = std::fma(b, b, cpu_error);
      }
      if (!(gpu_error <= cpu_error))
        throw std::runtime_error(
            "Q8_0 -> Q4_K group reconstruction error exceeds CPU at "
            "superblock " +
            std::to_string(sb));
    }
  }
  std::cout << "Q8_0 -> Q4_K F32 reconstruction checked for " << actual.size()
            << " superblocks\n";
}

// Check the greedy projection and all retained logits against decoded CPU
// weights.
void CheckDraftSketch() {
  namespace q4k = gufo::hip::ggml::q4k;
  constexpr std::uint32_t kRows = 4133, kCols = 2560;  // ragged row count
  constexpr std::uint32_t kPerRow = kCols / 256;
  constexpr std::uint32_t kGroups = kRows * (kCols / 32);
  std::vector<q4k::Block> weights(std::size_t{kRows} * kPerRow);
  DraftRandom random{19};
  std::vector<float> row(kCols);
  for (std::uint32_t r = 0; r < kRows; ++r) {
    // Row norms vary like a head's; a few rows are zero.
    const float scale = r % 397 == 5 ? 0.0F : 0.03F + 0.04F * (r % 7) / 6.0F;
    for (auto& v : row)
      v = random.Next() * scale;
    for (std::uint32_t s = 0; s < kPerRow; ++s)
      q4k::QuantizeSuperblock(row.data() + 256 * s, 1,
                              &weights[std::size_t{r} * kPerRow + s]);
  }
  auto device_w = Allocate<q4k::Block>(weights.size() + 32);
  CheckHip(
      hipMemset(device_w.get(), 0, (weights.size() + 32) * sizeof(q4k::Block)),
      "Q4_K head clear");
  CheckHip(
      hipMemcpy(device_w.get(), weights.data(),
                weights.size() * sizeof(q4k::Block), hipMemcpyHostToDevice),
      "Q4_K head upload");
  auto codes = Allocate<q::DraftSketchGroup>(kGroups);
  auto scales = Allocate<std::uint8_t>(kGroups);
  auto row_scales = Allocate<float>(kRows);
  auto counters = Allocate<std::uint32_t>(1);
  CheckHip(hipMemset(counters.get(), 0xff, sizeof(std::uint32_t)),
           "sketch counters clear");
  q::SketchQ4K(device_w.get(), codes.get(), scales.get(), row_scales.get(),
               kRows, kCols, nullptr);
  constexpr int kInputs = 12, kBatch = 6;  // two 4-token planes
  auto device_x = Allocate<float>(std::size_t{kInputs} * kCols);
  auto dense = Allocate<float>(std::size_t{kInputs} * kRows);
  auto batched = Allocate<float>(std::size_t{kInputs} * kRows);
  auto sketched = Allocate<float>(kRows);
  std::vector<float> x(std::size_t{kInputs} * kCols);
  for (int i = 0; i < kInputs; ++i)
    for (std::uint32_t k = 0; k < kCols; ++k)
      x[static_cast<std::size_t>(i) * kCols + k] =
          random.Next() * (2.0F + static_cast<float>(i % 4));
  CheckHip(hipMemcpy(device_x.get(), x.data(), x.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "sketch inputs upload");
  constexpr auto type = gufo::core::GgmlType::kQ4_K;
  const auto project = [&](int first, unsigned count, float* out) {
    if (!gufo::hip::ggml::ProjectRows(type, device_w.get(),
                                      device_x.get() + size_t(first) * kCols,
                                      out + size_t(first) * kRows, count, kRows,
                                      kCols, kCols, kRows, nullptr))
      throw std::runtime_error("dense Q4_K projection failed");
  };
  for (int i = 0; i < kInputs; ++i)
    project(i, 1, dense.get());
  for (int i = 0; i < kInputs; i += kBatch)
    project(i, kBatch, batched.get());
  std::vector<float> expected(std::size_t{kInputs} * kRows);
  std::vector<float> rows_batched(expected.size());
  CheckHip(hipMemcpy(expected.data(), dense.get(),
                     expected.size() * sizeof(float), hipMemcpyDeviceToHost),
           "dense logits download");
  CheckHip(
      hipMemcpy(rows_batched.data(), batched.get(),
                rows_batched.size() * sizeof(float), hipMemcpyDeviceToHost),
      "batched logits download");
  std::vector<float> reference(expected.size());
  std::vector<double> bound(expected.size());
  std::vector<float> decoded(kCols);
  for (unsigned r = 0; r < kRows; ++r) {
    gufo::quant::Dequantize(type, weights.data() + size_t(r) * kPerRow,
                            decoded.data(), kCols);
    for (int t = 0; t < kInputs; ++t) {
      float dot = 0;
      double magnitude = 0;
      for (unsigned c = 0; c < kCols; ++c) {
        const float v = x[size_t(t) * kCols + c];
        dot = std::fma(decoded[c], v, dot);
        magnitude += std::abs(double(decoded[c]) * v);
      }
      const auto i = size_t(t) * kRows + r;
      reference[i] = dot;
      bound[i] =
          (kCols / 16 + 1) * std::numeric_limits<float>::epsilon() * magnitude;
      for (const float result : {expected[i], rows_batched[i]})
        if (!std::isfinite(result) || std::abs(double(result) - dot) > bound[i])
          throw std::runtime_error("dense Q4_K logit differs from F32");
    }
  }
  std::size_t rescored_total = 0;
  for (int i = 0; i < kInputs; ++i) {
    if (::gufo::hip::ggml::SketchRows(
            codes.get(), scales.get(), row_scales.get(), device_w.get(),
            device_x.get() + static_cast<std::size_t>(i) * kCols,
            sketched.get(), counters.get(), kRows, kCols, 10.0F, nullptr) != 0)
      throw std::runtime_error("sketch draft head failed");
    std::vector<float> actual(kRows);
    std::uint32_t maximum = 1;
    CheckHip(hipMemcpy(actual.data(), sketched.get(), kRows * sizeof(float),
                       hipMemcpyDeviceToHost),
             "sketch logits download");
    CheckHip(hipMemcpy(&maximum, counters.get(), sizeof(maximum),
                       hipMemcpyDeviceToHost),
             "sketch counters download");
    if (maximum != 0)
      throw std::runtime_error("sketch counters are not zero after a launch");
    const auto want = std::span(reference).subspan(
        static_cast<std::size_t>(i) * kRows, kRows);
    std::uint32_t best_dense = 0, best_sketch = 0;
    std::size_t rescored = 0;
    for (std::uint32_t r = 0; r < kRows; ++r) {
      if (want[r] > want[best_dense])
        best_dense = r;
      if (actual[r] > actual[best_sketch])
        best_sketch = r;
      if (std::isfinite(actual[r])) {
        ++rescored;
        if (std::abs(double(actual[r]) - want[r]) >
            bound[size_t(i) * kRows + r])
          throw std::runtime_error("sketch row " + std::to_string(r) +
                                   " differs from the CPU Q4_K logit");
      } else if (actual[r] != -std::numeric_limits<float>::infinity()) {
        throw std::runtime_error("an unscored sketch row is not -infinity");
      }
    }
    if (best_dense != best_sketch)
      throw std::runtime_error("sketch argmax " + std::to_string(best_sketch) +
                               " differs from the dense argmax " +
                               std::to_string(best_dense));
    if (rescored == 0 || rescored == kRows)
      throw std::runtime_error("sketch margin rescored " +
                               std::to_string(rescored) + " of " +
                               std::to_string(kRows) + " rows");
    rescored_total += rescored;
  }
  std::cout << "Draft head sketch: argmax and rescored rows match the CPU "
               "Q4_K head over "
            << kInputs << " inputs (" << rescored_total / kInputs
            << " rows rescored on average), counters cleared\n";
}

}  // namespace

int main() {
  try {
    CheckQ8_0DraftCopy();
    CheckDraftSketch();
    CheckRemapDraftIds();
    CheckScoreLogprobs(257);
    CheckScoreLogprobs(248320);
    CheckPenaltyArgmax(257);
    CheckPenaltyArgmax(4099, 5);
    CheckPenaltyArgmax(248320);
    CheckArgmax(1);
    CheckArgmax(257);
    CheckArgmax(4099, 5);
    CheckArgmax(248320, 243);
    CheckArgmax(248320);
    CheckHip(gufo::hip::PrepareBatchedGPUArgmax(), "prepare MTP argmax");
    CheckArgmax(248320);
    for (const unsigned vocab :
         {1, 63, 64, 65, 255, 256, 257, 1024, 1025, 16385, 248320}) {
      CheckCandidates(vocab);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
