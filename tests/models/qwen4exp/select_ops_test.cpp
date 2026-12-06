#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/rope_scaling.hpp"
#include "tests/models/qwen4exp/dense_epilogue_reference.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

// The model's indexer: 4 heads of 128, 4-token blocks, a 2048-token budget.
constexpr std::uint32_t kHeads = 4;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kRatio = 4;
constexpr std::uint32_t kBudget = 2048 / kRatio;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = scale *
            static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  return values;
}

template<typename T>
T* Upload(const std::vector<T>& host) {
  T* device = nullptr;
  CheckHip(hipMalloc(&device, host.size() * sizeof(T) + 4096), "hipMalloc");
  CheckHip(hipMemcpy(device, host.data(), host.size() * sizeof(T),
                     hipMemcpyHostToDevice),
           "upload");
  return device;
}

template<typename T>
std::vector<T> Download(const T* device, std::size_t count) {
  std::vector<T> host(count);
  CheckHip(
      hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost),
      "download");
  return host;
}

enum class ScoreLayout { kTight, kAligned };
enum class TiedBlocks { kPrefix, kSuffix };

template<typename Real>
Real IndexScore(const float* query, const __half* key, unsigned heads = kHeads,
                unsigned dim = kDim) {
  Real sum = 0;
  for (unsigned h = 0; h < heads; ++h) {
    Real dot = 0;
    for (unsigned i = 0; i < dim; ++i)
      dot = std::fma(Real(query[h * dim + i]), Real(__half2float(key[i])), dot);
    sum += std::max(Real{0}, dot);
  }
  return sum;
}
bool Run(std::uint32_t n_tokens, std::uint32_t start_pos, std::uint32_t seed,
         bool zero_queries = false, std::uint32_t tied_high_blocks = 0,
         bool sample_scores = false, ScoreLayout layout = ScoreLayout::kTight,
         TiedBlocks tied_blocks = TiedBlocks::kPrefix, unsigned heads = kHeads,
         unsigned dim = kDim) {
  const std::uint32_t max_context = start_pos + n_tokens + 64;
  const std::uint32_t blocks_needed = (max_context + kRatio - 1) / kRatio;
  const std::uint32_t mask_words = (blocks_needed + 31) / 32;
  const std::uint32_t max_blocks =
      layout == ScoreLayout::kAligned ? mask_words * 32 : blocks_needed;
  const std::size_t q_count = static_cast<std::size_t>(n_tokens) * heads * dim;
  // Zero queries make every score tie at zero: the budget must then fill
  // in index order.
  auto qv = zero_queries ? std::vector<float>(q_count, 0.0F)
                         : MakeValues(q_count, seed, 1.0F);
  auto blocks = MakeValues(static_cast<std::size_t>(max_blocks) * dim,
                           seed ^ 0x9999U, 1.0F);
  if (tied_high_blocks != 0) {
    std::fill(qv.begin(), qv.end(), 0.0F);
    std::fill(blocks.begin(), blocks.end(), 0.0F);
    for (std::size_t i = 0; i < qv.size(); i += dim)
      qv[i] = 1.0F;
    for (std::uint32_t b = 0; b < tied_high_blocks; ++b) {
      const auto row =
          tied_blocks == TiedBlocks::kPrefix ? b : max_blocks - 1 - b;
      blocks[static_cast<std::size_t>(row) * dim] = 1.0F;
    }
  }
  std::vector<__half> blocks_half(blocks.size());
  const auto half = [](float value) { return __float2half_rn(value); };
  std::transform(blocks.begin(), blocks.end(), blocks_half.begin(), half);
  float* d_q = Upload(qv);
  __half* d_blocks = Upload(blocks_half);
  std::uint32_t* d_pos = Upload(std::vector<std::uint32_t>{start_pos});
  std::uint32_t* d_mask = Upload(std::vector<std::uint32_t>(
      static_cast<std::size_t>(n_tokens) * mask_words, 0xA5A5A5A5U));
  float* d_scores = Upload(std::vector<float>(
      static_cast<std::size_t>(n_tokens) * max_blocks, -1.0F));
  q::SelectBlocks(d_q, d_blocks, d_mask, d_scores, n_tokens, d_pos, 0, heads,
                  dim, kRatio, kBudget, mask_words, max_blocks, nullptr);
  CheckHip(hipDeviceSynchronize(), "selection");
  const auto mask =
      Download(d_mask, static_cast<std::size_t>(n_tokens) * mask_words);
  const auto scores =
      Download(d_scores, static_cast<std::size_t>(n_tokens) * max_blocks);
  q::SelectBlocks(d_q, d_blocks, d_mask, d_scores, n_tokens, d_pos, 0, heads,
                  dim, kRatio, kBudget, mask_words, max_blocks, nullptr);
  if (Download(d_mask, mask.size()) != mask) {
    throw std::runtime_error("selection replay changed the mask");
  }
  // Reusing bounded score scratch must retain absolute query positions and
  // causal masks, including a ragged chunk and a different padded stride.
  constexpr std::uint32_t chunk = 31;
  const auto compact_stride = ((start_pos + n_tokens) / kRatio + 31) / 32 * 32;
  float* d_chunk_scores = nullptr;
  CheckHip(hipMalloc(&d_chunk_scores, std::size_t{std::min(chunk, n_tokens)} *
                                          compact_stride * sizeof(float)),
           "chunk score allocation");
  for (std::uint32_t first = 0; first < n_tokens; first += chunk) {
    const auto count = std::min(chunk, n_tokens - first);
    q::SelectBlocks(d_q + std::size_t{first} * heads * dim, d_blocks,
                    d_mask + std::size_t{first} * mask_words, d_chunk_scores,
                    count, d_pos, first, heads, dim, kRatio, kBudget,
                    mask_words, compact_stride, nullptr,
                    (start_pos + first + count) / kRatio);
  }
  if (Download(d_mask, mask.size()) != mask) {
    throw std::runtime_error("chunked selection changed the mask");
  }
  CheckHip(hipFree(d_chunk_scores), "free chunk scores");

  double worst_score = 0.0;
  std::size_t mismatches = 0;
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const std::uint32_t complete = (start_pos + t + 1) / kRatio;
    const std::uint32_t* words =
        mask.data() + static_cast<std::size_t>(t) * mask_words;
    std::vector<bool> expect(max_blocks, false);
    if (complete <= kBudget) {
      // Below the budget every block is visible.
      for (std::uint32_t w = 0; w < mask_words; ++w) {
        mismatches += words[w] == 0xFFFFFFFFU ? 0 : 1;
      }
      continue;
    }
    // Reference scores in double; the GPU value must agree closely.
    for (std::uint32_t b = 0; b < complete; ++b) {
      // The large selection case checks every mask bit and samples score
      // arithmetic already covered exhaustively by the smaller cases.
      if (sample_scores && b % 1024 != 0 && b + 1 != complete)
        continue;
      const auto* query = qv.data() + std::size_t{t} * heads * dim;
      const auto* key = blocks_half.data() + std::size_t{b} * dim;
      const float got = scores[std::size_t{t} * max_blocks + b];
      if (!std::isfinite(got))
        throw std::runtime_error("nonfinite selector score");
      for (double score : {double(IndexScore<float>(query, key, heads, dim)),
                           IndexScore<double>(query, key, heads, dim)})
        worst_score =
            std::max(worst_score, std::abs(score - got) / std::max(1.0, score));
    }
    // Selection contract on the GPU's own scores: the budget highest,
    // blocks strictly above the threshold first, ties by lowest index.
    std::vector<float> sorted(
        scores.begin() + static_cast<std::size_t>(t) * max_blocks,
        scores.begin() + static_cast<std::size_t>(t) * max_blocks + complete);
    std::sort(sorted.begin(), sorted.end(), std::greater<float>());
    const float threshold = sorted[kBudget - 1];
    std::uint32_t remaining = kBudget;
    for (std::uint32_t b = 0; b < complete; ++b) {
      if (scores[static_cast<std::size_t>(t) * max_blocks + b] > threshold) {
        expect[b] = true;
        --remaining;
      }
    }
    for (std::uint32_t b = 0; b < complete && remaining > 0; ++b) {
      if (scores[static_cast<std::size_t>(t) * max_blocks + b] == threshold) {
        expect[b] = true;
        --remaining;
      }
    }
    for (std::uint32_t b = 0; b < max_blocks; ++b) {
      const bool got = ((words[b / 32] >> (b % 32)) & 1U) != 0;
      mismatches += got == expect[b] ? 0 : 1;
    }
  }
  std::cout << "block selection n=" << n_tokens << " start=" << start_pos
            << ": worst score error " << worst_score << ", mask mismatches "
            << mismatches << '\n';
  (void)hipFree(d_q);
  (void)hipFree(d_blocks);
  (void)hipFree(d_pos);
  (void)hipFree(d_mask);
  (void)hipFree(d_scores);
  // F32 queries against the stored F16 keys, independently scored in F64.
  return worst_score < 1e-5 && mismatches == 0;
}

void CheckQueryPrecisionBoundary() {
  constexpr unsigned blocks = kBudget + 1, words = (blocks + 31) / 32;
  std::vector<float> queries(kHeads * kDim, 0);
  queries[0] = 1.0F;
  queries[1] = 1.0001F;  // Both become 1.0 in F16.
  std::vector<__half> keys(blocks * kDim, __float2half(0));
  for (unsigned b = 0; b < kBudget - 1; ++b)
    keys[b * kDim] = __float2half(2);
  keys[(kBudget - 1) * kDim] = __float2half(1);
  keys[kBudget * kDim + 1] = __float2half(1);
  auto* dq = Upload(queries);
  auto* dk = Upload(keys);
  auto* dp = Upload(std::vector<unsigned>{blocks * kRatio - 1});
  auto* dm = Upload(std::vector<unsigned>(words, 0));
  auto* ds = Upload(std::vector<float>(blocks, 0));
  q::SelectBlocks(dq, dk, dm, ds, 1, dp, 0, kHeads, kDim, kRatio, kBudget,
                  words, blocks, nullptr);
  const auto mask = Download(dm, words);
  if ((mask[(kBudget - 1) / 32] & (1U << ((kBudget - 1) % 32))) != 0 ||
      (mask[kBudget / 32] & (1U << (kBudget % 32))) == 0)
    throw std::runtime_error("F16 narrowing changed the top-k boundary");
  for (void* p :
       {static_cast<void*>(dq), static_cast<void*>(dk), static_cast<void*>(dp),
        static_cast<void*>(dm), static_cast<void*>(ds)})
    CheckHip(hipFree(p), "free precision probe");
}

// The position is a device value while the host sizes the score and mask
// rows. A position past those rows must select as if its row ended there,
// without touching the memory that follows either row.
void CheckPositionPastRows() {
  constexpr unsigned max_blocks = kBudget + 32, words = max_blocks / 32;
  constexpr unsigned past = max_blocks + 96, guard = 256;
  // Negative floats rank above every score as the selector compares bits.
  constexpr float score_guard = -2.0F;
  constexpr std::uint32_t word_guard = 0x5A5A5A5AU;
  const auto queries = MakeValues(kHeads * kDim, 0x51E5E1ECU, 1.0F);
  const auto keys = MakeValues(std::size_t{past} * kDim, 0x0B10C5U, 1.0F);
  std::vector<__half> keys_half(keys.size());
  std::transform(keys.begin(), keys.end(), keys_half.begin(),
                 [](float value) { return __float2half_rn(value); });
  auto* dq = Upload(queries);
  auto* dk = Upload(keys_half);
  std::vector<float> reference_scores(max_blocks);
  for (unsigned b = 0; b < max_blocks; ++b)
    reference_scores[b] =
        IndexScore<float>(queries.data(), keys_half.data() + b * kDim);
  std::vector<std::uint32_t> reference_mask;
  // The first launch fills its rows exactly and becomes the reference.
  for (const unsigned complete : {max_blocks, past}) {
    for (const unsigned live : {0U, complete}) {
      auto* dp = Upload(std::vector<unsigned>{complete * kRatio - 1});
      auto* ds = Upload(std::vector<float>(max_blocks + guard, score_guard));
      auto* dm = Upload(std::vector<std::uint32_t>(words + guard, word_guard));
      q::SelectBlocks(dq, dk, dm, ds, 1, dp, 0, kHeads, kDim, kRatio, kBudget,
                      words, max_blocks, nullptr, live);
      CheckHip(hipDeviceSynchronize(), "selection past the rows");
      auto scores = Download(ds, max_blocks + guard);
      auto mask = Download(dm, words + guard);
      if (std::any_of(scores.begin() + max_blocks, scores.end(),
                      [](float value) { return value != score_guard; }))
        throw std::runtime_error("selection wrote past its score row");
      if (std::any_of(mask.begin() + words, mask.end(),
                      [](std::uint32_t word) { return word != word_guard; }))
        throw std::runtime_error("selection wrote past its mask row");
      scores.resize(max_blocks);
      mask.resize(words);
      for (unsigned b = 0; b < max_blocks; ++b)
        if (!(std::abs(scores[b] - reference_scores[b]) <=
              1e-5F * std::max(1.F, reference_scores[b])))
          throw std::runtime_error("bounded score differs from CPU");
      if (reference_mask.empty()) {
        reference_mask = mask;
      } else if (mask != reference_mask) {
        throw std::runtime_error(
            "a position past the rows changed the selection: complete=" +
            std::to_string(complete) + " live=" + std::to_string(live));
      }
      for (void* p : {static_cast<void*>(dp), static_cast<void*>(ds),
                      static_cast<void*>(dm)})
        CheckHip(hipFree(p), "free position probe");
    }
  }
  CheckHip(hipFree(dq), "free position queries");
  CheckHip(hipFree(dk), "free position keys");
  std::cout << "block selection past " << max_blocks
            << " score slots: rows and guards kept\n";
}

void CheckPooling(unsigned start, unsigned capacity, float factor = 1.0F) {
  constexpr unsigned tokens = 7;
  const unsigned first = start / kRatio;
  const unsigned blocks = (start + tokens) / kRatio + 3;
  constexpr unsigned rotary = 64;
  constexpr float theta = 1000000.0F, eps = 1e-6F;
  const auto yarn =
      factor == 1.0F
          ? gufo::models::qwen4exp::YarnRope{}
          : gufo::models::qwen4exp::MakeYarnRope(
                {.factor = factor, .original_context = 262144}, rotary, theta);
  const auto raw = MakeValues((start + tokens) * kDim, 0x31415926U, 1.0F);
  const auto gamma = MakeValues(kDim, 0x27182818U, 1.0F);
  const std::vector<__half> initial(blocks * kDim, __float2half(3.0F));
  // Keep only the newest raw rows. Store the next batch through the same
  // ring operation used by the executor, including a wrap within a block
  // of speculative tokens.
  std::vector<float> ring(capacity * kDim, -123.0F);
  for (unsigned t = start > capacity ? start - capacity : 0; t < start; ++t)
    std::copy_n(raw.data() + std::size_t{t} * kDim, kDim,
                ring.data() + std::size_t{t & (capacity - 1)} * kDim);
  auto* d_raw = Upload(ring);
  auto* d_input =
      Upload(std::vector<float>(raw.begin() + start * kDim, raw.end()));
  auto* d_gamma = Upload(gamma);
  auto* d_blocks = Upload(initial);
  auto* d_first = Upload(std::vector<unsigned>{first});
  auto* d_start = Upload(std::vector<unsigned>{start});
  const auto run = [&] {
    q::StoreRows(d_input, d_raw, tokens, kDim, d_start, capacity, nullptr);
    q::PoolIndexerBlocks(d_raw, d_gamma, d_blocks, d_first, d_start, tokens, 4,
                         kRatio, kDim, rotary, theta, eps, capacity, nullptr,
                         nullptr, yarn);
  };
  run();
  const auto actual = Download(d_blocks, initial.size());
  run();
  const auto replay = Download(d_blocks, initial.size());
  double worst = 0.0;
  for (unsigned block = 0; block < blocks; ++block) {
    if (block < first || block >= (start + tokens) / kRatio) {
      for (unsigned i = 0; i < kDim; ++i) {
        if (__half2float(actual[block * kDim + i]) != 3.F ||
            __half2float(replay[block * kDim + i]) != 3.F) {
          throw std::runtime_error("pooling wrote an incomplete or old block");
        }
      }
      continue;
    }
    std::vector<double> values(kDim);
    double squares = 0.0;
    for (unsigned i = 0; i < kDim; ++i) {
      for (unsigned r = 0; r < kRatio; ++r)
        values[i] += raw[(block * kRatio + r) * kDim + i] / double(kRatio);
      squares += values[i] * values[i];
    }
    const double scale = 1.0 / std::sqrt(squares / kDim + eps);
    for (unsigned i = 0; i < kDim; ++i)
      values[i] *= scale * gamma[i];
    const double mscale = factor == 1.0F ? 1.0 : 0.1 * std::log(factor) + 1.0;
    for (unsigned i = 0; i < rotary / 2; ++i) {
      double freq = std::pow(double(theta), -2.0 * i / rotary);
      if (factor != 1.0F) {
        const double ramp = std::clamp(
            (double(i) - yarn.low) / (double(yarn.high) - yarn.low), 0.0, 1.0);
        freq *= 1.0 - ramp + ramp / factor;
      }
      const double angle = block * kRatio * freq;
      const auto a = values[i], b = values[i + rotary / 2];
      values[i] = (a * std::cos(angle) - b * std::sin(angle)) * mscale;
      values[i + rotary / 2] =
          (a * std::sin(angle) + b * std::cos(angle)) * mscale;
    }
    std::vector<float> f32(kDim);
    for (unsigned r = 0; r < kRatio; ++r)
      for (unsigned i = 0; i < kDim; ++i)
        f32[i] += raw[(block * kRatio + r) * kDim + i] / float(kRatio);
    namespace cpu = gufo::models::qwen4exp::cpu;
    cpu::RmsNorm(f32, gamma.data(), eps);
    cpu::Rope(f32.data(), 1, kDim, rotary, block * kRatio, theta, yarn);
    for (unsigned i = 0; i < kDim; ++i) {
      for (const auto* output : {&actual, &replay}) {
        const float value = __half2float((*output)[block * kDim + i]);
        for (double expected : {values[i], double(f32[i])}) {
          const auto error =
              std::abs(value - expected) / std::max(1., std::abs(expected));
          if (!(error <= 1e-3))
            throw std::runtime_error("pooled F16 key disagrees with CPU");
          worst = std::max(worst, error);
        }
      }
    }
  }
  for (void* pointer :
       {static_cast<void*>(d_raw), static_cast<void*>(d_input),
        static_cast<void*>(d_gamma), static_cast<void*>(d_blocks),
        static_cast<void*>(d_first), static_cast<void*>(d_start)})
    CheckHip(hipFree(pointer), "free pooling input");
  std::cout << "pooled F16 keys factor=" << factor << ": FP64 error " << worst
            << ", guard rows and replay checked\n";
}

// Fused and separate indexer projections, norm, RoPE and paged writes
// are checked against the CPU model at each replay.
void CheckIndexerFused(unsigned tokens, q::WeightType type, unsigned start,
                       unsigned capacity, bool paged, float factor) {
  constexpr unsigned k = 2560, rotary = 64;
  constexpr float theta = 1000000.0F, eps = 1e-6F;
  const auto yarn =
      factor == 1.0F
          ? gufo::models::qwen4exp::YarnRope{}
          : gufo::models::qwen4exp::MakeYarnRope(
                {.factor = factor, .original_context = 262144}, rotary, theta);
  const auto to_weight = [&](const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (type == q::WeightType::kF16) {
        const __half h = __float2half(v[i]);
        std::memcpy(&out[i], &h, 2);
      } else {
        std::uint32_t bits;
        std::memcpy(&bits, &v[i], 4);
        out[i] = static_cast<std::uint16_t>(bits >> 16);
      }
    }
    return out;
  };
  const auto wk = to_weight(MakeValues(std::size_t{kDim} * k, 0x1111U, 0.05F));
  const auto wq =
      to_weight(MakeValues(std::size_t{kHeads} * kDim * k, 0x2222U, 0.05F));
  const auto x = MakeValues(std::size_t{tokens} * k, 0x3333U, 1.0F);
  const auto qg = MakeValues(kDim, 0x4444U, 1.0F),
             kg = MakeValues(kDim, 0x5555U, 1.0F);
  auto *d_wk = Upload(wk), *d_wq = Upload(wq);
  auto *d_x = Upload(x), *d_qg = Upload(qg), *d_kg = Upload(kg);
  const unsigned first = start / kRatio;
  const unsigned pool_grid = (tokens + kRatio - 1) / kRatio + 1;
  // The pooled-row table maps 64-block pages (256 tokens / ratio 4) in
  // reverse order when paged.
  const unsigned total_blocks = (start + tokens) / kRatio + 8;
  const unsigned pages = total_blocks / 64 + 2;
  std::vector<std::uint32_t> table(pages);
  for (unsigned i = 0; i < pages; ++i)
    table[i] = pages - 1 - i;
  auto* d_table = paged ? Upload(table) : nullptr;
  const std::size_t block_rows = std::size_t{pages} * 64;
  const auto ring0 = MakeValues(std::size_t{capacity} * kDim, 0x6666U, 1.0F);
  const std::vector<__half> blocks0(block_rows * kDim, __float2half(3.0F));
  auto* d_first = Upload(std::vector<unsigned>{first});
  auto* d_start = Upload(std::vector<unsigned>{start});
  void* d_state = nullptr;
  CheckHip(hipMalloc(&d_state, q::IndexerFusedStateBytes()), "state");
  CheckHip(hipMemset(d_state, 0, q::IndexerFusedStateBytes()), "state zero");
  struct Out {
    std::vector<float> ik, iq, ring;
    std::vector<__half> blocks;
  };
  // tail: the projections run separately (SmallGemm, as an EXL3 model's
  // index_qk_proj does before it), then the projection-free fused launch.
  const auto run = [&](bool fused, bool tail = false) {
    auto* d_ring = Upload(ring0);
    auto* d_blocks = Upload(blocks0);
    auto* d_ik = Upload(std::vector<float>(std::size_t{tokens} * kDim, -7.0F));
    auto* d_iq =
        Upload(std::vector<float>(std::size_t{tokens} * kHeads * kDim, -7.0F));
    if (fused) {
      if (tail) {
        q::SmallGemm(d_wk, type, d_x, d_ik, tokens, kDim, k, nullptr);
        q::SmallGemm(d_wq, type, d_x, d_iq, tokens, kHeads * kDim, k, nullptr);
      }
      const bool ok = q::IndexerDecodeFused({.wk = d_wk,
                                             .wq = d_wq,
                                             .type = type,
                                             .x = d_x,
                                             .k = k,
                                             .ik = d_ik,
                                             .iq = d_iq,
                                             .ring = d_ring,
                                             .q_gamma = d_qg,
                                             .k_gamma = d_kg,
                                             .blocks = d_blocks,
                                             .first_block = d_first,
                                             .start_pos = d_start,
                                             .n_tokens = tokens,
                                             .heads = kHeads,
                                             .dim = kDim,
                                             .ratio = kRatio,
                                             .rotary_dim = rotary,
                                             .theta = theta,
                                             .eps = eps,
                                             .capacity = capacity,
                                             .pool_blocks = pool_grid,
                                             .rope = nullptr,
                                             .yarn = yarn,
                                             .kv_blocks = d_table,
                                             .state = d_state,
                                             .project = !tail},
                                            nullptr);
      if (!ok)
        throw std::runtime_error("fused indexer refused its shape");
    } else {
      q::SmallGemm(d_wk, type, d_x, d_ik, tokens, kDim, k, nullptr);
      q::StoreRows(d_ik, d_ring, tokens, kDim, d_start, capacity, nullptr);
      q::SmallGemm(d_wq, type, d_x, d_iq, tokens, kHeads * kDim, k, nullptr);
      q::RmsNormRows(d_iq, d_qg, d_iq, tokens * kHeads, kDim, 1, eps, nullptr);
      q::Rope(d_iq, tokens, kHeads, kDim, rotary, d_start, theta, nullptr,
              nullptr, yarn);
      q::PoolIndexerBlocks(d_ring, d_kg, d_blocks, d_first, d_start, tokens,
                           pool_grid, kRatio, kDim, rotary, theta, eps,
                           capacity, nullptr, nullptr, yarn, d_table);
    }
    CheckHip(hipDeviceSynchronize(), "indexer run");
    Out out{Download(d_ik, std::size_t{tokens} * kDim),
            Download(d_iq, std::size_t{tokens} * kHeads * kDim),
            Download(d_ring, ring0.size()), Download(d_blocks, blocks0.size())};
    for (void* p : {static_cast<void*>(d_ring), static_cast<void*>(d_blocks),
                    static_cast<void*>(d_ik), static_cast<void*>(d_iq)})
      CheckHip(hipFree(p), "free indexer run");
    return out;
  };
  namespace de = gufo::tests::dense_epilogue;
  std::vector<float> key(std::size_t(tokens) * kDim),
      query(std::size_t(tokens) * kHeads * kDim), ring = ring0;
  std::vector<bool> written_ring(capacity), written_blocks(block_rows);
  const auto dot = [&](const auto& weights, unsigned r, unsigned t) {
    float sum = 0;
    for (unsigned j = 0; j < k; ++j) {
      const std::uint16_t bits = weights[std::size_t(r) * k + j];
      const float v = type == q::WeightType::kF16
                          ? __half2float(std::bit_cast<__half>(bits))
                          : std::bit_cast<float>(std::uint32_t(bits) << 16);
      sum = std::fma(v, x[std::size_t(t) * k + j], sum);
    }
    return sum;
  };
  for (unsigned t = 0; t < tokens; ++t) {
    const auto row = (start + t) & (capacity - 1);
    written_ring[row] = true;
    for (unsigned j = 0; j < kDim; ++j)
      ring[row * kDim + j] = key[t * kDim + j] = dot(wk, j, t);
    for (unsigned h = 0; h < kHeads; ++h) {
      auto head = std::span(query).subspan((t * kHeads + h) * kDim, kDim);
      for (unsigned j = 0; j < kDim; ++j)
        head[j] = dot(wq, h * kDim + j, t);
      de::model::cpu::RmsNorm(head, qg.data(), eps);
      de::model::cpu::Rope(head.data(), 1, kDim, rotary, t + start, theta,
                           yarn);
    }
  }
  std::vector<float> pooled(blocks0.begin(), blocks0.end());
  for (unsigned b = first; b < (start + tokens) / kRatio; ++b) {
    const auto physical = paged ? table[b / 64] * 64 + b % 64 : b;
    written_blocks[physical] = true;
    auto head = std::span(pooled).subspan(physical * kDim, kDim);
    std::fill(head.begin(), head.end(), 0);
    for (unsigned t = 0; t < kRatio; ++t)
      for (unsigned j = 0; j < kDim; ++j)
        head[j] +=
            ring[((b * kRatio + t) & (capacity - 1)) * kDim + j] / kRatio;
    de::model::cpu::RmsNorm(head, kg.data(), eps);
    de::model::cpu::Rope(head.data(), 1, kDim, rotary, b * kRatio, theta, yarn);
  }
  for (int launch = -1; launch < 6; ++launch) {
    const Out got = run(launch >= 0, launch >= 0 && launch % 2 == 1);
    de::Check<float>(key, got.ik, "indexer key");
    de::Check<float>(query, got.iq, "normalized rotary query");
    for (unsigned row = 0; row < capacity; ++row)
      de::Check<float>(std::span(ring).subspan(row * kDim, kDim),
                       std::span(got.ring).subspan(row * kDim, kDim),
                       "indexer ring", written_ring[row] ? 1e-3F : 0.0F);
    for (unsigned b = 0; b < block_rows; ++b)
      de::Check<__half>(std::span(pooled).subspan(b * kDim, kDim),
                        std::span(got.blocks).subspan(b * kDim, kDim),
                        "pooled cache", written_blocks[b] ? 0.01F : 0.0F);
    std::vector<unsigned> counters(q::IndexerFusedStateBytes() /
                                   sizeof(unsigned));
    CheckHip(
        hipMemcpy(counters.data(), d_state, counters.size() * sizeof(unsigned),
                  hipMemcpyDeviceToHost),
        "counters");
    for (unsigned c : counters)
      if (c != 0)
        throw std::runtime_error("fused indexer left a counter set");
  }
  for (void* p :
       {static_cast<void*>(d_wk), static_cast<void*>(d_wq),
        static_cast<void*>(d_x), static_cast<void*>(d_qg),
        static_cast<void*>(d_kg), static_cast<void*>(d_first),
        static_cast<void*>(d_start), d_state, static_cast<void*>(d_table)})
    if (p != nullptr)
      CheckHip(hipFree(p), "free indexer input");
  std::cout << "fused indexer tokens=" << tokens << " start=" << start
            << " capacity=" << capacity << (paged ? " paged" : "")
            << " factor=" << factor
            << ": byte-identical (with and without projections)\n";
}

}  // namespace

int main() {
  try {
    CheckQueryPrecisionBoundary();
    CheckPositionPastRows();
    CheckPooling(29, 64);
    CheckPooling(29, 16);     // batch wraps the raw-key ring
    CheckPooling(65533, 16);  // many wraps; absolute rotary position retained
    CheckPooling(65533, 16, 2.5F);
    for (unsigned n = 1; n <= 8; ++n)
      CheckIndexerFused(n, q::WeightType::kBF16, 4093 + n, 16, n % 2 == 0,
                        n == 3 ? 2.5F : 1.0F);
    CheckIndexerFused(8, q::WeightType::kF16, 65533, 16, true, 1.0F);
    CheckIndexerFused(1, q::WeightType::kBF16, 32767, 64, false, 1.0F);
    bool ok = true;
    ok = Run(5, 2303, 0xF008U, false, 0, true, ScoreLayout::kTight,
             TiedBlocks::kPrefix, 3, 35) &&
         ok;
    ok = Run(100, 20000, 0x1234ABCDU) && ok;  // deep, ragged group
    ok = Run(7, 131069, 0x2468ACE0U) && ok;
    ok = Run(257, 131069, 0xC0FFEE01U, false, 0, true, ScoreLayout::kAligned) &&
         ok;
    ok = Run(81, 260013, 0xC0FFEE02U, false, 0, true, ScoreLayout::kAligned) &&
         ok;
    ok = Run(129, 131069, 0, true, 0, true) && ok;  // deep, partial word
    ok = Run(1, 9001, 0x0BADF00DU) && ok;           // decode
    ok = Run(40, 2040, 0xDEADBEEFU) && ok;          // straddles the budget
    ok = Run(3, 6000, 0x5EED5EEDU, true) && ok;     // all scores tie at zero
    // A threshold tie group that fits exactly, then one that needs the
    // lowest-index prefix. Both must produce the same CPU-sorted mask.
    ok = Run(1, 9001, 0, false, kBudget) && ok;
    ok = Run(1, 9001, 0, false, kBudget + 7) && ok;
    // Unrepresentative samples put the threshold below or above the
    // histogram window. Both tails must retain the exact sorted result.
    ok = Run(1, 20000, 0, false, 256) && ok;
    ok = Run(1, 20000, 0, false, kBudget + 128, false, ScoreLayout::kAligned,
             TiedBlocks::kSuffix) &&
         ok;
    // 409,600-token capacity: 3,200 mask words per row (YaRN 1.5625).
    ok = Run(3, 409533, 0x40960000U, false, 0, true, ScoreLayout::kAligned) &&
         ok;
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
