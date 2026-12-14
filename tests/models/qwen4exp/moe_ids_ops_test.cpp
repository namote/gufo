#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace {

namespace q = gufo::models::qwen4exp::rocm;

// The model's routing: 512 experts, top-10 without replacement.
constexpr int kExperts = 512;
constexpr int kUsed = 10;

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

/// Top-k ids per token without replacement, skewed toward low experts so
/// the buckets are uneven; every 50th token drops one slot (-1).
std::vector<std::int32_t> MakeIds(int n_tokens, std::uint32_t seed) {
  std::vector<std::int32_t> ids(static_cast<std::size_t>(n_tokens) * kUsed);
  for (int t = 0; t < n_tokens; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < kUsed) {
      const std::uint32_t r = NextRandom(&seed);
      const int e = static_cast<int>((r % 4 == 0 ? r / 4 : r / 8) % kExperts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
        chosen.push_back(e);
      }
    }
    if (t % 50 == 7) {
      chosen[3] = -1;
    }
    std::copy(chosen.begin(), chosen.end(),
              ids.begin() + static_cast<std::size_t>(t) * kUsed);
  }
  return ids;
}

struct Maps {
  std::vector<std::int32_t> src1;
  std::vector<std::int32_t> dst;
  std::vector<std::int32_t> bounds;
};

/// Stable expert-major buckets omit inactive and invalid assignments.
Maps Reference(const std::vector<std::int32_t>& ids, int n_tokens, int n_used,
               int si1, int sis1) {
  Maps m;
  const std::size_t rows = static_cast<std::size_t>(n_tokens) * n_used;
  m.src1.assign(rows, 0);
  m.dst.assign(rows, 0);
  m.bounds.assign(kExperts + 1, 0);
  std::vector<int> counts(kExperts, 0);
  for (int t = 0; t < n_tokens; ++t) {
    for (int i = 0; i < n_used; ++i) {
      const std::int32_t e = ids[static_cast<std::size_t>(t) * si1 + i];
      if (e >= 0 && e < kExperts) {
        ++counts[e];
      }
    }
  }
  int running = 0;
  for (int e = 0; e < kExperts; ++e) {
    m.bounds[e] = running;
    running += counts[e];
  }
  m.bounds[kExperts] = running;
  std::vector<int> cursor(m.bounds.begin(), m.bounds.end() - 1);
  for (int t = 0; t < n_tokens; ++t) {
    for (int i = 0; i < n_used; ++i) {
      const std::int32_t e = ids[static_cast<std::size_t>(t) * si1 + i];
      if (e < 0 || e >= kExperts) {
        continue;
      }
      const int pos = cursor[e]++;
      m.src1[pos] = t * sis1;
      m.dst[pos] = t * n_used + i;
    }
  }
  return m;
}

Maps Build(const std::vector<std::int32_t>& ids, int n_tokens, int n_used,
           int si1, int sis1) {
  const std::size_t rows = static_cast<std::size_t>(n_tokens) * n_used;
  std::int32_t* d_ids = nullptr;
  std::int32_t* d_src1 = nullptr;
  std::int32_t* d_dst = nullptr;
  std::int32_t* d_bounds = nullptr;
  CheckHip(hipMalloc(&d_ids, ids.size() * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_src1, rows * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_dst, rows * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_bounds, (kExperts + 1) * 4), "hipMalloc");
  CheckHip(hipMemcpy(d_ids, ids.data(), ids.size() * 4, hipMemcpyHostToDevice),
           "upload");
  CheckHip(hipMemset(d_src1, 0, rows * 4), "memset");
  CheckHip(hipMemset(d_dst, 0, rows * 4), "memset");
  if (gufo::hip::ggml::GroupRows(d_ids, d_src1, d_dst, d_bounds, n_tokens,
                                 kExperts, n_used, si1, sis1, 1,
                                 nullptr) != hipSuccess) {
    throw std::runtime_error("id map build failed");
  }
  CheckHip(hipDeviceSynchronize(), "id maps");
  Maps m;
  m.src1.resize(rows);
  m.dst.resize(rows);
  m.bounds.resize(kExperts + 1);
  CheckHip(hipMemcpy(m.src1.data(), d_src1, rows * 4, hipMemcpyDeviceToHost),
           "download");
  CheckHip(hipMemcpy(m.dst.data(), d_dst, rows * 4, hipMemcpyDeviceToHost),
           "download");
  CheckHip(hipMemcpy(m.bounds.data(), d_bounds, (kExperts + 1) * 4,
                     hipMemcpyDeviceToHost),
           "download");
  (void)hipFree(d_ids);
  (void)hipFree(d_src1);
  (void)hipFree(d_dst);
  (void)hipFree(d_bounds);
  return m;
}

bool Same(const Maps& a, const Maps& b, const char* what) {
  const bool ok = a.src1 == b.src1 && a.dst == b.dst && a.bounds == b.bounds;
  std::cout << what << ": " << (ok ? "identical" : "DIFFER") << " ("
            << a.bounds.back() << " routed rows)\n";
  if (!ok) {
    for (std::size_t i = 0; i < a.bounds.size(); ++i) {
      if (a.bounds[i] != b.bounds[i]) {
        std::cout << "  first bounds mismatch at " << i << ": " << a.bounds[i]
                  << " vs " << b.bounds[i] << '\n';
        break;
      }
    }
    for (std::size_t i = 0; i < a.src1.size(); ++i) {
      if (a.src1[i] != b.src1[i] || a.dst[i] != b.dst[i]) {
        std::cout << "  first map mismatch at " << i << ": src1 " << a.src1[i]
                  << " vs " << b.src1[i] << ", dst " << a.dst[i] << " vs "
                  << b.dst[i] << '\n';
        break;
      }
    }
  }
  return ok;
}

// Check the router independently of the assignment-map builder: softmax,
// selection without replacement, lowest-index ties, and renormalization.
void CheckRouter(int tokens, int experts, int used, int pattern) {
  namespace q = gufo::models::qwen4exp::rocm;
  const int stride = experts + 1;
  const std::size_t count = static_cast<std::size_t>(tokens) * used;
  constexpr std::int32_t kIdGuard = -771;
  constexpr float kWeightGuard = -71.0F;
  std::vector<float> logits(static_cast<std::size_t>(tokens) * stride,
                            std::numeric_limits<float>::quiet_NaN());
  std::uint32_t random = 0xBADC0FFEU;
  for (int t = 0; t < tokens; ++t) {
    for (int e = 0; e < experts; ++e) {
      const auto bits = NextRandom(&random);
      float value =
          static_cast<float>(static_cast<int>(bits % 16384) - 8192) / 1024.0F;
      if (pattern == 1) {
        value = static_cast<float>(bits % 8);
      } else if (pattern == 2) {
        value = 0.0F;
      } else if (pattern == 3 && e % 3 == 0) {
        value = -std::numeric_limits<float>::infinity();
      }
      logits[static_cast<std::size_t>(t) * stride + e] = value;
    }
  }
  float* d_logits = nullptr;
  float* d_weights = nullptr;
  std::int32_t* d_ids = nullptr;
  CheckHip(hipMalloc(&d_logits, logits.size() * sizeof(float)),
           "router logits");
  CheckHip(hipMalloc(&d_weights, (count + 2) * sizeof(float)),
           "router weights");
  CheckHip(hipMalloc(&d_ids, (count + 2) * sizeof(std::int32_t)), "router ids");
  const std::vector<float> weight_guards(count + 2, kWeightGuard);
  const std::vector<std::int32_t> id_guards(count + 2, kIdGuard);
  CheckHip(hipMemcpy(d_logits, logits.data(), logits.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "upload logits");
  CheckHip(
      hipMemcpy(d_weights, weight_guards.data(),
                weight_guards.size() * sizeof(float), hipMemcpyHostToDevice),
      "upload weight guards");
  CheckHip(
      hipMemcpy(d_ids, id_guards.data(),
                id_guards.size() * sizeof(std::int32_t), hipMemcpyHostToDevice),
      "upload id guards");
  for (int replay = 0; replay < 2; ++replay) {
    q::RouterTopK(d_logits, stride, d_ids + 1, d_weights + 1, tokens, experts,
                  used, nullptr);
    CheckHip(hipDeviceSynchronize(), "router");
    std::vector<float> weights(count + 2);
    std::vector<std::int32_t> ids(count + 2);
    CheckHip(hipMemcpy(weights.data(), d_weights,
                       weights.size() * sizeof(float), hipMemcpyDeviceToHost),
             "download router weights");
    CheckHip(hipMemcpy(ids.data(), d_ids, ids.size() * sizeof(std::int32_t),
                       hipMemcpyDeviceToHost),
             "download router ids");
    if (weights.front() != kWeightGuard || weights.back() != kWeightGuard ||
        ids.front() != kIdGuard || ids.back() != kIdGuard) {
      throw std::runtime_error("router overwrote output guards");
    }
    for (int t = 0; t < tokens; ++t) {
      const float* row = logits.data() + static_cast<std::size_t>(t) * stride;
      const float maximum = *std::max_element(row, row + experts);
      std::vector<float> probabilities(experts);
      float denominator = 0.F;
      for (int e = 0; e < experts; ++e) {
        probabilities[e] = std::exp(row[e] - maximum);
        denominator += probabilities[e];
      }
      for (float& probability : probabilities) {
        probability /= denominator;
      }
      std::vector<int> order(experts);
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + used, order.end(),
                        [&](int a, int b) {
                          return probabilities[a] == probabilities[b]
                                     ? a < b
                                     : probabilities[a] > probabilities[b];
                        });
      float sum = 0.F;
      for (int i = 0; i < used; ++i) {
        sum += probabilities[order[i]];
      }
      sum = std::max(sum, 0x1p-14F);
      for (int i = 0; i < used; ++i) {
        const auto at = 1 + static_cast<std::size_t>(t) * used + i;
        const double expected = probabilities[order[i]] / sum;
        if (ids[at] != order[i] || !std::isfinite(weights[at]) ||
            std::abs(weights[at] - expected) > 2e-6) {
          throw std::runtime_error("router differs from softmax reference");
        }
      }
    }
  }
  (void)hipFree(d_logits);
  (void)hipFree(d_weights);
  (void)hipFree(d_ids);
}

// Both routing paths use the stored-weight F32 projection and CPU top-k
// probabilities as their reference, including writes past live rows.
void CheckRouterFused(q::WeightType type, int tokens) {
  constexpr int kK = 2560;
  constexpr int kRows = kExperts + 1;
  const std::size_t elements = std::size_t{kRows} * kK;
  const std::size_t element_bytes = type == q::WeightType::kF32 ? 4 : 2;
  std::vector<std::uint8_t> w(elements * element_bytes);
  std::vector<float> stored(elements);
  std::uint32_t random = 0x5EED0000U + tokens;
  for (std::size_t i = 0; i < elements; ++i) {
    const float v = static_cast<float>(
                        static_cast<int>(NextRandom(&random) % 2048) - 1024) /
                    16384.0F;
    stored[i] = v;
    if (type == q::WeightType::kF32) {
      std::memcpy(w.data() + 4 * i, &v, 4);
    } else if (type == q::WeightType::kF16) {
      const __half h = __float2half_rn(v);
      std::memcpy(w.data() + 2 * i, &h, 2);
      stored[i] = __half2float(h);
    } else {
      const auto bits = std::bit_cast<std::uint32_t>(v) >> 16;
      const auto b16 = static_cast<std::uint16_t>(bits);
      std::memcpy(w.data() + 2 * i, &b16, 2);
      stored[i] = std::bit_cast<float>(std::uint32_t(b16) << 16);
    }
  }
  std::vector<float> x(std::size_t{8} * kK);
  for (float& v : x)
    v = static_cast<float>(static_cast<int>(NextRandom(&random) % 4096) -
                           2048) /
        512.0F;
  void* d_w = nullptr;
  float* d_x = nullptr;
  void* d_state = nullptr;
  CheckHip(hipMalloc(&d_w, w.size()), "router fused weights");
  CheckHip(hipMalloc(&d_x, x.size() * sizeof(float)), "router fused input");
  CheckHip(hipMalloc(&d_state, q::RouterFusedStateBytes()), "router state");
  CheckHip(hipMemset(d_state, 0, q::RouterFusedStateBytes()), "router state");
  CheckHip(hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice),
           "upload router weights");
  CheckHip(
      hipMemcpy(d_x, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice),
      "upload router input");
  // per_row: the fused launch once per row, as one-row decode passes run it.
  const auto run = [&](bool fused, bool per_row = false) {
    const std::size_t logits = std::size_t{8} * kRows;
    const std::size_t slots = std::size_t{8} * kUsed;
    float* d_logits = nullptr;
    float* d_weights = nullptr;
    std::int32_t* d_ids = nullptr;
    CheckHip(hipMalloc(&d_logits, logits * sizeof(float)), "logits");
    CheckHip(hipMalloc(&d_weights, slots * sizeof(float)), "weights");
    CheckHip(hipMalloc(&d_ids, slots * sizeof(std::int32_t)), "ids");
    CheckHip(hipMemset(d_logits, 0x7F, logits * sizeof(float)), "fill");
    CheckHip(hipMemset(d_weights, 0x7F, slots * sizeof(float)), "fill");
    CheckHip(hipMemset(d_ids, 0x7F, slots * sizeof(std::int32_t)), "fill");
    for (int pass = 0; pass < 3; ++pass) {
      if (per_row) {
        for (int t = 0; t < tokens; ++t)
          if (!q::RouterFused(d_w, type, d_x + std::size_t(t) * kK,
                              d_logits + std::size_t(t) * kRows,
                              d_ids + std::size_t(t) * kUsed,
                              d_weights + std::size_t(t) * kUsed, 1, kRows, kK,
                              kExperts, kUsed, d_state, nullptr))
            throw std::runtime_error("RouterFused declined a one-row shape");
      } else if (fused) {
        if (!q::RouterFused(d_w, type, d_x, d_logits, d_ids, d_weights, tokens,
                            kRows, kK, kExperts, kUsed, d_state, nullptr))
          throw std::runtime_error("RouterFused declined a decode shape");
      } else {
        q::SmallGemm(d_w, type, d_x, d_logits, tokens, kRows, kK, nullptr);
        q::RouterTopK(d_logits, kRows, d_ids, d_weights, tokens, kExperts,
                      kUsed, nullptr);
      }
      CheckHip(hipDeviceSynchronize(), "router fused");
    }
    std::vector<std::uint8_t> bytes(logits * 4 + slots * 8);
    CheckHip(
        hipMemcpy(bytes.data(), d_logits, logits * 4, hipMemcpyDeviceToHost),
        "download logits");
    CheckHip(hipMemcpy(bytes.data() + logits * 4, d_weights, slots * 4,
                       hipMemcpyDeviceToHost),
             "download weights");
    CheckHip(hipMemcpy(bytes.data() + logits * 4 + slots * 4, d_ids, slots * 4,
                       hipMemcpyDeviceToHost),
             "download ids");
    (void)hipFree(d_logits);
    (void)hipFree(d_weights);
    (void)hipFree(d_ids);
    return bytes;
  };
  std::vector<float> cpu(tokens * kRows);
  for (int t = 0; t < tokens; ++t)
    for (int r = 0; r < kRows; ++r)
      for (int j = 0; j < kK; ++j)
        cpu[t * kRows + r] =
            std::fma(stored[r * kK + j], x[t * kK + j], cpu[t * kRows + r]);
  // A batched launch (LDS-staged from two rows while the rows fit) computes
  // every row, its IDs and weights to the bits of that row's own launch.
  if (run(true) != run(true, true))
    throw std::runtime_error(
        "batched RouterFused rows differ from one-row "
        "launches at " +
        std::to_string(tokens) + " rows");
  for (const auto& bytes : {run(false), run(true)}) {
    const auto load = [&]<class T>(size_t word) {
      T v;
      std::memcpy(&v, bytes.data() + word * 4, 4);
      return v;
    };
    const auto slot_start = 8 * kRows, id_start = slot_start + 8 * kUsed;
    for (int t = 0; t < 8; ++t) {
      const auto untouched = [&](int word) {
        if (load.template operator()<std::uint32_t>(word) != 0x7f7f7f7fU)
          throw std::runtime_error("router wrote past live rows");
      };
      if (t >= tokens) {
        for (int j = 0; j < kRows; ++j)
          untouched(t * kRows + j);
        for (int j = 0; j < kUsed; ++j) {
          untouched(slot_start + t * kUsed + j);
          untouched(id_start + t * kUsed + j);
        }
        continue;
      }
      const auto* row = cpu.data() + t * kRows;
      float peak = 0, error = 0;
      for (int r = 0; r < kRows; ++r) {
        const auto v = load.template operator()<float>(t * kRows + r);
        if (!std::isfinite(v))
          throw std::runtime_error("nonfinite router logit");
        peak = std::max(peak, std::abs(row[r]));
        error = std::max(error, std::abs(row[r] - v));
      }
      if (error > 2e-5F * peak)
        throw std::runtime_error("router logits differ from F32 projection");
      std::vector<int> order(kExperts);
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + kUsed, order.end(),
                        [&](int l, int r) {
                          return row[l] == row[r] ? l < r : row[l] > row[r];
                        });
      double denom = 0;
      for (int j = 0; j < kUsed; ++j)
        denom += std::exp(double(row[order[j]] - row[order[0]]));
      for (int j = 0; j < kUsed; ++j) {
        const int at = t * kUsed + j;
        const auto id = load.template operator()<int>(id_start + at);
        const auto weight = load.template operator()<float>(slot_start + at);
        const auto expected =
            std::exp(double(row[order[j]] - row[order[0]])) / denom;
        if (id != order[j] || !std::isfinite(weight) ||
            std::abs(weight - expected) > 2e-5)
          throw std::runtime_error(
              "wrong router ID or probability against CPU");
      }
    }
  }
  std::vector<std::uint8_t> counters(q::RouterFusedStateBytes());
  CheckHip(hipMemcpy(counters.data(), d_state, counters.size(),
                     hipMemcpyDeviceToHost),
           "router counters");
  for (const auto byte : counters)
    if (byte != 0)
      throw std::runtime_error("RouterFused left its counters set");
  (void)hipFree(d_w);
  (void)hipFree(d_x);
  (void)hipFree(d_state);
}

}  // namespace

int main() {
  try {
    for (int pattern : {0, 1, 2, 3}) {
      CheckRouter(1, 512, 10, pattern);
      CheckRouter(8, 512, 10, pattern);
      CheckRouter(2048, 512, 10, pattern);
    }
    CheckRouter(17, 8, 8, 1);
    CheckRouter(17, 513, 32, 0);
    CheckRouter(17, 1024, 32, 1);
    CheckRouter(17, 1024, 1, 3);
    std::cout << "Router softmax, ties, guards and replay: passed\n";
    for (const auto type :
         {q::WeightType::kF32, q::WeightType::kF16, q::WeightType::kBF16})
      for (int tokens = 1; tokens <= 8; ++tokens)
        CheckRouterFused(type, tokens);
    std::cout << "RouterFused equals SmallGemm + RouterTopK: passed\n";
    bool ok = true;
    for (int n_tokens : {37, 512, 2048}) {
      const auto ids = MakeIds(n_tokens, 0x1234ABCDU + n_tokens);
      // Gate/up: [n_tokens][kUsed] ids, one activation row per token.
      const Maps pair_ref = Reference(ids, n_tokens, kUsed, kUsed, 1);
      const Maps pair_scan = Build(ids, n_tokens, kUsed, kUsed, 1);
      ok = Same(pair_ref, pair_scan,
                (std::string("gate/up maps, ") + std::to_string(n_tokens) +
                 " tokens")
                    .c_str()) &&
           ok;
      // Down: every (token, slot) row is its own single-expert token.
      const Maps down_ref = Reference(ids, n_tokens * kUsed, 1, 1, 1);
      const Maps down_scan = Build(ids, n_tokens * kUsed, 1, 1, 1);
      ok = Same(down_ref, down_scan,
                (std::string("down maps, ") + std::to_string(n_tokens) +
                 " tokens")
                    .c_str()) &&
           ok;
    }
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
