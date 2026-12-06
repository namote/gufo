// Device selection on masked and nonfinite rows, without model weights.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/inkling2/hip/dspark.hpp"
#include "src/models/inkling2/hip/fast.hpp"

namespace {
namespace fs = gufo::models::inkling2::fast;
namespace dsp = gufo::models::inkling2::dsp;

constexpr int kRows = 3, kVocab = 513;
struct Fixture {
  float logits[kRows][kVocab];
  float greedy_ws[kRows * 128], draft_ws[3 * 128 + 1];
  double linear_ws[kRows * 129];
  float temp[kRows], min_p[kRows], confidence[kRows];
  double draw[kRows];
  int target[kRows], proposal[kRows], previous, map[kVocab];
};

void Check(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}
}  // namespace

int main() {
  Fixture* f;
  HIP_CHECK(hipMallocManaged(&f, sizeof(Fixture)));
  const float nan = std::numeric_limits<float>::quiet_NaN();
  for (int r = 0; r < kRows; ++r) {
    std::fill_n(f->logits[r], kVocab, r == 1 ? nan : -INFINITY);
    f->temp[r] = 1.f;
    f->min_p[r] = 0.f;
    f->draw[r] = 0.;
  }
  for (int i = 0; i < kVocab; ++i)
    f->map[i] = 1000 + i;
  f->logits[0][0] = INFINITY;
  f->logits[0][1] = nan;
  f->logits[0][31] = f->logits[0][490] = 5.f;
  f->logits[1][9] = INFINITY;
  fs::RowsArgmax(nullptr, f->logits[0], kRows, kVocab, f->greedy_ws, f->target);
  HIP_CHECK(hipDeviceSynchronize());
  Check(f->target[0] == 31 && f->target[1] == -1 && f->target[2] == -1,
        "target greedy selection");
  fs::RowsLinearSample(nullptr, {f->logits[0], kRows, kVocab, f->temp, f->min_p,
                                 f->draw, f->linear_ws, f->target});
  HIP_CHECK(hipDeviceSynchronize());
  Check(f->target[0] == 31 && f->target[1] == -1 && f->target[2] == -1,
        "target sampled selection");
  f->draw[0] = 1.;
  f->logits[0][491] = -1000.f;
  fs::RowsLinearSample(nullptr, {f->logits[0], kRows, kVocab, f->temp, f->min_p,
                                 f->draw, f->linear_ws, f->target});
  HIP_CHECK(hipDeviceSynchronize());
  Check(f->target[0] == 490, "rounding fallback selected a zero-weight token");
  f->logits[0][491] = -INFINITY;
  for (bool sampled : {false, true}) {
    f->previous = 7;
    for (int r = 0; r < kRows; ++r) {
      if (sampled)
        dsp::CoupledSample(nullptr, f->logits[r], kVocab, f->map, 30.f, 1.f,
                           0.f, 1.f, f->draft_ws, f->proposal, r, &f->previous,
                           f->confidence);
      else
        dsp::Argmax(nullptr, f->logits[r], kVocab, f->map, f->draft_ws,
                    f->proposal, r, &f->previous, f->confidence);
    }
    HIP_CHECK(hipDeviceSynchronize());
    const int expected = f->map[sampled ? 490 : 31];
    Check(f->proposal[0] == expected && f->previous == expected &&
              f->proposal[1] == -1 && f->proposal[2] == -1,
          "draft selection or previous token");
    Check(std::abs(f->confidence[0] - .5f) < 1.e-5f &&
              f->confidence[1] == 0.f && f->confidence[2] == 0.f,
          "draft confidence");
  }
  // Independent F32 CDF, including a min-p cutoff after the softcap.
  for (int i = 0; i < kVocab; ++i)
    f->logits[0][i] = float((17 * i) % 37 - 18) * .125F;
  for (float u : {0.037F, 0.451F, 0.957F}) {
    constexpr float cap = 2.75F, temp = .68F, min_p = .21F;
    std::array<float, kVocab> weights{};
    float max_score = -INFINITY;
    for (int i = 0; i < kVocab; ++i) {
      weights[i] = cap * std::tanh(f->logits[0][i] / cap);
      max_score = std::max(max_score, weights[i]);
    }
    float total = 0.F;
    for (auto& w : weights) {
      w = std::exp((w - max_score) / temp);
      if (w < min_p)
        w = 0.F;
      total += w;
    }
    float run = 0.F;
    int expected = -1;
    for (int i = 0; i < kVocab; ++i) {
      run += weights[i];
      if (run > u * total) {
        expected = i;
        break;
      }
    }
    dsp::CoupledSample(nullptr, f->logits[0], kVocab, f->map, cap, temp, min_p,
                       u, f->draft_ws, f->proposal, 0, &f->previous,
                       f->confidence);
    HIP_CHECK(hipDeviceSynchronize());
    Check(expected >= 0 && f->proposal[0] == f->map[expected] &&
              f->previous == f->proposal[0],
          "coupled token disagrees with F32 CDF");
    Check(std::abs(f->confidence[0] - weights[expected] / total) < 1.e-5F,
          "coupled probability disagrees with F32 softmax");
  }
  HIP_CHECK(hipFree(f));
  std::puts("Inkling 2 target and draft finite-logit selection passed");
}
