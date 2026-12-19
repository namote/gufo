// CPU checks of the latent shortcut MoE pieces: the definition oracles
// (latent_moe_reference.hpp) on hand-computed cases, the MXFP4 format
// (core/quant/mxfp4.hpp, upload rules) against the oracle decoder in both
// nibble orders, and the shared MoE plan (families/decoder/moe.hpp) for
// latent ungated layers.
#include "tests/kernels/latent_moe_reference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/host_convert.hpp"
#include "src/core/quant/mxfp4.hpp"
#include "src/core/weights/encoding.hpp"
#include "src/core/weights/reencode.hpp"
#include "src/families/decoder/moe.hpp"
#include "tests/support/launch_plan.hpp"

namespace {
using namespace gufo::tests::latent_moe;
namespace quant = gufo::quant;

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

void CheckRouter() {
  // Sigmoid keys with a score-space bias; ties go to the lower expert.
  const std::vector<float> logits{0.F, 2.F, -1.F, 2.F, 1.F, 0.F};
  const std::vector<float> bias{0.5F, 0.F, 0.F, 0.F, 0.F, 0.F};
  const auto r =
      RouteTokens(logits, 6, 1, 6, 3, Score::kSigmoid, bias, true, 3.16F);
  // keys: 1.0, s(2), s(-1), s(2), s(1), 0.5 -> 0 (1.0), then 1 and 3 tie.
  Require(r.ids == std::vector<int>{0, 1, 3}, "sigmoid router order/ties");
  const float p0 = 0.5F, p2 = 1.F / (1.F + std::exp(-2.F));
  const float sum = p0 + p2 + p2;
  Require(std::abs(r.weights[0] - p0 / sum * 3.16F) < 1e-6F &&
              std::abs(r.weights[1] - p2 / sum * 3.16F) < 1e-6F,
          "sigmoid weights use p, not p + bias");
  Require(std::abs(r.weights[0] + r.weights[1] + r.weights[2] - 3.16F) < 1e-5F,
          "renormalized weights sum to the routed scale");
  const auto raw =
      RouteTokens(logits, 6, 1, 6, 3, Score::kSigmoid, bias, false, 1.F);
  Require(raw.weights[0] == p0 && raw.weights[1] == p2,
          "unnormalized weights are the probabilities");
  // Without the bias expert 0 drops out of the top 3.
  const auto plain =
      RouteTokens(logits, 6, 1, 6, 3, Score::kSigmoid, {}, true, 1.F);
  Require(plain.ids == std::vector<int>{1, 3, 4}, "bias only ranks");
  const auto soft =
      RouteTokens(logits, 6, 1, 6, 2, Score::kSoftmax, {}, true, 1.F);
  Require(soft.ids == std::vector<int>{1, 3} &&
              std::abs(soft.weights[0] - 0.5F) < 1e-7F,
          "softmax router");
}

void CheckActivation() {
  Require(ClampedReluSquared(-3, 16) == 0 && ClampedReluSquared(0, 16) == 0,
          "clamped relu^2 negative");
  const double x = 1.5, t = 16 * std::tanh(x / 16);
  Require(std::abs(ClampedReluSquared(x, 16) - t * t) < 1e-15,
          "clamped relu^2 value");
  Require(std::abs(ClampedReluSquared(1e6, 16) - 256) < 1e-9,
          "clamped relu^2 saturates at c^2");
}

void CheckMxfp4() {
  // e2m1 and E8M0 against the OCP table.
  const double table[16]{0, 0.5,  1,  1.5,  2,  3,  4,  6,
                         0, -0.5, -1, -1.5, -2, -3, -4, -6};
  for (unsigned c = 0; c < 16; ++c)
    Require(quant::E2m1Value(c) == table[c] && E2m1(c) == table[c],
            "e2m1 code " + std::to_string(c));
  Require(quant::E8m0Value(127) == 1.F && quant::E8m0Value(120) == 0x1p-7F &&
              quant::E8m0Value(130) == 8.F && std::isnan(quant::E8m0Value(255)),
          "E8M0 scale");
  Require(quant::Mxfp4RowBytes(768) == 416 &&
              quant::Mxfp4RowBytes(4096) == 2184 &&
              quant::Mxfp4RowBytes(48) == 0,
          "MXFP4 row bytes");
  using gufo::core::GgmlType;
  namespace w = gufo::core::weights;
  Require(w::UploadedRowBytes(GgmlType::kMXFP4, 768) == 416,
          "uploaded MXFP4 rows are resident rows");
  Require(quant::EncodedSizeBytes(GgmlType::kMXFP4, 32) == 0,
          "a GGUF MXFP4 block stays unsized");
  Require(
      w::UploadEncodingFor(w::UploadRole::kRoutedExperts, GgmlType::kMXFP4) ==
              w::UploadEncoding::kAsStored &&
          !w::UploadAccepts(w::UploadRole::kDenseMatrix, GgmlType::kMXFP4),
      "MXFP4 is a routed-expert format only");

  // Resident layout of random stored rows equals the oracle in both orders,
  // except flushed blocks, which stay within the flush bound.
  std::mt19937 rng(7);
  const std::size_t rows = 5, cols = 256;
  std::vector<std::uint8_t> codes(rows * cols / 2), scales(rows * cols / 32);
  for (auto& b : codes)
    b = std::uint8_t(rng());
  for (auto& s : scales)
    s = std::uint8_t(110 + rng() % 30);
  scales[3] = 0;  // 2^-127
  for (const bool low_even : {true, false}) {
    const auto order = low_even ? quant::Mxfp4Nibbles::kLowEven
                                : quant::Mxfp4Nibbles::kHighEven;
    const auto expected = DecodeMxfp4(codes, scales, rows, cols, low_even);
    std::vector<std::uint8_t> resident(rows * quant::Mxfp4RowBytes(cols));
    Require(quant::LayMxfp4Rows(codes.data(), scales.data(), rows, cols, order,
                                resident.data()),
            "lay MXFP4 rows");
    for (std::size_t r = 0; r < rows; ++r) {
      const auto* row = resident.data() + r * quant::Mxfp4RowBytes(cols);
      const auto* row_scales = scales.data() + r * cols / 32;
      const int top = *std::max_element(row_scales, row_scales + cols / 32);
      const double bound = quant::kMxfp4FlushBound * std::ldexp(1.0, top - 127);
      for (std::size_t i = 0; i < cols; ++i) {
        const double got = quant::Mxfp4ResidentValue(row, cols, i);
        const double stored = quant::Mxfp4StoredValue(
            codes.data() + r * cols / 2, row_scales, i, order);
        const double want = expected[r * cols + i];
        const bool kept = row_scales[i / 32] + quant::kMxfp4FlushShift >= top;
        Require(stored == want &&
                    (kept ? got == want : got == 0 && std::abs(want) <= bound),
                "MXFP4 element " + std::to_string(i) +
                    (low_even ? " low-even" : " high-even"));
      }
    }
    // Element 0 of byte 0x21 is 0.5 (code 1) low-even, 1 (code 2) high-even.
    const std::uint8_t one = 0x21, unit = 127;
    Require(quant::Mxfp4StoredValue(&one, &unit, 0, order) ==
                (low_even ? 0.5F : 1.F),
            "MXFP4 nibble order");
  }
  Require(!quant::LayMxfp4Rows(codes.data(), scales.data(), 1, 48,
                               quant::Mxfp4Nibbles::kLowEven, codes.data()),
          "MXFP4 rows need whole blocks");
}

// Checkpoint-like rows (exponents -63 .. -1, far below the F16 range):
// row-relative scales, the row scale, the flush boundary, NaN blocks, and
// the F16 tiles' decode (value * 2^(s - e_max) rounded to F16, times R)
// within kMxfp4FlushBound * R of every stored value.
void CheckMxfp4RowRelative() {
  std::mt19937 rng(11);
  const std::size_t rows = 64, cols = 768, blocks = cols / 32;
  const std::size_t row_bytes = quant::Mxfp4RowBytes(cols);
  std::vector<std::uint8_t> codes(rows * cols / 2), scales(rows * blocks);
  for (auto& b : codes)
    b = std::uint8_t(rng());
  for (auto& s : scales)
    s = std::uint8_t(64 + rng() % 63);  // 2^-63 .. 2^-1
  // Row 0: the flush boundary (24 orders kept, 25 flushed); row 1: NaN.
  std::fill_n(scales.begin(), blocks, std::uint8_t(90));
  scales[0] = 126;
  scales[1] = 126 - 24;
  scales[2] = 126 - 25;
  scales[blocks + 5] = 255;
  std::vector<std::uint8_t> resident(rows * row_bytes);
  Require(quant::LayMxfp4Rows(codes.data(), scales.data(), rows, cols,
                              quant::Mxfp4Nibbles::kLowEven, resident.data()),
          "lay checkpoint-like MXFP4 rows");
  const auto expected = DecodeMxfp4(codes, scales, rows, cols, true);
  std::size_t flushed = 0;
  for (std::size_t r = 0; r < rows; ++r) {
    const auto* row = resident.data() + r * row_bytes;
    const auto* in = scales.data() + r * blocks;
    int top = -1;
    for (std::size_t b = 0; b < blocks; ++b)
      if (in[b] != 255)
        top = std::max(top, int(in[b]));
    const float scale = quant::Mxfp4RowScale(row, cols);
    Require(scale == std::ldexp(1.F, top - 127), "MXFP4 row scale is 2^e_max");
    Require(row[row_bytes - 4] == 0 && row[row_bytes - 3] == 0 &&
                row[row_bytes - 2] == 0 && row[row_bytes - 1] == 0,
            "MXFP4 row tail padding");
    for (std::size_t b = 0; b < blocks; ++b) {
      const unsigned rel = row[cols / 2 + b];
      if (in[b] == 255) {
        Require(rel == 255, "MXFP4 NaN block stays NaN");
      } else if (in[b] + quant::kMxfp4FlushShift < top) {
        Require(rel == 0, "MXFP4 flushed block");
        ++flushed;
      } else {
        Require(rel == unsigned(in[b] - top + 127) && rel <= 127,
                "MXFP4 relative scale");
      }
    }
    const double bound = quant::kMxfp4FlushBound * double(scale);
    for (std::size_t i = 0; i < cols; ++i) {
      const double want = expected[r * cols + i];
      const double got = quant::Mxfp4ResidentValue(row, cols, i);
      if (std::isnan(want)) {
        Require(std::isnan(got), "MXFP4 NaN element");
        continue;
      }
      const unsigned code = (row[i / 2] >> (i % 2 * 4)) & 15;
      const auto f16 = quant::FloatToHalfRne(
          quant::E2m1Value(code) * quant::E8m0Value(row[cols / 2 + i / 32]));
      const double tile = double(quant::Fp16ToFloat(f16)) * double(scale);
      Require(std::abs(got - want) <= bound && std::abs(tile - want) <= bound,
              "MXFP4 row " + std::to_string(r) + " element " +
                  std::to_string(i) + " within the flush bound");
    }
  }
  // Row 0's boundary blocks: 2^-24 relative kept, 2^-25 flushed.
  Require(resident[cols / 2 + 1] == 127 - 24 && resident[cols / 2 + 2] == 0,
          "MXFP4 flush boundary");
  Require(flushed > rows, "checkpoint-like rows flush far blocks");
}

void CheckLatentOracle() {
  // One expert at weight w: r = w E(z); RMSNorm removes the scale of r, so
  // the routed term does not depend on w (norm after the weighted sum).
  const std::size_t hidden = 4, latent = 2, eh = 3, sh = 2;
  const std::vector<double> down{1, 0, 0, 1, 0, 1, 1, 0};
  const std::vector<double> norm{1, 2}, up{1, 0, 0, 1, 1, 1, 0, 0};
  const std::vector<double> shw1{1, 1, 1, 1, 0, 0, 0, 0},
      shw2(hidden * sh, 0.5);
  const std::vector<std::vector<double>> w1{{1, 0, 0, 1, 1, 1}},
      w2{{1, 0, 1, 0, 1, 0}};
  const LatentWeights m{down, norm,   up,     shw1, shw2, w1,
                        w2,   hidden, latent, eh,   sh,   16};
  const std::vector<double> x_sc{1, 2, 3, 4}, x_ffn{0.5, -0.5, 1, 0};
  const std::vector<int> ids{0};
  const auto a = LatentMoe(m, x_sc, x_ffn, ids, std::vector<float>{1.F});
  const auto b = LatentMoe(m, x_sc, x_ffn, ids, std::vector<float>{3.16F});
  for (std::size_t i = 0; i < hidden; ++i)
    Require(std::abs(a[i] - b[i]) < 1e-5, "latent norm follows the sum");
  // By hand: z = (x0 + x3, x1 + x2) = (5, 5); h = act(5), act(5), act(10);
  // E = (h0 + h2, h1); routed = up (E0 n, 2 E1 n) with n the RMS inverse;
  // shared = 0.5 act(x0 + x1 + x2 + x3) per output.
  const auto act = [](double v) { return ClampedReluSquared(v, 16); };
  const double e0 = act(5) + act(10), e1 = act(5);
  const double inv = 1 / std::sqrt((e0 * e0 + e1 * e1) / 2 + 1e-5);
  const double n0 = e0 * inv, n1 = 2 * e1 * inv;
  const double s = 0.5 * act(1);
  const double want[4]{n0 + s, n1 + s, n0 + n1 + s, s};
  for (std::size_t i = 0; i < hidden; ++i)
    Require(std::abs(a[i] - want[i]) < 1e-9, "latent oracle by hand");
}

void CheckLatentPlan() {
  using namespace gufo::families::decoder;
  using gufo::core::plan::ExecutePlan;
  using gufo::core::plan::PlanCache;
  static constexpr auto names = std::to_array<std::string_view>(
      {"router",        "topk",         "topk_tiles",    "fused_router",
       "latent_down",   "route_tiles",  "ungated_up",    "ungated_down",
       "shared_up",     "shared_down",  "shared_half",   "shared_narrow_half",
       "shared_tiled",  "compact",      "half_input",    "wmma_gate",
       "wmma_down",     "epilogue_vec", "epilogue_vec4", "epilogue_half",
       "latent_norm",   "latent_up",    "shared_add",    "shared_up_q8",
       "shared_down_q8"});
  const auto kernels = gufo::test::KernelTableFor(names);
  const auto run = [&](const MoeFeatures& f, unsigned key) {
    PlanCache<MoeLayout> cache(
        MoeShapeMask(f), [&](unsigned k) { return SelectMoe(f, k); },
        [&](const MoeLayout& layout) {
          return BuildMoePlan(f, layout, kernels);
        });
    std::vector<std::size_t> indices;
    Require(ExecutePlan(
                cache[key].launches, &indices,
                [&] {
                  indices.push_back(names.size());
                  return true;
                },
                [&] {
                  indices.push_back(names.size() + 1);
                  return true;
                }),
            "latent plan execution");
    std::vector<std::string_view> calls;
    for (auto i : indices)
      calls.push_back(i < names.size()    ? names[i]
                      : i == names.size() ? "fork"
                                          : "join");
    return calls;
  };
  using V = std::vector<std::string_view>;
  const MoeFeatures latent{.tile_router = true,
                           .fused_router = true,
                           .wmma = true,
                           .latent = true,
                           .ungated = true};
  Require(run(latent, TilesReady) ==
              V{"router", "topk_tiles", "shared_up", "shared_down",
                "latent_down", "ungated_up", "ungated_down", "epilogue_vec",
                "latent_norm", "latent_up", "shared_add"},
          "latent decode over router-built tiles");
  Require(run(latent, TilesReady | DeferredResult) ==
              V{"router", "topk_tiles", "shared_up", "shared_down",
                "latent_down", "ungated_up", "ungated_down", "epilogue_vec",
                "latent_norm", "latent_up"},
          "a deferred latent result leaves the shared add to its consumer");
  auto packed = latent;
  packed.packed_activation = true;
  Require(run(packed, TilesReady | DeferredResult) ==
              V{"router", "topk_tiles", "shared_up_q8", "shared_down_q8",
                "latent_down", "ungated_up", "ungated_down", "epilogue_vec",
                "latent_norm", "latent_up"},
          "row passes: the shared activation packs the down projection's "
          "rows");
  Require(run(packed, PrefillMoe | WideRows | MatrixExperts | FitsMoe |
                          HalfResult | FinalRow)[2] == "shared_up",
          "prompt chunks keep the float shared activation");
  Require(run(latent, FuseRouter) ==
              V{"fused_router", "shared_up", "shared_down", "latent_down",
                "route_tiles", "ungated_up", "ungated_down", "epilogue_vec",
                "latent_norm", "latent_up", "shared_add"},
          "latent decode tiles its given IDs");
  Require(run(latent, PrefillMoe | WideRows | MatrixExperts | FitsMoe |
                          HalfResult | FinalRow) ==
              V{"router", "topk", "shared_up", "shared_down", "latent_down",
                "compact", "half_input", "wmma_gate", "wmma_down",
                "epilogue_half", "latent_norm", "latent_up", "shared_add"},
          "latent prefill: unpaired WMMA on latent rows, no half or "
          "trimmed result");
  auto forked = latent;
  forked.can_fork = forked.shared_q8 = true;
  Require(
      run(forked, PrefillMoe | WideRows | MatrixExperts) ==
          V{"router", "topk", "latent_down", "compact", "fork", "shared_up",
            "shared_down", "half_input", "wmma_gate", "wmma_down",
            "epilogue_half", "latent_norm", "latent_up", "join", "shared_add"},
      "the shared lane joins before its rows are added");
  Require(run(forked, PrefillMoe | WideRows | MatrixExperts | DeferredResult)
                  .back() == "shared_add",
          "a forked shared lane is joined inside the plan, not deferred");
  auto adapted = latent;
  adapted.gate_terms = true;
  bool refused = false;
  try {
    (void)BuildMoePlan(adapted, SelectMoe(adapted, 0), kernels);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Require(refused, "ungated experts refuse add-terms");
}
}  // namespace

int main() {
  try {
    CheckRouter();
    CheckActivation();
    CheckMxfp4();
    CheckMxfp4RowRelative();
    CheckLatentOracle();
    CheckLatentPlan();
  } catch (const std::exception& e) {
    std::cerr << "latent_moe_reference_test: " << e.what() << '\n';
    return 1;
  }
  std::cout << "latent_moe_reference_test: ok\n";
  return 0;
}
