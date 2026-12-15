// Model-level per-session LoRA checks on a real Qwen4 / Flash-Next artifact
// (GGUF or native EXL3), with synthetic random adapters written as
// llama.cpp LoRA GGUFs:
//   - one adapter per hooked target kind (head; attention q/k/v/o and the
//     indexer; linear attention qkv/gate/alpha/beta/out; router; shared
//     expert gate/up/down; routed experts gate/up/down, on EXL3 with
//     --exl3-experts since merging every expert probes each one): the GPU's
//     logit change (adapted minus base session, prompt pass and two decode
//     steps) against the scalar reference's change with the merged weight
//     W + s B A, so quantisation drift common to both cancels;
//   - stacking two adapters on one session against both merged;
//   - the adapter scale: on rows with a strong effect the GPU's change in
//     logits lies nearer the merged-weight change at s than at 2s or s/2,
//     and every target's GPU change at run-time scale 2 lies nearer twice
//     its change at scale 1 than once or four times it (a doubled or a
//     squared scale fails; the KL band alone admits a doubled one);
//   - an unadapted session batched with an adapted one (decode batch and a
//     scoring pack) bit-identical to the same session batched with an
//     unadapted peer;
//   - the no-adapter path: a session after ConfigureLora(nullptr), and the
//     model loaded without --lora, bit-identical to the base session;
//   - optional --draft mtp|dflash PATH: greedy speculative decoding with
//     trunk (and MTP block: attn_v and eh_proj) adapters equal to greedy
//     autoregressive decoding with the same adapters.
// Build: cmake --build --preset gpu-test --target qwen4exp_lora_model_test
// Run:   build/gpu-test/tests/models/qwen4exp/qwen4exp_lora_model_test
//          --model MODEL [--draft mtp|dflash PATH] [--prompt-tokens N]
//          [--exl3-experts] [--ratio-scale X] [--no-reference]
// The reference model is scalar: expect several minutes per target kind
// (hours on a large EXL3 model: --no-reference keeps the GPU-only checks).

#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/adapt/session_adaptation.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/quant/exl3/layout.hpp"
#include "src/core/sampling.hpp"
#include "src/models/qwen4exp/cpu_ops.hpp"
#include "src/models/qwen4exp/engine.hpp"
#include "src/models/qwen4exp/native_metadata.hpp"
#include "src/models/qwen4exp/native_weights.hpp"
#include "src/models/qwen4exp/ngram.hpp"
#include "src/models/qwen4exp/reference.hpp"

namespace {

namespace qfn = gufo::models::qwen4exp;
namespace sampling = gufo::sampling;
using gufo::core::GgmlType;

int failures = 0;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

void Expect(bool ok, const std::string& what) {
  std::cout << (ok ? "ok   " : "FAIL ") << what << '\n';
  if (!ok)
    ++failures;
}

float Half(float v) {
  return static_cast<float>(static_cast<_Float16>(v));
}

// --- Synthetic adapters ----------------------------------------------------

struct Pair {
  std::string base;  ///< the model tensor, e.g. "blk.3.attn_v.weight"
  std::uint32_t in, rank, out, experts;  ///< experts 0: dense
  std::vector<float> a;                  ///< [max(experts,1)][rank][in]
  std::vector<float> b;                  ///< [max(experts,1)][out][rank]
};

// A llama.cpp LoRA GGUF: F32 <base>.lora_a ne [in, rank(, experts)] and
// <base>.lora_b ne [rank, out(, experts)], no alpha (scale 1).
void WriteAdapter(const std::filesystem::path& path,
                  const std::vector<Pair>& pairs) {
  std::string out;
  const auto append = [&out](const void* data, std::size_t size) {
    out.append(static_cast<const char*>(data), size);
  };
  const auto pod = [&append](auto value) { append(&value, sizeof(value)); };
  const auto string = [&](std::string_view value) {
    pod(static_cast<std::uint64_t>(value.size()));
    append(value.data(), value.size());
  };
  const std::array<std::pair<std::string_view, std::string_view>, 3> meta = {{
      {"general.architecture", "qwen4exp"},
      {"general.type", "adapter"},
      {"adapter.type", "lora"},
  }};
  append("GGUF", 4);
  pod(std::uint32_t{3});
  pod(static_cast<std::uint64_t>(pairs.size() * 2));
  pod(static_cast<std::uint64_t>(meta.size()));
  for (const auto& [key, value] : meta) {
    string(key);
    pod(static_cast<std::uint32_t>(gufo::core::GgufValueType::kString));
    string(value);
  }
  std::vector<const std::vector<float>*> payloads;
  std::uint64_t offset = 0;
  for (const auto& p : pairs) {
    for (const bool is_a : {true, false}) {
      string(p.base + (is_a ? ".lora_a" : ".lora_b"));
      const std::uint64_t ne0 = is_a ? p.in : p.rank;
      const std::uint64_t ne1 = is_a ? p.rank : p.out;
      pod(static_cast<std::uint32_t>(p.experts ? 3 : 2));
      pod(ne0);
      pod(ne1);
      if (p.experts)
        pod(static_cast<std::uint64_t>(p.experts));
      pod(static_cast<std::uint32_t>(GgmlType::kF32));
      pod(offset);
      const auto& values = is_a ? p.a : p.b;
      payloads.push_back(&values);
      offset += (values.size() * 4 + 31) / 32 * 32;
    }
  }
  while (out.size() % 32)
    out.push_back('\0');
  for (const auto* values : payloads) {
    append(values->data(), values->size() * sizeof(float));
    while (out.size() % 32)
      out.push_back('\0');
  }
  std::ofstream(path, std::ios::binary)
      .write(out.data(), static_cast<std::streamsize>(out.size()));
}

// --- Merged weights for the reference --------------------------------------

constexpr std::uint64_t kMaxExl3Probe = std::uint64_t{1} << 24;

// The dense F32 rows of one (expert) matrix: [rows][cols]. EXL3 matrices
// are probed column by column through the reference projection; empty when
// one is too large to probe.
std::vector<float> DenseRows(const qfn::TensorRef& t, std::uint64_t expert) {
  std::vector<float> w(t.rows * t.cols);
  if (!t.exl3.empty()) {
    if (t.rows * t.cols > kMaxExl3Probe)
      return {};
    const auto& linear = t.exl3[expert];
    std::vector<float> x(t.cols, 0.0F);
    std::vector<float> complete(linear.view.n);
    for (std::uint64_t c = 0; c < t.cols; ++c) {
      x[c] = 1.0F;
      qfn::Exl3MatVec(linear, x, complete);
      x[c] = 0.0F;
      for (std::uint64_t r = 0; r < t.rows; ++r)
        w[r * t.cols + c] = complete[t.output_begin + r];
    }
    return w;
  }
  for (std::uint64_t r = 0; r < t.rows; ++r)
    qfn::cpu::DequantizeRow(t, expert, r, w.data() + r * t.cols);
  return w;
}

double Rms(std::span<const float> v) {
  double sum = 0;
  for (const float x : v)
    sum += double{x} * x;
  return v.empty() ? 0.0 : std::sqrt(sum / static_cast<double>(v.size()));
}

/// A merged copy of tensor `t` (W + B A per expert) owned by `storage`.
qfn::TensorRef Merge(const qfn::TensorRef& t, const Pair& p, float scale,
                     std::deque<std::vector<float>>& storage) {
  const std::uint64_t experts = std::max<std::uint64_t>(t.experts, 1);
  auto& merged = storage.emplace_back();
  merged.reserve(experts * t.rows * t.cols);
  for (std::uint64_t e = 0; e < experts; ++e) {
    auto w = DenseRows(t, e);
    Require(!w.empty(), std::string(t.name) + " is too large to merge");
    const float* a = p.a.data() + e * p.rank * p.in;
    const float* b = p.b.data() + e * p.out * p.rank;
    for (std::uint64_t o = 0; o < t.rows; ++o)
      for (std::uint64_t i = 0; i < t.cols; ++i) {
        double delta = 0;
        for (std::uint32_t r = 0; r < p.rank; ++r)
          delta += double{b[o * p.rank + r]} * a[r * p.in + i];
        w[o * t.cols + i] += static_cast<float>(scale * delta);
      }
    merged.insert(merged.end(), w.begin(), w.end());
  }
  qfn::TensorRef ref = t;
  ref.data = merged.data();
  ref.type = GgmlType::kF32;
  ref.exl3 = {};
  ref.output_begin = 0;
  ref.safetensors = false;
  ref.memory_owned = true;
  ref.file_offset = 0;
  return ref;
}

// --- Targets ---------------------------------------------------------------

struct Target {
  std::string name;                           ///< the adapter's name
  qfn::TensorRef qfn::LayerWeights::* field;  ///< null: the output head
  std::uint32_t layer;
  std::string tensor;  ///< GGUF tensor of the model
  float ratio;         ///< |delta| / |W x| the adapter aims at
  Pair pair;
};

qfn::TensorRef& Field(qfn::ModelWeights& w, const Target& t) {
  return t.field ? w.layers[t.layer].*(t.field) : w.output;
}

// RMS of expert 0. An EXL3 weight decodes one column per full matrix-vector
// product, so its whole dense copy costs rows x cols^2 scalar decodes (most
// of an hour for one c03 attention weight); 64 evenly spaced columns give
// the RMS the adapter's scale needs.
double WeightRms(const qfn::TensorRef& t) {
  if (t.exl3.empty())
    return Rms(DenseRows(t, 0));
  if (t.rows * t.cols > kMaxExl3Probe)
    return 0.02;
  const auto& linear = t.exl3[0];
  const std::uint64_t samples = std::min<std::uint64_t>(t.cols, 64);
  std::vector<float> x(t.cols, 0.0F);
  std::vector<float> complete(linear.view.n);
  double sum = 0;
  for (std::uint64_t i = 0; i < samples; ++i) {
    const std::uint64_t c = i * t.cols / samples;
    x[c] = 1.0F;
    qfn::Exl3MatVec(linear, x, complete);
    x[c] = 0.0F;
    for (std::uint64_t r = 0; r < t.rows; ++r) {
      const double v = complete[t.output_begin + r];
      sum += v * v;
    }
  }
  return std::sqrt(sum / static_cast<double>(samples * t.rows));
}

Pair RandomPair(const qfn::TensorRef& t, std::string base, float ratio,
                std::mt19937& rng) {
  constexpr std::uint32_t kRank = 8;
  Pair p{std::move(base),
         static_cast<std::uint32_t>(t.cols),
         kRank,
         static_cast<std::uint32_t>(t.rows),
         t.experts > 1 ? static_cast<std::uint32_t>(t.experts) : 0U,
         {},
         {}};
  const std::uint64_t experts = std::max<std::uint32_t>(p.experts, 1);
  // |B A x| / |W x| ~ rms(A) rms(B) sqrt(rank) / rms(W).
  const double w_rms = t.empty() ? 0.02 : WeightRms(t);
  const double a_range = 1.0;
  const double b_rms =
      ratio * w_rms / ((a_range / std::sqrt(3.0)) * std::sqrt(double{kRank}));
  std::uniform_real_distribution<float> ua(-1.0F, 1.0F);
  std::uniform_real_distribution<float> ub(
      static_cast<float>(-b_rms * std::sqrt(3.0)),
      static_cast<float>(b_rms * std::sqrt(3.0)));
  p.a.resize(experts * kRank * p.in);
  p.b.resize(experts * p.out * kRank);
  // F16-representable values: the device stores the pairs as F16.
  for (auto& v : p.a)
    v = Half(ua(rng));
  for (auto& v : p.b)
    v = Half(ub(rng));
  return p;
}

// --- Logit rows ------------------------------------------------------------

using Rows = std::vector<std::vector<float>>;

std::size_t ArgMax(std::span<const float> v) {
  return static_cast<std::size_t>(std::ranges::max_element(v) - v.begin());
}

// The prompt pass's last row, then one row per forced decode token.
Rows GpuRows(qfn::Session& s, std::span<const std::int32_t> prompt,
             std::span<const std::int32_t> forced) {
  std::string error;
  Rows rows;
  s.Reset();
  Require(s.Sync(prompt, &error), error);
  rows.emplace_back(s.Logits().begin(), s.Logits().end());
  for (const auto token : forced) {
    Require(s.Evaluate(token, &error), error);
    rows.emplace_back(s.Logits().begin(), s.Logits().end());
  }
  return rows;
}

Rows ReferenceRows(const qfn::ModelWeights& w, qfn::NgramTable* ngram,
                   std::span<const std::int32_t> prompt,
                   std::span<const std::int32_t> forced) {
  std::string error;
  qfn::ReferenceModel ref(
      w, ngram, static_cast<std::uint32_t>(prompt.size() + forced.size()));
  std::vector<float> logits(w.config.vocab_size);
  Rows rows;
  for (std::size_t i = 0; i < prompt.size(); ++i)
    Require(ref.Step(
                prompt[i],
                i + 1 == prompt.size() ? std::span(logits) : std::span<float>{},
                {}, &error),
            error);
  rows.push_back(logits);
  for (const auto token : forced) {
    Require(ref.Step(token, logits, {}, &error), error);
    rows.push_back(logits);
  }
  return rows;
}

bool SameBits(std::span<const float> x, std::span<const float> y) {
  return x.size() == y.size() &&
         std::memcmp(x.data(), y.data(), x.size_bytes()) == 0;
}

bool SameBits(const Rows& x, const Rows& y) {
  if (x.size() != y.size())
    return false;
  for (std::size_t i = 0; i < x.size(); ++i)
    if (!SameBits(x[i], y[i]))
      return false;
  return true;
}

// KL(p || q) of two logit rows' softmaxes.
double SoftmaxKl(std::span<const float> p, std::span<const float> q) {
  const double mp = *std::ranges::max_element(p);
  const double mq = *std::ranges::max_element(q);
  double zp = 0, zq = 0;
  for (std::size_t v = 0; v < p.size(); ++v) {
    zp += std::exp(double{p[v]} - mp);
    zq += std::exp(double{q[v]} - mq);
  }
  double sum = 0;
  for (std::size_t v = 0; v < p.size(); ++v) {
    const double lp = double{p[v]} - mp - std::log(zp);
    const double lq = double{q[v]} - mq - std::log(zq);
    sum += std::exp(lp) * (lp - lq);
  }
  return sum;
}

// The GPU's change (adapted - base) against the reference's (merged - base).
// Judged on the prompt row: there the GPU base agrees with the scalar
// reference to KL ~3e-5, while the decode rows of this short repetitive
// prompt carry 256-expert routing near-ties (GPU decode against GPU prefill
// of the same tokens differs by KL up to ~0.2, as KNOWHOW's decode-vs-prefill
// table records), so they are printed only. Once the adapter's effect
// exceeds the bases' own disagreement (KL), the adapted GPU must be as close
// to the adapted reference as the bases are, within 30 % of the adapter's own
// effect (a wrong sign or a doubled scale costs about 4x or 1x the effect);
// every judged change must point the reference's way (cos > 0.3).
bool DeltaMatches(const std::string& what, const Rows& gpu_base,
                  const Rows& gpu, const Rows& ref_base, const Rows& ref,
                  bool may_be_unjudged = false) {
  bool ok = true;
  for (std::size_t row = 0; row < gpu.size(); ++row) {
    double dot = 0, gg = 0, rr = 0, err = 0, base = 0, apart = 0;
    for (std::size_t v = 0; v < gpu[row].size(); ++v) {
      const double dg = double{gpu[row][v]} - gpu_base[row][v];
      const double dr = double{ref[row][v]} - ref_base[row][v];
      const double db = double{gpu_base[row][v]} - ref_base[row][v];
      dot += dg * dr;
      gg += dg * dg;
      rr += dr * dr;
      err += (dg - dr) * (dg - dr);
      base += double{ref_base[row][v]} * ref_base[row][v];
      apart += db * db;
    }
    const double cosine = dot / std::sqrt(std::max(gg * rr, 1e-300));
    const double relative = std::sqrt(err / std::max(rr, 1e-300));
    const double effect = std::sqrt(rr / std::max(base, 1e-300));
    // The bases' own disagreement in the same logit measure.
    const double disagreement = std::sqrt(apart / std::max(base, 1e-300));
    // KL(p || q) of the softmaxes: the adapted GPU against the adapted
    // reference, the bases against each other, and the adapter's own effect.
    const auto kl = SoftmaxKl;
    std::printf(
        "     %s row %zu: effect %.4f cos %.4f rel %.4f | KL adapted "
        "%.5f base %.5f effect %.5f gpu-effect %.5f\n",
        what.c_str(), row, effect, cosine, relative, kl(ref[row], gpu[row]),
        kl(ref_base[row], gpu_base[row]), kl(ref[row], ref_base[row]),
        kl(gpu[row], gpu_base[row]));
    (void)relative;
    if (row != 0)
      continue;
    const double kl_adapted = kl(ref[row], gpu[row]);
    const double kl_base = kl(ref_base[row], gpu_base[row]);
    const double kl_effect = kl(ref[row], ref_base[row]);
    const double kl_gpu_effect = kl(gpu[row], gpu_base[row]);
    // An effect below half the bases' own disagreement cannot be judged.
    if (kl_effect < std::max(1e-5, 0.5 * kl_base)) {
      // Below the bases' own disagreement: nothing to judge. Only the
      // kinds the caller lists may end here (the indexer below its top-k
      // budget selects every key whatever its projections).
      std::printf(
          "     %s: the adapter's effect (KL %.1e) is below the "
          "judging floor; not judged\n",
          what.c_str(), kl_effect);
      // Even unjudged, a reference change needs a GPU change: a dropped
      // adapter gives none. The indexer's reference change is exactly 0
      // while its top-k budget selects every key (this prompt length); a
      // longer prompt makes it active and its change must then exist.
      ok = ok && may_be_unjudged && (rr == 0 || gg > 0);
      continue;
    }
    // The GPU's own change must exist and be of the reference's size: a
    // dropped adapter gives 0, a doubled scale about 4x. Small effects are
    // noisy (the bases differ by KL ~3e-5), so the band is wide below
    // 4 x (base + 2e-5).
    const bool strong = kl_effect >= 4 * (kl_base + 2e-5);
    const double lo = strong ? 0.5 : 0.2, hi = strong ? 2.0 : 5.0;
    // The adapted GPU's distance from the adapted reference is judged only
    // once the effect exceeds the bases' own disagreement (KL): below it a
    // dropped adapter is as close as a correct one (about kl_base +
    // kl_effect), and route noise alone decides. Below it the band on the
    // GPU's own effect catches a dropped delta and the sign check (cos >
    // 0.3) a flipped one; a doubled scale is left to the strong kinds'
    // projection and the run-time scale sweep.
    const bool distance = kl_effect >= kl_base;
    // A strong change's direction is judged tightly (cos >= 0.9) only when
    // the logit change itself exceeds the bases' logit disagreement; a
    // smaller change's direction is bent by the routes' nonlinear
    // disagreement (blk.39 attn_k: KL effect 4.6e-4 yet a logit change 0.06
    // against a base disagreement 0.085 gives cos 0.78 on both the pass-3
    // and this binary), so there it needs cos >= 0.5. The projection, about
    // unbiased under that noise, is judged on every strong change.
    const bool directed = effect > disagreement;
    // The scale: a strong effect's logit change dg must lie nearer the
    // merged-weight change dr at s than at 2s or s/2, i.e. its projection
    // beta = <dg, dr> / <dr, dr> in (0.75, 1.5). The KL band above admits
    // a doubled scale (2x the KL effect at the band's edge).
    const double beta = dot / std::max(rr, 1e-300);
    if (strong)
      std::printf(
          "     %s: scale projection %.3f (merged at s: 1), logit change "
          "%.4f against the bases' %.4f%s\n",
          what.c_str(), beta, effect, disagreement,
          directed ? "" : "; direction judged loosely");
    ok = ok && (!distance || kl_adapted <= kl_base + 0.3 * kl_effect + 2e-5) &&
         kl_gpu_effect >= lo * kl_effect && kl_gpu_effect <= hi * kl_effect &&
         cosine > 0.3 &&
         (!strong ||
          (cosine >= (directed ? 0.9 : 0.5) && beta > 0.75 && beta < 1.5));
  }
  return ok;
}

// GPU only: the change at run-time scale 2 (d2) against the change at scale
// 1 (d1), both against the same base. A linear hook gives d2 = 2 d1; judged
// on the prompt row where the change is measurable and keeps its direction
// (cos >= 0.9; a strong late-layer change may bend), gamma = <d2, d1> /
// <d1, d1> must lie in (1.25, 3). A scale applied twice (s^2) gives 4, a
// dropped run-time scale 1 (with cos 1). The lower edge sits below 1.5
// because a bent response compresses gamma without any scale error (at 40
// tokens blk.39 attn_k: cos 0.90, gamma 1.44; blk.38 attn_gate: cos 0.91,
// gamma 1.36); every kind's run-time scale is the same shrink-kernel
// product (word scale x slot scale), which the linear kinds (the head,
// the shared and routed experts: gamma 1.75-2.0) judge tightly as well.
bool ScaleLinear(const std::string& what, const Rows& base, const Rows& one,
                 const Rows& two, bool advisory) {
  bool ok = true;
  bool judged = false;
  for (std::size_t row = 0; row < base.size(); ++row) {
    double d11 = 0, d12 = 0, d22 = 0, bb = 0;
    for (std::size_t v = 0; v < base[row].size(); ++v) {
      const double d1 = double{one[row][v]} - base[row][v];
      const double d2 = double{two[row][v]} - base[row][v];
      d11 += d1 * d1;
      d12 += d1 * d2;
      d22 += d2 * d2;
      bb += double{base[row][v]} * base[row][v];
    }
    const double effect = std::sqrt(d11 / std::max(bb, 1e-300));
    const double cosine = d12 / std::sqrt(std::max(d11 * d22, 1e-300));
    const double gamma = d12 / std::max(d11, 1e-300);
    std::printf(
        "     %s row %zu: scale 2 vs 1: effect %.2e cos %.4f gamma "
        "%.3f\n",
        what.c_str(), row, effect, cosine, gamma);
    // The prompt row only, as DeltaMatches: the forced decode rows carry
    // routing near-ties a doubled change may tip.
    if (row != 0 || effect < 1e-4 || cosine < 0.9)
      continue;
    judged = true;
    ok = ok && (advisory || (gamma > 1.25 && gamma < 3.0));
  }
  if (!judged)
    std::printf(
        "     %s: no row with a measurable linear change; scale "
        "sweep not judged\n",
        what.c_str());
  return ok;
}

struct Args {
  std::string model;
  std::string draft_kind;
  std::string draft_path;
  std::uint32_t prompt_tokens = 40;
  bool exl3_experts = false;
  bool no_reference = false;
  /// Multiplies every adapter's aimed ratio. At 1 most single-matrix
  /// effects on the last layers stay below the bases' disagreement.
  float ratio_scale = 10.0F;
};

Args Parse(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      args.model = argv[++i];
    } else if (arg == "--draft" && i + 2 < argc) {
      args.draft_kind = argv[++i];
      args.draft_path = argv[++i];
    } else if (arg == "--exl3-experts") {
      args.exl3_experts = true;
    } else if (arg == "--no-reference") {
      args.no_reference = true;
    } else if (arg == "--prompt-tokens" && i + 1 < argc) {
      const std::string_view v = argv[++i];
      std::from_chars(v.data(), v.data() + v.size(), args.prompt_tokens);
    } else if (arg == "--ratio-scale" && i + 1 < argc) {
      args.ratio_scale = std::stof(argv[++i]);
    } else {
      args.model.clear();
      break;
    }
  }
  return args;
}

}  // namespace

int main(int argc, char** argv) {
  const auto args = Parse(argc, argv);
  if (args.model.empty() || args.prompt_tokens < 2 ||
      (!args.draft_kind.empty() && args.draft_kind != "mtp" &&
       args.draft_kind != "dflash")) {
    std::cerr << "Usage: lora_model_test --model MODEL [--draft mtp|dflash "
                 "PATH] [--prompt-tokens N] [--exl3-experts] [--ratio-scale X] "
                 "[--no-reference]\n";
    return 77;
  }
  try {
    std::string error;
    auto reader = qfn::OpenArtifactMetadata(args.model, &error);
    Require(reader != nullptr, error);
    const bool exl3 =
        reader->FindMetadata(gufo::quant::exl3::kCheckpointKey) != nullptr;
    auto weights = exl3 ? qfn::LoadExl3Model(args.model, *reader,
                                             qfn::kDefaultHcMode, &error)
                        : qfn::ModelWeights::Bind(*reader, &error);
    Require(weights.has_value(), error);
    const auto& c = weights->config;
    std::unique_ptr<qfn::NgramTable> ngram;
    if (c.ple_layer >= 0) {
      ngram =
          qfn::NgramTable::ForModel(args.model, *reader, *weights, {}, &error);
      Require(ngram != nullptr, error);
    }

    // The last linear and the last attention layer carry the targets of the
    // merged-weight checks: a change in an early layer passes through every
    // later MoE router, whose top-k picks flip under perturbations far below
    // the GPU's own rounding differences from the scalar reference, so its
    // logit change is not a function of the adapter alone (KNOWHOW "Combined
    // pass 3"). The GPU-only checks (mixed batches, speculative decoding)
    // also run adapters on the first linear and attention layers.
    std::optional<std::uint32_t> linear, attention, first_linear,
        first_attention;
    for (std::uint32_t l = 0; l < c.num_layers; ++l) {
      (c.IsLinearLayer(l) ? linear : attention) = l;
      auto& first = c.IsLinearLayer(l) ? first_linear : first_attention;
      if (!first)
        first = l;
    }
    Require(attention.has_value(), "the model has no attention layer");
    using L = qfn::LayerWeights;
    struct Spec {
      const char* gguf;
      qfn::TensorRef L::* field;
      bool linear_layer;
      float ratio;
    };
    std::vector<Spec> specs = {
        {"attn_q", &L::attn_q, false, 0.05F},
        {"attn_k", &L::attn_k, false, 0.05F},
        {"attn_v", &L::attn_v, false, 0.05F},
        {"attn_output", &L::attn_out, false, 0.05F},
        {"indexer.q_proj", &L::indexer_q, false, 0.05F},
        {"indexer.k_proj", &L::indexer_k, false, 0.05F},
        {"attn_qkv", &L::ssm_qkv, true, 0.05F},
        {"attn_gate", &L::ssm_gate, true, 0.05F},
        {"ssm_alpha", &L::ssm_alpha, true, 0.05F},
        {"ssm_beta", &L::ssm_beta, true, 0.05F},
        {"ssm_out", &L::ssm_out, true, 0.05F},
        {"ffn_gate_inp", &L::router, false, 0.02F},
        {"ffn_gate_shexp", &L::shexp_gate, false, 0.05F},
        {"ffn_up_shexp", &L::shexp_up, false, 0.05F},
        {"ffn_down_shexp", &L::shexp_down, false, 0.05F},
    };
    if (!exl3 || args.exl3_experts) {
      // EXL3 merges probe every expert column by column: opt-in.
      specs.push_back({"ffn_gate_exps", &L::ffn_gate_exps, false, 0.05F});
      specs.push_back({"ffn_up_exps", &L::ffn_up_exps, false, 0.05F});
      specs.push_back({"ffn_down_exps", &L::ffn_down_exps, false, 0.05F});
    }
    std::mt19937 rng(20261205);
    std::vector<Target> targets;
    if (!exl3 || weights->output.exl3.empty() ||
        weights->output.rows * weights->output.cols <= kMaxExl3Probe) {
      Target head{"head", nullptr, 0, "output.weight", 0.05F * args.ratio_scale,
                  {}};
      head.pair = RandomPair(weights->output, head.tensor, head.ratio, rng);
      targets.push_back(std::move(head));
    } else {
      std::cout << "skip head merged reference (EXL3 head too large to "
                   "probe); the mixed and no-adapter checks still cover it\n";
    }
    // Targets of every kind on the given layers, named prefix + kind.
    const auto add_targets = [&](std::vector<Target>& out,
                                 const std::string& prefix,
                                 std::optional<std::uint32_t> lin,
                                 std::optional<std::uint32_t> att,
                                 float scale) {
      for (const auto& spec : specs) {
        if (spec.linear_layer && !lin)
          continue;
        const auto layer = spec.linear_layer ? *lin : *att;
        const auto& t = weights->layers[layer].*(spec.field);
        if (t.empty())
          continue;
        if (!t.exl3.empty() && t.rows * t.cols > kMaxExl3Probe) {
          std::cout << "skip " << spec.gguf << " (EXL3, too large to probe)\n";
          continue;
        }
        Target target{
            prefix + spec.gguf,
            spec.field,
            layer,
            "blk." + std::to_string(layer) + "." + spec.gguf + ".weight",
            spec.ratio * scale,
            {}};
        target.pair = RandomPair(t, target.tensor, target.ratio, rng);
        out.push_back(std::move(target));
      }
    };
    add_targets(targets, "", linear, attention, args.ratio_scale);
    // The head is global: the early set shares it (at the scaled ratio).
    std::vector<Target> early;
    if (!targets.empty() && targets.front().field == nullptr)
      early.push_back(targets.front());
    // Unscaled: on the first layers the base ratios already move every
    // later layer.
    add_targets(early, "early.", first_linear, first_attention, 1.0F);

    const auto dir = std::filesystem::temp_directory_path() /
                     ("gufo-lora-model-" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    // Sessions hold the prompt, the forced rows and the speculative check's
    // generated tokens (--prompt-tokens 1100 reaches WmmaAdaptedExperts).
    const std::uint32_t context =
        std::max<std::uint32_t>(1024, args.prompt_tokens + 64);
    qfn::ModelOptions options;
    options.max_context = std::max<std::uint32_t>(4096, context);
    for (const auto* set : {&targets, &early})
      for (const auto& t : *set) {
        if (set == &early && t.field == nullptr)
          continue;  // the head, already written
        const auto path = dir / (t.name + ".gguf");
        WriteAdapter(path, {t.pair});
        options.lora.push_back({t.name, path.string(), 1.0F});
      }
    // The MTP block's attention value projection (the draft sidecar's
    // blk.{num_layers}): exercised by the speculative check only.
    std::optional<Pair> mtp_pair;
    if (args.draft_kind == "mtp") {
      options.mtp_model_path = args.draft_path;
      qfn::TensorRef shape;
      shape.cols = c.hidden_size;
      shape.rows = c.AttentionKvDim();
      mtp_pair = RandomPair(
          shape, "blk." + std::to_string(c.num_layers) + ".attn_v.weight",
          0.05F, rng);
      WriteAdapter(dir / "mtp_v.gguf", {*mtp_pair});
      options.lora.push_back({"mtp_v", (dir / "mtp_v.gguf").string(), 1.0F});
      // eh_proj over [embedding | hidden]: its A splits into the two
      // halves the runtime projects separately.
      qfn::TensorRef eh;
      eh.cols = 2 * c.hidden_size;
      eh.rows = c.hidden_size;
      const auto eh_pair = RandomPair(
          eh, "blk." + std::to_string(c.num_layers) + ".nextn.eh_proj.weight",
          0.05F, rng);
      WriteAdapter(dir / "mtp_eh.gguf", {eh_pair});
      options.lora.push_back({"mtp_eh", (dir / "mtp_eh.gguf").string(), 1.0F});
    } else if (args.draft_kind == "dflash") {
      options.dflash_model_path = args.draft_path;
    }

    // Prompt and two forced decode tokens.
    auto model = qfn::Model::Load(args.model, options, &error);
    Require(model != nullptr, error);
    auto prompt = model->Tokenize(
        "Write a short note about why rivers bend over time, and how the "
        "outer bank erodes faster than the inner one, in plain words.");
    while (prompt.size() < args.prompt_tokens)
      prompt.insert(prompt.end(), prompt.begin(), prompt.end());
    prompt.resize(args.prompt_tokens);
    const std::array<std::int32_t, 2> forced{prompt[1], prompt[2]};
    const auto select = [&](std::initializer_list<std::string> names) {
      std::vector<gufo::adapt::LoraChoice> choices;
      for (const auto& n : names)
        choices.push_back({n, std::nullopt});
      return std::make_shared<const gufo::adapt::SessionLoras>(
          model->Loras()->Select(choices));
    };
    const auto mode = gufo::core::SessionMode::kAutoregressive;
    auto session = model->CreateSession(mode, context, &error);
    Require(session != nullptr, error);
    const auto gpu_base = GpuRows(*session, prompt, forced);
    // A session with body adapters runs the adapted layers on the plain GEMM
    // plus the standalone add-term (ARCHITECTURE.md section 5), whose
    // arithmetic need not match the fused production kernels bit for bit.
    // A body adapter's change is therefore measured from the same plan at
    // scale 0 (each term adds exactly 0); head-only adapters keep the
    // production plan.
    Rows gpu_hooked = gpu_base;
    for (const auto& t : targets)
      if (t.field != nullptr) {
        session->ConfigureLora(
            std::make_shared<const gufo::adapt::SessionLoras>(
                model->Loras()->Select(
                    std::vector<gufo::adapt::LoraChoice>{{t.name, 0.0F}})));
        gpu_hooked = GpuRows(*session, prompt, forced);
        session->ConfigureLora(nullptr);
        break;
      }
    const auto base_for = [&](const Target& t) -> const Rows& {
      return t.field != nullptr ? gpu_hooked : gpu_base;
    };
    std::printf(
        "     adapted plan at scale 0, row 0: KL to the production "
        "plan %.2e\n",
        SoftmaxKl(gpu_base[0], gpu_hooked[0]));
    // --no-reference: the scalar F32 reference of a large EXL3 model runs
    // for hours; the GPU-only checks below still run.
    if (args.no_reference) {
      std::cout << "skip merged-weight checks (--no-reference)\n";
    } else {
      std::cout << "reference base pass (" << prompt.size() << " tokens)\n";
      const auto ref_base =
          ReferenceRows(*weights, ngram.get(), prompt, forced);
      for (std::size_t row = 0; row < ref_base.size(); ++row) {
        double err = 0, norm = 0;
        for (std::size_t v = 0; v < ref_base[row].size(); ++v) {
          const double d = double{gpu_base[row][v]} - ref_base[row][v];
          err += d * d;
          norm += double{ref_base[row][v]} * ref_base[row][v];
        }
        std::printf("     base row %zu: |gpu - reference| / |reference| %.4f\n",
                    row, std::sqrt(err / std::max(norm, 1e-300)));
      }
      // Every merged-weight criterion is relative to this agreement.
      Expect(SoftmaxKl(ref_base[0], gpu_base[0]) < 1e-3,
             "base prompt row: the GPU agrees with the reference (KL < 1e-3)");
      // The decode rows against a prefill of the same tokens (GPU only).
      for (std::size_t k = 1; k <= forced.size(); ++k) {
        std::vector<std::int32_t> longer(prompt.begin(), prompt.end());
        longer.insert(longer.end(), forced.begin(), forced.begin() + k);
        session->Reset();
        Require(session->Sync(longer, &error), error);
        double err = 0, norm = 0;
        for (std::size_t v = 0; v < gpu_base[k].size(); ++v) {
          const double d = double{session->Logits()[v]} - gpu_base[k][v];
          err += d * d;
          norm += double{gpu_base[k][v]} * gpu_base[k][v];
        }
        std::printf(
            "     base row %zu: |gpu prefill - gpu decode| / |decode| "
            "%.4f, argmax %zu / %zu\n",
            k, std::sqrt(err / std::max(norm, 1e-300)),
            ArgMax(session->Logits()), ArgMax(gpu_base[k]));
      }

      // One adapter per target kind against its merged weight.
      for (const auto& t : targets) {
        session->ConfigureLora(select({t.name}));
        const auto gpu = GpuRows(*session, prompt, forced);
        std::deque<std::vector<float>> storage;
        auto merged = *weights;
        Field(merged, t) = Merge(Field(*weights, t), t.pair, 1.0F, storage);
        const auto ref = ReferenceRows(merged, ngram.get(), prompt, forced);
        // Known below the judging floor at this prompt length: the indexer
        // (every key fits its budget) and the DeltaNet gates ssm_alpha (the
        // decay saturates) and ssm_beta (the sigmoid write strength: KL
        // effect 1.3e-5 against the floor max(1e-5, kl_base / 2), about
        // 1.5e-5, the same on the pass-3 binary). Their GPU change must
        // still exist (DeltaMatches).
        const bool unjudged_ok = t.name.starts_with("indexer.") ||
                                 t.name == "ssm_alpha" || t.name == "ssm_beta";
        Expect(
            DeltaMatches(t.name, base_for(t), gpu, ref_base, ref, unjudged_ok),
            "merged-weight match: " + t.name + " (" + t.tensor + ")");
      }

      // Stacking: the first two targets on one session.
      if (targets.size() >= 2) {
        const auto& x = targets[0];
        const auto& y = targets[targets.size() / 2];
        session->ConfigureLora(select({x.name, y.name}));
        const auto gpu = GpuRows(*session, prompt, forced);
        std::deque<std::vector<float>> storage;
        auto merged = *weights;
        Field(merged, x) = Merge(Field(*weights, x), x.pair, 1.0F, storage);
        Field(merged, y) = Merge(Field(merged, y), y.pair, 1.0F, storage);
        const auto ref = ReferenceRows(merged, ngram.get(), prompt, forced);
        Expect(DeltaMatches("stacked", x.field ? base_for(x) : base_for(y), gpu,
                            ref_base, ref),
               "stacked " + x.name + " + " + y.name);
      }
    }

    // The run-time scale of every target (GPU only).
    for (const auto& t : targets) {
      std::vector<gufo::adapt::LoraChoice> one{{t.name, 1.0F}};
      std::vector<gufo::adapt::LoraChoice> two{{t.name, 2.0F}};
      session->ConfigureLora(std::make_shared<const gufo::adapt::SessionLoras>(
          model->Loras()->Select(one)));
      const auto at_one = GpuRows(*session, prompt, forced);
      session->ConfigureLora(std::make_shared<const gufo::adapt::SessionLoras>(
          model->Loras()->Select(two)));
      const auto at_two = GpuRows(*session, prompt, forced);
      // Not linear by construction: the indexer's top-k selection and the
      // saturating decay gate (ssm_alpha) are logged, not judged.
      const bool advisory =
          t.name.starts_with("indexer.") || t.name == "ssm_alpha";
      Expect(ScaleLinear(t.name, base_for(t), at_one, at_two, advisory),
             "run-time scale 2 doubles the change: " + t.name);
    }

    // No adapter after an adapted request.
    session->ConfigureLora(nullptr);
    Expect(SameBits(GpuRows(*session, prompt, forced), gpu_base),
           "ConfigureLora(nullptr) restores the base bits");

    // Mixed batches: an unadapted session next to an adapted one keeps the
    // bits it has next to an unadapted peer.
    std::vector<std::string> all_names;
    for (std::size_t i = 0; i < early.size() && all_names.size() < 4; ++i)
      all_names.push_back(early[(i * 5) % early.size()].name);
    std::ranges::sort(all_names);
    all_names.erase(std::ranges::unique(all_names).begin(), all_names.end());
    std::vector<gufo::adapt::LoraChoice> stacked_choices;
    for (const auto& n : all_names)
      stacked_choices.push_back({n, std::nullopt});
    const auto stacked = std::make_shared<const gufo::adapt::SessionLoras>(
        model->Loras()->Select(stacked_choices));
    std::array<std::unique_ptr<qfn::Session>, 4> s;
    for (auto& one : s) {
      one = model->CreateSession(mode, context, &error);
      Require(one != nullptr, error);
    }
    s[0]->ConfigureLora(stacked);
    for (auto& one : s)
      Require(one->Sync(prompt, &error), error);
    const auto pair_step = [&](qfn::Session& a, qfn::Session& b) {
      qfn::Session::BatchOutcome oa, ob;
      const std::array requests{
          qfn::Session::AdvanceRequest{&a, forced[0], &oa},
          qfn::Session::AdvanceRequest{&b, forced[0], &ob}};
      Require(qfn::Session::EvaluateBatch(requests, &error), error);
    };
    pair_step(*s[0], *s[1]);
    pair_step(*s[2], *s[3]);
    Expect(SameBits(s[1]->Logits(), s[2]->Logits()) &&
               SameBits(s[2]->Logits(), s[3]->Logits()),
           "decode batch: an unadapted session keeps its bits beside an "
           "adapted one");
    Expect(!SameBits(s[0]->Logits(), s[1]->Logits()),
           "decode batch: the adapted session's logits change");
    {
      auto alone = model->CreateSession(mode, context, &error);
      Require(alone != nullptr, error);
      alone->ConfigureLora(stacked);
      Require(alone->Sync(prompt, &error) && alone->Evaluate(forced[0], &error),
              error);
      double err = 0, norm = 0;
      for (std::size_t v = 0; v < alone->Logits().size(); ++v) {
        const double d = double{s[0]->Logits()[v]} - alone->Logits()[v];
        const double delta = double{alone->Logits()[v]} - s[1]->Logits()[v];
        err += d * d;
        norm += delta * delta;
      }
      // Control: the same comparison without adapters (s[1] decoded in a
      // batch against an unadapted session decoded alone).
      auto plain = model->CreateSession(mode, context, &error);
      Require(plain != nullptr, error);
      Require(plain->Sync(prompt, &error) && plain->Evaluate(forced[0], &error),
              error);
      double control = 0;
      for (std::size_t v = 0; v < plain->Logits().size(); ++v) {
        const double d = double{s[1]->Logits()[v]} - plain->Logits()[v];
        control += d * d;
      }
      std::printf(
          "     decode batch vs alone: adapted err %.3e, unadapted "
          "err %.3e, adapter delta %.3e\n",
          err, control, norm);
      // The per-kind checks below rely on a 2-row batch decoding like one
      // row, bit for bit.
      Expect(control == 0,
             "decode batch: an unadapted session equals it decoded alone");
      Expect(err <= 1e-4 * norm + 1e-6,
             "decode batch: the adapted session matches it decoded alone");
    }
    // Each kind alone (both layer sets): an adapted session decoded beside
    // an unadapted one equals it decoded alone, bit for bit (as the
    // unadapted sessions above).
    for (const auto* set : {&early, &targets})
      for (const auto& t : *set) {
        if (set == &targets && t.field == nullptr)
          continue;  // the head ran in the early set
        const auto one = select({t.name});
        auto a = model->CreateSession(mode, context, &error);
        auto b = model->CreateSession(mode, context, &error);
        auto alone = model->CreateSession(mode, context, &error);
        Require(a && b && alone, error);
        a->ConfigureLora(one);
        alone->ConfigureLora(one);
        Require(a->Sync(prompt, &error) && b->Sync(prompt, &error) &&
                    alone->Sync(prompt, &error) &&
                    alone->Evaluate(forced[0], &error),
                error);
        pair_step(*a, *b);
        if (!SameBits(a->Logits(), alone->Logits())) {
          double err = 0, delta = 0;
          for (std::size_t v = 0; v < alone->Logits().size(); ++v) {
            const double d = double{a->Logits()[v]} - alone->Logits()[v];
            const double e = double{alone->Logits()[v]} - b->Logits()[v];
            err += d * d;
            delta += e * e;
          }
          std::printf(
              "     %s: |batch - alone| %.3e against the adapter's "
              "change %.3e\n",
              t.name.c_str(), std::sqrt(err), std::sqrt(delta));
        }
        Expect(SameBits(a->Logits(), alone->Logits()),
               "decode batch: " + t.name + " (" + t.tensor +
                   ") beside an unadapted session equals it alone");
      }
    if (qfn::Session::ScorePackRows(*model) > 0) {
      const auto answer = model->Tokenize(" Water moves faster outside.");
      std::array<std::vector<sampling::TokenLogprobs>, 4> scored;
      std::array<std::string, 4> errors;
      std::array<bool, 4> ok{};
      for (auto& one : s)
        one->Reset();
      const auto pack = [&](std::size_t x, std::size_t y) {
        const std::array requests{
            qfn::Session::ScoreRequest{s[x].get(), prompt, answer, &scored[x],
                                       &errors[x], &ok[x]},
            qfn::Session::ScoreRequest{s[y].get(), prompt, answer, &scored[y],
                                       &errors[y], &ok[y]}};
        qfn::Session::ScoreBatch(requests);
        Require(ok[x] && ok[y], errors[x] + errors[y]);
      };
      pack(0, 1);
      pack(2, 3);
      bool same = scored[1].size() == scored[2].size();
      bool changed = false;
      for (std::size_t i = 0; same && i < scored[1].size(); ++i) {
        same = scored[1][i].selected.token == scored[2][i].selected.token &&
               std::bit_cast<std::uint64_t>(scored[1][i].selected.logprob) ==
                   std::bit_cast<std::uint64_t>(scored[2][i].selected.logprob);
        changed = changed || scored[0][i].selected.logprob !=
                                 scored[1][i].selected.logprob;
      }
      Expect(same,
             "score pack: an unadapted session keeps its bits beside "
             "an adapted one");
      Expect(changed, "score pack: the adapted session's scores change");
    }

    // Greedy speculative decoding with adapters equals greedy AR decoding.
    if (!args.draft_kind.empty()) {
      auto loras = stacked;
      if (mtp_pair) {
        auto names = stacked_choices;
        names.push_back({"mtp_v", std::nullopt});
        names.push_back({"mtp_eh", std::nullopt});
        loras = std::make_shared<const gufo::adapt::SessionLoras>(
            model->Loras()->Select(names));
      }
      constexpr std::size_t kTokens = 24;
      auto ar = model->CreateSession(mode, context, &error);
      auto spec = model->CreateSession(gufo::core::SessionMode::kSpeculative,
                                       context, &error);
      Require(ar && spec, error);
      ar->ConfigureLora(loras);
      spec->ConfigureLora(loras);
      Require(ar->Sync(prompt, &error) && spec->Sync(prompt, &error), error);
      std::vector<std::int32_t> expected;
      for (std::size_t i = 0; i < kTokens; ++i) {
        const auto token = static_cast<std::int32_t>(ArgMax(ar->Logits()));
        expected.push_back(token);
        Require(ar->Evaluate(token, &error), error);
      }
      sampling::SamplerState sampler(sampling::SamplingConfig{});
      std::vector<std::int32_t> got;
      while (got.size() < kTokens) {
        qfn::Session::DecodeResult result;
        Require(spec->DecodeStep(kTokens - got.size(), sampler, &result, &error,
                                 false),
                error);
        Require(!result.tokens.empty(), "a decode step produced no token");
        got.insert(got.end(), result.tokens.begin(), result.tokens.end());
      }
      got.resize(kTokens);
      Expect(got == expected,
             "greedy " + args.draft_kind + " with adapters equals greedy AR");
    }

    // The model loaded without --lora: the base session's bits.
    for (auto& one : s)
      one.reset();
    session.reset();
    model.reset();
    auto plain_options = options;
    plain_options.lora.clear();
    auto plain = qfn::Model::Load(args.model, plain_options, &error);
    Require(plain != nullptr, error);
    auto fresh = plain->CreateSession(mode, context, &error);
    Require(fresh != nullptr, error);
    Expect(SameBits(GpuRows(*fresh, prompt, forced), gpu_base),
           "a model without --lora gives the base session's bits");
    std::filesystem::remove_all(dir);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
  if (failures) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "lora model: all checks passed\n";
  return 0;
}
