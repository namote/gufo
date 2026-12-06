// Which decode kernels each layer of an Inkling 2 Mini GGUF takes, from the
// tensor types alone (host-only, so the plan test runs without a GPU).
// Engine::Impl::InitDecode applies it; fast.hpp and fast_bf16.hpp hold the
// kernels. A layer is fast when its five attention projections, output
// projection and experts each have a fast kernel: Q8_0 (and NVFP4 experts) in
// the integer tier, BF16 (and MXFP8 experts) in the exact BF16 tier (see
// I7A-DESIGN.md, I9-DESIGN.md); anything
// else runs the generic kernels of kernels.hpp, one session at a time.
#pragma once

#include <array>
#include <cstdint>
#include <span>

#include "src/kernels/rocm/moe/shape.hpp"

namespace gufo::models::inkling2::fast {

/// ggml type ids the plan distinguishes (the values stored in a GGUF).
inline constexpr int kPlanF32 = 0, kPlanF16 = 1, kPlanQ8_0 = 8, kPlanBF16 = 30,
                     kPlanNvfp4 = 40;
/// Native MXFP8 experts (tensor_ref.hpp kMxfp8E4m3): the BF16 tier's
/// arithmetic on their exact BF16 values (mxfp8.hpp).
inline constexpr int kPlanMxfp8 = 1000;
/// Absent tensor (the conv-tap projections of sliding-window layers).
inline constexpr int kPlanNone = -1;

/// The tensor types of one physical layer.
struct LayerTypes {
  bool global = false;
  int q = kPlanNone, k = kPlanNone, v = kPlanNone, gate = kPlanNone,
      rel = kPlanNone;
  int out = kPlanNone;
  int sink = kPlanNone, kconv = kPlanNone, vconv = kPlanNone;
  int gate_up = kPlanNone, down = kPlanNone;
};

/// Expert format of the integer tier (the values of fast::kFmtQ8 / kFmtNvfp4),
/// or none.
inline constexpr int kPlanMoeNone = -1, kPlanMoeQ8 = 0, kPlanMoeNvfp4 = 1;

struct LayerPlan {
  bool proj = false;       // q, gate, rel, k, v Q8_0 (ProjMulti / ProjMma)
  bool bproj = false;      // the same five BF16 (GemvBf16)
  bool tiny = false;       // sink / conv-tap projections F32, F16 or BF16
  bool btiny = false;      // with bproj: they are BF16 and join its launch
  bool oproj = false;      // attn_output Q8_0
  bool boproj = false;     // attn_output BF16
  int moe = kPlanMoeNone;  // integer-tier experts
  bool bmoe = false;       // BF16 or MXFP8 experts (MoeGemvBf16)
  bool bmx = false;        // with bmoe: the experts are MXFP8
};

struct DecodePlan {
  std::array<LayerPlan, 24> layer{};
  bool head_fast = false;  // Q8_0 LM head
  bool head_bf16 = false;  // BF16 LM head
  /// Every visit and the head have batched kernels: DecodeBatch runs
  /// several sessions as one step and Verify takes several rows.
  bool batch_capable = false;
};

[[nodiscard]] constexpr bool PlanSmallType(int t) {
  return t == kPlanF32 || t == kPlanF16 || t == kPlanBF16;
}

/// The plan of `layers` (24 entries) with LM head type `output`. `n_embd`
/// and `n_ff` are the input and activation widths of an expert.
[[nodiscard]] constexpr DecodePlan PlanDecode(
    std::span<const LayerTypes> layers, int output, int n_embd, int n_ff) {
  DecodePlan p{};
  namespace moe = ::gufo::hip::moe;
  // The batched attention/controller layout still uses the model's hidden
  // stride.
  const bool batch_hidden = n_embd == 2304;
  bool all = batch_hidden && layers.size() == p.layer.size();
  for (std::size_t il = 0; il < layers.size() && il < p.layer.size(); ++il) {
    const LayerTypes& t = layers[il];
    LayerPlan& f = p.layer[il];
    const auto five = [&](int ty) {
      return t.q == ty && t.k == ty && t.v == ty && t.gate == ty && t.rel == ty;
    };
    f.proj = five(kPlanQ8_0);
    f.bproj = !f.proj && batch_hidden && five(kPlanBF16);
    f.oproj = t.out == kPlanQ8_0;
    f.boproj = !f.oproj && t.out == kPlanBF16;
    f.tiny = PlanSmallType(t.sink) &&
             (!t.global || (PlanSmallType(t.kconv) && PlanSmallType(t.vconv)));
    f.btiny = f.bproj && t.sink == kPlanBF16 &&
              (!t.global || (t.kconv == kPlanBF16 && t.vconv == kPlanBF16));
    if (t.gate_up == t.down) {
      if (t.gate_up == kPlanQ8_0 && moe::kQ8Experts.Supports(n_embd, n_ff))
        f.moe = kPlanMoeQ8;
      if (t.gate_up == kPlanNvfp4 && moe::kNvfp4Experts.Supports(n_embd, n_ff))
        f.moe = kPlanMoeNvfp4;
      f.bmx = t.gate_up == kPlanMxfp8 && moe::kMxExperts.Supports(n_embd, n_ff);
      f.bmoe = f.bmx || (t.gate_up == kPlanBF16 &&
                         moe::kBf16Experts.Supports(n_embd, n_ff));
    }
    all = all && (f.proj || f.bproj) && (f.oproj || f.boproj) && f.tiny &&
          (f.moe != kPlanMoeNone || f.bmoe);
  }
  p.head_fast = output == kPlanQ8_0;
  p.head_bf16 = output == kPlanBF16 && batch_hidden;
  p.batch_capable = all && (p.head_fast || p.head_bf16);
  return p;
}

}  // namespace gufo::models::inkling2::fast
