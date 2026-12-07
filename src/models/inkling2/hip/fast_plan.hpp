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
#include <vector>

#include "src/families/decoder/projection.hpp"
#include "src/kernels/rocm/moe/formats.hpp"
#include "src/models/inkling2/config.hpp"

namespace gufo::models::inkling2::fast {

// Global convolution histories pack K, V, attention and FFN channels
// in that order. The fast kernels bind their residual row stride from it.
inline constexpr int kDecodeKvStride = kKvRowBytes / sizeof(std::uint16_t);
inline constexpr int kDecodeConvChannels =
    kConvBytesPerVisit / (3 * sizeof(float));
inline constexpr int kDecodeHiddenStride =
    (kDecodeConvChannels - 2 * kDecodeKvStride) / 2;

[[nodiscard]] constexpr bool FitsDecodeHistory(int hidden) {
  // The two residual planes and the K/V planes must fill the resident row.
  return hidden > 0 && (2 * std::int64_t{hidden} + 2 * kDecodeKvStride) *
                               (3 * sizeof(float)) ==
                           kConvBytesPerVisit;
}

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
  std::vector<LayerPlan> layer;
  bool head_fast = false;  // Q8_0 LM head
  bool head_bf16 = false;  // BF16 LM head
  /// Every visit and the head have batched kernels: DecodeBatch runs
  /// several sessions as one step and Verify takes several rows.
  bool batch_capable = false;
};

/// The plan of `layers` with LM head type `output`. `n_embd`
/// and `n_ff` are the input and activation widths of an expert.
[[nodiscard]] constexpr DecodePlan PlanDecode(
    std::span<const LayerTypes> layers, int output, int n_embd, int n_ff,
    unsigned physical_layers) {
  DecodePlan p{};
  p.layer.resize(layers.size());
  namespace moe = ::gufo::hip::moe;
  bool all = !layers.empty() && layers.size() == physical_layers;
  for (std::size_t il = 0; il < layers.size(); ++il) {
    const LayerTypes& t = layers[il];
    LayerPlan& f = p.layer[il];
    using core::GgmlType;
    using core::weights::IsFloatWeight;
    const auto input = unsigned(n_embd);
    const auto dense = [&](int type) {
      return families::decoder::BindResidentProjection(
          static_cast<GgmlType>(type), 1, input);
    };
    const std::array projections{dense(t.q), dense(t.k), dense(t.v),
                                 dense(t.gate), dense(t.rel)};
    f.proj = std::ranges::all_of(
        projections, &families::decoder::ResidentProjectionRows::packed);
    f.bproj = std::ranges::all_of(
        projections, &families::decoder::ResidentProjectionRows::widened);
    const auto writer = dense(t.out);
    f.oproj = writer.packed;
    f.boproj = writer.widened;
    f.tiny = IsFloatWeight(static_cast<GgmlType>(t.sink)) &&
             (!t.global || (IsFloatWeight(static_cast<GgmlType>(t.kconv)) &&
                            IsFloatWeight(static_cast<GgmlType>(t.vconv))));
    f.btiny = f.bproj && dense(t.sink).widened &&
              (!t.global || (dense(t.kconv).widened && dense(t.vconv).widened));

    const auto gate = static_cast<GgmlType>(t.gate_up);
    const auto recipe = moe::BindExpertPair(gate, static_cast<GgmlType>(t.down),
                                            {n_embd, n_ff});
    f.moe = recipe.integer_mode;
    f.bmoe = recipe.exact;
    f.bmx =
        f.bmoe && core::weights::DescribeExpertStorage(gate).exponents_required;
    all = all && (f.proj || f.bproj) && (f.oproj || f.boproj) && f.tiny &&
          (f.moe != kPlanMoeNone || f.bmoe);
  }
  const auto head = families::decoder::BindResidentProjection(
      static_cast<core::GgmlType>(output), 1, n_embd);
  p.head_fast = head.packed;
  p.head_bf16 = head.widened;
  p.batch_capable =
      all && (p.head_fast || p.head_bf16) && FitsDecodeHistory(n_embd);
  return p;
}

}  // namespace gufo::models::inkling2::fast
