#pragma once

#include <array>
#include <compare>

#include "src/core/adapt/add_term_plan.hpp"

namespace gufo::models::qwen4exp::route {

// Resident weights, available family kernels and workspace geometry.
struct MoeFeatures {
  bool exl3{}, tile_router{}, fused_router{}, half_router{}, shared_exl3{},
      shared_fast{}, shared_prefill{}, group_gate{}, can_fork{}, shared_q8{},
      down_half{}, down_tiled{}, stage_down{}, trim_final{}, pair{}, pair_q4{},
      gated_vector{}, wmma{}, wmma_adapted{}, wide_down_q5{}, defer_vec{},
      shared_gate_terms{}, shared_down_terms{}, gate_terms{}, down_terms{};
  auto operator<=>(const MoeFeatures&) const = default;
};
enum MoeBit : unsigned {
  PrefillMoe = 1,
  WideRows = 2,
  MatrixExperts = 4,
  MatrixSlots = 8,
  EarlyShared = 16,
  FitsMoe = 32,
  FinalRow = 64,
  FuseRouter = 128,
  TilesReady = 256,
  DecodeOverlap = 512,
  RoutedOnly = 1024,
  BlockOutput = 16384,
  HalfResult = 32768,
  DeferredResult = 65536,
  InputQ8 = 131072,
  InputHalf = 262144
};
enum class MoeRouter { kReady, kDense, kTiles, kFused };
enum class SharedMlp { kReady, kDedicated, kFast, kDense };
enum class SharedDown { kFloat, kHalf, kNarrowHalf, kTiled };
enum class RoutedMlp {
  kGatedVec,
  kGatedPreq,
  kPairVec,
  kPairQ4,
  kSeparate,
  kWmma,
  kWideWmma,
  kAdaptedWmma,
  kExl3,
  kPrefillExl3,
  kAdaptedExl3
};
enum class MoeFinish {
  kVec,
  kVec4,
  kHalf,
  kExl3,
  kPrefillExl3,
  kReturnVec,
  kReturnHalf,
  kReturnExl3
};
struct MoeLayout {
  MoeRouter router;
  SharedMlp shared;
  SharedDown shared_down;
  RoutedMlp routed;
  MoeFinish finish;
  bool side, count, hints, wide_map, trim, fused_gate, stage_gate, tiled_input,
      tiled_down, half_input, produce_half, tiles, settle;
  auto operator<=>(const MoeLayout&) const = default;
};
inline MoeLayout SelectMoe(const MoeFeatures& f, unsigned key) {
  const bool prefill = key & PrefillMoe, wide = key & WideRows,
             matrix = prefill || wide, only = key & RoutedOnly,
             last = key & FinalRow, fits = key & FitsMoe,
             terms = f.gate_terms || f.down_terms,
             shared_terms = f.shared_gate_terms || f.shared_down_terms;
  const bool trim = !only && last && f.trim_final;
  const bool expert_matrix = trim || prefill || (wide && (key & MatrixExperts));
  const bool wide_map = !trim && wide && prefill && !terms;
  const bool tiles = !only && !prefill && f.tile_router && (key & TilesReady);
  const auto router = only    ? MoeRouter::kReady
                      : tiles ? MoeRouter::kTiles
                      : !matrix && f.fused_router && (key & FuseRouter)
                          ? MoeRouter::kFused
                          : MoeRouter::kDense;
  const bool early = f.can_fork && !only && !last && prefill &&
                     f.shared_prefill && !shared_terms && (key & EarlyShared);
  const auto shared = only    ? SharedMlp::kReady
                      : early ? SharedMlp::kDedicated
                      : !prefill && f.shared_fast && !shared_terms
                          ? SharedMlp::kFast
                          : SharedMlp::kDense;
  const bool side =
      f.can_fork && !only && !last &&
      (early || (!prefill && f.shared_exl3 && f.exl3) ||
       (f.shared_q8 && (expert_matrix || (!matrix && (key & DecodeOverlap)))));
  const bool private_half = f.down_half && matrix && fits;
  const bool staged =
      !f.shared_down_terms && f.stage_down && !(prefill && f.group_gate);
  const auto down =
      private_half ? (staged ? SharedDown::kHalf : SharedDown::kNarrowHalf)
      : staged && matrix && fits && f.down_tiled ? SharedDown::kTiled
                                                 : SharedDown::kFloat;
  const auto routed =
      f.exl3 ? (terms     ? RoutedMlp::kAdaptedExl3
                : prefill ? RoutedMlp::kPrefillExl3
                          : RoutedMlp::kExl3)
      : f.wmma && expert_matrix && (!terms || f.wmma_adapted)
          ? (terms      ? RoutedMlp::kAdaptedWmma
             : wide_map ? RoutedMlp::kWideWmma
                        : RoutedMlp::kWmma)
      : !trim && !matrix && !terms && f.gated_vector
          ? (key & InputQ8 ? RoutedMlp::kGatedPreq : RoutedMlp::kGatedVec)
      : !expert_matrix && f.pair ? RoutedMlp::kPairVec
      : f.pair_q4                ? RoutedMlp::kPairQ4
                                 : RoutedMlp::kSeparate;
  const bool wmma = routed == RoutedMlp::kWmma ||
                    routed == RoutedMlp::kWideWmma ||
                    routed == RoutedMlp::kAdaptedWmma;
  const bool deferred = key & DeferredResult;
  const auto finish =
      f.exl3
          ? (prefill && !terms
                 ? (deferred ? MoeFinish::kReturnExl3 : MoeFinish::kPrefillExl3)
                 : MoeFinish::kExl3)
      : wmma ? (key & HalfResult ? MoeFinish::kReturnHalf : MoeFinish::kHalf)
      : matrix || trim          ? MoeFinish::kVec4
      : deferred && f.defer_vec ? MoeFinish::kReturnVec
                                : MoeFinish::kVec;
  const bool dense = shared == SharedMlp::kDense;
  const bool hints = !f.exl3 && expert_matrix;
  // Publish the router's conversion before the side fork. The shared Q8
  // projections can read those same half rows while the routed GEMMs run.
  const bool produce_half = !only && f.half_router && f.shared_q8 && matrix &&
                            fits && !(key & InputHalf);
  const bool dot_vec = !f.exl3 && !wmma;
  return {router,
          shared,
          dense ? down : SharedDown::kFloat,
          routed,
          finish,
          side,
          !only && hints,
          hints,
          hints && wide_map,
          trim,
          dense && !f.shared_gate_terms,
          dense && staged,
          routed == RoutedMlp::kSeparate && expert_matrix,
          dot_vec && (trim || prefill || (wide && (key & MatrixSlots))),
          wmma && !trim && (only || (f.shared_q8 && fits)) &&
              (produce_half || (key & InputHalf)),
          produce_half,
          tiles,
          bool(key & BlockOutput) && (finish == MoeFinish::kPrefillExl3 ||
                                      routed == RoutedMlp::kAdaptedExl3)};
}

inline unsigned MoeShapeMask(const MoeFeatures& f) {
  unsigned mask =
      PrefillMoe | WideRows | RoutedOnly | FinalRow | DeferredResult;
  if (f.exl3)
    mask |= BlockOutput;
  if (!f.exl3 || f.shared_q8)
    mask |= MatrixExperts;
  if (!f.exl3)
    mask |= MatrixSlots;
  if (f.wmma)
    mask |= HalfResult | InputHalf;
  if (f.half_router && f.shared_q8)
    mask |= InputHalf | FitsMoe;
  if (f.gated_vector)
    mask |= InputQ8;
  if (f.fused_router)
    mask |= FuseRouter;
  if (f.shared_prefill && f.can_fork)
    mask |= EarlyShared;
  if (f.down_half || f.down_tiled || f.wmma)
    mask |= FitsMoe;
  if (f.tile_router)
    mask |= TilesReady;
  if (f.shared_q8 && f.can_fork)
    mask |= DecodeOverlap;
  return mask;
}

inline std::vector<core::plan::BoundLaunch> BuildMoePlan(
    const MoeFeatures& f, const MoeLayout& m,
    const core::plan::KernelTable& table) {
  using namespace core::plan;
  const Buffer x{"mix"}, ids{"ids", 0, Format::kI32}, logits{"router"},
      weights{"weights"}, counts{"counts", 0, Format::kI32},
      map{"tiles", 0, Format::kI32}, bucket{"bucket", 0, Format::kI32},
      shared{"shared"}, up{"up"}, gate{"gate"}, act{"activation"},
      half{"mix_half", 0, Format::kF16}, q8{"mix_q8", 0, Format::kQ8},
      dh{"down", 0, Format::kF16}, df{"down"}, raw{"raw", 0, Format::kBytes},
      result{"moe_result", 0, Format::kBytes};
  LaunchList graph{{x}, {result}, {}};
  auto add = [&](std::string_view name, std::initializer_list<Buffer> reads,
                 std::initializer_list<Buffer> writes, Lane lane = Lane::kMain,
                 bool join = false) {
    graph.launches.push_back(
        {name, Shape::PassRows(), reads, writes, 0, lane, join});
  };
  auto term = [&](std::string_view name, std::initializer_list<Buffer> reads,
                  std::initializer_list<Buffer> writes,
                  Lane lane = Lane::kMain) {
    adapt::AppendAddTerm(graph, adapt::AddTerm::kLora,
                         {name, Shape::PassRows(), reads, writes, 0, lane});
  };
  const Lane lane = m.side ? Lane::kSide : Lane::kMain;
  if (m.shared == SharedMlp::kDedicated)
    add("shared_prefill", {x}, {shared}, lane);
  if (m.router == MoeRouter::kReady) {
    graph.inputs.insert(graph.inputs.end(),
                        {ids, logits, weights, shared, counts});
  } else {
    // The decode router's GEMV + top-k fuse only for its eligible shape.
    if (m.produce_half)
      add("half_input", {x}, {half});
    add("router",
        {f.half_router && (m.produce_half || m.half_input) ? half : x},
        {logits});
    if (m.router == MoeRouter::kTiles)
      add("topk_tiles", {logits}, {ids, weights, map});
    else
      add("topk", {logits}, {ids, weights});
    if (m.count)
      add("expert_counts", {ids}, {counts});
    if (m.shared == SharedMlp::kFast)
      add("shared_fast", {x}, {shared}, lane);
    if (m.shared == SharedMlp::kDense) {
      const Buffer product{"shared_activation", 0,
                           m.shared_down == SharedDown::kHalf ? Format::kF16
                           : m.shared_down == SharedDown::kTiled
                               ? Format::kQ8
                               : Format::kF32};
      if (m.produce_half || m.half_input)
        add("shared_gate", {x, half}, {product}, lane);
      else
        add("shared_gate", {x}, {product}, lane);
      const std::string_view name =
          m.shared_down == SharedDown::kHalf         ? "shared_half"
          : m.shared_down == SharedDown::kNarrowHalf ? "shared_narrow_half"
          : m.shared_down == SharedDown::kTiled      ? "shared_tiled"
                                                     : "shared_down";
      add(name, {product}, {shared}, lane);
      if (f.shared_down_terms && m.shared_down == SharedDown::kNarrowHalf)
        term("shared_down_terms", {product, shared}, {shared}, lane);
    }
  }
  if (m.trim)
    add("final_row", {x, ids, weights, shared}, {x, ids, weights, shared});
  if (m.hints) {
    // A last-row catch-up starts with the counts of the full router pass.
    if (!m.count && m.router != MoeRouter::kReady)
      graph.inputs.push_back(counts);
    add(m.wide_map ? "wide_map" : "tile_map", {counts}, {map});
  }
  Buffer dots = df;
  switch (m.routed) {
    case RoutedMlp::kGatedVec:
      add("gated_vec", {x, ids}, {act});
      break;
    case RoutedMlp::kGatedPreq:
      graph.inputs.push_back(q8);
      add("gated_preq", {q8, ids}, {act});
      break;
    case RoutedMlp::kPairVec:
    case RoutedMlp::kPairQ4:
    case RoutedMlp::kSeparate:
      if (m.routed == RoutedMlp::kSeparate) {
        add(m.tiled_input ? "gate_raw" : "gate_vec", {x, ids}, {gate});
        add(m.tiled_input ? "up_raw" : "up_vec", {x, ids}, {up});
      } else
        add(m.routed == RoutedMlp::kPairVec ? "pair_vec" : "pair_q4", {x, ids},
            {gate, up});
      if (f.gate_terms)
        term("routed_gate_terms", {x, ids, gate, up}, {gate, up});
      add("expert_swiglu", {x, ids, gate, up}, {act});
      break;
    case RoutedMlp::kWmma:
    case RoutedMlp::kWideWmma:
    case RoutedMlp::kAdaptedWmma:
      add("compact", {ids, counts}, {bucket});
      if (m.half_input && !m.produce_half)
        graph.inputs.push_back(half);
      else if (!m.half_input)
        add("half_input", {x}, {half});
      if (m.routed == RoutedMlp::kAdaptedWmma) {
        const Buffer ah{"activation", 0, Format::kF16};
        add("adapted_wmma_gate", {half, map, bucket}, {gate, up});
        if (f.gate_terms)
          term("half_gate_terms", {half, bucket, ids, gate, up}, {gate, up});
        add("adapted_wmma_down", {gate, up, map, bucket}, {ah, dh});
        if (f.down_terms)
          term("half_down_terms", {ah, bucket, ids, dh}, {dh});
      } else {
        const Buffer ah{"activation", 0, Format::kF16};
        add(m.wide_map ? "wide_gate" : "wmma_gate", {half, map, bucket}, {ah});
        add(m.wide_map && f.wide_down_q5 ? "wide_down_q5" : "wmma_down",
            {ah, map, bucket}, {dh});
      }
      dots = dh;
      break;
    case RoutedMlp::kExl3:
    case RoutedMlp::kPrefillExl3:
    case RoutedMlp::kAdaptedExl3: {
      const auto name = m.routed == RoutedMlp::kExl3          ? "exl3_decode"
                        : m.routed == RoutedMlp::kPrefillExl3 ? "exl3_prefill"
                                                              : "exl3_adapted";
      if (m.tiles)
        add(name, {x, ids, map}, {raw});
      else
        add(name, {x, ids}, {raw});
      dots = raw;
      break;
    }
  }
  if (dots == df) {
    add(m.tiled_down ? "down_raw" : "down_vec", {act, ids}, {df});
    if (f.down_terms)
      term("routed_down_terms", {act, ids, df}, {df});
  }
  constexpr std::array finishes{
      "epilogue_vec",         "epilogue_vec4", "epilogue_half", "exl3_combine",
      "exl3_prefill_combine", "return_vec",    "return_half",   "return_exl3"};
  if (m.settle)
    add("settle", {}, {}, Lane::kMain, m.side);
  add(finishes[static_cast<unsigned>(m.finish)],
      {dots, shared, weights, logits}, {result}, Lane::kMain,
      m.side && !m.settle);
  constexpr std::string_view pattern[]{"router", "topk"};
  const Rewrite router{
      pattern, [](std::span<const Launch> ops) -> std::optional<Launch> {
        auto fused = ops.front();
        fused.kernel = "fused_router";
        fused.writes.insert(fused.writes.end(), ops[1].writes.begin(),
                            ops[1].writes.end());
        return fused;
      }};
  return BuildPlan(std::move(graph), table,
                   m.router == MoeRouter::kFused ? std::span(&router, 1)
                                                 : std::span<const Rewrite>{});
}
}  // namespace gufo::models::qwen4exp::route
