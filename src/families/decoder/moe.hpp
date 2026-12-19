#pragma once

#include <algorithm>
#include <array>
#include <compare>
#include <stdexcept>

#include "src/families/decoder/blocks.hpp"
#include "src/kernels/rocm/moe/dispatch.hpp"

namespace gufo::families::decoder {

// Each bound projection has one row-map argument. Its format-specific tile
// product owns weight decoding; the plan chooses gate/down geometry at load.
template<auto Product, bool Down = false>
constexpr core::plan::Kernel ExpertKernel = [](void* context,
                                               const core::plan::BoundLaunch&) {
  using Frame = typename decltype(core::plan::MethodOwner(Product))::type;
  auto& frame = *static_cast<Frame*>(context);
  auto map = frame.ExpertRows();
  if constexpr (Down)
    map.input_divisor = 1;
  const auto [channels, k] = frame.ExpertShape(Down);
  return hip::moe::Dispatch(map, channels, k, [&](const hip::moe::Rows& rows) {
    return (frame.*Product)(rows);
  });
};

// Resident weights, available family kernels and workspace geometry.
// `latent`: the latent shortcut MoE. The router and a latent down
// projection read the "shortcut" input; experts run on the latent rows;
// the combine writes their weighted latent sum (no shared term), which is
// normalized and projected up before the shared expert (on the "mix" input)
// is added (with DeferredResult the shared rows are a plan output that the
// consumer adds). `ungated`: experts and the shared expert are up ->
// activation -> down (no gate projection, no add-terms); decode experts run
// over expert tiles (topk_tiles, or route_tiles from given IDs).
// `packed_activation`: on row passes the ungated dense shared expert on the
// main lane (no side lane) has its activation write the down projection's
// packed Q8_1 rows (SharedDown::kPacked:
// "shared_up_q8", "shared_down_q8"), so the down projection packs nothing.
struct MoeFeatures {
  bool exl3{}, tile_router{}, fused_router{}, half_router{}, shared_exl3{},
      shared_fast{}, shared_prefill{}, group_gate{}, can_fork{}, shared_q8{},
      down_half{}, down_tiled{}, stage_down{}, trim_final{}, pair{}, pair_q4{},
      gated_vector{}, wmma{}, wmma_adapted{}, defer_vec{}, shared_gate_terms{},
      shared_down_terms{}, gate_terms{}, down_terms{}, latent{}, ungated{},
      packed_activation{};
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
  HalfResult = 32768,
  DeferredResult = 65536,
  InputQ8 = 131072,
  InputHalf = 262144
};
enum class MoeRouter { kReady, kDense, kTiles, kFused };
enum class SharedMlp { kReady, kDedicated, kFast, kDense };
enum class SharedDown { kFloat, kHalf, kNarrowHalf, kTiled, kPacked };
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
  kAdaptedExl3,
  kUngated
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
  bool side, wide_map, trim, fused_gate, stage_gate, tiled_input, tiled_down,
      half_input, produce_half, tiles, return_shared;
  auto operator<=>(const MoeLayout&) const = default;
};
inline MoeLayout SelectMoe(const MoeFeatures& f, unsigned key) {
  const bool prefill = key & PrefillMoe, wide = key & WideRows,
             matrix = prefill || wide, only = key & RoutedOnly,
             last = key & FinalRow, fits = key & FitsMoe,
             terms = f.gate_terms || f.down_terms,
             shared_terms = f.shared_gate_terms || f.shared_down_terms;
  // A latent result still runs its norm and up projection: no trimmed rows,
  // no result deferred to a fused consumer, no published half rows.
  const bool trim = !only && last && f.trim_final && !f.latent;
  const bool expert_matrix = trim || prefill || (wide && (key & MatrixExperts));
  // The wide map pairs gate and up in one launch.
  const bool wide_map = !trim && wide && prefill && !terms && !f.ungated;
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
      !matrix && !side && f.ungated && f.packed_activation &&
              !f.shared_gate_terms && !f.shared_down_terms
          ? SharedDown::kPacked
      : private_half ? (staged ? SharedDown::kHalf : SharedDown::kNarrowHalf)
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
      : f.ungated ? RoutedMlp::kUngated
      : !trim && !matrix && !terms && f.gated_vector
          ? (key & InputQ8 ? RoutedMlp::kGatedPreq : RoutedMlp::kGatedVec)
      : !expert_matrix && f.pair ? RoutedMlp::kPairVec
      : f.pair_q4                ? RoutedMlp::kPairQ4
                                 : RoutedMlp::kSeparate;
  const bool wmma = routed == RoutedMlp::kWmma ||
                    routed == RoutedMlp::kWideWmma ||
                    routed == RoutedMlp::kAdaptedWmma;
  const bool deferred = (key & DeferredResult) && !f.latent;
  const auto finish =
      f.exl3
          ? (prefill && !terms
                 ? (deferred ? MoeFinish::kReturnExl3 : MoeFinish::kPrefillExl3)
                 : MoeFinish::kExl3)
      : wmma           ? (key & HalfResult && !f.latent ? MoeFinish::kReturnHalf
                                                        : MoeFinish::kHalf)
      : matrix || trim ? MoeFinish::kVec4
      : deferred && f.defer_vec ? MoeFinish::kReturnVec
                                : MoeFinish::kVec;
  const bool dense = shared == SharedMlp::kDense;
  // Publish one half conversion for the router and both expert lanes.
  // The latent router reads the shortcut rows, the experts latent rows.
  const bool produce_half = !only && !f.latent && f.half_router &&
                            f.shared_q8 && matrix && fits && !(key & InputHalf);
  // A latent result leaves the shared add to its consumer when the shared
  // rows are joined by the plan's end.
  const bool return_shared = f.latent && (key & DeferredResult) && !side;
  return {
      router,
      shared,
      dense ? down : SharedDown::kFloat,
      routed,
      finish,
      side,
      wmma && wide_map,
      trim,
      dense && !f.shared_gate_terms,
      dense && staged,
      routed == RoutedMlp::kSeparate && expert_matrix,
      !f.exl3 && !wmma && (trim || prefill || (wide && (key & MatrixSlots))),
      wmma && !trim && !f.latent && (only || (f.shared_q8 && fits)) &&
          (produce_half || (key & InputHalf)),
      produce_half,
      tiles,
      return_shared};
}

inline unsigned MoeShapeMask(const MoeFeatures& f) {
  unsigned mask = PrefillMoe | WideRows | RoutedOnly | DeferredResult |
                  (f.latent ? 0U : FinalRow);
  if (!f.exl3 || f.shared_q8)
    mask |= MatrixExperts;
  if (!f.exl3)
    mask |= MatrixSlots;
  if (f.wmma && !f.latent)
    mask |= HalfResult | InputHalf;
  if (f.half_router && f.shared_q8)
    mask |= (f.latent ? 0U : InputHalf) | FitsMoe;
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
  if (f.ungated && (f.gate_terms || f.down_terms || f.shared_gate_terms ||
                    f.shared_down_terms))
    throw std::invalid_argument("ungated MoE experts take no add-terms");
  // Only the ungated and WMMA expert routes read latent rows; EXL3 and the
  // gated vector routes are SwiGLU over the mix rows.
  if ((f.latent && !f.ungated) || (f.ungated && f.exl3))
    throw std::invalid_argument(
        "latent MoE layers need ungated experts, and ungated experts have "
        "no EXL3 route");
  // `sc` (the latent router and down projection's input) and `z` (latent
  // expert rows) exist only for a latent layer; `ex` is the expert input.
  const Buffer sc{"shortcut"}, z{"latent"}, latent_sum{"latent_sum"};
  const Buffer x{"mix"}, ids{"ids", 0, Format::kI32}, logits{"router"},
      weights{"weights"}, map{"tiles", 0, Format::kI32},
      bucket{"bucket", 0, Format::kI32}, shared{"shared"}, up{"up"},
      gate{"gate"}, act{"activation"}, half{"mix_half", 0, Format::kF16},
      q8{"mix_q8", 0, Format::kQ8}, dh{"down", 0, Format::kF16}, df{"down"},
      raw{"raw", 0, Format::kBytes}, result{"moe_result", 0, Format::kBytes};
  LaunchList graph{{x}, {result}, {}};
  if (f.latent)
    graph.inputs.push_back(sc);
  if (m.return_shared)
    graph.outputs.push_back(shared);
  const Buffer ex = f.latent ? z : x;
  const Lane lane = m.side ? Lane::kSide : Lane::kMain;
  if (m.produce_half)
    graph.Add("half_input", {x}, {half});
  if (m.shared == SharedMlp::kDedicated)
    graph.Add("shared_prefill", {x}, {shared}).lane = lane;
  if (m.router == MoeRouter::kReady) {
    graph.inputs.insert(graph.inputs.end(), {ids, logits, weights, shared});
  } else {
    graph.Add("router",
              {f.latent                                            ? sc
               : f.half_router && (m.produce_half || m.half_input) ? half
                                                                   : x},
              {logits});
    if (m.router == MoeRouter::kTiles)
      graph.Add("topk_tiles", {logits}, {ids, weights, map});
    else
      graph.Add("topk", {logits}, {ids, weights});
    if (m.shared == SharedMlp::kFast)
      graph.Add("shared_fast", {x}, {shared}).lane = lane;
    if (m.shared == SharedMlp::kDense) {
      const bool packed = m.shared_down == SharedDown::kPacked;
      const Buffer product{"shared_activation", 0,
                           m.shared_down == SharedDown::kHalf ? Format::kF16
                           : m.shared_down == SharedDown::kTiled || packed
                               ? Format::kQ8
                               : Format::kF32};
      constexpr std::string_view down_names[]{"shared_down", "shared_half",
                                              "shared_narrow_half",
                                              "shared_tiled", "shared_down_q8"};
      const auto name = down_names[static_cast<unsigned>(m.shared_down)];
      AppendDenseMlp(
          graph,
          {.gate = {packed      ? "shared_up_q8"
                    : f.ungated ? "shared_up"
                                : "shared_gate",
                    Shape::PassRows(),
                    m.produce_half || m.half_input
                        ? std::vector<Buffer>{x, half}
                        : std::vector<Buffer>{x},
                    {product},
                    0,
                    lane},
           .down = {name, Shape::PassRows(), {product}, {shared}, 0, lane},
           .down_term = {
               f.shared_down_terms && m.shared_down == SharedDown::kNarrowHalf
                   ? "shared_down_terms"
                   : "",
               Shape::PassRows(),
               {product, shared},
               {shared},
               0,
               lane}});
    }
  }
  if (m.trim)
    graph.Add("final_row", {x, ids, weights, shared},
              {x, ids, weights, shared});
  if (f.latent)
    graph.Add("latent_down", {sc}, {z});
  Mlp experts{};
  Buffer dots = df;
  const RowLaunch op{};
  switch (m.routed) {
    case RoutedMlp::kGatedVec:
      experts.gate = op("gated_vec", {x, ids}, {act});
      break;
    case RoutedMlp::kGatedPreq:
      graph.inputs.push_back(q8);
      experts.gate = op("gated_preq", {q8, ids}, {act});
      break;
    case RoutedMlp::kPairVec:
    case RoutedMlp::kPairQ4:
    case RoutedMlp::kSeparate:
      if (m.routed == RoutedMlp::kSeparate) {
        experts.gate =
            op(m.tiled_input ? "gate_raw" : "gate_vec", {x, ids}, {gate});
        experts.up = op(m.tiled_input ? "up_raw" : "up_vec", {x, ids}, {up});
      } else
        experts.gate =
            op(m.routed == RoutedMlp::kPairVec ? "pair_vec" : "pair_q4",
               {x, ids}, {gate, up});
      if (f.gate_terms)
        experts.gate_term =
            op("routed_gate_terms", {x, ids, gate, up}, {gate, up});
      experts.activation = op("expert_swiglu", {x, ids, gate, up}, {act});
      break;
    case RoutedMlp::kWmma:
    case RoutedMlp::kWideWmma:
    case RoutedMlp::kAdaptedWmma: {
      graph.Add("compact", {ids}, {bucket, map});
      // The F16 router and shared expert can read the published half rows.
      const bool early = m.wide_map && f.half_router && m.half_input;
      if (m.side)
        std::stable_partition(graph.launches.begin() + m.produce_half,
                              graph.launches.end(), [early](const Launch& l) {
                                return (l.lane == Lane::kSide) == early;
                              });
      if (m.half_input && !m.produce_half)
        graph.inputs.push_back(half);
      else if (!m.half_input)
        graph.Add("half_input", {ex}, {half});
      const Buffer ah{"activation", 0, Format::kF16};
      if (m.routed == RoutedMlp::kAdaptedWmma) {
        experts.gate = op("adapted_wmma_gate", {half, map, bucket}, {gate, up});
        if (f.gate_terms)
          experts.gate_term =
              op("half_gate_terms", {half, bucket, ids, gate, up}, {gate, up});
        experts.down =
            op("adapted_wmma_down", {gate, up, map, bucket}, {ah, dh});
        if (f.down_terms)
          experts.down_term =
              op("half_down_terms", {ah, bucket, ids, dh}, {dh});
      } else {
        experts.gate = op(m.wide_map ? "wide_gate" : "wmma_gate",
                          {half, map, bucket}, {ah});
        experts.down = op("wmma_down", {ah, map, bucket}, {dh});
      }
      dots = dh;
      break;
    }
    case RoutedMlp::kExl3:
    case RoutedMlp::kPrefillExl3:
    case RoutedMlp::kAdaptedExl3:
      experts.gate = op(m.routed == RoutedMlp::kExl3          ? "exl3_decode"
                        : m.routed == RoutedMlp::kPrefillExl3 ? "exl3_prefill"
                                                              : "exl3_adapted",
                        m.tiles ? std::vector<Buffer>{x, ids, map}
                                : std::vector<Buffer>{x, ids},
                        {raw});
      dots = raw;
      break;
    case RoutedMlp::kUngated:
      if (!m.tiles)
        graph.Add("route_tiles", {ids}, {map});
      experts.gate = op("ungated_up", {ex, ids, map}, {act});
      experts.down = op("ungated_down", {act, ids, map}, {df});
      break;
  }
  if (dots == df && m.routed != RoutedMlp::kUngated) {
    experts.down = op(m.tiled_down ? "down_raw" : "down_vec", {act, ids}, {df});
    if (f.down_terms)
      experts.down_term = op("routed_down_terms", {act, ids, df}, {df});
  }
  constexpr std::array finishes{
      "epilogue_vec",         "epilogue_vec4", "epilogue_half", "exl3_combine",
      "exl3_prefill_combine", "return_vec",    "return_half",   "return_exl3"};
  auto finish =
      op(finishes[static_cast<unsigned>(m.finish)],
         f.latent ? std::vector<Buffer>{dots, weights}
                  : std::vector<Buffer>{dots, shared, weights, logits},
         {f.latent ? latent_sum : result});
  finish.join_before = m.side && !f.latent;
  AppendMoe(graph, {}, std::move(experts), std::move(finish));
  if (f.latent) {
    // RMSNorm after the weighted sum, the up projection, then the shared
    // expert's rows added (here, or by the consumer of a returned result).
    graph.Add("latent_norm", {latent_sum}, {latent_sum});
    graph.Add("latent_up", {latent_sum}, {result});
    if (!m.return_shared)
      graph.Add("shared_add", {result, shared}, {result}).join_before = m.side;
  }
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
enum class SharedGateRoute { kPair, kGroup, kFused, kHalf, kTiled };

inline auto BuildSharedGatePlan(SharedGateRoute r, bool terms,
                                const core::plan::KernelTable& kernels) {
  using R = SharedGateRoute;
  using namespace core::plan;
  const Buffer x{"mixed"}, a{"gate"}, b{"up"};
  const auto format = r == R::kHalf    ? Format::kF16
                      : r == R::kTiled ? Format::kQ8
                                       : Format::kF32;
  const Buffer y{"shared_activation", 0, format};
  LaunchList list{{x}, {y}, {}};
  const RowLaunch op{};
  if (r == R::kFused)
    AppendDenseMlp(list, {.gate = op("fused", {x}, {y})});
  else
    AppendDenseMlp(list,
                   {.gate = op(r == R::kGroup ? "group" : "pair", {x}, {a, b}),
                    .gate_term = op(terms ? "terms" : "", {x, a, b}, {a, b}),
                    .activation = op(r == R::kHalf    ? "swiglu_half"
                                     : r == R::kTiled ? "swiglu_tiled"
                                                      : "swiglu",
                                     {a, b}, {y})});
  return BuildPlan(std::move(list), kernels);
}

// Wider independent decode rows retain vector projection arithmetic in slabs.
inline core::plan::LaunchList BatchMoe(bool serial, bool packed_shared,
                                       bool paired_routed, bool supplied,
                                       bool packed_router) {
  using namespace core::plan;
  const Buffer x{"mixed"}, q{"mixed.q8", 0, Format::kQ8}, out{"out"},
      router{"logits"}, ids{"experts", 0, Format::kI32}, weights{"weights"},
      gate{"shared_gate"}, shared{"shared"}, activation{"expert_gate"},
      expert{"expert_out"};
  LaunchList list{{x}, {out}, {}};

  if (supplied)
    list.inputs.push_back(q);
  if (serial) {
    list.Add("layer", list.inputs, {out});
    return list;
  }
  const bool pack = packed_shared || packed_router || paired_routed;
  if (pack && !supplied)
    list.Add("pack", {x}, {q});
  list.Add("router", {packed_router ? q : x}, {router});
  list.Add("select", {router}, {ids, weights});
  const RowLaunch op{};
  if (paired_routed) {
    // Every consumer of `q` (the packed Q8_1 batch rows) runs before
    // `shared_down`, which reuses that scratch to pack `shared_gate`.
    list.Add(packed_shared ? "shared_q8" : "shared_gate",
             {packed_shared ? q : x}, {gate});
    AppendMoe(list, {},
              {.gate = op("routed_gate", {q, ids}, {activation}),
               .down = op("routed_down", {activation, ids}, {expert})},
              {});
    list.Add("shared_down", {gate}, {shared});
    list.Add("sum", {router, weights, expert, shared}, {out});
  } else {
    AppendDenseMlp(list,
                   {.gate = op(packed_shared ? "shared_q8" : "shared_gate",
                               {packed_shared ? q : x}, {gate}),
                    .down = op("shared_down", {gate}, {shared})});
    list.Add("expert_slabs", {x, ids, router, weights, shared}, {out});
  }
  return list;
}

}  // namespace gufo::families::decoder
