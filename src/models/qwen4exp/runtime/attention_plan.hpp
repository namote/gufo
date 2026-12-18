#ifndef GUFO_MODELS_QWEN4EXP_RUNTIME_ATTENTION_PLAN_HPP_
#define GUFO_MODELS_QWEN4EXP_RUNTIME_ATTENTION_PLAN_HPP_

#include <algorithm>
#include <array>
#include <compare>
#include <cstdint>

#include "src/families/decoder/attention.hpp"
#include "src/models/qwen4exp/kvarn_plane.hpp"
#include "src/models/qwen4exp/route_policy.hpp"

namespace gufo::models::qwen4exp::route {

using families::decoder::AttentionTile;
using families::decoder::AttentionTileShapes;
using AttentionPass = families::decoder::AttentionPass<kKvarnCellTokens>;

// Shape classes. Row counts and absolute positions never enter this key.
enum AttentionFlag : unsigned {
  Prefill = 1,
  Wide = 2,
  Pair = 4,
  Staged = 8,
  Sparse = 16,
  OutsideMask = 32,
  Checkpoint = 64,
  Last = 128,
  Ready = 256,
  Output = 512,
  OutsideSparse = 1024,
  AdaptQkv = 2048,
  AdaptIndex = 4096,
  Terms = 8192,
  IndexRing = 16384,
  FitsWorkspace = 32768,
  /// The caller attends the per-query rows of all its sessions in one
  /// gathered launch after their programs (GatheredAttention).
  Gathered = 65536
};

inline constexpr std::array<std::string_view, kPerQueryClasses> kQueryFamilies{
    "per_query_4",
    "per_query_2",
    "per_query_4_list",
    "per_query_2_list",
    "per_query_4_split",
    "per_query_2_split",
    "per_query_4_list_split",
    "per_query_2_list_split"};
/// The same classes recorded for a gathered launch instead of launched.
inline constexpr std::array<std::string_view, kPerQueryClasses> kGatherFamilies{
    "gather_query_4",
    "gather_query_2",
    "gather_query_4_list",
    "gather_query_2_list",
    "gather_query_4_split",
    "gather_query_2_split",
    "gather_query_4_list_split",
    "gather_query_2_list_split"};

struct AttentionWidths {
  std::uint32_t hidden{}, query{}, kv{}, index{}, index_queries{}, packed{};
  auto operator<=>(const AttentionWidths&) const = default;
};

struct AttentionLayout {
  bool staged, kvarn, sparse, last, ready, output, side, shared, slices,
      index_project, index_fused, index_ring, qkv_fused, grouped, stacked,
      terms, queries, prepared, packed_gate, wmma, q8, rotated, gathered, gated,
      qk_norm, rotary;
  bool prefetch{true};
  unsigned q8_inputs, query_class;
  auto operator<=>(const AttentionLayout&) const = default;
};

struct AttentionFeatures {
  bool stacked{}, exl3{}, fused_qkv{}, query_rows{}, prepare_packed{},
      prepare_split{}, wmma{}, q8{}, rotate{}, shared_index{}, index_slices{},
      fused_index{}, fused_tail{}, side_key{}, side_query{}, kvarn{},
      compact_lists{}, gathered{};
  unsigned q8_inputs{};  // Q, K and V consumer bits in projection order.
  AttentionWidths widths{};
  auto operator<=>(const AttentionFeatures&) const = default;
};

inline AttentionLayout SelectAttention(const AttentionFeatures& f,
                                       unsigned key) {
  const bool prefill = key & Prefill, wide = key & Wide,
             matrix = wide || prefill;
  const bool staged = key & Staged, kvarn = f.kvarn, sparse = key & Sparse,
             ready = key & Ready, output = key & Output, ring = key & IndexRing;
  const bool side = !ready && !prefill && !wide && !f.stacked && f.exl3 &&
                    (ring || sparse) && (!ring || f.side_key) &&
                    (!sparse || f.side_query);
  const bool shared = prefill && sparse && ring && f.shared_index;
  const bool slices = !prefill && !ready && ring && sparse && f.index_slices;
  const bool project = sparse && ring && !ready && !matrix && !side &&
                       !(key & AdaptIndex) && f.fused_index;
  const bool fused = project || (slices && !matrix && f.fused_tail);
  const bool qkv_fused = !ready && prefill && wide && (key & FitsWorkspace) &&
                         !(key & AdaptQkv) && f.fused_qkv;
  const bool queries = !f.stacked && prefill && f.query_rows;
  const bool prepare =
      !qkv_fused &&
      (f.stacked ? f.prepare_packed : (!prefill && f.prepare_split));
  const bool geometry = f.wmma && (!kvarn || staged);
  const bool wmma =
      geometry && !(key & OutsideSparse) && (matrix || (key & Checkpoint));
  const bool gate = !wmma || kvarn;
  const bool q8 = gate && output && !matrix && f.q8;
  const bool rotated = gate && output && !matrix && f.rotate;
  // Ready vector rows of a packed pass on the tiled per-query kernel with
  // split partials: the caller attends every session's rows in one launch
  // and gates the context rows once (decoder::AttentionLaunches stops at the
  // record).
  const bool gathered = (key & Gathered) && f.gathered && ready && !matrix &&
                        !staged && !output && !wmma;
  return {
      .staged = staged,
      .kvarn = kvarn,
      .sparse = sparse,
      .last = bool(key & Last) && geometry && !(key & OutsideMask) && matrix,
      .ready = ready,
      .output = output,
      .side = side,
      .shared = shared,
      .slices = slices,
      .index_project = project,
      .index_fused = fused,
      .index_ring = ring,
      .qkv_fused = qkv_fused,
      .grouped = !f.stacked && f.exl3,
      .stacked = f.stacked,
      .terms = bool(key & Terms) && !ready && !f.stacked && !f.exl3,
      .queries = queries,
      .prepared = prepare,
      .packed_gate = queries && (wmma || kvarn),
      .wmma = wmma,
      .q8 = q8,
      .rotated = rotated,
      .gathered = gathered,
      // Qwen4 gates its context and normalizes and rotates Q/K.
      .gated = true,
      .qk_norm = true,
      .rotary = true,
      .q8_inputs = !matrix && !ready && !f.stacked && !f.exl3 ? f.q8_inputs : 0,
      .query_class =
          wmma ? 0U
               : PerQueryClass(key & Pair, !matrix && sparse && f.compact_lists,
                               !matrix)};
}

inline unsigned AttentionMaskExtent(std::uint32_t start, std::uint32_t rows,
                                    std::uint32_t top_k, std::uint32_t ratio,
                                    std::uint32_t words, bool sparse) {
  const auto limit = std::min<std::uint64_t>(kWmmaMaskTokens,
                                             std::uint64_t{words} * 32 * ratio);
  const auto end = std::uint64_t{start} + rows;
  if (!sparse || end <= limit)
    return 0;
  return OutsideMask | (end > top_k ? OutsideSparse : 0U);
}

inline AttentionPass BindAttentionRows(const AttentionLayout& layout,
                                       std::uint32_t start, std::uint32_t rows,
                                       std::uint32_t top_k,
                                       std::uint32_t checkpoint) {
  const auto dense =
      layout.sparse ? std::min(rows, top_k - std::min(start, top_k)) : rows;
  return {start,        rows,
          dense,        checkpoint < rows ? checkpoint : 0U,
          layout.kvarn, layout.last,
          layout.wmma};
}

struct IndexSelection {
  const AttentionLayout& a;
  using Buffer = core::plan::Buffer;
  const Buffer ik{"index keys"}, iq{"index queries"}, ring{"index ring"},
      blocks{"index blocks", 0, core::plan::Format::kF16},
      mask{"selection mask", 0, core::plan::Format::kI32};
  void Inputs(core::plan::LaunchList& graph) const {
    graph.inputs.insert(graph.inputs.end(), {ring, blocks});
  }
  unsigned Width(Buffer b, const AttentionWidths& w) const {
    if (b == iq)
      return w.index_queries;
    if (b == ik || b == blocks || b == ring)
      return w.index;
    return b == mask ? 0U : w.hidden;
  }
  template<class Emit>
  void EmitIndex(Emit op, core::plan::Buffer x) const {
    if (a.shared)
      op("index_shared", {x}, {iq, ik});
    else if (a.slices)
      op("index_slices", {x}, {ik, iq});
    if (a.index_fused) {
      if (a.index_project)
        op("index_project_fused", {x, ring, blocks}, {ik, iq, ring, blocks});
      else
        op("index_tail", {ik, iq, ring, blocks}, {ring, iq, blocks});
    } else {
      if (a.index_ring) {
        if (!a.shared && !a.slices)
          op(a.ready ? "index_key_batch" : "index_key", {x}, {ik});
        op("store_index", {ik, ring}, {ring});
      }
      if (a.sparse) {
        if (!a.shared && !a.slices)
          op("index_query", {x}, {iq});
        op("norm_index", {iq}, {iq});
        op("rope_index", {iq}, {iq});
        op("pool_index", {ring, blocks}, {blocks});
      }
    }
    if (a.sparse)
      op("select", {iq, blocks}, {mask});
  }
};

using AttentionProgram = core::plan::PlanCache<AttentionLayout>::Program;

class AttentionPrograms : public core::plan::PlanCache<AttentionLayout> {
public:
  AttentionPrograms(const AttentionFeatures& f,
                    const core::plan::KernelTable& kernels)
      : PlanCache(
            Mask(f), [&](unsigned key) { return SelectAttention(f, key); },
            [&](const AttentionLayout& layout) {
              const auto& names =
                  layout.gathered ? kGatherFamilies : kQueryFamilies;
              return families::decoder::AttentionLaunches(
                  layout, kernels, f.widths, names[layout.query_class],
                  IndexSelection{layout});
            }) {}

private:
  static unsigned Mask(const AttentionFeatures& f) {
    unsigned mask = Prefill | Wide | Pair | Sparse | Ready | Output | IndexRing;
    if (f.kvarn)
      mask |= Staged;
    if (f.wmma)
      mask |= Checkpoint | Last | OutsideMask | OutsideSparse;
    if (f.fused_index)
      mask |= AdaptIndex;
    if (f.fused_qkv)
      mask |= AdaptQkv | FitsWorkspace;
    if (!f.stacked && !f.exl3)
      mask |= Terms;
    if (f.gathered)
      mask |= Gathered;
    return mask;
  }
};

}  // namespace gufo::models::qwen4exp::route
#endif
