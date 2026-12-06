#ifndef GUFO_MODELS_QWEN4EXP_RUNTIME_ATTENTION_PLAN_HPP_
#define GUFO_MODELS_QWEN4EXP_RUNTIME_ATTENTION_PLAN_HPP_

#include <algorithm>
#include <array>
#include <compare>
#include <cstdint>

#include "src/core/adapt/add_term_plan.hpp"
#include "src/models/qwen4exp/kvarn_plane.hpp"
#include "src/models/qwen4exp/route_policy.hpp"

namespace gufo::models::qwen4exp::route {

struct AttentionTile {
  std::uint32_t first, rows;
  bool sparse, last_only;
  bool operator==(const AttentionTile&) const = default;
};

/// The same launch sequence serves FP16 and KVarN. FP16 visits sparse
/// tiles before dense tiles; KVarN visits its cells in position order.
struct AttentionPass {
  std::uint32_t start, rows, dense, checkpoint;
  bool kvarn, last_only, wmma;

  template<class Visit>
  void VisitTiles(Visit visit) const {
    if (kvarn) {
      for (std::uint32_t first = 0; first < rows;) {
        auto next = first < dense ? dense : rows;
        if (const auto within =
                (std::uint64_t{start} + first) % kKvarnCellTokens)
          next = first +
                 std::min(next - first, kKvarnCellTokens -
                                            static_cast<std::uint32_t>(within));
        if (!last_only || next == rows)
          visit(AttentionTile{first, next - first, first >= dense, last_only});
        first = next;
      }
      return;
    }
    const auto span = [&](std::uint32_t first, std::uint32_t end, bool last) {
      const auto split = std::clamp(dense, first, end);
      if (split != end)
        visit(AttentionTile{split, end - split, true, last});
      if (split != first && (!last || split == end))
        visit(AttentionTile{first, split - first, false, last});
    };
    if (checkpoint) {
      span(0, checkpoint, false);
      span(checkpoint, rows, false);
    } else {
      span(0, rows, last_only);
    }
  }
};

// Tile ordinals are constant in the plan. Empty ranges do not enqueue a
// kernel. A checkpoint or a KVarN cell boundary changes only these operands.
inline std::array<core::plan::Shape, 4> AttentionTileShapes(
    const AttentionPass& p) {
  std::array<core::plan::Shape, 4> ranges{};
  std::array<unsigned, 2> cell{};
  p.VisitTiles([&](AttentionTile t) {
    const unsigned i =
        p.kvarn ? 2U * t.sparse + cell[t.sparse]++
                : 2U * (p.checkpoint && t.first >= p.checkpoint) + !t.sparse;
    ranges.at(i) = {t.rows, 0, 0, t.first};
  });
  return ranges;
}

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
  FitsWorkspace = 32768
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

struct AttentionWidths {
  std::uint32_t hidden{}, query{}, kv{}, index{}, index_queries{}, packed{};
  auto operator<=>(const AttentionWidths&) const = default;
};

struct AttentionFeatures {
  bool stacked{}, exl3{}, fused_qkv{}, query_rows{}, prepare_packed{},
      prepare_split{}, wmma{}, q8{}, rotate{}, shared_index{}, index_slices{},
      fused_index{}, fused_tail{}, side_key{}, side_query{}, kvarn{},
      compact_lists{};
  unsigned q8_inputs{};  // Q, K and V consumer bits in projection order.
  AttentionWidths widths{};
  auto operator<=>(const AttentionFeatures&) const = default;
};

struct AttentionLayout {
  bool staged, kvarn, sparse, last, ready, output, side, shared, slices,
      index_project, index_fused, index_ring, qkv_fused, grouped, stacked,
      terms, queries, prepared, packed_gate, wmma, q8, rotated;
  unsigned q8_inputs, query_class;
  auto operator<=>(const AttentionLayout&) const = default;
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

inline std::vector<core::plan::BoundLaunch> BuildAttentionPlan(
    const AttentionLayout& a, const core::plan::KernelTable& kernels,
    const AttentionWidths& w) {
  using namespace core::plan;
  const Buffer x{"mixed"}, qg{"q/gate"}, q{"q"}, k{"k"}, v{"v"}, gates{"gate"},
      cache{"kv", 0, Format::kF16}, ctx{"context"}, ik{"index keys"},
      iq{"index queries"}, ring{"index ring"},
      blocks{"index blocks", 0, Format::kF16},
      mask{"selection mask", 0, Format::kI32}, q8{"context q8", 0, Format::kQ8},
      rot{"rotated context", 0, Format::kF16},
      xq{"quantized mix", 0, Format::kQ8}, xh{"half mix", 0, Format::kF16},
      records{"KVarN records", 0, Format::kBytes}, out{"output"};
  LaunchList graph{{x, cache, ring, blocks}, {a.output ? out : ctx}, {}};
  if (a.kvarn)
    graph.inputs.push_back(records);
  Lane lane = Lane::kMain;
  bool join = false;
  const auto width = [&](Buffer b) {
    if (b == ctx || b == q || b == gates || b == rot || b == q8)
      return w.query;
    if (b == k || b == v || b == cache)
      return w.kv;
    if (b == qg)
      return w.packed;
    if (b == iq)
      return w.index_queries;
    if (b == ik || b == blocks || b == ring)
      return w.index;
    if (b == mask)
      return 0U;
    return w.hidden;
  };
  const auto op = [&](std::string_view name,
                      std::initializer_list<Buffer> reads,
                      std::initializer_list<Buffer> writes, unsigned tile = 0) {
    const auto cols = writes.size() ? width(*writes.begin()) : 0U;
    const auto inner = reads.size() ? width(*reads.begin()) : 0U;
    const auto shape = Shape::PassRows(cols, inner, tile);
    graph.launches.push_back({name, shape, reads, writes, 0, lane, join});
    join = false;
  };
  const auto index = [&] {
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
  };
  if (a.staged)
    op("load_staging", {cache}, {cache});
  if (a.side) {
    lane = Lane::kSide;
    index();
    lane = Lane::kMain;
  }
  if (a.ready) {
    graph.inputs.insert(graph.inputs.end(), {qg, k, v});
  } else if (a.qkv_fused) {
    op("half_input", {x}, {xh});
    op("fused_qkv", {xh, cache}, {q, gates, cache});
  } else if (a.stacked)
    op("stacked_qkv", {x}, {qg});
  else if (a.grouped)
    op("grouped_qkv", {x}, {qg, k, v});
  else {
    if (a.q8_inputs)
      op("quantize", {x}, {xq});
    const auto project = [&](unsigned bit, std::string_view plain,
                             std::string_view quantized, Buffer dest) {
      if (a.q8_inputs & bit)
        op(quantized, {xq}, {dest});
      else
        op(plain, {x}, {dest});
    };
    project(1, "project_q", "project_q8_q", qg);
    project(2, "project_k", "project_q8_k", k);
    project(4, "project_v", "project_q8_v", v);
    if (a.terms)
      adapt::AppendAddTerm(graph, adapt::AddTerm::kLora,
                           {"qkv_terms",
                            Shape::PassRows(w.packed),
                            {x, qg, k, v},
                            {qg, k, v},
                            0,
                            lane,
                            join});
  }
  if (a.queries) {
    if (a.packed_gate)
      op("prepare_queries", {qg}, {q});
    else
      op("prepare_queries", {qg}, {q, gates});
  } else if (a.prepared) {
    if (a.stacked)
      op("prepare_qkv", {qg, cache}, {q, gates, cache});
    else
      op("prepare_qkv", {qg, k, v, cache}, {q, gates, cache});
  } else if (!a.qkv_fused) {
    if (a.stacked)
      op("unpack", {qg}, {q, gates, k, v});
    else
      op("unpack", {qg}, {q, gates});
  }
  if (a.output && !a.sparse)
    op("prefetch", {}, {});
  if (!a.prepared && !a.qkv_fused) {
    if (!a.queries)
      op("norm_q", {q}, {q});
    op("norm_k", {k}, {k});
    if (!a.queries)
      op("rope_q", {q}, {q});
    op("rope_k", {k}, {k});
    op("store_k", {k, cache}, {cache});
    op("store_v", {v, cache}, {cache});
  }
  if (a.kvarn) {
    op("rotate_kv", {cache}, {cache});
    if (!a.staged)
      op("quant_boundary", {cache, records}, {records});
  }
  if (!a.side)
    index();
  join = a.side;
  if (a.last)
    op("clear_context", {}, {ctx});
  if (a.kvarn && !a.queries)
    op("rotate_q", {q}, {q});
  if (a.staged)
    op("quant_groups", {cache, records}, {records});
  if (a.wmma) {
    for (unsigned i = 0; i < 4; ++i) {
      const bool sparse_tile = a.kvarn ? i >= 2 : i % 2 == 0;
      if (sparse_tile && !a.sparse)
        continue;
      const auto gate = a.packed_gate ? qg : gates;
      if (a.kvarn && sparse_tile)
        op("wmma_sparse", {q, cache, records, mask}, {ctx}, i);
      else if (a.kvarn)
        op("wmma_dense", {q, cache, records}, {ctx}, i);
      else if (sparse_tile)
        op("wmma_sparse", {q, cache, mask, gate}, {ctx}, i);
      else
        op("wmma_dense", {q, cache, gate}, {ctx}, i);
    }
  } else if (a.kvarn && a.sparse)
    op(kQueryFamilies[a.query_class], {q, cache, records, mask}, {ctx});
  else if (a.kvarn)
    op(kQueryFamilies[a.query_class], {q, cache, records}, {ctx});
  else if (a.sparse)
    op(kQueryFamilies[a.query_class], {q, cache, mask}, {ctx});
  else
    op(kQueryFamilies[a.query_class], {q, cache}, {ctx});
  if (a.kvarn && !a.queries)
    op("rotate_context", {ctx}, {ctx});
  if (a.staged)
    op("save_kv", {cache}, {cache});
  if (a.kvarn && a.queries)
    op("packed_gate", {ctx, qg}, {ctx});
  else if (!a.wmma || a.kvarn) {
    op("gate", {ctx, gates}, {ctx});
    if (a.q8)
      op("pack_context", {ctx}, {q8});
    else if (a.rotated)
      op("rotate_output", {ctx}, {rot});
  }
  if (a.output) {
    if (a.q8)
      op("q8_output", {ctx, q8}, {out});
    else if (a.rotated)
      op("output", {ctx, rot}, {out});
    else
      op("output", {ctx}, {out});
  }
  // Absorb output conversion in the sigmoid gate. The same context must
  // be preserved for the projection's other readers (e.g. adapter terms).
  const std::string_view quant[]{"gate", "pack_context"},
      rotate[]{"gate", "rotate_output"};
  const auto fuse = +[](std::span<const Launch> ops) -> std::optional<Launch> {
    auto gate = ops.front();
    gate.kernel = ops.back().writes.front().format == Format::kQ8
                      ? "q8_gate"
                      : "rotating_gate";
    gate.writes.push_back(ops.back().writes.front());
    return gate;
  };
  const Rewrite rules[]{{quant, fuse}, {rotate, fuse}};
  return BuildPlan(std::move(graph), kernels, rules);
}

using AttentionProgram = core::plan::PlanCache<AttentionLayout>::Program;

class AttentionPrograms : public core::plan::PlanCache<AttentionLayout> {
public:
  AttentionPrograms(const AttentionFeatures& f,
                    const core::plan::KernelTable& kernels)
      : PlanCache(
            Mask(f), [&](unsigned key) { return SelectAttention(f, key); },
            [&](const AttentionLayout& layout) {
              return BuildAttentionPlan(layout, kernels, f.widths);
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
    return mask;
  }
};

}  // namespace gufo::models::qwen4exp::route
#endif
