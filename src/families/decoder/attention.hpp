#pragma once

#include <array>
#include <stdexcept>

#include "src/families/decoder/blocks.hpp"

namespace gufo::families::decoder {
struct AttentionTile {
  std::uint32_t first, rows;
  bool sparse, last_only;
  bool operator==(const AttentionTile&) const = default;
};

/// The same launch sequence serves FP16 and KVarN. FP16 visits sparse
/// tiles before dense tiles; KVarN visits its cells in position order.
template<unsigned CellRows>
struct AttentionPass {
  std::uint32_t start, rows, dense, checkpoint;
  bool kvarn, last_only, wmma;

  template<class Visit>
  void VisitTiles(Visit visit) const {
    if (kvarn) {
      for (std::uint32_t first = 0; first < rows;) {
        auto next = first < dense ? dense : rows;
        if (const auto within = (std::uint64_t{start} + first) % CellRows)
          next =
              first + std::min(next - first,
                               CellRows - static_cast<std::uint32_t>(within));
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
template<unsigned CellRows>
inline std::array<core::plan::Shape, 4> AttentionTileShapes(
    const AttentionPass<CellRows>& p) {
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

/// One attention mixer's launches. The layout's model properties: `gated`
/// (a sigmoid output gate packed as [q | gate] head pairs; without it the
/// query projection writes q and no gate launch exists), `qk_norm` (RMS
/// norms of Q and K) and `rotary` (rotary Q/K; without it no rope launch
/// exists). Prepared query rows (`queries`) and the packed gate read
/// [q | gate] pairs and need `gated`; the fused preparations normalize Q/K
/// and need `qk_norm`. `prefetch`: a dense pass with an output projection
/// warms the cache with it ("prefetch") while the attention runs; a model
/// whose passes keep DRAM busy beside the mixer measures it and turns it
/// off.
template<class Layout, class Widths, class Selection>
inline std::vector<core::plan::BoundLaunch> AttentionLaunches(
    const Layout& a, const core::plan::KernelTable& kernels, const Widths& w,
    std::string_view query, Selection selection) {
  using namespace core::plan;
  if (!a.gated && (a.queries || a.packed_gate))
    throw std::invalid_argument(
        "prepared query rows and the packed gate need a gated projection");
  // The fused preparations always normalize Q/K; the fused projection also
  // rotates them.
  if ((a.prepared || a.qkv_fused || a.queries) && !a.qk_norm)
    throw std::invalid_argument("fused Q/K preparation needs Q/K norms");
  if (a.qkv_fused && !a.rotary)
    throw std::invalid_argument("the fused QKV projection rotates Q/K");
  const Buffer x{"mixed"}, qg{"q/gate"}, q{"q"}, k{"k"}, v{"v"}, gates{"gate"},
      cache{"kv", 0, Format::kF16}, ctx{"context"},
      q8{"context q8", 0, Format::kQ8}, rot{"rotated context", 0, Format::kF16},
      xq{"quantized mix", 0, Format::kQ8}, xh{"half mix", 0, Format::kF16},
      records{"KVarN records", 0, Format::kBytes}, out{"output"};
  LaunchList graph{{x, cache}, {a.output ? out : ctx}, {}};
  selection.Inputs(graph);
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
    return selection.Width(b, w);
  };
  const auto op = [&](std::string_view name, std::vector<Buffer> reads,
                      std::vector<Buffer> writes, unsigned tile = 0) {
    const auto cols = writes.empty() ? 0U : width(writes.front());
    const auto inner = reads.empty() ? 0U : width(reads.front());
    const auto shape = Shape::PassRows(cols, inner, tile);
    graph.launches.push_back(
        {name, shape, std::move(reads), std::move(writes), 0, lane, join});
    join = false;
  };
  // The query projection's destination: packed [q | gate] rows, or q itself
  // without a gate (nothing to unpack).
  const Buffer projected = a.gated || a.stacked ? qg : q;
  // A launch's query outputs: q and, with a gate, the gate rows.
  const auto queries = [&](std::vector<Buffer> rest = {}) {
    std::vector<Buffer> out{q};
    if (a.gated)
      out.push_back(gates);
    out.insert(out.end(), rest.begin(), rest.end());
    return out;
  };
  if (a.staged)
    op("load_staging", {cache}, {cache});
  if (a.side) {
    lane = Lane::kSide;
    selection.EmitIndex(op, x);
    lane = Lane::kMain;
  }
  if (a.ready) {
    graph.inputs.insert(graph.inputs.end(), {projected, k, v});
  } else if (a.qkv_fused) {
    op("half_input", {x}, {xh});
    op("fused_qkv", {xh, cache}, queries({cache}));
  } else if (a.stacked)
    op("stacked_qkv", {x}, {qg});
  else if (a.grouped)
    op("grouped_qkv", {x}, {projected, k, v});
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
    project(1, "project_q", "project_q8_q", projected);
    project(2, "project_k", "project_q8_k", k);
    project(4, "project_v", "project_q8_v", v);
    if (a.terms)
      adapt::AppendAddTerm(graph, adapt::AddTerm::kLora,
                           {"qkv_terms",
                            Shape::PassRows(w.packed),
                            {x, projected, k, v},
                            {projected, k, v},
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
      op("prepare_qkv", {qg, cache}, queries({cache}));
    else
      op("prepare_qkv", {projected, k, v, cache}, queries({cache}));
  } else if (!a.qkv_fused) {
    if (a.stacked)
      op("unpack", {qg}, queries({k, v}));
    else if (a.gated)
      op("unpack", {qg}, {q, gates});
  }
  if (a.output && !a.sparse && a.prefetch)
    op("prefetch", {}, {});
  if (!a.prepared && !a.qkv_fused) {
    // Prepared query rows are already normalized and rotated.
    const bool own_q = !a.queries;
    AppendNormRope(op, q, k, a.qk_norm && own_q ? "norm_q" : "",
                   a.qk_norm ? "norm_k" : "", a.rotary && own_q ? "rope_q" : "",
                   a.rotary ? "rope_k" : "");
    op("store_k", {k, cache}, {cache});
    op("store_v", {v, cache}, {cache});
  }
  if (a.kvarn) {
    op("rotate_kv", {cache}, {cache});
    if (!a.staged)
      op("quant_boundary", {cache, records}, {records});
  }
  if (!a.side)
    selection.EmitIndex(op, x);
  join = a.side;
  if (a.last)
    op("clear_context", {}, {ctx});
  if (a.kvarn && !a.queries)
    op("rotate_q", {q}, {q});
  if (a.staged)
    op("quant_groups", {cache, records}, {records});
  AppendAttention({query, query, "wmma_dense", "wmma_sparse"},
                  {a.kvarn, a.wmma, a.sparse, a.wmma},
                  [&](auto name, bool sparse, unsigned tile) {
                    std::vector<Buffer> in{q, cache};
                    if (a.kvarn)
                      in.push_back(records);
                    if (sparse)
                      in.push_back(selection.mask);
                    if (a.wmma && !a.kvarn && a.gated)
                      in.push_back(a.packed_gate ? qg : gates);
                    op(name, std::move(in), {ctx}, tile);
                  });
  // A gathered record ends the program: the caller attends, rotates and
  // gates every session's context rows at once.
  if (a.gathered)
    return BuildPlan(std::move(graph), kernels);
  if (a.kvarn && (!a.queries || !a.gated))
    op("rotate_context", {ctx}, {ctx});
  if (a.staged)
    op("save_kv", {cache}, {cache});
  if (!a.gated) {
    if (a.q8)
      op("pack_context", {ctx}, {q8});
    else if (a.rotated)
      op("rotate_output", {ctx}, {rot});
  } else if (a.kvarn && a.queries)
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

}  // namespace gufo::families::decoder
