#ifndef GUFO_MODELS_QWEN4EXP_RUNTIME_ATTENTION_PLAN_HPP_
#define GUFO_MODELS_QWEN4EXP_RUNTIME_ATTENTION_PLAN_HPP_

#include <algorithm>
#include <cstdint>

#include "src/core/text/launch_plan.hpp"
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

[[nodiscard]] constexpr AttentionPass PlanAttention(
    WmmaPrefill kernel, std::uint32_t start, std::uint32_t rows,
    std::uint32_t top_k, std::uint32_t ratio, std::uint32_t mask_words,
    bool sparse, bool matrix, bool kvarn, bool kvarn_prefill, bool last_only,
    std::uint32_t checkpoint) {
  const auto end = std::uint64_t{start} + rows;
  const auto dense = !sparse          ? rows
                     : start >= top_k ? 0U
                                      : std::min(rows, top_k - start);
  const auto limit = std::min<std::uint64_t>(
      kWmmaMaskTokens, std::uint64_t{mask_words} * 32 * ratio);
  const bool geometry =
      rows && kernel != WmmaPrefill::kNone && (!kvarn || kvarn_prefill);
  const bool split = checkpoint && checkpoint < rows && !kvarn;
  return {start,
          rows,
          dense,
          split ? checkpoint : 0U,
          kvarn,
          last_only && geometry && matrix && (!sparse || end <= limit),
          geometry && (matrix || split) && (dense == rows || end <= limit)};
}

// Each entry names a kernel family with the pass's buffers already bound.
// An empty entry means the family's shape rule did not select it.
template<class Kernel>
struct AttentionFamilies {
  Kernel stage, index_shared, index_slices, index_fused, index_k, store_index,
      index_q, norm_index, rope_index, pool_index, select;
  Kernel half_input, project_qkv, quantize, project_q, project_k, project_v,
      qkv_terms, prepare, unpack, prefetch, norm_q, norm_k, rope_q, rope_k,
      store_k, store_v, rotate_kv, quant_boundary;
  Kernel clear_ctx, rotate_q, quant_groups, wmma_dense, wmma_sparse, per_query,
      rotate_ctx, save_kv, gate, output;
};

template<class Kernel, class Emit>
void ScheduleAttention(const AttentionFamilies<Kernel>& f,
                       const AttentionPass& pass, bool side_indexer,
                       Emit emit) {
  using core::plan::Lane;
  const auto index = [&](Lane lane) {
    for (auto op : {f.index_shared, f.index_slices, f.index_fused, f.index_k,
                    f.store_index, f.index_q, f.norm_index, f.rope_index,
                    f.pool_index, f.select})
      if (op.kernel)
        emit(op, lane, false, AttentionTile{0, pass.rows, false, false});
  };
  bool join = false;
  const auto main = [&](Kernel op, AttentionTile tile) {
    if (op.kernel) {
      emit(op, Lane::kMain, join, tile);
      join = false;
    }
  };
  const AttentionTile all{0, pass.rows, false, false};
  main(f.stage, all);
  if (side_indexer)
    index(Lane::kSide);
  for (auto op : {f.half_input, f.project_qkv, f.quantize, f.project_q,
                  f.project_k, f.project_v, f.qkv_terms, f.prepare, f.unpack,
                  f.prefetch, f.norm_q, f.norm_k, f.rope_q, f.rope_k, f.store_k,
                  f.store_v, f.rotate_kv, f.quant_boundary})
    main(op, all);
  if (!side_indexer)
    index(Lane::kMain);
  join = side_indexer;
  for (auto op : {f.clear_ctx, f.rotate_q, f.quant_groups})
    main(op, all);
  if (pass.wmma)
    pass.VisitTiles([&](AttentionTile tile) {
      main(tile.sparse ? f.wmma_sparse : f.wmma_dense, tile);
    });
  else
    main(f.per_query, all);
  for (auto op : {f.rotate_ctx, f.save_kv, f.gate, f.output})
    main(op, all);
}

// A batch projects the shared row slab before switching to session views.
// Separate GDN weights use two projections (qkv, gate), attention three
// (q/gate, k, v). Grouped EXL3 and packed weights each need one launch.
template<class Kernel, class Emit>
void ScheduleBatchInputs(bool packed, bool grouped, bool linear, bool terms,
                         Kernel stack, Kernel group, Kernel first,
                         Kernel second, Kernel value, Kernel alpha_beta,
                         Kernel adapt, Emit emit) {
  if (packed || grouped)
    emit(packed ? stack : group);
  else {
    emit(first);
    emit(second);
    if (!linear)
      emit(value);
  }
  if (linear)
    emit(alpha_beta);
  if (terms)
    emit(adapt);
}

template<class Kernel, class Emit>
void ScheduleMtpCache(bool project_index, bool sparse, Kernel prepare,
                      Kernel project, Kernel store, Kernel pool, Emit emit) {
  emit(prepare);
  if (project_index)
    emit(project);
  emit(store);
  if (sparse)
    emit(pool);
}
}  // namespace gufo::models::qwen4exp::route

#endif
