#pragma once

#include "src/core/adapt/add_term_plan.hpp"

namespace gufo::families::decoder {
using core::plan::Buffer;
using core::plan::Launch;
using core::plan::LaunchList;
using core::plan::Shape;

// Optional entries describe fused or absent stages in a resident kernel family.
// All choices disappear before the list is bound.
struct RowLaunch {
  unsigned layer{};
  Shape shape = Shape::PassRows();
  Launch operator()(std::string_view name, std::vector<Buffer> in,
                    std::vector<Buffer> out) const {
    return {name, shape, std::move(in), std::move(out), layer};
  }
};

struct Fragment {
  LaunchList list;
  unsigned layer{};
  Launch Op(std::string_view kernel, std::vector<Buffer> reads,
            std::vector<Buffer> writes, unsigned cols = 0, unsigned inner = 0,
            unsigned operand = 0) const {
    return {kernel, Shape::PassRows(cols, inner, operand), std::move(reads),
            std::move(writes), layer};
  }
  void Add(std::string_view kernel, std::vector<Buffer> reads,
           std::vector<Buffer> writes, unsigned cols = 0, unsigned inner = 0,
           unsigned operand = 0) {
    list.launches.push_back(
        Op(kernel, std::move(reads), std::move(writes), cols, inner, operand));
  }
  void operator()(std::string_view name, std::vector<Buffer> in,
                  std::vector<Buffer> out) {
    Add(name, std::move(in), std::move(out));
  }
  void Term(bool present, adapt::AddTerm kind, std::string_view name,
            std::vector<Buffer> reads, std::vector<Buffer> writes,
            unsigned cols = 0, unsigned inner = 0, unsigned operand = 0) {
    if (present)
      adapt::AppendAddTerm(
          list, kind,
          Op(name, std::move(reads), std::move(writes), cols, inner, operand));
  }
};

inline void AppendPresent(LaunchList& list, Launch op) {
  if (!op.kernel.empty())
    list.launches.push_back(std::move(op));
}
inline void AppendProjection(LaunchList& list, Launch matrix, Launch term = {},
                             Launch conversion = {}) {
  AppendPresent(list, std::move(conversion));
  AppendPresent(list, std::move(matrix));
  if (!term.kernel.empty())
    adapt::AppendAddTerm(list, adapt::AddTerm::kLora, std::move(term));
}
struct Mlp {
  Launch convert{}, gate{}, up_input{}, up{}, gate_term{}, activation{},
      down_input{}, down{}, down_term{};
};
// A fused gate may produce the activation directly. A grouped projection can
// also write both gate and up, in which case the second projection is empty.
inline void AppendDenseMlp(LaunchList& list, Mlp mlp) {
  AppendProjection(list, std::move(mlp.gate), {}, std::move(mlp.convert));
  AppendProjection(list, std::move(mlp.up), std::move(mlp.gate_term),
                   std::move(mlp.up_input));
  AppendPresent(list, std::move(mlp.activation));
  AppendProjection(list, std::move(mlp.down), std::move(mlp.down_term),
                   std::move(mlp.down_input));
}

inline void AppendMoe(LaunchList& list, Launch dispatch, Mlp experts,
                      Launch combine) {
  AppendPresent(list, std::move(dispatch));
  AppendDenseMlp(list, std::move(experts));
  AppendPresent(list, std::move(combine));
}

// Fused Q/K kernels consume both rows. Separate rotary kernels can follow
// independent query and key norms. Some passes have already prepared Q.
template<class Emit, class Slot>
void AppendNormRope(Emit&& emit, Slot q, Slot k, std::string_view qnorm,
                    std::string_view knorm, std::string_view rope,
                    std::string_view key_rope = {}) {
  if (!qnorm.empty())
    emit(qnorm, {q}, {q});
  if (!knorm.empty())
    emit(knorm, {k}, {k});
  if (key_rope.empty()) {
    if (!rope.empty())
      emit(rope, {q, k}, {q, k});
  } else {
    if (!rope.empty())
      emit(rope, {q}, {q});
    emit(key_rope, {k}, {k});
  }
}

struct AttentionFormats {
  std::string_view plain, compressed, wide, sparse_tile{};
};
struct AttentionShape {
  bool compressed{}, wide{}, sparse{}, tiled{};
};
// WMMA splits up to four row ranges. Plain caches visit sparse then dense;
// compressed cache cells use two adjacent ordinals per kind.
template<class Emit>
void AppendAttention(AttentionFormats kernels, AttentionShape shape,
                     Emit emit) {
  if (shape.tiled) {
    for (unsigned i = 0; i < 4; ++i) {
      const bool sparse = shape.compressed ? i >= 2 : i % 2 == 0;
      if (!sparse || shape.sparse)
        emit(sparse ? kernels.sparse_tile : kernels.wide, sparse, i);
    }
  } else {
    const auto kernel = shape.compressed ? kernels.compressed
                        : shape.wide     ? kernels.wide
                                         : kernels.plain;
    emit(kernel, shape.sparse, 0);
  }
}

inline void AppendRecurrent(LaunchList& list, Launch step, Buffer state,
                            std::optional<Buffer> history = {},
                            std::vector<Buffer> extra_reads = {},
                            std::vector<Buffer> extra_writes = {}) {
  step.reads.push_back(state);
  step.writes.push_back(state);
  if (history) {
    step.reads.push_back(*history);
    step.writes.push_back(*history);
  }
  step.reads.insert(step.reads.end(), extra_reads.begin(), extra_reads.end());
  step.writes.insert(step.writes.end(), extra_writes.begin(),
                     extra_writes.end());
  list.launches.push_back(std::move(step));
}

inline void AppendResidual(LaunchList& list, Launch residual,
                           Launch writer_direction = {},
                           Launch row_direction = {}) {
  if (!writer_direction.kernel.empty())
    adapt::AppendAddTerm(list, adapt::AddTerm::kAbliteration,
                         std::move(writer_direction));
  list.launches.push_back(std::move(residual));
  if (!row_direction.kernel.empty())
    adapt::AppendAddTerm(list, adapt::AddTerm::kAbliteration,
                         std::move(row_direction));
}
}  // namespace gufo::families::decoder
