#pragma once

#include "src/core/text/block_program.hpp"
#include "src/families/decoder/blocks.hpp"
#include "src/families/decoder/definition.hpp"

namespace gufo::families::decoder {

enum class FeedOutput { Residual, Deferred };

// The ordinal selects a segment, the physical layer supplies weights, and
// each visit has its own state even if it reads the same weights twice.
template<FeedOutput output = FeedOutput::Residual, Residual residual_kind,
         Block feed>
  requires(residual_kind != Residual::AttentionMix &&
           (output != FeedOutput::Deferred ||
            residual_kind == Residual::HyperConnection))
core::plan::BlockList TrunkPlan(
    const Definition<residual_kind, feed>& definition) {
  const Buffer residual{"residual"}, mixed{"mixer output"},
      pending{"expert output"};
  core::plan::BlockList list{{{residual}, {residual}, {}}, {}};
  auto& graph = list.graph;
  for (const auto visit : definition.Layers()) {
    list.boundaries.push_back(graph.launches.size());
    const Buffer weights{"weights", visit.position.layer,
                         core::plan::Format::kBytes};
    if (!visit.position.repeated())
      graph.inputs.push_back(weights);
    visit.Lower(
        [&](Mixer mixer) {
          const Buffer state{
              mixer.recurrent ? "recurrent state" : "attention state",
              visit.position.slot, core::plan::Format::kBytes};
          graph.inputs.push_back(state);
          graph.outputs.push_back(state);
          auto& op = graph.Add(mixer.recurrent ? "recurrent" : "attention",
                               {weights, residual, state}, {residual, state},
                               visit.ordinal);
          if constexpr (output == FeedOutput::Deferred)
            if (visit.ordinal)
              op.reads.push_back(pending);
          if constexpr (residual_kind != Residual::Add)
            op.writes.push_back(mixed);
        },
        [&](auto) {
          if constexpr (output == FeedOutput::Deferred) {
            graph.Add("feed forward", {weights, mixed}, {pending},
                      visit.ordinal);
          } else {
            auto& op = graph.Add("feed forward", {weights, residual},
                                 {residual}, visit.ordinal);
            if constexpr (residual_kind != Residual::Add)
              op.reads.push_back(mixed);
          }
        });
  }
  if constexpr (output == FeedOutput::Deferred)
    if (!graph.launches.empty())
      graph.outputs.push_back(pending);
  return list;
}

}  // namespace gufo::families::decoder
