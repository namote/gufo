#pragma once

#include <stdexcept>

#include "src/core/text/block_program.hpp"
#include "src/families/decoder/blocks.hpp"
#include "src/families/decoder/definition.hpp"

namespace gufo::families::decoder {

enum class FeedOutput { Residual, Deferred };

// Each layer binds its weights and state to its segment of the plan. A
// hyper-connection mixer also publishes its mixed rows to the feed-forward
// combine; a wide residual reads the expert input from the streams before the
// mixer writes them, so its mixer publishes that shortcut row to the experts.
// Deferred feed-forward output belongs to hyper-connection lanes.
template<FeedOutput output = FeedOutput::Residual>
core::plan::BlockList TrunkPlan(const Definition& definition) {
  const auto residual_kind = definition.residual;
  if (output == FeedOutput::Deferred &&
      residual_kind != Residual::HyperConnection)
    throw std::invalid_argument(
        "deferred feed-forward output needs a hyper-connection residual");
  const Buffer residual{"residual"}, mixed{"mixer output"},
      pending{"expert output"}, shortcut{"shortcut input"};
  core::plan::BlockList list{{{residual}, {residual}, {}}, {}};
  auto& graph = list.graph;
  for (const auto visit : definition.Layers()) {
    list.boundaries.push_back(graph.launches.size());
    const Buffer weights{"weights", visit.ordinal, core::plan::Format::kBytes};
    graph.inputs.push_back(weights);
    const bool hyper = residual_kind == Residual::HyperConnection;
    const bool wide_experts = residual_kind == Residual::Wide &&
                              visit.feed.operation == FeedForward::Experts;
    visit.Lower(
        [&](Mixer mixer) {
          const Buffer state{
              mixer.recurrent ? "recurrent state" : "attention state",
              visit.ordinal, core::plan::Format::kBytes};
          graph.inputs.push_back(state);
          graph.outputs.push_back(state);
          auto& op = graph.Add(mixer.recurrent ? "recurrent" : "attention",
                               {weights, residual, state}, {residual, state},
                               visit.ordinal);
          if constexpr (output == FeedOutput::Deferred)
            if (visit.ordinal)
              op.reads.push_back(pending);
          if (hyper)
            op.writes.push_back(mixed);
          if (wide_experts)
            op.writes.push_back(shortcut);
        },
        [&](Feed) {
          if constexpr (output == FeedOutput::Deferred) {
            graph.Add("feed forward", {weights, mixed}, {pending},
                      visit.ordinal);
          } else {
            auto& op = graph.Add("feed forward", {weights, residual},
                                 {residual}, visit.ordinal);
            if (hyper)
              op.reads.push_back(mixed);
            if (wide_experts)
              op.reads.push_back(shortcut);
          }
        });
  }
  if constexpr (output == FeedOutput::Deferred)
    if (!graph.launches.empty())
      graph.outputs.push_back(pending);
  return list;
}

}  // namespace gufo::families::decoder
