#pragma once

#include "src/core/text/launch_plan.hpp"

namespace gufo::models::inkling2 {
inline core::plan::LaunchList InjectionList(unsigned layers, bool bf16,
                                            bool batched) {
  using namespace core::plan;
  const Buffer features{"target_features"}, mix{"mix"}, key{"key"},
      value{"value"}, cache{"context"};
  LaunchList graph{{features}, {cache}, {}};

  graph.Add("Mix", {features}, {mix});
  if (!batched)
    graph.Add("Checkpoint", {mix}, {});
  for (unsigned l = 0; l < layers; ++l) {
    if (bf16 || batched)
      graph.Add(bf16 ? "KVbf16" : "KVq8", {mix}, {key, value}, l);
    else {
      graph.Add("KeyDense", {mix}, {key}, l);
      graph.Add("ValueDense", {mix}, {value}, l);
    }
    graph.Add("Store", {key, value}, {cache}, l);
  }
  graph.Add("Markov", {mix}, {cache});
  return graph;
}
}  // namespace gufo::models::inkling2
