#pragma once

#include "src/core/text/launch_plan.hpp"

namespace gufo::models::inkling2 {
inline core::plan::LaunchList InjectionList(bool bf16, bool batched) {
  using namespace core::plan;
  const Buffer features{"target_features"}, mix{"mix"}, key{"key"},
      value{"value"}, cache{"context"};
  LaunchList graph{{features}, {cache}, {}};
  auto op = [&](std::string_view name, std::vector<Buffer> reads,
                std::vector<Buffer> writes, unsigned layer = 0) {
    graph.launches.push_back(
        {name, Shape::PassRows(), std::move(reads), std::move(writes), layer});
  };
  if (!batched && !bf16)
    op("Items", {}, {});
  op("Mix", {features}, {mix});
  if (!batched)
    op("Checkpoint", {mix}, {});
  for (unsigned l = 0; l < 3; ++l) {
    if (bf16 || batched)
      op(bf16 ? "KVbf16" : "KVq8", {mix}, {key, value}, l);
    else {
      op("KeyDense", {mix}, {key}, l);
      op("ValueDense", {mix}, {value}, l);
    }
    op("Store", {key, value}, {cache}, l);
  }
  op("Markov", {mix}, {cache});
  return graph;
}
}  // namespace gufo::models::inkling2
