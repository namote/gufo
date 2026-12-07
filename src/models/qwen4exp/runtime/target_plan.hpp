#pragma once

#include "src/core/text/block_program.hpp"

namespace gufo::models::qwen4exp::route {

inline void AddTargetIO(core::plan::BlockList& graph, int input_visit,
                        bool packed) {
  graph.input_visit = input_visit;
  const core::plan::Buffer tokens{"tokens", 0, core::plan::Format::kI32},
      control{"control", 0, core::plan::Format::kBytes}, residual{"residual"},
      output{packed ? "scores" : "head output"};
  // The input launch produces the residual which a bare trunk receives.
  std::erase(graph.graph.inputs, residual);
  graph.graph.inputs.insert(graph.graph.inputs.end(), {tokens, control});
  auto reads = std::vector{residual};
  if (packed)
    reads.push_back({"expert output"});
  for (auto read : reads)
    std::erase(graph.graph.outputs, read);
  graph.graph.outputs.push_back(output);
  graph.graph.launches.insert(graph.graph.launches.begin(),
                              {"embed input",
                               core::plan::Shape::PassRows(),
                               {tokens, control},
                               {residual}});
  for (auto& offset : graph.boundaries)
    if (offset != 0)
      ++offset;
  graph.graph.Add("output head", std::move(reads), {output});
}

}  // namespace gufo::models::qwen4exp::route
