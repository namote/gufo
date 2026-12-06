#include "src/core/text/launch_plan.hpp"

#include <stdexcept>

#include "src/kernels/rocm/kv/kvarn_shape.hpp"

using namespace gufo::core;
using namespace gufo::core::plan;

int main() {
  const Buffer x{"x"}, rotated{"rotated"}, packed{"packed", 0, Format::kBytes};
  const Shape shape{2, gufo::hip::kKvarnHeadDim};
  LaunchList graph{{x},
                   {packed},
                   {{"rotate", shape, {x}, {rotated}},
                    {"pack", shape, {rotated}, {packed}}}};
  const std::string_view pair[]{"rotate", "pack"};
  const Rewrite rules[]{
      {pair, [](std::span<const Launch> ops) -> std::optional<Launch> {
         if (!gufo::hip::KvarnSupportsHeadDim(ops[0].shape.cols) ||
             ops[0].shape.cols != ops[1].shape.cols ||
             ops[0].shape.rows != ops[1].shape.rows ||
             ops[0].writes != ops[1].reads)
           return {};
         return Launch{"rotate_pack", ops[0].shape, ops[0].reads,
                       ops[1].writes};
       }}};
  Capacities cap{2, 2, 100};
  PassShape pass{PassKind::kPrefill, 2, 1, 10};
  auto check = [&](std::initializer_list<std::string_view> kernels) {
    const auto plan = BuildPlan(graph, cap, pass, rules);
    if (!std::ranges::equal(plan, kernels, {}, &Launch::kernel) ||
        plan.front().reads != graph.launches.front().reads ||
        plan.front().shape.rows != shape.rows ||
        (plan.front().kernel == "rotate_pack" &&
         plan.front().writes != graph.launches[1].writes))
      throw std::runtime_error("unexpected launch plan");
  };
  check({"rotate_pack"});
  for (auto& op : graph.launches)
    --op.shape.cols;
  check({"rotate", "pack"});
  for (auto& op : graph.launches)
    ++op.shape.cols;
  graph.outputs.push_back(rotated);
  check({"rotate", "pack"});
  graph.outputs.pop_back();
  graph.launches.push_back({"observer", {2}, {rotated}, {}});
  check({"rotate", "pack", "observer"});
  graph.launches.insert(graph.launches.begin() + 2,
                        {"replace", {2}, {x}, {rotated}});
  check({"rotate_pack", "replace", "observer"});
  graph.launches.back().reads.front().format = Format::kBF16;
  auto rejects = [&] {
    try {
      (void)BuildPlan(graph, cap, pass, rules);
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("invalid plan accepted");
  };
  rejects();
  graph.launches.resize(2);
  graph.inputs.clear();
  rejects();
  graph.inputs = {x, {"x", 0, Format::kBF16}};
  rejects();
  graph.inputs = {x};
  graph.launches[0].writes.insert(graph.launches[0].writes.begin(),
                                  {"rotated", 0, Format::kBF16});
  rejects();
  graph.launches[0].writes = {rotated};
  pass = {PassKind::kVerify, 4, 1, 10};
  rejects();
  pass = {PassKind::kDecode, 3, 3, 10};
  rejects();
}
