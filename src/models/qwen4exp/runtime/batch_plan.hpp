#pragma once

#include "src/core/text/launch_plan.hpp"

namespace gufo::models::qwen4exp::route {

// A batch plan describes one slab. Its row count is supplied by the call,
// so a full slab and a shorter verification tail share the same program.
inline core::plan::LaunchList BatchInputs(bool packed, bool grouped,
                                          bool linear, bool terms) {
  using namespace core::plan;
  const Buffer mixed{"mixed"}, first{linear ? "qkv" : "q_gate"},
      second{linear ? "z" : "k"}, value{"v"}, alpha{"alpha_beta"};
  const Buffer stack{linear ? "qkvz" : "q_gate_kv"};
  LaunchList list{{mixed}, {}, {}};
  auto project = [&](std::string_view name, std::vector<Buffer> outputs) {
    list.launches.push_back({name, Shape::PassRows(), {mixed}, outputs});
    list.outputs.insert(list.outputs.end(), outputs.begin(), outputs.end());
  };
  if (packed) {
    project("packed", {stack});
  } else if (grouped) {
    std::vector<Buffer> outputs{first, second};
    if (!linear)
      outputs.push_back(value);
    project("grouped", std::move(outputs));
  } else {
    project("first", {first});
    project("second", {second});
    if (!linear)
      project("value", {value});
  }
  if (linear)
    project("alpha_beta", {alpha});
  if (terms) {
    auto reads = list.outputs;
    reads.push_back(mixed);
    list.launches.push_back(
        {"terms", Shape::PassRows(), std::move(reads), list.outputs});
  }
  return list;
}

inline core::plan::LaunchList MtpCacheStores(bool packed, bool project_index,
                                             bool sparse) {
  using namespace core::plan;
  const Buffer k{"k"}, v{"v"}, mixed{"mixed"}, ik{"index_key"},
      cache{"kv_cache", 0, Format::kF16}, ring{"index_ring"},
      blocks{"blocks", 0, Format::kF16};
  const std::vector<Buffer> kv =
      packed ? std::vector<Buffer>{{"packed_kv"}} : std::vector<Buffer>{k, v};
  LaunchList list{kv, {cache, ring}, {}};
  list.inputs.push_back(project_index ? mixed : ik);
  list.inputs.push_back(ring);
  list.launches.push_back({packed ? "prepare_packed" : "prepare_separate",
                           Shape::PassRows(),
                           kv,
                           {cache}});
  if (project_index)
    list.launches.push_back({"index", Shape::PassRows(), {mixed}, {ik}});
  list.launches.push_back({"store", Shape::PassRows(), {ik, ring}, {ring}});
  if (sparse) {
    list.launches.push_back({"pool", Shape::PassRows(), {ring}, {blocks}});
    list.outputs.push_back(blocks);
  }
  return list;
}

}  // namespace gufo::models::qwen4exp::route
