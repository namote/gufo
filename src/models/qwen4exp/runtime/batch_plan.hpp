#pragma once

#include "src/core/adapt/add_term_plan.hpp"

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
    adapt::AppendAddTerm(
        list, adapt::AddTerm::kLora,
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

// Wider independent decode rows retain vector projection arithmetic in slabs.
inline core::plan::LaunchList BatchMoe(bool serial, bool pack, bool shared_q8,
                                       bool routed_q4, bool supplied,
                                       bool router_q8) {
  using namespace core::plan;
  const Buffer x{"mixed"}, q{"mixed.q8", 0, Format::kQ8}, out{"out"},
      router{"logits"}, ids{"experts", 0, Format::kI32}, weights{"weights"},
      gate{"shared_gate"}, shared{"shared"}, activation{"expert_gate"},
      expert{"expert_out"};
  LaunchList list{{x}, {out}, {}};
  auto add = [&](std::string_view name, std::vector<Buffer> in,
                 std::vector<Buffer> writes) {
    list.launches.push_back(
        {name, Shape::PassRows(), std::move(in), std::move(writes)});
  };
  if (supplied)
    list.inputs.push_back(q);
  if (serial) {
    add("layer", list.inputs, {out});
    return list;
  }
  if (pack && !supplied)
    add("pack", {x}, {q});
  add("router", {router_q8 ? q : x}, {router});
  add("select", {router}, {ids, weights});
  add(shared_q8 ? "shared_q8" : "shared_gate", {shared_q8 ? q : x}, {gate});
  add("shared_down", {gate}, {shared});
  if (routed_q4) {
    add("routed_gate", {x, ids}, {activation});
    add("routed_down", {activation, ids}, {expert});
    add("sum", {router, weights, expert, shared}, {out});
  } else
    add("expert_slabs", {x, ids, router, weights, shared}, {out});
  return list;
}

}  // namespace gufo::models::qwen4exp::route
