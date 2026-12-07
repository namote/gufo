#pragma once

#include "src/families/decoder/blocks.hpp"

namespace gufo::models::qwen4exp::route {

struct BatchInputLayout {
  core::plan::Buffer stack, first, second, value, alpha;
};
inline constexpr BatchInputLayout kAttentionInputs{
    {"q_gate_kv"}, {"q_gate"}, {"k"}, {"v"}, {}};
inline constexpr BatchInputLayout kRecurrentInputs{
    {"qkvz"}, {"qkv"}, {"z"}, {}, {"alpha_beta"}};

// A batch plan describes one slab. Its row count is supplied by the call,
// so a full slab and a shorter verification tail share the same program.
inline core::plan::LaunchList BatchInputs(bool packed, bool grouped,
                                          BatchInputLayout layout, bool terms) {
  using namespace core::plan;
  const auto [stack, first, second, value, alpha] = layout;
  const Buffer mixed{"mixed"};
  LaunchList list{{mixed}, {}, {}};
  auto project = [&](std::string_view name, std::vector<Buffer> outputs) {
    list.launches.push_back({name, Shape::PassRows(), {mixed}, outputs});
    list.outputs.insert(list.outputs.end(), outputs.begin(), outputs.end());
  };
  if (packed) {
    project("packed", {stack});
  } else if (grouped) {
    std::vector<Buffer> outputs{first, second};
    if (!value.slot.empty())
      outputs.push_back(value);
    project("grouped", std::move(outputs));
  } else {
    project("first", {first});
    project("second", {second});
    if (!value.slot.empty())
      project("value", {value});
  }
  if (!alpha.slot.empty())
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
  list.Add(packed ? "prepare_packed" : "prepare_separate", kv, {cache});
  if (project_index)
    list.Add("index", {mixed}, {ik});
  list.Add("store", {ik, ring}, {ring});
  if (sparse) {
    list.Add("pool", {ring}, {blocks});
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

  if (supplied)
    list.inputs.push_back(q);
  if (serial) {
    list.Add("layer", list.inputs, {out});
    return list;
  }
  if (pack && !supplied)
    list.Add("pack", {x}, {q});
  list.Add("router", {router_q8 ? q : x}, {router});
  list.Add("select", {router}, {ids, weights});
  const families::decoder::RowLaunch op{};
  families::decoder::AppendDenseMlp(
      list, {.gate = op(shared_q8 ? "shared_q8" : "shared_gate",
                        {shared_q8 ? q : x}, {gate}),
             .down = op("shared_down", {gate}, {shared})});
  if (routed_q4)
    families::decoder::AppendMoe(
        list, {},
        {.gate = op("routed_gate", {x, ids}, {activation}),
         .down = op("routed_down", {activation, ids}, {expert})},
        op("sum", {router, weights, expert, shared}, {out}));
  else
    list.Add("expert_slabs", {x, ids, router, weights, shared}, {out});
  return list;
}

}  // namespace gufo::models::qwen4exp::route
