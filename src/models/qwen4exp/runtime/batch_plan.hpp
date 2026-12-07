#pragma once

#include "src/families/decoder/blocks.hpp"
#include "src/families/decoder/moe.hpp"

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

using families::decoder::BatchMoe;

}  // namespace gufo::models::qwen4exp::route
