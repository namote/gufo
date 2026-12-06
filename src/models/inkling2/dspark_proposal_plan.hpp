#pragma once

#include "src/core/text/launch_plan.hpp"

namespace gufo::models::inkling2::dsp {

enum class Projection : unsigned { Qkv, AttentionOut, GateUp, Down, Count };

// Each session owns a contiguous draft block. The GEMVs consume every block
// together. Attention visits one session at a time using its own cache.
inline core::plan::LaunchList ProposalBlock(unsigned sessions, unsigned layers,
                                            bool bf16, bool head_bf16) {
  using namespace core::plan;
  Buffer x{"hidden"}, h{"normed"}, q{"q"}, k{"k"}, v{"v"}, ctx{"context"},
      y{"writer"}, gate{"gate"}, up{"up"}, act{"activation"}, base{"base"};
  LaunchList list{{{"anchor"}}, {base, h}, {}};
  unsigned layer = 0;
  auto add = [&](std::string_view name, std::initializer_list<Buffer> in,
                 std::initializer_list<Buffer> out, unsigned lane = 0) {
    list.launches.push_back(
        {name, Shape::PassRows(0, 0, lane), in, out, layer});
  };
  auto projection = [&](Projection role, std::string_view bf,
                        std::string_view q8, std::initializer_list<Buffer> in,
                        std::initializer_list<Buffer> out) {
    add(bf16 ? bf : q8, in, out, static_cast<unsigned>(role));
  };
  add("embed", {{"anchor"}}, {x, h});
  for (; layer < layers; ++layer) {
    projection(Projection::Qkv, "qkv_bf16", "qkv_q8", {h}, {q, k, v});
    for (unsigned lane = 0; lane < sessions; ++lane) {
      add("qk_rope", {q, k}, {q, k}, lane);
      add(bf16 ? "attn_f32" : "attn_f16", {q, k, v}, {ctx}, lane);
    }
    projection(Projection::AttentionOut, "out_bf16", "out_q8", {ctx}, {y});
    add("ffn_norm", {x, y}, {x, h});
    projection(Projection::GateUp, "gate_bf16", "gate_q8", {h}, {gate, up});
    add(bf16 ? "swiglu_f32" : "swiglu_f16", {gate, up}, {act});
    projection(Projection::Down, "down_bf16", "down_q8", {act}, {y});
    add("next_norm", {x, y}, {x, h});
  }
  add(head_bf16 ? "head_bf16" : "head_q8", {h}, {base});
  add("head_delta", {h, base}, {base});
  return list;
}
inline core::plan::LaunchList ProposalMarkov(bool bf16) {
  using namespace core::plan;
  const auto shape = Shape::PassRows();
  return {{{"hidden"}, {"state"}, {"base"}},
          {{"state"}, {"logits"}},
          {{"markov", shape, {{"hidden"}, {"state"}}, {{"state"}, {"latent"}}},
           {bf16 ? "lr_bf16" : "lr_q8",
            shape,
            {{"base"}, {"latent"}},
            {{"logits"}}}}};
}
inline core::plan::LaunchList ProposalDraw(bool coupled) {
  return {{{"logits"}},
          {{"selection"}},
          {{coupled ? "coupled" : "argmax",
            core::plan::Shape::PassRows(),
            {{"logits"}},
            {{"selection"}}}}};
}
}  // namespace gufo::models::inkling2::dsp
