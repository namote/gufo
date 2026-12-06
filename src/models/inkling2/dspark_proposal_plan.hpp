#pragma once

#include "src/core/speculative/draft_provider.hpp"
#include "src/core/speculative/prompt_lookup.hpp"
#include "src/core/text/launch_plan.hpp"
#include "src/models/inkling2/dspark_policy.hpp"

namespace gufo::models::inkling2::dsp {

struct DsparkDraftBoundary {
  speculative::PromptLookup<std::int32_t>::State lookup;
  DsparkBackoff neural;
  CopyBackoff copy;
};
template<class Request, class Work>
class DsparkDraftProvider final
    : public Work,
      public core::speculative::DraftProvider<Request, Request*,
                                              DsparkDraftBoundary> {
public:
  using Work::Work;
  Request* ProposeForRequest(Request& r) override { return this->Propose(r); }
  DsparkDraftBoundary Snapshot(Request& d) const override {
    return {d.st.lookup.Save(), d.st.backoff, d.st.copy_backoff};
  }
  void RestoreSnapshot(Request& d, const DsparkDraftBoundary& b) override {
    d.st.lookup.Restore(b.lookup);
    d.st.backoff = b.neural;
    d.st.copy_backoff = b.copy;
  }
};

// A lane publishes the finite prefix that its Markov steps actually produced.
template<class Lane, class Prepare, class Submit, class Read, class Finish>
void ProposeDspark(std::span<Lane> lanes, int capacity, Prepare prepare,
                   Submit submit, Read read, Finish finish, const int* tokens,
                   const float* confidence) {
  bool active = false;
  for (unsigned g = 0; g < lanes.size(); ++g) {
    auto& lane = lanes[g];
    lane.n = std::clamp(lane.n, 0, capacity);
    lane.done = 0;
    prepare(g, lane);
    active |= lane.n > 0;
  }
  if (!active)
    return;
  submit();
  for (unsigned g = 0; g < lanes.size(); ++g)
    read(g, lanes[g].done);
  finish();
  for (unsigned g = 0; g < lanes.size(); ++g) {
    auto& lane = lanes[g];
    const auto* src = tokens + g * capacity;
    lane.done = std::find(src, src + lane.done, -1) - src;
    if (!lane.done)
      continue;
    std::copy_n(src, lane.done, lane.out);
    if (lane.confidence)
      std::copy_n(confidence + g * capacity, lane.done, lane.confidence);
  }
}

enum class Projection : unsigned { Qkv, AttentionOut, GateUp, Down, Count };

// Each session owns a contiguous draft block. The GEMVs consume every block
// together. Attention visits one session at a time using its own cache.
inline core::plan::LaunchList ProposalBlock(unsigned sessions, unsigned layers,
                                            bool bf16, bool head_bf16,
                                            unsigned capacity) {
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
  const Buffer state{"state"}, latent{"latent"}, logits{"logits"},
      selection{"selection"};
  add("reset_state", {}, {state});
  for (layer = 1; layer <= capacity; ++layer) {
    add("markov", {h, state}, {state, latent});
    add(bf16 ? "lr_bf16" : "lr_q8", {base, latent}, {logits});
    add("select", {logits}, {selection});
  }
  list.outputs = {selection};
  return list;
}
}  // namespace gufo::models::inkling2::dsp
