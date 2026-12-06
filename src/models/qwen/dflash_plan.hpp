#pragma once

#include <cmath>

#include "src/core/speculative/draft_provider.hpp"
#include "src/families/decoder/blocks.hpp"

namespace gufo::models::qwen {
// A selector produces one block. Lookup, capacity and RNG draw count precede
// submission; an empty block consumes no draws.
template<class Width, class Lookup, class Project>
core::speculative::DraftProposal ProposeDFlash(
    unsigned position, unsigned budget, unsigned context, float temperature,
    std::uint64_t* rng, Width width, Lookup lookup, Project project) {
  const unsigned room = position < context ? context - position - 1 : 0;
  budget = std::min(budget, room);
  if (auto copy = lookup(budget))
    return std::move(*copy);
  core::speculative::DraftProposal result;
  result.start_pos = position;
  const unsigned count = width(budget);
  if (!count)
    return result;
  std::vector<float> draws;
  if (temperature > 0) {
    draws.reserve(count);
    for (unsigned i = 0; i < count; ++i)
      draws.push_back(sampling::Uniform(rng));
  }
  project(count, std::span<const float>(draws), result);
  return result;
}

template<class Device>
class DFlashDraftProvider : public core::speculative::TokenDraftBackend {
  using Proposal = core::speculative::DraftProposal;
  using Request = core::speculative::DraftProposalRequest;

public:
  Proposal Propose(std::span<const sampling::TokenId> tokens, unsigned pos,
                   unsigned count) final {
    return ProposeForRequest({this, tokens, pos, count});
  }
  Proposal ProposeSampled(std::span<const sampling::TokenId> tokens,
                          unsigned pos, unsigned count, float temperature,
                          std::uint64_t* rng) final {
    if (!(temperature > 0))
      throw std::invalid_argument("invalid DFlash sampled temperature");
    return ProposeForRequest({this, tokens, pos, count, temperature, rng});
  }
  Proposal ProposeForRequest(const Request& r) final {
    if (!std::isfinite(r.temperature) || r.temperature < 0 ||
        (r.temperature > 0 && !r.rng_state))
      throw std::invalid_argument("invalid DFlash request sampling");
    auto& device = static_cast<Device&>(*this);
    device.PrepareProposal(r);
    return ProposeDFlash(
        r.position, r.max_tokens, device.config_.max_context, r.temperature,
        r.rng_state,
        [&](auto budget) {
          return device.controller_.Choose(budget, r.position);
        },
        [&](auto budget) {
          return device.TryLookup(r.tokens, r.position, budget,
                                  r.temperature > 0);
        },
        [&](auto count, auto draws, auto& result) {
          device.ReadProposal(r, count, draws, result);
        });
  }
};

inline core::plan::LaunchList DFlashProposal(unsigned layers) {
  using namespace core::plan;
  LaunchList list{{{"tokens"}}, {{"selection"}}, {}};
  using namespace families::decoder;
  const Buffer x{"hidden"}, n{"normed"}, conv{"conv"}, dyn{"dynamic"}, q{"q"},
      k{"k"}, v{"v"}, ctx{"attention"}, act{"activation"};
  list.Add("embed", {{"tokens"}}, {x});
  for (unsigned i = 0; i < layers; ++i) {
    const RowLaunch op{i};
    list.Add("attn_norm", {x}, {n}, i);
    list.Add("attn_conv", {n}, {conv, dyn}, i);
    AppendProjection(list, op("qkv", {conv}, {q, k, v}));
    list.Add("rope", {q, k}, {q, k}, i);
    list.Add("attention", {q, k, v}, {ctx}, i);
    AppendProjection(list, op("attn_out", {ctx, dyn}, {conv}));
    AppendResidual(list, op("attn_residual", {x, conv}, {x}));
    list.Add("ffn_norm", {x}, {n}, i);
    AppendDenseMlp(list, {.convert = op("ffn_conv", {n}, {dyn, conv}),
                          .gate = op("gate_up", {conv}, {act}),
                          .down = op("ffn_down", {act, dyn}, {conv})});
    AppendResidual(list, op("ffn_residual", {x, conv}, {x}));
  }
  list.Add("norm", {x}, {n}, layers);
  list.Add("head", {n}, {{"logits"}, {"selector"}}, layers);
  list.Add("select", {{"logits"}, {"selector"}, {"tokens"}}, {{"selection"}},
           layers);
  return list;
}
}  // namespace gufo::models::qwen
