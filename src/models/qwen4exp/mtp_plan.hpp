#pragma once

#include "src/core/speculative/draft_provider.hpp"
#include "src/core/speculative/prompt_lookup.hpp"
#include "src/core/text/launch_plan.hpp"
#include "src/models/qwen4exp/mtp_policy.hpp"

namespace gufo::models::qwen4exp {
struct MtpDraftBoundary {
  sampling::SamplerState::DrawState draws;
  speculative::PromptLookup<>::State lookup;
  MtpLengthController history;
  unsigned position;
  std::int32_t token;
};
template<class Request, class Lane, class Work>
class MtpDraftProvider final
    : public Work,
      public core::speculative::DraftProvider<const Request, Lane*,
                                              MtpDraftBoundary> {
public:
  using Work::Work;
  Lane* ProposeForRequest(const Request& r) override {
    return this->Propose(r);
  }
  MtpDraftBoundary Snapshot(const Request& r) const override {
    auto& s = *r.session;
    return {r.sampler->SaveDrawState(), s.lookup_.Save(), s.draft_length_,
            s.model_->executor_->MtpPosition(*s.session_), s.draft_token_};
  }
  void RestoreSnapshot(const Request& r, const MtpDraftBoundary& b) override {
    auto& s = *r.session;
    r.sampler->RestoreDrawState(b.draws);
    s.lookup_.Restore(b.lookup);
    s.draft_length_ = b.history;
    s.model_->executor_->MtpRewind(*s.session_, b.position);
    s.draft_token_ = b.token;
    s.valid_ = true;
  }
};

// The first head is ready on entry. AppendLookup may supply an entire suffix.
template<class Lane, class Judge, class Append, class Stop, class Lookup,
         class Forward>
bool ProposeMtpChain(Lane& lane, Judge judge, Append append, Stop stop,
                     Lookup lookup, Forward forward) {
  while (lane.chain.size() < lane.width) {
    const auto [keep, more] = judge();
    if (keep) {
      append();
      if (!stop()) {
        if (lookup())
          break;
        if (more) {
          if (lane.chain.size() < lane.width && !forward())
            return false;
          continue;
        }
      }
    }
    lane.width = lane.chain.size();
    break;
  }
  return true;
}

inline core::plan::LaunchList MtpProposalPlan(unsigned key) {
  using namespace core::plan;
  LaunchList list{{{"history"}}, {}, {}};
  list.Add("upload", {{"history"}}, {{"tokens"}});
  list.Add("embed", {{"tokens"}}, {{"embedding"}});
  list.Add("hidden", {{"history"}}, {{"hidden"}});
  list.Add("project", {{"hidden"}, {"embedding"}}, {{"residual"}});
  list.Add("mix", {{"residual"}}, {{"mix"}, {"inject"}});
  if (key == 0) {
    list.Add("cache", {{"mix"}}, {{"kv"}});
  } else {
    list.Add("attention", {{"mix"}}, {{"kv"}, {"block"}});
    list.Add("tail", {{"block"}, {"inject"}}, {{"block"}, {"inject"}});
    list.Add("combine", {{"residual"}, {"block"}, {"inject"}},
             {{"norm"}, {"residual"}});
    list.Add("ffn_mix", {{"norm"}, {"residual"}}, {{"mixed_ffn"}, {"inject"}});
    list.Add("experts", {{"mixed_ffn"}}, {{"experts"}});
    list.Add("finish", {{"experts"}, {"inject"}, {"residual"}}, {{"carry"}});
    if (key == 2)
      list.Add("head", {{"carry"}}, {{"prediction"}});
  }
  list.outputs = list.launches.back().writes;
  return list;
}
}  // namespace gufo::models::qwen4exp
