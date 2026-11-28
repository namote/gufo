// Typical acceptance of DSpark proposals (SamplingConfig::typical_acceptance,
// serve --typical-acceptance, request typical_acceptance), host only.
//
// DSpark verification keeps a proposal while it equals the row's own
// selection (runner.cpp Resolve), so every token is the one AR decoding
// draws. With typical acceptance on, a drafter proposal that selection
// rejects is still kept when Flash-Next's rule (sampling::TypicalProposal:
// p > 0 and p >= min(0.09, 0.3 exp(-H)) under the row's sampling
// distribution) and its guards allow it; the output then no longer follows
// the sampling distribution exactly. See plan/inkling2/I7B-DESIGN.md §3.
#pragma once

#include "src/core/sampling.hpp"
#include "src/core/typical_acceptance.hpp"
#include "src/models/inkling2/state_layout.hpp"

namespace gufo::models::inkling2 {

/// Blocks whose tokens typical acceptance may relax: answer text and a
/// call's body. A thought stays exact (the guard Flash-Next applies before
/// </think>), and so do the tokens after a header that choose the block or a
/// call's name, and the gap between blocks.
[[nodiscard]] constexpr bool TypicalBlock(Block block) noexcept {
  return block == Block::kText || block == Block::kToolBody;
}

/// Whether typical acceptance keeps `draft`, a drafter proposal the row's
/// own selection rejected, as the next generated token. `block` is the block
/// the committed tokens left; `framing` marks a special (framing) or stop
/// token, which is never relaxed; `working` is the request's sampler before
/// the row's token is accepted. `target()` returns the row's sampling
/// distribution (the runner's masks applied; the distribution the row's own
/// selection used) and runs only once the cheap guards pass. A typical
/// proposal the repetition guard refuses opens the request's exact window
/// (SamplerState::AllowsTypicalAcceptance). Copied proposals never ask.
template<class Target>
[[nodiscard]] bool KeepTypicalDraft(sampling::SamplerState& working,
                                    Block block, bool framing,
                                    sampling::TokenId draft, Target&& target) {
  if (!TypicalBlock(block) || framing || !working.TypicalAcceptanceOpen())
    return false;
  return sampling::TypicalProposal(target(), draft) &&
         working.AllowsTypicalAcceptance(draft);
}

}  // namespace gufo::models::inkling2
