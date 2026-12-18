#ifndef GUFO_CORE_SPECULATIVE_DRAFT_PROVIDER_HPP_
#define GUFO_CORE_SPECULATIVE_DRAFT_PROVIDER_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "src/core/sampling.hpp"

namespace gufo::core::speculative {

/// Represents a speculative draft proposal block
struct DraftProposal {
  std::vector<sampling::TokenId> tokens;
  std::vector<sampling::TokenId> candidate_ids;
  std::vector<float> candidate_probabilities;
  std::size_t candidates_per_token{0};
  std::uint32_t start_pos{0};
  bool from_lookup{false};
};

struct DraftTargetContext {
  std::span<const sampling::TokenId> prompt_tokens;
  std::span<const float> prompt_hidden_states;
  std::size_t hidden_size{0};
  sampling::TokenId first_token{0};
};

// A request may refer directly to native device rows. Its checkpoint contains
// only provider state that can be recovered at this request boundary.
template<class Request, class Proposal, class Checkpoint>
class DraftProvider {
public:
  virtual ~DraftProvider() = default;
  virtual Proposal ProposeForRequest(Request& request) = 0;
  virtual Checkpoint Snapshot(Request& request) const = 0;
  virtual void RestoreSnapshot(Request& request, const Checkpoint& state) = 0;
};

class TokenDraftBackend;

/// Independent requests that may share a draft-model forward pass. Each RNG
/// belongs to its request; batching must preserve its proposal distribution.
struct DraftProposalRequest {
  TokenDraftBackend* backend{nullptr};
  std::span<const sampling::TokenId> tokens;
  std::uint32_t position{0};
  std::uint32_t max_tokens{0};
  float temperature{0.0F};
  std::uint64_t* rng_state{nullptr};
  const sampling::SamplerState* sampler{nullptr};
};

class DraftSnapshot {
public:
  DraftSnapshot() = default;
  virtual ~DraftSnapshot() = default;

  DraftSnapshot(const DraftSnapshot&) = delete;
  DraftSnapshot& operator=(const DraftSnapshot&) = delete;
  DraftSnapshot(DraftSnapshot&&) = delete;
  DraftSnapshot& operator=(DraftSnapshot&&) = delete;

  [[nodiscard]] virtual std::size_t PayloadBytes() const noexcept = 0;

  /// Stable model-owned byte payload used by persistent continuation caches.
  [[nodiscard]] virtual std::size_t PersistentPayloadBytes() const {
    throw std::logic_error(
        "draft backend snapshot does not support persistent sizing");
  }

  /// Serializes the persistent payload into an exactly sized destination.
  [[nodiscard]] virtual std::size_t SerializePersistent(
      std::span<std::uint8_t>) const {
    throw std::logic_error(
        "draft backend snapshot does not support persistence");
  }
};

/// Provider-neutral interface for draft token generators (MTP heads, small
/// model, heuristic)
class TokenDraftBackend
    : public DraftProvider<const DraftProposalRequest, DraftProposal,
                           std::unique_ptr<DraftSnapshot>> {
public:
  /// Returns the name / type of the draft backend
  [[nodiscard]] virtual std::string_view Name() const noexcept = 0;

  /// Proposes up to max_tokens draft tokens given the current sequence
  [[nodiscard]] virtual DraftProposal Propose(
      std::span<const sampling::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens) = 0;

  /// Samples proposals from the draft distribution and returns each sparse
  /// proposal row needed by lossless speculative rejection sampling. A row
  /// must describe the distribution actually sampled, conditional on earlier
  /// proposals. Do not discard a sampled token based on its own probability:
  /// that conditions the proposal without updating its reported distribution.
  [[nodiscard]] virtual DraftProposal ProposeSampled(
      std::span<const sampling::TokenId>, std::uint32_t, std::uint32_t, float,
      std::uint64_t*) {
    throw std::logic_error(
        "draft backend does not support lossless sampled proposals");
  }

  /// Returns true when ProposeSampled returns the exact proposal
  /// probabilities required by lossless speculative rejection sampling.
  [[nodiscard]] virtual bool SupportsSampledProposals() const noexcept {
    return false;
  }

  /// Numeric target sampling controls can guide q without constraining p.
  /// Backends that do not use them retain their original proposal path.
  [[nodiscard]] DraftProposal ProposeForRequest(
      const DraftProposalRequest& request) override {
    return request.temperature > 0.0F
               ? ProposeSampled(request.tokens, request.position,
                                request.max_tokens, request.temperature,
                                request.rng_state)
               : Propose(request.tokens, request.position, request.max_tokens);
  }

  /// Providers can share projections while retaining separate request state.
  /// The default preserves the ordinary per-request proposal operations.
  [[nodiscard]] virtual std::vector<DraftProposal> ProposeBatch(
      std::span<const DraftProposalRequest> requests) {
    for (std::size_t index = 0; index < requests.size(); ++index) {
      if (requests[index].backend == nullptr)
        throw std::invalid_argument("draft batch contains a null backend");
      for (std::size_t previous = 0; previous < index; ++previous) {
        if (requests[index].backend == requests[previous].backend)
          throw std::invalid_argument("draft batch repeats a session");
      }
    }
    std::vector<DraftProposal> proposals;
    proposals.reserve(requests.size());
    for (const auto& request : requests) {
      proposals.push_back(request.backend->ProposeForRequest(request));
    }
    return proposals;
  }

  /// Returns true when the backend consumes target-model hidden states.
  [[nodiscard]] virtual bool RequiresTargetHiddenStates() const noexcept {
    return false;
  }

  /// Exact zero-based target layer outputs required by the draft backend.
  /// An empty span means the final target layer only.
  [[nodiscard]] virtual std::span<const std::uint32_t> TargetHiddenLayerIds()
      const noexcept {
    return {};
  }

  /// Primes provider-specific state after target prompt prefill.
  [[nodiscard]] virtual bool PrimeTargetContext(const DraftTargetContext&) {
    return true;
  }

  /// Appends externally supplied tokens and their target features to an
  /// already primed draft. Position is the first new target input position.
  [[nodiscard]] virtual bool AppendTargetContext(
      const DraftTargetContext& context, std::uint32_t) {
    if (context.hidden_size == 0 ||
        context.prompt_hidden_states.size() !=
            context.prompt_tokens.size() * context.hidden_size) {
      return false;
    }
    for (std::size_t row = 0; row < context.prompt_tokens.size(); ++row) {
      UpdateTargetHidden(context.prompt_hidden_states.subspan(
          row * context.hidden_size, context.hidden_size));
    }
    return true;
  }

  /// Supplies the target hidden state paired with the next correction token.
  virtual void UpdateTargetHidden(std::span<const float>) {}

  /// Notifies the draft backend of which tokens were accepted and the target
  /// correction token
  virtual void AcceptFeedback(std::span<const sampling::TokenId>,
                              sampling::TokenId) {}

  /// Exact payload bytes that Snapshot() will allocate at the current
  /// committed boundary.
  [[nodiscard]] virtual std::size_t SnapshotPayloadBytes() const {
    throw std::logic_error("draft backend does not support snapshot sizing");
  }

  [[nodiscard]] virtual std::unique_ptr<DraftSnapshot> Snapshot() const {
    throw std::logic_error("draft backend does not support snapshots");
  }

  virtual void RestoreSnapshot(const DraftSnapshot&) {
    throw std::logic_error("draft backend does not support snapshot restore");
  }

  /// Restores a stable model-owned payload into this backend.
  virtual void RestorePersistentSnapshot(std::span<const std::uint8_t>) {
    throw std::logic_error(
        "draft backend does not support persistent snapshot restore");
  }

  std::unique_ptr<DraftSnapshot> Snapshot(
      const DraftProposalRequest&) const final {
    return Snapshot();
  }
  void RestoreSnapshot(const DraftProposalRequest&,
                       const std::unique_ptr<DraftSnapshot>& state) final {
    RestoreSnapshot(*state);
  }

  /// Resets internal draft generator state
  virtual void Reset() noexcept {}

  /// Starts a new generation over retained model state. Request-local proposal
  /// policies must reset so cache reuse does not change seeded generation.
  virtual void BeginRequest() noexcept {}
};

/// What an MTP chain restores when its proposal is abandoned before the
/// target commits: the request's draws, the chain's width history and the
/// draft module's cache frontier, plus any provider state (`Extra`, such as
/// a prompt-lookup index or a draft carried between cycles).
template<class History, class Extra = std::monostate>
struct MtpDraftBoundary {
  sampling::SamplerState::DrawState draws;
  History history;
  unsigned position;
  Extra extra{};
};

/// An MTP chain provider: `Work` proposes a lane for a request
/// (Propose) and saves and restores the request's boundary
/// (SaveBoundary/RestoreBoundary of `typename Work::Boundary`). The model
/// owns the work; this binds it to the DraftProvider contract used by
/// VerificationLoop::RunPrepared.
template<class Request, class Lane, class Work>
class MtpDraftProvider final
    : public Work,
      public DraftProvider<const Request, Lane*, typename Work::Boundary> {
public:
  using Boundary = typename Work::Boundary;
  using Work::Work;
  Lane* ProposeForRequest(const Request& r) override {
    return this->Propose(r);
  }
  Boundary Snapshot(const Request& r) const override {
    return Work::SaveBoundary(r);
  }
  void RestoreSnapshot(const Request& r, const Boundary& b) override {
    Work::RestoreBoundary(r, b);
  }
};

/// Advances an MTP chain of `lane.chain` up to `lane.width` entries. The
/// first head is ready on entry. `judge` decides whether to keep the ready
/// draft and whether to draft another; `append` adds it; `stop` ends the
/// chain at a stop token; `lookup` may supply an entire suffix; `forward`
/// runs the next head. A chain that stops early narrows `lane.width` to its
/// length. False when a head pass fails.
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

}  // namespace gufo::core::speculative

#endif  // GUFO_CORE_SPECULATIVE_DRAFT_PROVIDER_HPP_
