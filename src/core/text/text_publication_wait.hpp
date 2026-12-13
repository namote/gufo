#ifndef GUFO_CORE_TEXT_TEXT_PUBLICATION_WAIT_HPP_
#define GUFO_CORE_TEXT_TEXT_PUBLICATION_WAIT_HPP_

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace gufo::server {

struct TextPendingPublication {
  static constexpr std::size_t kMinimumGainTokens = 4096;
  std::uint64_t checkpoint_id{};
  std::size_t available_tokens{};
  std::size_t pending_tokens{};
  // A short conversation has no usable prefix until this write publishes,
  // even while its source is still decoding or settling cancellation.
  bool short_replay{};
  // The write is the request's own complete prompt (an unchanged retry): a
  // shorter boundary publishing first must not cut the wait short.
  bool exact_retry{};
  // Of available_tokens, what any number of waiting requests can restore:
  // not an idle slot's live frontier or in-place point, which serves one.
  std::size_t shared_tokens{};
  // short_replay when only shared_tokens are available.
  bool shared_short_replay{};
  // Keeps the write ahead of ordinary jobs and protects it from replacement
  // until the last waiting request releases its handle.
  std::shared_ptr<const void> priority{};

  [[nodiscard]] bool WorthWaiting() const {
    return Gain() > kMinimumGainTokens || (short_replay && Gain() != 0);
  }

  [[nodiscard]] std::size_t Gain() const {
    return pending_tokens - std::min(pending_tokens, available_tokens);
  }

  // This wait as seen by a request left with only what every waiter can
  // restore (another request takes the in-place state).
  [[nodiscard]] TextPendingPublication ForShared() const {
    auto shared = *this;
    shared.available_tokens = shared_tokens;
    shared.short_replay = shared_short_replay;
    return shared;
  }
};

namespace detail {

// One estimator per scheduler/model pool. Only the scheduler worker uses it.
// Admission needs an estimate of useful saved work, not a lifetime average
// dominated by an old warmup or by tiny cached continuations.
class PublicationWaitEstimate {
public:
  using Milliseconds = std::chrono::duration<double, std::milli>;
  static constexpr auto kMaximumWait = std::chrono::seconds(120);
  static constexpr auto kShortReplayMaximumWait = std::chrono::seconds(2);

  void Observe(std::size_t tokens, double milliseconds) {
    if (tokens < 256 || !std::isfinite(milliseconds) || milliseconds < 1)
      return;
    samples_[next_] = {static_cast<double>(tokens), milliseconds};
    next_ = (next_ + 1) % samples_.size();
  }

  // Only the first step of a cold short prompt: warm suffixes and later
  // checkpoint tails measure different work and must not calibrate this.
  void ObserveColdShort(std::size_t tokens, double milliseconds) {
    if (!tokens || tokens >= 256 || !std::isfinite(milliseconds) ||
        milliseconds < 1)
      return;
    short_samples_[short_next_] = {static_cast<double>(tokens), milliseconds};
    short_next_ = (short_next_ + 1) % short_samples_.size();
  }

  [[nodiscard]] std::optional<Milliseconds> Limit(std::size_t gain) const {
    if (gain && gain < 256) {
      const Sample* nearest = nullptr;
      // Newest first; equal-size observations use the latest timing.
      for (std::size_t i = 0; i < short_samples_.size(); ++i) {
        const auto& sample =
            short_samples_[(short_next_ + short_samples_.size() - 1 - i) %
                           short_samples_.size()];
        if (sample.tokens && (!nearest || std::abs(sample.tokens - gain) <
                                              std::abs(nearest->tokens - gain)))
          nearest = &sample;
      }
      if (nearest)
        return Milliseconds(
            std::min(Milliseconds(kMaximumWait).count(),
                     static_cast<double>(gain) * nearest->milliseconds /
                         nearest->tokens));
    }
    double tokens = 0, milliseconds = 0;
    for (const auto& sample : samples_) {
      tokens += sample.tokens;
      milliseconds += sample.milliseconds;
    }
    if (tokens == 0)
      return std::nullopt;
    const auto cost = static_cast<double>(gain) * (milliseconds / tokens);
    return Milliseconds(std::min(Milliseconds(kMaximumWait).count(), cost));
  }

  [[nodiscard]] Milliseconds ShortReplayLimit(std::size_t gain) const {
    const Milliseconds cap = kShortReplayMaximumWait;
    return std::min(cap, Limit(gain).value_or(cap));
  }

private:
  struct Sample {
    double tokens{}, milliseconds{};
  };
  std::array<Sample, 8> samples_{}, short_samples_{};
  std::size_t next_{}, short_next_{};
};

// A parked request's deadline after it re-polls its pending write (the
// write's new cost bound `limit`): better usable cache or faster recent
// prefill may shorten it, nothing extends it. An unchanged retry keeps it,
// within the short-replay cap: a shorter boundary publishing first would
// leave its last tokens to prefill in other passes than the request it
// retries (other bits), while its own prompt end restores it exactly.
[[nodiscard]] inline PublicationWaitEstimate::Milliseconds UpdatedWaitLimit(
    PublicationWaitEstimate::Milliseconds current,
    const TextPendingPublication& pending,
    PublicationWaitEstimate::Milliseconds limit) {
  return pending.exact_retry
             ? std::min(current,
                        PublicationWaitEstimate::Milliseconds(
                            PublicationWaitEstimate::kShortReplayMaximumWait))
             : std::min(current, limit);
}

}  // namespace detail
}  // namespace gufo::server

#endif  // GUFO_CORE_TEXT_TEXT_PUBLICATION_WAIT_HPP_
