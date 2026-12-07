#include "src/cache/slot_adapter.hpp"

#include <algorithm>

namespace gufo::cache {
namespace {
bool Covered(RestoreSlot::Coverage& ranges, std::size_t end) {
  std::ranges::sort(ranges);
  std::size_t frontier = 0;
  for (const auto& [first, last] : ranges) {
    if (first > frontier)
      return false;
    frontier = std::max(frontier, last);
  }
  return frontier == end;
}
}  // namespace

std::vector<Rows> PrefillChunks(Rows first, Rows end, Rows capacity) {
  if (capacity == 0)
    throw std::invalid_argument("zero prefill capacity");
  std::vector<Rows> ends;
  while (first < end) {
    first += std::min(end - first, capacity);
    ends.push_back(first);
  }
  return ends;
}

struct AsyncRestoreSlot::Job {
  AsyncRestoreSlot* owner;
  bool load;
  std::optional<cache::Completion> completion;
  std::optional<TransferResult> result;
  mutable std::mutex mutex;
  // Never blocks: a job locked by its submit counts as unsettled.
  bool Settled() const noexcept {
    const std::unique_lock lock(mutex, std::try_to_lock);
    return lock.owns_lock() && result.has_value();
  }
  bool Ready() const noexcept {
    const std::unique_lock lock(mutex, std::try_to_lock);
    return lock.owns_lock() && (result || completion->Ready());
  }
  TransferResult Wait() noexcept {
    const std::lock_guard lock(mutex);
    if (!result) {
      result = completion->Wait();
      completion.reset();
      if (load && *result == TransferResult::kFailed)
        owner->failed = true;
      --owner->pending;
    }
    return *result;
  }
};
class AsyncRestoreSlot::Signal final : public cache::CompletionSignal {
public:
  explicit Signal(std::shared_ptr<Job> job) : job_(std::move(job)) {}
  bool Ready() const noexcept override { return job_->Ready(); }
  TransferResult Wait() noexcept override { return job_->Wait(); }

private:
  std::shared_ptr<Job> job_;
};

Completion AsyncRestoreSlot::Submit(bool load, Stream& stream,
                                    const std::function<Completion()>& submit) {
  auto job = std::make_shared<Job>();
  job->owner = this;
  job->load = load;
  auto signal = std::make_unique<Signal>(job);
  // Drain can reach this job as soon as it is listed. Publish pending and
  // hold the job lock until either the completion or the failure is stored.
  const std::lock_guard submitting(job->mutex);
  {
    const std::lock_guard lock(jobs_mutex_);
    std::erase_if(jobs_,
                  [](const auto& previous) { return previous->Settled(); });
    jobs_.push_back(job);
    ++pending;
  }
  try {
    job->completion.emplace(submit());
  } catch (...) {
    (void)stream.Synchronize();
    job->result = TransferResult::kFailed;
    if (load)
      failed = true;
    --pending;
    throw;
  }
  return Completion(std::move(signal));
}

void AsyncRestoreSlot::Drain() noexcept {
  const std::lock_guard lock(jobs_mutex_);
  for (const auto& job : jobs_)
    (void)job->Wait();
  jobs_.clear();
}

SlotAdapterBase::SlotAdapterBase(Identity identity)
    : identity_(std::move(identity)) {
  if (identity_.empty())
    throw std::invalid_argument("cache identity must not be empty");
}

void SlotAdapterBase::BeginRestore(
    Slot& slot, std::span<const ComponentPosition> positions) {
  auto& state = StateOf(slot);
  if (!state.IsValid() || state.pending)
    throw std::logic_error("slot is not ready for a restore");
  if (positions.size() != descriptors_.size())
    throw std::invalid_argument("incomplete restore positions");
  std::vector<ComponentPosition> ordered;
  ordered.reserve(positions.size());
  for (const auto& descriptor : descriptors_) {
    const auto it =
        std::ranges::find(positions, descriptor.id, &ComponentPosition::id);
    if (it == positions.end())
      throw std::invalid_argument("missing restore frontier");
    ordered.push_back(*it);
  }
  std::vector<RestoreSlot::Coverage> coverage(ordered.size());
  PrepareRestore(state, ordered);
  state.expected = std::move(ordered);
  state.coverage = std::move(coverage);
  state.restoring = true;
  state.failed = false;
}

bool SlotAdapterBase::Validate(Slot& slot,
                               std::span<const ComponentPosition> positions) {
  auto& state = StateOf(slot);
  if (!state.restoring)
    throw std::logic_error("validation requires an active restore");
  bool complete = !state.failed && !state.pending &&
                  positions.size() == state.expected.size();
  for (std::size_t i = 0; complete && i < state.expected.size(); ++i) {
    const auto& expected = state.expected[i];
    const auto& d = descriptors_[i];
    const auto bytes = d.kind == ComponentKind::kAppendRows
                           ? expected.valid_rows * d.row_bytes
                           : PrivateStateBytes(d, expected.valid_rows);
    complete = std::ranges::find(positions, expected) != positions.end() &&
               Covered(state.coverage[i], bytes);
  }
  if (complete) {
    try {
      complete = CommitRestore(state);
    } catch (...) {
      complete = false;
    }
  }
  if (!complete) {
    state.failed = true;
    RestoreRefused(state);
    return false;
  }
  state.restoring = false;
  state.expected.clear();
  state.coverage.clear();
  return true;
}

bool SlotAdapterBase::Invalidate(Slot& slot) noexcept {
  RestoreSlot* state = nullptr;
  try {
    state = &StateOf(slot);
    if (state->pending || !ResetSlot(*state))
      return false;
    state->restoring = false;
    state->failed = false;
    state->expected.clear();
    state->coverage.clear();
    state->guard.AfterReset();
    return true;
  } catch (...) {
    if (state)
      state->failed = true;
    return false;
  }
}
}  // namespace gufo::cache
