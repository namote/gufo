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
