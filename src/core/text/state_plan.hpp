#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gufo::core::plan {

// An append-only ring still owns its absolute rows back to first, including
// ranges whose physical positions wrap.
constexpr bool RingRetains(std::size_t first, std::size_t written,
                           std::size_t capacity) {
  return first <= written && written - first <= capacity;
}

using StateOp = bool (*)(void*);

// Bind each grouped operation once, even when many visits use its codec.
class StatePlanBuilder {
public:
  void BeginWrite(StateOp op) { Add(begin_, op); }
  void Retain(StateOp op) { Add(retain_, op); }
  void Abort(StateOp op) { Add(abort_, op); }

  bool Prepare(void* frame) const { return Run(begin_, frame); }
  bool Keep(void* frame) const { return Run(retain_, frame); }
  bool Restore(void* frame) const { return Run(abort_, frame); }

private:
  static void Add(std::vector<StateOp>& ops, StateOp op) {
    if (op && std::ranges::find(ops, op) == ops.end())
      ops.push_back(op);
  }
  static bool Run(const std::vector<StateOp>& ops, void* frame) {
    return std::ranges::all_of(ops, [frame](StateOp op) { return op(frame); });
  }
  std::vector<StateOp> begin_, retain_, abort_;
};

struct SegmentRows {
  std::uint32_t first, count, width;

  std::uint32_t segments() const { return (count - 1) / width + 1; }
  std::uint32_t rows(std::uint32_t segment) const {
    return std::min(width, count - segment * width);
  }
  std::uint32_t offset(std::uint32_t segment) const {
    return first + segment * width;
  }

  struct Prefix {
    std::uint32_t segment, rows;
    bool whole;
  };
  Prefix prefix(std::uint32_t keep) const {
    const auto segment = (keep - 1) / width;
    const auto local = keep - segment * width;
    return {segment, local, local == rows(segment)};
  }
};

// Progress records reflect enqueued writes. Recovery runs after the
// submission's queues have drained, including when execution throws.
struct StateJournal {
  bool armed{}, base{}, written{}, clobbered{};

  bool Resolve(auto&& restore, auto&& invalidate) const {
    if (!armed)
      return true;
    if (!clobbered && (!written || base) && restore())
      return true;
    invalidate();
    return false;
  }
};

// Append marks stay with the original pack as lanes drop out. A lane only
// acquires an epoch when a slot actually starts writing.
class AppendReceipt {
public:
  AppendReceipt() = default;
  AppendReceipt(const AppendReceipt&) = delete;
  AppendReceipt& operator=(const AppendReceipt&) = delete;

  void Bind(std::uint32_t& clock, std::uint64_t& version, std::uint32_t rows) {
    position = &clock;
    epoch = &version;
    start = clock;
    count = rows;
    expected = version;
    phase = Phase::Ready;
  }
  bool BeginWrite() {
    if (phase != Phase::Ready || *position != start || *epoch != expected)
      return false;
    ++expected;
    ++*epoch;
    phase = Phase::Writing;
    return true;
  }
  bool Resolve(std::uint32_t keep, auto&& retain) {
    if (phase != Phase::Writing || *position != start || *epoch != expected ||
        keep > count)
      return false;
    phase = Phase::Consumed;
    if (!retain(start + keep))
      return false;
    *position = start + keep;
    return true;
  }

private:
  std::uint32_t* position{};
  std::uint64_t* epoch{};
  std::uint32_t start{}, count{};
  std::uint64_t expected{};
  enum class Phase { Empty, Ready, Writing, Consumed } phase{};
};

}  // namespace gufo::core::plan
