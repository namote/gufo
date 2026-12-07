#pragma once

#include <array>
#include <optional>
#include <string>
#include <utility>

#include "src/core/text/batch_rows.hpp"
#include "src/core/text/block_program.hpp"

namespace gufo::core::plan {

// An embedding patch lives in the input token coordinate system. A pass
// binds its overlapping rows before copying them into its own row storage.
struct InputRows {
  std::size_t first{}, count{};
  const float* device{};
};

struct InputOverlap {
  std::size_t source, destination, count;
};

[[nodiscard]] constexpr InputOverlap JoinInputRows(std::size_t first,
                                                   std::size_t count,
                                                   std::size_t pass_first,
                                                   std::size_t pass_rows) {
  const auto start = std::max(first, pass_first);
  const auto source = start - first;
  const auto destination = start - pass_first;
  return {source, destination,
          source < count && destination < pass_rows
              ? std::min(count - source, pass_rows - destination)
              : 0};
}

// A target selects a contiguous tail of input rows. The result buffer is
// compact across lanes, even when an intervening lane has no output.
template<class Session>
struct LaneRequest {
  Session* session{};
  std::span<const std::int32_t> tokens, targets;
  std::uint32_t expected = session ? session->position() : 0;
  std::size_t selected = targets.size();
  std::uint64_t epoch = session ? session->MutationEpoch() : 0;
  bool provisional{};
  struct Checkpoint {
    const Session* source;
    const DecoderFrontier* state;
    std::uint32_t prefix;
  };
  const Checkpoint* checkpoint{};
};

struct SubmissionLimits {
  std::uint32_t rows, output = UINT32_MAX;
  bool reject_cancelled = true;
  bool checkpoints{};
};

struct LaneRows {
  DecoderFrontier* state;
  std::uint64_t epoch;
  std::uint32_t start, first, count, output, selected;
  struct Counter {
    std::uint32_t* address{};
    std::uint32_t value{};
  } counter{};
  std::uint32_t head_first() const { return first + count - selected; }
  bool armed() const {
    return state && state->position_ == start &&
           state->mutation_epoch_ == epoch;
  }
};

struct PassFrame {
  std::span<LaneRows> lanes;
  std::uint32_t rows{}, outputs{}, visit_end{};

  bool Arm(bool provisional) const {
    for (const auto& lane : lanes)
      if (lane.state->position_ != lane.start ||
          lane.state->mutation_epoch_ + 1 != lane.epoch)
        return false;
    for (const auto& lane : lanes)
      lane.state->BeginTarget(provisional ? lane.count : 0);
    return true;
  }

  template<class Session>
  BatchRows::Error Bind(std::span<const LaneRequest<Session>> requests,
                        std::uint32_t capacity, auto&& frontier) {
    using Error = BatchRows::Error;
    if (requests.size() != lanes.size())
      return Error::Width;
    const auto pack = BatchRows::Pack(
        lanes.size(), capacity, [&](auto i) { return requests[i].session; },
        [&](auto i) { return requests[i].tokens.size(); });
    if (pack.error != Error::None)
      return pack.error;
    rows = outputs = 0;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
      const auto& request = requests[i];
      auto& state = frontier(*request.session);
      const auto n = static_cast<std::uint32_t>(request.tokens.size());
      if (request.expected != state.position_ ||
          request.epoch != state.mutation_epoch_ || request.selected > n ||
          (!request.targets.empty() &&
           request.targets.size() != request.selected) ||
          n > UINT32_MAX - request.expected)
        return Error::Width;
      lanes[i] = {&state,
                  state.mutation_epoch_ + 1,
                  request.expected,
                  rows,
                  n,
                  outputs,
                  static_cast<std::uint32_t>(request.selected)};
      rows += n;
      outputs += lanes[i].selected;
    }
    return Error::None;
  }

  template<class Session>
  bool Admit(std::span<const LaneRequest<Session>> requests,
             SubmissionLimits limits, const void* owner, std::uint32_t vocab,
             std::string* error) {
    using Error = BatchRows::Error;
    const auto status =
        Bind(requests, limits.rows,
             [](Session& session) -> DecoderFrontier& { return session; });
    if (status != Error::None)
      return Reject(error, status == Error::Duplicate
                               ? "submission names a session twice"
                           : status == Error::Capacity
                               ? "token batch exceeds the batch limit"
                               : "invalid session or rows in submission");
    if (outputs > limits.output)
      return Reject(error, "requested rows exceed the pass limit");
    const auto valid = [vocab](auto t) {
      return t >= 0 && static_cast<std::uint32_t>(t) < vocab;
    };
    for (const auto& lane : requests) {
      if (lane.session->SubmissionOwner() != owner ||
          !BatchRows::FitsContext(lane.expected, lane.tokens.size(),
                                  lane.session->max_context()))
        return Reject(error, "invalid session or context is full");
      if (!std::ranges::all_of(lane.tokens, valid) ||
          !std::ranges::all_of(lane.targets, valid))
        return Reject(error, "token out of range");
      if (const auto* checkpoint = lane.checkpoint) {
        bool supported = false;
        if constexpr (requires { lane.session->SupportsTargetCheckpoint(); })
          supported = lane.session->SupportsTargetCheckpoint();
        if (!limits.checkpoints || !supported ||
            checkpoint->source != lane.session || !checkpoint->state ||
            !checkpoint->prefix || checkpoint->prefix > lane.tokens.size() ||
            checkpoint->state->position_ != lane.expected + checkpoint->prefix)
          return Reject(error, "prefill checkpoint does not match this pass");
      }
      if constexpr (requires { lane.session->CheckCancellation(error); })
        if (limits.reject_cancelled && !lane.session->CheckCancellation(error))
          return false;
    }
    return true;
  }

  template<class Session, class Control>
  bool Stage(std::span<const LaneRequest<Session>> requests, Control* controls,
             std::int32_t* tokens, std::int32_t* targets, bool provisional,
             std::string* error) const {
    for (const auto& request : requests)
      request.session->ProtectTarget(request.expected);
    if (!Arm(provisional))
      return Reject(error, "target submission is stale");
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const auto& request = requests[i];
      const auto& row = lanes[i];
      request.session->StageInput(request.tokens, tokens + row.first,
                                  controls[i]);
      if (!request.targets.empty())
        std::ranges::copy(request.targets, targets + row.output);
    }
    return true;
  }

  template<class Session>
  bool ResolvePending(std::span<const LaneRequest<Session>> requests,
                      const BlockProgram& program, auto&& bind) const {
    for (std::size_t i = 0; i < lanes.size(); ++i) {
      auto& state = *lanes[i].state;
      auto slots = bind(*requests[i].session);
      if (!state.ResolvePending(program, slots))
        return false;
    }
    return true;
  }

private:
  static bool Reject(std::string* error, const char* message) {
    if (error)
      *error = message;
    return false;
  }
};

inline std::size_t PassRows(std::size_t start, std::size_t remaining,
                            std::size_t capacity, std::size_t chunk,
                            std::size_t alignment, std::size_t checkpoint,
                            std::size_t capture_limit,
                            std::size_t output_limit = SIZE_MAX) {
  auto n = remaining <= capacity ? remaining : std::min(remaining, chunk);
  n = std::min(n, output_limit);
  const auto end = start + n;
  const auto tail = end % alignment;
  if (n < remaining && n > tail)
    n -= tail;
  if (checkpoint > start && checkpoint - start < n && start + n > capture_limit)
    n = checkpoint - start;
  return n;
}

// Keep the submission's marks inline. A later binding of the row workspace
// cannot change which sessions or epochs this receipt can publish.
template<std::size_t Capacity>
class PassReceipt {
public:
  struct Prefix {
    DecoderFrontier* state;
    std::size_t keep;
  };
  struct Accepted {
    const LaneRows* rows;
    std::uint32_t keep;
  };

  PassReceipt(const PassReceipt&) = delete;
  PassReceipt(PassReceipt&& other) noexcept
      : marks_(other.marks_), count_(std::exchange(other.count_, 0)) {}
  bool Resolve() && {
    const auto marks = std::span(marks_).first(std::exchange(count_, 0));
    if (marks.empty() || !std::ranges::all_of(marks, &LaneRows::armed))
      return false;
    for (const auto& lane : marks) {
      if (lane.counter.address)
        *lane.counter.address = lane.counter.value;
      lane.state->position_ = lane.start + lane.count;
    }
    return true;
  }

  bool empty() const {
    return std::ranges::none_of(std::span(marks_).first(count_),
                                &LaneRows::state);
  }

  // A zero prefix aborts that lane. Validate the batch before retaining any
  // slots, and use the original row offsets even if some lanes are dropped.
  bool ResolvePrefixes(std::span<const Prefix> decisions, auto&& retain) {
    if (decisions.empty() || decisions.size() > count_)
      return false;
    std::array<Accepted, Capacity> accepted;
    std::array<LaneRows*, Capacity> consumed;
    auto marks = std::span(marks_).first(count_);
    for (std::size_t i = 0; i < decisions.size(); ++i) {
      const auto [state, keep] = decisions[i];
      const auto mark = std::ranges::find(marks, state, &LaneRows::state);
      const auto used = std::span(consumed).first(i);
      if (!state || mark == marks.end() || !mark->armed() ||
          mark->counter.address || keep > mark->count ||
          std::ranges::find(used, &*mark) != used.end())
        return false;
      consumed[i] = &*mark;
      accepted[i] = {&*mark, static_cast<std::uint32_t>(keep)};
    }
    const auto chosen = std::span(accepted).first(decisions.size());
    const auto consume = [&] {
      for (auto* mark : std::span(consumed).first(decisions.size()))
        mark->state = nullptr;
    };
    try {
      if (retain(chosen)) {
        for (const auto& [rows, keep] : chosen)
          rows->state->position_ = rows->start + keep;
        consume();
        return true;
      }
    } catch (...) {
      consume();
      throw;
    }
    consume();
    return false;
  }

  static std::optional<PassReceipt> Submit(const PassFrame& frame,
                                           auto&& execute) {
    if (frame.lanes.empty() || frame.lanes.size() > Capacity ||
        !std::ranges::all_of(frame.lanes, &LaneRows::armed))
      return {};
    PassReceipt receipt(frame.lanes);
    if (!execute())
      return {};
    return receipt;
  }

  // Record encloses one existing synchronization/capture window. Eager
  // segments share that window and their live operands. A replayable prefix
  // must finish recording before the host waits on the input ticket.
  static std::optional<PassReceipt> Submit(const PassFrame& frame,
                                           unsigned visits, int input_visit,
                                           bool capture, auto&& live,
                                           auto&& join, auto&& record,
                                           auto&& execute) {
    const auto cut =
        input_visit < 0 ? visits : static_cast<unsigned>(input_visit);
    if (cut > visits)
      return {};
    const auto await = [&] { return live() && join() && live(); };
    return Submit(frame, [&] {
      if (cut == visits)
        return record(false, [&] { return execute(0, visits, visits); });
      if (capture)
        return (!cut || record(true, [&] { return execute(0, cut, cut); })) &&
               await() &&
               record(false, [&] { return execute(cut, visits, visits); });
      return record(false, [&] {
        return (!cut || execute(0, cut, visits)) && await() &&
               execute(cut, visits, visits);
      });
    });
  }

private:
  explicit PassReceipt(std::span<const LaneRows> lanes) : count_(lanes.size()) {
    std::ranges::copy(lanes, marks_.begin());
  }
  std::array<LaneRows, Capacity> marks_{};
  std::size_t count_;
};
}  // namespace gufo::core::plan
