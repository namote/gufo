#pragma once

#include <unordered_map>
#include <unordered_set>

#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/core/hip/detail/hip_graph_decode_executor.hpp"
#include "src/core/hip/side_lane.hpp"
#include "src/core/hip/snapshot_allocator.hpp"
#include "src/core/text/block_program.hpp"

namespace gufo::hip {

// Captured commands keep addresses in one session's state and scratch.
struct SessionGraphs {
  std::unordered_map<std::uint64_t, CapturedGraph> captured;
  std::unordered_set<std::uint64_t> warmed;

  void Reset() {
    captured.clear();
    warmed.clear();
  }
  void RetainCapturedShapes() {
    std::erase_if(warmed, [&](auto key) { return !captured.contains(key); });
  }
};

// The primary queue and the two independent overlap lanes belong to one
// execution domain. Immutable programs can be shared by several domains.
// A prefill ordered on an external stream supplies it at submission.
class DecoderExecutor {
public:
  DecoderExecutor() = default;
  DecoderExecutor(const DecoderExecutor&) = delete;
  DecoderExecutor& operator=(const DecoderExecutor&) = delete;
  ~DecoderExecutor() { Close(); }

  // Bound at load. A segment changes the row bindings, while a packed
  // prefill may defer the residual across visits and needs its own program.
  struct Programs {
    core::plan::BlockProgram sequence, packed_decode, packed_prefill;
  };
  void Bind(Programs programs) {
    programs_ = std::make_unique<const Programs>(std::move(programs));
  }
  const Programs& programs() const { return *programs_; }

  hipStream_t stream{};
  SideLane projection, prefetch;

  hipError_t Open(unsigned flags, bool overlap) {
    if (stream)
      return hipErrorInvalidResourceHandle;
    auto status = hipStreamCreateWithFlags(&stream, flags);
    if (status == hipSuccess && overlap)
      status = projection.Open(flags);
    if (status == hipSuccess && overlap)
      status = prefetch.Open(flags);
    if (status != hipSuccess)
      Close();
    return status;
  }
  // Open, Close and Swap require exclusive use of the execution domain.
  hipError_t Close() noexcept {
    programs_.reset();
    snapshot_memory_.reset();
    transfers_.reset();
    projection.Reset();
    prefetch.Reset();
    return stream ? hipStreamDestroy(std::exchange(stream, nullptr))
                  : hipSuccess;
  }
  void Drain() const noexcept {
    for (auto lane : {stream, projection.stream(), prefetch.stream()})
      if (lane)
        (void)hipStreamSynchronize(lane);
  }
  void Swap(DecoderExecutor& other) noexcept {
    programs_.swap(other.programs_);
    std::swap(stream, other.stream);
    projection.Swap(other.projection);
    prefetch.Swap(other.prefetch);
    transfers_.swap(other.transfers_);
    snapshot_memory_.swap(other.snapshot_memory_);
  }

  std::unique_ptr<SnapshotTransfer> SnapshotCopy() const {
    std::shared_ptr<SnapshotStreams> transfers;
    {
      std::lock_guard lock(snapshot_mutex_);
      transfers = SnapshotStreamsLocked();
    }
    return transfers->Acquire();
  }
  std::shared_ptr<SnapshotAllocator> SnapshotMemory(auto&& headroom,
                                                    std::size_t spares) const {
    std::lock_guard lock(snapshot_mutex_);
    if (!snapshot_memory_)
      snapshot_memory_ = std::make_shared<SnapshotAllocator>(
          headroom(), spares, SnapshotStreamsLocked());
    return snapshot_memory_;
  }

  bool RunOn(hipStream_t queue, const SideLane& side,
             std::span<const core::plan::BoundLaunch> plan, void* frame,
             auto&& check, std::uint64_t* forks = nullptr) const {
    if (!side.stream())
      return core::plan::ExecutePlan(plan, frame);
    return core::plan::ExecutePlan(
        plan, frame,
        [&] {
          if (!check(side.Fork(queue), "side branch fork"))
            return false;
          if (forks)
            ++*forks;
          return true;
        },
        [&] { return check(side.Join(queue), "side branch join"); });
  }
  bool Run(std::span<const core::plan::BoundLaunch> plan, void* frame) const {
    return RunOn(stream, projection, plan, frame,
                 [](hipError_t status, const char* what) {
                   if (status != hipSuccess)
                     throw std::runtime_error(std::string(what) + ": " +
                                              hipGetErrorString(status));
                   return true;
                 });
  }

  // Host inputs and state advance once per request. Each recording gets
  // fresh operand bindings; replay does not repeat the host preparation.
  bool RunSequence(auto& pass) const {
    if (!pass.Prepare())
      return false;
    const auto submit = [&](unsigned first, unsigned end, bool prefix) {
      const auto ops = programs().sequence.Segment(first, end);
      return pass.Record(prefix, [&] {
        auto frame = pass.Bind(end, prefix);
        return Run(ops, &frame);
      });
    };
    return (!pass.split || submit(0, pass.split, true)) && pass.AwaitInputs() &&
           submit(pass.split, pass.visits, false) && pass.Complete();
  }

  // Each segment borrows a different view of the row workspace. Drain its
  // pending reads before returning that workspace to the next submission.
  bool RunPacked(auto& live, const auto& base, auto&& work,
                 auto&& check) const {
    bool ok;
    try {
      ok = work();
    } catch (...) {
      (void)hipStreamSynchronize(stream);
      live = base;
      throw;
    }
    const auto status = hipStreamSynchronize(stream);
    live = base;
    return ok && check(status);
  }

  template<typename CaptureFn>
  bool TryCapture(detail::GraphSlot& slot, detail::HipGraphCaptureKey key,
                  CaptureFn&& capture_fn) const {
    if (slot.graph_ && !slot.IsCapturedFor(key)) {
      detail::EmitGraphDispatch("miss_identity_mismatch",
                                key.execution_identity, key.workload_identity,
                                slot.capture_key_->execution_identity,
                                slot.capture_key_->workload_identity);
      return false;
    }
    if (!slot.is_enabled_ || slot.capture_attempted_) {
      detail::EmitGraphDispatch(
          slot.is_enabled_ ? "miss_already_attempted" : "disabled",
          key.execution_identity, key.workload_identity);
      return false;
    }
    slot.capture_attempted_ = true;

    const auto check = [&](hipError_t status, CapturedGraph::Stage stage) {
      if (status == hipSuccess)
        return true;
      slot.is_enabled_ = false;
      const char* reason =
          stage == CapturedGraph::Stage::Begin ? "miss_begin_failed"
          : stage == CapturedGraph::Stage::End ? "miss_end_failed"
                                               : "miss_instantiate_failed";
      detail::EmitGraphDispatch(reason, key.execution_identity,
                                key.workload_identity);
      return false;
    };
    try {
      if (!slot.graph_.Record(
              stream,
              [&] {
                capture_fn();
                return true;
              },
              check))
        return false;
    } catch (...) {
      slot.Reset();
      throw;
    }
    slot.capture_key_ = key;
    detail::EmitGraphDispatch("miss_captured", key.execution_identity,
                              key.workload_identity);
    return true;
  }

  bool Replay(const detail::GraphSlot& slot,
              detail::HipGraphCaptureKey key) const {
    if (!slot.graph_ || !slot.capture_key_.has_value()) {
      detail::EmitGraphDispatch("launch_without_capture",
                                key.execution_identity, key.workload_identity);
      return false;
    }
    if (*slot.capture_key_ != key) {
      detail::EmitGraphDispatch("launch_identity_mismatch",
                                key.execution_identity, key.workload_identity,
                                slot.capture_key_->execution_identity,
                                slot.capture_key_->workload_identity);
      return false;
    }
    const hipError_t err = slot.graph_.Launch(stream);
    detail::EmitGraphDispatch(err == hipSuccess ? "hit" : "launch_failed",
                              key.execution_identity, key.workload_identity);
    return err == hipSuccess;
  }

  // A warmed shape can record while a previously enqueued execution runs.
  // Exactly one execution reaches the stream. Drop incomplete captures and
  // recover per-pass counters only when executing/recording the body failed.
  bool Run(SessionGraphs& graphs, std::uint64_t key, bool capture,
           bool enqueue_before_capture, bool synchronize, auto&& body,
           auto&& recover, auto&& check) const {
    if (!capture || !graphs.warmed.contains(key)) {
      if (!body()) {
        recover();
        return false;
      }
      graphs.warmed.insert(key);
    } else {
      auto it = graphs.captured.find(key);
      bool enqueued = false;
      if (it == graphs.captured.end()) {
        if (enqueue_before_capture) {
          if (!body()) {
            recover();
            return false;
          }
          enqueued = true;
        }
        CapturedGraph recorded;
        bool ended = false;
        const auto status = [&](hipError_t err, CapturedGraph::Stage stage) {
          ended = stage == CapturedGraph::Stage::End;
          return check(err, stage == CapturedGraph::Stage::Begin
                                ? "graph capture"
                            : ended ? "graph capture end"
                                    : "graph instantiate");
        };
        if (!recorded.Record(stream, body, status)) {
          if (ended)
            recover();
          return false;
        }
        it = graphs.captured.try_emplace(key, std::move(recorded)).first;
      }
      if (!enqueued && !check(it->second.Launch(stream), "graph launch"))
        return false;
    }
    return !synchronize || check(hipStreamSynchronize(stream), "forward");
  }

private:
  std::unique_ptr<const Programs> programs_;
  std::shared_ptr<SnapshotStreams> SnapshotStreamsLocked() const {
    if (!transfers_)
      transfers_ = std::make_shared<SnapshotStreams>();
    return transfers_;
  }
  mutable std::mutex snapshot_mutex_;
  mutable std::shared_ptr<SnapshotStreams> transfers_;
  mutable std::shared_ptr<SnapshotAllocator> snapshot_memory_;
};

}  // namespace gufo::hip
