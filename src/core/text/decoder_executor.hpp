#pragma once

#include <map>

#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/core/hip/detail/hip_graph_decode_executor.hpp"
#include "src/core/hip/side_lane.hpp"
#include "src/core/hip/snapshot_allocator.hpp"
#include "src/core/text/decoder_submission.hpp"

namespace gufo::hip {

// Captured commands keep addresses in one session's state and scratch.
struct SessionGraphs {
  struct Slot {
    CapturedGraph graph;
    std::uint64_t key{};
    bool warmed{};
  };

  Slot& Bind(unsigned variant, unsigned extent, std::uint64_t key) {
    if (variants.size() <= variant)
      variants.resize(variant + 1);
    auto& slots = variants[variant];
    if (slots.size() <= extent)
      slots.resize(extent + 1);
    auto& slot = slots[extent];
    slot.key = key;
    return slot;
  }
  std::size_t Count(auto matches) const {
    std::size_t n = 0;
    for (const auto& slots : variants)
      for (const auto& slot : slots)
        n += slot.graph && matches(slot.key);
    return n;
  }
  void Discard(auto matches) {
    for (auto& slots : variants)
      for (auto& slot : slots)
        if (slot.graph && matches(slot.key))
          slot.graph.Reset();
  }
  void Reset() { variants.clear(); }
  void RetainCapturedShapes() {
    for (auto& slots : variants)
      for (auto& slot : slots)
        slot.warmed = static_cast<bool>(slot.graph);
  }

private:
  // Only graph-eligible shapes grow storage, on their first eager warm-up.
  std::vector<std::vector<Slot>> variants;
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
    DropCachedGraphs();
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
    graphs_.swap(other.graphs_);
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

  template<std::size_t Capacity>
  auto Submit(const core::plan::BlockProgram& program,
              core::plan::PassFrame& frame, void* operands, bool capture,
              auto&& live, auto&& join, auto&& record) const {
    auto call = program.BindOperands(operands);
    return core::plan::PassReceipt<Capacity>::Submit(
        frame, program.visits(), program.input_visit(), capture, live, join,
        record, [&](unsigned first, unsigned end, unsigned window_end) {
          frame.visit_end = window_end;
          return Run(program.Segment(first, end), &call);
        });
  }

  // Each segment borrows a different view of the row workspace. Drain its
  // pending reads before returning that workspace to the next submission.
  bool RunPacked(auto& live, const auto& base, auto&& work, auto&& check,
                 hipError_t* drain_status = nullptr) const {
    const auto drain = [&] {
      const auto status = hipStreamSynchronize(stream);
      live = base;
      if (drain_status)
        *drain_status = status;
      return status;
    };
    bool ok;
    try {
      ok = work();
    } catch (...) {
      drain();
      throw;
    }
    const auto status = drain();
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

  // For passes whose device tables are rebound before replay. A failed
  // capture is remembered for this layout so subsequent submissions go eager.
  bool RunCachedGraph(detail::HipGraphCaptureKey key, auto&& capture,
                      auto&& eager) {
    auto [it, inserted] = graphs_.try_emplace(key);
    auto& slot = it->second;
    if (inserted)
      capture(slot);
    if (slot.IsCaptured())
      return Replay(slot, key);
    eager();
    return true;
  }

  void DropCachedGraphs() { graphs_.clear(); }
  void DropCachedGraph(detail::HipGraphCaptureKey key) { graphs_.erase(key); }

  // A warmed shape can record while a previously enqueued execution runs.
  // Exactly one execution reaches the stream. Drop incomplete captures and
  // recover per-pass counters only when executing/recording the body failed.
  bool Run(SessionGraphs::Slot* slot, bool enqueue_before_capture,
           bool synchronize, auto&& body, auto&& recover, auto&& check) const {
    if (!slot || !slot->warmed) {
      if (!body()) {
        recover();
        return false;
      }
      if (slot)
        slot->warmed = true;
    } else {
      bool enqueued = false;
      if (!slot->graph) {
        if (enqueue_before_capture) {
          if (!body()) {
            recover();
            return false;
          }
          enqueued = true;
        }
        bool ended = false;
        const auto status = [&](hipError_t err, CapturedGraph::Stage stage) {
          ended = stage == CapturedGraph::Stage::End;
          return check(err, stage == CapturedGraph::Stage::Begin
                                ? "graph capture"
                            : ended ? "graph capture end"
                                    : "graph instantiate");
        };
        if (!slot->graph.Record(stream, body, status)) {
          if (ended)
            recover();
          return false;
        }
      }
      if (!enqueued && !check(slot->graph.Launch(stream), "graph launch"))
        return false;
    }
    return !synchronize || check(hipStreamSynchronize(stream), "forward");
  }

private:
  std::map<detail::HipGraphCaptureKey, detail::GraphSlot> graphs_;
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
