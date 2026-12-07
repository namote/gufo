#pragma once

#include <utility>

#include "src/core/text/launch_plan.hpp"
#include "src/core/text/state_plan.hpp"

namespace gufo::core::plan {

// Boundaries are legal places to stop one pass and resume the next. A pass
// with overlapping visits (a message prepared on a side lane) stays whole.
struct BlockList {
  LaunchList graph;
  std::vector<std::size_t> boundaries;
  int input_visit = -1;  // First consumer of an asynchronous input, if present.
};

// Reading and writing a snapshot use the same region layout. Payload order
// can differ from launch order (e.g. all recurrent states before KV rows).
struct SlotCodec {
  unsigned order{};
  Kernel regions{};
  // One submission for all visits sharing this state family. Batched
  // recurrent restores must see all layers in a single device dispatch.
  StateOp retain{}, begin_write{}, abort{};
};

struct BlockBinding {
  BlockBinding(Kernel launch, Kernel declare_state = nullptr)
      : launch(launch), declare_state(declare_state) {}
  Kernel launch, declare_state;
  SlotCodec state;
};
using BlockTable = std::map<std::string_view, BlockBinding>;

// Resident kernel services are fixed with the program. Per-call operands
// can be rebound to another lane or scratch view without rebinding code.
struct BlockInvocation {
  void* backend;
  void* operands;
};
template<class Backend, auto Method,
         class Frame = typename decltype(MethodOwner(Method))::type>
constexpr Kernel ResidentKernel = [](void* call, const BoundLaunch& op) {
  const auto& bound = *static_cast<BlockInvocation*>(call);
  auto& backend = *static_cast<Backend*>(bound.backend);
  auto& frame = *static_cast<Frame*>(bound.operands);
  if constexpr (requires { (frame.*Method)(backend, op); })
    return (frame.*Method)(backend, op);
  else
    return (frame.*Method)(backend);
};

class BlockProgram {
public:
  BlockProgram() = default;
  BlockProgram(BlockList list, const BlockTable& blocks,
               void* backend = nullptr)
      : backend_(backend),
        input_visit_(list.input_visit),
        offsets_(std::move(list.boundaries)) {
    const auto& ops = list.graph.launches;
    if (offsets_.empty())
      offsets_.push_back(0);
    if (offsets_.front() != 0 || offsets_.back() > ops.size() ||
        !std::ranges::is_sorted(offsets_))
      throw std::invalid_argument("invalid block program boundaries");
    if (input_visit_ >= 0 &&
        static_cast<std::size_t>(input_visit_) >= offsets_.size())
      throw std::invalid_argument("input join outside the block program");
    offsets_.push_back(ops.size());
    KernelTable kernels;
    for (const auto& [name, block] : blocks)
      kernels.emplace(name, block.launch);
    for (std::size_t i = 0; i < ops.size(); ++i) {
      const auto block = blocks.find(ops[i].kernel);
      if (block == blocks.end())
        continue;
      if (block->second.declare_state)
        slots_.emplace_back(i, block->second.declare_state);
      const auto state = block->second.state;
      if (state.regions || state.retain || state.begin_write || state.abort)
        state_.push_back({i, state});
    }
    std::stable_sort(state_.begin(), state_.end(),
                     [](const auto& a, const auto& b) {
                       return a.second.order < b.second.order;
                     });
    for (const auto& [_, codec] : state_) {
      state_plan_.BeginWrite(codec.begin_write);
      state_plan_.Retain(codec.retain);
      state_plan_.Abort(codec.abort);
    }
    if (offsets_.size() > 2) {
      auto launches = std::span(ops);
      for (std::size_t i = 1; i < offsets_.size(); ++i)
        ValidateLanes(
            launches.subspan(offsets_[i - 1], offsets_[i] - offsets_[i - 1]));
    }
    ops_ = BuildPlan(std::move(list.graph), kernels);
  }

  unsigned visits() const {
    return offsets_.empty() ? 0 : static_cast<unsigned>(offsets_.size() - 1);
  }
  int input_visit() const { return input_visit_; }
  BlockInvocation BindOperands(void* operands) const {
    return {backend_, operands};
  }
  bool PlaceState(void* bindings) const {
    for (const auto& [i, place] : slots_)
      if (!place(bindings, ops_[i]))
        return false;
    return true;
  }
  bool VisitRegions(void* frame) const {
    for (const auto& [i, state] : state_)
      if (state.regions && !state.regions(frame, ops_[i]))
        return false;
    return true;
  }
  const StatePlanBuilder& state_plan() const { return state_plan_; }
  std::span<const BoundLaunch> Segment(unsigned first, unsigned end) const {
    if (first > end || end >= offsets_.size())
      throw std::out_of_range("block visit range");
    const auto begin = offsets_[first];
    return std::span(ops_).subspan(begin, offsets_[end] - begin);
  }
  std::span<const BoundLaunch> launches() const { return ops_; }

private:
  void* backend_{};
  int input_visit_ = -1;
  StatePlanBuilder state_plan_;
  std::vector<std::pair<std::size_t, SlotCodec>> state_;
  std::vector<BoundLaunch> ops_;
  std::vector<std::size_t> offsets_;
  std::vector<std::pair<std::size_t, Kernel>> slots_;
};

// Logical target frontier shared by sequential and packed invocations.
// Slot contents may already be changing while the published position still
// names the last completed pass.
struct DecoderFrontier {
  std::uint32_t position_{}, spec_base_{}, spec_tokens_{};
  std::uint64_t mutation_epoch_{};
  bool segmented_speculation_{};

  void BeginTarget(std::uint32_t pending, bool segmented = false) {
    ++mutation_epoch_;
    SetTargetWindow(pending, segmented);
  }
  void SetTargetWindow(std::uint32_t pending, bool segmented) {
    spec_base_ = position_;
    spec_tokens_ = pending;
    segmented_speculation_ = segmented;
  }
  void RestorePosition(std::uint32_t position) {
    ++mutation_epoch_;
    position_ = spec_base_ = position;
    spec_tokens_ = 0;
    segmented_speculation_ = false;
  }

  // Keep a pending pass before lending its records to a new writer. The
  // codec performs the retain on the submitting queue, with no host wait.
  bool ResolvePending(const BlockProgram& program, auto& slots) {
    if (!slots.Prepare())
      return false;
    if (!std::exchange(spec_tokens_, 0U))
      return true;
    try {
      if (program.state_plan().Keep(&slots))
        return true;
    } catch (...) {
      slots.Invalidate();
      throw;
    }
    slots.Invalidate();
    return false;
  }

  // Prepare may trim a chained update before protecting borrowed rows.
  // From the first protected write onward a failure invalidates all state.
  bool CommitPrefix(const BlockProgram& program, std::uint32_t keep,
                    auto& slots) {
    const auto rows = spec_tokens_;
    if (!keep || keep > rows)
      return slots.InvalidPrefix();
    if (!slots.Prepare())
      return false;
    const auto position = spec_base_ + keep;
    try {
      if (keep < rows)
        slots.Protect(position);
      spec_tokens_ = 0;
      if (program.state_plan().Keep(&slots) && slots.Finish()) {
        if (keep < rows)
          position_ = position;
        return true;
      }
    } catch (...) {
      slots.Invalidate();
      throw;
    }
    slots.Invalidate();
    return false;
  }
};

}  // namespace gufo::core::plan
