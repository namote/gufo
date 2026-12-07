#pragma once

#include "src/core/text/launch_plan.hpp"

namespace gufo::core::plan {

// Boundaries are legal places to stop one pass and resume the next. A pass
// with overlapping visits (a message prepared on a side lane) stays whole.
struct BlockList {
  LaunchList graph;
  std::vector<std::size_t> boundaries;
};

// Reading and writing a snapshot use the same region layout. Payload order
// can differ from launch order (e.g. all recurrent states before KV rows).
struct StateOperations {
  unsigned order{};
  Kernel regions{};
  // One submission for all visits sharing this state family. Batched
  // recurrent restores must see all layers in a single device dispatch.
  bool (*commit)(void*){};
};

struct BlockBinding {
  BlockBinding(Kernel launch, Kernel declare_state = nullptr)
      : launch(launch), declare_state(declare_state) {}
  Kernel launch, declare_state;
  StateOperations state;
};
using BlockTable = std::map<std::string_view, BlockBinding>;

class BlockProgram {
public:
  BlockProgram() = default;
  BlockProgram(BlockList list, const BlockTable& blocks)
      : offsets_(std::move(list.boundaries)) {
    const auto& ops = list.graph.launches;
    if (offsets_.empty())
      offsets_.push_back(0);
    if (offsets_.front() != 0 || offsets_.back() > ops.size() ||
        !std::ranges::is_sorted(offsets_))
      throw std::invalid_argument("invalid block program boundaries");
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
      if (state.regions || state.commit)
        state_.push_back({i, state});
    }
    std::stable_sort(state_.begin(), state_.end(),
                     [](const auto& a, const auto& b) {
                       return a.second.order < b.second.order;
                     });
    for (const auto& slot : state_) {
      const auto commit = slot.second.commit;
      if (commit && std::ranges::find(commits_, commit) == commits_.end())
        commits_.push_back(commit);
    }
    if (offsets_.size() > 2) {
      auto launches = std::span(ops);
      for (std::size_t i = 1; i < offsets_.size(); ++i)
        ValidateLanes(
            launches.subspan(offsets_[i - 1], offsets_[i] - offsets_[i - 1]));
    }
    ops_ = BuildPlan(std::move(list.graph), kernels);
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
  bool CommitState(void* frame) const {
    return std::ranges::all_of(commits_,
                               [frame](auto commit) { return commit(frame); });
  }
  std::span<const BoundLaunch> Segment(unsigned first, unsigned end) const {
    if (first > end || end >= offsets_.size())
      throw std::out_of_range("block visit range");
    const auto begin = offsets_[first];
    return std::span(ops_).subspan(begin, offsets_[end] - begin);
  }
  std::span<const BoundLaunch> launches() const { return ops_; }

private:
  std::vector<bool (*)(void*)> commits_;
  std::vector<std::pair<std::size_t, StateOperations>> state_;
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
    spec_base_ = position_;
    spec_tokens_ = pending;
    segmented_speculation_ = segmented;
  }
  void RestorePosition(std::uint32_t position) {
    position_ = spec_base_ = position;
    spec_tokens_ = 0;
    segmented_speculation_ = false;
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
      if (program.CommitState(&slots) && slots.Finish()) {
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
