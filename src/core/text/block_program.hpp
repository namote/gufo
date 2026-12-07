#pragma once

#include "src/core/text/launch_plan.hpp"

namespace gufo::core::plan {

// Boundaries are legal places to stop one pass and resume the next. A pass
// with overlapping visits (a message prepared on a side lane) stays whole.
struct BlockList {
  LaunchList graph;
  std::vector<std::size_t> boundaries;
};

struct BlockBinding {
  BlockBinding(Kernel launch, Kernel declare_state = nullptr)
      : launch(launch), declare_state(declare_state) {}
  Kernel launch, declare_state;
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
      if (block != blocks.end() && block->second.declare_state)
        slots_.emplace_back(i, block->second.declare_state);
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
  std::span<const BoundLaunch> Segment(unsigned first, unsigned end) const {
    if (first > end || end >= offsets_.size())
      throw std::out_of_range("block visit range");
    const auto begin = offsets_[first];
    return std::span(ops_).subspan(begin, offsets_[end] - begin);
  }
  std::span<const BoundLaunch> launches() const { return ops_; }

private:
  std::vector<BoundLaunch> ops_;
  std::vector<std::size_t> offsets_;
  std::vector<std::pair<std::size_t, Kernel>> slots_;
};

}  // namespace gufo::core::plan
