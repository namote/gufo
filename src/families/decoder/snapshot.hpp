#pragma once

#include <span>
#include <vector>

#include "src/cache/types.hpp"
#include "src/kernels/rocm/kv/kvarn_layout.hpp"

namespace gufo::families::decoder {

// On-disk component IDs follow declaration order. A part names a model's
// encoding; the layer (or repeated visit) names its state within the decoder.
template<class Part>
struct SnapshotSlot {
  cache::ComponentDescriptor descriptor;
  Part part;
  unsigned layer{};
};

template<class Component>
class SnapshotSlots {
public:
  std::span<const Component> Components() const { return components_; }

  std::size_t PrivateBytes() const noexcept {
    std::size_t bytes = 0;
    for (const auto& c : components_)
      if (c.descriptor.kind == cache::ComponentKind::kPrivateState)
        bytes += cache::PrivateStateMaxBytes(c.descriptor);
    return bytes;
  }

protected:
  void AddSlot(auto part, std::size_t row, std::size_t state, unsigned layer,
               cache::Rows chunk, unsigned version, auto... attributes) {
    const auto id = static_cast<std::uint32_t>(components_.size() + 1);
    components_.push_back({{{id},
                            version,
                            row ? cache::ComponentKind::kAppendRows
                                : cache::ComponentKind::kPrivateState,
                            row,
                            row ? chunk : 0,
                            state},
                           part,
                           layer,
                           attributes...});
  }
  // One append row per completed group, then the private FP16 sink
  // and current window of each plane (cache::PrivateStateBytes).
  void AddKvarnSlots(unsigned layer, unsigned heads, unsigned dim, int bits,
                     unsigned window) {
    using Part = decltype(Component::part);
    const auto plane = hip::KvarnRecordPlane(
        1, heads, bits, hip::KvarnValueOrder::kTokenMajor, bits, dim);
    AddSlot(Part::kKvarnRecords, plane.row_bytes, 0, layer, 1, 1);
    const auto width = std::size_t{heads} * dim * sizeof(std::uint16_t);
    for (const auto part : {Part::kKvarnKeyTail, Part::kKvarnValueTail}) {
      AddSlot(part, 0, hip::kKvarnSinkTokens * width, layer, 0, 2);
      auto& d = components_.back().descriptor;
      d.row_bytes = width;
      d.rows_per_chunk = window;
    }
  }
  auto SlotPositions(auto position) const {
    std::vector<cache::ComponentPosition> result;
    result.reserve(components_.size());
    for (const auto& component : components_)
      result.push_back({component.descriptor.id, position(component)});
    return result;
  }
  std::vector<Component> components_;
};
}  // namespace gufo::families::decoder
