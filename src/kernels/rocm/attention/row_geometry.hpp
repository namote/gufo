#pragma once

#include <algorithm>
#include <cstddef>

namespace gufo::hip::attention {

// Exclusive upper bound of an absolute-position causal row. A zero window
// admits the whole prefix, including the current token.
#if defined(__HIPCC__)
__host__ __device__
#endif
    constexpr unsigned WindowBegin(unsigned end, unsigned window) {
  return window && end > window ? end - window : 0;
}

#if defined(__HIPCC__)
__host__ __device__
#endif
    constexpr unsigned KvHead(unsigned query_head, unsigned heads_per_kv) {
  return query_head / heads_per_kv;
}

// An appended block shares its split workspace across serial invocations.
// Tile size and partition budget are selected when the kernel is bound.
struct AppendedAttentionShape {
  unsigned rows, heads, width, keys_per_partition, min_partitions, partitions;

  constexpr unsigned Splits(unsigned position, unsigned first,
                            unsigned window) const {
    const auto begin = std::max(first, WindowBegin(position, window));
    const std::size_t keys =
        std::size_t{position - std::min(position, begin)} + rows;
    const auto needed =
        keys / keys_per_partition + (keys % keys_per_partition != 0);
    return static_cast<unsigned>(std::clamp(needed, std::size_t{min_partitions},
                                            std::size_t{partitions}));
  }

  constexpr std::size_t ScratchFloats() const {
    return std::size_t{rows} * heads * partitions * (width + 2);
  }
};

}  // namespace gufo::hip::attention
