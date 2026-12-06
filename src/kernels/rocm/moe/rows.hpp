#pragma once
#include <cstddef>

namespace gufo::hip::moe {
// A pair produces one output row-vector. Unsorted IDs are [token,slot].
// Sorted pairs are partitioned by offsets[e:e+1]. In both cases source and
// destination index their respective row-vectors; missing source gathers
// destination/input_divisor. ldx and ldy count scalar elements, including
// padding between packed Q8_1 input rows. Zero stride selects tight rows.
struct Rows {
  unsigned pairs, experts = 1, used = 1, ids_stride = 1, input_divisor = 1;
  std::size_t ldx = 0, ldy = 0;
  const int *ids{}, *source{}, *destination{}, *offsets{};
  const float* scale{};
  bool zero_invalid{};
  unsigned entries{};      // sorted indices, including padding; zero uses pairs
  unsigned source_rows{};  // physical input rows; zero uses ceil(pairs/divisor)
};

// Compact group descriptors cover only nonempty expert buckets.
struct ActiveGroups {
  const int *sorted{}, *expert{}, *first{}, *size{}, *count{};
};
}  // namespace gufo::hip::moe
