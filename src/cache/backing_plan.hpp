#pragma once

#include <cstddef>
#include <vector>

namespace gufo::cache {
struct ContinuationBackingClass {
  std::size_t block_bytes{}, blocks{}, metadata_bytes{};
};

inline std::vector<ContinuationBackingClass> BackingPlan(std::size_t ram) {
  // Shared pages can serve rows and private frontiers without stranding one
  // component's reservation while another component is under pressure.
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header)
    return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (!blocks)
    return {};
  return {{page, blocks, header + blocks * per_block}};
}
}  // namespace gufo::cache
