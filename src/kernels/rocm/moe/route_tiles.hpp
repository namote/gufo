#pragma once
#include <hip/hip_runtime.h>

#include "src/kernels/rocm/moe/group_types.hpp"

namespace gufo::hip::moe {
// One wave groups at most kWaveTileAssignments slots into up to eight rows
// per expert tile. Only the first wave participates.
__device__ inline void GroupRouteWave(const int* ids, unsigned n,
                                      RouteTile* tiles, unsigned* tile_count,
                                      unsigned tile_rows, unsigned experts) {
  constexpr unsigned kChunks = kWaveTileAssignments / 32;
  const unsigned lane = threadIdx.x;
  // Lane l holds assignments l + 32 c in registers; each pass broadcasts
  // every ID in assignment order (fixed chunk indices, no local array).
  int mine[kChunks];
  unsigned rank[kChunks], total[kChunks];
#pragma unroll
  for (unsigned c = 0; c < kChunks; ++c) {
    const unsigned i = lane + c * 32;
    mine[c] = i < n ? __hip_atomic_load(ids + i, __ATOMIC_RELAXED,
                                        __HIP_MEMORY_SCOPE_AGENT)
                    : -1;
    if (mine[c] >= int(experts))
      mine[c] = -1;
    rank[c] = 0;
    total[c] = 0;
  }
#pragma unroll
  for (unsigned cj = 0; cj < kChunks; ++cj) {
    for (unsigned l = 0; l < 32 && cj * 32 + l < n; ++l) {
      const int e = __shfl(mine[cj], l, 32);
      const unsigned j = cj * 32 + l;
#pragma unroll
      for (unsigned c = 0; c < kChunks; ++c) {
        if (mine[c] == e) {
          ++total[c];
          rank[c] += j < lane + c * 32 ? 1U : 0U;
        }
      }
    }
  }
  // A tile starts at every tile_rows-th assignment of its expert; leaders
  // take consecutive positions in assignment order.
  unsigned base = 0, position[kChunks], count[kChunks], filled[kChunks];
#pragma unroll
  for (unsigned c = 0; c < kChunks; ++c) {
    const bool leader = mine[c] >= 0 && rank[c] % tile_rows == 0;
    const auto ballot = static_cast<std::uint32_t>(__ballot(leader));
    position[c] = leader ? base + __popc(ballot & ((1U << lane) - 1U)) : ~0U;
    count[c] = leader ? min(tile_rows, total[c] - rank[c]) : 0U;
    filled[c] = 0;
    base += __popc(ballot);
  }
  // Each leader takes the next `count` assignments of its expert, itself
  // first, in assignment order.
#pragma unroll
  for (unsigned cj = 0; cj < kChunks; ++cj) {
    for (unsigned l = 0; l < 32 && cj * 32 + l < n; ++l) {
      const int e = __shfl(mine[cj], l, 32);
      const unsigned j = cj * 32 + l;
#pragma unroll
      for (unsigned c = 0; c < kChunks; ++c) {
        if (mine[c] == e && j >= lane + c * 32 && filled[c] < count[c]) {
          tiles[position[c]].slots[filled[c]] = j;
          ++filled[c];
        }
      }
    }
  }
#pragma unroll
  for (unsigned c = 0; c < kChunks; ++c) {
    if (count[c] != 0) {
      RouteTile& tile = tiles[position[c]];
      tile.expert = static_cast<std::uint32_t>(mine[c]);
      tile.count = count[c];
      for (unsigned r = count[c]; r < 8; ++r)
        tile.slots[r] = 0;
    }
  }
  if (lane == 0)
    *tile_count = base;
}
}  // namespace gufo::hip::moe
