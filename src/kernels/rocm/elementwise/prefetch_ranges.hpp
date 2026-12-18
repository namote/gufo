#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::hip::elementwise {

/// Byte ranges a pass reads soon (weights): LaunchPrefetchRanges reads them
/// so that their later reads hit the last-level cache (MALL).
struct PrefetchRanges {
  static constexpr int kMax = 4;
  const void* p[kMax]{};
  std::size_t bytes[kMax]{};  ///< multiples of 16
  int n{0};
};
/// Reads every range of `ranges` with `blocks` blocks of 256 threads; the
/// values are discarded. Only the cache state changes.
void LaunchPrefetchRanges(const PrefetchRanges& ranges, std::uint32_t blocks,
                          hipStream_t stream);
/// Loads the prefetch kernel's code object, so no pass pays it later.
hipError_t PreparePrefetchRanges();

}  // namespace gufo::hip::elementwise
