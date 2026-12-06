#ifndef GUFO_KERNELS_ROCM_KV_KVARN_SHAPE_HPP_
#define GUFO_KERNELS_ROCM_KV_KVARN_SHAPE_HPP_

#include <cstdint>

namespace gufo::hip {

/// Each lane rotates eight consecutive channels of the stored head.
inline constexpr unsigned kKvarnChannelsPerLane = 8;
inline constexpr unsigned kKvarnHeadDim = 32 * kKvarnChannelsPerLane;
[[nodiscard]] constexpr bool KvarnSupportsHeadDim(std::uint32_t width) {
  return width == kKvarnHeadDim;
}

}  // namespace gufo::hip
#endif
