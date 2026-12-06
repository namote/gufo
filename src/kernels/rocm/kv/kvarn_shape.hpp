#pragma once

#include <cstdint>
#include <stdexcept>

namespace gufo::hip {

/// A wave rotates one head. The largest supported lane vector is a 16-byte
/// FP16 cache load. The Walsh-Hadamard stages require a power-of-two width.
constexpr unsigned KvarnTileWidth(unsigned channels_per_lane) {
  return 32 * channels_per_lane;
}
constexpr bool KvarnSupportsHeadDim(std::uint32_t width) {
  return width >= KvarnTileWidth(1) && width <= KvarnTileWidth(8) &&
         (width & (width - 1)) == 0;
}

template<unsigned Channels = 1, class F>
decltype(auto) VisitKvarnWidth(unsigned width, F&& visit) {
  if (width == KvarnTileWidth(Channels))
    return visit.template operator()<KvarnTileWidth(Channels)>();
  if constexpr (Channels < 8)
    return VisitKvarnWidth<2 * Channels>(width, visit);
  else
    throw std::invalid_argument("unsupported KVarN wave tile width");
}

}  // namespace gufo::hip
