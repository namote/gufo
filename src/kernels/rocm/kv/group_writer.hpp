#pragma once

#include "src/kernels/rocm/kv/rotation.hpp"

namespace gufo::hip::kv {

struct QuantizeSource {
  const __half* rows;
  std::size_t stride;
  std::uint8_t* record;
  __half* staging;
};

// One block owns one complete K or V record tile. The map supplies the
// physical rows and selects group-end jobs from the session's position.
template<int VBits, KvarnValueOrder Order, int KBits, unsigned Width, class Map>
__global__ __launch_bounds__(512) void QuantizeGroupsKernel(Map map) {
  const bool key = (blockIdx.z & 1) == 0;
  auto source = map(blockIdx.x, blockIdx.y, blockIdx.z / 2, key);
  if (!source.rows)
    return;
  if constexpr (Map::rotate) {
    constexpr unsigned channels = Width / 32;
    const unsigned lane = threadIdx.x % 32;
    for (unsigned t = threadIdx.x / 32; t < kKvarnGroupTokens; t += 512 / 32)
      RotateLane<channels>(source.rows + t * source.stride + lane * channels,
                           source.staging + t * Width + lane * channels, lane);
    __syncthreads();
    source.rows = source.staging;
    source.stride = Width;
  }
  kvarn_detail::KvarnQuantizeTile<VBits, Order, KBits, Width>(
      source.rows, source.stride, source.record, key);
}

template<int VBits, KvarnValueOrder Order, int KBits, class Map>
void QuantizeGroups(unsigned width, dim3 grid, Map map, hipStream_t stream) {
  VisitKvarnWidth(width, [&]<unsigned Width>() {
    QuantizeGroupsKernel<VBits, Order, KBits, Width>
        <<<grid, 512, 0, stream>>>(map);
  });
}
}  // namespace gufo::hip::kv
