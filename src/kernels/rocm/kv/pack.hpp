#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace gufo::hip::kv {
// One block packs 16 consecutive positions of one head. K stays row-major.
// Transpose V through padded LDS so the WMMA consumer can read 16 keys per
// channel.
template<unsigned Width, class Source>
__global__ __launch_bounds__(256) void PackHeadTiles(Source source,
                                                     __half* keys,
                                                     __half* values,
                                                     unsigned length) {
  constexpr unsigned channels = Width / 32;
  static_assert(Width % 32 == 0);
  __shared__ __half tile[16][Width + 8];
  const unsigned head = blockIdx.x, base = blockIdx.y * 16;
  const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  for (unsigned offset = 0; offset < 2; ++offset) {
    const unsigned key = 2 * wave + offset, token = base + key;
    __half chunk[channels]{};
    if (token < length) {
      source.template Read<true>(head, token, lane, chunk);
      __builtin_memcpy(
          keys + (std::size_t{head} * length + token) * Width + channels * lane,
          chunk, sizeof(chunk));
      source.template Read<false>(head, token, lane, chunk);
    }
    __builtin_memcpy(&tile[key][channels * lane], chunk, sizeof(chunk));
  }
  __syncthreads();
  const std::size_t padded = (std::size_t{length} + 15) & ~std::size_t{15};
  for (unsigned i = threadIdx.x; i < 16 * Width / 8; i += blockDim.x) {
    const unsigned dim = i / 2, key = (i % 2) * 8;
    __half chunk[8];
#pragma unroll
    for (unsigned j = 0; j < 8; ++j)
      chunk[j] = tile[key + j][dim];
    __builtin_memcpy(
        values + (std::size_t{head} * padded + base) * Width + dim * 16 + key,
        chunk, sizeof(chunk));
  }
}
}  // namespace gufo::hip::kv
