#pragma once
#include "src/kernels/rocm/kv/quantize.hpp"
namespace gufo::hip::kv {
template<int Channels, bool RoundInput = false, class Input, class Output>
__device__ __forceinline__ void RotateLane(const Input* src, Output* dst,
                                           unsigned lane) {
  float values[Channels];
#pragma unroll
  for (unsigned i = 0; i < Channels; ++i)
    if constexpr (RoundInput)
      values[i] = static_cast<float>(static_cast<_Float16>(src[i]));
    else
      values[i] = static_cast<float>(src[i]);
  kvarn_detail::Fwht(values, lane);
  const float scale = rsqrtf(float(KvarnTileWidth(Channels)));
#pragma unroll
  for (unsigned i = 0; i < Channels; ++i)
    dst[i] = static_cast<Output>(values[i] * scale);
}

template<class Input, class Output>
struct RowPointers {
  const Input* src;
  Output* dst;
};

template<unsigned Width, bool RoundInput, class Map>
__global__ __launch_bounds__(256) void RotateMappedRows(Map map,
                                                        unsigned heads) {
  constexpr unsigned channels = Width / 32;
  const unsigned wave = threadIdx.x / 32, head = blockIdx.y * 4 + wave / 2;
  if (head >= heads)
    return;
  const auto row = map(blockIdx.x, head, (wave & 1) == 0);
  const unsigned lane = threadIdx.x % 32;
  RotateLane<channels, RoundInput>(row.src + lane * channels,
                                   row.dst + lane * channels, lane);
}
template<unsigned Width, bool RoundInput = false, class Map>
void RotateKvRows(unsigned tokens, unsigned heads, Map map,
                  hipStream_t stream) {
  if (!tokens || !heads)
    return;
  RotateMappedRows<Width, RoundInput>
      <<<dim3(tokens, (heads + 3) / 4), 64 * (heads < 4 ? heads : 4), 0,
         stream>>>(map, heads);
}
template<unsigned Width>
__global__ __launch_bounds__(256) void RotateDenseRows(float* x,
                                                       unsigned rows) {
  unsigned row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows)
    return;
  float* p = x + std::size_t{row} * Width + lane * (Width / 32);
  RotateLane<Width / 32>(p, p, lane);
}
}  // namespace gufo::hip::kv
