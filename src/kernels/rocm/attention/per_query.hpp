#pragma once

#include <hip/hip_runtime.h>

#include "src/kernels/rocm/attention/online.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::attention {

__device__ __forceinline__ float WaveSum(float sum) {
#pragma unroll
  for (int step = 16; step; step >>= 1)
    sum += gufo::hip::XorLane(sum, step);
  return sum;
}

// One wave keeps its query and value numerator in registers. The map
// supplies absolute key bounds, cache addressing and the score epilogue.
template<unsigned Width, class Map>
__global__ void PerQuery(Map map, unsigned rows, unsigned width,
                         unsigned tiles) {
  constexpr unsigned items = Width ? (Width + 31) / 32 : 1;
  const unsigned group = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const unsigned token = Width ? group : group / tiles;
  const unsigned first = Width ? 0 : group % tiles * 32;
  if (token >= rows)
    return;
  const unsigned lane = threadIdx.x % 32;
  auto row = map(token, blockIdx.y, blockIdx.z);
  const auto dimension = [&](unsigned i) {
    if constexpr (requires { row.Dimension(i, lane); })
      return row.Dimension(i, lane);
    else
      return first + 32 * i + lane;
  };
  float q[items], numerator[items]{};
#pragma unroll
  for (unsigned i = 0; i < items; ++i) {
    if constexpr (Width) {
      const unsigned d = dimension(i);
      q[i] = d < Width ? row.Query(d) : 0.F;
    }
  }
  if constexpr (requires { row.Prepare(q); })
    row.Prepare(q);
  float maximum = -INFINITY, denominator = 0.F;
  const int end = row.End();
  for (int pos = row.Begin(); pos < end; ++pos) {
    if constexpr (requires { row.Visible(pos); }) {
      if (!row.Visible(pos))
        continue;
    }
    float dot = 0.F;
    if constexpr (requires { row.Dot(pos, q); }) {
      dot = row.Dot(pos, q);
    } else if constexpr (Width) {
#pragma unroll
      for (unsigned i = 0; i < items; ++i) {
        unsigned d = dimension(i);
        if (d < Width)
          dot = fmaf(q[i], row.Key(pos, d), dot);
      }
    } else {
      for (unsigned d = lane; d < width; d += 32)
        dot = fmaf(row.Query(d), row.Key(pos, d), dot);
    }
    const float score = row.Score(WaveSum(dot), pos);
    float correction;
    const float weight = SoftmaxUpdate(score, maximum, denominator, correction);
    if constexpr (requires {
                    row.Accumulate(pos, weight, correction, numerator);
                  }) {
      row.Accumulate(pos, weight, correction, numerator);
    } else {
#pragma unroll
      for (unsigned i = 0; i < items; ++i) {
        const unsigned d = dimension(i);
        if (d < width && weight != 0.F)
          numerator[i] =
              fmaf(weight, row.Value(pos, d), numerator[i] * correction);
      }
    }
  }
  if constexpr (requires { row.Finish(numerator); })
    row.Finish(numerator);
#pragma unroll
  for (unsigned i = 0; i < items; ++i) {
    const unsigned d = dimension(i);
    if (d < width)
      row.Store(d, numerator[i], maximum, denominator);
  }
}

template<unsigned Width, class Map>
void LaunchPerQuery(Map map, unsigned rows, unsigned heads, unsigned splits,
                    hipStream_t stream, unsigned width = Width) {
  if (!rows || !heads || !splits || !width)
    return;
  const unsigned tiles = Width ? 1 : (width + 31) / 32;
  const unsigned groups = rows * tiles;
  const unsigned waves = groups > 1 ? 4 : 1;
  PerQuery<Width><<<dim3((groups + waves - 1) / waves, heads, splits),
                    32 * waves, 0, stream>>>(map, rows, width, tiles);
}
}  // namespace gufo::hip::attention
