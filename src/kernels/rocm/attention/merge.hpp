#pragma once
#include <hip/hip_runtime.h>

#include "src/kernels/rocm/attention/online.hpp"
namespace gufo::hip::attention {
template<class Map>
__global__ void MergeSplits(Map map, unsigned splits, unsigned width) {
  const unsigned d = blockIdx.z * blockDim.x + threadIdx.x;
  if (d >= width)
    return;
  const auto row = map(blockIdx.y, blockIdx.x);
  const float sink = row.Sink();
  float maximum = sink;
  for (unsigned j = 0; j < splits; ++j)
    maximum = fmaxf(maximum, row.Max(j));
  float sum = SoftmaxScale(sink, maximum), value = 0.F;
  for (unsigned j = 0; j < splits; ++j) {
    const float w = SoftmaxScale(row.Max(j), maximum);
    if (w) {
      sum = fmaf(w, row.Sum(j), sum);
      value = fmaf(w, row.Numerator(j, d), value);
    }
  }
  row.Store(d, sum ? value / sum : 0.F);
}
template<unsigned Width, class Map>
void LaunchMerge(Map map, unsigned rows, unsigned heads, unsigned splits,
                 hipStream_t stream, unsigned width = Width) {
  if (!rows || !heads || !width)
    return;
  const unsigned threads = width < 256 ? width : 256;
  MergeSplits<<<dim3(heads, rows, (width + threads - 1) / threads), threads, 0,
                stream>>>(map, splits, width);
}
}  // namespace gufo::hip::attention
