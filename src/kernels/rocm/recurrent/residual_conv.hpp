#pragma once
#include <hip/hip_runtime.h>

namespace gufo::hip::recurrent {
template<class Input>
__device__ float ResidualConv4(Input input, const float* history, int lookback,
                               const float* weights, const float* dynamic,
                               float* update, float scale) {
  float window[4], acc = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int lag = 3 - i;
    window[i] = lag <= lookback ? input(lag) : history[i + lookback];
    acc += weights[i] * window[i];
  }
  if (dynamic)
#pragma unroll
    for (int lag = 0; lag < 4; ++lag)
      acc += dynamic[lag] * window[3 - lag];
  if (update)
    for (int i = 0; i < 3; ++i)
      update[i] = window[i + 1];
  return (window[3] + acc) * scale;
}
struct PlainResidualConv {
  const float *input, *history, *weights, *dynamic;
  float* output;
  int channels, head;
  float scale;
  __device__ void Apply(int t, int c) const {
    const auto* dyn =
        dynamic ? dynamic + (size_t(t) * (channels / head) + c / head) * 4
                : nullptr;
    auto read = [&](int lag) { return input[size_t(t - lag) * channels + c]; };
    output[size_t(t) * channels + c] =
        ResidualConv4(read, history + size_t(c) * 3, t, weights + size_t(c) * 4,
                      dyn, nullptr, scale);
  }
};
template<class Rows>
__global__ void ResidualConvKernel(Rows rows, unsigned width) {
  const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < width)
    rows.Apply(blockIdx.y, c);
}
template<class Input>
__device__ void KeepHistory(Input input, const float* old, float* dest,
                            int count) {
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int pos = count + i - 3;
    dest[i] = pos < 0 ? old[pos + 3] : input(pos);
  }
}
template<class Slots>
__global__ void CommitHistory(Slots slots, const float* captures, int keep,
                              int row0, unsigned width, unsigned slot_rows) {
  const unsigned c = blockIdx.x * blockDim.x + threadIdx.x, slot = blockIdx.y;
  if (c >= width)
    return;
  float* history = slots[slot].conv + size_t(c) * 3;
  const float* input = captures + (size_t(slot) * slot_rows + row0) * width + c;
  KeepHistory([&](int r) { return input[size_t(r) * width]; }, history, history,
              keep);
}
}  // namespace gufo::hip::recurrent
