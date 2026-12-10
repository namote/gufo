#pragma once

#include <hip/hip_runtime.h>

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "src/kernels/rocm/attention/device.hpp"
#include "src/kernels/rocm/recurrent/replay.hpp"

namespace gufo::hip::recurrent {

// Both history layouts store the previous three inputs needed to filter the
// next row. A channel-major checkpoint also retains its fourth (oldest) input.
struct ConvRows {
  const float *input, *history;
  float *output, *next_history;
  std::size_t rows, channels, input_stride, output_stride;
  bool channel_major;
  float* const* snapshots{};
  float* replay{};
  const std::uint32_t* positions{};
  const std::uint32_t* capture{};
  std::size_t replay_capacity{};
  __device__ ConvRows operator()(unsigned) const { return *this; }
};

// Stable uses chronological multiply/FMA order for EXL3's convolution. The
// projection tile and its boundary use the same operand order as each other.
template<bool Stable = false>
__device__ __forceinline__ float Conv4Value(float4 w, float x0, float x1,
                                            float x2, float x3) {
  float dot;
  if constexpr (Stable)
    dot = __fmaf_rn(w.y, x1, __fmul_rn(w.x, x0));
  else
    dot = __fmaf_rn(w.x, x0, __fmul_rn(w.y, x1));
  dot = __fmaf_rn(w.z, x2, dot);
  dot = __fmaf_rn(w.w, x3, dot);
  return dot * attention::SigmoidF(dot);
}

// `Tile` > 0: at most Tile rows (end - first <= Tile). Every row's input and
// snapshot address load is issued before the first row's math, so a decode
// tile waits for one memory round trip instead of one per row; the values
// and stores are the per-row loop's. A non-null `tile` also receives row r's
// output at tile[r * blockDim.x + threadIdx.x] (the block's LDS rows).
template<bool Stable, unsigned Tile = 0>
__device__ void ConvolveChannel(ConvRows job, const float* weights,
                                std::size_t channel, std::size_t first,
                                std::size_t end, float* tile = nullptr) {
  if (channel >= job.channels || first >= end)
    return;
  const unsigned retained = job.channel_major ? 4 : 3;
  const auto hbase = job.channel_major ? channel * 4 : channel;
  const auto pitch = job.channel_major ? 1 : job.channels;
  float window[4];
#pragma unroll
  for (unsigned j = 1; j < 4; ++j) {
    const auto age = 4 - j;
    window[j] = first >= age
                    ? job.input[(first - age) * job.input_stride + channel]
                    : job.history[hbase + (retained + first - age) * pitch];
  }
  const float4 taps =
      weights ? *reinterpret_cast<const float4*>(weights + channel * 4)
              : float4{0, 0, 0, 1};
  const bool capture =
      job.replay && job.positions && job.capture && *job.capture;
  const auto snapshot_of = [&](std::size_t t) -> float* {
    return job.snapshots && t + 1 < job.rows ? job.snapshots[t] : nullptr;
  };
  const auto step = [&](std::size_t t, float x, float* snapshot) {
    if (capture)
      job.replay[ReplaySlot(0, job.replay_capacity, job.positions[t]) *
                     job.channels +
                 channel] = x;
    window[0] = window[1];
    window[1] = window[2];
    window[2] = window[3];
    window[3] = x;
    const float value =
        weights ? Conv4Value<Stable>(taps, window[0], window[1], window[2], x)
                : x * attention::SigmoidF(x);
    job.output[t * job.output_stride + channel] = value;
    if (tile)
      tile[(t - first) * blockDim.x + threadIdx.x] = value;
    if (snapshot) {
#pragma unroll
      for (unsigned j = 0; j < 3; ++j)
        snapshot[j * job.channels + channel] = window[j + 1];
    }
  };
  if constexpr (Tile != 0) {
    assert(end - first <= Tile);
    float xs[Tile];
    float* snapshots[Tile];
#pragma unroll
    for (unsigned r = 0; r < Tile; ++r)
      if (first + r < end) {
        xs[r] = job.input[(first + r) * job.input_stride + channel];
        snapshots[r] = snapshot_of(first + r);
      }
#pragma unroll
    for (unsigned r = 0; r < Tile; ++r)
      if (first + r < end)
        step(first + r, xs[r], snapshots[r]);
  } else {
    for (auto t = first; t < end; ++t)
      step(t, job.input[t * job.input_stride + channel], snapshot_of(t));
  }
  if (job.next_history)
    for (unsigned j = 0; j < retained; ++j)
      job.next_history[hbase + j * pitch] = window[4 - retained + j];
}

// A zero tile length gives one channel owner for the entire sequence. Multiple
// tiles read immutable history; their final history is published afterwards.
template<bool Stable = false, class Sequences>
__global__ void Conv4Kernel(Sequences sequences, const float* weights,
                            std::size_t tile_stride, std::size_t tile_length) {
  auto rows = sequences(blockIdx.z);
  const std::size_t first = blockIdx.y * tile_stride;
  const auto end = tile_length && first + tile_length < rows.rows
                       ? first + tile_length
                       : rows.rows;
  ConvolveChannel<Stable>(rows, weights, blockIdx.x * blockDim.x + threadIdx.x,
                          first, end);
}

}  // namespace gufo::hip::recurrent
