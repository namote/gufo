#pragma once

#include "src/kernels/rocm/kv/group_writer.hpp"
#include "src/kernels/rocm/kv/record_codes.hpp"

namespace gufo::hip::kv {

template<class Slot>
struct PairedGroupSource {
  const Slot* slots;
  const int* positions;
  const __half *k, *v;
  std::uint8_t* records;
  unsigned first_group;
  __half* staging;
};

template<unsigned Width, class Slot, class Records>
struct PairedGroups {
  static constexpr bool rotate = true;
  PairedGroupSource<Slot> source;
  Records layout;
  unsigned pairs, slot_stride;

  __device__ QuantizeSource operator()(unsigned pair, unsigned job, unsigned,
                                       bool key) const {
    unsigned group = source.first_group + job, row = group * kKvarnGroupTokens;
    const __half* src = key ? source.k : source.v;
    auto* rec = source.records;
    if (source.positions) {
      const unsigned end = unsigned(source.positions[job]) + 1;
      if (end <= kKvarnSinkTokens || end % kKvarnGroupTokens)
        return {};
      group = end / kKvarnGroupTokens - 1;
      row = KvarnFp16Row(group * kKvarnGroupTokens);
      const auto& slot = source.slots[std::size_t{job} * slot_stride];
      src = static_cast<const __half*>(key ? slot.k : slot.v);
      rec = static_cast<std::uint8_t*>(slot.rec);
    }
    const auto stride = std::size_t{pairs} * Width;
    return {src + row * stride + pair * Width, stride,
            layout.At(rec, group - 1, pair),
            source.staging + ((std::size_t{job} * 2 + !key) * pairs + pair) *
                                 kKvarnGroupTokens * Width};
  }
};

// Original-basis FP16 planes store the sink and recent rows uncompressed.
// A record rotates adjacent heads together; preserve that basis boundary
// when expanding the prefix for an ordinary attention kernel.
template<unsigned Width, class Records>
__global__ __launch_bounds__(256) void UnpackPrefix(
    const __half* k, const __half* v, const std::uint8_t* records,
    __half* out_k, __half* out_v, unsigned end, unsigned heads,
    Records layout) {
  const unsigned lane = threadIdx.x % 32;
  const unsigned job = blockIdx.x * 8 + threadIdx.x / 32;
  const unsigned t = job / 2;
  if (t >= end)
    return;
  const bool key = job % 2 == 0;
  constexpr unsigned channels = Width / 32;
  for (unsigned h = 0; h < heads; ++h) {
    const auto column = h * Width + lane * channels;
    auto* dst = (key ? out_k : out_v) + std::size_t{t} * heads * Width + column;
    if (t < kKvarnSinkTokens ||
        t / kKvarnGroupTokens >= end / kKvarnGroupTokens) {
      const auto* src =
          (key ? k : v) + std::size_t{KvarnFp16Row(t)} * heads * Width + column;
#pragma unroll
      for (unsigned j = 0; j < channels; ++j)
        dst[j] = src[j];
    } else {
      const auto* record = layout.At(records, t / kKvarnGroupTokens - 1, h);
      float y[channels];
#pragma unroll
      for (unsigned j = 0; j < channels; ++j) {
        const auto c = lane * channels + j;
        y[j] =
            key ? layout.template Read<true>(record, t % kKvarnGroupTokens, c)
                : layout.template Read<false>(record, t % kKvarnGroupTokens, c);
      }
      RotateLane<channels>(y, dst, lane);
    }
  }
}

}  // namespace gufo::hip::kv
