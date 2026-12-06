#pragma once

#include "src/kernels/rocm/attention/relative.hpp"
#include "src/kernels/rocm/kv/rotation.hpp"

namespace gufo::hip::attention {

// Two adjacent heads occupy one rotated record. Dot in the stored
// basis and apply the inverse rotation once to the accumulated compressed
// values. FP16 sink and tail rows contribute directly in the model basis.
template<class BaseMap, class Records>
struct PairedKvarn {
  static constexpr unsigned width = BaseMap::head_width;
  static constexpr unsigned channels = 2 * width / 32;
  static_assert(KvarnSupportsHeadDim(2 * width));
  BaseMap base;
  Records records;
  struct Row : BaseMap::Row {
    const Records& records;
    const unsigned char* bank;
    const unsigned char* record{};
    unsigned half, kv_head;
    float rotated_query[channels]{}, rotated_sum[channels]{};
    __device__ unsigned Dimension(unsigned i, unsigned lane) const {
      return channels * lane + i;
    }
    __device__ float Query(unsigned d) const {
      return d / width == half ? BaseMap::Row::Query(d % width) : 0.F;
    }
    __device__ void Prepare(float (&q)[channels]) {
      kv::RotateLane<channels>(q, rotated_query, threadIdx.x % 32);
    }
    __device__ size_t Plane(unsigned pos, unsigned c) const {
      const unsigned physical = KvarnFp16Row(pos);
      return (size_t(physical) * this->map.shape.kv_heads + kv_head) * width +
             c % width;
    }
    __device__ float Dot(int pos, const float (&q)[channels]) {
      const unsigned group = unsigned(pos) / kKvarnGroupTokens;
      record = group && group < unsigned(this->position) / kKvarnGroupTokens
                   ? records.At(bank, group - 1, kv_head / 2)
                   : nullptr;
      float dot = 0.F;
#pragma unroll
      for (unsigned i = 0; i < channels; ++i) {
        const unsigned c = Dimension(i, threadIdx.x % 32);
        if (record)
          dot = fmaf(
              rotated_query[i],
              records.template Read<true>(record, pos % kKvarnGroupTokens, c),
              dot);
        else if (c / width == half)
          dot = fmaf(q[i], ReadKv<KvFormat::kFp16>(this->keys[Plane(pos, c)]),
                     dot);
      }
      return dot;
    }
    __device__ void Accumulate(int pos, float weight, float correction,
                               float (&numerator)[channels]) {
#pragma unroll
      for (unsigned i = 0; i < channels; ++i) {
        const unsigned c = Dimension(i, threadIdx.x % 32);
        numerator[i] *= correction;
        rotated_sum[i] *= correction;
        if (weight != 0.F) {
          if (record)
            rotated_sum[i] = fmaf(weight,
                                  records.template Read<false>(
                                      record, pos % kKvarnGroupTokens, c),
                                  rotated_sum[i]);
          else if (c / width == half)
            numerator[i] = fmaf(
                weight, ReadKv<KvFormat::kFp16>(this->values[Plane(pos, c)]),
                numerator[i]);
        }
      }
    }
    __device__ void Finish(float (&numerator)[channels]) {
      kvarn_detail::Fwht(rotated_sum, threadIdx.x % 32);
#pragma unroll
      for (unsigned i = 0; i < channels; ++i)
        numerator[i] =
            fmaf(rsqrtf(float(2 * width)), rotated_sum[i], numerator[i]);
    }
    __device__ void Store(unsigned d, float value, float maximum,
                          float sum) const {
      if (d / width == half)
        BaseMap::Row::Store(d % width, value, maximum, sum);
    }
  };
  __device__ Row operator()(unsigned token, unsigned head,
                            unsigned split) const {
    const unsigned kv = KvHead(head, base.shape.heads / base.shape.kv_heads);
    const auto& slot = base.args.slot[size_t(token) * base.shape.slot_stride];
    return {base(token, head, split),
            records,
            static_cast<const unsigned char*>(slot.rec),
            nullptr,
            kv % 2,
            kv};
  }
};
}  // namespace gufo::hip::attention
