#pragma once

#include <cstdint>
#include <type_traits>

#include "src/kernels/rocm/attention/kv_value.hpp"
#include "src/kernels/rocm/attention/row_geometry.hpp"
#include "src/kernels/rocm/attention/wmma_rows.hpp"

namespace gufo::hip::attention {

struct RowScales {
  const float *key, *value;  // [token, KV head]
  unsigned stride;
};

template<class T, KvFormat Format = KvFormat::kFp16>
struct DenseRows {
  static_assert(Format == KvFormat::kFp16 || Format == KvFormat::kQ8);
  using Stored = std::conditional_t<Format == KvFormat::kQ8, std::int8_t, T>;
  const T* q;
  const Stored *k, *v;
  T* output;
  unsigned keys, width, group;
  unsigned q_stride, k_stride, v_stride, v_channel_stride, v_head_stride;
  unsigned output_stride;
  float scale;
  struct NoScales {};
  [[no_unique_address]] std::conditional_t<Format == KvFormat::kQ8, RowScales,
                                           NoScales> scales{};

  struct Row {
    const DenseRows& map;
    unsigned token, head;
    __device__ int Begin() const { return 0; }
    __device__ int End() const { return map.keys; }
    __device__ float Sink() const { return -INFINITY; }
    __device__ float Query(unsigned d) const {
      return float(map.q[size_t(token) * map.q_stride + head * map.width + d]);
    }
    template<bool KeyPlane>
    __device__ float Read(unsigned k, unsigned d) const {
      const unsigned h = KvHead(head, map.group);
      const auto sample =
          KeyPlane
              ? map.k[size_t(k) * map.k_stride + h * map.width + d]
              : map.v[size_t(k) * map.v_stride + h * size_t(map.v_head_stride) +
                      d * size_t(map.v_channel_stride)];
      if constexpr (Format == KvFormat::kQ8) {
        const auto* scales = KeyPlane ? map.scales.key : map.scales.value;
        return ReadKv<Format>(sample,
                              scales[size_t(k) * map.scales.stride + h]);
      } else {
        return ReadKv<Format>(sample);
      }
    }
    __device__ float Key(unsigned k, unsigned d) const {
      return Read<true>(k, d);
    }
    __device__ float Value(unsigned k, unsigned d) const {
      return Read<false>(k, d);
    }
    __device__ float Score(float dot, int) const { return dot * map.scale; }
    __device__ void Store(unsigned d, float value, float, float sum) const {
      map.output[size_t(token) * map.output_stride + head * map.width + d] =
          T(sum ? value / sum : 0.F);
    }
  };
  __device__ Row operator()(unsigned token, unsigned head, unsigned) const {
    return {*this, token, head};
  }
};
}  // namespace gufo::hip::attention
