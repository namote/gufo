#pragma once

#include <cstdint>
#include <type_traits>

#include "src/kernels/rocm/attention/row_geometry.hpp"
#include "src/kernels/rocm/attention/wmma_rows.hpp"
#include "src/kernels/rocm/kv/kv_value.hpp"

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
  size_t q_head_stride{}, k_head_stride{};
  bool causal{}, prescale_query{}, packed_output{};

  struct Row {
    const DenseRows& map;
    unsigned token, head;
    __device__ int Begin() const { return 0; }
    __device__ int End() const {
      return map.causal ? min(token + 1, map.keys) : map.keys;
    }
    __device__ float Sink() const { return -INFINITY; }
    __device__ T Query(unsigned d) const {
      const T x =
          (map.q[size_t(token) * map.q_stride +
                 head * (map.q_head_stride ? map.q_head_stride : map.width) +
                 d]);
      return map.prescale_query ? T(float(x) * map.scale) : x;
    }
    template<bool KeyPlane>
    __device__ auto Read(unsigned k, unsigned d) const {
      const unsigned h = KvHead(head, map.group);
      const auto sample =
          KeyPlane
              ? map.k[size_t(k) * map.k_stride +
                      h * (map.k_head_stride ? map.k_head_stride : map.width) +
                      d]
              : map.v[size_t(k) * map.v_stride + h * size_t(map.v_head_stride) +
                      d * size_t(map.v_channel_stride)];
      if constexpr (Format == KvFormat::kQ8) {
        const auto* scales = KeyPlane ? map.scales.key : map.scales.value;
        return ReadKv<Format>(sample,
                              scales[size_t(k) * map.scales.stride + h]);
      } else {
        return sample;
      }
    }
    __device__ auto Key(unsigned k, unsigned d) const {
      return Read<true>(k, d);
    }
    __device__ auto Value(unsigned k, unsigned d) const {
      return Read<false>(k, d);
    }
    __device__ float Score(float dot, int) const {
      return map.prescale_query ? dot : dot * map.scale;
    }
    __device__ void Store(unsigned d, float value, float, float sum) const {
      const size_t channel = size_t(head) * map.width + d;
      const size_t offset =
          map.packed_output
              ? ((channel / 16) * map.keys + token) * 16 + channel % 16
              : size_t(token) * map.output_stride + channel;
      map.output[offset] = T(sum ? value / sum : 0.F);
    }
  };
  __device__ Row operator()(unsigned token, unsigned head, unsigned) const {
    return {*this, token, head};
  }
};
}  // namespace gufo::hip::attention
