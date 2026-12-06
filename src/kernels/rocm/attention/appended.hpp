#pragma once
#include "src/kernels/rocm/attention/kv_value.hpp"
#include "src/kernels/rocm/attention/merge.hpp"
#include "src/kernels/rocm/attention/per_query.hpp"
#include "src/kernels/rocm/attention/row_geometry.hpp"

namespace gufo::hip::attention {

// The pack follows the cached prefix; every appended query sees the whole
// pack. Splits share score denominators across the physical boundary.
template<unsigned Width, class Args>
struct AppendedMap {
  Args args;
  unsigned rows, heads, kv_heads;
  struct Row {
    const AppendedMap& map;
    unsigned token, head;
    int prefix, context, start, end;
    float* state;
    __device__ int Begin() const { return start; }
    __device__ int End() const { return end; }
    __device__ float Query(unsigned d) const {
      return map.args.q[(size_t(token) * map.heads + head) * Width + d];
    }
    template<bool Key>
    __device__ float Read(unsigned pos, unsigned d) const {
      const auto& a = map.args;
      const auto h = KvHead(head, map.heads / map.kv_heads);
      if (pos < unsigned(context)) {
        const size_t i =
            (size_t((prefix + pos) % a.cap) * map.kv_heads + h) * Width + d;
        return ReadKv<KvFormat::kFp16>((Key ? a.kc : a.vc)[i]);
      }
      return (
          Key ? a.k
              : a.v)[(size_t(pos - context) * map.kv_heads + h) * Width + d];
    }
    __device__ float Key(unsigned p, unsigned d) const {
      return Read<true>(p, d);
    }
    __device__ float Value(unsigned p, unsigned d) const {
      return Read<false>(p, d);
    }
    __device__ float Score(float dot, int) const {
      return dot * rsqrtf(float(Width));
    }
    __device__ void Store(unsigned d, float numerator, float maximum,
                          float sum) const {
      if (!d) {
        state[0] = maximum;
        state[1] = sum;
      }
      state[2 + d] = numerator;
    }
    __device__ float* Part(unsigned j) const {
      return state + size_t(j) * map.rows * (Width + 2);
    }
    __device__ float Sink() const { return -INFINITY; }
    __device__ float Max(unsigned j) const { return Part(j)[0]; }
    __device__ float Sum(unsigned j) const { return Part(j)[1]; }
    __device__ float Numerator(unsigned j, unsigned d) const {
      return Part(j)[2 + d];
    }
    __device__ void Store(unsigned d, float value) const {
      const auto i = (size_t(token) * map.heads + head) * Width + d;
      if (map.args.out)
        map.args.out[i] = value;
      if (map.args.out16)
        map.args.out16[i] = _Float16(value);
    }
  };
  __device__ Row operator()(unsigned token, unsigned head,
                            unsigned split = 0) const {
    const auto& a = args;
    const int pos = *a.pos;
    const int prefix = max(a.first, int(WindowBegin(pos, a.window)));
    const int context = pos - prefix;
    const int size = context + rows;
    const int chunk = (size + a.nsplits - 1) / a.nsplits;
    float* state = a.ws + ((size_t(head) * a.nsplits + split) * rows + token) *
                              (Width + 2);
    return {*this,
            token,
            head,
            prefix,
            context,
            int(split) * chunk,
            min((int(split) + 1) * chunk, size),
            state};
  }
};
template<unsigned Width, class Args>
void AppendedAttention(Args args, unsigned rows, unsigned heads,
                       unsigned kv_heads, hipStream_t stream) {
  const AppendedMap<Width, Args> map{args, rows, heads, kv_heads};
  LaunchPerQuery<Width>(map, rows, heads, args.nsplits, stream);
  LaunchMerge<Width>(map, rows, heads, args.nsplits, stream);
}
}  // namespace gufo::hip::attention
