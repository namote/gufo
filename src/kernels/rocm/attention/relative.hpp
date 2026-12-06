#pragma once

#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/attention/merge.hpp"
#include "src/kernels/rocm/attention/row_geometry.hpp"
#include "src/kernels/rocm/attention/wmma_rows.hpp"
#include "src/kernels/rocm/kv/kv_value.hpp"

namespace gufo::hip::attention {

struct RelativeShape {
  unsigned heads, kv_heads, extent, slot_stride, split_head_stride;
};

// Both the attention row reader and the materialized prefill buffers use
// the same scaled, clipped query and relative features.
template<unsigned Width, unsigned Features>
__device__ float2 RelativeScales(const float* q, const float* rel,
                                 const float* qw, const float* rw, int pos,
                                 bool windowed, float q_threshold,
                                 float r_threshold, float floor, float alpha) {
  static_assert(Features <= 32);
  const unsigned lane = threadIdx.x % 32;
  float ss = 0;
  for (unsigned d = lane; d < Width; d += 32) {
    const float v = q[d] * qw[d];
    ss = fmaf(v, v, ss);
  }
  const float feature = lane < Features ? rel[lane] * rw[lane] : 0.F;
  const float tau =
      windowed ? 1.F : 1.F + alpha * logf(fmaxf(1.F, (pos + 1.F) / floor));
  return {
      fminf(1.F, q_threshold / (sqrtf(WaveSum(ss)) + 1e-6F)) * tau *
          rsqrtf(float(Width)),
      fminf(1.F, r_threshold / (sqrtf(WaveSum(feature * feature)) + 1e-6F)) *
          tau};
}
template<unsigned Width, unsigned Features, class Args>
__global__ void PrepareRelativeRows(Args a, unsigned heads) {
  const unsigned group = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const unsigned t = group / heads, h = group % heads, lane = threadIdx.x % 32;
  if (t >= unsigned(a.n))
    return;
  const auto* q = a.q + size_t(group) * Width;
  const auto* r = a.r + size_t(group) * Features;
  const auto* qw = a.qscale + h * Width;
  const auto* rw = a.rclip + h * Features;
  const float2 s =
      RelativeScales<Width, Features>(q, r, qw, rw, a.pos0 + t, a.swa, a.qk_thr,
                                      a.r_thr, a.tau_floor, a.tau_alpha);
  for (unsigned d = lane; d < Width; d += 32)
    static_cast<_Float16*>(a.qn)[size_t(group) * Width + d] =
        _Float16(q[d] * qw[d] * s.x);
  if (lane < Features)
    a.rn[size_t(group) * Features + lane] = r[lane] * rw[lane] * s.y;
}
template<unsigned Width, unsigned Features, class Args, bool Prepared>
struct RelativeMap {
  static constexpr unsigned head_width = Width;
  Args args;
  RelativeShape shape;
  struct Row {
    const RelativeMap& map;
    unsigned token, head, split;
    int position{}, first{}, last{}, capacity{};
    const _Float16 *keys{}, *values{};
    float query_scale{}, relative_scale{};
    __device__ int Begin() const { return first; }
    __device__ int End() const { return last; }
    __device__ float Sink() const {
      return map.args.sink[size_t(token) * map.shape.heads + head];
    }
    __device__ size_t PackedIndex() const {
      return size_t(token) * map.shape.heads + head;
    }
    __device__ float Query(unsigned d) const {
      const auto& a = map.args;
      if constexpr (Prepared)
        return float(
            static_cast<const _Float16*>(a.qn)[PackedIndex() * Width + d]);
      else
        return float(_Float16(a.q[size_t(token) * a.ldp + head * Width + d] *
                              a.qscale[head * Width + d] * query_scale));
    }
    __device__ size_t CacheIndex(unsigned pos, unsigned d) const {
      return (size_t(pos % capacity) * map.shape.kv_heads +
              KvHead(head, map.shape.heads / map.shape.kv_heads)) *
                 Width +
             d;
    }
    __device__ float Key(unsigned pos, unsigned d) const {
      return ReadKv<KvFormat::kFp16>(keys[CacheIndex(pos, d)]);
    }
    __device__ float Value(unsigned pos, unsigned d) const {
      return ReadKv<KvFormat::kFp16>(values[CacheIndex(pos, d)]);
    }
    __device__ float Relative(unsigned f) const {
      const auto& a = map.args;
      if constexpr (Prepared)
        return float(_Float16(a.rn[PackedIndex() * Features + f]));
      else
        return float(_Float16(a.r[size_t(token) * a.ldp + head * Features + f] *
                              a.rclip[head * Features + f] * relative_scale));
    }
    __device__ float Score(float dot, int pos) const {
      const int distance = position - pos;
      if (unsigned(distance) >= map.shape.extent)
        return dot;
      const auto* weights = static_cast<const _Float16*>(map.args.bt) +
                            size_t(distance) * Features;
      if constexpr (Prepared) {
#pragma unroll
        for (unsigned i = 0; i < Features; ++i)
          dot = fmaf(Relative(i), float(weights[i]), dot);
        return dot;
      } else {
        const unsigned lane = threadIdx.x % 32;
        return dot + WaveSum(lane < Features
                                 ? Relative(lane) * float(weights[lane])
                                 : 0.F);
      }
    }
    __device__ size_t PartialIndex(unsigned s) const {
      const unsigned group = map.shape.heads / map.shape.kv_heads;
      return size_t(token) * map.args.ws_tok +
             (size_t(s) * map.shape.kv_heads + head / group) *
                 map.shape.split_head_stride +
             head % group;
    }
    __device__ void Store(unsigned d, float value, float maximum,
                          float sum) const {
      const auto& a = map.args;
      if constexpr (!Prepared) {
        const auto i = PartialIndex(split);
        a.ws_o[i * Width + d] = value;
        if (d == 0) {
          a.ws_m[i] = maximum;
          a.ws_l[i] = sum;
        }
      } else {
        const auto i = PackedIndex() * Width + d;
        value = sum ? value / sum : 0.F;
        if (a.gate)
          value = activation::GatedValue(value, a.gate[i]);
        if (a.out16)
          static_cast<_Float16*>(a.out16)[i] = _Float16(value);
        else
          a.out[i] = value;
      }
    }
  };
  __device__ Row operator()(unsigned t, unsigned h, unsigned s) const {
    const auto& a = args;
    Row r{*this, t, h, s};
    if constexpr (Prepared) {
      r.position = a.pos0 + t;
      r.capacity = a.cap;
      r.keys = static_cast<const _Float16*>(a.kc);
      r.values = static_cast<const _Float16*>(a.vc);
    } else {
      r.position = a.pos[t];
      const auto& slot = a.slot[size_t(t) * shape.slot_stride];
      r.capacity = slot.cap;
      r.keys = static_cast<const _Float16*>(slot.k);
      r.values = static_cast<const _Float16*>(slot.v);
      const size_t base = size_t(t) * a.ldp;
      const float2 scales = RelativeScales<Width, Features>(
          a.q + base + h * Width, a.r + base + h * Features,
          a.qscale + h * Width, a.rclip + h * Features, r.position, a.swa,
          a.qk_thr, a.r_thr, a.tau_floor, a.tau_alpha);
      r.query_scale = scales.x;
      r.relative_scale = scales.y;
    }
    r.first = WindowBegin(r.position + 1, a.swa ? shape.extent : 0);
    r.last = r.position + 1;
    if constexpr (!Prepared) {
      r.first += s * a.chunk;
      r.last = min(r.last, r.first + a.chunk);
    }
    return r;
  }
};

template<unsigned Width, class Args>
struct RelativePartials {
  Args args;
  RelativeShape shape;
  struct Row {
    const RelativePartials& map;
    unsigned token, head;
    size_t base, stride;
    __device__ float Sink() const {
      return map.args.sink[size_t(token) * map.shape.heads + head];
    }
    __device__ float Max(unsigned j) const {
      return map.args.ws_m[base + j * stride];
    }
    __device__ float Sum(unsigned j) const {
      return map.args.ws_l[base + j * stride];
    }
    __device__ float Numerator(unsigned j, unsigned d) const {
      return map.args.ws_o[(base + j * stride) * Width + d];
    }
    __device__ void Store(unsigned d, float value) const {
      const auto& a = map.args;
      if (a.gate)
        value = activation::GatedValue(
            value, a.gate[size_t(token) * a.ldp + head * Width + d]);
      a.out[(size_t(token) * map.shape.heads + head) * Width + d] = value;
    }
  };
  __device__ Row operator()(unsigned token, unsigned head) const {
    const unsigned group = shape.heads / shape.kv_heads;
    const size_t base = size_t(token) * args.ws_tok +
                        size_t(KvHead(head, group)) * shape.split_head_stride +
                        head % group;
    return {*this, token, head, base,
            size_t(shape.kv_heads) * shape.split_head_stride};
  }
};
template<unsigned Width, unsigned Features, class Args>
void RelativeDecode(Args a, RelativeShape shape, unsigned rows,
                    hipStream_t stream, bool partials_ready = false) {
  const RelativeMap<Width, Features, Args, false> map{a, shape};
  if (!partials_ready)
    LaunchPerQuery<Width>(map, rows, shape.heads, a.nsplit, stream);
  LaunchMerge<Width>(RelativePartials<Width, Args>{a, shape}, rows, shape.heads,
                     a.nsplit, stream);
}
template<unsigned Width, unsigned Features, class Args>
void RelativePrefill(Args a, RelativeShape shape, hipStream_t stream) {
  LaunchWmmaRows<Width>(RelativeMap<Width, Features, Args, true>{a, shape}, a.n,
                        shape.heads, stream);
}
}  // namespace gufo::hip::attention
