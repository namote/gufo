#pragma once
#include <hip/hip_fp16.h>

#include "src/kernels/rocm/attention/per_query.hpp"
#include "src/kernels/rocm/kv/kvarn_layout.hpp"

namespace gufo::hip::kv {

struct ConvCacheShape {
  int heads, width, slot_stride, capture_stride;
};

// One wave clips the full K head, RMS-normalizes V and writes their FP16
// row. Verification looks back only within the same sequence; decode commits
// history in place, while prefill reads its previously captured history.
template<bool Sequence, bool Convolve, class Args>
struct ConvCache {
  Args a;
  ConvCacheShape shape;
  template<bool Key>
  __device__ float Input(int t, int c) const {
    const int head = c / shape.width, row_width = shape.heads * shape.width;
    if constexpr (!Convolve) {
      return (Key ? a.k : a.v)[size_t(t) * row_width + c];
    } else {
      const float *x, *weight, *dyn;
      const float* previous;
      float* update = nullptr;
      int stride, lookback;
      float scale;
      if constexpr (Sequence) {
        x = Key ? a.kraw : a.vraw;
        weight = Key ? a.kw : a.vw;
        dyn = Key ? a.kdyn : a.vdyn;
        if (dyn)
          dyn += size_t(t) * shape.heads * 4 + head * 4;
        previous = (Key ? a.kst : a.vst) + size_t(c) * 3;
        stride = row_width;
        lookback = t;
        scale = a.conv_scale;
      } else {
        x = Key ? a.k : a.v;
        weight = Key ? a.wk : a.wv;
        dyn = Key ? a.dk : a.dv;
        if (dyn)
          dyn += size_t(t) * a.ldd + head * 4;
        const int offset = (Key ? a.conv_off_k : a.conv_off_v) + c;
        update = a.slot[t * shape.slot_stride].conv + size_t(offset) * 3;
        previous = update;
        stride = a.ld;
        lookback = a.cap ? (a.ri ? a.ri[t] : t) : 0;
        scale = a.scale;
        if (a.cap) {
          a.cap[size_t(t) * shape.capture_stride + offset] =
              x[size_t(t) * stride + c];
          update = nullptr;
        }
      }
      float hist[4], acc = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int lag = 3 - i;
        hist[i] = lag <= lookback ? x[size_t(t - lag) * stride + c]
                                  : previous[i + lookback];
        acc += weight[size_t(c) * 4 + i] * hist[i];
      }
      if (dyn)
#pragma unroll
        for (int lag = 0; lag < 4; ++lag)
          acc += dyn[lag] * hist[3 - lag];
      if (update)
#pragma unroll
        for (int i = 0; i < 3; ++i)
          update[i] = hist[i + 1];
      return (hist[3] + acc) * scale;
    }
  }
  template<bool Key>
  __device__ __half* Row(int t) const {
    const int stride = shape.heads * shape.width;
    if constexpr (Sequence) {
      return static_cast<__half*>(Key ? a.kc : a.vc) +
             size_t((a.pos0 + t) % a.cap) * stride;
    } else {
      const auto& slot = a.slot[t * shape.slot_stride];
      const unsigned cell =
          slot.plane ? KvarnFp16Row(a.pos[t]) : unsigned(a.pos[t] % slot.cap);
      return static_cast<__half*>(Key ? slot.k : slot.v) +
             size_t(cell) * stride;
    }
  }
};

template<unsigned Channels, class Map>
__global__ __launch_bounds__(128) void WriteClippedRows(Map map, int rows) {
  const unsigned job = blockIdx.x * 4 + threadIdx.x / 32,
                 lane = threadIdx.x % 32;
  const int head = job % map.shape.heads, t = job / map.shape.heads;
  if (t >= rows)
    return;
  const int c = head * map.shape.width + lane * Channels;
  float k[Channels], v[Channels], ks = 0.f, vs = 0.f;
#pragma unroll
  for (unsigned j = 0; j < Channels; ++j) {
    k[j] = map.template Input<true>(t, c + j);
    v[j] = map.template Input<false>(t, c + j);
    ks += k[j] * k[j];
    vs += v[j] * v[j];
  }
  const float kscale =
      fminf(1.f, map.a.qk_thr / (sqrtf(attention::WaveSum(ks)) + 1e-6f));
  const float vscale =
      rsqrtf(attention::WaveSum(vs) / float(map.shape.width) + map.a.eps);
  auto* kd = map.template Row<true>(t) + c;
  auto* vd = map.template Row<false>(t) + c;
#pragma unroll
  for (unsigned j = 0; j < Channels; ++j) {
    kd[j] = __float2half(k[j] * kscale);
    vd[j] = __float2half(v[j] * vscale);
  }
}

template<unsigned Width, bool Sequence, bool Convolve, class Args>
void WriteNormalizedRows(const Args& args, int rows, ConvCacheShape shape,
                         hipStream_t stream) {
  static_assert(Width % 32 == 0);
  WriteClippedRows<Width / 32>
      <<<(rows * shape.heads + 3) / 4, 128, 0, stream>>>(
          ConvCache<Sequence, Convolve, Args>{args, shape}, rows);
}
}  // namespace gufo::hip::kv
