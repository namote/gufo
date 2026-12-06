#pragma once
#include "src/kernels/rocm/attention/softmax_in_place.hpp"

namespace gufo::hip::attention {
// Two-pass softmax for attention that rounds the normalized probabilities to
// BF16 before multiplying V. A segment starts at a multiple of segment size;
// autoregressive rows instead see all keys through their absolute position.
struct RoundedRows {
  const float *query, *key, *value;
  float* output;
  hip_bfloat16* narrow;
  size_t heads, kv_heads, width, key_rows, key_head_stride, key_row_stride,
      start, segment;
};
template<unsigned Threads>
__global__ void RoundedAttention(RoundedRows a) {
  const size_t row = blockIdx.y, head = blockIdx.x, lane = threadIdx.x % 32;
  const size_t begin = a.segment ? row / a.segment * a.segment : 0;
  const size_t end =
      a.segment ? min(a.key_rows, begin + a.segment) : a.start + row + 1;
  const size_t count = end - begin;
  const auto qindex = (row * a.heads + head) * a.width;
  const auto kbase = (head / (a.heads / a.kv_heads)) * a.key_head_stride +
                     begin * a.key_row_stride;
  extern __shared__ float scores[];
  __shared__ float wave_scratch[Threads / 32];
  const float scale = sqrtf(float(a.width));
  for (size_t t = threadIdx.x / 32; t < count; t += blockDim.x / 32) {
    float dot = 0.F;
    for (size_t d = lane; d < a.width; d += 32)
      dot = fmaf(a.query[qindex + d], a.key[kbase + t * a.key_row_stride + d],
                 dot);
    dot = WaveSum(dot);
    if (lane == 0)
      scores[t] = float(hip_bfloat16(float(hip_bfloat16(dot)) / scale));
  }
  __syncthreads();
  SoftmaxInPlace(
      count, wave_scratch, [&](size_t i) -> float& { return scores[i]; },
      [](float probability) { return float(hip_bfloat16(probability)); });
  __syncthreads();
  for (size_t d = threadIdx.x; d < a.width; d += blockDim.x) {
    float v = 0;
    for (size_t t = 0; t < count; ++t)
      v = fmaf(scores[t], a.value[kbase + t * a.key_row_stride + d], v);
    if (a.output)
      a.output[qindex + d] = a.segment ? float(hip_bfloat16(v)) : v;
    if (a.narrow)
      a.narrow[qindex + d] = hip_bfloat16(v);
  }
}
inline void RoundProbabilityAttention(const RoundedRows& a, size_t queries,
                                      hipStream_t stream) {
  if (queries && a.heads && a.width) {
    const auto keys =
        a.segment ? std::min(a.key_rows, a.segment) : a.start + queries;
    RoundedAttention<256>
        <<<dim3(a.heads, queries), 256, keys * sizeof(float), stream>>>(a);
  }
}

struct CausalWindow {
  const float* q;
  const float* k;
  const float* v;
  float* out;
  unsigned heads, width, start, window;
  struct Row {
    const float* q;
    const float* k;
    const float* v;
    float* out;
    unsigned stride, width, end, window;
    __device__ unsigned Begin() const {
      return end > window ? end - window : 0;
    }
    __device__ unsigned End() const { return end; }
    __device__ float Query(unsigned d) const { return q[d]; }
    __device__ float Key(int t, unsigned d) const {
      return k[size_t(t) * stride + d];
    }
    __device__ float Value(int t, unsigned d) const {
      return v[size_t(t) * stride + d];
    }
    __device__ float Score(float dot, int) const {
      return dot * rsqrtf(float(width));
    }
    __device__ void Store(unsigned d, float n, float, float z) const {
      out[d] = z ? n / z : 0.F;
    }
  };
  __device__ Row operator()(unsigned t, unsigned h, unsigned) const {
    const size_t qi = (size_t(t) * heads + h) * width, kh = size_t(h) * width;
    return {q + qi,        k + kh, v + kh,        out + qi,
            heads * width, width,  start + t + 1, window};
  }
};
}  // namespace gufo::hip::attention
