#pragma once
#include "src/kernels/rocm/gemm/normalized_segments.hpp"
#include "src/kernels/rocm/norm/rows.hpp"

namespace gufo::hip::residual {
struct GatedRows {
  const float *x, *message, *gate;
  const void *gain, *forget;
  float* raw;
  const float *norm_input, *weight;
  float* out;
  _Float16* half;
  unsigned x_stride, msg_stride, gate_stride, raw_stride, norm_stride,
      out_stride;
  bool bf16, interleaved;
};
template<size_t N>
struct GatedJobs {
  GatedRows j[N];
};

// The same gain/forget projections feed materialized and directly normalized
// rows. Reuse each set of four weights across the token tile.
template<unsigned Tokens, class Jobs>
__global__ void GateRows(Jobs jobs, unsigned rows, unsigned width,
                         unsigned rank, float eps) {
  const auto& job = jobs.j[blockIdx.y];
  const unsigned first = blockIdx.x * Tokens,
                 active = min(Tokens, rows - first);
  const bool normalize = job.out || job.half;
  extern __shared__ float values[];
  const bool cache = normalize && width <= blockDim.x * 16;
  const auto transform = [&](unsigned c, float (&result)[Tokens]) {
    float gain[Tokens]{}, forget[Tokens]{};
    for (unsigned k = 0; k < rank; k += 4) {
      const size_t off = job.interleaved ? (size_t(k / 4) * width + c) * 4
                                         : size_t(c) * rank + k;
      const float4 a = gemm::ReadFour(job.gain, off, rank - k, job.bf16),
                   b = gemm::ReadFour(job.forget, off, rank - k, job.bf16);
      for (unsigned r = 0; r < active; ++r) {
        const float4 g = gemm::ReadFour(
            job.gate + size_t(first + r) * job.gate_stride + k, rank - k);
        gain[r] += a.x * g.x + a.y * g.y + a.z * g.z + a.w * g.w;
        forget[r] += b.x * g.x + b.y * g.y + b.z * g.z + b.w * g.w;
      }
    }
    for (unsigned r = 0; r < active; ++r) {
      const auto t = size_t(first + r);
      const float x = job.x[t * job.x_stride + c];
      result[r] = x - tanhf(forget[r]) * x +
                  tanhf(gain[r]) * job.message[t * job.msg_stride + c];
    }
  };
  float energies[Tokens]{};
  for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
    float v[Tokens];
    transform(c, v);
    for (unsigned r = 0; r < active; ++r) {
      const auto t = size_t(first + r);
      if (job.raw)
        job.raw[t * job.raw_stride + c] = v[r];
      if (normalize) {
        if (job.norm_input && job.norm_input != job.raw)
          v[r] = job.norm_input[t * job.norm_stride + c];
        if (cache)
          values[r * width + c] = v[r];
        energies[r] = __fmaf_rn(v[r], v[r], energies[r]);
      }
    }
  }
  if (!normalize)
    return;
  __shared__ float waves[8];
  float scales[Tokens];
  for (unsigned r = 0; r < active; ++r)
    scales[r] = norm::InverseRms(energies[r], width, eps, waves);
  for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
    float v[Tokens];
    if (!cache && !job.norm_input && !job.raw)
      transform(c, v);
    for (unsigned r = 0; r < active; ++r) {
      const size_t t = first + r;
      if (cache)
        v[r] = values[r * width + c];
      else if (job.norm_input)
        v[r] = job.norm_input[t * job.norm_stride + c];
      else if (job.raw)
        v[r] = job.raw[t * job.raw_stride + c];
      const float value =
          (v[r] * scales[r]) * (job.weight ? job.weight[c] : 1.F);
      if (job.out)
        job.out[t * job.out_stride + c] = value;
      if (job.half)
        job.half[t * width + c] = static_cast<_Float16>(value);
    }
  }
}
template<class Jobs>
void ApplyGated(Jobs jobs, unsigned count, unsigned rows, unsigned width,
                unsigned rank, float eps, hipStream_t s) {
  if (!rows || !count)
    return;
  bool normalize = false;
  for (unsigned i = 0; i < count; ++i)
    normalize |= jobs.j[i].out || jobs.j[i].half;
  constexpr unsigned threads = 256;
  const size_t bytes =
      normalize && width <= threads * 16 ? size_t(width) * sizeof(float) : 0;
  if (rows >= 4 && bytes <= threads * 12 * sizeof(float))
    GateRows<4><<<dim3((rows + 3) / 4, count), threads, bytes * 4, s>>>(
        jobs, rows, width, rank, eps);
  else
    GateRows<1><<<dim3(rows, count), threads, bytes, s>>>(jobs, rows, width,
                                                          rank, eps);
}
}  // namespace gufo::hip::residual
