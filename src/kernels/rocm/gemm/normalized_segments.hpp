#pragma once
#include "src/kernels/rocm/norm/rms.hpp"
namespace gufo::hip::gemm {
struct NormalizedProjection {
  const float *x, *msg;
  const void* W;
  float* out;
  unsigned ldx, ldm, ldw, ldo, k1, k2, rows;
  const float *inv1, *inv2;
  bool half;
};
template<size_t N>
struct ProjectionSet {
  NormalizedProjection j[N];
};
// Vectorize full groups while accepting unaligned strides and a partial tail.
template<class T>
__device__ inline float4 ReadFour(const T* data, unsigned count) {
  T v[4]{};
  if (count >= 4)
    __builtin_memcpy(v, data, sizeof(v));
  else
    for (unsigned i = 0; i < count; ++i)
      v[i] = data[i];
  return {float(v[0]), float(v[1]), float(v[2]), float(v[3])};
}
__device__ inline float4 ReadFour(const void* data, size_t offset,
                                  unsigned count, bool bf16) {
  return bf16 ? ReadFour(static_cast<const hip_bfloat16*>(data) + offset, count)
              : ReadFour(static_cast<const float*>(data) + offset, count);
}

// Decode rows use a whole block for the two independently normalized dots.
template<class Jobs>
__global__ void SegmentDot(Jobs jobs, float eps) {
  const auto& p = jobs.j[blockIdx.y];
  const unsigned row = blockIdx.x, t = blockIdx.z;
  if (row >= p.rows)
    return;
  const auto* x = p.x + size_t(t) * p.ldx;
  const auto* msg = p.msg + size_t(t) * p.ldm;
  const auto base = size_t(row) * p.ldw;
  __shared__ float waves[8];
  auto project = [&](const float* src, unsigned width, unsigned offset,
                     const float* inv) {
    float ss = 0, dot = 0;
    for (unsigned c = threadIdx.x * 4; c < width; c += blockDim.x * 4) {
      const float4 v = ReadFour(src + c, width - c);
      const float4 w = ReadFour(p.W, base + offset + c, width - c, p.half);
      ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      dot += v.x * w.x + v.y * w.y + v.z * w.z + v.w * w.w;
    }
    const float norm = inv ? inv[t] : norm::InverseRms(ss, width, eps, waves);
    return attention::BlockSum(dot, waves) * norm;
  };
  const float left = project(x, p.k1, 0, p.inv1);
  const float right = project(msg, p.k2, p.k1, p.inv2);
  if (threadIdx.x == 0)
    p.out[size_t(t) * p.ldo + row] = left + right;
}
// Each 16-by-16 thread arrangement accumulates an output tile. The two
// terms may have different widths and independent per-token normalization.
template<unsigned TokenTile, unsigned OutputTile, class Jobs>
__global__ void SegmentProjection(Jobs jobs, int tokens, float eps) {
  const auto& job = jobs.j[blockIdx.z];
  constexpr unsigned lanes = 16, depth = 32;
  static_assert(TokenTile % lanes == 0 && OutputTile % lanes == 0);
  const unsigned tid = threadIdx.x, token_base = blockIdx.x * TokenTile,
                 output_base = blockIdx.y * OutputTile;
  const unsigned tok_lane = tid / lanes, out_lane = tid % lanes;
  __shared__ float inputs[TokenTile][depth + 1], weights[OutputTile][depth + 1],
      inverse[TokenTile];
  float acc[TokenTile / lanes][OutputTile / lanes]{};
  for (unsigned segment = 0; segment < 2; ++segment) {
    const float* source = segment ? job.msg : job.x;
    const float* saved = segment ? job.inv2 : job.inv1;
    const unsigned width = segment ? job.k2 : job.k1,
                   stride = segment ? job.ldm : job.ldx;
    const unsigned offset = segment ? job.k1 : 0;
    for (unsigned row = tid / 32; row < TokenTile; row += blockDim.x / 32) {
      const auto token = min(unsigned(tokens - 1), token_base + row);
      float inv;
      if (saved)
        inv = saved[token];
      else {
        float ss = 0;
        for (unsigned c = tid % 32; c < width; c += 32) {
          const float v = source[size_t(token) * stride + c];
          ss = fmaf(v, v, ss);
        }
        inv = norm::ScaleFromEnergy(attention::WaveSum(ss), width, eps);
      }
      if (tid % 32 == 0)
        inverse[row] = inv;
    }
    __syncthreads();
    for (unsigned base = 0; base < width; base += depth) {
      for (unsigned i = tid; i < TokenTile * depth; i += blockDim.x) {
        const auto r = i / depth, k = i % depth;
        inputs[r][k] =
            token_base + r < unsigned(tokens) && base + k < width
                ? source[size_t(token_base + r) * stride + base + k] *
                      inverse[r]
                : 0.F;
      }
      for (unsigned i = tid; i < OutputTile * depth; i += blockDim.x) {
        const auto r = i / depth, k = i % depth;
        float v = 0;
        if (output_base + r < job.rows && base + k < width) {
          const size_t index =
              size_t(output_base + r) * job.ldw + offset + base + k;
          v = job.half ? float(static_cast<const hip_bfloat16*>(job.W)[index])
                       : static_cast<const float*>(job.W)[index];
        }
        weights[r][k] = v;
      }
      __syncthreads();
#pragma unroll
      for (unsigned k = 0; k < depth; ++k)
#pragma unroll
        for (unsigned ti = 0; ti < TokenTile / lanes; ++ti) {
          const float x = inputs[ti * lanes + tok_lane][k];
#pragma unroll
          for (unsigned oi = 0; oi < OutputTile / lanes; ++oi)
            acc[ti][oi] =
                fmaf(x, weights[oi * lanes + out_lane][k], acc[ti][oi]);
        }
      __syncthreads();
    }
  }
  for (unsigned ti = 0; ti < TokenTile / lanes; ++ti) {
    const auto token = token_base + ti * lanes + tok_lane;
    for (unsigned oi = 0; oi < OutputTile / lanes; ++oi) {
      const auto row = output_base + oi * lanes + out_lane;
      if (token < unsigned(tokens) && row < job.rows)
        job.out[size_t(token) * job.ldo + row] = acc[ti][oi];
    }
  }
}
template<class Jobs>
void ProjectNormalized(Jobs jobs, unsigned count, int tokens, unsigned outputs,
                       float eps, hipStream_t stream) {
  if (!count || tokens <= 0)
    return;
  if (tokens <= 4) {
    SegmentDot<<<dim3(outputs, count, tokens), 256, 0, stream>>>(jobs, eps);
    return;
  }
  const auto launch = [&]<unsigned T, unsigned R>() {
    SegmentProjection<T, R>
        <<<dim3((tokens + T - 1) / T, (outputs + R - 1) / R, count), 256, 0,
           stream>>>(jobs, tokens, eps);
  };
  if (tokens <= 320)
    launch.template operator()<16, 32>();
  else if (tokens <= 768)
    launch.template operator()<32, 32>();
  else
    launch.template operator()<64, 64>();
}
}  // namespace gufo::hip::gemm
