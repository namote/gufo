// Attention inputs and K/V writes: Q/gate unpack, PrepareAttention, RoPE,
// K/V stores, KVarN rotation, and the fused query and
// gated-context row passes.
// HIP kernels follow the layouts and operator formulas in reference.cpp.

#include "src/core/quant/exl3/trellis.hpp"
#include "src/kernels/rocm/attention/device.hpp"
#include "src/kernels/rocm/attention/rotate_heads.hpp"
#include "src/kernels/rocm/kv/kv_read.hpp"
#include "src/kernels/rocm/kv/rotation.hpp"
#include "src/kernels/rocm/norm/rms.hpp"
#include "src/kernels/rocm/w8a8/row_q8.hpp"

namespace gufo::hip::attention {

namespace {

/// Floats of one query head in a projected row: [q | gate] pairs when the
/// model gates its context, q alone otherwise.
__host__ __device__ constexpr std::uint32_t QueryPitch(bool gated,
                                                       std::uint32_t d) {
  return gated ? 2 * d : d;
}

__global__ void UnpackQGateKernel(const float* qg, std::size_t qg_stride,
                                  float* q, float* gate, float* k, float* v,
                                  std::uint32_t heads, std::uint32_t d,
                                  std::uint32_t kv_width) {
  const std::uint32_t t = blockIdx.x;
  const std::size_t width = static_cast<std::size_t>(heads) * d;
  const std::uint32_t pitch = QueryPitch(gate != nullptr, d);
  const float* row = qg + static_cast<std::size_t>(t) * qg_stride;
  for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
    const std::uint32_t h = i / d;
    const std::uint32_t j = i % d;
    q[t * width + i] = row[h * pitch + j];
    if (gate != nullptr)
      gate[t * width + i] = row[h * pitch + d + j];
  }
  // A stacked [q|gate ; k ; v] projection carries k and v after the heads.
  if (k != nullptr) {
    const float* kv = row + std::size_t{heads} * pitch;
    for (std::size_t i = threadIdx.x; i < kv_width; i += blockDim.x) {
      k[t * kv_width + i] = kv[i];
      v[t * kv_width + i] = kv[kv_width + i];
    }
  }
}

// Keep each head's original eight-wave reduction. Heads in a block share
// rotary angles; normalization statistics remain independent. A null gate
// reads ungated query heads; a zero rotary width stores Q/K unrotated.
template<std::uint32_t kHeadsPerBlock, bool kYarn>
__global__ void PrepareAttentionKernel(
    const float* __restrict__ packed, std::uint32_t stride,
    const float* __restrict__ q_gamma, const float* __restrict__ k_gamma,
    float* __restrict__ q, float* __restrict__ gate,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t rotary, const std::uint32_t* start_pos, float theta,
    float eps, const DeviceRope* rope, [[maybe_unused]] YarnRope yarn,
    const std::uint32_t* kv_blocks, const float* __restrict__ k_src,
    const float* __restrict__ v_src) {
  __shared__ float partial[kHeadsPerBlock][8];
  __shared__ float norm[kHeadsPerBlock][256];
  const std::uint32_t t = blockIdx.x, first = blockIdx.y * kHeadsPerBlock,
                      tid = threadIdx.x;
  const std::uint32_t lane = tid % 32, wave = tid / 32;
  const std::uint32_t live = min(kHeadsPerBlock, heads + kv_heads - first);
  const std::size_t width = std::size_t(heads) * d,
                    kv_width = std::size_t(kv_heads) * d;
  const float* row = packed + std::size_t(t) * stride;
  const std::uint32_t pitch = QueryPitch(gate != nullptr, d);
  // Packed K and V follow the query heads.
  const float* packed_kv = row + std::size_t(heads) * pitch;
  const std::size_t kv_row = KvWriteRow(kv_blocks, *start_pos + t);
  float values[kHeadsPerBlock];
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    // Split projections (k_src/v_src: [t][kv_heads * d] rows) carry k and
    // v outside the packed [q|gate] row.
    const float* src = query ? row + head * pitch
                       : k_src != nullptr
                           ? k_src + std::size_t(t) * kv_width + head * d
                           : packed_kv + head * d;
    values[j] = j < live && tid < d ? src[tid] : 0.0f;
    float ss = values[j] * values[j];
    // Match the separate RMS kernel's rounded square before its reduction.
    // Otherwise fast-math can contract it with the first shuffle addition.
    asm volatile("" : "+v"(ss));
    ss = WaveSum(ss);
    if (lane == 0)
      partial[j][wave] = ss;
  }
  __syncthreads();
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    if (j >= live)
      continue;
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    float total = 0.0f;
    for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w)
      total += partial[j][w];
    const float scale = ::gufo::hip::norm::ScaleFromEnergy(total, d, eps);
    const float* gamma = query ? q_gamma : k_gamma;
    if (tid < d) {
      norm[j][tid] = values[j] * scale * (gamma != nullptr ? gamma[tid] : 1.0f);
      if (query) {
        if (gate != nullptr)
          gate[std::size_t(t) * width + head * d + tid] =
              row[head * pitch + d + tid];
      } else {
        v_cache[kv_row * kv_width + head * d + tid] = __float2half(
            v_src != nullptr ? v_src[std::size_t(t) * kv_width + head * d + tid]
                             : packed_kv[kv_width + head * d + tid]);
      }
    }
  }
  __syncthreads();
  const std::uint32_t half = rotary / 2;
  RotaryPhase phase{};
  if (tid < half)
    phase = HeadPhase(theta, rotary, tid, *start_pos + t, rope,
                      kYarn ? &yarn : nullptr);
#pragma unroll
  for (std::uint32_t j = 0; j < kHeadsPerBlock; ++j) {
    if (j >= live)
      continue;
    const std::uint32_t h = first + j;
    const bool query = h < heads;
    const std::uint32_t head = query ? h : h - heads;
    if (tid < half) {
      const float a = norm[j][tid], b = norm[j][tid + half];
      const auto pair = phase.Rotate(a, b);
      if (query) {
        q[std::size_t(t) * width + head * d + tid] = pair.x;
        q[std::size_t(t) * width + head * d + tid + half] = pair.y;
      } else {
        k_cache[kv_row * kv_width + head * d + tid] = __float2half(pair.x);
        k_cache[kv_row * kv_width + head * d + tid + half] =
            __float2half(pair.y);
      }
    }
    if (tid >= rotary && tid < d) {
      if (query)
        q[std::size_t(t) * width + head * d + tid] = norm[j][tid];
      else
        k_cache[kv_row * kv_width + head * d + tid] =
            __float2half(norm[j][tid]);
    }
  }
}

struct PlaneRotation {
  __half *k, *v;
  unsigned heads, width;
  const unsigned* start;
  unsigned staging_first;
  __device__ auto operator()(unsigned t, unsigned h, bool key) const {
    const auto row = KvarnFp16RowOf(*start + t, staging_first);
    auto* p = (key ? k : v) + (row * heads + h) * width;
    return kv::RowPointers<__half, __half>{p, p};
  }
};

}  // namespace

void UnpackQGate(const float* qg, std::size_t qg_stride, float* q, float* gate,
                 float* k, float* v, std::uint32_t n_tokens,
                 std::uint32_t heads, std::uint32_t d, std::uint32_t kv_width,
                 hipStream_t stream) {
  hipLaunchKernelGGL(UnpackQGateKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, qg, qg_stride, q, gate, k, v, heads, d, kv_width);
}

bool SupportsAttentionPrep(std::uint32_t stride, std::uint32_t heads,
                           std::uint32_t kv_heads, std::uint32_t d,
                           std::uint32_t rotary_dim, bool split, bool gated) {
  return d > 0 && d <= 256 && rotary_dim <= d && rotary_dim % 2 == 0 &&
         kv_heads > 0 &&
         stride >= std::size_t{heads} * QueryPitch(gated, d) +
                       (split ? 0 : std::size_t{2} * kv_heads * d);
}

bool PrepareAttention(const float* packed, std::uint32_t stride,
                      const float* q_gamma, const float* k_gamma, float* q,
                      float* gate, __half* k_cache, __half* v_cache,
                      std::uint32_t n_tokens, std::uint32_t heads,
                      std::uint32_t kv_heads, std::uint32_t d,
                      std::uint32_t rotary_dim, const std::uint32_t* start_pos,
                      float theta, float eps, hipStream_t stream,
                      const DeviceRope* rope, bool prefill,
                      const YarnRope& yarn, const std::uint32_t* kv_blocks,
                      const float* k_src, const float* v_src) {
  const bool split = k_src != nullptr || v_src != nullptr;
  if ((split && (k_src == nullptr || v_src == nullptr)) ||
      !SupportsAttentionPrep(stride, heads, kv_heads, d, rotary_dim, split,
                             gate != nullptr)) {
    return false;
  }
  if (n_tokens == 0)
    return true;
  if (yarn.enabled != 0) {
    if (!prefill && n_tokens < 32) {
      hipLaunchKernelGGL(
          (PrepareAttentionKernel<1, true>), dim3(n_tokens, heads + kv_heads),
          dim3(kThreads), 0, stream, packed, stride, q_gamma, k_gamma, q, gate,
          k_cache, v_cache, heads, kv_heads, d, rotary_dim, start_pos, theta,
          eps, rope, yarn, kv_blocks, k_src, v_src);
    } else {
      hipLaunchKernelGGL((PrepareAttentionKernel<4, true>),
                         dim3(n_tokens, (heads + kv_heads + 3) / 4),
                         dim3(kThreads), 0, stream, packed, stride, q_gamma,
                         k_gamma, q, gate, k_cache, v_cache, heads, kv_heads, d,
                         rotary_dim, start_pos, theta, eps, rope, yarn,
                         kv_blocks, k_src, v_src);
    }
  } else {
    if (!prefill && n_tokens < 32) {
      hipLaunchKernelGGL(
          (PrepareAttentionKernel<1, false>), dim3(n_tokens, heads + kv_heads),
          dim3(kThreads), 0, stream, packed, stride, q_gamma, k_gamma, q, gate,
          k_cache, v_cache, heads, kv_heads, d, rotary_dim, start_pos, theta,
          eps, rope, yarn, kv_blocks, k_src, v_src);
    } else {
      hipLaunchKernelGGL((PrepareAttentionKernel<4, false>),
                         dim3(n_tokens, (heads + kv_heads + 3) / 4),
                         dim3(kThreads), 0, stream, packed, stride, q_gamma,
                         k_gamma, q, gate, k_cache, v_cache, heads, kv_heads, d,
                         rotary_dim, start_pos, theta, eps, rope, yarn,
                         kv_blocks, k_src, v_src);
    }
  }
  return true;
}

void Rope(float* x, std::uint32_t n_tokens, std::uint32_t heads,
          std::uint32_t d, std::uint32_t rotary_dim,
          const std::uint32_t* start_pos, float theta, hipStream_t stream,
          const DeviceRope* rope, const YarnRope& yarn) {
  RotateHeads(x, nullptr, n_tokens, heads, 0, d, rotary_dim, 0, start_pos,
              theta, stream, rope, yarn);
}

void RotateKvRows(__half* k_rows, __half* v_rows, std::uint32_t n_tokens,
                  std::uint32_t kv_heads, const std::uint32_t* start_pos,
                  hipStream_t stream, std::uint32_t staging_first,
                  unsigned width) {
  VisitKvarnWidth(width, [&]<unsigned Width>() {
    kv::RotateKvRows<Width>(n_tokens, kv_heads,
                            PlaneRotation{k_rows, v_rows, kv_heads, width,
                                          start_pos, staging_first},
                            stream);
  });
}

/// AttentionQueryRows: one (token, head) row of 256 per block.
template<bool kYarn, bool kRotate, unsigned d>
__launch_bounds__(256) __global__ void AttentionQueryRowsKernel(
    const float* __restrict__ qg, std::uint32_t qg_stride,
    const float* __restrict__ gamma, float* __restrict__ q,
    float* __restrict__ gate, std::uint32_t heads, std::uint32_t rotary_dim,
    const std::uint32_t* start_pos, float theta, float eps,
    const DeviceRope* rope, [[maybe_unused]] YarnRope yarn) {
  __shared__ float shared[32];
  __shared__ float s_row[d];
  const std::uint32_t t = blockIdx.x / heads;
  const std::uint32_t h = blockIdx.x % heads;
  const std::uint32_t i = threadIdx.x;
  const float* src =
      qg + (static_cast<std::size_t>(t) * qg_stride) + (h * 2 * d);
  const std::size_t row = (static_cast<std::size_t>(t) * heads) + h;
  if (gate != nullptr)
    gate[(row * d) + i] = src[d + i];
  // RmsNormKernel (one element per thread).
  const float x = src[i];
  // The square stays its own rounding: fast-math would otherwise fold the
  // first lane exchange into an FMA with the partner's square.
  const float scale =
      ::gufo::hip::norm::InverseRms(w8a8::Materialize(x * x), d, eps, shared);
  // RmsNormKernel's (x * scale) * gamma.
  s_row[i] = w8a8::Materialize(w8a8::Materialize(x * scale) * gamma[i]);
  __syncthreads();
  // RopeKernel's pair (i, i + half).
  const std::uint32_t half = rotary_dim / 2;
  if (i < half) {
    const auto phase = HeadPhase(theta, rotary_dim, i, *start_pos + t, rope,
                                 kYarn ? &yarn : nullptr);
    const auto pair = phase.Rotate(s_row[i], s_row[i + half]);
    s_row[i] = pair.x;
    s_row[i + half] = pair.y;
  }
  __syncthreads();
  float* dst = q + (row * d);
  if constexpr (kRotate) {
    if (i < 32) {
      constexpr unsigned channels = d / 32;
      kv::RotateLane<channels>(s_row + i * channels, dst + i * channels, i);
    }
  } else {
    dst[i] = s_row[i];
  }
}

bool SupportsAttentionQuery(const float* gamma, std::uint32_t rows,
                            std::uint32_t d, std::uint32_t rotary_dim) {
  return hip::KvarnSupportsHeadDim(d) && rotary_dim <= d &&
         rotary_dim % 2 == 0 && gamma != nullptr && rows != 0;
}

bool AttentionQueryRows(const float* qg, std::uint32_t qg_stride,
                        const float* gamma, float* q, float* gate,
                        std::uint32_t n_tokens, std::uint32_t heads,
                        std::uint32_t d, std::uint32_t rotary_dim,
                        const std::uint32_t* start_pos, float theta, float eps,
                        bool rotate, hipStream_t stream, const DeviceRope* rope,
                        const YarnRope& yarn) {
  if (!SupportsAttentionQuery(gamma, n_tokens, d, rotary_dim))
    return false;
  const auto launch = [&](auto kernel) {
    hipLaunchKernelGGL(kernel, dim3(n_tokens * heads), dim3(d), 0, stream, qg,
                       qg_stride, gamma, q, gate, heads, rotary_dim, start_pos,
                       theta, eps, rope, yarn);
  };
  VisitKvarnWidth(d, [&]<unsigned Width>() {
    if (yarn.enabled != 0)
      rotate ? launch(AttentionQueryRowsKernel<true, true, Width>)
             : launch(AttentionQueryRowsKernel<true, false, Width>);
    else
      rotate ? launch(AttentionQueryRowsKernel<false, true, Width>)
             : launch(AttentionQueryRowsKernel<false, false, Width>);
  });
  return true;
}

/// GateRotatedContext: one wave per context row of 256.
/// Non-empty `slabs` also receive the stored row rotated for the EXL3 output
/// projection (lane l of segment s takes elements s * 128 + 4l + j, held by
/// lane s * 16 + l / 2 at 4 * (l % 2) + j).
template<unsigned d>
__launch_bounds__(256) __global__
    void GateRotatedContextKernel(float* __restrict__ ctx,
                                  const float* __restrict__ qg,
                                  std::uint32_t qg_stride, std::uint32_t heads,
                                  std::uint32_t rows, Exl3InputSlabs slabs) {
  constexpr unsigned channels = d / 32;
  const unsigned row = blockIdx.x * 8 + threadIdx.x / 32,
                 lane = threadIdx.x % 32;
  if (row >= rows)
    return;
  float* p = ctx + std::size_t{row} * d + channels * lane;
  const float* g = qg + std::size_t{row / heads} * qg_stride +
                   (row % heads * 2 + 1) * d + channels * lane;
  // Every gate load is issued before the butterflies; loaded inside the
  // store loop, each one waited behind its channel's exchanges.
  float gate[channels], out[channels];
  __builtin_memcpy(gate, g, sizeof(gate));
  kv::RotateLane<channels>(p, out, lane);
#pragma unroll
  for (unsigned j = 0; j < channels; ++j)
    p[j] = out[j] =
        w8a8::Materialize(out[j]) * w8a8::Materialize(SigmoidF(gate[j]));
  if constexpr (d == 2 * hip::exl3::kSegment) {
    if (slabs.count == 0)
      return;

#pragma unroll
    for (std::uint32_t segment = 0; segment < 2; ++segment) {
      const int source = static_cast<int>(segment * 16 + lane / 2);
      float v[4];
#pragma unroll
      for (std::uint32_t j = 0; j < 4; ++j) {
        const float low = __shfl(out[j], source, 32);
        const float high = __shfl(out[4 + j], source, 32);
        v[j] = lane % 2 != 0 ? high : low;
      }
      RotateIntoSlabs(
          v, lane, (row % heads) * d + segment * hip::exl3::kSegment + 4 * lane,
          row / heads, slabs);
    }
  }
}

bool GateRotatedContext(float* ctx, const float* qg, std::uint32_t qg_stride,
                        std::uint32_t n_tokens, std::uint32_t heads,
                        hipStream_t stream, const Exl3InputSlabs& slabs,
                        unsigned width) {
  const std::uint32_t rows = n_tokens * heads;
  if (rows == 0)
    return false;
  const bool rotate = slabs.count == 1 && width == 2 * hip::exl3::kSegment &&
                      slabs.k == heads * width && n_tokens <= slabs.pass_rows;
  VisitKvarnWidth(width, [&]<unsigned Width>() {
    hipLaunchKernelGGL(GateRotatedContextKernel<Width>, dim3((rows + 7) / 8),
                       dim3(256), 0, stream, ctx, qg, qg_stride, heads, rows,
                       rotate ? slabs : Exl3InputSlabs{});
  });
  return rotate;
}

void RotateHeadRows(float* x, std::uint32_t rows, hipStream_t stream,
                    unsigned width) {
  if (!rows)
    return;
  VisitKvarnWidth(width, [&]<unsigned Width>() {
    hipLaunchKernelGGL(kv::RotateDenseRows<Width>, dim3((rows + 7) / 8),
                       dim3(256), 0, stream, x, rows);
  });
}

// Loaded at executor creation (code_objects.hpp).
hipError_t PrepareInputs() {
  hipFuncAttributes attributes{};
  return hipFuncGetAttributes(&attributes,
                              reinterpret_cast<const void*>(UnpackQGateKernel));
}

}  // namespace gufo::hip::attention
