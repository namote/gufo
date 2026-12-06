#pragma once
#include "src/kernels/rocm/gemm/q8_half.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels_internal.hpp"

namespace gufo::models::qwen4exp::rocm::dense_gemm {
namespace gemm = ::gufo::hip::gemm;
constexpr unsigned kSsmProjectionTileTokens = 32;

// The fused projection leaves each 32-token tile's first and last three
// raw rows in qkv. Only the first three convolutions need another tile or
// the previous chunk's history; all other rows are produced in LDS. A
// thread takes four channels of a tile's three boundary tokens.
__global__ void SsmConvBoundaryKernel(const float* qkv, const float* w,
                                      const float* history, float* out,
                                      std::uint32_t n_tokens,
                                      std::uint32_t channels,
                                      std::uint32_t stride) {
  const std::uint32_t c = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  const std::uint32_t t0 = blockIdx.y * kSsmProjectionTileTokens;
  if (c >= channels) {
    return;
  }
  float4 taps[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    taps[j] = *reinterpret_cast<const float4*>(w + (c + j) * 4);
  // Input rows t0 - 3 .. t0 + 2.
  float4 v[6];
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    const int src = static_cast<int>(t0) - 3 + j;
    v[j] = float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (src < 0)
      v[j] = *reinterpret_cast<const float4*>(
          history + static_cast<std::size_t>(src + 3) * channels + c);
    else if (src < static_cast<int>(n_tokens))
      v[j] = *reinterpret_cast<const float4*>(
          qkv + static_cast<std::size_t>(src) * stride + c);
  }
#pragma unroll
  for (int z = 0; z < 3; ++z) {
    const std::uint32_t t = t0 + z;
    if (t >= n_tokens)
      break;
    *reinterpret_cast<float4*>(out + static_cast<std::size_t>(t) * channels +
                               c) = float4{
        SsmConv4Value(taps[0], v[z].x, v[z + 1].x, v[z + 2].x, v[z + 3].x),
        SsmConv4Value(taps[1], v[z].y, v[z + 1].y, v[z + 2].y, v[z + 3].y),
        SsmConv4Value(taps[2], v[z].z, v[z + 1].z, v[z + 2].z, v[z + 3].z),
        SsmConv4Value(taps[3], v[z].w, v[z + 1].w, v[z + 2].w, v[z + 3].w)};
  }
}

// Optional output layout for the stacked QKV projection. The projection's
// 256-row tile covers one query, gate, key or value head.
struct AttentionProjectionOutput {
  const float* q_gamma;
  const float* k_gamma;
  float* query;
  float* gate;
  __half* keys;
  __half* values;
  const std::uint32_t* position;
  const std::uint32_t* kv_blocks;  ///< K/V block table, null for contiguous.
  float theta;
  float eps;
  const qwen::vision::DeviceRope* rope;
  YarnRope yarn;
};

// Each fragment supplies 16 channels for 16 tokens. The fused operations
// consume a full head, four HC streams or three preceding token rows in LDS.
template<unsigned Tokens, unsigned Rows>
struct ProjectedTile {
  static constexpr unsigned kStoreTokens = Tokens;
  __device__ static float* Values() {
    __shared__ float values[Tokens][Rows];
    return &values[0][0];
  }
  __device__ void Write(gemm::Fragment acc, unsigned t, unsigned r, unsigned,
                        unsigned) const {
    const unsigned col = (r + threadIdx.x % 16) % Rows;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j)
      Values()[((t + 2 * j + threadIdx.x % 32 / 16) % Tokens) * Rows + col] =
          acc[j];
  }
};

struct AttentionEpilogue : ProjectedTile<16, 256> {
  AttentionProjectionOutput out;
  unsigned tokens, heads, kv_heads;
  __device__ void Finish(unsigned t0, unsigned r0) const {
    const auto lane = threadIdx.x % 32;
    const unsigned tile = r0 / 256;
    const bool q = tile < 2 * heads && !(tile % 2),
               g = tile < 2 * heads && tile % 2;
    const bool key = tile >= 2 * heads && tile < 2 * heads + kv_heads;
    const unsigned head =
        tile < 2 * heads ? tile / 2 : (tile - 2 * heads) % kv_heads;
    for (unsigned lt = threadIdx.x / 32; lt < 16 && t0 + lt < tokens;
         lt += blockDim.x / 32) {
      const unsigned t = t0 + lt;
      float v[8], squares = 0;
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        v[j] = Values()[lt * 256 + j * 32 + lane];
        if (q || key)
          squares += WaveSum(v[j] * v[j]);
      }
      if (q || key) {
        const auto scale = rsqrtf(squares / 256.0F + out.eps);
        const auto* gamma = q ? out.q_gamma : out.k_gamma;
#pragma unroll
        for (unsigned j = 0; j < 8; ++j)
          v[j] = (v[j] * scale) * gamma[j * 32 + lane];
        float freq = powf(out.theta, -2.F * lane / 64.F);
        if (out.yarn.enabled)
          freq = YarnFrequency(freq, lane, out.yarn);
        float sn, cs;
        sincosf(qwen::vision::RopePosition(out.rope, *out.position + t, lane) *
                    freq,
                &sn, &cs);
        if (out.yarn.enabled)
          YarnScale(sn, cs, out.yarn);
        const float lo = __fmaf_rn(v[0], cs, -__fmul_rn(v[1], sn));
        v[1] = __fmaf_rn(v[0], sn, __fmul_rn(v[1], cs));
        v[0] = lo;
      }
      const auto offset =
          (q || g ? size_t(t) * heads
                  : KvWriteRow(out.kv_blocks, *out.position + t) *
                        size_t(kv_heads)) *
              256 +
          head * 256 + lane;
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        if (q || g)
          (q ? out.query : out.gate)[offset + 32 * j] = v[j];
        else
          (key ? out.keys : out.values)[offset + 32 * j] =
              __float2half_rn(v[j]);
      }
    }
  }
};

struct MixEpilogue : ProjectedTile<16, 256> {
  const __half* norm;
  float* out;
  __half* half;
  void* tiled;
  unsigned tokens, hidden;
  __device__ void Finish(unsigned t0, unsigned r0) const {
    for (unsigned i = threadIdx.x; i < 16 * 64; i += blockDim.x) {
      const unsigned local = i / 64, t = t0 + local, h = r0 / 4 + i % 64;
      if (t >= tokens || h >= hidden)
        continue;
      float v = 0;
#pragma unroll
      for (unsigned s = 0; s < 4; ++s)
        v = __fmaf_rn(__half2float(norm[(std::size_t(t) * 4 + s) * hidden + h]),
                      SigmoidF(Values()[local * 256 + (i % 64) * 4 + s]), v);
      v *= .25F;
      const auto at = std::size_t(t) * hidden + h;
      if (out)
        out[at] = v;
      if (half)
        half[at] = __float2half_rn(v);
      if (tiled)
        ::gufo::hip::StoreQ8PayloadLane(tiled, hidden / 32, t, h / 32, h % 32,
                                        ::gufo::hip::QuantizeQ8WaveLane(v));
    }
  }
};

struct ConvEpilogue : ProjectedTile<32, 128> {
  const float* taps;
  float *raw, *filtered;
  unsigned tokens, rows, channels, checkpoint;
  __device__ void Finish(unsigned t0, unsigned r0) const {
    for (unsigned i = threadIdx.x; i < 32 * 128; i += blockDim.x) {
      const unsigned local = i / 128, t = t0 + local, r = r0 + i % 128;
      if (t >= tokens || r >= rows)
        continue;
      const float current = Values()[i];
      if (r >= channels || local < 3 || local >= 29 || t + 3 >= tokens ||
          (t < checkpoint && t + 3 >= checkpoint))
        raw[std::size_t(t) * rows + r] = current;
      if (r < channels && local >= 3) {
        const float4 w = *reinterpret_cast<const float4*>(taps + size_t(r) * 4);
        filtered[size_t(t) * channels + r] =
            SsmConv4Value(w, Values()[i - 3 * 128], Values()[i - 2 * 128],
                          Values()[i - 128], current);
      }
    }
  }
};
struct HalfOutput {
  __half* y;
  __device__ void Write(gemm::Fragment acc, unsigned t, unsigned r,
                        unsigned tokens, unsigned rows) const {
    const unsigned col = r + threadIdx.x % 16;
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned token = t + 2 * j + threadIdx.x % 32 / 16;
      if (token < tokens && col < rows)
        y[size_t(token) * rows + col] = __float2half_rn(acc[j]);
    }
  }
};
}  // namespace gufo::models::qwen4exp::rocm::dense_gemm
