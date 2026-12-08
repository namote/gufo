#pragma once
#include "src/kernels/rocm/attention/rotary_phase.hpp"
#include "src/kernels/rocm/gemm/q8_half.hpp"
#include "src/kernels/rocm/norm/rms.hpp"
#include "src/kernels/rocm/recurrent/conv.hpp"
#include "src/kernels/rocm/recurrent/shape.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels_internal.hpp"

namespace gufo::models::qwen4exp::rocm::dense_gemm {
namespace gemm = ::gufo::hip::gemm;
using hip::recurrent::kSsmProjectionTileTokens;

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
  static_assert(Rows % 32 == 0);
  static constexpr unsigned kStoreTokens = Tokens, kStoreRows = Rows;
  static constexpr unsigned kStorePitch = Rows;
  __device__ static constexpr unsigned Index(unsigned token, unsigned row) {
    // Adjacent tokens use disjoint half-wave bank sets without padding.
    return token * kStorePitch + (row ^ ((token & 1) * 16));
  }
  __device__ void Write(gemm::Fragment acc, unsigned t, unsigned r,
                        float* values) const {
    const unsigned col = r + threadIdx.x % 16;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j)
      values[Index(t + 2 * j + threadIdx.x % 32 / 16, col)] = acc[j];
  }
};

struct AttentionEpilogue : ProjectedTile<16, 256> {
  AttentionProjectionOutput out;
  unsigned tokens, heads, kv_heads;
  __device__ void Finish(unsigned t0, unsigned r0, const float* values) const {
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
        v[j] = values[Index(lt, j * 32 + lane)];
        if (q || key)
          squares += WaveSum(v[j] * v[j]);
      }
      if (q || key) {
        const auto scale = hip::norm::ScaleFromEnergy(squares, 256, out.eps);
        const auto* gamma = q ? out.q_gamma : out.k_gamma;
#pragma unroll
        for (unsigned j = 0; j < 8; ++j)
          v[j] = (v[j] * scale) * gamma[j * 32 + lane];
        const auto phase = hip::attention::HeadPhase(
            out.theta, 64, lane, *out.position + t, out.rope,
            out.yarn.enabled ? &out.yarn : nullptr);
        const auto pair = phase.Rotate(v[0], v[1]);
        v[0] = pair.x;
        v[1] = pair.y;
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
  __device__ void Finish(unsigned t0, unsigned r0, const float* values) const {
    for (unsigned i = threadIdx.x; i < 16 * 64; i += blockDim.x) {
      const unsigned local = i / 64, t = t0 + local, h = r0 / 4 + i % 64;
      if (t >= tokens || h >= hidden)
        continue;
      float v = 0;
#pragma unroll
      for (unsigned s = 0; s < 4; ++s)
        v = __fmaf_rn(__half2float(norm[(std::size_t(t) * 4 + s) * hidden + h]),
                      SigmoidF(values[Index(local, (i % 64) * 4 + s)]), v);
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

struct ConvEpilogue : ProjectedTile<kSsmProjectionTileTokens, 256> {
  const float *taps, *history;
  float *raw, *filtered;
  unsigned tokens, rows, channels, checkpoint;
  __device__ void Finish(unsigned t0, unsigned r0, const float* values) const {
    constexpr unsigned history_rows = hip::recurrent::kSsmConvTaps - 1;
    using Channels = float __attribute__((ext_vector_type(4)));
    // The convolution shape rule aligns both row strides and the QKV/Z split.
    for (unsigned i = threadIdx.x * 4; i < kStoreTokens * kStoreRows;
         i += blockDim.x * 4) {
      const unsigned local = i / kStoreRows, col = i % kStoreRows;
      const unsigned t = t0 + local, r = r0 + col;
      if (t >= tokens || r >= rows)
        continue;
      const auto current =
          *reinterpret_cast<const Channels*>(values + Index(local, col));
      if (r >= channels || local < history_rows ||
          local >= kStoreTokens - history_rows || t + history_rows >= tokens ||
          (t < checkpoint && t + history_rows >= checkpoint))
        __builtin_memcpy(raw + std::size_t(t) * rows + r, &current,
                         sizeof(current));
      if (r < channels && (!t0 || local >= history_rows)) {
        const auto preceding = [&](unsigned age) {
          if (local >= age)
            return *reinterpret_cast<const Channels*>(values +
                                                      Index(local - age, col));
          Channels packed;
          __builtin_memcpy(
              &packed,
              history + size_t(history_rows + local - age) * channels + r,
              sizeof(packed));
          return packed;
        };
        const auto x0 = preceding(3), x1 = preceding(2), x2 = preceding(1);
        Channels result;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
          const auto w =
              *reinterpret_cast<const float4*>(taps + size_t(r + j) * 4);
          result[j] =
              hip::recurrent::Conv4Value(w, x0[j], x1[j], x2[j], current[j]);
        }
        __builtin_memcpy(filtered + size_t(t) * channels + r, &result,
                         sizeof(result));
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
