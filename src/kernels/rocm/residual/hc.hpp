#pragma once
#include "src/core/quant/exl3/combine.hpp"
#include "src/core/quant/exl3/input_slabs.hpp"
#include "src/kernels/rocm/attention/device.hpp"
#include "src/kernels/rocm/norm/rms.hpp"
#include "src/kernels/rocm/residual/shape.hpp"
#include "src/kernels/rocm/residual/types.hpp"
#include "src/kernels/rocm/w8a8/row_q8.hpp"
namespace gufo::hip::residual {
using activation::SigmoidF;
using attention::BlockSum;
using attention::kThreads;
using exl3::Exl3InputSlabs;
using quant::exl3::Exl3PrefillMoeRows;
using w8a8::Materialize;
using w8a8::QuantizeQ8_1Lane;
static_assert(kThreads == kBlockThreads);
__device__ __forceinline__ float4 Load4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}
__device__ __forceinline__ float4 Load4(const __half* p) {
  const auto packed = *reinterpret_cast<const __half2*>(p);
  const auto packed_hi = *reinterpret_cast<const __half2*>(p + 2);
  const float2 lo = __half22float2(packed);
  const float2 hi = __half22float2(packed_hi);
  return float4{lo.x, lo.y, hi.x, hi.y};
}

/// grid (tokens, hidden chunks of kThreads): the stream loop stays inside
/// the thread. With `inject_w` every block also contributes its slice of the
/// inject dot products, written as partial sums [t][stream][chunk] that
/// HcCombine totals (a fixed-order reduction, so the result is stable).
/// `kStreams` fixes the stream count (0: the `streams` argument, up to 8) so
/// the stream loops unroll: every read is issued up front, the inject
/// weights before the `mixed` store, and the sums still run stream by
/// stream in order.
/// Non-empty `slabs` (hidden % 256 == 0: every block holds two whole
/// segments of its row) also receive the row rotated for the EXL3 decode
/// projections that read `mixed` next: wave w rotates segment w % 2 for
/// consumer w / 2 from the block's stored values.
template<std::uint32_t kStreams>
__global__ void HcMixEpilogueKernel(const float* xn, const float* gate,
                                    const float* inject_w, float* mixed,
                                    float* inject, std::uint32_t hidden,
                                    std::uint32_t streams, void* mixed_q8,
                                    Exl3InputSlabs slabs) {
  constexpr std::uint32_t kMaxStreams = 8;
  constexpr std::uint32_t kSlots = kStreams != 0 ? kStreams : kMaxStreams;
  if constexpr (kStreams != 0) {
    streams = kStreams;
  }
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(streams) * hidden;
  const float* x = xn + static_cast<std::size_t>(t) * hc_dim;
  const float* g = gate + static_cast<std::size_t>(t) * hc_dim;
  const bool live = i < hidden;
  float v[kSlots];
  float gv[kSlots];
#pragma unroll
  for (std::uint32_t s = 0; s < kSlots; ++s) {
    const std::size_t idx = static_cast<std::size_t>(s) * hidden + i;
    v[s] = live && s < streams ? x[idx] : 0.0f;
    gv[s] = live && s < streams ? g[idx] : 0.0f;
  }
  float wv[kSlots][kSlots];
#pragma unroll
  for (std::uint32_t o = 0; o < kSlots; ++o) {
#pragma unroll
    for (std::uint32_t s = 0; s < kSlots; ++s) {
      wv[o][s] =
          inject_w != nullptr && live && o < streams && s < streams
              ? inject_w[o * hc_dim + static_cast<std::size_t>(s) * hidden + i]
              : 0.0f;
    }
  }
  float acc = 0.0f;
#pragma unroll
  for (std::uint32_t s = 0; s < kSlots; ++s) {
    if (live && s < streams) {
      acc = Materialize(acc + v[s] * SigmoidF(gv[s]));
    }
  }
  float out = 0.0f;
  if (live) {
    out = acc / static_cast<float>(streams);
    mixed[static_cast<std::size_t>(t) * hidden + i] = out;
    // hidden % 32 == 0, so whole 32-lane groups take this branch together.
    if (mixed_q8 != nullptr) {
      QuantizeQ8_1Lane(out, mixed_q8, static_cast<std::size_t>(t) * hidden + i);
    }
  }
  if (slabs.count != 0) {
    __shared__ float row[kThreads];
    row[threadIdx.x] = out;
    __syncthreads();
    const std::uint32_t w = threadIdx.x / warpSize;
    if (w < 2 * slabs.count) {
      const std::uint32_t l = threadIdx.x % warpSize;
      const std::uint32_t local = (w % 2) * hip::exl3::kSegment + 4 * l;
      float seg[4] = {row[local], row[local + 1], row[local + 2],
                      row[local + 3]};
      const auto target = SlabOf(slabs, w / 2);
      hip::exl3::RotateInputSegment(seg, l, blockIdx.y * kThreads + local,
                                    target.suh, target.out, t, slabs.pass_rows);
    }
  }
  if (inject_w == nullptr) {
    return;
  }
  // All inject dots reduce through one shared pass: wave sums first, then
  // one thread per logit totals the waves.
  __shared__ float partial[kMaxStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
#pragma unroll
  for (std::uint32_t o = 0; o < kSlots; ++o) {
    if (o >= streams) {
      break;
    }
    float dot = 0.0f;
    if (live) {
#pragma unroll
      for (std::uint32_t s = 0; s < kSlots; ++s) {
        if (s < streams) {
          dot = Materialize(dot + wv[o][s] * v[s]);
        }
      }
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }
  __syncthreads();
  if (threadIdx.x < streams) {
    float total = 0.0f;
    for (std::uint32_t w = 0; w < blockDim.x / warpSize; ++w) {
      total += partial[threadIdx.x][w];
    }
    inject[(static_cast<std::size_t>(t) * streams + threadIdx.x) * gridDim.y +
           blockIdx.y] = total;
  }
}

/// r + b * w as the four-lane combine forms the updated residual, one FMA
/// per element: also the expression every reader of a deferred update
/// (DeferredResidual) reapplies, so both give the same bits.
__device__ __forceinline__ float4 CombineAdd(float4 r, float4 b, float w) {
  return float4{__fmaf_rn(b.x, w, r.x), __fmaf_rn(b.y, w, r.y),
                __fmaf_rn(b.z, w, r.z), __fmaf_rn(b.w, w, r.w)};
}

/// One stream's normalized float4, as HcCombineVec4Kernel stores it and
/// its consumers recompute it: v * (scale * gamma) per element, the order
/// fast-math gave the combine's original v * scale * gamma.
__device__ __forceinline__ float4 HcNorm4(float4 v, float sc, float4 gm) {
  // The result is pinned too: a consumer's own products must not fold
  // into this one.
  return float4{Materialize(v.x * Materialize(sc * gm.x)),
                Materialize(v.y * Materialize(sc * gm.y)),
                Materialize(v.z * Materialize(sc * gm.z)),
                Materialize(v.w * Materialize(sc * gm.w))};
}

/// Writes inject partial `part` of token t (HcMixEpilogueF16Kernel<false>'s
/// grid (part, t)): `xh` holds this thread's four F16-rounded norm streams
/// at element (part * kThreads + threadIdx.x) * 4, zero past the row.
/// Reuses `shared` behind a barrier.
__device__ __forceinline__ void HcInjectPart(
    const float4 (&xh)[4], const float* inject_w, float* inject,
    float (*shared)[8], std::uint32_t t, std::uint32_t part,
    std::uint32_t parts, std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const std::uint32_t i = (part * kThreads + threadIdx.x) * 4;
  const bool live = i < hidden;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
  float dots[kStreams];
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    float4 wq[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      wq[s] = live ? *reinterpret_cast<const float4*>(
                         inject_w + (static_cast<std::size_t>(o) * hc_dim) +
                         (static_cast<std::size_t>(s) * hidden) + i)
                   : float4{0.0F, 0.0F, 0.0F, 0.0F};
    }
    // The separate kernel's sum from zero: one product, then FMAs in stream
    // and component order.
    float dot = __fmul_rn(wq[0].x, xh[0].x);
    dot = __fmaf_rn(wq[0].y, xh[0].y, dot);
    dot = __fmaf_rn(wq[0].z, xh[0].z, dot);
    dot = __fmaf_rn(wq[0].w, xh[0].w, dot);
#pragma unroll
    for (std::uint32_t s = 1; s < kStreams; ++s) {
      dot = __fmaf_rn(wq[s].x, xh[s].x, dot);
      dot = __fmaf_rn(wq[s].y, xh[s].y, dot);
      dot = __fmaf_rn(wq[s].z, xh[s].z, dot);
      dot = __fmaf_rn(wq[s].w, xh[s].w, dot);
    }
    dots[o] = WaveSum(dot);
  }
  __syncthreads();  // earlier readers of `shared`
  if (lane == 0) {
#pragma unroll
    for (std::uint32_t o = 0; o < kStreams; ++o)
      shared[o][wave] = dots[o];
  }
  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total = __fadd_rn(total, shared[threadIdx.x][q]);
    }
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * parts +
           part] = total;
  }
}

/// kFromRes: xn is the residual row and the norm is recomputed from it,
/// gamma and the combine's per-stream scales (HcNorm4).
/// GateT: the HC gate rows as stored by the up projection (FP32, or F16
/// from HcUpF16Gemm).
template<typename XnT, bool kFromRes = false, typename GateT = float,
         bool Mix = true>
__global__ void HcMixEpilogueVec4Kernel(
    const XnT* xn, const GateT* gate, const float* inject_w, float* mixed,
    float* inject, std::uint32_t hidden, const float* gamma = nullptr,
    const float* xn_scale = nullptr, __half* mixed_half = nullptr,
    DeferredResidual prior = {}, void* mixed_q8 = nullptr) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const XnT* x = xn + static_cast<std::size_t>(t) * hc_dim;
  float4 v[kStreams];
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
  if constexpr (kFromRes) {
    // Every load is issued before the first pinned product, which would
    // otherwise wait on each stream's row in turn.
    float4 gm[kStreams];
    float sc[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      const std::size_t idx = static_cast<std::size_t>(s) * hidden + i;
      v[s] = i < hidden ? Load4(x + idx) : float4{0.0F, 0.0F, 0.0F, 0.0F};
      gm[s] = i < hidden ? *reinterpret_cast<const float4*>(gamma + idx)
                         : float4{0.0F, 0.0F, 0.0F, 0.0F};
      sc[s] = xn_scale[(static_cast<std::size_t>(t) * kStreams) + s];
    }
    // A deferred combine left its update out of res: the combine's sum.
    if (prior.block_out != nullptr && i < hidden) {
      const float4 b =
          Load4(prior.block_out + (static_cast<std::size_t>(t) * hidden) + i);
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s)
        v[s] = CombineAdd(
            v[s], b, prior.w[(static_cast<std::size_t>(t) * kStreams) + s]);
    }
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      if (i < hidden)
        v[s] = HcNorm4(v[s], sc[s], gm[s]);
    }
  }
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    const std::size_t idx = static_cast<std::size_t>(s) * hidden + i;
    if constexpr (!kFromRes)
      v[s] = i < hidden ? Load4(x + idx) : float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (Mix && i < hidden) {
      float4 g;
      if constexpr (std::is_same_v<GateT, __half>) {
        __half h[4];
        *reinterpret_cast<uint2*>(h) = *reinterpret_cast<const uint2*>(
            gate + static_cast<std::size_t>(t) * hc_dim + idx);
        g = float4{__half2float(h[0]), __half2float(h[1]), __half2float(h[2]),
                   __half2float(h[3])};
      } else {
        g = *reinterpret_cast<const float4*>(
            gate + static_cast<std::size_t>(t) * hc_dim + idx);
      }
      acc.x += v[s].x * SigmoidF(g.x);
      acc.y += v[s].y * SigmoidF(g.y);
      acc.z += v[s].z * SigmoidF(g.z);
      acc.w += v[s].w * SigmoidF(g.w);
    }
  }
  if (Mix && i < hidden) {
    constexpr float kInvStreams = 1.0F / static_cast<float>(kStreams);
    acc.x *= kInvStreams;
    acc.y *= kInvStreams;
    acc.z *= kInvStreams;
    acc.w *= kInvStreams;
    *reinterpret_cast<float4*>(mixed + static_cast<std::size_t>(t) * hidden +
                               i) = acc;
    // NarrowHalf4Kernel's conversion of the stored row, for an F16 consumer.
    if (mixed_half != nullptr)
      *reinterpret_cast<ushort4*>(mixed_half +
                                  static_cast<std::size_t>(t) * hidden + i) =
          make_ushort4(__half_as_ushort(__half(Materialize(acc.x))),
                       __half_as_ushort(__half(Materialize(acc.y))),
                       __half_as_ushort(__half(Materialize(acc.z))),
                       __half_as_ushort(__half(Materialize(acc.w))));
  }
  if (Mix && mixed_q8 && i < hidden)
    StoreQ8Four(acc, mixed_q8, t, i, hidden / 32);
  if (inject_w == nullptr) {
    return;
  }
  __shared__ float partial[kStreams][kThreads / 32];
  HcInjectPart(v, inject_w, inject, partial, t, blockIdx.y, gridDim.y, hidden);
}

/// Inject partials are accumulated in order from zero on every route.
__device__ __forceinline__ float OrderedInjectSum(const float* parts,
                                                  unsigned count) {
  float total = 0.0f;
  for (; count >= 4; count -= 4, parts += 4) {
    float partials[4];
    __builtin_memcpy(partials, parts, sizeof(partials));
#pragma unroll
    for (float partial : partials)
      total = __fadd_rn(total, partial);
  }
  for (unsigned p = 0; p < count; ++p)
    total = __fadd_rn(total, parts[p]);
  return total;
}

enum class HcNormPack { kNone, kRow, kTile };

// The fused launcher guarantees whole block chunks and valid gamma and Q8 rows.
template<HcNormPack Pack, bool Fused = false, typename XnT>
__device__ __forceinline__ void CombineStream(
    float* res, const float* block_out, const float* inject,
    std::uint32_t inject_parts, const float* gamma, XnT* xn, void* xn_q8,
    std::uint32_t hidden, std::uint32_t streams, float eps, unsigned t,
    unsigned s, float inv_hidden, float* shared) {
  if constexpr (Fused)
    __builtin_assume(hidden >= kThreads && hidden % kThreads == 0 &&
                     hidden <= kRegisterChunks * kThreads);
  const float* parts =
      inject + (static_cast<std::size_t>(t) * streams + s) * inject_parts;
  const std::size_t base = (static_cast<std::size_t>(t) * streams + s) * hidden;
  float* dst = res + base;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  const float* g = Fused || gamma ? gamma + std::size_t(s) * hidden : nullptr;
  const auto store = [&](unsigned i, float value) {
    xn[base + i] = static_cast<XnT>(value);
    if constexpr (Pack == HcNormPack::kRow) {
      if (Fused || xn_q8)
        QuantizeQ8_1Lane(value,
                         static_cast<w8a8::Q8_1Block*>(xn_q8) + base / 32, i);
    } else if constexpr (Pack == HcNormPack::kTile) {
      if (xn_q8)
        StoreQ8PayloadLane(xn_q8, std::size_t(streams) * hidden / 32, t,
                           (std::size_t(s) * hidden + i) / 32, i % 32,
                           QuantizeQ8WaveLane(value));
    }
  };
  const auto weight = [&] {
    return 2.0f * SigmoidF(OrderedInjectSum(parts, inject_parts) /
                           static_cast<float>(streams));
  };
  if (Fused || (hidden && hidden <= kRegisterChunks * kThreads)) {
    constexpr unsigned kHeld = kRegisterChunks;
    const unsigned first = Fused ? 0 : threadIdx.x;
    float r[kHeld];
    float b[kHeld];
    float gv[kHeld];
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * kThreads;
      if (!Fused || first + c * kThreads < hidden) {
        const unsigned k = Fused ? i : min(i, hidden - 1);
        r[c] = dst[k];
        b[c] = src[k];
        gv[c] = Fused || g ? g[k] : 0.0f;
      }
    }
    const float w = weight();
    float ss = 0.0f;
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * kThreads;
      if (first + c * kThreads < hidden) {
        r[c] = r[c] + b[c] * w;
        dst[i] = r[c];
        ss = Materialize(ss + r[c] * r[c]);
      }
    }
    if (!Fused && gamma == nullptr) {
      return;
    }
    const float scale = rsqrtf(BlockSum(ss, shared) * inv_hidden + eps);
#pragma unroll
    for (std::uint32_t c = 0; c < kHeld; ++c) {
      const std::uint32_t i = threadIdx.x + c * kThreads;
      if (first + c * kThreads < hidden)
        store(i, r[c] * scale * gv[c]);
    }
    return;
  }
  const float w = weight();
  float ss = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += kThreads) {
    const float v = dst[i] + src[i] * w;
    dst[i] = v;
    ss += v * v;
  }
  if (!Fused && gamma == nullptr) {
    return;
  }
  const float scale = rsqrtf(BlockSum(ss, shared) * inv_hidden + eps);
  for (std::uint32_t i = threadIdx.x; i < hidden; i += kThreads)
    store(i, dst[i] * scale * g[i]);
}

template<typename XnT, HcNormPack Pack = HcNormPack::kNone>
__global__ __launch_bounds__(kThreads) void HcCombineKernel(
    float* res, const float* block_out, const float* inject,
    std::uint32_t inject_parts, const float* gamma, XnT* xn, void* xn_q8,
    std::uint32_t hidden, std::uint32_t streams, float eps) {
  __shared__ float shared[32];
  CombineStream<Pack>(res, block_out, inject, inject_parts, gamma, xn, xn_q8,
                      hidden, streams, eps, blockIdx.x, blockIdx.y,
                      1.0f / static_cast<float>(hidden), shared);
}
/// The four streams' inject weights 2 * sigmoid(sum / 4), each sum ordered
/// from zero as OrderedInjectSum adds it. Four partials of every stream are
/// read at once (clamped indices, in bounds) before any is added, so the
/// reads do not wait one by one.
__device__ __forceinline__ void HcStreamWeights(const float* inject, unsigned t,
                                                unsigned parts, float (&w)[4]) {
  constexpr unsigned kStreams = 4, kBatch = 4;
  float total[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
  const float* row = inject + std::size_t{t} * kStreams * parts;
  for (unsigned base = 0; base < parts; base += kBatch) {
    float p[kStreams][kBatch];
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s)
#pragma unroll
      for (unsigned j = 0; j < kBatch; ++j)
        p[s][j] = row[s * parts + min(base + j, parts - 1)];
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s)
#pragma unroll
      for (unsigned j = 0; j < kBatch; ++j)
        if (base + j < parts)
          total[s] = __fadd_rn(total[s], p[s][j]);
  }
#pragma unroll
  for (unsigned s = 0; s < kStreams; ++s)
    w[s] = 2.0f * SigmoidF(total[s] / kStreams);
}

// Reads the weighted expert output directly into a lane's four channels.
struct HalfExpertRows {
  const __half* experts;
  const float *weights, *shared, *gate;
  unsigned gate_stride, used;
  /// Token t's routed sum plus the gated shared expert for the lane's
  /// kCols column groups (channel(c) < hidden; `weights` is required), in
  /// moe::CombineRow's expression and slot order. Four slots of every column
  /// are read before any is added (clamped slot and channel, in bounds), so
  /// the reads of one token overlap instead of waiting slot by slot.
  template<unsigned kCols, class Channel>
  __device__ void Read(unsigned t, unsigned hidden, float g, Channel channel,
                       float4 (&out)[kCols]) const {
    constexpr unsigned kBatch = 4;
    const auto pair = size_t(t) * used;
    const __half* rows = experts + pair * hidden;
    unsigned at[kCols];
    float sum[kCols][4];
#pragma unroll
    for (unsigned c = 0; c < kCols; ++c) {
      at[c] = channel(c) < hidden ? channel(c) : 0;
#pragma unroll
      for (unsigned k = 0; k < 4; ++k)
        sum[c][k] = 0.f;
    }
    for (unsigned base = 0; base < used; base += kBatch) {
      __half h[kBatch][kCols][4];
      float weight[kBatch];
#pragma unroll
      for (unsigned j = 0; j < kBatch; ++j) {
        const unsigned slot = min(base + j, used - 1);
        weight[j] = weights[pair + slot];
#pragma unroll
        for (unsigned c = 0; c < kCols; ++c)
          __builtin_memcpy(h[j][c], rows + size_t(slot) * hidden + at[c],
                           sizeof(h[j][c]));
      }
#pragma unroll
      for (unsigned j = 0; j < kBatch; ++j)
        if (base + j < used)
#pragma unroll
          for (unsigned c = 0; c < kCols; ++c)
#pragma unroll
            for (unsigned k = 0; k < 4; ++k)
              sum[c][k] += weight[j] * static_cast<float>(h[j][c][k]);
    }
#pragma unroll
    for (unsigned c = 0; c < kCols; ++c) {
      ::gufo::hip::moe::AddShared(sum[c], shared + size_t(t) * hidden + at[c],
                                  g);
      out[c] = {sum[c][0], sum[c][1], sum[c][2], sum[c][3]};
    }
  }
};
/// HcCombineKernel over one token's whole hyper-connection row (all streams,
/// float4 lanes): a block owns streams * hidden elements in up to
/// kMaxChunks float4 per thread, keeps the updated residual in registers
/// between the two passes, reduces the four stream norms in one block
/// reduction, and quantizes each 32-wide block over its eight lanes with a
/// four-code store. Rows of four streams up to 2,560 wide.
/// A reduced F16 expert row stays in registers for all four residual streams.
/// EXL3 restores 128-channel segments into LDS for the same update.
/// Every global read of the update (residual, update rows, deferred prior)
/// is issued before the first store: lanes past the row read in-bounds
/// clamped addresses and discard them, so no read waits behind a branch or
/// a possibly aliasing store.
template<typename XnT, bool kDefer = false, bool kInject = false,
         class Input = const float*>
__global__ void HcCombineVec4Kernel(
    float* res, Input block_out, const float* inject,
    std::uint32_t inject_parts, const float* gamma, XnT* xn, void* xn_q8,
    std::uint32_t hidden, float eps, float* defer_w,
    const float* inject_w = nullptr, float* inject_out = nullptr,
    __half* xn_half = nullptr, float* xn_scale = nullptr,
    DeferredResidual prior = {}) {
  constexpr std::uint32_t kStreams = 4;
  constexpr bool kHalfExperts = std::is_same_v<Input, HalfExpertRows>;
  constexpr bool kExl3 = std::is_same_v<Input, Exl3PrefillMoeRows>;
  constexpr unsigned kMaxChunks =
      kHalfExperts ? kHalfExpertChunks : kRegisterChunks;
  constexpr unsigned kRowChunks = (kMaxChunks + kStreams - 1) / kStreams;
  constexpr std::uint32_t kMaxHidden = kMaxChunks * kThreads;
  // The deferred prior is reapplied by the expert and F32 routes.
  constexpr bool kPrior = kHalfExperts || std::is_same_v<XnT, float>;
  __shared__ float shared[kStreams][kThreads / 32];
  __shared__ float s_moe[kExl3 ? kMaxHidden : 1];
  // The F16 norm row, regathered for the next mixer's inject partials.
  __shared__ __half2
      s_xn[kInject && !kHalfExperts ? kMaxChunks * kThreads * 2 : 1];
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float w[kStreams];
  HcStreamWeights(inject, t, inject_parts, w);
  // A deferred update leaves the residual as it was and keeps the stream
  // weights; the next combine reapplies it.
  if constexpr (kDefer) {
    if (threadIdx.x < kStreams) {
      defer_w[static_cast<std::size_t>(t) * kStreams + threadIdx.x] =
          w[threadIdx.x];
    }
  }
  float* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const float* src = nullptr;
  if constexpr (kExl3) {
    const std::uint32_t lane = threadIdx.x & 31u;
    for (std::uint32_t segment = threadIdx.x >> 5u; segment * 128 < hidden;
         segment += kThreads / 32) {
      float o[4];
      Exl3PrefillMoeSegment(block_out, t, segment, lane, o);
#pragma unroll
      for (std::uint32_t j = 0; j < 4; ++j)
        s_moe[(segment * 128) + (lane * 4) + j] = o[j];
    }
    __syncthreads();
    src = s_moe;
  } else if constexpr (!kHalfExperts)
    src = block_out + size_t(t) * hidden;
  // For on-the-fly reductions each lane owns the same hidden channels in
  // every stream, so it can reuse a single reduced vector four times.
  const auto channel = [](unsigned chunk) {
    return (chunk * kThreads + threadIdx.x) * 4;
  };
  const auto offset = [&](unsigned c) {
    if constexpr (kHalfExperts)
      return (c / kRowChunks) * hidden + channel(c % kRowChunks);
    else
      return channel(c);
  };
  // Chunk c's stream, channel and liveness in the order the loop visits it.
  const auto chunk_at = [&](unsigned step) {
    return kHalfExperts ? (step % kStreams) * kRowChunks + step / kStreams
                        : step;
  };
  const auto live_chunk = [&](unsigned c) {
    return kHalfExperts ? channel(c % kRowChunks) < hidden : offset(c) < hc_dim;
  };
  const bool has_prior = kPrior && prior.block_out != nullptr;
  // Update vectors held per lane: one per column group (shared by the four
  // streams) for expert rows, one per chunk for global rows; the EXL3 sum
  // is read from LDS where it is used.
  constexpr unsigned kUpdates =
      kHalfExperts ? kRowChunks : (kExl3 ? 1 : kMaxChunks);
  constexpr unsigned kPriors =
      kHalfExperts ? kRowChunks : (kPrior ? kMaxChunks : 1);
  // An update's channel; lanes past the row read the row's first element.
  const auto update_channel = [&](unsigned u) -> unsigned {
    if constexpr (kHalfExperts)
      return channel(u) < hidden ? channel(u) : 0;
    else
      return live_chunk(u) ? offset(u) % hidden : 0;
  };
  // Residual first, then the prior and update rows (see above).
  float4 v[kMaxChunks];
#pragma unroll
  for (unsigned c = 0; c < kMaxChunks; ++c)
    v[c] =
        *reinterpret_cast<const float4*>(dst + (live_chunk(c) ? offset(c) : 0));
  float prior_w[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
  float4 previous[kPriors];
  if (has_prior) {
#pragma unroll
    for (unsigned s = 0; s < kStreams; ++s)
      prior_w[s] = prior.w[size_t(t) * kStreams + s];
#pragma unroll
    for (unsigned u = 0; u < kPriors; ++u)
      previous[u] = *reinterpret_cast<const float4*>(
          prior.block_out + size_t(t) * hidden + update_channel(u));
  }
  float4 update[kUpdates];
  if constexpr (kHalfExperts) {
    const float gate =
        SigmoidF(block_out.gate[size_t(t) * block_out.gate_stride]);
    block_out.template Read<kRowChunks>(t, hidden, gate, channel, update);
  } else if constexpr (!kExl3) {
#pragma unroll
    for (unsigned u = 0; u < kUpdates; ++u)
      update[u] = *reinterpret_cast<const float4*>(src + update_channel(u));
  }
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (unsigned step = 0; step < kMaxChunks; ++step) {
    const unsigned c = chunk_at(step);
    if (!live_chunk(c)) {
      v[c] = float4{};
      continue;
    }
    const unsigned e = offset(c);
    const unsigned s = kHalfExperts ? step % kStreams : e / hidden;
    const unsigned u = kHalfExperts ? step / kStreams : c;
    float4 b;
    if constexpr (kExl3)
      b = *reinterpret_cast<const float4*>(src + e - s * hidden);
    else
      b = update[u];
    const float ws = w[s];
    float4 r = v[c];
    if constexpr (kPrior) {
      if (has_prior)
        r = CombineAdd(r, previous[u], prior_w[s]);
      v[c] = CombineAdd(r, b, ws);
    } else {
      v[c] = float4{r.x + b.x * ws, r.y + b.y * ws, r.z + b.z * ws,
                    r.w + b.w * ws};
    }
    if constexpr (!kDefer) {
      if (std::is_same_v<XnT, float> && gridDim.x >= 512) {
        // Wide FP32 prefill: a streaming store (one block per token). The
        // residual (168 MB at 4,096 tokens) is next read after the mixer's
        // two projections, long after it would have left the caches, and
        // dirty lines would otherwise be written back under those
        // projections' reads. Short chunks keep it cached.
        using Float4Bits = float __attribute__((ext_vector_type(4)));
        __builtin_nontemporal_store(Float4Bits{v[c].x, v[c].y, v[c].z, v[c].w},
                                    reinterpret_cast<Float4Bits*>(dst + e));
      } else {
        *reinterpret_cast<float4*>(dst + e) = v[c];
      }
    }
    if (gamma != nullptr) {
      const float sq =
          v[c].x * v[c].x + v[c].y * v[c].y + v[c].z * v[c].z + v[c].w * v[c].w;
      if constexpr (kHalfExperts) {
        // The stream's energy in channel order, one FMA per element: an
        // explicit chain, so the order does not follow the schedule.
        float e2 = ss[s];
        e2 = __fmaf_rn(v[c].x, v[c].x, e2);
        e2 = __fmaf_rn(v[c].y, v[c].y, e2);
        e2 = __fmaf_rn(v[c].z, v[c].z, e2);
        ss[s] = __fmaf_rn(v[c].w, v[c].w, e2);
      } else {
#pragma unroll
        for (unsigned k = 0; k < kStreams; ++k)
          ss[k] += k == s ? sq : 0.0F;
      }
    }
  }
  if (gamma == nullptr) {
    return;
  }
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    ss[k] = WaveSum(ss[k]);
    if (lane == 0) {
      shared[k][wave] = ss[k];
    }
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = norm::ScaleFromEnergy(total, hidden, eps);
  }
  if (xn_scale != nullptr) {
#pragma unroll
    for (std::uint32_t k = 0; k < kStreams; ++k) {
      if (threadIdx.x == k)
        xn_scale[(static_cast<std::size_t>(t) * kStreams) + k] = scale[k];
    }
  }
  const std::size_t num_blocks = hc_dim / 32;
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t e = offset(c);
    // Every lane of the wave takes part in the block reductions below, so
    // lanes past the row carry zeros instead of leaving.
    float4 n{0.0F, 0.0F, 0.0F, 0.0F};
    const bool live =
        kHalfExperts ? channel(c % kRowChunks) < hidden : e < hc_dim;
    if (live) {
      const unsigned s = kHalfExperts ? c / kRowChunks : e / hidden;
      const float sc = scale[s];
      const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
      // The F32 route's consumers may recompute this norm (HcNorm4); the F16
      // route keeps its original expression.
      if constexpr (std::is_same_v<XnT, float> || kHalfExperts) {
        n = HcNorm4(v[c], sc, gm);
      } else {
        n = float4{v[c].x * sc * gm.x, v[c].y * sc * gm.y, v[c].z * sc * gm.z,
                   v[c].w * sc * gm.w};
      }
      XnT* out = xn + (static_cast<std::size_t>(t) * hc_dim) + e;
      if constexpr (std::is_same_v<XnT, float>) {
        if (xn_scale == nullptr)
          *reinterpret_cast<float4*>(out) = n;
        // The F16 copy a projection would otherwise narrow from `out`
        // (NarrowHalf4Kernel's conversion).
        // Streaming stores: the projection that reads these rows next
        // otherwise finds them dirty in the caches.
        if (xn_half != nullptr) {
          __half* h = xn_half + (static_cast<std::size_t>(t) * hc_dim) + e;
          using Half4Bits = std::uint16_t __attribute__((ext_vector_type(4)));
          const Half4Bits bits{
              __half_as_ushort(__half(n.x)), __half_as_ushort(__half(n.y)),
              __half_as_ushort(__half(n.z)), __half_as_ushort(__half(n.w))};
          __builtin_nontemporal_store(bits, reinterpret_cast<Half4Bits*>(h));
        }
      } else {
        const __half2 lo = __floats2half2_rn(n.x, n.y);
        const __half2 hi = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = lo;
        *reinterpret_cast<__half2*>(out + 2) = hi;
        if constexpr (kInject && kHalfExperts) {
          v[c] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                        __high2float(hi)};
        } else if constexpr (kInject) {
          s_xn[e / 2] = lo;
          s_xn[e / 2 + 1] = hi;
        }
      }
    }
    if (xn_q8 == nullptr) {
      continue;
    }
    if (live)
      StoreQ8Four(n, xn_q8, t, e, num_blocks);
  }
  if constexpr (kInject) {
    const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
    __syncthreads();
    const auto store = [&](unsigned c) {
      const std::uint32_t i = (c * kThreads + threadIdx.x) * 4;
      float4 part[kStreams];
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        part[s] = float4{0.0F, 0.0F, 0.0F, 0.0F};
        if (i < hidden) {
          if constexpr (kHalfExperts) {
            part[s] = v[s * kRowChunks + c];
          } else {
            const std::size_t e = static_cast<std::size_t>(s) * hidden + i;
            const __half2 lo = s_xn[e / 2];
            const __half2 hi = s_xn[e / 2 + 1];
            part[s] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                             __high2float(hi)};
          }
        }
      }
      HcInjectPart(part, inject_w, inject_out, shared, t, c, parts, hidden);
    };
    if constexpr (kHalfExperts) {
      // Fixed register indices keep the half rows in VGPRs for injection.
#pragma unroll
      for (unsigned c = 0; c < kRowChunks; ++c)
        if (c < parts)
          store(c);
    } else {
      for (unsigned c = 0; c < parts; ++c)
        store(c);
    }
  }
}

/// res[t][s][i] += block_out[t][i] * w[t][s], the update a deferring
/// HcCombineVec4Kernel left out, in the same expression.
__global__ void HcApplyDeferredKernel(float* res, const float* block_out,
                                      const float* w, std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  for (std::uint32_t e = threadIdx.x * 4; e < hc_dim; e += kThreads * 4) {
    const std::uint32_t s = e / hidden;
    const std::uint32_t i = e - (s * hidden);
    const float ws = w[static_cast<std::size_t>(t) * kStreams + s];
    const float4 r = *reinterpret_cast<const float4*>(dst + e);
    const float4 b = *reinterpret_cast<const float4*>(src + i);
    *reinterpret_cast<float4*>(dst + e) = CombineAdd(r, b, ws);
  }
}

/// One thread per (row, element): the mean of the element over the streams.
__global__ void HcStreamMeanKernel(const float* res, float* out,
                                   std::uint32_t rows, std::uint32_t hidden,
                                   std::uint32_t streams,
                                   std::size_t out_stride) {
  const std::size_t index = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (index >= std::size_t{rows} * hidden)
    return;
  const auto row = index / hidden;
  const auto element = index % hidden;
  const float* source = res + row * streams * hidden + element;
  float sum = 0.0F;
  for (std::uint32_t s = 0; s < streams; ++s)
    sum += source[std::size_t{s} * hidden];
  out[row * out_stride + element] = sum / static_cast<float>(streams);
}

}  // namespace gufo::hip::residual
