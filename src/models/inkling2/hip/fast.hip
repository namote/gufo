// Fast kernels for Inkling 2 Mini. See fast.hpp.
// MIT. Ported from ext/lab (kern.h, kern2.h, attn/attn_kernels.h of this
// repository).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "src/kernels/rocm/attention/relative.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/kv/kvarn_layout.hpp"
#include "src/kernels/rocm/kv/normalized_store.hpp"
#include "src/kernels/rocm/moe/combine.hpp"
#include "src/kernels/rocm/moe/group.hpp"
#include "src/kernels/rocm/moe/half_product.hpp"
#include "src/kernels/rocm/moe/low_bit.hpp"
#include "src/kernels/rocm/moe/route.hpp"
#include "src/kernels/rocm/w8a8/residual_gemv.hpp"
#include "src/models/inkling2/hip/fast.hpp"

namespace gufo::models::inkling2::fast {
namespace {
namespace moe = ::gufo::hip::moe;
namespace q8 = ::gufo::hip::w8a8;

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, 32);
  return v;
}
// One wave = one row of a tiny matrix (K = 2304, F32 / F16 / BF16) against NB
// un-quantised input vectors.
template<int NB>
__device__ __forceinline__ void tiny_row(const ProjSpec& P,
                                         const float* __restrict__ x, int row,
                                         int lane, int b0, int nvalid,
                                         int ldx) {
  int m = 0;
  while (m < P.tn - 1 && row >= P.trows[m]) {
    row -= P.trows[m];
    ++m;
  }
  if (row >= P.trows[m])
    return;
  const int k = 2304;
  const float* xv = x + size_t(P.tin[m]) * k;
  auto project = [&](const auto* base) {
    float acc[NB];
    ::gufo::hip::gemm::RowDots(base + size_t(row) * k, xv, k, ldx, nvalid, acc);
    if (!lane)
      for (int i = 0; i < nvalid; ++i)
        P.ty[m][size_t(b0 + i) * P.tys[m] + row] = acc[i];
  };
  if (P.ttype[m] == 0)
    project(static_cast<const float*>(P.tw[m]));
  else if (P.ttype[m] == 1)
    project(static_cast<const __half*>(P.tw[m]));
  else
    project(static_cast<const hip_bfloat16*>(P.tw[m]));
}

struct OutputTile {
  static constexpr int kProducts = 1;
  unsigned tokens;
  const uint8_t* weights;
  __device__ const uint8_t* Weights(unsigned) const { return weights; }
  __device__ unsigned InputToken(unsigned t) const { return t; }
  int rows, input;
  float* out;
  int stride;
  float softcap;
  __device__ void Store(unsigned t, unsigned r, float v) const {
    out[std::size_t{t} * stride + r] =
        softcap > 0 ? softcap * tanhf(v / softcap) : v;
  }
};

struct ProjectionTiles {
  ProjSpec p;
  unsigned k;
  float* out;
  int ldy;
  float softcap;
  int prefix_tiles;
  unsigned tokens;
  const float* raw = nullptr;
  unsigned raw_stride = 0;

  __device__ OutputTile operator()(unsigned block) const {
    block -= prefix_tiles;
    unsigned first = 0;
    int i = 0;
    while (i + 1 < p.n && block >= (unsigned(p.m[i]) + 15) / 16) {
      block -= (unsigned(p.m[i]) + 15) / 16;
      first += p.m[i++];
    }
    const unsigned row = block * 16;
    const auto* w =
        static_cast<const uint8_t*>(p.w[i]) + std::size_t{row} * (k / 32) * 34;
    return {
        tokens, w,      min(16, p.m[i] - int(row)), p.in[i], out + first + row,
        ldy,    softcap};
  }

  template<int Tokens>
  __device__ bool RunAux(unsigned block, unsigned token, unsigned tokens,
                         const float* x, unsigned stride) const {
    if (block >= unsigned(prefix_tiles))
      return false;
    tiny_row<Tokens>(p, x + std::size_t{token} * stride,
                     block * 8 + threadIdx.x / 32, threadIdx.x % 32, token,
                     min(unsigned(Tokens), tokens - token), stride);
    return true;
  }

  __device__ bool RunTileAux(unsigned block, unsigned token) const {
    return RunAux<16>(block, token, tokens, raw, raw_stride);
  }
  unsigned Count() const {
    unsigned count = 0;
    for (int i = 0; i < p.n; ++i)
      count += (p.m[i] + 15) / 16;
    return count;
  }
};

// ---------------- small ops ----------------
__device__ __forceinline__ float block_sum(float v, float* red /*[32]*/) {
  const int wid = threadIdx.x / 32, lane = threadIdx.x % 32,
            nw = blockDim.x / 32;
  v = wsum(v);
  __syncthreads();
  if (lane == 0)
    red[wid] = v;
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < nw; ++i)
    t += red[i];
  return t;
}

__device__ float CombinedInput(const ConvResidArgs& a, int row, int c) {
  const unsigned slots = max(a.nsum, 1);
  float sum[1];
  moe::CombineRow<1>(a.x + size_t(row) * slots * 2304 + c, nullptr, slots, 2304,
                     sum);
  return sum[0];
}
// post-conv + residual: out = (x + w . history) * scale; block: blk = cur, cur
// = out; else cur += out.
__device__ __forceinline__ void conv_resid_elem(const ConvResidArgs& a, int c,
                                                int tok = 0) {
  const size_t to = (size_t)tok * 2304;
  float* st = a.slot[tok * 48].conv + (size_t)a.conv_off * 3 + (size_t)c * 3;
  auto input = [&](int r) { return CombinedInput(a, r, c); };
  const float xc = input(tok);
  float xin[4] = {st[0], st[1], st[2], xc};
  if (a.cap) {
    const int j = a.ri ? a.ri[tok] : tok;  // rows of this session before tok
    for (int l = 1; l <= 3 && l <= j; ++l)
      xin[3 - l] = input(tok - l);
    if (j < 3)
      for (int l = j + 1; l <= 3; ++l)
        xin[3 - l] = st[3 - l + j];
    a.cap[(size_t)tok * 6656 + a.conv_off + c] = xc;
  }
  float y = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    y += a.w[(size_t)c * 4 + i] * xin[i];
  if (!a.cap) {
    st[0] = xin[1];
    st[1] = xin[2];
    st[2] = xin[3];
  }
  const float o = (xin[3] + y) * a.scale;
  const float cv = a.cur[to + c];
  if (a.blk) {
    a.blk[to + c] = cv;
    a.cur[to + c] = o;
  } else {
    a.cur[to + c] = cv + o;
  }
}
// The same for a whole 512-thread block (k_mix prologue): every load of the 5
// elements per thread is issued before the first one is consumed, instead of
// one dependent chain per element.
__device__ __forceinline__ void conv_resid_block(const ConvResidArgs& a,
                                                 int tok) {
  constexpr int R = 4;  // 2304 / 576 = 4 exact
  const size_t to = (size_t)tok * 2304;
  const SlotEntry* sl = a.slot + tok * 48;
  float xin[R][4], wv[R][4], cv[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int c = threadIdx.x + r * 576;
    const float* st = sl->conv + (size_t)a.conv_off * 3 + (size_t)c * 3;
    xin[r][0] = st[0];
    xin[r][1] = st[1];
    xin[r][2] = st[2];
    auto input = [&](int row) { return CombinedInput(a, row, c); };
    const float xc = input(tok);
    xin[r][3] = xc;
    if (a.cap) {
      const int j = a.ri ? a.ri[tok] : tok;
      for (int l = 1; l <= 3 && l <= j; ++l)
        xin[r][3 - l] = input(tok - l);
      if (j < 3)
        for (int l = j + 1; l <= 3; ++l)
          xin[r][3 - l] = st[3 - l + j];
      a.cap[(size_t)tok * 6656 + a.conv_off + c] = xc;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
      wv[r][i] = a.w[(size_t)c * 4 + i];
    cv[r] = a.cur[to + c];
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int c = threadIdx.x + r * 576;
    float* st = sl->conv + (size_t)a.conv_off * 3 + (size_t)c * 3;
    float y = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      y += wv[r][i] * xin[r][i];
    if (!a.cap) {
      st[0] = xin[r][1];
      st[1] = xin[r][2];
      st[2] = xin[r][3];
    }
    const float o = (xin[r][3] + y) * a.scale;
    if (a.blk) {
      a.blk[to + c] = cv[r];
      a.cur[to + c] = o;
    } else {
      a.cur[to + c] = cv[r] + o;
    }
  }
}
__global__ void __launch_bounds__(256) k_conv_resid(ConvResidArgs a) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c < 2304)
    conv_resid_elem(a, c, blockIdx.z);
}

// Attention-residual mix, one block (18 waves = 576 threads = 2304/4) per query
// row. Optional prologue: the previous op's post-conv + residual (single-row
// jobs); optional epilogue: RMS norm with weights.
__global__ void __launch_bounds__(576) k_mix(MixJob j, float eps) {
  __shared__ float sc[8], coef[8], red[18];
  const int q = blockIdx.x, tok = blockIdx.y, wave = threadIdx.x / 32,
            lane = threadIdx.x % 32;
  const size_t toff = (size_t)tok * 2304;
  if (j.has_cr) {
    conv_resid_block(j.cr, tok);
    __syncthreads();
  }
  const float* qv = j.query + (size_t)q * 2304;
  if (wave < j.n) {
    const float4* xp = (const float4*)(j.st[wave] + toff);
    const float4* qp = (const float4*)qv;
    float ss = 0.f, d = 0.f;
#pragma unroll
    for (int i = 0; i < 18; ++i) {
      const float4 x = xp[lane + 32 * i], y = qp[lane + 32 * i];
      ss += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
      d += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
    }
    ss = wsum(ss);
    d = wsum(d);
    if (lane == 0) {
      const float inv = rsqrtf(ss * (1.0f / 2304.0f) + eps);
      sc[wave] = d * inv * 0.020833333f;  // 1/sqrt(2304) = 1/48
      coef[wave] = inv;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = -INFINITY;
    for (int i = 0; i < j.n; ++i)
      m = fmaxf(m, sc[i]);
    float z = 0.f;
    for (int i = 0; i < j.n; ++i) {
      sc[i] = expf(sc[i] - m);
      z += sc[i];
    }
    for (int i = 0; i < j.n; ++i)
      sc[i] = sc[i] / z * coef[i];
  }
  __syncthreads();
  const int i = threadIdx.x;
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int k = 0; k < j.n; ++k) {
    const float4 x = ((const float4*)(j.st[k] + toff))[i];
    a.x += sc[k] * x.x;
    a.y += sc[k] * x.y;
    a.z += sc[k] * x.z;
    a.w += sc[k] * x.w;
  }
  float scale = 1.0f;
  const float* nw = q < 4 ? j.nw[q] : nullptr;  // up to 4 normed queries
  if (nw) {
    float ssq = wsum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w);
    if (lane == 0)
      red[wave] = ssq;
    __syncthreads();
    float t = 0.f;
    for (int k = 0; k < 18; ++k)
      t += red[k];
    scale = rsqrtf(t * (1.0f / 2304.0f) + eps);
  }
  float4 o = a;
  if (nw) {
    const float4 w = ((const float4*)nw)[i];
    o.x *= scale * w.x;
    o.y *= scale * w.y;
    o.z *= scale * w.z;
    o.w *= scale * w.w;
  }
  float* ob = q < 4 && j.outq[q] ? j.outq[q] + toff
                                 : j.out +
                                       (j.ostride ? (size_t)tok * j.ostride
                                                  : (size_t)tok * j.nq * 2304) +
                                       (size_t)q * 2304;
  ((float4*)ob)[i] = o;
  if (q < 4 && j.outh[q]) {
    _Float16* hb = static_cast<_Float16*>(j.outh[q]) + toff + 4 * i;
    hb[0] = (_Float16)o.x;
    hb[1] = (_Float16)o.y;
    hb[2] = (_Float16)o.z;
    hb[3] = (_Float16)o.w;
  }
}

struct NormP {
  NormJobs j;
};
__device__ __forceinline__ void rms_job(const NormJobs& j, int r, int tk,
                                        float eps, float* red /*[32]*/) {
  const float* x = j.x[r] + (size_t)tk * j.xs[r];
  const float* w = j.w[r];
  float* o = j.out[r] + (size_t)tk * j.os[r];
  // 256 threads (both launches): element i = threadIdx.x + 256 t, the
  // loads issued together, each thread's sum in t order
  float v[9], ss = 0.f;
#pragma unroll
  for (int t = 0; t < 9; ++t)
    v[t] = x[threadIdx.x + 256 * t];
#pragma unroll
  for (int t = 0; t < 9; ++t)
    ss = __fmaf_rn(v[t], v[t], ss);
  const float tot = block_sum(ss, red);
  const float inv = rsqrtf(tot * (1.0f / 2304.0f) + eps);
#pragma unroll
  for (int t = 0; t < 9; ++t) {
    const int i = threadIdx.x + 256 * t;
    o[i] = v[t] * inv * (w ? w[i] : 1.0f);
  }
}
__global__ void __launch_bounds__(256) k_rms(NormJobs j, float eps) {
  __shared__ float red[32];
  rms_job(j, blockIdx.x, blockIdx.y, eps, red);
}

// Loop controller gate: g64[row] = down[row] . [x/rms(x); msg/rms(msg)]. One
// block per (row, stream).
__device__ __forceinline__ float4
ld4w(const void* base, size_t i4,
     bool h) {  // 4 weights starting at element 4*i4
  if (!h)
    return ((const float4*)base)[i4];
  // BF16 copies of BF16-exact F32 weights: widening is a shift, so the values
  // are the file's.
  const uint2 u = ((const uint2*)base)[i4];
  return make_float4(
      __uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
      __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
}
template<bool H>
__global__ void __launch_bounds__(256) k_ctl_gate(CtlJobs j, float eps) {
  __shared__ float red[4][8];
  const int row = blockIdx.x, s = blockIdx.y, tk = blockIdx.z;
  const float4* x = (const float4*)(j.x[s] + (size_t)tk * j.xs[s]);
  const float4* m = (const float4*)(j.msg[s] + (size_t)tk * j.ms[s]);
  const size_t drow =
      (size_t)row * 1152;  // 4608 / 4 groups of four weights per row
  float sx = 0.f, sm = 0.f, dx = 0.f, dm = 0.f;
  for (int i = threadIdx.x; i < 576; i += blockDim.x) {
    const float4 xv = x[i], mv = m[i], d0 = ld4w(j.down[s], drow + i, H),
                 d1 = ld4w(j.down[s], drow + 576 + i, H);
    sx += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    sm += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
    dx += d0.x * xv.x + d0.y * xv.y + d0.z * xv.z + d0.w * xv.w;
    dm += d1.x * mv.x + d1.y * mv.y + d1.z * mv.z + d1.w * mv.w;
  }
  sx = wsum(sx);
  sm = wsum(sm);
  dx = wsum(dx);
  dm = wsum(dm);
  const int wid = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (lane == 0) {
    red[0][wid] = sx;
    red[1][wid] = sm;
    red[2][wid] = dx;
    red[3][wid] = dm;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    for (int w = 0; w < 8; ++w)
      for (int k = 0; k < 4; ++k)
        t[k] += red[k][w];
    j.g64[s][(size_t)tk * j.gs[s] + row] =
        t[2] * rsqrtf(t[0] * (1.0f / 2304.0f) + eps) +
        t[3] * rsqrtf(t[1] * (1.0f / 2304.0f) + eps);
  }
}
template<bool H>
__device__ __forceinline__ void ctl_apply_elem(const CtlJobs& j, int i, int s,
                                               int tk) {
  const float4* g = (const float4*)(j.g64[s] + (size_t)tk * j.gs[s]);
  float ga = 0.f, fo = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const size_t woff = H ? ((size_t)k * 2304 + i) : ((size_t)i * 16 + k);
    const float4 gv = g[k], a = ld4w(j.gain[s], woff, H),
                 b = ld4w(j.forget[s], woff, H);
    ga += a.x * gv.x + a.y * gv.y + a.z * gv.z + a.w * gv.w;
    fo += b.x * gv.x + b.y * gv.y + b.z * gv.z + b.w * gv.w;
  }
  const float cv = j.x[s][(size_t)tk * j.xs[s] + i];
  j.out[s][(size_t)tk * j.os[s] + i] =
      cv - tanhf(fo) * cv + tanhf(ga) * j.msg[s][(size_t)tk * j.ms[s] + i];
}
// ctl_apply_elem, then (last block of a stream and token) k_rms of norm job s.
template<bool H>
__global__ void __launch_bounds__(256)
    k_ctl_apply_rms(CtlJobs j, NormJobs nj, unsigned* cnt, float eps) {
  __shared__ float red[32];
  __shared__ unsigned last;
  const int i = blockIdx.x * 256 + threadIdx.x, s = blockIdx.y, tk = blockIdx.z;
  if (i < 2304)
    ctl_apply_elem<H>(j, i, s, tk);
  __threadfence();
  __syncthreads();
  unsigned* c = cnt + (size_t)tk * 4 + s;
  if (threadIdx.x == 0)
    last = atomicAdd(c, 1u) == gridDim.x - 1;
  __syncthreads();
  if (!last)
    return;
  __threadfence();
  if (threadIdx.x == 0)
    *c = 0;
  rms_job(nj, s, tk, eps, red);
}

// y[r] = W[r] . x for a few small matrices (K = 2304). One wave per row.
struct TinyBanks {
  TinyJobs jobs;
  template<unsigned Tokens>
  __device__ void Project(unsigned row, unsigned token, unsigned count,
                          unsigned k) const {
    int i = 0;
    while (row >= unsigned(jobs.rows[i]))
      row -= jobs.rows[i++];
    const auto* x = jobs.x[i] + size_t(token) * jobs.xs[i];
    auto run = [&](const auto* base) {
      float sums[Tokens];
      ::gufo::hip::gemm::RowDots(base + size_t(row) * k, x, k, jobs.xs[i],
                                 count, sums);
      if (threadIdx.x % 32 == 0)
        for (unsigned j = 0; j < count; ++j)
          jobs.y[i][(size_t(token) + j) * jobs.ys[i] + row] = sums[j];
    };
    if (jobs.type[i] == 0)
      run(static_cast<const float*>(jobs.w[i]));
    else if (jobs.type[i] == 1)
      run(static_cast<const __half*>(jobs.w[i]));
    else
      run(static_cast<const hip_bfloat16*>(jobs.w[i]));
  }
};

// ---------------- prefill: tiled SIMT kernels for the skinny F32/BF16 matrices
// ---------------- out[t][r] = sum_k W[r][k] * in[t][k] with the input read
// from up to two segments (x, msg), each RMS-normalised per token when `rms`.
struct GateP {
  const float* x;
  int ldx;
  const float* msg;
  int ldm;
  const void* W;
  int ldw;
  int k1, k2, rms;
  float* out;
  int ldo;
  int rows;  // valid output rows of the tile range (<= 64 per tile; 0 = all)
  const float* inv2 = nullptr;  // precomputed per-token msg inverse RMS
  const float* inv1 = nullptr;  // precomputed per-token x inverse RMS
  int half = 0;                 // 1: BF16 weights (exact F32 high 16 bits)
};
struct GateJobs {
  GateP j[3];
};

__device__ __forceinline__ float4 load_w4(const void* W, size_t off, int half) {
  if (!half)
    return *(const float4*)(static_cast<const float*>(W) + off);
  const uint2 u = *(const uint2*)(static_cast<const uint16_t*>(W) + off);
  return make_float4(
      __uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
      __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
}

// Register-tiled: a block computes 64 tokens x 64 rows, each thread 4 x 4 of
// them (rows tr + 16i, tokens tt + 16j), accumulating k in ascending order.
__global__ void __launch_bounds__(256)
    k_gate_p64(GateJobs jobs, int T, float eps) {
  const GateP& p = jobs.j[blockIdx.z];
  __shared__ float Wt[64][33];
  __shared__ float xs[64][33];
  __shared__ float inv[2][64];
  const int tid = threadIdx.x, t0 = blockIdx.x * 64, r0 = blockIdx.y * 64;
  const int wave = tid / 32, lane = tid % 32;
  for (int q = 0; q < 8; ++q) {
    const int tk = wave * 8 + q;
    const int t = min(t0 + tk, T - 1);
    float s1 = 1.f, s2 = 1.f;
    if (p.rms) {
      float a = 0.f, b = 0.f;
      if (!p.inv1)
        for (int i = lane; i < p.k1; i += 32) {
          float v = p.x[(size_t)t * p.ldx + i];
          a += v * v;
        }
      if (!p.inv2)
        for (int i = lane; i < p.k2; i += 32) {
          float v = p.msg[(size_t)t * p.ldm + i];
          b += v * v;
        }
      a = wsum(a);
      b = wsum(b);
      s1 = p.inv1 ? p.inv1[t] : rsqrtf(a / p.k1 + eps);
      s2 = p.inv2 ? p.inv2[t] : p.k2 ? rsqrtf(b / p.k2 + eps) : 1.f;
    }
    if (lane == 0) {
      inv[0][tk] = s1;
      inv[1][tk] = s2;
    }
  }
  const int tr = tid & 15, tt = tid >> 4;
  float acc[4][4] = {};
  const int ktot = p.k1 + p.k2;
  for (int kc = 0; kc < ktot; kc += 32) {
    __syncthreads();
    for (int i = tid; i < 64 * 8; i += 256) {
      const int row = i >> 3, c4 = i & 7;
      const float4 v =
          load_w4(p.W, (size_t)(r0 + row) * p.ldw + kc + c4 * 4, p.half);
      Wt[row][c4 * 4] = v.x;
      Wt[row][c4 * 4 + 1] = v.y;
      Wt[row][c4 * 4 + 2] = v.z;
      Wt[row][c4 * 4 + 3] = v.w;
    }
    const bool seg2 = kc >= p.k1;
    const float* src = seg2 ? p.msg : p.x;
    const int ld = seg2 ? p.ldm : p.ldx, kk = seg2 ? kc - p.k1 : kc;
    for (int i = tid; i < 64 * 8; i += 256) {
      const int tk = i >> 3, c4 = i & 7;
      const int t = min(t0 + tk, T - 1);
      const float4 v = *(const float4*)(src + (size_t)t * ld + kk + c4 * 4);
      const float sc = inv[seg2 ? 1 : 0][tk];
      xs[tk][c4 * 4] = v.x * sc;
      xs[tk][c4 * 4 + 1] = v.y * sc;
      xs[tk][c4 * 4 + 2] = v.z * sc;
      xs[tk][c4 * 4 + 3] = v.w * sc;
    }
    __syncthreads();
#pragma unroll 4
    for (int k = 0; k < 32; ++k) {
      float w[4], x[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        w[i] = Wt[tr + 16 * i][k];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        x[j] = xs[tt + 16 * j][k];
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[i][j] += w[i] * x[j];
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r0 + tr + 16 * i;
    if (p.rows && r >= p.rows)
      continue;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int t = t0 + tt + 16 * j;
      if (t < T)
        p.out[(size_t)t * p.ldo + r] = acc[i][j];
    }
  }
}

// Same products as k_gate_p64 (every output accumulates k in ascending order
// with the same fused multiply-adds, inputs scaled by the same inverse RMS), so
// the results are identical. Faster: a thread keeps TT/16 tokens x RB/16 rows
// and reads each operand as a float4 along k from LDS (one read per four
// k-steps instead of four), the next 32-k chunk is fetched into registers
// while the current one is consumed from the other LDS buffer (one barrier per
// chunk).
template<int TT, int RB>
__global__ void __launch_bounds__(256)
    k_gate_v2(GateJobs jobs, int T, float eps) {
  constexpr int KC = 32, LS = KC + 4, NT = TT / 16, NR = RB / 16;
  // float4 loads per thread and chunk (XL = 1 with TT = 16: half the threads)
  constexpr int WL = RB * KC / 4 / 256,
                XL = TT * KC / 4 >= 256 ? TT * KC / 4 / 256 : 1;
  static_assert(WL >= 1, "tile too small");
  const GateP& p = jobs.j[blockIdx.z];
  __shared__ float Ws[2][RB * LS];
  __shared__ float Xs[2][TT * LS];
  __shared__ float inv[2][TT];
  const int tid = threadIdx.x, t0 = blockIdx.x * TT, r0 = blockIdx.y * RB;
  const int wave = tid / 32, lane = tid % 32;
  {
    constexpr int TW = TT / 8;
    for (int q = 0; q < TW; ++q) {
      const int tk = wave * TW + q;
      const int t = min(t0 + tk, T - 1);
      float s1 = 1.f, s2 = 1.f;
      if (p.rms) {
        float a = 0.f, b = 0.f;
        if (!p.inv1) {
          const float* xr = p.x + (size_t)t * p.ldx;
          for (int i = lane; i < p.k1; i += 32) {
            const float v = xr[i];
            a += v * v;
          }
        }
        if (!p.inv2) {
          const float* mr = p.msg + (size_t)t * p.ldm;
          for (int i = lane; i < p.k2; i += 32) {
            const float v = mr[i];
            b += v * v;
          }
        }
        const float sa = wsum(a), sb = wsum(b);
        s1 = p.inv1 ? p.inv1[t] : rsqrtf(sa / p.k1 + eps);
        s2 = p.inv2 ? p.inv2[t] : p.k2 ? rsqrtf(sb / p.k2 + eps) : 1.f;
      }
      if (lane == 0) {
        inv[0][tk] = s1;
        inv[1][tk] = s2;
      }
    }
  }
  __syncthreads();
  const int ktot = p.k1 + p.k2, nc = ktot / KC;
  float4 wr[WL], xv[XL];
  auto gload = [&](int c) {
    const int kc = c * KC;
#pragma unroll
    for (int m = 0; m < WL; ++m) {
      const int i = tid + 256 * m, row = i >> 3, c4 = i & 7;
      wr[m] = load_w4(p.W, (size_t)(r0 + row) * p.ldw + kc + c4 * 4, p.half);
    }
    const bool seg2 = kc >= p.k1;
    const float* src = seg2 ? p.msg : p.x;
    const int ld = seg2 ? p.ldm : p.ldx, kk = seg2 ? kc - p.k1 : kc;
#pragma unroll
    for (int m = 0; m < XL; ++m) {
      const int i = tid + 256 * m, tk = i >> 3, c4 = i & 7;
      const int t = min(t0 + min(tk, TT - 1), T - 1);
      xv[m] = *(const float4*)(src + (size_t)t * ld + kk + c4 * 4);
    }
  };
  auto sstore = [&](int c, int buf) {
    const bool seg2 = c * KC >= p.k1;
#pragma unroll
    for (int m = 0; m < WL; ++m) {
      const int i = tid + 256 * m, row = i >> 3, c4 = i & 7;
      *(float4*)&Ws[buf][row * LS + c4 * 4] = wr[m];
    }
#pragma unroll
    for (int m = 0; m < XL; ++m) {
      const int i = tid + 256 * m, tk = i >> 3, c4 = i & 7;
      if (tk >= TT)
        break;
      const float sc = inv[seg2 ? 1 : 0][tk];
      float4 v = xv[m];
      v.x = v.x * sc;
      v.y = v.y * sc;
      v.z = v.z * sc;
      v.w = v.w * sc;
      *(float4*)&Xs[buf][tk * LS + c4 * 4] = v;
    }
  };
  const int tr = tid & 15, tt = tid >> 4;
  float acc[NR][NT];
#pragma unroll
  for (int i = 0; i < NR; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
      acc[i][j] = 0.f;
  gload(0);
  sstore(0, 0);
  __syncthreads();
  for (int c = 0; c < nc; ++c) {
    const int buf = c & 1;
    if (c + 1 < nc)
      gload(c + 1);
    const float* wb = Ws[buf];
    const float* xb = Xs[buf];
#pragma unroll 2
    for (int k4 = 0; k4 < KC; k4 += 4) {
      float4 w4[NR], x4[NT];
#pragma unroll
      for (int i = 0; i < NR; ++i)
        w4[i] = *(const float4*)&wb[(tr + 16 * i) * LS + k4];
#pragma unroll
      for (int j = 0; j < NT; ++j)
        x4[j] = *(const float4*)&xb[(tt + 16 * j) * LS + k4];
#pragma unroll
      for (int i = 0; i < NR; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
          acc[i][j] += w4[i].x * x4[j].x;
#pragma unroll
      for (int i = 0; i < NR; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
          acc[i][j] += w4[i].y * x4[j].y;
#pragma unroll
      for (int i = 0; i < NR; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
          acc[i][j] += w4[i].z * x4[j].z;
#pragma unroll
      for (int i = 0; i < NR; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
          acc[i][j] += w4[i].w * x4[j].w;
    }
    if (c + 1 < nc)
      sstore(c + 1, buf ^ 1);
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < NR; ++i) {
    const int r = r0 + tr + 16 * i;
    if (p.rows && r >= p.rows)
      continue;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int t = t0 + tt + 16 * j;
      if (t < T)
        p.out[(size_t)t * p.ldo + r] = acc[i][j];
    }
  }
}

// Register-tiled over 64 tokens x 64 channels (each thread 4 x 4) in ascending
// k order (2 chunks of 32 k so LDS stays <= 28 KiB -> >= 2 blocks/CU; BF16
// weights stored as uint16 in LDS -> 18 KiB).
template<bool H>
struct CtlWType {
  using T = float;
};
template<>
struct CtlWType<true> {
  using T = uint16_t;
};

template<bool H>
__global__ void __launch_bounds__(256) k_ctl_apply_v4(CtlPJobs jobs, int T) {
  constexpr int LS = 36;
  const CtlPJob& p = jobs.j[blockIdx.z];
  using WT = typename CtlWType<H>::T;
  __shared__ __attribute__((aligned(16))) WT wg[64 * LS], wf[64 * LS];
  __shared__ __attribute__((aligned(16))) float gs[64 * LS];
  const int tid = threadIdx.x, t0 = blockIdx.y * 64, c0 = blockIdx.x * 64;
  const int tr = tid & 15, tt = tid >> 4;
  float ga[4][4] = {}, fo[4][4] = {};
  for (int k0 = 0; k0 < 64; k0 += 32) {
    if (k0 > 0)
      __syncthreads();
    for (int i = tid; i < 64 * 8; i += 256) {
      const int row = i >> 3, c4 = i & 7;
      const size_t woff = (size_t)(c0 + row) * 64 + k0 + c4 * 4;
      if constexpr (H) {
        *(uint2*)&wg[row * LS + c4 * 4] =
            *(const uint2*)(static_cast<const uint16_t*>(p.gain) + woff);
        *(uint2*)&wf[row * LS + c4 * 4] =
            *(const uint2*)(static_cast<const uint16_t*>(p.forget) + woff);
      } else {
        *(float4*)&wg[row * LS + c4 * 4] =
            *(const float4*)(static_cast<const float*>(p.gain) + woff);
        *(float4*)&wf[row * LS + c4 * 4] =
            *(const float4*)(static_cast<const float*>(p.forget) + woff);
      }
      const int t = min(t0 + row, T - 1);
      *(float4*)&gs[row * LS + c4 * 4] =
          *(const float4*)(p.g64 + (size_t)t * 64 + k0 + c4 * 4);
    }
    __syncthreads();
#pragma unroll 2
    for (int k4 = 0; k4 < 32; k4 += 4) {
      float4 a[4], b[4], g[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if constexpr (H) {
          const uint2 ug = *(const uint2*)&wg[(tr + 16 * i) * LS + k4];
          const uint2 uf = *(const uint2*)&wf[(tr + 16 * i) * LS + k4];
          a[i] = make_float4(
              __uint_as_float(ug.x << 16), __uint_as_float(ug.x & 0xFFFF0000u),
              __uint_as_float(ug.y << 16), __uint_as_float(ug.y & 0xFFFF0000u));
          b[i] = make_float4(
              __uint_as_float(uf.x << 16), __uint_as_float(uf.x & 0xFFFF0000u),
              __uint_as_float(uf.y << 16), __uint_as_float(uf.y & 0xFFFF0000u));
        } else {
          a[i] = *(const float4*)&wg[(tr + 16 * i) * LS + k4];
          b[i] = *(const float4*)&wf[(tr + 16 * i) * LS + k4];
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
        g[j] = *(const float4*)&gs[(tt + 16 * j) * LS + k4];
#define CTL_STEP(F)                                   \
  _Pragma("unroll") for (int i = 0; i < 4; ++i)       \
      _Pragma("unroll") for (int j = 0; j < 4; ++j) { \
    ga[i][j] += a[i].F * g[j].F;                      \
    fo[i][j] += b[i].F * g[j].F;                      \
  }
      CTL_STEP(x)
      CTL_STEP(y)
      CTL_STEP(z)
      CTL_STEP(w)
#undef CTL_STEP
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int t = t0 + tt + 16 * j;
    if (t >= T)
      continue;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = c0 + tr + 16 * i;
      const float cv = p.x[(size_t)t * p.ldx + c];
      const float mv = p.msg[(size_t)t * p.ldm + c];
      p.out[(size_t)t * 2304 + c] =
          cv - tanhf(fo[i][j]) * cv + tanhf(ga[i][j]) * mv;
    }
  }
}

// k_ctl_apply_v4<true> followed by hip::RmsNorm of each controlled row, in
// one pass: a block takes R tokens of one job and all 2304 channels, thread
// tid the channels tid + 256 m (m = 0..8) as rmsnorm_k does. Each output
// accumulates k = 0..63 in ascending order with the same products, the row's
// squares are summed per thread in m order, then per wave and over the eight
// waves as rmsnorm_k sums them, so the values are identical. The un-normalised
// rows are not written.
template<int R>
__global__ void __launch_bounds__(256)
    k_ctl_apply_norm(CtlPJobs jobs, int T, float eps) {
  // The jobs of a token block are consecutive blocks (they share x rows).
  const CtlPJob& p = jobs.j[blockIdx.x % jobs.n];
  const int tid = threadIdx.x, t0 = (blockIdx.x / jobs.n) * R;
  const uint16_t* gw = static_cast<const uint16_t*>(p.gain4);
  const uint16_t* fw = static_cast<const uint16_t*>(p.forget4);
  __shared__ float red[R][8];
  float ga[R][9], fo[R][9];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int m = 0; m < 9; ++m)
      ga[r][m] = fo[r][m] = 0.f;
  int tr[R];
#pragma unroll
  for (int r = 0; r < R; ++r)
    tr[r] = min(t0 + r, T - 1);
  for (int k4 = 0; k4 < 64; k4 += 4) {
    float4 g[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
      g[r] = *(const float4*)(p.g64 + (size_t)tr[r] * 64 + k4);
#pragma unroll
    for (int m = 0; m < 9; ++m) {
      const size_t woff = ((size_t)(k4 >> 2) * 2304 + tid + 256 * m) * 4;
      const uint2 ug = *(const uint2*)(gw + woff);
      const uint2 uf = *(const uint2*)(fw + woff);
      const float4 a = make_float4(
          __uint_as_float(ug.x << 16), __uint_as_float(ug.x & 0xFFFF0000u),
          __uint_as_float(ug.y << 16), __uint_as_float(ug.y & 0xFFFF0000u));
      const float4 b = make_float4(
          __uint_as_float(uf.x << 16), __uint_as_float(uf.x & 0xFFFF0000u),
          __uint_as_float(uf.y << 16), __uint_as_float(uf.y & 0xFFFF0000u));
#pragma unroll
      for (int r = 0; r < R; ++r) {
        ga[r][m] = __fmaf_rn(a.x, g[r].x, ga[r][m]);
        fo[r][m] = __fmaf_rn(b.x, g[r].x, fo[r][m]);
        ga[r][m] = __fmaf_rn(a.y, g[r].y, ga[r][m]);
        fo[r][m] = __fmaf_rn(b.y, g[r].y, fo[r][m]);
        ga[r][m] = __fmaf_rn(a.z, g[r].z, ga[r][m]);
        fo[r][m] = __fmaf_rn(b.z, g[r].z, fo[r][m]);
        ga[r][m] = __fmaf_rn(a.w, g[r].w, ga[r][m]);
        fo[r][m] = __fmaf_rn(b.w, g[r].w, fo[r][m]);
      }
    }
  }
  const int wave = tid >> 5, lane = tid & 31;
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float ss = 0.f;
#pragma unroll
    for (int m = 0; m < 9; ++m) {
      const int c = tid + 256 * m;
      const float cv = p.x[(size_t)tr[r] * p.ldx + c];
      const float mv = p.msg[(size_t)tr[r] * p.ldm + c];
      const float o = cv - tanhf(fo[r][m]) * cv + tanhf(ga[r][m]) * mv;
      ga[r][m] = o;
      ss = __fmaf_rn(o, o, ss);
    }
    ss = wsum(ss);
    if (lane == 0)
      red[r][wave] = ss;
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if (t0 + r >= T)
      break;
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      tot += red[r][i];
    const float inv = rsqrtf(tot / 2304.f + eps);
    float* orow = p.nout ? p.nout + (size_t)(t0 + r) * 2304 : nullptr;
    _Float16* hrow = static_cast<_Float16*>(p.nout16) + (size_t)(t0 + r) * 2304;
#pragma unroll
    for (int m = 0; m < 9; ++m) {
      const int c = tid + 256 * m;
      const float o = ga[r][m] * inv * p.nw[c];
      if (orow)
        orow[c] = o;
      hrow[c] = (_Float16)o;
    }
  }
}

namespace ia {
constexpr int HD = 128, NH = 24, NKV = 8, RD = 16, CELL = NKV * HD;
constexpr gufo::hip::kv::ConvCacheShape cache_shape{NKV, HD, 48, 6656};
constexpr gufo::hip::attention::RelativeShape shape{NH, NKV, 1024, 48, 12};
__device__ float tau_of(int pos, float floor, float alpha) {
  return 1.F + alpha * logf(fmaxf(1.F, (pos + 1.F) / floor));
}
}  // namespace ia

__global__ void k_cvt_f16(const float* __restrict__ x, _Float16* __restrict__ h,
                          size_t n) {
  size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i + 3 < n) {
    float4 v = *(const float4*)(x + i);
    h[i] = (_Float16)v.x;
    h[i + 1] = (_Float16)v.y;
    h[i + 2] = (_Float16)v.z;
    h[i + 3] = (_Float16)v.w;
  } else {
    for (; i < n; ++i)
      h[i] = (_Float16)x[i];
  }
}

// ---------------- prefill attention prologue / KV write / flash attention
// ----------------
__global__ __launch_bounds__(128) void k_qr_prep(
    const float* __restrict__ q, const float* __restrict__ r,
    const float* __restrict__ qscale, const float* __restrict__ rclip, int n,
    int pos0, int swa, float qk_thr, float r_thr, float tau_floor,
    float tau_alpha, __half* qn, float* rn) {
  using namespace ia;
  const int lane = threadIdx.x & 31, gw = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (gw >= n * NH)
    return;
  const int t = gw / NH, h = gw % NH;
  const float tau = swa ? 1.0f : tau_of(pos0 + t, tau_floor, tau_alpha);
  float4 x = ((const float4*)(q + (size_t)gw * HD))[lane];
  float4 s = ((const float4*)(qscale + h * HD))[lane];
  x.x *= s.x;
  x.y *= s.y;
  x.z *= s.z;
  x.w *= s.w;
  float ss = wsum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
  float sc =
      fminf(1.0f, qk_thr / (sqrtf(ss) + 1e-6f)) * tau * 0.08838834764831845f;
  __half2* qp = (__half2*)(qn + (size_t)gw * HD + lane * 4);
  qp[0] = __floats2half2_rn(x.x * sc, x.y * sc);
  qp[1] = __floats2half2_rn(x.z * sc, x.w * sc);
  float rv = 0.f;
  if (lane < RD)
    rv = r[(size_t)gw * RD + lane] * rclip[h * RD + lane];
  float rs = wsum(rv * rv);
  float rf = fminf(1.0f, r_thr / (sqrtf(rs) + 1e-6f)) * tau;
  if (lane < RD)
    rn[(size_t)gw * RD + lane] = rv * rf;
}

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 fast ") + what + ": " +
                             hipGetErrorString(e));
}

}  // namespace
// ---------------------------------------------------------------------------------------------
namespace {

int TinyBlockCount(const ProjSpec& p) {
  int rows = 0;
  for (int i = 0; i < p.tn; ++i)
    rows += p.trows[i];
  return (rows + 7) / 8;
}

void RawProjection(hipStream_t s, ProjectionTiles tiles, const float* x,
                   unsigned stride, unsigned tokens) {
  if (!tiles.k || tiles.k % 32)
    throw std::invalid_argument("Q8 rows require a multiple of 32 columns");
  tiles.tokens = tokens;
  const unsigned blocks = tiles.Count() + tiles.prefix_tiles;
  if (blocks == 0 || tokens == 0)
    return;
  auto run = [&]<int T>() {
    q8::ResidualGemv<T><<<dim3(blocks, (tokens + T - 1) / T), 256, 0, s>>>(
        tiles, q8::RawResidualInput{x, stride}, tiles.k);
  };
  if (tokens == 1)
    run.template operator()<1>();
  else if (tokens == 2)
    run.template operator()<2>();
  else
    run.template operator()<4>();
  Chk("Q8 residual GEMV");
}

void PackedProjection(hipStream_t s, const ProjectionTiles& tiles,
                      const void* qa, const float* qs, unsigned per,
                      unsigned tokens) {
  if (!tiles.k || tiles.k % 32)
    throw std::invalid_argument("Q8 rows require a multiple of 32 columns");
  const unsigned blocks = tiles.Count() + tiles.prefix_tiles;
  if (blocks == 0 || tokens == 0)
    return;
  const q8::ResidualRows input{static_cast<const q8::Words*>(qa), qs,
                               tiles.k / 16, per};
  q8::SplitQ8Gemm<8><<<dim3(blocks, (tokens + 15) / 16), 256, 0, s>>>(
      tiles, input, tokens, tiles.k);
  Chk("Q8 split GEMM");
}

ProjectionTiles OneMatrix(const void* weights, int rows, unsigned k, float* out,
                          float softcap) {
  ProjSpec p{};
  p.n = 1;
  p.m[0] = rows;
  p.w[0] = weights;
  return {p, k, out, rows, softcap, 0, 0};
}
}  // namespace

void ProjMulti(hipStream_t s, const ProjSpec& p, int k, const float* x,
               float* y, int nb, int ldx, int ldy) {
  RawProjection(s, {p, unsigned(k), y, ldy, 0, TinyBlockCount(p), 0}, x, ldx,
                nb);
}

void GemvQ8(hipStream_t s, int k, const void* w, const float* x, float* y,
            int m, float softcap, int nb) {
  RawProjection(s, OneMatrix(w, m, k, y, softcap), x, k, nb);
}

void Router(hipStream_t s, const void* w, const float* bias, const float* x,
            float* logit_ws, unsigned* counter, int* ids, float* wts,
            float rscale, int nb, int experts, int k, int used, bool half) {
  moe::ProjectSigmoidTopK(half ? moe::WeightType::kBF16 : moe::WeightType::kF32,
                          w, x, logit_ws, bias, ids, wts, nb, experts, k, used,
                          rscale, counter, s);
  Chk("router");
}

namespace {
moe::LowBit ExpertType(int fmt) {
  if (fmt == kFmtQ8)
    return moe::LowBit::Q8;
  if (fmt == kFmtNvfp4)
    return moe::LowBit::NVFP4;
  throw std::invalid_argument("unsupported expert type");
}
moe::PackedRows Packed(const MoeWs& ws) {
  return {ws.nitems, ws.item_e, ws.item_start, ws.item_n,
          ws.postok, ws.pair,   ws.posw};
}
void CheckRoute(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}
}  // namespace
void MoeGu(hipStream_t s, int fmt, const void* w, const float* escale,
           const float* x, ExpertMap map, float* a, int ff, int k, float beta,
           float lb) {
  moe::ResidualExperts(s, ExpertType(fmt), true, w, escale, map, {}, nullptr, a,
                       ff, k, x, beta, lb);
  Chk("expert gate/up");
}

void QuantRows(hipStream_t s, int k, const float* x, int per, int ldt, int nb,
               void* qa, float* qs) {
  if (k <= 0 || k % 32)
    throw std::invalid_argument("Q8 rows require a multiple of 32 columns");
  if (nb > 0 && per > 0) {
    q8::PackResidualRows<false><<<nb * per, 256, 0, s>>>(
        x, static_cast<q8::Words*>(qa), qs, k, per, ldt, 2);
    Chk("Q8 residual input packing");
  }
}

void ProjMma(hipStream_t s, const ProjSpec& p, int k, const void* qa,
             const float* qs, int per, float* y, int nb, int ldx, int ldy,
             const float* x) {
  PackedProjection(s,
                   {p, unsigned(k), y, ldy, 0, TinyBlockCount(p), unsigned(nb),
                    x, unsigned(ldx)},
                   qa, qs, per, nb);
}

void GemvMma(hipStream_t s, int k, const void* w, const void* qa,
             const float* qs, float* y, int m, float softcap, int nb) {
  PackedProjection(s, OneMatrix(w, m, k, y, softcap), qa, qs, 1, nb);
}

void MoeRouteGroup(hipStream_t s, ExpertMap map, MoeGroups g) {
  if (map.ids_stride != map.used)
    throw std::invalid_argument("expert group requires contiguous IDs");
  CheckRoute(moe::GroupCompact(
      map.ids, map.pairs, map.experts, g.sorted,
      {nullptr, g.ue, g.ub, g.un, reinterpret_cast<unsigned*>(g.nd),
       std::min(map.pairs, map.experts)},
      s));
}
void MoeGuGrouped(hipStream_t s, int fmt, const void* w, const float* escale,
                  MoeGroups g, ExpertMap map, float* a, int ff, int k,
                  float beta, float lb) {
  moe::ResidualExperts(s, ExpertType(fmt), true, w, escale, map, g, nullptr, a,
                       ff, k, nullptr, beta, lb);
  Chk("grouped expert gate/up");
}
void MoeQuantGrouped(hipStream_t s, int fmt, const float* x, int nv, int k,
                     MoeGroups g) {
  const unsigned block_size = fmt == kFmtNvfp4 ? 64 : 32;
  if (k <= 0 || k % block_size)
    throw std::invalid_argument("Invalid grouped activation width");
  if (nv > 0)
    q8::PackResidualRows<true><<<nv, 256, 0, s>>>(
        x, static_cast<q8::Words*>(g.qx), nullptr, k, 1, k, 2);
  Chk("moe_quant_grouped");
}
void MoeDownGrouped(hipStream_t s, int fmt, const void* w, const float* escale,
                    MoeGroups g, ExpertMap map, const float* wts, float* yp,
                    int d, int k) {
  moe::ResidualExperts(s, ExpertType(fmt), false, w, escale, map, g, wts, yp, d,
                       k, nullptr, 0, 0);
  Chk("grouped expert down");
}

void MoeDownE(hipStream_t s, int fmt, const void* w, const float* escale,
              const float* a, ExpertMap map, const float* wts, float* yp, int d,
              int k) {
  moe::ResidualExperts(s, ExpertType(fmt), false, w, escale, map, {}, wts, yp,
                       d, k, a, 0, 0);
  Chk("expert down");
}

// Reads every range of the list so that a later kernel finds it in the
// last-level cache; the loaded values only feed a store that never happens.
__global__ void __launch_bounds__(256) k_touchn(TouchList l, unsigned* sink) {
  // four loads in flight per thread: a few blocks reach the DRAM rate
  constexpr int U = 4;
  uint32_t acc = 0;
  for (int r = 0; r < l.n; ++r) {
    const uint4* p = static_cast<const uint4*>(l.p[r]);
    const size_t n16 = l.bytes[r] / 16;
    size_t i = (size_t)blockIdx.x * 256 * U + threadIdx.x;
    for (; i + 256 * (U - 1) < n16; i += (size_t)gridDim.x * 256 * U) {
      uint4 v[U];
#pragma unroll
      for (int u = 0; u < U; ++u)
        v[u] = p[i + 256 * u];
#pragma unroll
      for (int u = 0; u < U; ++u)
        acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < n16; i += 256)
      acc ^= p[i].x;
  }
  if (acc == 0x9e3779b9u && sink)
    *sink = acc;
}
void TouchN(hipStream_t s, const TouchList& l, int blocks) {
  if (l.n == 0)
    return;
  k_touchn<<<blocks, 256, 0, s>>>(l, nullptr);
  Chk("touchn");
}

void Mix(hipStream_t s, const MixJob& j, float eps) {
  k_mix<<<dim3(j.nq, j.ntok), 576, 0, s>>>(j, eps);
  Chk("mix");
}
void Rms(hipStream_t s, const NormJobs& j, float eps, int nb) {
  k_rms<<<dim3(j.n, nb), 256, 0, s>>>(j, eps);
  Chk("rms");
}
void CtlGate(hipStream_t s, const CtlJobs& j, float eps, int nb) {
  if (j.half)
    k_ctl_gate<true><<<dim3(64, j.n, nb), 256, 0, s>>>(j, eps);
  else
    k_ctl_gate<false><<<dim3(64, j.n, nb), 256, 0, s>>>(j, eps);
  Chk("ctl_gate");
}
void CtlApplyRms(hipStream_t s, const CtlJobs& j, const NormJobs& nj,
                 unsigned* cnt, float eps, int nb) {
  if (j.half)
    k_ctl_apply_rms<true><<<dim3(9, j.n, nb), 256, 0, s>>>(j, nj, cnt, eps);
  else
    k_ctl_apply_rms<false><<<dim3(9, j.n, nb), 256, 0, s>>>(j, nj, cnt, eps);
  Chk("ctl apply rms");
}
void Tiny(hipStream_t s, const TinyJobs& j, int nb) {
  int rows = 0;
  for (int i = 0; i < j.n; ++i)
    rows += j.rows[i];
  ::gufo::hip::gemm::LaunchRowMap(TinyBanks{j}, nb, rows, 2304, s);
  Chk("tiny");
}
void KvPrep(hipStream_t s, const KvPrepArgs& a, int nb) {
  gufo::hip::kv::WriteNormalizedRows<ia::HD, false, true>(a, nb,
                                                          ia::cache_shape, s);
  Chk("kvprep");
}
void AttnDecode(hipStream_t s, const AttnArgs& a, int nb) {
  gufo::hip::attention::RelativeDecode<ia::HD, ia::RD>(a, ia::shape, nb, s);
  Chk("attention");
}
void AttnReduce(hipStream_t s, const AttnArgs& a, int nb) {
  gufo::hip::attention::RelativeDecode<ia::HD, ia::RD>(a, ia::shape, nb, s,
                                                       true);
  Chk("attention merge");
}
void KvAttnDecode(hipStream_t s, const KvPrepArgs& kv, const AttnArgs& a,
                  int nb) {
  KvPrep(s, kv, nb);
  AttnDecode(s, a, nb);
}
void AttnDecodeRows(hipStream_t s, const AttnArgs& a, int nb) {
  auto shape = ia::shape;
  shape.slot_stride = 0;
  gufo::hip::attention::RelativeDecode<ia::HD, ia::RD>(a, shape, nb, s);
  Chk("attention rows");
}
void ConvResid(hipStream_t s, const ConvResidArgs& a, int nb) {
  k_conv_resid<<<dim3(9, 1, nb), 256, 0, s>>>(a);
  Chk("conv_resid");
}
__global__ void __launch_bounds__(256)
    k_conv_commit(const SlotEntry* tbl, const float* cap, int keep, int row0) {
  const int ch = blockIdx.x * 256 + threadIdx.x, slot = blockIdx.y;
  if (ch >= 6656)
    return;
  float* st = tbl[slot].conv + (size_t)ch * 3;
  // the slot's rows [kVerifyRows][6656], from step row row0
  const float* cp = cap + ((size_t)slot * kVerifyRows + row0) * 6656 + ch;
  // the last three of [st[0..3), cp[0..keep)]
  float v[3];
  for (int i = 0; i < 3; ++i) {
    const int j = keep + i;
    v[i] = j < 3 ? st[j] : cp[(size_t)(j - 3) * 6656];
  }
  for (int i = 0; i < 3; ++i)
    st[i] = v[i];
}
__global__ void __launch_bounds__(256)
    k_rows_argmax1(const float* x, int n, float* ws) {
  const int r = blockIdx.y;
  const float* xr = x + (size_t)r * n;
  float v = -INFINITY;
  int ix = 0x7fffffff;
  for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) {
    const float y = xr[i];
    if (isfinite(y) && y > v) {
      v = y;
      ix = i;
    }
  }
  __shared__ float bv[8];
  __shared__ int bi[8];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(v, o, 32);
    const int oi = __shfl_xor(ix, o, 32);
    if (ov > v || (ov == v && oi < ix)) {
      v = ov;
      ix = oi;
    }
  }
  if (threadIdx.x % 32 == 0) {
    bv[threadIdx.x / 32] = v;
    bi[threadIdx.x / 32] = ix;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 8; ++w)
      if (bv[w] > v || (bv[w] == v && bi[w] < ix)) {
        v = bv[w];
        ix = bi[w];
      }
    float* o = ws + ((size_t)r * gridDim.x + blockIdx.x) * 2;
    o[0] = v;
    o[1] = __int_as_float(ix);
  }
}
__global__ void k_rows_argmax2(const float* ws, int nb, int* out) {
  const int r = threadIdx.x;
  float v = -INFINITY;
  int ix = 0x7fffffff;
  for (int b = 0; b < nb; ++b) {
    const float y = ws[((size_t)r * nb + b) * 2];
    const int i = __float_as_int(ws[((size_t)r * nb + b) * 2 + 1]);
    if (y > v || (y == v && i < ix)) {
      v = y;
      ix = i;
    }
  }
  out[r] = ix == 0x7fffffff ? -1 : ix;
}
void RowsArgmax(hipStream_t s, const float* x, int rows, int n, float* ws,
                int* out) {
  constexpr int nb = 64;
  k_rows_argmax1<<<dim3(nb, rows), 256, 0, s>>>(x, n, ws);
  k_rows_argmax2<<<1, rows, 0, s>>>(ws, nb, out);
  Chk("rows_argmax");
}

namespace {
constexpr int kLsBlocks = 64;
constexpr int kLsStride = 2 * kLsBlocks + 1;

__device__ __forceinline__ double wsum_d(double v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, 32);
  return v;
}

__global__ void __launch_bounds__(256) k_ls_max(LinearSampleArgs a) {
  const int r = blockIdx.y;
  if (!(a.temp[r] > 0.f))
    return;
  const int per = (a.vocab + kLsBlocks - 1) / kLsBlocks;
  const int lo = blockIdx.x * per, hi = min(a.vocab, lo + per);
  const float* x = a.logits + (size_t)r * a.vocab;
  float v = -INFINITY;
  for (int i = lo + threadIdx.x; i < hi; i += 256) {
    const float y = x[i];
    if (isfinite(y) && y > v)
      v = y;
  }
  __shared__ float red[8];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_xor(v, o, 32));
  if (threadIdx.x % 32 == 0)
    red[threadIdx.x / 32] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 8; ++w)
      v = fmaxf(v, red[w]);
    a.ws[(size_t)r * kLsStride + blockIdx.x] = static_cast<double>(v);
  }
}

__global__ void __launch_bounds__(256) k_ls_sum(LinearSampleArgs a) {
  const int r = blockIdx.y;
  const float t_f = a.temp[r];
  if (!(t_f > 0.f))
    return;
  __shared__ double red[8];
  __shared__ double mx_s;
  double* ws = a.ws + (size_t)r * kLsStride;
  if (threadIdx.x == 0) {
    double m = -INFINITY;
    for (int b = 0; b < kLsBlocks; ++b)
      if (ws[b] > m)
        m = ws[b];
    mx_s = m;
  }
  __syncthreads();
  const double m = mx_s;
  const double inv_t = 1.0 / static_cast<double>(t_f);
  const float mp = a.min_p[r];
  const double thr =
      mp > 0.f ? m + static_cast<double>(t_f) * log(static_cast<double>(mp))
               : -INFINITY;
  const int per = (a.vocab + kLsBlocks - 1) / kLsBlocks;
  const int lo = blockIdx.x * per, hi = min(a.vocab, lo + per);
  const float* x = a.logits + (size_t)r * a.vocab;
  double z = 0.0;
  for (int i = lo + threadIdx.x; i < hi; i += 256) {
    const float y = x[i];
    if (isfinite(y) && static_cast<double>(y) >= thr)
      z += exp((static_cast<double>(y) - m) * inv_t);
  }
  z = wsum_d(z);
  if (threadIdx.x % 32 == 0)
    red[threadIdx.x / 32] = z;
  __syncthreads();
  if (threadIdx.x == 0) {
    double s = 0.0;
    for (int w = 0; w < 8; ++w)
      s += red[w];
    ws[kLsBlocks + blockIdx.x] = s;
    if (blockIdx.x == 0)
      ws[2 * kLsBlocks] = m;
  }
}

__global__ void __launch_bounds__(256) k_ls_pick(LinearSampleArgs a) {
  const int r = blockIdx.x;
  const float t_f = a.temp[r];
  if (!(t_f > 0.f))
    return;
  __shared__ int chunk;
  __shared__ double before, total;
  __shared__ double part[256];
  const double* ws = a.ws + (size_t)r * kLsStride;
  const double m = ws[2 * kLsBlocks];
  const double inv_t = 1.0 / static_cast<double>(t_f);
  const float mp = a.min_p[r];
  const double thr =
      mp > 0.f ? m + static_cast<double>(t_f) * log(static_cast<double>(mp))
               : -INFINITY;
  if (threadIdx.x == 0) {
    double z = 0.0;
    for (int b = 0; b < kLsBlocks; ++b)
      z += ws[kLsBlocks + b];
    const double target = a.u[r] * z;
    // Rounding can leave the target at or past the last running sum: pick
    // the last chunk holding any allowed token then, never an empty one.
    double run = 0.0, run_last = 0.0;
    int c = -1, last = kLsBlocks - 1;
    for (int b = 0; b < kLsBlocks; ++b) {
      const double w = ws[kLsBlocks + b];
      const double nxt = run + w;
      if (w > 0.0) {
        last = b;
        run_last = run;
      }
      if (target < nxt) {
        c = b;
        break;
      }
      run = nxt;
    }
    chunk = c >= 0 ? c : last;
    before = c >= 0 ? run : run_last;
    total = z;
  }
  __syncthreads();
  const int per = (a.vocab + kLsBlocks - 1) / kLsBlocks;
  const int lo = chunk * per, hi = min(a.vocab, lo + per);
  const int len = hi - lo, sl = (len + 255) / 256;
  const int a0 = lo + threadIdx.x * sl, a1 = min(hi, a0 + sl);
  const float* x = a.logits + (size_t)r * a.vocab;
  double s = 0.0;
  for (int i = a0; i < a1; ++i) {
    const float y = x[i];
    if (isfinite(y) && static_cast<double>(y) >= thr)
      s += exp((static_cast<double>(y) - m) * inv_t);
  }
  part[threadIdx.x] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    const double target = a.u[r] * total;
    double run = before;
    // The selected slice is the one whose sum crosses the target, else (when
    // rounding leaves the target past every sum) the last non-empty slice;
    // within it the crossing token, else its last allowed token. Every
    // fallback is an allowed token.
    int sel = -1, last = -1;
    double last_start = before;
    for (int th = 0; th < 256; ++th) {
      if (part[th] > 0.0) {
        last = th;
        last_start = run;
      }
      if (target < run + part[th]) {
        sel = th;
        break;
      }
      run += part[th];
    }
    if (sel < 0) {
      sel = last;
      run = last_start;
    }
    int tok = -1;
    if (sel >= 0) {
      const int b0 = lo + sel * sl, b1 = min(hi, b0 + sl);
      for (int i = b0; i < b1; ++i) {
        const float y = x[i];
        if (isfinite(y) && static_cast<double>(y) >= thr) {
          const double weight = exp((static_cast<double>(y) - m) * inv_t);
          if (weight == 0.0)
            continue;
          tok = i;
          run += weight;
          if (target < run)
            break;
        }
      }
    }
    a.out[r] = tok;
  }
}
}  // namespace

void RowsLinearSample(hipStream_t s, const LinearSampleArgs& a) {
  if (a.rows <= 0)
    return;
  k_ls_max<<<dim3(kLsBlocks, a.rows), 256, 0, s>>>(a);
  k_ls_sum<<<dim3(kLsBlocks, a.rows), 256, 0, s>>>(a);
  k_ls_pick<<<a.rows, 256, 0, s>>>(a);
  Chk("rows_linear_sample");
}

void CommitVerifyConv(hipStream_t s, const SlotEntry* tbl, const float* cap,
                      int keep, int row0) {
  k_conv_commit<<<dim3(26, 48), 256, 0, s>>>(tbl, cap, keep, row0);
  Chk("conv_commit");
}
void RouteBuild(hipStream_t s, const int* ids, int p, int e, int* off,
                int* sorted) {
  CheckRoute(moe::BuildBuckets(ids, p, e, 1, reinterpret_cast<unsigned*>(off),
                               sorted, {}, s));
}

// ---------------------------------------------------------------------------------------------
// prefill host API
void CvtF16(hipStream_t s, const float* x, void* h, size_t n) {
  k_cvt_f16<<<(unsigned)((n / 4 + 255) / 256), 256, 0, s>>>(
      x, static_cast<_Float16*>(h), n);
  Chk("cvt_f16");
}

namespace {
__global__ void __launch_bounds__(256)
    k_check_bf16_exact(const uint32_t* __restrict__ x, size_t n,
                       unsigned* non_exact) {
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  const size_t n4 = n / 4;
  if (i < n4) {
    const uint4 v = reinterpret_cast<const uint4*>(x)[i];
    if (((v.x | v.y | v.z | v.w) & 0xFFFFu) != 0u)
      *non_exact = 1u;
  } else if (i == n4) {
    for (size_t k = n4 * 4; k < n; ++k)
      if ((x[k] & 0xFFFFu) != 0u)
        *non_exact = 1u;
  }
}

__global__ void __launch_bounds__(256)
    k_f32_to_bf16(const uint32_t* __restrict__ x, uint16_t* __restrict__ dst,
                  size_t n) {
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  const size_t n4 = n / 4;
  if (i < n4) {
    const uint4 v = reinterpret_cast<const uint4*>(x)[i];
    const uint2 out = make_uint2((v.x >> 16) | (v.y & 0xFFFF0000u),
                                 (v.z >> 16) | (v.w & 0xFFFF0000u));
    reinterpret_cast<uint2*>(dst)[i] = out;
  } else if (i == n4) {
    for (size_t k = n4 * 4; k < n; ++k)
      dst[k] = static_cast<uint16_t>(x[k] >> 16);
  }
}

__global__ void __launch_bounds__(256)
    k_pad_rows_to_f32(const void* __restrict__ src, int type, int rows,
                      int padded_rows, int cols, float* __restrict__ dst) {
  const size_t total = (size_t)padded_rows * cols;
  const size_t idx = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (idx >= total)
    return;
  const size_t valid = (size_t)rows * cols;
  if (idx >= valid) {
    dst[idx] = 0.f;
    return;
  }
  if (type == 0)
    dst[idx] = static_cast<const float*>(src)[idx];
  else if (type == 1)
    dst[idx] = __half2float(static_cast<const __half*>(src)[idx]);
  else
    dst[idx] = __uint_as_float(
        static_cast<uint32_t>(static_cast<const uint16_t*>(src)[idx]) << 16);
}
}  // namespace

void CheckBf16Exact(hipStream_t s, const float* x, size_t n,
                    unsigned* non_exact) {
  const size_t threads = n / 4 + 1;
  k_check_bf16_exact<<<(unsigned)((threads + 255) / 256), 256, 0, s>>>(
      reinterpret_cast<const uint32_t*>(x), n, non_exact);
  Chk("check_bf16_exact");
}

void F32ToBf16(hipStream_t s, const float* x, void* dst, size_t n) {
  const size_t threads = n / 4 + 1;
  k_f32_to_bf16<<<(unsigned)((threads + 255) / 256), 256, 0, s>>>(
      reinterpret_cast<const uint32_t*>(x), static_cast<uint16_t*>(dst), n);
  Chk("f32_to_bf16");
}

__global__ void k_ctl_weights_k4(const uint32_t* __restrict__ x,
                                 uint16_t* __restrict__ d, int rows) {
  const int i = blockIdx.x * 256 + threadIdx.x;  // source index c * 64 + k
  if (i >= rows * 64)
    return;
  const int c = i >> 6, k = i & 63;
  d[((size_t)(k >> 2) * rows + c) * 4 + (k & 3)] = (uint16_t)(x[i] >> 16);
}
void CtlWeightsK4(hipStream_t s, const float* x, void* dst, int rows) {
  k_ctl_weights_k4<<<(rows * 64 + 255) / 256, 256, 0, s>>>(
      reinterpret_cast<const uint32_t*>(x), static_cast<uint16_t*>(dst), rows);
  Chk("ctl_weights_k4");
}

void PadRowsToF32(hipStream_t s, const void* src, int type, int rows,
                  int padded_rows, int cols, float* dst) {
  const size_t total = (size_t)padded_rows * cols;
  k_pad_rows_to_f32<<<(unsigned)((total + 255) / 256), 256, 0, s>>>(
      src, type, rows, padded_rows, cols, dst);
  Chk("pad_rows_to_f32");
}

namespace {
template<class Rows>
void HalfGemm(hipStream_t stream, ::gufo::hip::moe::HalfItems items,
              Rows output, int cols, int k, int max_items) {
  if (k <= 0 || k % 32 != 0)
    throw std::runtime_error("Q8 rows require full blocks of 32 weights");
  if (cols > 0 && max_items > 0)
    ::gufo::hip::moe::
        IndexedHalfGemm<<<max_items*((cols + 63) / 64), 256, 0, stream>>>(
            items, output, cols, k, ::gufo::hip::moe::IndexedQ8Weights{});
}
}  // namespace

void GemmDense(hipStream_t s, const void* w, int m, int k, const void* ah,
               float* out, const GemmItems& it) {
  HalfGemm(s,
           {w, static_cast<const _Float16*>(ah), it.nitems, it.item_e,
            it.item_start, it.item_n, nullptr, 0},
           moe::DenseRows{out, m}, m, k, it.max_items);
  Chk("gemm_dense");
}

void MoeRoute(hipStream_t s, ExpertMap map, const float* wts, int tile,
              const MoeWs& ws) {
  if (tile <= 0 || map.ids_stride != map.used)
    throw std::invalid_argument("invalid compact expert row shape");
  const unsigned capacity = moe::BucketCapacity(map.pairs, map.experts, tile);
  CheckRoute(
      moe::BuildBuckets(map.ids, map.pairs, map.experts, tile,
                        reinterpret_cast<unsigned*>(ws.goff), ws.pair,
                        {nullptr, ws.item_e, ws.item_start, ws.item_n,
                         reinterpret_cast<unsigned*>(ws.nitems), capacity},
                        s, nullptr, nullptr, 0, false, map.used, ws.postok, wts,
                        ws.posw, ws.fill));
}

void MoeGuPrefill(hipStream_t s, int fmt, const void* w, const float* escale,
                  const void* ah, void* act16, const MoeWs& ws, ExpertMap map,
                  int max_items, float beta, float lb, int ff, int k) {
  moe::HalfExperts(s, ExpertType(fmt), true, w, escale, ah, act16, Packed(ws),
                   map, max_items, ff, k, beta, lb);
  Chk("expert gate/up prefill");
}

void MoeDownPrefill(hipStream_t s, int fmt, const void* w, const float* escale,
                    const void* act16, float* pairs, const MoeWs& ws,
                    ExpertMap map, int max_items, int d, int k) {
  moe::HalfExperts(s, ExpertType(fmt), false, w, escale, act16, pairs,
                   Packed(ws), map, max_items, d, k, 0, 0);
  Chk("expert down prefill");
}

void MoeTail(hipStream_t s, const float* pairs, float* state, const float* w,
             float* cur, int t, int c, int used, float scale) {
  moe::CombinedConv(s, pairs, state, w, cur, t, c, used, scale);
  Chk("expert convolution");
}
void MoeTailStateCapture(hipStream_t s, const float* pairs,
                         const float* old_state, float* dst_state, int t, int c,
                         int used) {
  moe::SaveCombinedHistory(s, pairs, old_state, dst_state, t, c, used);
  Chk("expert convolution history");
}

void ConvAdd(hipStream_t s, const float* x, float* state, const float* w,
             float* cur, int t, int c, float scale) {
  moe::CombinedConv(s, x, state, w, cur, t, c, 1, scale);
  Chk("convolution");
}

void AttnPrefill(hipStream_t s, const PrefillAttn& a) {
  if (a.kraw)
    gufo::hip::kv::WriteNormalizedRows<ia::HD, true, true>(a, a.n,
                                                           ia::cache_shape, s);
  else
    gufo::hip::kv::WriteNormalizedRows<ia::HD, true, false>(a, a.n,
                                                            ia::cache_shape, s);
  k_qr_prep<<<(a.n * 24 + 3) / 4, 128, 0, s>>>(
      a.q, a.r, a.qscale, a.rclip, a.n, a.pos0, a.swa, a.qk_thr, a.r_thr,
      a.tau_floor, a.tau_alpha, static_cast<__half*>(a.qn), a.rn);
  gufo::hip::attention::RelativePrefill<ia::HD, ia::RD>(a, ia::shape, s);
  Chk("attn_prefill");
}

// Short ubatches leave most of the GPU idle behind a few 64-token gate blocks
// that are bound by their own instruction stream: smaller blocks spread the
// same products (ascending k per output) over more compute units. 16-token
// tiles: 16 tokens 99 -> 82 ms, 256 tokens 233 -> 217 ms; 32-token tiles:
// 512 tokens 350 -> 343 ms; equal or slower from about 900 tokens.
static bool GateSmall(hipStream_t s, const GateJobs& g, int t, int rows,
                      int jobs, float eps) {
  constexpr int kGate16Tokens = 320, kGate32Tokens = 768;
  if (t <= kGate16Tokens)
    k_gate_v2<16, 32>
        <<<dim3((t + 15) / 16, rows / 32, jobs), 256, 0, s>>>(g, t, eps);
  else if (t <= kGate32Tokens)
    k_gate_v2<32, 32>
        <<<dim3((t + 31) / 32, rows / 32, jobs), 256, 0, s>>>(g, t, eps);
  else
    return false;
  return true;
}

void CtlPrefill(hipStream_t s, const CtlPJobs& jobs, int t, float eps) {
  GateJobs g{};
  for (int i = 0; i < jobs.n; ++i) {
    const CtlPJob& c = jobs.j[i];
    g.j[i] = {c.x, c.ldx, c.msg, c.ldm, c.down, 4608,   2304,  2304,
              1,   c.g64, 64,    0,     c.minv, c.xinv, c.half};
  }
  // One job has too few token blocks for k_gate_p64's serial chunks; three
  // jobs keep the GPU busy and k_gate_p64 moves fewer bytes.
  if (!GateSmall(s, g, t, 64, jobs.n, eps)) {
    if (jobs.n == 1)
      k_gate_v2<64, 64><<<dim3((t + 63) / 64, 1, 1), 256, 0, s>>>(g, t, eps);
    else
      k_gate_p64<<<dim3((t + 63) / 64, 1, jobs.n), 256, 0, s>>>(g, t, eps);
  }
  if (jobs.n > 0 && jobs.j[0].nw) {
    // 4 tokens per block (2 and 8 measured slower)
    constexpr int R = 4;
    k_ctl_apply_norm<R>
        <<<dim3((t + R - 1) / R * jobs.n), 256, 0, s>>>(jobs, t, eps);
  } else if (jobs.n > 0 && jobs.j[0].half)
    k_ctl_apply_v4<true>
        <<<dim3(36, (t + 63) / 64, jobs.n), 256, 0, s>>>(jobs, t);
  else
    k_ctl_apply_v4<false>
        <<<dim3(36, (t + 63) / 64, jobs.n), 256, 0, s>>>(jobs, t);
  Chk("ctl_prefill");
}

void RouterPrefill(hipStream_t s, const void* w, const float* x, float* logits,
                   int t, int experts, int k, bool half) {
  if (half)
    ::gufo::hip::gemm::LaunchRows(static_cast<const hip_bfloat16*>(w), x,
                                  logits, t, experts, k, k, experts, s);
  else
    ::gufo::hip::gemm::LaunchRows(static_cast<const float*>(w), x, logits, t,
                                  experts, k, k, experts, s);
  Chk("router_prefill");
}

void SkinnyPrefill(hipStream_t s, const float* x, int ldx, const float* w,
                   int rows, float* out, int ldo, int t) {
  ::gufo::hip::gemm::LaunchRows(w, x, out, t, rows, 2304, ldx, ldo, s);
  Chk("skinny_prefill");
}

}  // namespace gufo::models::inkling2::fast
