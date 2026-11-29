// BF16 WMMA prefill for Inkling 2 Mini. See prefill_bf16.hpp. MIT.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/prefill_bf16.hpp"
#include "src/models/inkling2/mxfp8.hpp"

namespace gufo::models::inkling2::fast {
namespace {

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 ") + what + ": " +
                             hipGetErrorString(e));
}

// 16-byte aligned: LDS rows are 144 bytes apart and plane rows k * 2.
typedef short v16bf __attribute__((ext_vector_type(16), aligned(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf2f(uint32_t b) {
  return __uint_as_float(b << 16);
}
__device__ __forceinline__ uint32_t f2bf_rne(float x) {
  const uint32_t u = __float_as_uint(x);
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
// x = t[0] + ... + t[NT - 1]: every term but the last truncated (exact
// remainders), the last rounded to nearest even. Three terms are exact for
// normal x (each truncated term takes 8 significant bits, the remainder after
// two has at most 8); one term is the nearest BF16.
template<int NT>
__device__ __forceinline__ void split_terms(float x, uint32_t (&t)[NT]) {
  float r = x;
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    t[j] = j + 1 < NT ? __float_as_uint(r) >> 16 : f2bf_rne(r);
    if (j + 1 < NT)
      r = r - bf2f(t[j]);
  }
}

// The SITU of fast.hip (Inkling 2 Mini's constants), the same expression.
constexpr float kSituBeta = 4.f, kSituLinearBeta = 25.f;
__device__ __forceinline__ float situ(float g, float u) {
  constexpr float beta = kSituBeta, lb = kSituLinearBeta;
  return beta * tanhf(g / beta) * (1.f / (1.f + expf(-g))) *
         (lb * tanhf(u / lb));
}

__global__ void __launch_bounds__(256)
    k_split(const float* __restrict__ x, int ldx, int n, int k, int nt,
            uint16_t* __restrict__ planes) {
  const int k4 = k / 4;
  const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  if (i >= (size_t)n * k4)
    return;
  const int row = (int)(i / k4), c = (int)(i % k4) * 4;
  const float4 v = *reinterpret_cast<const float4*>(x + (size_t)row * ldx + c);
  const float xs[4] = {v.x, v.y, v.z, v.w};
  uint32_t t[4][3];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if (nt == 1) {
      uint32_t a[1];
      split_terms<1>(xs[q], a);
      t[q][0] = a[0];
    } else if (nt == 2) {
      uint32_t a[2];
      split_terms<2>(xs[q], a);
      t[q][0] = a[0];
      t[q][1] = a[1];
    } else {
      uint32_t a[3];
      split_terms<3>(xs[q], a);
      t[q][0] = a[0];
      t[q][1] = a[1];
      t[q][2] = a[2];
    }
  }
  const size_t ps = (size_t)n * k;
  for (int j = 0; j < nt; ++j) {
    uint2 o;
    o.x = t[0][j] | t[1][j] << 16;
    o.y = t[2][j] | t[3][j] << 16;
    *reinterpret_cast<uint2*>(planes + j * ps + (size_t)row * k + c) = o;
  }
}

// A thread's share of a 64-k weight step: 32 BF16 values (64 bytes), or 32
// E4M3 codes and their exponent. Named members, not an array: an array
// captured by the loading code was kept in private scratch.
struct WRaw {
  uint4 a, b, c, d;
  uint32_t e;
};
template<bool MX>
__device__ __forceinline__ WRaw wload(const uint8_t* wp, const uint8_t* ep,
                                      int kb) {
  WRaw r{};
  if constexpr (MX) {
    const uint4* q = reinterpret_cast<const uint4*>(wp + kb * 64);
    r.a = q[0];
    r.b = q[1];
    r.e = ep[2 * kb];
  } else {
    const uint4* q = reinterpret_cast<const uint4*>(wp + kb * 128);
    r.a = q[0];
    r.b = q[1];
    r.c = q[2];
    r.d = q[3];
  }
  return r;
}
__device__ __forceinline__ uint4 mx_lo(uint4 q, uint32_t e) {  // codes 0-7
  return uint4{Mx8Bf16Pair(q.x, 0, e), Mx8Bf16Pair(q.x, 1, e),
               Mx8Bf16Pair(q.y, 0, e), Mx8Bf16Pair(q.y, 1, e)};
}
__device__ __forceinline__ uint4 mx_hi(uint4 q, uint32_t e) {  // codes 8-15
  return uint4{Mx8Bf16Pair(q.z, 0, e), Mx8Bf16Pair(q.z, 1, e),
               Mx8Bf16Pair(q.w, 0, e), Mx8Bf16Pair(q.w, 1, e)};
}
template<bool MX>
__device__ __forceinline__ void wstore(uint16_t* dst, const WRaw& r) {
  uint4* d = reinterpret_cast<uint4*>(dst);
  if constexpr (MX) {
    d[0] = mx_lo(r.a, r.e);
    d[1] = mx_hi(r.a, r.e);
    d[2] = mx_lo(r.b, r.e);
    d[3] = mx_hi(r.b, r.e);
  } else {
    d[0] = r.a;
    d[1] = r.b;
    d[2] = r.c;
    d[3] = r.d;
  }
}

struct BWArgs {
  const uint8_t* W;   // matrix, or expert 0 (BF16 or E4M3 codes)
  const uint8_t* ex;  // MXFP8 exponents of expert 0, or null
  size_t wexp;        // bytes of one expert's values
  size_t eexp;        // bytes of one expert's exponents
  const uint16_t* planes;  // activation planes [nt][..][K]
  size_t pstride;          // elements per activation plane
  const int* actrow;       // MoE gate/up: token of each sorted position
  int n;                   // dense: tokens
  const int* nitems;       // MoE work items (null: dense)
  const int* item_e;
  const int* item_start;
  const int* item_n;
  float* out;
  int ldo;
  uint16_t* outp;   // gate/up: act planes [nt][..][1152]
  size_t opstride;  // elements per act plane
  const int* pair;
  const float* posw;
  const float* escale;  // optional per-expert scale (after the matmul)
  // dense only: up to kMaxWmmaMats matrices of one launch, matrix i owning
  // row blocks [mrb[i], mrb[i + 1]) (nm 0: the single matrix above)
  int nm;
  const uint8_t* mw[kMaxWmmaMats];
  const uint16_t* mplanes[kMaxWmmaMats];
  float* mout[kMaxWmmaMats];
  int mldo[kMaxWmmaMats];
  int mrb[kMaxWmmaMats + 1];
};

// Block: 8 waves, BM = 128 weight rows x BN = 16 TW WT tokens; wave (rg, tg)
// of RW x TW takes WR 16-row tiles x WT 16-token tiles. EPI 0: out[t][row];
// 1: gate/up + SITU into the act planes (the block's 128 rows are 64 gate
// and the same 64 up rows, row tiles pair as (gate, up)); 2: the weighted
// pair rows of an expert down projection. The weight tile of a 64-k step is
// staged in LDS as BF16; activation fragments come straight from the planes.
template<int K, int NT, int EPI, bool MX, int RW, int TW, int WR, int WT>
__global__ void __launch_bounds__(256) k_bwmma(BWArgs p) {
  static_assert(RW * TW == 8 && RW * WR * 16 == 128);
  static_assert(EPI != 1 || WR % 2 == 0);
  constexpr int STR = 72, NK = K / 64, BN = 16 * TW * WT;
  __shared__ __attribute__((aligned(16))) uint16_t Ws[128 * STR];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5,
            ln = lane & 15, hi = lane >> 4, rg = wave % RW, tg = wave / RW;
  int rb = blockIdx.x;
  const uint8_t* W = p.W;
  const uint16_t* planes = p.planes;
  float* out = p.out;
  int ldo = p.ldo;
  if constexpr (EPI == 0) {
    if (p.nm > 0) {
      int m = 0;
#pragma unroll
      for (int i = 1; i < kMaxWmmaMats; ++i)
        if (i < p.nm && rb >= p.mrb[i])
          m = i;
      rb -= p.mrb[m];
      W = p.mw[m];
      planes = p.mplanes[m];
      out = p.mout[m];
      ldo = p.mldo[m];
    }
  }
  int e = 0, start, n;
  float esc = 1.f;
  if (p.nitems != nullptr) {
    const int item = blockIdx.y;
    if (item >= *p.nitems)
      return;
    e = p.item_e[item];
    if (p.escale)
      esc = p.escale[e];
    start = p.item_start[item];
    n = p.item_n[item];
  } else {
    start = blockIdx.y * BN;
    n = min(BN, p.n - start);
  }
  // global weight row of LDS row lr
  auto grow = [&](int lr) {
    if constexpr (EPI == 1) {
      const int lt = lr >> 4;
      return (lt & 1) * 1152 + rb * 64 + (lt >> 1) * 16 + (lr & 15);
    } else {
      return rb * 128 + lr;
    }
  };
  const int wr = tid >> 1, wh = tid & 1;
  const int gr = grow(wr);
  const uint8_t* wp;
  const uint8_t* ep = nullptr;
  if constexpr (MX) {
    wp = W + (size_t)e * p.wexp + (size_t)gr * K + 32 * wh;
    ep = p.ex + (size_t)e * p.eexp + (size_t)gr * (K / 32) + wh;
  } else {
    wp = W + (size_t)e * p.wexp + (size_t)gr * K * 2 + 64 * wh;
  }
  uint16_t* const wdst = &Ws[wr * STR + 32 * wh];
  // activation rows of the wave's token tiles (padding rows read the first)
  const uint16_t* arow[WT];
  bool live[WT];
#pragma unroll
  for (int t = 0; t < WT; ++t) {
    const int tok = (tg * WT + t) * 16 + ln;
    const int pos = tok < n ? start + tok : start;
    const int ar = p.actrow ? p.actrow[pos] : pos;
    arow[t] = planes + (size_t)ar * K;
    live[t] = (tg * WT + t) * 16 < n;  // wave-uniform
  }
  v8f acc[WT][WR];
#pragma unroll
  for (int t = 0; t < WT; ++t)
#pragma unroll
    for (int r = 0; r < WR; ++r)
      acc[t][r] = v8f{};
  WRaw raw = wload<MX>(wp, ep, 0);
  wstore<MX>(wdst, raw);
  __syncthreads();
  for (int kb = 0; kb < NK; ++kb) {
    if (kb + 1 < NK)
      raw = wload<MX>(wp, ep, kb + 1);
    // Per token tile, this 64-k step's products go into a fresh partial sum,
    // which is then added to the running F32 total on the VALU (round to
    // nearest): the WMMA's own accumulation is not, and chaining all of K
    // through it biased long sums toward zero (bf16_test). One tile per pass
    // (two at a time: prefill 1.2x slower, r4); the weight fragments are
    // re-read from LDS per pass, which keeps the registers within budget.
#pragma unroll
    for (int t = 0; t < WT; ++t) {
      if (!live[t])
        continue;
      v8f part[WR];
#pragma unroll
      for (int r = 0; r < WR; ++r)
        part[r] = v8f{};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        v16bf a[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j)
          a[j] = *reinterpret_cast<const v16bf*>(arow[t] + j * p.pstride +
                                                 kb * 64 + ks * 16);
        v16bf b[WR];
#pragma unroll
        for (int r = 0; r < WR; ++r)
          b[r] = *reinterpret_cast<const v16bf*>(
              &Ws[((rg * WR + r) * 16 + ln) * STR + ks * 16]);
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int r = 0; r < WR; ++r)
            part[r] =
                __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[j], b[r], part[r]);
      }
#pragma unroll
      for (int r = 0; r < WR; ++r)
        acc[t][r] += part[r];
      // keep the next tile's loads from being hoisted over this one's WMMAs
      // (without it: prefill 1,570 vs 1,705 tok/s at 4k, r5)
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
    if (kb + 1 < NK) {
      wstore<MX>(wdst, raw);
      __syncthreads();
    }
  }
#pragma unroll
  for (int t = 0; t < WT; ++t) {
    if (!live[t])
      continue;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int tok = (tg * WT + t) * 16 + 2 * i + hi;
      if (tok >= n)
        continue;
      const int pd = start + tok;
      if constexpr (EPI == 0) {
#pragma unroll
        for (int r = 0; r < WR; ++r)
          out[(size_t)pd * ldo + grow((rg * WR + r) * 16 + ln)] = acc[t][r][i];
      } else if constexpr (EPI == 1) {
#pragma unroll
        for (int r = 0; r < WR; r += 2) {
          const int j = rb * 64 + ((rg * WR + r) >> 1) * 16 + ln;
          uint32_t tv[NT];
          split_terms<NT>(situ(acc[t][r][i] * esc, acc[t][r + 1][i] * esc),
                          tv);
#pragma unroll
          for (int q = 0; q < NT; ++q)
            p.outp[q * p.opstride + (size_t)pd * 1152 + j] = (uint16_t)tv[q];
        }
      } else {
        const float w = p.posw[pd] * esc;
        const size_t o = (size_t)p.pair[pd] * p.ldo;
#pragma unroll
        for (int r = 0; r < WR; ++r)
          p.out[o + grow((rg * WR + r) * 16 + ln)] = w * acc[t][r][i];
      }
    }
  }
}

template<int K, int EPI, bool MX, int TILE, int NT>
void LaunchNt(hipStream_t s, dim3 grid, const BWArgs& a) {
  if constexpr (TILE == 32)
    k_bwmma<K, NT, EPI, MX, 4, 2, 2, 1><<<grid, 256, 0, s>>>(a);
  else
    k_bwmma<K, NT, EPI, MX, 4, 2, 2, 4><<<grid, 256, 0, s>>>(a);
}
template<int K, int EPI, bool MX, int TILE>
void Launch(hipStream_t s, dim3 grid, int nt, const BWArgs& a) {
  if (nt == 1)
    LaunchNt<K, EPI, MX, TILE, 1>(s, grid, a);
  else if (nt == 2)
    LaunchNt<K, EPI, MX, TILE, 2>(s, grid, a);
  else
    LaunchNt<K, EPI, MX, TILE, 3>(s, grid, a);
}

void CheckTerms(int nt) {
  if (!PrefillTermsOk(nt))
    throw std::runtime_error("inkling2: bf16 prefill terms");
}
void CheckSitu(float beta, float lb) {
  if (beta != kSituBeta || lb != kSituLinearBeta)
    throw std::runtime_error("inkling2: unsupported SITU constants");
}

}  // namespace

void SplitBf16(hipStream_t s, const float* x, int ldx, int n, int k, int nt,
               void* planes) {
  CheckTerms(nt);
  if (n < 1)
    return;
  if (k % 4 || ldx % 4 || reinterpret_cast<std::uintptr_t>(x) % 16)
    throw std::runtime_error("inkling2: bf16 split shape");
  const size_t total = (size_t)n * (k / 4);
  k_split<<<dim3((unsigned)((total + 255) / 256)), 256, 0, s>>>(
      x, ldx, n, k, nt, static_cast<uint16_t*>(planes));
  Chk("bf16 split");
}

void GemmBf16Wmma(hipStream_t s, const void* w, int rows, int k,
                  const void* planes, int nt, int n, float* out, int ldo) {
  const Bf16WmmaMat m{w, rows, planes, out, ldo};
  GemmBf16WmmaMulti(s, &m, 1, k, nt, n);
}

void GemmBf16WmmaMulti(hipStream_t s, const Bf16WmmaMat* m, int nm, int k,
                       int nt, int n) {
  CheckTerms(nt);
  if (n < 1)
    return;
  if (nm < 1 || nm > kMaxWmmaMats || (k != 2304 && k != 3072))
    throw std::runtime_error("inkling2: bf16 wmma gemm shape");
  BWArgs a{};
  a.pstride = (size_t)n * k;
  a.n = n;
  a.nm = nm;
  int blocks = 0;
  for (int i = 0; i < nm; ++i) {
    if (m[i].rows < 128 || m[i].rows % 128 || m[i].ldo < m[i].rows ||
        m[i].w == nullptr ||
        m[i].planes == nullptr || m[i].out == nullptr)
      throw std::runtime_error("inkling2: bf16 wmma gemm shape");
    a.mw[i] = static_cast<const uint8_t*>(m[i].w);
    a.mplanes[i] = static_cast<const uint16_t*>(m[i].planes);
    a.mout[i] = m[i].out;
    a.mldo[i] = m[i].ldo;
    a.mrb[i] = blocks;
    blocks += m[i].rows / 128;
  }
  a.mrb[nm] = blocks;
  const dim3 grid(blocks, (n + 127) / 128);
  if (k == 2304)
    Launch<2304, 0, false, 128>(s, grid, nt, a);
  else
    Launch<3072, 0, false, 128>(s, grid, nt, a);
  Chk("bf16 wmma gemm");
}

void MoeGuBf16Wmma(hipStream_t s, const void* w, const void* mx_exp,
                   const float* escale, const void* hplanes, int n, int nt,
                   const MoeWs& ws, int max_items, int tile, void* act,
                   int pairs, float beta, float lb) {
  CheckTerms(nt);
  CheckSitu(beta, lb);
  if (tile != 32 && tile != 128)
    throw std::runtime_error("inkling2: bf16 wmma expert tile");
  constexpr int K = 2304, R = 2 * 1152;
  BWArgs a{};
  a.W = static_cast<const uint8_t*>(w);
  a.ex = static_cast<const uint8_t*>(mx_exp);
  a.escale = escale;
  a.wexp = (size_t)R * K * (mx_exp ? 1 : 2);
  a.eexp = (size_t)R * (K / 32);
  a.planes = static_cast<const uint16_t*>(hplanes);
  a.pstride = (size_t)n * K;
  a.actrow = ws.postok;
  a.nitems = ws.nitems;
  a.item_e = ws.item_e;
  a.item_start = ws.item_start;
  a.item_n = ws.item_n;
  a.outp = static_cast<uint16_t*>(act);
  a.opstride = (size_t)pairs * 1152;
  const dim3 grid(1152 / 64, max_items);
  if (mx_exp)
    tile == 32 ? Launch<K, 1, true, 32>(s, grid, nt, a)
               : Launch<K, 1, true, 128>(s, grid, nt, a);
  else
    tile == 32 ? Launch<K, 1, false, 32>(s, grid, nt, a)
               : Launch<K, 1, false, 128>(s, grid, nt, a);
  Chk("bf16 wmma expert gate/up");
}

void MoeDownBf16Wmma(hipStream_t s, const void* w, const void* mx_exp,
                     const float* escale, const void* act, int pairs, int nt,
                     const MoeWs& ws, int max_items, int tile, float* out) {
  CheckTerms(nt);
  if (tile != 32 && tile != 128)
    throw std::runtime_error("inkling2: bf16 wmma expert tile");
  constexpr int K = 1152, R = 2304;
  BWArgs a{};
  a.W = static_cast<const uint8_t*>(w);
  a.ex = static_cast<const uint8_t*>(mx_exp);
  a.escale = escale;
  a.wexp = (size_t)R * K * (mx_exp ? 1 : 2);
  a.eexp = (size_t)R * (K / 32);
  a.planes = static_cast<const uint16_t*>(act);
  a.pstride = (size_t)pairs * K;
  a.nitems = ws.nitems;
  a.item_e = ws.item_e;
  a.item_start = ws.item_start;
  a.item_n = ws.item_n;
  a.out = out;
  a.ldo = R;
  a.pair = ws.pair;
  a.posw = ws.posw;
  const dim3 grid(R / 128, max_items);
  if (mx_exp)
    tile == 32 ? Launch<K, 2, true, 32>(s, grid, nt, a)
               : Launch<K, 2, true, 128>(s, grid, nt, a);
  else
    tile == 32 ? Launch<K, 2, false, 32>(s, grid, nt, a)
               : Launch<K, 2, false, 128>(s, grid, nt, a);
  Chk("bf16 wmma expert down");
}

}  // namespace gufo::models::inkling2::fast
