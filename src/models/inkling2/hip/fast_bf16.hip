// Exact BF16 kernels for Inkling 2 Mini. See fast_bf16.hpp. MIT.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "src/models/inkling2/hip/fast_bf16.hpp"
#include "src/models/inkling2/mxfp8.hpp"

namespace gufo::models::inkling2::fast {
namespace {

constexpr int WS = 32;

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 ") + what + ": " +
                             hipGetErrorString(e));
}

__device__ __forceinline__ float bf_lo(uint32_t u) {
  return __uint_as_float(u << 16);
}
__device__ __forceinline__ float bf_hi(uint32_t u) {
  return __uint_as_float(u & 0xFFFF0000u);
}

// 8-element chunks (16 bytes) of a row of K BF16 values, and a lane's share
// (chunks lane, lane + 32, ...).
template<int K>
struct Bk {
  static constexpr int NCH = K / 8;
  static constexpr int NC = (NCH + WS - 1) / WS;
  static constexpr bool FULL = NCH % WS == 0;
};

// One chunk in the generic gemm_k's order: s = fma(w7, x7, ... fma(w0, x0,
// 0)), element i of the chunk being the i-th BF16 value of the 16 bytes.
__device__ __forceinline__ float chunk_dot(uint4 w, float4 a0, float4 a1) {
  float s = __builtin_fmaf(bf_lo(w.x), a0.x, 0.f);
  s = __builtin_fmaf(bf_hi(w.x), a0.y, s);
  s = __builtin_fmaf(bf_lo(w.y), a0.z, s);
  s = __builtin_fmaf(bf_hi(w.y), a0.w, s);
  s = __builtin_fmaf(bf_lo(w.z), a1.x, s);
  s = __builtin_fmaf(bf_hi(w.z), a1.y, s);
  s = __builtin_fmaf(bf_lo(w.w), a1.z, s);
  s = __builtin_fmaf(bf_hi(w.w), a1.w, s);
  return s;
}

// The generic kernels' lane reduction (lane 0's value is written).
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = WS / 2; o > 0; o >>= 1)
    v += __shfl_xor(v, o, WS);
  return v;
}

// Input chunks a lane loads ahead of their products (a bound on the
// scheduler's hoisting of a token's input loads).
constexpr int kXGroup = 3;
// The widening of a lane's weights (shift / mask) is the same for every
// token, so the compiler keeps the widened F32 values across the token loop:
// twice the weight registers, half the VALU work per token. That fits up to
// 2 x 9 chunks (K 2304, two rows) or 12 (K 3072, one row); the 36 chunks of
// K 9216 (the drafter's down projection) stay packed and are widened per
// token.
template<int K>
constexpr bool kWidenPerToken = K > 3072;
template<int K, int R>
__device__ __forceinline__ void opaque(uint4 (&w)[R][Bk<K>::NC]) {
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int c = 0; c < Bk<K>::NC; ++c)
      asm volatile(""
                   : "+v"(w[r][c].x), "+v"(w[r][c].y), "+v"(w[r][c].z),
                     "+v"(w[r][c].w));
}

// acc[r] = sum over the lane's chunks c (in order) of chunk_dot(row r, x):
// gemm_k's `acc += s` per item.
template<int K, int R>
__device__ __forceinline__ void dot_token(const uint4 (&w)[R][Bk<K>::NC],
                                          const float* __restrict__ xb,
                                          int lane, float (&acc)[R]) {
  using B = Bk<K>;
#pragma unroll
  for (int r = 0; r < R; ++r)
    acc[r] = 0.f;
#pragma unroll
  for (int c = 0; c < B::NC; ++c) {
    const int idx = lane + WS * c;
    if (B::FULL || idx < B::NCH) {
      const float4* xp = reinterpret_cast<const float4*>(xb) + 2 * idx;
      const float4 a0 = xp[0], a1 = xp[1];
#pragma unroll
      for (int r = 0; r < R; ++r)
        acc[r] += chunk_dot(w[r][c], a0, a1);
    }
    if (c % kXGroup == kXGroup - 1)
      __builtin_amdgcn_sched_barrier(0);
  }
}

template<int K, int R>
__device__ __forceinline__ void load_rows(const uint16_t* const (&rp)[R],
                                          int lane, uint4 (&w)[R][Bk<K>::NC]) {
  using B = Bk<K>;
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int c = 0; c < B::NC; ++c) {
      const int idx = lane + WS * c;
      if (B::FULL || idx < B::NCH)
        w[r][c] = reinterpret_cast<const uint4*>(rp[r])[idx];
      else
        w[r][c] = uint4{0u, 0u, 0u, 0u};
    }
}

// Expert rows are streamed with DLC buffer loads (no last-level-cache
// allocation), as the integer tier's expert GEMVs do: they do not evict the
// dense weights the decode prefetch placed there. Offsets stay below 2^31
// (one expert's rows).
constexpr int kDlc = 4;
__device__ __forceinline__ __amdgpu_buffer_rsrc_t wrsrc(const void* base) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(base), (short)0,
                                           0x7FFFFFFF, 0x31004000);
}
template<int K, int R>
__device__ __forceinline__ void load_rows_dl(__amdgpu_buffer_rsrc_t rs,
                                             const int (&roff)[R], int lane,
                                             uint4 (&w)[R][Bk<K>::NC]) {
  using B = Bk<K>;
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int c = 0; c < B::NC; ++c) {
      const int idx = lane + WS * c;
      if (B::FULL || idx < B::NCH)
        w[r][c] =
            __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(
                                          rs, roff[r] + 16 * idx, 0, kDlc));
      else
        w[r][c] = uint4{0u, 0u, 0u, 0u};
    }
}

// MXFP8 expert rows (mxfp8.hpp): chunk idx of a row is the 8 E4M3 codes at
// byte 8 idx, with the exponent of its 32-value block (byte idx / 4 of the
// row's exponents). They are converted to the exact BF16 chunk the BF16
// expansion stores, so the products below are the BF16 path's, bit for bit.
__device__ __forceinline__ uint4 mx8_chunk(uint2 q, uint32_t e) {
  return uint4{Mx8Bf16Pair(q.x, 0, e), Mx8Bf16Pair(q.x, 1, e),
               Mx8Bf16Pair(q.y, 0, e), Mx8Bf16Pair(q.y, 1, e)};
}
template<int K, int R>
__device__ __forceinline__ void load_rows_mx(__amdgpu_buffer_rsrc_t rs,
                                             const uint8_t* __restrict__ ex,
                                             const int (&row)[R], int lane,
                                             uint4 (&w)[R][Bk<K>::NC]) {
  using B = Bk<K>;
  uint2 q[R][B::NC];
  uint32_t e[R][B::NC];
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int c = 0; c < B::NC; ++c) {
      const int idx = lane + WS * c;
      if (B::FULL || idx < B::NCH) {
        q[r][c] = __builtin_bit_cast(
            uint2, __builtin_amdgcn_raw_buffer_load_b64(rs, row[r] * K + 8 * idx,
                                                        0, kDlc));
        e[r][c] = ex[(size_t)row[r] * (K / 32) + idx / 4];
      }
    }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int c = 0; c < B::NC; ++c) {
      const int idx = lane + WS * c;
      w[r][c] = B::FULL || idx < B::NCH ? mx8_chunk(q[r][c], e[r][c])
                                        : uint4{0u, 0u, 0u, 0u};
    }
}

struct BKArgs {
  const uint16_t* w[Bf16Gemv::kMaxMats];
  const int* rowmap[Bf16Gemv::kMaxMats];
  float* y[Bf16Gemv::kMaxMats];
  int rows[Bf16Gemv::kMaxMats];
  int in[Bf16Gemv::kMaxMats];
  int ys[Bf16Gemv::kMaxMats];
  int tile[Bf16Gemv::kMaxMats + 1];
  int n;
  const float* x;
  int ldx;
  int nb;
  float softcap;
};

// Wave = one tile (R rows of one matrix); grid y = token groups.
template<int K, int R>
__global__ void __launch_bounds__(kBf16Waves* WS) k_bgemv(BKArgs a) {
  using B = Bk<K>;
  const int wave = threadIdx.x / WS, lane = threadIdx.x % WS;
  const int t = blockIdx.x * kBf16Waves + wave;
  if (t >= a.tile[a.n])
    return;
  const int m = Bf16TileMatrix(a.tile, a.n, t);
  const int rows = a.rows[m];
  const int r0 = (t - a.tile[m]) * R;
  const uint16_t* W = a.w[m];
  const int* map = a.rowmap[m];
  const uint16_t* rp[R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int rr = min(r0 + r, rows - 1);
    rp[r] = W + (size_t)(map ? map[rr] : rr) * K;
  }
  uint4 w[R][B::NC];
  load_rows<K, R>(rp, lane, w);
  const float* x = a.x + (size_t)a.in[m] * K;
  float* y = a.y[m];
  const int ys = a.ys[m];
  const int tb = blockIdx.y * kBf16TokenGroup;
  const int te = min(a.nb, tb + kBf16TokenGroup);
  const float cap = a.softcap;
#pragma unroll 1
  for (int b = tb; b < te; ++b) {
    if constexpr (kWidenPerToken<K>)
      opaque<K, R>(w);
    float acc[R];
    dot_token<K, R>(w, x + (size_t)b * a.ldx, lane, acc);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float v = wsum(acc[r]);
      if (lane == 0 && r0 + r < rows)
        y[(size_t)b * ys + r0 + r] = cap > 0.f ? cap * tanhf(v / cap) : v;
    }
  }
}

// Block = (row tiles of 8 waves, used-expert slot). MX: W holds E4M3 codes
// (one byte per value) and `ex` their exponents, else W is BF16.
template<int K, int R, bool MX>
__global__ void __launch_bounds__(kBf16Waves* WS)
    k_bmoe(const void* __restrict__ W, const uint8_t* __restrict__ ex, int rows,
           const float* __restrict__ scale, const float* __restrict__ x,
           int ldx, int gdiv, Bf16MoeGroups g, float* __restrict__ out,
           int ldo) {
  using B = Bk<K>;
  const int j = blockIdx.y;
  if (j >= *g.nd)
    return;
  const int wave = threadIdx.x / WS, lane = threadIdx.x % WS;
  const int r0 = (blockIdx.x * kBf16Waves + wave) * R;
  if (r0 >= rows)
    return;
  const int e = g.ue[j], p0 = g.ub[j], np = g.un[j];
  constexpr int kBytes = MX ? 1 : 2;  // per value
  const __amdgpu_buffer_rsrc_t rs = wrsrc(static_cast<const uint8_t*>(W) +
                                          (size_t)e * rows * K * kBytes);
  int row[R];
#pragma unroll
  for (int r = 0; r < R; ++r)
    row[r] = min(r0 + r, rows - 1);
  uint4 w[R][B::NC];
  if constexpr (MX) {
    load_rows_mx<K, R>(rs, ex + (size_t)e * rows * (K / 32), row, lane, w);
  } else {
    int roff[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
      roff[r] = row[r] * K * 2;
    load_rows_dl<K, R>(rs, roff, lane, w);
  }
  const float sc = scale ? scale[e] : 1.0f;
#pragma unroll 1
  for (int q = 0; q < np; ++q) {
    const int p = g.sorted[p0 + q];
    float acc[R];
    dot_token<K, R>(w, x + (size_t)(gdiv ? p / gdiv : p) * ldx, lane, acc);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float v = wsum(acc[r]);
      if (lane == 0 && r0 + r < rows)
        out[(size_t)p * ldo + r0 + r] = v * sc;
    }
  }
}

template<int K>
void LaunchGemv(hipStream_t s, dim3 grid, const BKArgs& a) {
  if constexpr (Bf16RowsPerWave(K) == 2) {
    if (Bf16RowsPerWave(K, a.nb) == 2) {
      k_bgemv<K, 2><<<grid, kBf16Waves * WS, 0, s>>>(a);
      return;
    }
  }
  k_bgemv<K, 1><<<grid, kBf16Waves * WS, 0, s>>>(a);
}
template<int K>
void LaunchMoe(hipStream_t s, dim3 grid, const void* w, const uint8_t* ex,
               int rows, const float* scale, const float* x, int ldx, int gdiv,
               const Bf16MoeGroups& g, float* out, int ldo) {
  if (ex != nullptr)
    k_bmoe<K, Bf16RowsPerWave(K), true><<<grid, kBf16Waves * WS, 0, s>>>(
        w, ex, rows, scale, x, ldx, gdiv, g, out, ldo);
  else
    k_bmoe<K, Bf16RowsPerWave(K), false><<<grid, kBf16Waves * WS, 0, s>>>(
        w, ex, rows, scale, x, ldx, gdiv, g, out, ldo);
}

// Bit 0: an E4M3 NaN code (0x7F / 0xFF); bit 1: an exponent outside
// kMx8MinExponent..kMx8MaxExponent.
__global__ void __launch_bounds__(256)
    k_check_mx8(const uint32_t* __restrict__ q, size_t nq4,
                const uint8_t* __restrict__ e, size_t ne,
                unsigned* __restrict__ bad) {
  unsigned f = 0;
  const size_t stride = (size_t)gridDim.x * 256;
  for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < nq4; i += stride) {
    const uint32_t w = q[i] & 0x7F7F7F7Fu;
    // a byte equal to 0x7F: (w ^ 0x7F7F7F7F) has a zero byte
    const uint32_t z = w ^ 0x7F7F7F7Fu;
    if ((z - 0x01010101u) & ~z & 0x80808080u)
      f |= 1u;
  }
  for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < ne; i += stride)
    if (e[i] < kMx8MinExponent || e[i] > kMx8MaxExponent)
      f |= 2u;
  if (f)
    atomicOr(bad, f);
}

}  // namespace

void CheckMx8(hipStream_t s, const void* codes, std::size_t n,
              const void* exps, std::size_t ne, unsigned* bad) {
  if (n % 4 || reinterpret_cast<std::uintptr_t>(codes) % 4)
    throw std::runtime_error("inkling2: mxfp8 check shape");
  k_check_mx8<<<1024, 256, 0, s>>>(static_cast<const uint32_t*>(codes), n / 4,
                                   static_cast<const uint8_t*>(exps), ne, bad);
  Chk("mxfp8 check");
}

void GemvBf16(hipStream_t s, const Bf16Gemv& g) {
  const Bf16Plan p = PlanBf16(g);
  if (!p.ok || g.x == nullptr || reinterpret_cast<std::uintptr_t>(g.x) % 16)
    throw std::runtime_error("inkling2: bf16 gemv shape");
  BKArgs a{};
  for (int i = 0; i < g.n; ++i) {
    if (g.m[i].w == nullptr || g.m[i].y == nullptr)
      throw std::runtime_error("inkling2: bf16 gemv operand");
    a.w[i] = static_cast<const uint16_t*>(g.m[i].w);
    a.rowmap[i] = g.m[i].rowmap;
    a.y[i] = g.m[i].y;
    a.rows[i] = g.m[i].rows;
    a.in[i] = g.m[i].in;
    a.ys[i] = g.m[i].ys;
  }
  for (int i = 0; i <= g.n; ++i)
    a.tile[i] = p.tile[i];
  a.n = g.n;
  a.x = g.x;
  a.ldx = g.ldx;
  a.nb = g.nb;
  a.softcap = g.softcap;
  const dim3 grid(p.blocks, p.groups);
  switch (g.k) {
    case 1152:
      LaunchGemv<1152>(s, grid, a);
      break;
    case 2304:
      LaunchGemv<2304>(s, grid, a);
      break;
    case 3072:
      LaunchGemv<3072>(s, grid, a);
      break;
    default:
      LaunchGemv<9216>(s, grid, a);
      break;
  }
  Chk("bf16 gemv");
}

void MoeGemvBf16(hipStream_t s, const void* w, int rows, int k,
                 const float* scale, const float* x, int ldx, int gdiv,
                 const Bf16MoeGroups& g, int slots, float* out, int ldo,
                 const void* mx_exp) {
  if ((k != 1152 && k != 2304) || rows < 1 || slots < 1 || ldx % 4 != 0 ||
      reinterpret_cast<std::uintptr_t>(x) % 16 ||
      static_cast<std::size_t>(rows) * k * 2 > 0x7FFFFFFFu)
    throw std::runtime_error("inkling2: bf16 expert gemv shape");
  const int per_block = kBf16Waves * Bf16RowsPerWave(k);
  const dim3 grid((rows + per_block - 1) / per_block, slots);
  const auto* ex = static_cast<const uint8_t*>(mx_exp);
  if (k == 2304)
    LaunchMoe<2304>(s, grid, w, ex, rows, scale, x, ldx, gdiv, g, out, ldo);
  else
    LaunchMoe<1152>(s, grid, w, ex, rows, scale, x, ldx, gdiv, g, out, ldo);
  Chk("bf16 expert gemv");
}

}  // namespace gufo::models::inkling2::fast
