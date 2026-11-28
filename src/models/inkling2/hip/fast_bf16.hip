// Exact BF16 kernels for Inkling 2 Mini. See fast_bf16.hpp. MIT.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "src/models/inkling2/hip/fast_bf16.hpp"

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

// Block = (row tiles of 8 waves, used-expert slot).
template<int K, int R>
__global__ void __launch_bounds__(kBf16Waves* WS)
    k_bmoe(const uint16_t* __restrict__ W, int rows,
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
  const __amdgpu_buffer_rsrc_t rs = wrsrc(W + (size_t)e * rows * K);
  int roff[R];
#pragma unroll
  for (int r = 0; r < R; ++r)
    roff[r] = min(r0 + r, rows - 1) * K * 2;
  uint4 w[R][B::NC];
  load_rows_dl<K, R>(rs, roff, lane, w);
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
  k_bgemv<K, Bf16RowsPerWave(K)><<<grid, kBf16Waves * WS, 0, s>>>(a);
}
template<int K>
void LaunchMoe(hipStream_t s, dim3 grid, const void* w, int rows,
               const float* scale, const float* x, int ldx, int gdiv,
               const Bf16MoeGroups& g, float* out, int ldo) {
  k_bmoe<K, Bf16RowsPerWave(K)><<<grid, kBf16Waves * WS, 0, s>>>(
      static_cast<const uint16_t*>(w), rows, scale, x, ldx, gdiv, g, out, ldo);
}

}  // namespace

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
                 const Bf16MoeGroups& g, int slots, float* out, int ldo) {
  if ((k != 1152 && k != 2304) || rows < 1 || slots < 1 || ldx % 4 != 0 ||
      reinterpret_cast<std::uintptr_t>(x) % 16 ||
      static_cast<std::size_t>(rows) * k * 2 > 0x7FFFFFFFu)
    throw std::runtime_error("inkling2: bf16 expert gemv shape");
  const int per_block = kBf16Waves * Bf16RowsPerWave(k);
  const dim3 grid((rows + per_block - 1) / per_block, slots);
  if (k == 2304)
    LaunchMoe<2304>(s, grid, w, rows, scale, x, ldx, gdiv, g, out, ldo);
  else
    LaunchMoe<1152>(s, grid, w, rows, scale, x, ldx, gdiv, g, out, ldo);
  Chk("bf16 expert gemv");
}

}  // namespace gufo::models::inkling2::fast
