// Exact BF16 kernels for Inkling 2 Mini. See fast_bf16.hpp. MIT.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "src/kernels/rocm/gemm/row_dot.hpp"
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
  hip_bfloat16 weights[8];
  float x[8];
  __builtin_memcpy(weights, &w, sizeof(w));
  __builtin_memcpy(x, &a0, sizeof(a0));
  __builtin_memcpy(x + 4, &a1, sizeof(a1));
  return ::gufo::hip::gemm::Dot8(weights, x);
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

struct Bf16Banks {
  Bf16Gemv banks;
  Bf16Plan plan;
  template<unsigned Tokens>
  __device__ void Project(unsigned tile, unsigned token, unsigned count,
                          unsigned k) const {
    int index = 0;
    while (index + 1 < banks.n && tile >= unsigned(plan.tile[index + 1]))
      ++index;
    const auto& bank = banks.m[index];
    const auto row = tile - plan.tile[index];
    const auto* w = static_cast<const hip_bfloat16*>(bank.w) +
                    size_t(bank.rowmap ? bank.rowmap[row] : int(row)) * k;
    float sums[Tokens];
    ::gufo::hip::gemm::RowDots(
        w, banks.x + size_t(token) * banks.ldx + size_t(bank.in) * k, k,
        banks.ldx, count, sums);
    if (threadIdx.x % 32 == 0)
      for (unsigned i = 0; i < count; ++i) {
        const float v = sums[i], cap = banks.softcap;
        bank.y[(size_t(token) + i) * bank.ys + row] =
            cap > 0 ? cap * tanhf(v / cap) : v;
      }
  }
};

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

constexpr int kExpertRowsPerWave = 2;

template<int K>
void LaunchMoe(hipStream_t s, dim3 grid, const void* w, const uint8_t* ex,
               int rows, const float* scale, const float* x, int ldx, int gdiv,
               const Bf16MoeGroups& g, float* out, int ldo) {
  if (ex != nullptr)
    k_bmoe<K, kExpertRowsPerWave, true><<<grid, kBf16Waves * WS, 0, s>>>(
        w, ex, rows, scale, x, ldx, gdiv, g, out, ldo);
  else
    k_bmoe<K, kExpertRowsPerWave, false><<<grid, kBf16Waves * WS, 0, s>>>(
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
  if (!p.ok || g.x == nullptr)
    throw std::runtime_error("inkling2: bf16 gemv shape");
  for (int i = 0; i < g.n; ++i)
    if (!g.m[i].w || !g.m[i].y)
      throw std::runtime_error("inkling2: bf16 gemv operand");
  ::gufo::hip::gemm::LaunchRowMap(Bf16Banks{g, p}, g.nb, p.tiles, g.k, s);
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
  const int per_block = kBf16Waves * kExpertRowsPerWave;
  const dim3 grid((rows + per_block - 1) / per_block, slots);
  const auto* ex = static_cast<const uint8_t*>(mx_exp);
  if (k == 2304)
    LaunchMoe<2304>(s, grid, w, ex, rows, scale, x, ldx, gdiv, g, out, ldo);
  else
    LaunchMoe<1152>(s, grid, w, ex, rows, scale, x, ldx, gdiv, g, out, ldo);
  Chk("bf16 expert gemv");
}

}  // namespace gufo::models::inkling2::fast
