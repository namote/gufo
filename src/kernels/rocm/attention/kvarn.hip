#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/kv/block_address.hpp"
#if defined(ENGINE_ENABLE_HIP)
// KVarN attention KV kernels (kvarn_layout.hpp): the
// rotating row write, the group-flush quantizer and the fused-dequant split-K
// decode/verification attention. Promoted from the K1b prototype
// (tools/bench/kvarn_decode_bench.hip), with the storage of the block pool
// and the per-sequence FP16 sink and tail ring.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/kernels/rocm/attention/kvarn.hpp"
#include "src/kernels/rocm/attention/wmma_ops.hpp"
#include "src/kernels/rocm/attention/wmma_rows.hpp"
#include "src/kernels/rocm/kv/paged_records.hpp"
#include "src/kernels/rocm/kv/quantize.hpp"
#include "src/kernels/rocm/kv/record_codes.hpp"

namespace gufo::hip {
namespace {

using kvarn_detail::Fwht;

constexpr unsigned kGqa = kKvarnGqa, kDim = KvarnTileWidth(8),
                   kGroup = kKvarnGroupTokens;
constexpr unsigned kPartialStride = kDim + 2;

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using u32x8 = __attribute__((__vector_size__(8 * sizeof(unsigned)))) unsigned;
typedef _Float16 h2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return attention::Wmma(a, b, c);
}

__device__ __forceinline__ v16h LoadFrag(const _Float16* p) {
  const uint4 lo = *reinterpret_cast<const uint4*>(p);
  const uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
  const u32x8 w = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  return __builtin_bit_cast(v16h, w);
}

// Two codes already masked into the low bits of each 16-bit half -> packed
// halves code * scale + zero. 0x6400 | c is the half 1024 + c, exactly.
__device__ __forceinline__ unsigned Dequant2(unsigned codes, unsigned scale,
                                             unsigned zero) {
  const h2 bias = {static_cast<_Float16>(1024.0F),
                   static_cast<_Float16>(1024.0F)};
  const h2 value = __builtin_bit_cast(h2, codes | 0x64006400U) - bias;
  return __builtin_bit_cast(
      unsigned, __builtin_elementwise_fma(value, __builtin_bit_cast(h2, scale),
                                          __builtin_bit_cast(h2, zero)));
}

// ---------------------------------------------------------------------------
// Fused-dequant split-K decode attention partials (the K1b-opt2 `common`
// kernel, KVARN.md "K1b-opt2 결과"). One 256-thread block per KV head and
// split serves all 6 * Rows query rows of that KV head (row m = query row *
// 6 + head in group), padded to 16-row WMMA tiles. Splits [0, splits) take
// balanced runs of quantized groups, then two blocks the FP16 sink
// (positions [0, 64) and [64, 128)), then one block per 64 FP16 tail
// positions from the end of the quantized groups. Per chunk: wave w
// computes the scores of tokens 16w..16w+15 with WMMA (B from dequantized
// K), the block runs the online softmax in base 2 (P as FP16 in LDS), and
// wave w accumulates PV for channels 16w.. and 16(w+8)..
//
// Arithmetic rules that make a verification row add exactly what a decode
// step at its position adds:
//   * FP16 sink and tail PV pairs hold one token and a zero: a WMMA k pair
//     with one live A element and one zero lets the zero's B partner change
//     the result (wmmaprobe, K1b-opt2), and a causal cut splits pairs.
//   * The block structure depends on positions only: the quantized groups
//     a row reads (KvarnReadGroups), their split count
//     (SelectKvarnDecodeSplits), fixed sink blocks and 64-token tail blocks;
//     extra fully masked blocks of a wider launch add exact zeros.
//   * Softmax and combine updates are explicit fmaf, contraction is off.
// V codes become WMMA halves bias + code with one shift and one v_and_or per
// pair (BiasedCodes); the bias is subtracted in FP32 inside the P * zero
// sum. Padding rows of a tile are skipped. AR's last block of each KV head
// combines the splits; verification combines in KvarnCombineKernel.
// ---------------------------------------------------------------------------
constexpr float kLog2e = 1.4426950408889634F;
constexpr unsigned kTailBlockTokens = 64;
constexpr unsigned kSinkBlocks = kKvarnSinkTokens / kTailBlockTokens;

// Bias of pair j's code half (see BiasedCodes).
template<int Bits>
__host__ __device__ constexpr float CodeBias(unsigned pair) {
  if constexpr (Bits == 2)
    return (pair == 2 || pair == 4 || pair == 6) ? 4.0F : 16.0F;
  else
    return 16.0F;
}

// One 32-bit code word -> its pairs as packed halves bias + code. A code c
// masked at mantissa bit s, ORed with the exponent of 2^(10 - s), is the
// half 2^(10 - s) + c exactly; codes are moved to s = 6 (bias 16) or, for
// 2-bit codes, s = 8 (bias 4). Pair j is the codes of nibble (crumb) j of
// both 16-bit halves; the shifts never move a bit of one half into the
// masked field of the other.
template<int Bits>
__device__ __forceinline__ void BiasedCodes(unsigned w, unsigned* out) {
  if constexpr (Bits == 2) {
    constexpr unsigned k6 = 0x00C000C0U, k8 = 0x03000300U;
    constexpr unsigned e6 = 0x4C004C00U, e8 = 0x44004400U;  // 16 + c, 4 + c
    const unsigned l6 = w << 6, l4 = w << 4, r4 = w >> 4, r8 = w >> 8;
    out[0] = (l6 & k6) | e6;  // crumb 0: bits 0-1 -> 6-7
    out[1] = (l4 & k6) | e6;  // crumb 1: 2-3 -> 6-7
    out[2] = (l4 & k8) | e8;  // crumb 2: 4-5 -> 8-9
    out[3] = (w & k6) | e6;   // crumb 3 in place
    out[4] = (w & k8) | e8;   // crumb 4 in place
    out[5] = (r4 & k6) | e6;  // crumb 5: 10-11 -> 6-7
    out[6] = (r4 & k8) | e8;  // crumb 6: 12-13 -> 8-9
    out[7] = (r8 & k6) | e6;  // crumb 7: 14-15 -> 6-7
  } else {
    constexpr unsigned k = 0x03C003C0U, e = 0x4C004C00U;  // 16 + c
    out[0] = ((w << 6) & k) | e;
    out[1] = ((w << 2) & k) | e;
    out[2] = ((w >> 2) & k) | e;
    out[3] = ((w >> 6) & k) | e;
  }
}

struct DecodeArgs {
  unsigned kv_heads;
  const float* q;               // [rows][24][256], original frame
  const float* gate;            // [rows][24][256] or null
  float* out;                   // [rows][24][256]
  const std::uint8_t* records;  // this layer's record plane
  const std::uint32_t* blocks;  // logical block -> pool block
  const __half* k_rows;         // this layer's FP16 plane, rotated
  const __half* v_rows;
  float* scratch;              // [kv][split][row m][max, sum, 256 outputs]
  unsigned* counters;          // AR: one zeroed arrival counter per KV head
  const std::uint32_t* d_pos;  // first query position, or null
  unsigned start_pos;          // first query position without d_pos
  unsigned groups;             // quantized groups after the sink
  unsigned splits;             // quantized splits
  unsigned tail_blocks;        // 64-token FP16 tail blocks
};

__host__ __device__ constexpr unsigned SplitCount(const DecodeArgs& a) {
  return a.splits + kSinkBlocks + a.tail_blocks;
}

// Barrier for LDS traffic only: global loads in flight stay in flight.
// __syncthreads() would also drain them (s_waitcnt vmcnt(0)), which stops a
// block from overlapping the next group's loads with this group's math.
__device__ __forceinline__ void LdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// XOR exchange inside a 16-lane DPP row (row_xmask), on the ALU path.
template<int kMask>
__device__ __forceinline__ float XorDpp(float x) {
  return __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x),
                                         0x160 | kMask, 0xF, 0xF, false));
}
__device__ __forceinline__ float RowMax16(float x) {
  x = fmaxf(x, XorDpp<8>(x));
  x = fmaxf(x, XorDpp<4>(x));
  x = fmaxf(x, XorDpp<2>(x));
  return fmaxf(x, XorDpp<1>(x));
}
__device__ __forceinline__ float RowSum16(float x) {
  x += XorDpp<8>(x);
  x += XorDpp<4>(x);
  x += XorDpp<2>(x);
  return x + XorDpp<1>(x);
}

// Orders a k step's WMMAs before the next step's: the intrinsics are pure,
// and the IR otherwise regroups them per accumulator, keeping every k step's
// B fragment live at once (128 VGPRs for 16 steps).
template<unsigned N>
__device__ __forceinline__ void Pin(v8f (&acc)[N]) {
  if constexpr (N == 3)
    asm volatile("" : "+v"(acc[0]), "+v"(acc[1]), "+v"(acc[2]));
  else if constexpr (N == 2)
    asm volatile("" : "+v"(acc[0]), "+v"(acc[1]));
  else
    asm volatile("" : "+v"(acc[0]));
}

// Split combine of row m (of M) of one KV head by one wave: lane l owns
// output channels 8l..8l+7; the maxima are in base 2. Normalizes, rotates
// back and gates like the FP16 decode path.
__device__ __forceinline__ void CombineRow(const float* scratch,
                                           const float* gate, float* out,
                                           unsigned kv, unsigned m, unsigned M,
                                           unsigned nsplit, unsigned lane,
                                           unsigned kHeads) {
  const float* base =
      scratch +
      (static_cast<std::size_t>(kv) * nsplit * M + m) * kPartialStride;
  const std::size_t stride = static_cast<std::size_t>(M) * kPartialStride;
  float mx = -INFINITY;
  for (unsigned s = lane; s < nsplit; s += 32)
    mx = fmaxf(mx, base[s * stride]);
#pragma unroll
  for (unsigned mask = 1; mask < 32; mask <<= 1)
    mx = fmaxf(mx, __shfl_xor(mx, mask));
  float sum = 0.0F, y[8] = {};
  for (unsigned s0 = 0; s0 < nsplit; s0 += 32) {
    float e = 0.0F;
    if (s0 + lane < nsplit) {
      const float* p = base + (s0 + lane) * stride;
      e = p[0] == -INFINITY ? 0.0F : __builtin_amdgcn_exp2f(p[0] - mx);
      sum = fmaf(p[1], e, sum);
    }
    const unsigned count = min(32U, nsplit - s0);
    // Eight splits' loads in flight per step.
    for (unsigned j0 = 0; j0 < count; j0 += 8) {
      float2 x[8][4];
      float w[8];
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned jj = min(j0 + j, count - 1);
        w[j] = j0 + j < count ? __shfl(e, jj) : 0.0F;
        const auto* v = reinterpret_cast<const float2*>(
            base + (s0 + jj) * stride + 2 + 8 * lane);
#pragma unroll
        for (unsigned k = 0; k < 4; ++k)
          x[j][k] = v[k];
      }
#pragma unroll
      for (unsigned j = 0; j < 8; ++j)
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) {
          y[2 * k] = fmaf(w[j], x[j][k].x, y[2 * k]);
          y[2 * k + 1] = fmaf(w[j], x[j][k].y, y[2 * k + 1]);
        }
    }
  }
#pragma unroll
  for (unsigned mask = 1; mask < 32; mask <<= 1)
    sum += __shfl_xor(sum, mask);
#pragma unroll
  for (unsigned k = 0; k < 8; ++k)
    y[k] /= sum;
  Fwht(y, lane);
  const std::size_t index =
      (static_cast<std::size_t>(m / kGqa) * kHeads + kv * kGqa + m % kGqa) *
          kDim +
      8 * lane;
  float r[8];
#pragma unroll
  for (unsigned k = 0; k < 8; ++k) {
    r[k] = y[k] * 0.0625F;
    if (gate != nullptr)
      r[k] *= activation::GatedValue(1.0F, gate[index + k]);
  }
  reinterpret_cast<float4*>(out + index)[0] = float4{r[0], r[1], r[2], r[3]};
  reinterpret_cast<float4*>(out + index)[1] = float4{r[4], r[5], r[6], r[7]};
}

// Verification: one wave per (KV head, row), 8 per block.
__launch_bounds__(256) __global__
    void KvarnCombineKernel(const float* __restrict__ scratch,
                            const float* __restrict__ gate,
                            float* __restrict__ out, unsigned nsplit,
                            unsigned rows, unsigned kKvHeads) {
  const unsigned M = kGqa * rows;
  const unsigned pair = blockIdx.x * 8 + threadIdx.x / 32;
  if (pair < kKvHeads * M)
    CombineRow(scratch, gate, out, pair / M, pair % M, M, nsplit,
               threadIdx.x % 32, kKvHeads * kGqa);
}

template<int VBits, unsigned Rows>
__launch_bounds__(256) __global__ void KvarnDecodePartialsKernel(DecodeArgs a) {
  const unsigned kHeads = a.kv_heads * kGqa, kRowWidth = a.kv_heads * kDim;
  // No implicit contraction: which product of a sum the compiler fuses may
  // differ between row-count instances.
  constexpr auto record_layout = KvarnRecord(VBits);
  constexpr unsigned M = kGqa * Rows, MT = (M + 15) / 16, MR = MT * 16;
  constexpr unsigned kQStride = kDim + 8, kPStride = kGroup + 8;
  constexpr unsigned kVWords = kGroup * VBits / 32;  // words per channel
  // AR prefetches the next group's K into registers; verification, with
  // three times the accumulators, only its K scale pairs. V codes load at
  // the start of their own group.
  constexpr bool kPrefetch = Rows == 1;
  constexpr float kScoreScale = 0.0625F * kLog2e;
  __shared__ __align__(16) _Float16 q16[MR * kQStride];
  __shared__ __align__(16) _Float16 p16[MR * kPStride];
  __shared__ __align__(16) float wave_max[MR][8];
  __shared__ __align__(16) float wave_psum[MR][8];  // sum of P per wave
  // Sum of P * V zero minus FP16 P * code bias, per wave.
  __shared__ __align__(16) float wave_zsum[MR][8];
  __shared__ __align__(16) unsigned key_scale[kDim / 2], key_zero[kDim / 2];
  // Online-softmax state per row: the max double-buffered by chunk parity,
  // the sum (wave 0 only) and the chunk's rescale factor.
  __shared__ float row_max[2][MR], row_sum[MR], row_alpha[MR];

  const unsigned kv = blockIdx.x, split = blockIdx.z;
  const unsigned tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const unsigned sub = lane % 16, half = lane / 16;
  const unsigned length = (a.d_pos != nullptr ? *a.d_pos : a.start_pos) + Rows;
  const unsigned token = 16 * wave + sub;  // this lane's score column

  // q -> H q / 16 as FP16 rows; padding rows are zero.
  for (unsigned m = wave; m < MR; m += 8) {
    float y[8] = {};
    if (m < M) {
      const auto* src = reinterpret_cast<const float4*>(
          a.q +
          (static_cast<std::size_t>(m / kGqa) * kHeads + kv * kGqa + m % kGqa) *
              kDim +
          8 * lane);
      const float4 lo = src[0], hi = src[1];
      y[0] = lo.x, y[1] = lo.y, y[2] = lo.z, y[3] = lo.w;
      y[4] = hi.x, y[5] = hi.y, y[6] = hi.z, y[7] = hi.w;
      Fwht(y, lane);
    }
    _Float16 h[8];
#pragma unroll
    for (unsigned j = 0; j < 8; ++j)
      h[j] = static_cast<_Float16>(y[j] * 0.0625F);
    *reinterpret_cast<uint4*>(&q16[m * kQStride + 8 * lane]) =
        *reinterpret_cast<const uint4*>(h);
  }
  for (unsigned i = tid; i < MR * kPStride / 2; i += 256)
    reinterpret_cast<unsigned*>(p16)[i] = 0;
  if (tid < MR) {
    row_max[0][tid] = -INFINITY;
    row_sum[tid] = 0.0F;
  }
  v8f out[MT][2];
#pragma unroll
  for (unsigned mt = 0; mt < MT; ++mt) {
    out[mt][0] = v8f{};
    out[mt][1] = v8f{};
  }

  // Padding rows of a tile are skipped (M is even, so 2i < M - 16 mt covers
  // both half-waves); their P stays zero and their outputs unused.
  const auto Live = [](unsigned mt, unsigned i) { return mt * 16 + 2 * i < M; };
  // Scores in acc (scaled, masked) -> P * V scale of this lane's token in
  // LDS, per-wave sums of P and P * V zero, the row state for this chunk.
  // `between` runs after the first barrier, when no wave reads scores
  // inputs any more.
  const auto softmax = [&](v8f(&acc)[MT], unsigned parity, float value_scale,
                           float value_zero, float value_bias, auto&& between) {
#pragma unroll
    for (unsigned mt = 0; mt < MT; ++mt)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        if (!Live(mt, i))
          continue;
        const float v = RowMax16(acc[mt][i]);
        if (sub == 0)
          wave_max[mt * 16 + 2 * i + half][wave] = v;
      }
    LdsBarrier();
    between();
#pragma unroll
    for (unsigned mt = 0; mt < MT; ++mt)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        if (!Live(mt, i))
          continue;
        const unsigned row = mt * 16 + 2 * i + half;
        const float4 m0 = *reinterpret_cast<const float4*>(&wave_max[row][0]);
        const float4 m1 = *reinterpret_cast<const float4*>(&wave_max[row][4]);
        const float chunk = fmaxf(fmaxf(fmaxf(m0.x, m0.y), fmaxf(m0.z, m0.w)),
                                  fmaxf(fmaxf(m1.x, m1.y), fmaxf(m1.z, m1.w)));
        const float previous = row_max[parity][row];
        const float next = fmaxf(previous, chunk);
        const bool empty = next == -INFINITY;
        if (wave == 0 && sub == 0) {
          row_max[parity ^ 1][row] = next;
          row_alpha[row] =
              empty ? 1.0F : __builtin_amdgcn_exp2f(previous - next);
        }
        const float s = acc[mt][i];
        const float p =
            (empty || s == -INFINITY) ? 0.0F : __builtin_amdgcn_exp2f(s - next);
        const _Float16 ph = static_cast<_Float16>(p * value_scale);
        p16[row * kPStride + token] = ph;
        const float psum = RowSum16(p);
        const float z =
            fmaf(-static_cast<float>(ph), value_bias, p * value_zero);
        const float zsum = RowSum16(z);
        if (sub == 0) {
          wave_psum[row][wave] = psum;
          wave_zsum[row][wave] = zsum;
        }
      }
    LdsBarrier();
    if (wave == 0 && sub == 0)
#pragma unroll
      for (unsigned mt = 0; mt < MT; ++mt)
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
          if (!Live(mt, i))
            continue;
          const unsigned row = mt * 16 + 2 * i + half;
          const float4 s0 =
              *reinterpret_cast<const float4*>(&wave_psum[row][0]);
          const float4 s1 =
              *reinterpret_cast<const float4*>(&wave_psum[row][4]);
          const float s =
              ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w));
          row_sum[row] = fmaf(row_sum[row], row_alpha[row], s);
        }
  };
  // Loops over k steps, fully unrolled for register-held codes, rolled for
  // FP16 rows read from memory.
  const auto steps = [](auto unroll, unsigned count, auto&& step) {
    if constexpr (decltype(unroll)::value) {
#pragma unroll
      for (unsigned s = 0; s < 16; ++s)
        if (s < count)
          step(s);
    } else {
#pragma unroll 1
      for (unsigned s = 0; s < count; ++s)
        step(s);
    }
  };
  const auto scores = [&](auto unroll, auto build_k, v8f(&acc)[MT]) {
#pragma unroll
    for (unsigned mt = 0; mt < MT; ++mt)
      acc[mt] = v8f{};
    steps(unroll, kDim / 16, [&](unsigned ks) {
      const v16h b = build_k(ks);
#pragma unroll
      for (unsigned mt = 0; mt < MT; ++mt)
        acc[mt] = Wmma(LoadFrag(&q16[(mt * 16 + sub) * kQStride + 16 * ks]), b,
                       acc[mt]);
      Pin(acc);
    });
  };
  // spread: the k pairs of the product hold one token and a zero (8 steps
  // of 8 tokens for a 64-token FP16 block), so a causal boundary never
  // splits a pair.
  const auto values = [&](auto unroll, auto build_v, const float (&column)[2],
                          auto spread) {
    constexpr bool kSpread = decltype(spread)::value;
    // AR: the zero sums once per chunk, live rows only (verification would
    // hold 24 more registers across both products).
    constexpr bool kZerosOnce = Rows == 1;
    float zeros[kZerosOnce ? MT : 1][8];
    if constexpr (kZerosOnce)
#pragma unroll
      for (unsigned mt = 0; mt < MT; ++mt)
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
          zeros[mt][i] = 0.0F;
          if (!Live(mt, i))
            continue;
          const unsigned row = mt * 16 + 2 * i + half;
          const float4 z0 =
              *reinterpret_cast<const float4*>(&wave_zsum[row][0]);
          const float4 z1 =
              *reinterpret_cast<const float4*>(&wave_zsum[row][4]);
          zeros[mt][i] =
              ((z0.x + z0.y) + (z0.z + z0.w)) + ((z1.x + z1.y) + (z1.z + z1.w));
        }
#pragma unroll
    for (unsigned t = 0; t < 2; ++t) {
      v8f g[MT];
#pragma unroll
      for (unsigned mt = 0; mt < MT; ++mt)
        g[mt] = v8f{};
      steps(unroll, kSpread ? kTailBlockTokens / 8 : kGroup / 16,
            [&](unsigned kt) {
              const v16h b = build_v(t, kt);
#pragma unroll
              for (unsigned mt = 0; mt < MT; ++mt) {
                v16h fa;
                if constexpr (kSpread) {
                  const uint4 x = *reinterpret_cast<const uint4*>(
                      &p16[(mt * 16 + sub) * kPStride + 8 * kt]);
                  const u32x8 w = {x.x & 0xffffU, x.x >> 16,     x.y & 0xffffU,
                                   x.y >> 16,     x.z & 0xffffU, x.z >> 16,
                                   x.w & 0xffffU, x.w >> 16};
                  fa = __builtin_bit_cast(v16h, w);
                } else {
                  fa = LoadFrag(&p16[(mt * 16 + sub) * kPStride + 16 * kt]);
                }
                g[mt] = Wmma(fa, b, g[mt]);
              }
              Pin(g);
            });
#pragma unroll
      for (unsigned mt = 0; mt < MT; ++mt)
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
          if (!Live(mt, i))
            continue;
          const unsigned row = mt * 16 + 2 * i + half;
          float zero;
          if constexpr (kZerosOnce) {
            zero = zeros[mt][i];
          } else {
            const float4 z0 =
                *reinterpret_cast<const float4*>(&wave_zsum[row][0]);
            const float4 z1 =
                *reinterpret_cast<const float4*>(&wave_zsum[row][4]);
            zero = ((z0.x + z0.y) + (z0.z + z0.w)) +
                   ((z1.x + z1.y) + (z1.z + z1.w));
          }
          out[mt][t][i] = fmaf(row_alpha[row], out[mt][t][i],
                               column[t] * (g[mt][i] + zero));
        }
      // FP16 blocks of 7 and 8 rows: finish this pass's update here.
      // Otherwise the compiler sinks the t = 0 update past the t = 1
      // product, keeping its row alphas and zero sums live across it, and
      // spills (rows 8: 38 VGPRs; the pin is 6-8 % faster at 1K-4K; FN-F).
      // Pinning the quantized path too is mixed (rows 7 up to 4.5 % slower).
      if constexpr (kSpread && Rows >= 7)
#pragma unroll
        for (unsigned mt = 0; mt < MT; ++mt)
          asm volatile("" : "+v"(out[mt][t]));
    }
  };

  unsigned final_parity = 0;
  if (split < a.splits) {
    const unsigned begin = static_cast<unsigned>(
        static_cast<std::uint64_t>(split) * a.groups / a.splits);
    const unsigned end = static_cast<unsigned>(
        static_cast<std::uint64_t>(split + 1) * a.groups / a.splits);
    // One group's register-held inputs.
    struct KeyPart {
      uint4 codes[8];
      float column, value_scale, value_zero;
    };
    struct ValuePart {
      uint4 codes[2][kVWords / 4];
      float column[2];
    };
    const auto record_of = [&](unsigned group) {
      return a.records +
             (kv::RecordRow(a.blocks, group + 1) * a.kv_heads + kv) *
                 record_layout.bytes;
    };
    // Threads < 64: the K scale (< 32) or zero pairs, for the LDS copy.
    const auto load_scales = [&](unsigned group) {
      uint4 v{};
      if (tid < 64)
        v = reinterpret_cast<const uint4*>(
            record_of(group) + (tid < 32 ? record_layout.k_scale
                                         : record_layout.k_zero))[tid % 32];
      return v;
    };
    const auto load_keys = [&](unsigned group, KeyPart& k) {
      const std::uint8_t* record = record_of(group);
      const auto* krow = reinterpret_cast<const uint4*>(
          record + record_layout.k_codes + token * 128);
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        k.codes[i] = krow[i];
      const auto* scales = reinterpret_cast<const __half*>(record);
      k.column = __half2float(scales[record_layout.k_column / 2 + token]) *
                 kScoreScale;
      k.value_scale = __half2float(scales[record_layout.v_scale / 2 + token]);
      k.value_zero = __half2float(scales[record_layout.v_zero / 2 + token]);
    };
    const auto load_values = [&](unsigned group, ValuePart& v) {
      const std::uint8_t* record = record_of(group);
#pragma unroll
      for (unsigned t = 0; t < 2; ++t) {
        const unsigned channel = 16 * (wave + 8 * t) + sub;
        const auto* vrow =
            reinterpret_cast<const uint4*>(record + record_layout.v_codes +
                                           channel * record_layout.v_row_bytes);
#pragma unroll
        for (unsigned i = 0; i < kVWords / 4; ++i)
          v.codes[t][i] = vrow[i];
        v.column[t] = __half2float(reinterpret_cast<const __half*>(
            record + record_layout.v_column)[channel]);
      }
    };
    const auto stage_scales = [&](const uint4& v) {
      if (tid < 64)
        reinterpret_cast<uint4*>(tid < 32 ? key_scale : key_zero)[tid % 32] = v;
    };
    // The code bias of this lane's token in the V fragments.
    const float value_bias =
        VBits == 2 ? CodeBias<2>(sub / 2) : CodeBias<4>((sub % 8) / 2);
    KeyPart keys{};
    ValuePart vals{};
    if (begin < end) {
      stage_scales(load_scales(begin));
      if constexpr (kPrefetch)
        load_keys(begin, keys);
    }
    LdsBarrier();
    for (unsigned group = begin; group < end; ++group) {
      const bool more = group + 1 < end;
      const uint4 next_scales = more ? load_scales(group + 1) : uint4{};
      KeyPart next_keys{};
      if constexpr (kPrefetch) {
        if (more)
          load_keys(group + 1, next_keys);
      } else {
        load_keys(group, keys);
      }
      load_values(group, vals);

      v8f acc[MT];
      scores(
          std::true_type{},
          [&](unsigned ks) {
            const uint4 v = keys.codes[ks / 2];
            const unsigned w0 = (ks & 1) != 0 ? v.z : v.x;
            const unsigned w1 = (ks & 1) != 0 ? v.w : v.y;
            const auto* s4 = reinterpret_cast<const uint4*>(key_scale);
            const auto* z4 = reinterpret_cast<const uint4*>(key_zero);
            const uint4 s0 = s4[2 * ks], s1 = s4[2 * ks + 1];
            const uint4 z0 = z4[2 * ks], z1 = z4[2 * ks + 1];
            const unsigned sv[8] = {s0.x, s0.y, s0.z, s0.w,
                                    s1.x, s1.y, s1.z, s1.w};
            const unsigned zv[8] = {z0.x, z0.y, z0.z, z0.w,
                                    z1.x, z1.y, z1.z, z1.w};
            u32x8 b;
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
              b[j] = Dequant2((w0 >> (4 * j)) & 0x000F000FU, sv[j], zv[j]);
              b[4 + j] =
                  Dequant2((w1 >> (4 * j)) & 0x000F000FU, sv[4 + j], zv[4 + j]);
            }
            return __builtin_bit_cast(v16h, b);
          },
          acc);
#pragma unroll
      for (unsigned mt = 0; mt < MT; ++mt)
        acc[mt] *= keys.column;
      // The next group's K scales replace this group's once every wave is
      // past its scores; the second softmax barrier publishes them.
      softmax(acc, (group - begin) & 1, keys.value_scale, keys.value_zero,
              value_bias, [&] {
                if (more)
                  stage_scales(next_scales);
              });
      values(
          std::true_type{},
          [&](unsigned t, unsigned kt) {
            u32x8 b;
            if constexpr (VBits == 2) {
              const uint4 v = vals.codes[t][kt / 4];
              const unsigned w = kt % 4 == 0   ? v.x
                                 : kt % 4 == 1 ? v.y
                                 : kt % 4 == 2 ? v.z
                                               : v.w;
              unsigned o[8];
              BiasedCodes<2>(w, o);
#pragma unroll
              for (unsigned j = 0; j < 8; ++j)
                b[j] = o[j];
            } else {
              const uint4 v = vals.codes[t][kt / 2];
              unsigned lo[4], hi[4];
              BiasedCodes<4>((kt & 1) != 0 ? v.z : v.x, lo);
              BiasedCodes<4>((kt & 1) != 0 ? v.w : v.y, hi);
#pragma unroll
              for (unsigned j = 0; j < 4; ++j) {
                b[j] = lo[j];
                b[4 + j] = hi[j];
              }
            }
            return __builtin_bit_cast(v16h, b);
          },
          vals.column, std::false_type{});
      if constexpr (kPrefetch)
        keys = next_keys;
    }
    final_parity = (end - begin) & 1;
  } else {
    // An FP16 block: 64 positions of the sink, or of the tail after the
    // quantized groups, one chunk with spread PV pairs.
    LdsBarrier();
    const unsigned block = split - a.splits;
    const unsigned first = block < kSinkBlocks
                               ? block * kTailBlockTokens
                               : kGroup * (1 + a.groups) +
                                     (block - kSinkBlocks) * kTailBlockTokens;
    const unsigned limit = block < kSinkBlocks ? kKvarnSinkTokens : length;
    const unsigned count =
        first < limit ? min(kTailBlockTokens, limit - first) : 0;
    // The block's rows are consecutive: a sink half or one half of a group
    // in the ring.
    const std::size_t block_offset =
        static_cast<std::size_t>(KvarnFp16Row(first)) * kRowWidth + kv * kDim;
    const __half* vbase = a.v_rows + block_offset;
    // Lanes past the block's 64 tokens (waves 4-7) score nothing.
    const __half* krow =
        a.k_rows + block_offset +
        static_cast<std::size_t>(token < count ? token : 0) * kRowWidth;
    const float ones[2] = {1.0F, 1.0F};
    if (count != 0) {
      v8f acc[MT];
      scores(
          std::false_type{},
          [&](unsigned ks) {
            const auto* p = reinterpret_cast<const uint4*>(krow + 16 * ks);
            const uint4 lo = p[0], hi = p[1];
            const u32x8 w = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            return __builtin_bit_cast(v16h, w);
          },
          acc);
      const unsigned position = first + token;
#pragma unroll
      for (unsigned mt = 0; mt < MT; ++mt)
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
          const unsigned row = mt * 16 + 2 * i + half;
          const unsigned last = length - Rows + (row < M ? row / kGqa : 0);
          acc[mt][i] = (token < count && position <= last)
                           ? acc[mt][i] * kScoreScale
                           : -INFINITY;
        }
      softmax(acc, 0, 1.0F, 0.0F, 0.0F, [] {});
      values(
          std::false_type{},
          [&](unsigned t, unsigned kt) {
            const unsigned channel = 16 * (wave + 8 * t) + sub;
            v16h b;
#pragma unroll
            for (unsigned k = 0; k < 8; ++k) {
              const unsigned tk = 8 * kt + k;
              b[2 * k] =
                  tk < count
                      ? static_cast<_Float16>(__half2float(
                            vbase[static_cast<std::size_t>(tk) * kRowWidth +
                                  channel]))
                      : static_cast<_Float16>(0.0F);
              b[2 * k + 1] = static_cast<_Float16>(0.0F);
            }
            return b;
          },
          ones, std::true_type{});
      final_parity = 1;
    }
  }

  const unsigned nsplit = SplitCount(a);
  float* partial = a.scratch + (static_cast<std::size_t>(kv) * nsplit + split) *
                                   M * kPartialStride;
#pragma unroll
  for (unsigned mt = 0; mt < MT; ++mt)
#pragma unroll
    for (unsigned t = 0; t < 2; ++t)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned row = mt * 16 + 2 * i + half;
        if (row < M)
          partial[row * kPartialStride + 2 + 16 * (wave + 8 * t) + sub] =
              out[mt][t][i];
      }
  if (wave == 0 && sub == 0)
#pragma unroll
    for (unsigned mt = 0; mt < MT; ++mt)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned row = mt * 16 + 2 * i + half;
        if (row < M) {
          partial[row * kPartialStride] = row_max[final_parity][row];
          partial[row * kPartialStride + 1] = row_sum[row];
        }
      }
  if constexpr (Rows == 1) {
    // The last block of this KV head to finish combines its splits.
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      const unsigned done = atomicAdd(&a.counters[kv], 1U);
      last = done == nsplit - 1;
      if (last)
        a.counters[kv] = 0;
    }
    __syncthreads();
    if (!last)
      return;
    __threadfence();
    for (unsigned m = wave; m < M; m += 8)
      CombineRow(a.scratch, a.gate, a.out, kv, m, M, nsplit, lane, kHeads);
  }
}

// The six-head decode WMMA uses two eight-channel fragments per lane.
// Narrower heads use the common per-query or prefill WMMA row kernels.
template<unsigned Width, int Bits>
struct NarrowRows {
  static constexpr unsigned channels = Width / 32;
  const float *q, *gate;
  float* output;
  kv::PackArgs cache;
  const unsigned* position;
  unsigned first_query;
  struct Row {
    const NarrowRows& map;
    unsigned row, local_kv;
    size_t offset;
    __device__ unsigned Dimension(unsigned i, unsigned lane) const {
      return channels * lane + i;
    }
    __device__ float Query(unsigned d) const { return map.q[offset + d]; }
    __device__ int Begin() const { return 0; }
    __device__ int End() const {
      return (map.position ? *map.position : map.cache.start) + row + 1;
    }
    __device__ float Sink() const { return -INFINITY; }
    __device__ void Prepare(float (&q)[channels]) const {
      kvarn_detail::Fwht(q, threadIdx.x % 32);
      for (auto& x : q)
        x *= rsqrtf(float(Width));
    }
    template<bool KeyPlane>
    __device__ float Read(unsigned t, unsigned d) const {
      const auto& c = map.cache;
      if constexpr (!Bits) {
        if constexpr (KeyPlane)
          return float(
              c.packed_k[(size_t{local_kv} * c.length + t) * Width + d]);
        const size_t padded = (size_t{c.length} + 15) / 16 * 16;
        return float(
            c.packed_v[(size_t{local_kv} * padded + (t / 16) * 16) * Width +
                       d * 16 + t % 16]);
      } else {
        const unsigned group = t / kGroup;
        if (group && group <= c.groups) {
          using Reader = attention::PagedPairRecords<
              4, Bits, KvarnValueOrder::kChannelMajor, Width>;
          const size_t record =
              kv::RecordRow(c.blocks, group) * c.kv_heads + local_kv;
          return Reader{}.template Read<KeyPlane>(
              c.records + record * Reader::layout.bytes, t % kGroup, d);
        }
        return float(
            (KeyPlane
                 ? c.k_rows
                 : c.v_rows)[(size_t{KvarnFp16Row(t)} * c.kv_heads + local_kv) *
                                 Width +
                             d]);
      }
    }
    __device__ float Key(unsigned t, unsigned d) const {
      return Read<true>(t, d);
    }
    __device__ float Value(unsigned t, unsigned d) const {
      return Read<false>(t, d);
    }
    __device__ float Score(float dot, int) const {
      return dot * rsqrtf(float(Width));
    }
    __device__ void Finish(float (&y)[channels]) const {
      kvarn_detail::Fwht(y, threadIdx.x % 32);
      for (auto& x : y)
        x *= rsqrtf(float(Width));
    }
    __device__ void Store(unsigned d, float value, float, float sum) const {
      const float gate =
          map.gate ? activation::GatedValue(1.F, map.gate[offset + d]) : 1.F;
      map.output[offset + d] = sum ? value / sum * gate : 0.F;
    }
  };
  __device__ Row operator()(unsigned token, unsigned head, unsigned) const {
    const unsigned row = first_query + token;
    const size_t offset =
        (size_t{row} * cache.kv_heads * kGqa + cache.first_head * kGqa + head) *
        Width;
    return {*this, row, head / kGqa, offset};
  }
};

template<int VBits, unsigned Rows>
void LaunchPartials(const DecodeArgs& args, hipStream_t stream) {
  const dim3 grid(args.kv_heads, 1, SplitCount(args));
  KvarnDecodePartialsKernel<VBits, Rows><<<grid, 256, 0, stream>>>(args);
}

template<int VBits>
void LaunchPartialsRows(const DecodeArgs& args, unsigned rows,
                        hipStream_t stream) {
  switch (rows) {
    case 1:
      return LaunchPartials<VBits, 1>(args, stream);
    case 2:
      return LaunchPartials<VBits, 2>(args, stream);
    case 3:
      return LaunchPartials<VBits, 3>(args, stream);
    case 4:
      return LaunchPartials<VBits, 4>(args, stream);
    case 5:
      return LaunchPartials<VBits, 5>(args, stream);
    case 6:
      return LaunchPartials<VBits, 6>(args, stream);
    case 7:
      return LaunchPartials<VBits, 7>(args, stream);
    case 8:
      return LaunchPartials<VBits, 8>(args, stream);
    default:
      throw std::invalid_argument("KVarN attention takes 1 to 8 query rows");
  }
}

}  // namespace

void LaunchKvarnDecodeAttention(const float* q, const float* gate,
                                const KvarnKvView& kv, float* out_context,
                                std::uint32_t layer, const std::uint32_t* d_pos,
                                std::uint32_t start_pos, std::uint32_t rows,
                                std::uint32_t groups, std::uint32_t splits,
                                std::span<float> scratch, hipStream_t stream) {
  const unsigned kKvHeads = kv.kv_heads;
  const std::size_t kRowWidth = std::size_t{kKvHeads} * kv.head_dim,
                    kFp16LayerElements = kKvarnFp16Tokens * kRowWidth;
  if (!kKvHeads)
    throw std::invalid_argument("KVarN needs a KV head");
  if (rows == 0 || rows > kKvarnMaxRows)
    throw std::invalid_argument("KVarN attention takes 1 to 8 query rows");
  if (splits == 0)
    splits = SelectKvarnDecodeSplits(groups, kv.value_bits);
  if (splits > groups || (groups != 0 && splits == 0))
    throw std::invalid_argument("KVarN splits must cover the quantized groups");
  const std::uint32_t first = kGroup * (1 + groups);
  if (groups != 0 && start_pos < first)
    throw std::invalid_argument(
        "KVarN queries must not precede the end of the quantized groups");
  const std::uint32_t end = start_pos + rows;
  const std::uint32_t tail = end > first ? end - first : 0;
  const std::uint32_t tail_blocks =
      (tail + kTailBlockTokens - 1) / kTailBlockTokens;
  if (tail_blocks > kKvarnMaxTailBlocks)
    throw std::invalid_argument("KVarN FP16 tail exceeds its blocks");
  const DecodeArgs args{
      .kv_heads = kv.kv_heads,
      .q = q,
      .gate = gate,
      .out = out_context,
      .records = kv.records + layer * kv.records_layer_pitch,
      .blocks = kv.blocks,
      .k_rows =
          static_cast<const __half*>(kv.k_rows) + layer * kFp16LayerElements,
      .v_rows =
          static_cast<const __half*>(kv.v_rows) + layer * kFp16LayerElements,
      .scratch = scratch.data(),
      .counters = kv.counters,
      .d_pos = d_pos,
      .start_pos = start_pos,
      .groups = groups,
      .splits = splits,
      .tail_blocks = tail_blocks,
  };
  if (kv.head_dim != kDim) {
    detail::EmitAttentionDispatch("decode_per_query_kvarn", "");
    const kv::PackArgs view{.kv_heads = kv.kv_heads,
                            .records = args.records,
                            .blocks = args.blocks,
                            .k_rows = args.k_rows,
                            .v_rows = args.v_rows,
                            .start = start_pos,
                            .groups = groups};
    VisitKvarnWidth(kv.head_dim, [&]<unsigned Width>() {
      if constexpr (Width != kDim) {
        const auto launch = [&]<int Bits>() {
          attention::LaunchPerQuery<Width>(
              NarrowRows<Width, Bits>{q, gate, out_context, view, d_pos, 0},
              rows, kv.kv_heads * kGqa, 1, stream);
        };
        if (kv.value_bits == 2)
          launch.template operator()<2>();
        else if (kv.value_bits == 4)
          launch.template operator()<4>();
        else
          throw std::invalid_argument("KVarN value codes are 2 or 4 bits");
      }
    });
    return;
  }
  if (scratch.size() <
      KvarnScratchElements(rows, splits, kv.kv_heads, kv.head_dim))
    throw std::invalid_argument("KVarN attention scratch is too small");
  if (rows == 1 && kv.counters == nullptr)
    throw std::invalid_argument("KVarN decode needs its arrival counters");
  detail::EmitAttentionDispatch(kv.value_bits == 2
                                    ? "decode_split_k_kvarn_k4v2"
                                    : "decode_split_k_kvarn_k4v4",
                                "");
  if (kv.value_bits == 2)
    LaunchPartialsRows<2>(args, rows, stream);
  else if (kv.value_bits == 4)
    LaunchPartialsRows<4>(args, rows, stream);
  else
    throw std::invalid_argument("KVarN value codes are 2 or 4 bits");
  // AR combines inside the partials launch; verification (up to 48 rows per
  // KV head) in a wave-per-row launch.
  if (rows > 1)
    KvarnCombineKernel<<<(kKvHeads * kGqa * rows + 7) / 8, 256, 0, stream>>>(
        scratch.data(), gate, out_context, SplitCount(args), rows, kv.kv_heads);
}

void LaunchKvarnPassAttention(const float* q, const float* k, const float* v,
                              const float* gate, const KvarnKvView& kv,
                              float* out_context, std::uint32_t layer,
                              std::uint32_t start, std::uint32_t rows,
                              const KvarnPassPlan& plan,
                              std::span<float> scratch, hipStream_t stream) {
  LaunchKvarnWriteRows(k, v, kv, layer, nullptr, start, rows, stream);
  const std::uint32_t split =
      plan.boundary != 0 ? std::min(plan.boundary - start, rows) : rows;
  if (plan.boundary != 0)
    LaunchKvarnFlush(kv, 1, (plan.boundary >> kKvarnGroupShift) - 1, 1, stream,
                     layer);
  // Rows attend in launches of at most kKvarnMaxRows; each slice reads the
  // groups of its side of the boundary, as a decode step at its position.
  const std::size_t kWidth = std::size_t{kv.kv_heads} * kGqa * kv.head_dim;
  for (std::uint32_t first = 0; first < rows;) {
    const std::uint32_t side_end = first < split ? split : rows;
    const std::uint32_t count = std::min(kKvarnMaxRows, side_end - first);
    LaunchKvarnDecodeAttention(
        q + first * kWidth, gate == nullptr ? nullptr : gate + first * kWidth,
        kv, out_context + first * kWidth, layer, nullptr, start + first, count,
        plan.read_groups + (first < split ? 0 : 1), 0, scratch, stream);
    first += count;
  }
}

void LaunchKvarnPrefillAttention(const float* q, const float* k, const float* v,
                                 const float* gate, const KvarnKvView& kv,
                                 float* out_context, std::uint32_t layer,
                                 std::uint32_t start, std::uint32_t rows,
                                 const KvarnPrefillPlan& plan,
                                 std::span<float> packed_k_workspace,
                                 std::span<float> packed_v_workspace,
                                 std::span<std::uint16_t> staging,
                                 std::size_t first_query, hipStream_t stream) {
  const unsigned kKvHeads = kv.kv_heads;
  const std::size_t kRowWidth = std::size_t{kKvHeads} * kv.head_dim,
                    kFp16LayerElements = kKvarnFp16Tokens * kRowWidth;
  if (!kKvHeads)
    throw std::invalid_argument("KVarN needs a KV head");
  if (rows == 0)
    return;
  if (first_query >= rows)
    throw std::invalid_argument("KVarN first query exceeds prefill rows");
  const std::uint32_t length = start + rows;
  const std::uint32_t heads_per_group = KvarnPrefillHeadsPerGroup(
      length, packed_k_workspace.size_bytes(), packed_v_workspace.size_bytes(),
      kv.kv_heads, kv.head_dim);
  if (heads_per_group == 0)
    throw std::length_error("KVarN prefill workspace holds no KV head");
  if (staging.size() < 2 * KvarnStagingRows(rows) * kRowWidth)
    throw std::length_error("KVarN prefill staging is too small");
  detail::EmitAttentionDispatch(kv.value_bits == 2 ? "prefill_wmma_kvarn_k4v2"
                                                   : "prefill_wmma_kvarn_k4v4",
                                "");
  const auto* layer_k =
      static_cast<const __half*>(kv.k_rows) + layer * kFp16LayerElements;
  const auto* layer_v =
      static_cast<const __half*>(kv.v_rows) + layer * kFp16LayerElements;
  const std::uint8_t* layer_records =
      kv.records + layer * kv.records_layer_pitch;
  for (std::uint32_t first = 0; first < kKvHeads; first += heads_per_group) {
    const auto heads = std::min(heads_per_group, kKvHeads - first);
    const kv::PackArgs args{
        .kv_heads = kv.kv_heads,
        .records = layer_records,
        .blocks = kv.blocks,
        .k_rows = layer_k,
        .v_rows = layer_v,
        .k = k,
        .v = v,
        .packed_k = reinterpret_cast<__half*>(packed_k_workspace.data()),
        .packed_v = reinterpret_cast<__half*>(packed_v_workspace.data()),
        .start = start,
        .length = length,
        .groups = plan.read_groups,
        .first_head = first,
    };
    kv::PackRecords(args, heads, kv.head_dim, kv.value_bits, stream);
    if (kv.head_dim == kDim) {
      LaunchPackedHeadsAttention(q, gate, args.packed_k, args.packed_v,
                                 out_context, start, rows, first, heads,
                                 first_query, kKvHeads, kGqa, stream);
    } else {
      VisitKvarnWidth(kv.head_dim, [&]<unsigned Width>() {
        if constexpr (Width != kDim)
          attention::LaunchWmmaRows<Width>(
              NarrowRows<Width, 0>{q, gate, out_context, args, nullptr,
                                   static_cast<unsigned>(first_query)},
              rows - first_query, heads * kGqa, stream);
      });
    }
  }

  kv::StoreChunk(k, v, kv, layer, start, rows, plan, staging, stream);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
