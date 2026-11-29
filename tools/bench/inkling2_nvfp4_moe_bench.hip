// Inkling 2 Mini NVFP4 expert prefill kernels (src/models/inkling2/hip/fast.hip
// k_gu128 / k_g128, the integer tier's F16-WMMA MoE of a 4,096-token ubatch)
// against candidate variants on the same routed items: time per launch and
// whether every output byte matches the production kernel.
//
// I10: production now prefetches each step's activation fragments across the
// LDS-only barriers and dequantises with fewer v_perms. The I9 kernels are
// kept below (`*_i9`, verbatim but renamed) as the timing and byte reference;
// the I10 cases print "vs I9 bytes IDENTICAL" when every output byte matches.
//
//   build: see build/b1/pass-20261129i9 (clang -x hip, pinned closure)
//   run:   inkling2_nvfp4_moe_bench [reps]
//   I10: build/b1/i10/bench-build.sh (same flags), binary build/b1/i10/bin/
//
// Data: 128 experts of random NVFP4 blocks (nibbles uniform, E4M3 block
// scales 0x30-0x3F, per-expert scale 1), 4,096 tokens of N(0, 1) F16 inputs,
// 8 distinct uniformly random experts per token (32,768 pairs), MoeRoute's
// 128-pair items, as MoeGuPrefill / MoeDownPrefill launch them.
#include "src/models/inkling2/hip/fast.hip"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace gufo::models::inkling2::fast {
namespace {

// ---- I9 production kernels (HEAD 45321b4a), the I10 reference ----
__device__ __forceinline__ void nib4_to_half_i9(uint32_t n, uint32_t& a,
                                             uint32_t& b) {
  uint32_t m = n & 0x07070707u, t = (n << 4) & 0x80808080u;
  uint32_t sA = __builtin_amdgcn_perm(m, 0x0C0C0C0Cu, 0x05000400u),
           sB = __builtin_amdgcn_perm(m, 0x0C0C0C0Cu, 0x07000600u);
  a = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, sA) |
      __builtin_amdgcn_perm(t, 0u, 0x050C040Cu);
  b = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, sB) |
      __builtin_amdgcn_perm(t, 0u, 0x070C060Cu);
}
__device__ __forceinline__ v16h dq_nv16_i9(uint32_t w0, uint32_t w1, float ds) {
  v8u r;
  uint32_t a, b;
  nib4_to_half_i9(w0 & 0x0F0F0F0Fu, a, b);
  r[0] = a;
  r[1] = b;
  nib4_to_half_i9(w1 & 0x0F0F0F0Fu, a, b);
  r[2] = a;
  r[3] = b;
  nib4_to_half_i9((w0 >> 4) & 0x0F0F0F0Fu, a, b);
  r[4] = a;
  r[5] = b;
  nib4_to_half_i9((w1 >> 4) & 0x0F0F0F0Fu, a, b);
  r[6] = a;
  r[7] = b;
  return __builtin_bit_cast(v16h, r) * (_Float16)ds;
}
// MoE gate/up + SITU for 128-token items: 8 waves, each 32 tokens x (32 gate +
// 32 up) channels, so six LDS loads feed eight WMMAs (k_gemm4: four feed four).
// Same dequantisation, WMMA operand order and ascending-k accumulation per
// output as k_gemm4<FMT, 1, ...>, so the results are identical.
template<int FMT>
__global__ void __launch_bounds__(256) k_gu128_i9(GP3 p, int rgn) {
  constexpr int FF = 1152, STR = 72, BM = 128, K = 2304, NK = K / 64;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  // Only the dequantised weights go through LDS. A WMMA A operand is one token
  // row of 16 consecutive k values per lane, so each wave loads its activations
  // from global memory.
  __shared__ _Float16 Ws[BM * STR];
  const int total = *p.nitems * rgn;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15,
            hi = lane >> 4, cg = wave & 1, tg = wave >> 1;
  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    const int item = unit / rgn, rgi = unit % rgn;
    const int e = p.item_e[item], start = p.item_start[item],
              n = p.item_n[item];
    const uint8_t* We = p.W + (size_t)e * p.wexp;
    // LDS row wr: 16-channel group h2, gate (sub 0) or up (sub 1), channel r.
    const int wr = tid >> 1, wh = tid & 1;
    const int srow =
        (((wr >> 4) & 1) ? FF : 0) + rgi * 64 + (wr >> 5) * 16 + (wr & 15);
    const uint8_t* wp = We + (size_t)srow * RB;
    const _Float16* arow[2];
#pragma unroll
    for (int t = 0; t < 2; t++) {
      const int row = tg * 32 + 16 * t + ln;
      const int pos = row < n ? start + row : start;
      arow[t] = p.ah + (size_t)p.actrow[pos] * K;
    }
    uint32_t raw[9];
    auto gload = [&](int kb) {
      if (FMT == FMT_NVFP4) {
        const uint8_t* b = wp + (size_t)kb * 36;
        raw[0] = *(const uint32_t*)b;
        v4u q = *(const v4u_a4*)(b + 4 + 16 * wh);
        raw[1] = q.x;
        raw[2] = q.y;
        raw[3] = q.z;
        raw[4] = q.w;
      } else {
        const uint8_t* b = wp + (size_t)(2 * kb + wh) * 34;
        raw[0] = *(const uint16_t*)b;
        v4u a = *(const v4u_a2*)(b + 2), c = *(const v4u_a2*)(b + 18);
        raw[1] = a.x;
        raw[2] = a.y;
        raw[3] = a.z;
        raw[4] = a.w;
        raw[5] = c.x;
        raw[6] = c.y;
        raw[7] = c.z;
        raw[8] = c.w;
      }
    };
    auto sstore = [&]() {
      _Float16* dst = &Ws[wr * STR + 32 * wh];
      if (FMT == FMT_NVFP4) {
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
          float ds = ue4m3((raw[0] >> (16 * wh + 8 * s2)) & 0xFFu);
          *(v16h_a16*)(dst + 16 * s2) =
              dq_nv16_i9(raw[1 + 2 * s2], raw[2 + 2 * s2], ds);
        }
      } else {
        float d = __half2float(__ushort_as_half((unsigned short)raw[0]));
        *(v16h_a16*)dst = dq_q8_16((v4u){raw[1], raw[2], raw[3], raw[4]}, d);
        *(v16h_a16*)(dst + 16) =
            dq_q8_16((v4u){raw[5], raw[6], raw[7], raw[8]}, d);
      }
    };
    v8f facc[2][2][2];  // [token tile][channel tile][gate, up]
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int c = 0; c < 2; c++)
        facc[t][c][0] = facc[t][c][1] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    gload(0);
    sstore();
    __syncthreads();
    // 16-token tiles wholly past the item's end are padding: their WMMAs are
    // skipped.
    const bool live[2] = {tg * 32 < n, tg * 32 + 16 < n};
    for (int kb = 0; kb < NK; kb++) {
      v16h a[2][4];
#pragma unroll
      for (int t = 0; t < 2; t++)
        if (live[t])
#pragma unroll
          for (int ks = 0; ks < 4; ks++)
            a[t][ks] = *(const v16h_a16*)(arow[t] + kb * 64 + ks * 16);
      if (kb + 1 < NK)
        gload(kb + 1);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        v16h bf[2][2];
#pragma unroll
        for (int c = 0; c < 2; c++)
#pragma unroll
          for (int g = 0; g < 2; g++)
            bf[c][g] = *(
                const v16h_a16*)&Ws[(((2 * cg + c) * 32) + 16 * g + ln) * STR +
                                    ks * 16];
#pragma unroll
        for (int t = 0; t < 2; t++)
          if (live[t])
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
              for (int g = 0; g < 2; g++)
                facc[t][c][g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    a[t][ks], bf[c][g], facc[t][c][g]);
      }
      __syncthreads();
      if (kb + 1 < NK) {
        sstore();
        __syncthreads();
      }
    }
    const float esc = p.escale ? p.escale[e] : 1.f;
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int c = 0; c < 2; c++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int pl = tg * 32 + 16 * t + 2 * i + hi;
          if (pl >= n)
            continue;
          const int j = rgi * 64 + (2 * cg + c) * 16 + ln;
          p.outh[(size_t)(start + pl) * FF + j] =
              (_Float16)situ(facc[t][c][0][i] * esc, facc[t][c][1][i] * esc);
        }
  }
}

// Dense (EPI 0) and MoE down (EPI 2) products for 128-token items: 8 waves over
// 128 tokens x 128 rows, each wave 32 tokens x 64 rows (six LDS/global loads
// feed eight WMMAs). Weights go through LDS, activations straight from global
// memory. Same dequantisation, WMMA operand order, ascending-k accumulation and
// epilogue arithmetic per output as k_gemm4<FMT, EPI, ...>.
template<int FMT, int EPI, int K>
__device__ __forceinline__ void g128_unit_i9(const GP3& p, int unit, int rgn,
                                          _Float16* Ws, int* Ps, float* Pw) {
  constexpr int STR = 72, BM = 128, NK = K / 64;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15,
            hi = lane >> 4, cg = wave & 1, tg = wave >> 1;
  {
    const int item = unit / rgn, rgi = unit % rgn;
    const int e = p.item_e[item], start = p.item_start[item],
              n = p.item_n[item];
    const uint8_t* We = p.W + (size_t)e * p.wexp;
    const int wr = tid >> 1, wh = tid & 1;
    const uint8_t* wp = We + (size_t)(rgi * BM + wr) * RB;
    const _Float16* arow[2];
#pragma unroll
    for (int t = 0; t < 2; t++) {
      const int row = tg * 32 + 16 * t + ln;
      const int pos = row < n ? start + row : start;
      arow[t] = p.ah + (size_t)(p.actrow ? p.actrow[pos] : pos) * K;
    }
    uint32_t raw[9];
    auto gload = [&](int kb) {
      if (FMT == FMT_NVFP4) {
        const uint8_t* b = wp + (size_t)kb * 36;
        raw[0] = *(const uint32_t*)b;
        v4u q = *(const v4u_a4*)(b + 4 + 16 * wh);
        raw[1] = q.x;
        raw[2] = q.y;
        raw[3] = q.z;
        raw[4] = q.w;
      } else {
        const uint8_t* b = wp + (size_t)(2 * kb + wh) * 34;
        raw[0] = *(const uint16_t*)b;
        v4u a = *(const v4u_a2*)(b + 2), c = *(const v4u_a2*)(b + 18);
        raw[1] = a.x;
        raw[2] = a.y;
        raw[3] = a.z;
        raw[4] = a.w;
        raw[5] = c.x;
        raw[6] = c.y;
        raw[7] = c.z;
        raw[8] = c.w;
      }
    };
    auto sstore = [&]() {
      _Float16* dst = &Ws[wr * STR + 32 * wh];
      if (FMT == FMT_NVFP4) {
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
          float ds = ue4m3((raw[0] >> (16 * wh + 8 * s2)) & 0xFFu);
          *(v16h_a16*)(dst + 16 * s2) =
              dq_nv16_i9(raw[1 + 2 * s2], raw[2 + 2 * s2], ds);
        }
      } else {
        float d = __half2float(__ushort_as_half((unsigned short)raw[0]));
        *(v16h_a16*)dst = dq_q8_16((v4u){raw[1], raw[2], raw[3], raw[4]}, d);
        *(v16h_a16*)(dst + 16) =
            dq_q8_16((v4u){raw[5], raw[6], raw[7], raw[8]}, d);
      }
    };
    v8f facc[2][4];  // [token tile][16-row tile]
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int r = 0; r < 4; r++)
        facc[t][r] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    // MoE down: the item's (token, slot) rows and weights for the epilogue,
    // loaded now instead of beside the stores.
    if (EPI == 2 && tid < 128) {
      const int pd = start + (tid < n ? tid : 0);
      Ps[tid] = p.pair[pd];
      Pw[tid] = p.posw[pd];
    }
    gload(0);
    sstore();
    __syncthreads();
    // 16-token tiles wholly past the item's end are padding: their WMMAs are
    // skipped.
    const bool live[2] = {tg * 32 < n, tg * 32 + 16 < n};
    // The live tiles are wave-uniform: one straight-line body per count, so the
    // LDS loads of the next k-step overlap the WMMAs of this one.
    // NTC 1 or 2: that many live tiles, no checks; 0: check each tile.
    auto step = [&](int kb, auto ntc, const bool* lv) {
      constexpr int NTC = decltype(ntc)::value, NTL = NTC ? NTC : 2;
      v16h a[NTL][4];
#pragma unroll
      for (int t = 0; t < NTL; t++)
        if (NTC || lv[t])
#pragma unroll
          for (int ks = 0; ks < 4; ks++)
            a[t][ks] = *(const v16h_a16*)(arow[t] + kb * 64 + ks * 16);
      if (kb + 1 < NK)
        gload(kb + 1);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        v16h bf[4];
#pragma unroll
        for (int r = 0; r < 4; r++)
          bf[r] =
              *(const v16h_a16*)&Ws[(cg * 64 + 16 * r + ln) * STR + ks * 16];
#pragma unroll
        for (int t = 0; t < NTL; t++)
          if (NTC || lv[t])
#pragma unroll
            for (int r = 0; r < 4; r++)
              facc[t][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                  a[t][ks], bf[r], facc[t][r]);
      }
    };
    // K = 3072 measured faster with the per-tile checks inside one body.
    constexpr bool kSplit = K != 3072;
    for (int kb = 0; kb < NK; kb++) {
      if (!kSplit)
        step(kb, std::integral_constant<int, 0>{}, live);
      else if (live[1])
        step(kb, std::integral_constant<int, 2>{}, live);
      else if (live[0])
        step(kb, std::integral_constant<int, 1>{}, live);
      else if (kb + 1 < NK)
        gload(kb + 1);
      __syncthreads();
      if (kb + 1 < NK) {
        sstore();
        __syncthreads();
      }
    }
    const float esc = p.escale ? p.escale[e] : 1.f;
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int pl = tg * 32 + 16 * t + 2 * i + hi;
        if (pl >= n)
          continue;
        const int pd = start + pl;
        const size_t prow = EPI == 2 ? (size_t)Ps[pl] * p.ldo : 0;
        const float pw = EPI == 2 ? Pw[pl] : 0.f;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int row = rgi * BM + cg * 64 + 16 * r + ln;
          if (EPI == 0) {
            p.out[(size_t)pd * p.ldo + row] = facc[t][r][i];
          } else {
            const float w = pw * esc;
            p.out[prow + row] = w * facc[t][r][i];
          }
        }
      }
  }
}

template<int FMT, int EPI, int K>
__global__ void __launch_bounds__(256) k_g128_i9(GP3 p, int rgn) {
  __shared__ _Float16 Ws[128 * 72];
  __shared__ int Ps[EPI == 2 ? 128 : 1];
  __shared__ float Pw[EPI == 2 ? 128 : 1];
  const int total = *p.nitems * rgn;
  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    g128_unit_i9<FMT, EPI, K>(p, unit, rgn, Ws, Ps, Pw);
    __syncthreads();
  }
}


// ---- I10 candidates ----
// The I9 kernels with only the I10 dequantisation (no activation prefetch):
// the fallback if the prefetch loses on the GPU.
// MoE gate/up + SITU for 128-token items: 8 waves, each 32 tokens x (32 gate +
// 32 up) channels, so six LDS loads feed eight WMMAs (k_gemm4: four feed four).
// Same dequantisation, WMMA operand order and ascending-k accumulation per
// output as k_gemm4<FMT, 1, ...>, so the results are identical.
template<int FMT>
__global__ void __launch_bounds__(256) k_gu128_dq(GP3 p, int rgn) {
  constexpr int FF = 1152, STR = 72, BM = 128, K = 2304, NK = K / 64;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  // Only the dequantised weights go through LDS. A WMMA A operand is one token
  // row of 16 consecutive k values per lane, so each wave loads its activations
  // from global memory.
  __shared__ _Float16 Ws[BM * STR];
  const int total = *p.nitems * rgn;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15,
            hi = lane >> 4, cg = wave & 1, tg = wave >> 1;
  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    const int item = unit / rgn, rgi = unit % rgn;
    const int e = p.item_e[item], start = p.item_start[item],
              n = p.item_n[item];
    const uint8_t* We = p.W + (size_t)e * p.wexp;
    // LDS row wr: 16-channel group h2, gate (sub 0) or up (sub 1), channel r.
    const int wr = tid >> 1, wh = tid & 1;
    const int srow =
        (((wr >> 4) & 1) ? FF : 0) + rgi * 64 + (wr >> 5) * 16 + (wr & 15);
    const uint8_t* wp = We + (size_t)srow * RB;
    const _Float16* arow[2];
#pragma unroll
    for (int t = 0; t < 2; t++) {
      const int row = tg * 32 + 16 * t + ln;
      const int pos = row < n ? start + row : start;
      arow[t] = p.ah + (size_t)p.actrow[pos] * K;
    }
    uint32_t raw[9];
    auto gload = [&](int kb) {
      if (FMT == FMT_NVFP4) {
        const uint8_t* b = wp + (size_t)kb * 36;
        raw[0] = *(const uint32_t*)b;
        v4u q = *(const v4u_a4*)(b + 4 + 16 * wh);
        raw[1] = q.x;
        raw[2] = q.y;
        raw[3] = q.z;
        raw[4] = q.w;
      } else {
        const uint8_t* b = wp + (size_t)(2 * kb + wh) * 34;
        raw[0] = *(const uint16_t*)b;
        v4u a = *(const v4u_a2*)(b + 2), c = *(const v4u_a2*)(b + 18);
        raw[1] = a.x;
        raw[2] = a.y;
        raw[3] = a.z;
        raw[4] = a.w;
        raw[5] = c.x;
        raw[6] = c.y;
        raw[7] = c.z;
        raw[8] = c.w;
      }
    };
    auto sstore = [&]() {
      _Float16* dst = &Ws[wr * STR + 32 * wh];
      if (FMT == FMT_NVFP4) {
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
          float ds = ue4m3((raw[0] >> (16 * wh + 8 * s2)) & 0xFFu);
          *(v16h_a16*)(dst + 16 * s2) =
              dq_nv16(raw[1 + 2 * s2], raw[2 + 2 * s2], ds);
        }
      } else {
        float d = __half2float(__ushort_as_half((unsigned short)raw[0]));
        *(v16h_a16*)dst = dq_q8_16((v4u){raw[1], raw[2], raw[3], raw[4]}, d);
        *(v16h_a16*)(dst + 16) =
            dq_q8_16((v4u){raw[5], raw[6], raw[7], raw[8]}, d);
      }
    };
    v8f facc[2][2][2];  // [token tile][channel tile][gate, up]
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int c = 0; c < 2; c++)
        facc[t][c][0] = facc[t][c][1] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    gload(0);
    sstore();
    __syncthreads();
    // 16-token tiles wholly past the item's end are padding: their WMMAs are
    // skipped.
    const bool live[2] = {tg * 32 < n, tg * 32 + 16 < n};
    for (int kb = 0; kb < NK; kb++) {
      v16h a[2][4];
#pragma unroll
      for (int t = 0; t < 2; t++)
        if (live[t])
#pragma unroll
          for (int ks = 0; ks < 4; ks++)
            a[t][ks] = *(const v16h_a16*)(arow[t] + kb * 64 + ks * 16);
      if (kb + 1 < NK)
        gload(kb + 1);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        v16h bf[2][2];
#pragma unroll
        for (int c = 0; c < 2; c++)
#pragma unroll
          for (int g = 0; g < 2; g++)
            bf[c][g] = *(
                const v16h_a16*)&Ws[(((2 * cg + c) * 32) + 16 * g + ln) * STR +
                                    ks * 16];
#pragma unroll
        for (int t = 0; t < 2; t++)
          if (live[t])
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
              for (int g = 0; g < 2; g++)
                facc[t][c][g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    a[t][ks], bf[c][g], facc[t][c][g]);
      }
      __syncthreads();
      if (kb + 1 < NK) {
        sstore();
        __syncthreads();
      }
    }
    const float esc = p.escale ? p.escale[e] : 1.f;
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int c = 0; c < 2; c++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int pl = tg * 32 + 16 * t + 2 * i + hi;
          if (pl >= n)
            continue;
          const int j = rgi * 64 + (2 * cg + c) * 16 + ln;
          p.outh[(size_t)(start + pl) * FF + j] =
              (_Float16)situ(facc[t][c][0][i] * esc, facc[t][c][1][i] * esc);
        }
  }
}

// Dense (EPI 0) and MoE down (EPI 2) products for 128-token items: 8 waves over
// 128 tokens x 128 rows, each wave 32 tokens x 64 rows (six LDS/global loads
// feed eight WMMAs). Weights go through LDS, activations straight from global
// memory. Same dequantisation, WMMA operand order, ascending-k accumulation and
// epilogue arithmetic per output as k_gemm4<FMT, EPI, ...>.
template<int FMT, int EPI, int K>
__device__ __forceinline__ void g128_unit_dq(const GP3& p, int unit, int rgn,
                                          _Float16* Ws, int* Ps, float* Pw) {
  constexpr int STR = 72, BM = 128, NK = K / 64;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15,
            hi = lane >> 4, cg = wave & 1, tg = wave >> 1;
  {
    const int item = unit / rgn, rgi = unit % rgn;
    const int e = p.item_e[item], start = p.item_start[item],
              n = p.item_n[item];
    const uint8_t* We = p.W + (size_t)e * p.wexp;
    const int wr = tid >> 1, wh = tid & 1;
    const uint8_t* wp = We + (size_t)(rgi * BM + wr) * RB;
    const _Float16* arow[2];
#pragma unroll
    for (int t = 0; t < 2; t++) {
      const int row = tg * 32 + 16 * t + ln;
      const int pos = row < n ? start + row : start;
      arow[t] = p.ah + (size_t)(p.actrow ? p.actrow[pos] : pos) * K;
    }
    uint32_t raw[9];
    auto gload = [&](int kb) {
      if (FMT == FMT_NVFP4) {
        const uint8_t* b = wp + (size_t)kb * 36;
        raw[0] = *(const uint32_t*)b;
        v4u q = *(const v4u_a4*)(b + 4 + 16 * wh);
        raw[1] = q.x;
        raw[2] = q.y;
        raw[3] = q.z;
        raw[4] = q.w;
      } else {
        const uint8_t* b = wp + (size_t)(2 * kb + wh) * 34;
        raw[0] = *(const uint16_t*)b;
        v4u a = *(const v4u_a2*)(b + 2), c = *(const v4u_a2*)(b + 18);
        raw[1] = a.x;
        raw[2] = a.y;
        raw[3] = a.z;
        raw[4] = a.w;
        raw[5] = c.x;
        raw[6] = c.y;
        raw[7] = c.z;
        raw[8] = c.w;
      }
    };
    auto sstore = [&]() {
      _Float16* dst = &Ws[wr * STR + 32 * wh];
      if (FMT == FMT_NVFP4) {
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
          float ds = ue4m3((raw[0] >> (16 * wh + 8 * s2)) & 0xFFu);
          *(v16h_a16*)(dst + 16 * s2) =
              dq_nv16(raw[1 + 2 * s2], raw[2 + 2 * s2], ds);
        }
      } else {
        float d = __half2float(__ushort_as_half((unsigned short)raw[0]));
        *(v16h_a16*)dst = dq_q8_16((v4u){raw[1], raw[2], raw[3], raw[4]}, d);
        *(v16h_a16*)(dst + 16) =
            dq_q8_16((v4u){raw[5], raw[6], raw[7], raw[8]}, d);
      }
    };
    v8f facc[2][4];  // [token tile][16-row tile]
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int r = 0; r < 4; r++)
        facc[t][r] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    // MoE down: the item's (token, slot) rows and weights for the epilogue,
    // loaded now instead of beside the stores.
    if (EPI == 2 && tid < 128) {
      const int pd = start + (tid < n ? tid : 0);
      Ps[tid] = p.pair[pd];
      Pw[tid] = p.posw[pd];
    }
    gload(0);
    sstore();
    __syncthreads();
    // 16-token tiles wholly past the item's end are padding: their WMMAs are
    // skipped.
    const bool live[2] = {tg * 32 < n, tg * 32 + 16 < n};
    // The live tiles are wave-uniform: one straight-line body per count, so the
    // LDS loads of the next k-step overlap the WMMAs of this one.
    // NTC 1 or 2: that many live tiles, no checks; 0: check each tile.
    auto step = [&](int kb, auto ntc, const bool* lv) {
      constexpr int NTC = decltype(ntc)::value, NTL = NTC ? NTC : 2;
      v16h a[NTL][4];
#pragma unroll
      for (int t = 0; t < NTL; t++)
        if (NTC || lv[t])
#pragma unroll
          for (int ks = 0; ks < 4; ks++)
            a[t][ks] = *(const v16h_a16*)(arow[t] + kb * 64 + ks * 16);
      if (kb + 1 < NK)
        gload(kb + 1);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        v16h bf[4];
#pragma unroll
        for (int r = 0; r < 4; r++)
          bf[r] =
              *(const v16h_a16*)&Ws[(cg * 64 + 16 * r + ln) * STR + ks * 16];
#pragma unroll
        for (int t = 0; t < NTL; t++)
          if (NTC || lv[t])
#pragma unroll
            for (int r = 0; r < 4; r++)
              facc[t][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                  a[t][ks], bf[r], facc[t][r]);
      }
    };
    // K = 3072 measured faster with the per-tile checks inside one body.
    constexpr bool kSplit = K != 3072;
    for (int kb = 0; kb < NK; kb++) {
      if (!kSplit)
        step(kb, std::integral_constant<int, 0>{}, live);
      else if (live[1])
        step(kb, std::integral_constant<int, 2>{}, live);
      else if (live[0])
        step(kb, std::integral_constant<int, 1>{}, live);
      else if (kb + 1 < NK)
        gload(kb + 1);
      __syncthreads();
      if (kb + 1 < NK) {
        sstore();
        __syncthreads();
      }
    }
    const float esc = p.escale ? p.escale[e] : 1.f;
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const int pl = tg * 32 + 16 * t + 2 * i + hi;
        if (pl >= n)
          continue;
        const int pd = start + pl;
        const size_t prow = EPI == 2 ? (size_t)Ps[pl] * p.ldo : 0;
        const float pw = EPI == 2 ? Pw[pl] : 0.f;
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int row = rgi * BM + cg * 64 + 16 * r + ln;
          if (EPI == 0) {
            p.out[(size_t)pd * p.ldo + row] = facc[t][r][i];
          } else {
            const float w = pw * esc;
            p.out[prow + row] = w * facc[t][r][i];
          }
        }
      }
  }
}

template<int FMT, int EPI, int K>
__global__ void __launch_bounds__(256) k_g128_dq(GP3 p, int rgn) {
  __shared__ _Float16 Ws[128 * 72];
  __shared__ int Ps[EPI == 2 ? 128 : 1];
  __shared__ float Pw[EPI == 2 ? 128 : 1];
  const int total = *p.nitems * rgn;
  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    g128_unit_dq<FMT, EPI, K>(p, unit, rgn, Ws, Ps, Pw);
    __syncthreads();
  }
}

// k_gu128 (I10) with s_setprio around the barrier and dequantisation phase:
// PRIO 1 raises the wave's priority there (a wave that holds its siblings at
// the barrier runs first), PRIO 2 the opposite (priority during the WMMAs).
template<int FMT, int PRIO>
__global__ void __launch_bounds__(256) k_gu128_prio(GP3 p, int rgn) {
  constexpr int FF = 1152, STR = 72, BM = 128, K = 2304, NK = K / 64;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  // Only the dequantised weights go through LDS. A WMMA A operand is one token
  // row of 16 consecutive k values per lane, so each wave loads its activations
  // from global memory.
  __shared__ _Float16 Ws[BM * STR];
  const int total = *p.nitems * rgn;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15,
            hi = lane >> 4, cg = wave & 1, tg = wave >> 1;
  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    const int item = unit / rgn, rgi = unit % rgn;
    const int e = p.item_e[item], start = p.item_start[item],
              n = p.item_n[item];
    const uint8_t* We = p.W + (size_t)e * p.wexp;
    // LDS row wr: 16-channel group h2, gate (sub 0) or up (sub 1), channel r.
    const int wr = tid >> 1, wh = tid & 1;
    const int srow =
        (((wr >> 4) & 1) ? FF : 0) + rgi * 64 + (wr >> 5) * 16 + (wr & 15);
    const uint8_t* wp = We + (size_t)srow * RB;
    const _Float16* arow[2];
#pragma unroll
    for (int t = 0; t < 2; t++) {
      const int row = tg * 32 + 16 * t + ln;
      const int pos = row < n ? start + row : start;
      arow[t] = p.ah + (size_t)p.actrow[pos] * K;
    }
    uint32_t raw[9];
    auto gload = [&](int kb) {
      if (FMT == FMT_NVFP4) {
        const uint8_t* b = wp + (size_t)kb * 36;
        raw[0] = *(const uint32_t*)b;
        v4u q = *(const v4u_a4*)(b + 4 + 16 * wh);
        raw[1] = q.x;
        raw[2] = q.y;
        raw[3] = q.z;
        raw[4] = q.w;
      } else {
        const uint8_t* b = wp + (size_t)(2 * kb + wh) * 34;
        raw[0] = *(const uint16_t*)b;
        v4u a = *(const v4u_a2*)(b + 2), c = *(const v4u_a2*)(b + 18);
        raw[1] = a.x;
        raw[2] = a.y;
        raw[3] = a.z;
        raw[4] = a.w;
        raw[5] = c.x;
        raw[6] = c.y;
        raw[7] = c.z;
        raw[8] = c.w;
      }
    };
    auto sstore = [&]() {
      _Float16* dst = &Ws[wr * STR + 32 * wh];
      if (FMT == FMT_NVFP4) {
#pragma unroll
        for (int s2 = 0; s2 < 2; s2++) {
          float ds = ue4m3((raw[0] >> (16 * wh + 8 * s2)) & 0xFFu);
          *(v16h_a16*)(dst + 16 * s2) =
              dq_nv16(raw[1 + 2 * s2], raw[2 + 2 * s2], ds);
        }
      } else {
        float d = __half2float(__ushort_as_half((unsigned short)raw[0]));
        *(v16h_a16*)dst = dq_q8_16((v4u){raw[1], raw[2], raw[3], raw[4]}, d);
        *(v16h_a16*)(dst + 16) =
            dq_q8_16((v4u){raw[5], raw[6], raw[7], raw[8]}, d);
      }
    };
    v8f facc[2][2][2];  // [token tile][channel tile][gate, up]
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int c = 0; c < 2; c++)
        facc[t][c][0] = facc[t][c][1] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    // 16-token tiles wholly past the item's end are padding: their WMMAs are
    // skipped.
    const bool live[2] = {tg * 32 < n, tg * 32 + 16 < n};
    // A fragments of the step being computed; each is reloaded with the next
    // step's values right after its last WMMA, so the gathers stay in flight
    // over the rest of the step, both barriers and the dequantisation (the
    // barriers wait for LDS only, not for global loads).
    v16h a[2][4];
    gload(0);
#pragma unroll
    for (int t = 0; t < 2; t++)
      if (live[t])
#pragma unroll
        for (int ks = 0; ks < 4; ks++)
          a[t][ks] = *(const v16h_a16*)(arow[t] + ks * 16);
    sstore();
    lds_barrier();
    for (int kb = 0; kb < NK; kb++) {
      // The weight loads go first: sstore's wait for them then leaves the
      // later activation loads in flight.
      if (kb + 1 < NK)
        gload(kb + 1);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        v16h bf[2][2];
#pragma unroll
        for (int c = 0; c < 2; c++)
#pragma unroll
          for (int g = 0; g < 2; g++)
            bf[c][g] = *(
                const v16h_a16*)&Ws[(((2 * cg + c) * 32) + 16 * g + ln) * STR +
                                    ks * 16];
#pragma unroll
        for (int t = 0; t < 2; t++)
          if (live[t]) {
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
              for (int g = 0; g < 2; g++)
                facc[t][c][g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    a[t][ks], bf[c][g], facc[t][c][g]);
            if (kb + 1 < NK)
              a[t][ks] = *(const v16h_a16*)(arow[t] + (kb + 1) * 64 + ks * 16);
          }
      }
      if constexpr (PRIO == 1)
        __builtin_amdgcn_s_setprio(3);
      else if constexpr (PRIO == 2)
        __builtin_amdgcn_s_setprio(0);
      lds_barrier();
      if (kb + 1 < NK) {
        sstore();
        lds_barrier();
      }
      if constexpr (PRIO == 1)
        __builtin_amdgcn_s_setprio(0);
      else if constexpr (PRIO == 2)
        __builtin_amdgcn_s_setprio(3);
    }
    const float esc = p.escale ? p.escale[e] : 1.f;
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int c = 0; c < 2; c++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int pl = tg * 32 + 16 * t + 2 * i + hi;
          if (pl >= n)
            continue;
          const int j = rgi * 64 + (2 * cg + c) * 16 + ln;
          p.outh[(size_t)(start + pl) * FF + j] =
              (_Float16)situ(facc[t][c][0][i] * esc, facc[t][c][1][i] * esc);
        }
  }
}


// All 2^32 nibble dwords through the I9 and I10 dequantisation, as w0 and as
// w1 (the other operand a hash of it): count of differing F16 halves. The
// block scale multiplies the same halves in both, so one scale would do.
__global__ void k_dq_check(float ds, unsigned long long* bad) {
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t w = (uint32_t)i, v = ~w * 2654435761u;
  const v16h a = dq_nv16(w, v, ds), b = dq_nv16_i9(w, v, ds),
             c = dq_nv16(v, w, ds), d = dq_nv16_i9(v, w, ds);
  unsigned n = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j)
    n += (__builtin_bit_cast(uint16_t, a[j]) != __builtin_bit_cast(uint16_t, b[j])) +
         (__builtin_bit_cast(uint16_t, c[j]) != __builtin_bit_cast(uint16_t, d[j]));
  if (n)
    atomicAdd(bad, (unsigned long long)n);
}

// V1: k_gu128 with a double-buffered weight tile (k_gemm4's pattern): the
// next step's dequantised weights go to the other buffer while this one is
// read, one barrier per 64-k step instead of two. The same WMMAs on the same
// operands, so the same bytes.
// PART: each 64-k step into a fresh partial sum added on the VALU (the BF16
// path's fix for the WMMA chain's bias toward zero); changes the bytes.
template<int FMT, bool PART>
__global__ void __launch_bounds__(256) k_gu128_db(GP3 p, int rgn) {
  constexpr int FF = 1152, STR = 72, BM = 128, K = 2304, NK = K / 64;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  __shared__ _Float16 Ws[2][BM * STR];
  const int total = *p.nitems * rgn;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15,
            hi = lane >> 4, cg = wave & 1, tg = wave >> 1;
  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    const int item = unit / rgn, rgi = unit % rgn;
    const int e = p.item_e[item], start = p.item_start[item],
              n = p.item_n[item];
    const uint8_t* We = p.W + (size_t)e * p.wexp;
    const int wr = tid >> 1, wh = tid & 1;
    const int srow =
        (((wr >> 4) & 1) ? FF : 0) + rgi * 64 + (wr >> 5) * 16 + (wr & 15);
    const uint8_t* wp = We + (size_t)srow * RB;
    const _Float16* arow[2];
#pragma unroll
    for (int t = 0; t < 2; t++) {
      const int row = tg * 32 + 16 * t + ln;
      const int pos = row < n ? start + row : start;
      arow[t] = p.ah + (size_t)p.actrow[pos] * K;
    }
    uint32_t raw[5];
    auto gload = [&](int kb) {
      const uint8_t* b = wp + (size_t)kb * 36;
      raw[0] = *(const uint32_t*)b;
      v4u q = *(const v4u_a4*)(b + 4 + 16 * wh);
      raw[1] = q.x;
      raw[2] = q.y;
      raw[3] = q.z;
      raw[4] = q.w;
    };
    auto sstore = [&](int buf) {
      _Float16* dst = &Ws[buf][wr * STR + 32 * wh];
#pragma unroll
      for (int s2 = 0; s2 < 2; s2++) {
        float ds = ue4m3((raw[0] >> (16 * wh + 8 * s2)) & 0xFFu);
        *(v16h_a16*)(dst + 16 * s2) =
            dq_nv16(raw[1 + 2 * s2], raw[2 + 2 * s2], ds);
      }
    };
    v8f facc[2][2][2];
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int c = 0; c < 2; c++)
        facc[t][c][0] = facc[t][c][1] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    gload(0);
    sstore(0);
    __syncthreads();
    const bool live[2] = {tg * 32 < n, tg * 32 + 16 < n};
    for (int kb = 0; kb < NK; kb++) {
      const int cur = kb & 1;
      v16h a[2][4];
#pragma unroll
      for (int t = 0; t < 2; t++)
        if (live[t])
#pragma unroll
          for (int ks = 0; ks < 4; ks++)
            a[t][ks] = *(const v16h_a16*)(arow[t] + kb * 64 + ks * 16);
      if (kb + 1 < NK)
        gload(kb + 1);
      v8f pacc[2][2][2];
#pragma unroll
      for (int t = 0; t < 2; t++)
#pragma unroll
        for (int c = 0; c < 2; c++)
          pacc[t][c][0] = pacc[t][c][1] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
      auto& tgt = PART ? pacc : facc;
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        v16h bf[2][2];
#pragma unroll
        for (int c = 0; c < 2; c++)
#pragma unroll
          for (int g = 0; g < 2; g++)
            bf[c][g] = *(const v16h_a16*)&Ws[cur][(((2 * cg + c) * 32) +
                                                   16 * g + ln) *
                                                      STR +
                                                  ks * 16];
#pragma unroll
        for (int t = 0; t < 2; t++)
          if (live[t])
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
              for (int g = 0; g < 2; g++)
                tgt[t][c][g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    a[t][ks], bf[c][g], tgt[t][c][g]);
      }
      if constexpr (PART) {
#pragma unroll
        for (int t = 0; t < 2; t++)
#pragma unroll
          for (int c = 0; c < 2; c++)
#pragma unroll
            for (int g = 0; g < 2; g++)
              facc[t][c][g] += pacc[t][c][g];
      }
      if (kb + 1 < NK)
        sstore(cur ^ 1);
      __syncthreads();
    }
    const float esc = p.escale ? p.escale[e] : 1.f;
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int c = 0; c < 2; c++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int pl = tg * 32 + 16 * t + 2 * i + hi;
          if (pl >= n)
            continue;
          const int j = rgi * 64 + (2 * cg + c) * 16 + ln;
          p.outh[(size_t)(start + pl) * FF + j] =
              (_Float16)situ(facc[t][c][0][i] * esc, facc[t][c][1][i] * esc);
        }
  }
}


// V3: k_gu128 with the activation tile of each 64-k step staged in LDS
// (shared by the two channel-group waves of a token group) instead of every
// wave reading its fragments from global memory. Same WMMAs, same bytes.
template<int FMT>
__global__ void __launch_bounds__(256) k_gu128_la(GP3 p, int rgn) {
  constexpr int FF = 1152, STR = 72, BM = 128, K = 2304, NK = K / 64;
  constexpr size_t RB = (K / 64) * 36;
  __shared__ _Float16 Ws[BM * STR];
  __shared__ _Float16 As[128 * STR];
  const int total = *p.nitems * rgn;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, ln = lane & 15,
            hi = lane >> 4, cg = wave & 1, tg = wave >> 1;
  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    const int item = unit / rgn, rgi = unit % rgn;
    const int e = p.item_e[item], start = p.item_start[item],
              n = p.item_n[item];
    const uint8_t* We = p.W + (size_t)e * p.wexp;
    const int wr = tid >> 1, wh = tid & 1;
    const int srow =
        (((wr >> 4) & 1) ? FF : 0) + rgi * 64 + (wr >> 5) * 16 + (wr & 15);
    const uint8_t* wp = We + (size_t)srow * RB;
    // this thread stages token row wr, k half wh (32 halves = 4 uint4)
    const int apos = wr < n ? start + wr : start;
    const _Float16* aload = p.ah + (size_t)p.actrow[apos] * K + 32 * wh;
    uint32_t raw[5];
    v4u araw[4];
    auto gload = [&](int kb) {
      const uint8_t* b = wp + (size_t)kb * 36;
      raw[0] = *(const uint32_t*)b;
      v4u q = *(const v4u_a4*)(b + 4 + 16 * wh);
      raw[1] = q.x;
      raw[2] = q.y;
      raw[3] = q.z;
      raw[4] = q.w;
      const v4u* ap = (const v4u*)(aload + kb * 64);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        araw[i] = ap[i];
    };
    auto sstore = [&]() {
      _Float16* dst = &Ws[wr * STR + 32 * wh];
#pragma unroll
      for (int s2 = 0; s2 < 2; s2++) {
        float ds = ue4m3((raw[0] >> (16 * wh + 8 * s2)) & 0xFFu);
        *(v16h_a16*)(dst + 16 * s2) =
            dq_nv16(raw[1 + 2 * s2], raw[2 + 2 * s2], ds);
      }
      v4u* ad = (v4u*)&As[wr * STR + 32 * wh];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        ad[i] = araw[i];
    };
    v8f facc[2][2][2];
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int c = 0; c < 2; c++)
        facc[t][c][0] = facc[t][c][1] = (v8f){0, 0, 0, 0, 0, 0, 0, 0};
    gload(0);
    sstore();
    __syncthreads();
    const bool live[2] = {tg * 32 < n, tg * 32 + 16 < n};
    for (int kb = 0; kb < NK; kb++) {
      if (kb + 1 < NK)
        gload(kb + 1);
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        v16h bf[2][2], a[2];
#pragma unroll
        for (int c = 0; c < 2; c++)
#pragma unroll
          for (int g = 0; g < 2; g++)
            bf[c][g] = *(const v16h_a16*)&Ws[(((2 * cg + c) * 32) + 16 * g +
                                              ln) *
                                                 STR +
                                             ks * 16];
#pragma unroll
        for (int t = 0; t < 2; t++)
          a[t] = *(const v16h_a16*)&As[(tg * 32 + 16 * t + ln) * STR + ks * 16];
#pragma unroll
        for (int t = 0; t < 2; t++)
          if (live[t])
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
              for (int g = 0; g < 2; g++)
                facc[t][c][g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    a[t], bf[c][g], facc[t][c][g]);
      }
      __syncthreads();
      if (kb + 1 < NK) {
        sstore();
        __syncthreads();
      }
    }
    const float esc = p.escale ? p.escale[e] : 1.f;
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int c = 0; c < 2; c++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const int pl = tg * 32 + 16 * t + 2 * i + hi;
          if (pl >= n)
            continue;
          const int j = rgi * 64 + (2 * cg + c) * 16 + ln;
          p.outh[(size_t)(start + pl) * FF + j] =
              (_Float16)situ(facc[t][c][0][i] * esc, facc[t][c][1][i] * esc);
        }
  }
}

void Ck(hipError_t e, const char* w) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", w, hipGetErrorString(e));
    std::exit(1);
  }
}
template<class T>
T* Up(const std::vector<T>& h) {
  void* p = nullptr;
  Ck(hipMalloc(&p, h.size() * sizeof(T)), "malloc");
  Ck(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice), "up");
  return static_cast<T*>(p);
}
template<class T>
T* Zero(std::size_t n) {
  void* p = nullptr;
  Ck(hipMalloc(&p, n * sizeof(T)), "malloc");
  Ck(hipMemset(p, 0, n * sizeof(T)), "memset");
  return static_cast<T*>(p);
}

}  // namespace
}  // namespace gufo::models::inkling2::fast

int main(int argc, char** argv) {
  using namespace gufo::models::inkling2::fast;
  const int reps = argc > 1 ? std::atoi(argv[1]) : 10;
  constexpr int E = 128, K = 2304, FF = 1152, T = 4096, P = 8 * T, TILE = 128;
  std::mt19937_64 rng(7);
  // weights: gate/up [E][2304 rows][2304/64 blocks of 36 B], down [E][2304][1152/64]
  const std::size_t rb_gu = K / 64 * 36, rb_dn = FF / 64 * 36;
  std::vector<uint8_t> wgu((std::size_t)E * 2 * FF * rb_gu), wdn((std::size_t)E * K * rb_dn);
  std::uniform_int_distribution<int> byte(0, 255), sc(0x30, 0x3F);
  auto fill = [&](std::vector<uint8_t>& w) {
    for (std::size_t i = 0; i < w.size(); i += 36) {
      for (int j = 0; j < 4; ++j)
        w[i + j] = (uint8_t)sc(rng);
      for (int j = 4; j < 36; ++j)
        w[i + j] = (uint8_t)byte(rng);
    }
  };
  fill(wgu);
  fill(wdn);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<_Float16> h((std::size_t)T * K);
  for (auto& v : h)
    v = (_Float16)nd(rng);
  std::vector<int> ids(P);
  std::vector<float> wts(P);
  for (int t = 0; t < T; ++t) {
    std::vector<int> e(E);
    for (int i = 0; i < E; ++i)
      e[i] = i;
    std::shuffle(e.begin(), e.end(), rng);
    for (int j = 0; j < 8; ++j) {
      ids[t * 8 + j] = e[j];
      wts[t * 8 + j] = 0.125f;
    }
  }
  const uint8_t* dgu = Up(wgu);
  const uint8_t* ddn = Up(wdn);
  const _Float16* dh = Up(h);
  const int* dids = Up(ids);
  const float* dwts = Up(wts);
  MoeWs ws{};
  const int max_items = P / TILE + E;
  ws.cnt = Zero<int>(128);
  ws.goff = Zero<int>(129);
  ws.fill = Zero<int>(128);
  ws.nitems = Zero<int>(1);
  ws.item_e = Zero<int>(max_items + 8);
  ws.item_start = Zero<int>(max_items + 8);
  ws.item_n = Zero<int>(max_items + 8);
  ws.postok = Zero<int>(P);
  ws.pair = Zero<int>(P);
  ws.posw = Zero<float>(P);
  MoeRoute(nullptr, dids, dwts, P, TILE, ws);
  _Float16* act0 = Zero<_Float16>((std::size_t)P * FF);
  _Float16* act1 = Zero<_Float16>((std::size_t)P * FF);
  float* ye0 = Zero<float>((std::size_t)P * K);
  Ck(hipDeviceSynchronize(), "route");

  GP3 p{};
  p.W = dgu;
  p.wexp = rb_gu * 2 * FF;
  p.ah = dh;
  p.actrow = ws.postok;
  p.nitems = ws.nitems;
  p.item_e = ws.item_e;
  p.item_start = ws.item_start;
  p.item_n = ws.item_n;
  hipEvent_t a, b;
  hipEventCreate(&a);
  hipEventCreate(&b);
  auto timeit = [&](const char* name, double flop, auto launch) {
    launch();
    Ck(hipDeviceSynchronize(), name);
    hipEventRecord(a);
    for (int r = 0; r < reps; ++r)
      launch();
    hipEventRecord(b);
    hipEventSynchronize(b);
    float ms = 0;
    hipEventElapsedTime(&ms, a, b);
    ms /= reps;
    std::printf("%-28s %8.3f ms  %6.2f TFLOPS\n", name, ms, flop / ms / 1e9);
    return ms;
  };
  const dim3 grid(max_items * 18);
  timeit("gu128 (production)", 4.0 * P * K * FF, [&] {
    p.outh = act0;
    k_gu128<FMT_NVFP4><<<grid, 256>>>(p, 18);
  });
  timeit("gu128 double-buffered", 4.0 * P * K * FF, [&] {
    p.outh = act1;
    k_gu128_db<FMT_NVFP4, false><<<grid, 256>>>(p, 18);
  });
  {
    std::vector<uint16_t> x((std::size_t)P * FF), y((std::size_t)P * FF);
    Ck(hipMemcpy(x.data(), act0, x.size() * 2, hipMemcpyDeviceToHost), "dn");
    Ck(hipMemcpy(y.data(), act1, y.size() * 2, hipMemcpyDeviceToHost), "dn");
    std::printf("gu128 double-buffered bytes %s\n",
                std::memcmp(x.data(), y.data(), x.size() * 2) == 0 ? "IDENTICAL" : "DIFFER");
  }
  {
    _Float16* act3 = Zero<_Float16>((std::size_t)P * FF);
    timeit("gu128 LDS activations", 4.0 * P * K * FF, [&] {
      p.outh = act3;
      k_gu128_la<FMT_NVFP4><<<grid, 256>>>(p, 18);
    });
    std::vector<uint16_t> x((std::size_t)P * FF), y((std::size_t)P * FF);
    Ck(hipMemcpy(x.data(), act0, x.size() * 2, hipMemcpyDeviceToHost), "dn");
    Ck(hipMemcpy(y.data(), act3, y.size() * 2, hipMemcpyDeviceToHost), "dn");
    std::printf("gu128 LDS activations bytes %s\n",
                std::memcmp(x.data(), y.data(), x.size() * 2) == 0 ? "IDENTICAL" : "DIFFER");
  }
  {
    _Float16* act2 = Zero<_Float16>((std::size_t)P * FF);
    timeit("gu128 db + partial sums", 4.0 * P * K * FF, [&] {
      p.outh = act2;
      k_gu128_db<FMT_NVFP4, true><<<grid, 256>>>(p, 18);
    });
    // bias of the production chain against the partial-sum one, on the SITU
    // outputs (F16): mean of (prod - part) * sign(part) / |part| over pairs
    std::vector<_Float16> x((std::size_t)P * FF), y((std::size_t)P * FF);
    Ck(hipMemcpy(x.data(), act0, x.size() * 2, hipMemcpyDeviceToHost), "dn");
    Ck(hipMemcpy(y.data(), act2, y.size() * 2, hipMemcpyDeviceToHost), "dn");
    double sh = 0;
    long n = 0, diff = 0;
    for (std::size_t i = 0; i < x.size(); i += 7) {
      const double u = (double)x[i], v = (double)y[i];
      if (v == 0)
        continue;
      sh += (u - v) / std::fabs(v) * (v < 0 ? -1 : 1);
      diff += u != v;
      ++n;
    }
    std::printf("production vs partial sums: %ld of %ld sampled outputs differ, mean shrink %.3g\n",
                diff, n, sh / n);
  }
  {
    // balanced routing: every expert gets exactly 256 pairs (two full
    // 128-pair items), no partial items; the same production kernel
    std::vector<int> bal(P);
    for (int t = 0; t < T; ++t)
      for (int j = 0; j < 8; ++j)
        bal[t * 8 + j] = (t * 8 + j) % E;
    Ck(hipMemcpy(const_cast<int*>(dids), bal.data(), P * 4, hipMemcpyHostToDevice), "bal");
    MoeRoute(nullptr, dids, dwts, P, TILE, ws);
    Ck(hipDeviceSynchronize(), "route");
    int items = 0;
    Ck(hipMemcpy(&items, ws.nitems, 4, hipMemcpyDeviceToHost), "items");
    timeit("gu128 balanced routing", 4.0 * P * K * FF, [&] {
      p.outh = act0;
      k_gu128<FMT_NVFP4><<<grid, 256>>>(p, 18);
    });
    std::printf("balanced items %d\n", items);
    Ck(hipMemcpy(const_cast<int*>(dids), ids.data(), P * 4, hipMemcpyHostToDevice), "ids");
    MoeRoute(nullptr, dids, dwts, P, TILE, ws);
    Ck(hipMemcpy(&items, ws.nitems, 4, hipMemcpyDeviceToHost), "items");
    std::printf("random items %d\n", items);
  }
  auto same = [&](const void* x, const void* y, std::size_t bytes) {
    std::vector<uint8_t> hx(bytes), hy(bytes);
    Ck(hipMemcpy(hx.data(), x, bytes, hipMemcpyDeviceToHost), "cmp");
    Ck(hipMemcpy(hy.data(), y, bytes, hipMemcpyDeviceToHost), "cmp");
    return std::memcmp(hx.data(), hy.data(), bytes) == 0 ? "IDENTICAL"
                                                          : "DIFFER";
  };
  // I10: the dequantisation over every nibble dword
  {
    unsigned long long* bad = Zero<unsigned long long>(1);
    for (float ds : {1.f, 1.f / 512}) {
      Ck(hipMemset(bad, 0, 8), "memset");
      k_dq_check<<<dim3(1u << 24), 256>>>(ds, bad);
      unsigned long long nb = 0;
      Ck(hipMemcpy(&nb, bad, 8, hipMemcpyDeviceToHost), "dq");
      std::printf("dq_nv16 I10 vs I9, all 2^32 dwords, ds %g: %llu halves differ\n",
                  ds, nb);
    }
  }
  // I10 gate/up against the I9 kernel, on the random routing again
  {
    _Float16* ref = Zero<_Float16>((std::size_t)P * FF);
    const std::size_t bytes = (std::size_t)P * FF * 2;
    timeit("gu128 I10 (production, again)", 4.0 * P * K * FF, [&] {
      p.outh = act0;
      k_gu128<FMT_NVFP4><<<grid, 256>>>(p, 18);
    });
    timeit("gu128 I9", 4.0 * P * K * FF, [&] {
      p.outh = ref;
      k_gu128_i9<FMT_NVFP4><<<grid, 256>>>(p, 18);
    });
    std::printf("gu128 I10 (production) vs I9 bytes %s\n", same(act0, ref, bytes));
    timeit("gu128 I9 + I10 dequant only", 4.0 * P * K * FF, [&] {
      p.outh = act1;
      k_gu128_dq<FMT_NVFP4><<<grid, 256>>>(p, 18);
    });
    std::printf("gu128 I9 + I10 dequant vs I9 bytes %s\n", same(act1, ref, bytes));
    timeit("gu128 I10 + setprio outside WMMA", 4.0 * P * K * FF, [&] {
      p.outh = act1;
      k_gu128_prio<FMT_NVFP4, 1><<<grid, 256>>>(p, 18);
    });
    std::printf("gu128 I10 + setprio outside vs I9 bytes %s\n", same(act1, ref, bytes));
    timeit("gu128 I10 + setprio on WMMA", 4.0 * P * K * FF, [&] {
      p.outh = act1;
      k_gu128_prio<FMT_NVFP4, 2><<<grid, 256>>>(p, 18);
    });
    std::printf("gu128 I10 + setprio on WMMA vs I9 bytes %s\n", same(act1, ref, bytes));
  }
  // down: production (I10) against I9
  GP3 d{};
  d.W = ddn;
  d.wexp = rb_dn * K;
  d.ah = act0;
  d.nitems = ws.nitems;
  d.item_e = ws.item_e;
  d.item_start = ws.item_start;
  d.item_n = ws.item_n;
  d.out = ye0;
  d.ldo = K;
  d.postok = ws.postok;
  d.pair = ws.pair;
  d.posw = ws.posw;
  timeit("g128 down (production)", 2.0 * P * K * FF, [&] {
    k_g128<FMT_NVFP4, 2, 1152><<<grid, 256>>>(d, 18);
  });
  {
    float* ref = Zero<float>((std::size_t)P * K);
    GP3 d9 = d;
    d9.out = ref;
    timeit("g128 down I9", 2.0 * P * K * FF, [&] {
      k_g128_i9<FMT_NVFP4, 2, 1152><<<grid, 256>>>(d9, 18);
    });
    std::printf("g128 down I10 (production) vs I9 bytes %s\n",
                same(ye0, ref, (std::size_t)P * K * 4));
    float* y2 = Zero<float>((std::size_t)P * K);
    GP3 dd = d;
    dd.out = y2;
    timeit("g128 down I9 + I10 dequant only", 2.0 * P * K * FF, [&] {
      k_g128_dq<FMT_NVFP4, 2, 1152><<<grid, 256>>>(dd, 18);
    });
    std::printf("g128 down I9 + I10 dequant vs I9 bytes %s\n",
                same(y2, ref, (std::size_t)P * K * 4));
  }
  // The same kernels on Q8_0 weights (UD-Q4's layers 20-23 experts and its
  // dense GemmDense matrices): bytes only matter here, times for reference.
  {
    auto fill_q8 = [&](std::vector<uint8_t>& w) {
      std::uniform_int_distribution<int> dh(0x2000, 0x23FF);
      for (std::size_t i = 0; i < w.size(); i += 34) {
        const int v = dh(rng);
        w[i] = (uint8_t)v;
        w[i + 1] = (uint8_t)(v >> 8);
        for (int j = 2; j < 34; ++j)
          w[i + j] = (uint8_t)byte(rng);
      }
    };
    const std::size_t rq_gu = K / 32 * 34;
    std::vector<uint8_t> qgu((std::size_t)E * 2 * FF * rq_gu);
    fill_q8(qgu);
    const uint8_t* dqgu = Up(qgu);
    GP3 q = p;
    q.W = dqgu;
    q.wexp = rq_gu * 2 * FF;
    _Float16* o0 = Zero<_Float16>((std::size_t)P * FF);
    _Float16* o1 = Zero<_Float16>((std::size_t)P * FF);
    timeit("gu128 Q8 (production)", 4.0 * P * K * FF, [&] {
      q.outh = o0;
      k_gu128<FMT_Q8><<<grid, 256>>>(q, 18);
    });
    timeit("gu128 Q8 I9", 4.0 * P * K * FF, [&] {
      q.outh = o1;
      k_gu128_i9<FMT_Q8><<<grid, 256>>>(q, 18);
    });
    std::printf("gu128 Q8 I10 vs I9 bytes %s\n",
                same(o0, o1, (std::size_t)P * FF * 2));
    // dense: T tokens as 128-token items of one matrix (GemmDense's items)
    for (int kd : {2304, 3072}) {
      // 31 full items, then 17-, 5- and 106-token items (partial items,
      // padding rows and waves with one or no live tile)
      const int M = 2304, items = T / 128 + 2;
      std::vector<uint8_t> wd((std::size_t)M * (kd / 32) * 34);
      fill_q8(wd);
      std::vector<_Float16> x((std::size_t)T * kd);
      for (auto& v : x)
        v = (_Float16)nd(rng);
      std::vector<int> ie(items, 0), is(items), in(items, 128), ni(1, items);
      for (int i = 0; i < items; ++i)
        is[i] = 128 * i;
      is[items - 3] = T - 128, in[items - 3] = 17;
      is[items - 2] = T - 111, in[items - 2] = 5;
      is[items - 1] = T - 106, in[items - 1] = 106;
      GP3 g{};
      g.W = Up(wd);
      g.ah = Up(x);
      g.nitems = Up(ni);
      g.item_e = Up(ie);
      g.item_start = Up(is);
      g.item_n = Up(in);
      g.ldo = M;
      float* y0 = Zero<float>((std::size_t)T * M);
      float* y1 = Zero<float>((std::size_t)T * M);
      const dim3 gd(items * (M / 128));
      const double fl = 2.0 * T * M * kd;
      char n0[48], n1[48];
      std::snprintf(n0, sizeof n0, "dense Q8 K=%d (production)", kd);
      std::snprintf(n1, sizeof n1, "dense Q8 K=%d I9", kd);
      timeit(n0, fl, [&] {
        g.out = y0;
        if (kd == 2304)
          k_g128<FMT_Q8, 0, 2304><<<gd, 256>>>(g, M / 128);
        else
          k_g128<FMT_Q8, 0, 3072><<<gd, 256>>>(g, M / 128);
      });
      timeit(n1, fl, [&] {
        g.out = y1;
        if (kd == 2304)
          k_g128_i9<FMT_Q8, 0, 2304><<<gd, 256>>>(g, M / 128);
        else
          k_g128_i9<FMT_Q8, 0, 3072><<<gd, 256>>>(g, M / 128);
      });
      std::printf("dense Q8 K=%d I10 vs I9 bytes %s\n", kd,
                  same(y0, y1, (std::size_t)T * M * 4));
    }
  }
  return 0;
}
