// Inkling 2 Mini NVFP4 expert prefill kernels (src/models/inkling2/hip/fast.hip
// k_gu128 / k_g128, the integer tier's F16-WMMA MoE of a 4,096-token ubatch)
// against the previous production kernels on the same routed items: time per
// launch and whether every output byte matches.
//
// I14: k_gu128 runs one k loop per live 16-token tile count (a padding tile
// costs no WMMAs, LDS fragment reads or gathers; g128_unit already did), and
// both kernels take a token-group count TGN: 4 (8 waves, 128-pair items) or 6
// (12 waves, k_items192's items of up to 192 pairs, one item fewer for most
// experts). The I12 kernels (HEAD b8a0dbb9) are copied below as `*_i12`,
// verbatim but renamed; every case prints "vs I12 bytes IDENTICAL" when all
// output bytes match (both buffers pre-filled with the same 0xFF pattern, so
// the written positions match too). The I9/I10 candidates of the I10 bench are
// gone (results in docs/GFX1151-KNOWHOW.md); the dq_nv16 check stays.
//
//   build: build/b1/i14/bench-build.sh (clang -x hip, pinned closure, as I10)
//   run:   inkling2_nvfp4_moe_bench [reps] [ids.bin]
//          ids.bin: optional recorded routing, raw int32 expert ids, 8 per
//          token, at most 32,768
//
// Data: 128 experts of random NVFP4 blocks (nibbles uniform, E4M3 block
// scales 0x30-0x3F) and Q8_0 blocks, per-expert scales 0.75-1.25, 4,096 tokens
// of N(0, 1) F16 inputs. Routings: uniform (8 distinct uniformly random
// experts per token, the I10/I12 case), balanced (256 pairs per expert),
// skewed (log-normal expert popularity), edges (the brief's 1, 16, 17, 31, 33,
// 64, 127 rows, empty experts, sizes around 16/32/64/128/192), small (0-40
// pairs per expert), and the optional recorded one.
#include "src/models/inkling2/hip/fast.hip"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace gufo::models::inkling2::fast {
namespace {

// ---- I9 dequantisation (the reference of the dq_nv16 check) ----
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

// ---- I12 production kernels (HEAD b8a0dbb9), the I14 reference ----
// MoE gate/up + SITU for 128-token items: 8 waves, each 32 tokens x (32 gate +
// 32 up) channels, so six LDS loads feed eight WMMAs (k_gemm4: four feed four).
// Same dequantisation, WMMA operand order and ascending-k accumulation per
// output as k_gemm4<FMT, 1, ...>, so the results are identical.
template<int FMT>
__global__ void __launch_bounds__(256) k_gu128_i12(GP3 p, int rgn) {
  constexpr int FF = 1152, STR = 72, BM = 128, K = 2304, NK = K / 64;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  // Only the dequantised weights go through LDS. A WMMA A operand is one token
  // row of 16 consecutive k values per lane, so each wave loads its activations
  // from global memory.
  __shared__ _Float16 Ws[BM * STR];
  const int total = *p.nitems * rgn;
  // wave in an SGPR: the live-tile branches are then provably wave-uniform
  const int tid = threadIdx.x, lane = tid & 31,
            wave = __builtin_amdgcn_readfirstlane(tid >> 5), ln = lane & 15,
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
    // The loads are unconditional (padding tiles read the item's first row):
    // with loads only on live tiles, the wait for the weight loads before
    // sstore became vmcnt(0) at the branch join and drained the gathers.
    v16h a[2][4];
    gload(0);
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int ks = 0; ks < 4; ks++)
        a[t][ks] = *(const v16h_a16*)(arow[t] + ks * 16);
    sstore();
    lds_barrier();
    for (int kb = 0; kb < NK; kb++) {
      // The weight loads go first: sstore's wait for them then leaves the
      // later activation loads in flight. The last step reloads its own
      // values (unused) rather than branch.
      if (kb + 1 < NK)
        gload(kb + 1);
      const int kn = kb + 1 < NK ? kb + 1 : kb;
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
        for (int t = 0; t < 2; t++) {
          if (live[t])
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
              for (int g = 0; g < 2; g++)
                facc[t][c][g] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    a[t][ks], bf[c][g], facc[t][c][g]);
          a[t][ks] = *(const v16h_a16*)(arow[t] + kn * 64 + ks * 16);
        }
      }
      lds_barrier();
      if (kb + 1 < NK) {
        sstore();
        lds_barrier();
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
__device__ __forceinline__ void g128_unit_i12(const GP3& p, int unit, int rgn,
                                          _Float16* Ws, int* Ps, float* Pw) {
  constexpr int STR = 72, BM = 128, NK = K / 64;
  constexpr size_t RB = FMT == FMT_Q8 ? (K / 32) * 34 : (K / 64) * 36;
  // wave in an SGPR: the live-tile branches, and the k loops with their
  // barriers inside them, are then provably wave-uniform
  const int tid = threadIdx.x, lane = tid & 31,
            wave = __builtin_amdgcn_readfirstlane(tid >> 5), ln = lane & 15,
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
    // 16-token tiles wholly past the item's end are padding: their WMMAs are
    // skipped.
    const bool live[2] = {tg * 32 < n, tg * 32 + 16 < n};
    // A fragments of the step being computed, each reloaded with the next
    // step's values right after its last WMMA (as in k_gu128_i12): the gathers
    // stay in flight over the barriers, which wait for LDS only.
    // Unconditional loads, as in k_gu128_i12 (a static vmcnt for sstore's wait).
    v16h a[2][4];
    gload(0);
#pragma unroll
    for (int t = 0; t < 2; t++)
#pragma unroll
      for (int ks = 0; ks < 4; ks++)
        a[t][ks] = *(const v16h_a16*)(arow[t] + ks * 16);
    sstore();
    lds_barrier();
    // The live tiles are wave-uniform: one straight-line body per count, so the
    // LDS loads of the next k-step overlap the WMMAs of this one.
    // NTC 1 or 2: that many live tiles, no checks; 0: check each tile.
    auto step = [&](int kb, auto ntc, const bool* lv) {
      constexpr int NTC = decltype(ntc)::value, NTL = NTC ? NTC : 2;
      // the weight loads first, so that sstore's wait leaves the activation
      // loads in flight
      if (kb + 1 < NK)
        gload(kb + 1);
      const int kn = kb + 1 < NK ? kb + 1 : kb;
#pragma unroll
      for (int ks = 0; ks < 4; ks++) {
        v16h bf[4];
#pragma unroll
        for (int r = 0; r < 4; r++)
          bf[r] =
              *(const v16h_a16*)&Ws[(cg * 64 + 16 * r + ln) * STR + ks * 16];
#pragma unroll
        for (int t = 0; t < NTL; t++) {
          if (NTC || lv[t])
#pragma unroll
            for (int r = 0; r < 4; r++)
              facc[t][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                  a[t][ks], bf[r], facc[t][r]);
          a[t][ks] = *(const v16h_a16*)(arow[t] + kn * 64 + ks * 16);
        }
        // keep the reloads behind this sub-step's WMMAs (hoisted, they need
        // a second set of activation registers: 247 VGPRs against 212)
        __builtin_amdgcn_sched_barrier(0);
      }
    };
    // One k loop per live-tile count (NTC -1: none, the wave only stages
    // weights): the activation registers then stay allocated per loop (one
    // loop with the three bodies inside took 247 VGPRs against 186).
    auto run = [&](auto ntc) {
      constexpr int NTC = decltype(ntc)::value;
      for (int kb = 0; kb < NK; kb++) {
        if constexpr (NTC >= 0)
          step(kb, ntc, live);
        else if (kb + 1 < NK)
          gload(kb + 1);
        lds_barrier();
        if (kb + 1 < NK) {
          sstore();
          lds_barrier();
        }
      }
    };
    // K = 3072 measured faster with the per-tile checks inside one body.
    constexpr bool kSplit = K != 3072;
    if (!kSplit)
      run(std::integral_constant<int, 0>{});
    else if (live[1])
      run(std::integral_constant<int, 2>{});
    else if (live[0])
      run(std::integral_constant<int, 1>{});
    else
      run(std::integral_constant<int, -1>{});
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
__global__ void __launch_bounds__(256) k_g128_i12(GP3 p, int rgn) {
  __shared__ _Float16 Ws[128 * 72];
  __shared__ int Ps[EPI == 2 ? 128 : 1];
  __shared__ float Pw[EPI == 2 ? 128 : 1];
  const int total = *p.nitems * rgn;
  for (int unit = blockIdx.x; unit < total; unit += gridDim.x) {
    g128_unit_i12<FMT, EPI, K>(p, unit, rgn, Ws, Ps, Pw);
    __syncthreads();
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
  const char* ids_file = argc > 2 ? argv[2] : nullptr;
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
  const std::size_t rq_gu = K / 32 * 34, rq_dn = FF / 32 * 34;
  std::vector<uint8_t> qgu((std::size_t)E * 2 * FF * rq_gu), qdn((std::size_t)E * K * rq_dn);
  fill_q8(qgu);
  fill_q8(qdn);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<_Float16> h((std::size_t)T * K);
  for (auto& v : h)
    v = (_Float16)nd(rng);
  // per-expert scales (the epilogue's escale), not all 1
  std::vector<float> esc(E);
  for (int i = 0; i < E; ++i)
    esc[i] = 0.75f + (float)i / 256;
  std::vector<float> wts(P);
  for (auto& v : wts)
    v = 0.0625f + 0.125f * std::uniform_real_distribution<float>(0, 1)(rng);

  // ---- routings: pair i belongs to token i / 8 ----
  // uniform: 8 distinct uniformly random experts per token (the I10/I12 case)
  std::vector<int> uni(P);
  for (int t = 0; t < T; ++t) {
    std::vector<int> e(E);
    for (int i = 0; i < E; ++i)
      e[i] = i;
    std::shuffle(e.begin(), e.end(), rng);
    for (int j = 0; j < 8; ++j)
      uni[t * 8 + j] = e[j];
  }
  // balanced: every expert exactly 256 pairs (two full items, none partial)
  std::vector<int> bal(P);
  for (int i = 0; i < P; ++i)
    bal[i] = i % E;
  // skewed: 8 distinct experts per token drawn by weight exp(z), z ~ N(0, 1)
  // (log-normal popularity, a stand-in for a real prefill's routing:
  // Efraimidis-Spirakis keys u^(1/w), the 8 largest)
  std::vector<int> skew(P);
  {
    std::vector<double> w(E);
    for (auto& v : w)
      v = std::exp((double)nd(rng));
    std::uniform_real_distribution<double> u(0, 1);
    for (int t = 0; t < T; ++t) {
      std::vector<std::pair<double, int>> k(E);
      for (int i = 0; i < E; ++i)
        k[i] = {std::pow(u(rng), 1.0 / w[i]), i};
      std::partial_sort(k.begin(), k.begin() + 8, k.end(),
                        [](auto& a, auto& b) { return a.first > b.first; });
      for (int j = 0; j < 8; ++j)
        skew[t * 8 + j] = k[j].second;
    }
  }
  // per-expert pair counts -> shuffled pair list (experts may repeat inside a
  // token; the kernels index rows by pair, so that is fine)
  auto from_counts = [&](std::vector<int> c) {
    std::vector<int> v;
    for (int e = 0; e < E; ++e)
      for (int i = 0; i < c[e]; ++i)
        v.push_back(e);
    std::shuffle(v.begin(), v.end(), rng);
    return v;
  };
  // edges: the brief's partial sizes, an empty expert, and sizes around the
  // 16-, 32-, 64- and 128-row boundaries; the rest random in [0, 300]
  std::vector<int> edge_cnt(E);
  {
    const int fixed[] = {1,   16,  17,  31,  33,  64,  127, 0,   128, 129, 143,
                         144, 145, 159, 160, 161, 176, 191, 192, 193, 255, 256,
                         257, 288, 289, 320, 383, 384, 385, 2,   15,  32,  48,
                         63,  65,  80,  95,  96,  97,  112, 126, 0};
    const int nf = sizeof fixed / sizeof fixed[0];
    std::uniform_int_distribution<int> r(0, 300);
    int sum = 0;
    for (int e = 0; e < E; ++e) {
      edge_cnt[e] = e < nf ? fixed[e] : r(rng);
      sum += edge_cnt[e];
    }
    // a whole number of tokens: trim the last random expert
    edge_cnt[E - 1] -= sum % 8;
    if (edge_cnt[E - 1] < 0)
      edge_cnt[E - 1] += 8;
  }
  std::vector<int> edges = from_counts(edge_cnt);
  if ((int)edges.size() > P) {
    std::fprintf(stderr, "edge routing: %zu pairs > %d\n", edges.size(), P);
    return 1;
  }
  // small: every expert 0..40 pairs (only partial items, mostly 1-3 live tiles)
  std::vector<int> small_cnt(E);
  {
    std::uniform_int_distribution<int> r(0, 40);
    int sum = 0;
    for (auto& c : small_cnt)
      sum += c = r(rng);
    small_cnt[0] += (8 - sum % 8) % 8;
  }
  std::vector<int> small = from_counts(small_cnt);
  // optional: a recorded routing, raw int32 expert ids (8 per token, at most
  // 32,768 values)
  std::vector<int> rec;
  if (ids_file) {
    FILE* f = std::fopen(ids_file, "rb");
    if (!f) {
      std::fprintf(stderr, "cannot open %s\n", ids_file);
      return 1;
    }
    int v;
    while ((int)rec.size() < P && std::fread(&v, 4, 1, f) == 1)
      rec.push_back(v);
    std::fclose(f);
    rec.resize(rec.size() / 8 * 8);
    for (int v2 : rec)
      if (v2 < 0 || v2 >= E) {
        std::fprintf(stderr, "%s: expert id %d out of range\n", ids_file, v2);
        return 1;
      }
  }

  const uint8_t* dgu = Up(wgu);
  const uint8_t* ddn = Up(wdn);
  const uint8_t* dqgu = Up(qgu);
  const uint8_t* dqdn = Up(qdn);
  const _Float16* dh = Up(h);
  const float* desc = Up(esc);
  int* dids = Zero<int>(P);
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
  _Float16* act0 = Zero<_Float16>((std::size_t)P * FF);
  _Float16* act1 = Zero<_Float16>((std::size_t)P * FF);
  float* ye0 = Zero<float>((std::size_t)P * K);
  float* ye1 = Zero<float>((std::size_t)P * K);
  const std::size_t abytes = (std::size_t)P * FF * 2, ybytes = (std::size_t)P * K * 4;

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
    std::printf("  %-34s %8.3f ms  %6.2f TFLOPS\n", name, ms, flop / ms / 1e9);
    return ms;
  };
  // Every output byte, with both buffers first filled with the same 0xFF
  // pattern: identical bytes also mean the same positions were written.
  auto same = [&](const void* x, const void* y, std::size_t bytes) {
    std::vector<uint8_t> hx(bytes), hy(bytes);
    Ck(hipMemcpy(hx.data(), x, bytes, hipMemcpyDeviceToHost), "cmp");
    Ck(hipMemcpy(hy.data(), y, bytes, hipMemcpyDeviceToHost), "cmp");
    return std::memcmp(hx.data(), hy.data(), bytes) == 0 ? "IDENTICAL"
                                                          : "DIFFER";
  };
  auto poison = [&](void* x, std::size_t bytes) {
    Ck(hipMemset(x, 0xFF, bytes), "poison");
  };

  // One routing: I12 kernels (the reference) against the production entry
  // points MoeGuPrefill / MoeDownPrefill, NVFP4 and Q8_0, gate/up and down.
  // Routed once (k_scatter's slot order inside an expert is not fixed), so
  // both arms see the same items.
  auto run_case = [&](const char* name, const std::vector<int>& ids, bool q8) {
    const int np = (int)ids.size();
    Ck(hipMemcpy(dids, ids.data(), np * 4, hipMemcpyHostToDevice), "ids");
    MoeRoute(nullptr, dids, dwts, np, TILE, ws);
    Ck(hipDeviceSynchronize(), "route");
    int items = 0;
    Ck(hipMemcpy(&items, ws.nitems, 4, hipMemcpyDeviceToHost), "items");
    std::vector<int> in(items);
    Ck(hipMemcpy(in.data(), ws.item_n, items * 4, hipMemcpyDeviceToHost), "n");
    int c32 = 0, c64 = 0, c127 = 0;
    for (int n : in)
      c32 += n <= 32, c64 += n > 32 && n <= 64, c127 += n > 64 && n < 128;
    std::printf("%s: %d pairs, %d items (%d of 1-32 rows, %d of 33-64, %d of 65-127)\n",
                name, np, items, c32, c64, c127);
    const double fgu = 4.0 * np * K * FF, fdn = 2.0 * np * K * FF;
    // MoeRoute's 128-pair items again (k_scan_items from the same counts and
    // offsets; the production path with kMoeTgn 6 rebuilds them for 192)
    auto items128 = [&] {
      k_scan_items<<<1, 128>>>(ws.cnt, TILE, ws.goff, ws.fill, ws.nitems,
                               ws.item_e, ws.item_start, ws.item_n);
      Ck(hipDeviceSynchronize(), "items128");
    };
    {
      k_items192<<<1, 128>>>(ws.goff, ws.nitems, ws.item_e, ws.item_start,
                             ws.item_n);
      int i192 = 0;
      Ck(hipMemcpy(&i192, ws.nitems, 4, hipMemcpyDeviceToHost), "items");
      std::printf("  192-pair items: %d\n", i192);
      items128();
    }
    for (int fmt : {kFmtNvfp4, kFmtQ8}) {
      if (fmt == kFmtQ8 && !q8)
        continue;
      const bool nv = fmt == kFmtNvfp4;
      const char* tag = nv ? "NVFP4" : "Q8_0";
      GP3 p{};
      p.W = nv ? dgu : dqgu;
      p.wexp = (nv ? rb_gu : rq_gu) * 2 * FF;
      p.escale = desc;
      p.ah = dh;
      p.actrow = ws.postok;
      p.nitems = ws.nitems;
      p.item_e = ws.item_e;
      p.item_start = ws.item_start;
      p.item_n = ws.item_n;
      GP3 d{};
      d.W = nv ? ddn : dqdn;
      d.wexp = (nv ? rb_dn : rq_dn) * K;
      d.escale = desc;
      d.ah = act0;
      d.nitems = ws.nitems;
      d.item_e = ws.item_e;
      d.item_start = ws.item_start;
      d.item_n = ws.item_n;
      d.ldo = K;
      d.postok = ws.postok;
      d.pair = ws.pair;
      d.posw = ws.posw;
      const dim3 grid(max_items * 18);
      char nm[96];
      auto name = [&](const char* what) {
        std::snprintf(nm, sizeof nm, "%s %s", tag, what);
        return nm;
      };
      // the I12 reference: gate/up into act0, down of act0 into ye0
      items128();
      poison(act0, abytes);
      poison(ye0, ybytes);
      p.outh = act0;
      d.out = ye0;
      timeit(name("gate/up I12"), fgu, [&] {
        if (nv)
          k_gu128_i12<FMT_NVFP4><<<grid, 256>>>(p, 18);
        else
          k_gu128_i12<FMT_Q8><<<grid, 256>>>(p, 18);
      });
      timeit(name("down I12"), fdn, [&] {
        if (nv)
          k_g128_i12<FMT_NVFP4, 2, 1152><<<grid, 256>>>(d, 18);
        else
          k_g128_i12<FMT_Q8, 2, 1152><<<grid, 256>>>(d, 18);
      });
      // production (MoeGuPrefill / MoeDownPrefill, kMoeTgn)
      poison(act1, abytes);
      poison(ye1, ybytes);
      timeit(name("gate/up I14 (production)"), fgu, [&] {
        MoeGuPrefill(nullptr, fmt, TILE, p.W, desc, dh, act1, ws, max_items,
                     kSituBeta, kSituLinearBeta, FF);
      });
      std::printf("%s gate/up I14 vs I12 bytes %s\n", tag, same(act0, act1, abytes));
      timeit(name("down I14 (production)"), fdn, [&] {
        MoeDownPrefill(nullptr, fmt, TILE, d.W, desc, act0, ye1, ws, max_items, K);
      });
      std::printf("%s down I14 vs I12 bytes %s\n", tag, same(ye0, ye1, ybytes));
      // the other token-group count than production's: TGN 6 (12 waves,
      // k_items192's items, rebuilt in each timed launch as production would)
      // or TGN 4 (8 waves, 128-pair items)
      const int alt = kMoeTgn == 4 ? 6 : 4;
      if (alt == 4)
        items128();
      poison(act1, abytes);
      poison(ye1, ybytes);
      p.outh = act1;
      d.out = ye1;
      char an[48];
      std::snprintf(an, sizeof an, "gate/up TGN %d (%d waves)", alt, 2 * alt);
      timeit(name(an), fgu, [&] {
        if (alt == 6) {
          k_items192<<<1, 128>>>(ws.goff, ws.nitems, ws.item_e, ws.item_start,
                                 ws.item_n);
          if (nv)
            k_gu128<FMT_NVFP4, 6><<<grid, 384>>>(p, 18);
          else
            k_gu128<FMT_Q8, 6><<<grid, 384>>>(p, 18);
        } else {
          if (nv)
            k_gu128<FMT_NVFP4, 4><<<grid, 256>>>(p, 18);
          else
            k_gu128<FMT_Q8, 4><<<grid, 256>>>(p, 18);
        }
      });
      std::printf("%s gate/up TGN %d vs I12 bytes %s\n", tag, alt, same(act0, act1, abytes));
      std::snprintf(an, sizeof an, "down TGN %d (%d waves)", alt, 2 * alt);
      timeit(name(an), fdn, [&] {
        if (alt == 6) {
          k_items192<<<1, 128>>>(ws.goff, ws.nitems, ws.item_e, ws.item_start,
                                 ws.item_n);
          if (nv)
            k_g128<FMT_NVFP4, 2, 1152, 6><<<grid, 384>>>(d, 18);
          else
            k_g128<FMT_Q8, 2, 1152, 6><<<grid, 384>>>(d, 18);
        } else {
          if (nv)
            k_g128<FMT_NVFP4, 2, 1152, 4><<<grid, 256>>>(d, 18);
          else
            k_g128<FMT_Q8, 2, 1152, 4><<<grid, 256>>>(d, 18);
        }
      });
      std::printf("%s down TGN %d vs I12 bytes %s\n", tag, alt, same(ye0, ye1, ybytes));
    }
  };
  run_case("uniform", uni, true);
  run_case("balanced", bal, false);
  run_case("skewed", skew, false);
  run_case("edges", edges, true);
  run_case("small", small, true);
  if (!rec.empty())
    run_case(ids_file, rec, false);

  // dense Q8_0 (UD-Q4's GemmDense, k_g128 EPI 0): T tokens as 128-token items
  // of one matrix with partial items (17, 5 and 106 tokens)
  for (int kd : {2304, 3072}) {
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
    GemmItems gi{Up(ni), Up(ie), Up(is), Up(in), items, 128};
    GP3 g{};
    g.W = Up(wd);
    g.ah = Up(x);
    g.nitems = gi.nitems;
    g.item_e = gi.item_e;
    g.item_start = gi.item_start;
    g.item_n = gi.item_n;
    g.ldo = M;
    float* y0 = Zero<float>((std::size_t)T * M);
    float* y1 = Zero<float>((std::size_t)T * M);
    poison(y0, (std::size_t)T * M * 4);
    poison(y1, (std::size_t)T * M * 4);
    const dim3 gd(items * (M / 128));
    const double fl = 2.0 * T * M * kd;
    char n0[48], n1[48];
    std::snprintf(n0, sizeof n0, "dense Q8 K=%d I12", kd);
    std::snprintf(n1, sizeof n1, "dense Q8 K=%d I14 (production)", kd);
    timeit(n0, fl, [&] {
      g.out = y0;
      if (kd == 2304)
        k_g128_i12<FMT_Q8, 0, 2304><<<gd, 256>>>(g, M / 128);
      else
        k_g128_i12<FMT_Q8, 0, 3072><<<gd, 256>>>(g, M / 128);
    });
    timeit(n1, fl, [&] { GemmDense(nullptr, g.W, M, kd, g.ah, y1, gi); });
    std::printf("dense Q8 K=%d I14 vs I12 bytes %s\n", kd,
                same(y0, y1, (std::size_t)T * M * 4));
  }
  // the dequantisation over every nibble dword (I10)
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
  return 0;
}
