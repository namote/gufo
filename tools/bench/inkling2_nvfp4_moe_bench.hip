// Inkling 2 Mini NVFP4 expert prefill kernels (src/models/inkling2/hip/fast.hip
// k_gu128 / k_g128, the integer tier's F16-WMMA MoE of a 4,096-token ubatch)
// against candidate variants on the same routed items: time per launch and
// whether every output byte matches the production kernel.
//
//   build: see build/b1/pass-20261129i9 (clang -x hip, pinned closure)
//   run:   inkling2_nvfp4_moe_bench [reps]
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
  // down (the production kernel only, for its time)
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
  return 0;
}
