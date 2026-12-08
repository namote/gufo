// LDS-fed F16 WMMA GEMM tile sweep on gfx1151 (C01, 2026-12-09).
//
// Y[token][row] = sum_k X[token][k] * W[row][k], FP16 operands, FP32
// accumulation, with the weights already FP16 (no decode): the dense
// structure's own ceiling. Each variant is one template instance:
//   BM x BN   weight rows x tokens per workgroup
//   WM x WN   waves; each wave owns (BM/16/WM) x (BN/16/WN) fragments
//   KST       K16 steps per LDS stage
//   Mode      0 one LDS buffer, loads one stage ahead, two barriers per
//             stage (the shared kernel's structure); 1 two LDS buffers, one
//             barrier; 2 LDS and WMMA only (stage once, same barriers);
//             3 mode 0 with loads two stages ahead; 4 mode 0 with every
//             block reading tile (0, 0), so global data stays L2-resident.
//   G         row tiles per scheduling group (1: token tiles fastest).
// LDS layout and swizzle are the shared kernel's ([k16][tile][row][32 B],
// row ^ (k16 & 3), 16-byte halves swapped by row bit0 ^ bit2). Modes 2 and 4
// compute on the wrong data on purpose; only their time is meaningful.
//
// Measured 2026-12-09 (KNOWHOW "C01 F16 WMMA tile sweep"), q27 shapes, all
// four: 256x256 8x4 K64 mode 0 37.9-38.1 TF, mode 2 43.0-43.3, mode 4 39.0;
// 4x4 fragments 37.5 / 44.1 / 38.9; 256x128 4x2 37.7 / 44.6 / 40.2; 128x128
// 2x2 23.9 / 45.7 / 36.6; every K32 stage (double-buffered or not) 23-26.
//
// Run: ./f16_wmma_tile_bench [tokens]   (default 2048; q27 shapes)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_OK(expr)                                                    \
  do {                                                                  \
    const hipError_t err_ = (expr);                                     \
    if (err_ != hipSuccess) {                                           \
      std::fprintf(stderr, "%s:%d hip error: %s\n", __FILE__, __LINE__, \
                   hipGetErrorString(err_));                            \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

namespace {

using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v16h LoadFrag(const uint4* p) {
  union {
    v16h f;
    uint4 q[2];
  } bits;
  const unsigned row = threadIdx.x & 15, shift = (row ^ (row >> 2)) & 1;
  bits.q[0] = p[shift];
  bits.q[1] = p[shift ^ 1];
  return bits.f;
}

template<int BM, int BN, int WM, int WN, int KST, int Mode, int Occ>
__global__ __launch_bounds__(WM * WN * 32,
                             Occ) void Gemm(const _Float16* __restrict__ w,
                                            const _Float16* __restrict__ x,
                                            float* __restrict__ y, int tokens,
                                            int rows, int k, int group) {
  constexpr bool DB = Mode == 1;
  constexpr int T = WM * WN * 32, FA = BM / 16 / WM, FB = BN / 16 / WN;
  constexpr int NB = DB ? 2 : 1;
  // One 32-byte (row, K16) cell per thread and pass, as the shared kernel.
  constexpr int CA = (BM * KST + T - 1) / T, CB = (BN * KST + T - 1) / T;
  static_assert(FA * WM * 16 == BM && FB * WN * 16 == BN);
  __shared__ uint4 sa[NB][KST][BM / 16][16][2];
  __shared__ uint4 sb[NB][KST][BN / 16][16][2];
  const int tid = threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid / 32);
  const int wr = wave / WN, wt = wave % WN, sl = lane & 15;
  // Row groups: `group` row tiles, tokens within the group, rows fastest.
  const int linear = blockIdx.y * gridDim.x + blockIdx.x;
  const int g = linear / (group * gridDim.x),
            within = linear % (group * gridDim.x);
  const int rows_in = min(group, int(gridDim.y) - g * group);
  const int rt = g * group + within % rows_in, tt = within / rows_in;
  // Mode 4: mode 0 with every block reading tile (0, 0), L2-resident.
  const _Float16* wb = w + (Mode == 4 ? 0 : std::size_t(rt) * BM * k);
  const _Float16* xb = x + (Mode == 4 ? 0 : std::size_t(tt) * BN * k);
  uint4 ra[CA][2], rb[CB][2], ra2[CA][2], rb2[CB][2];
  const auto gload = [&](int s, uint4(&ra)[CA][2], uint4(&rb)[CB][2]) {
    const int k0 = s * KST * 16;
#pragma unroll
    for (int p = 0; p < CA; ++p) {
      const int c = p * T + tid, row = c / KST, ks = c % KST;
      if (c < BM * KST) {
        const auto* src = reinterpret_cast<const uint4*>(
            wb + std::size_t(row) * k + k0 + ks * 16);
        ra[p][0] = src[0];
        ra[p][1] = src[1];
      }
    }
#pragma unroll
    for (int p = 0; p < CB; ++p) {
      const int c = p * T + tid, row = c / KST, ks = c % KST;
      if (c < BN * KST) {
        const auto* src = reinterpret_cast<const uint4*>(
            xb + std::size_t(row) * k + k0 + ks * 16);
        rb[p][0] = src[0];
        rb[p][1] = src[1];
      }
    }
  };
  // By value, as the shared kernel's StoreSwizzled: an array reference here
  // lets the compiler index the staged registers through scratch.
  const auto put = [](uint4* dst, uint4 lo, uint4 hi, int row) {
    const int shift = (row ^ (row >> 2)) & 1;
    dst[shift] = lo;
    dst[shift ^ 1] = hi;
  };
  const auto lstore = [&](int buf, uint4(&ra)[CA][2], uint4(&rb)[CB][2]) {
#pragma unroll
    for (int p = 0; p < CA; ++p) {
      const int c = p * T + tid, row = c / KST, ks = c % KST;
      if (c < BM * KST)
        put(&sa[buf][ks][row / 16][(row % 16) ^ (ks & 3)][0], ra[p][0],
            ra[p][1], row);
    }
#pragma unroll
    for (int p = 0; p < CB; ++p) {
      const int c = p * T + tid, row = c / KST, ks = c % KST;
      if (c < BN * KST)
        put(&sb[buf][ks][row / 16][(row % 16) ^ (ks & 3)][0], rb[p][0],
            rb[p][1], row);
    }
  };
  v8f acc[FA][FB] = {};
  const auto compute = [&](int buf) {
#pragma unroll
    for (int ks = 0; ks < KST; ++ks) {
      v16h a[FA];
#pragma unroll
      for (int i = 0; i < FA; ++i)
        a[i] = LoadFrag(&sa[buf][ks][wr * FA + i][sl ^ (ks & 3)][0]);
#pragma unroll
      for (int j = 0; j < FB; ++j) {
        const v16h b = LoadFrag(&sb[buf][ks][wt * FB + j][sl ^ (ks & 3)][0]);
#pragma unroll
        for (int i = 0; i < FA; ++i)
          acc[i][j] =
              __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, a[i], acc[i][j]);
      }
    }
  };
  const int stages = k / (KST * 16);
  if constexpr (Mode == 1) {
    gload(0, ra, rb);
    lstore(0, ra, rb);
    __syncthreads();
    for (int s = 0; s < stages; ++s) {
      if (s + 1 < stages)
        gload(s + 1, ra, rb);
      compute(s & 1);
      if (s + 1 < stages)
        lstore((s + 1) & 1, ra, rb);
      __syncthreads();
    }
  } else if constexpr (Mode == 0 || Mode == 4) {
    gload(0, ra, rb);
    for (int s = 0; s < stages; ++s) {
      lstore(0, ra, rb);
      __syncthreads();
      if (s + 1 < stages)
        gload(s + 1, ra, rb);
      compute(0);
      __syncthreads();
    }
  } else if constexpr (Mode == 2) {
    // LDS and WMMA only: stage once, then the same barriers per stage.
    gload(0, ra, rb);
    lstore(0, ra, rb);
    for (int s = 0; s < stages; ++s) {
      __syncthreads();
      compute(0);
      __syncthreads();
    }
  } else {
    // Two register sets: loads issued two stages ahead (stages even).
    gload(0, ra, rb);
    gload(1, ra2, rb2);
    for (int s = 0; s < stages; s += 2) {
      lstore(0, ra, rb);
      __syncthreads();
      if (s + 2 < stages)
        gload(s + 2, ra, rb);
      compute(0);
      __syncthreads();
      lstore(0, ra2, rb2);
      __syncthreads();
      if (s + 3 < stages)
        gload(s + 3, ra2, rb2);
      compute(0);
      __syncthreads();
    }
  }
  const int hi = lane / 16;
#pragma unroll
  for (int i = 0; i < FA; ++i)
#pragma unroll
    for (int j = 0; j < FB; ++j) {
      const int row = rt * BM + (wr * FA + i) * 16 + sl;
      const int t0 = tt * BN + (wt * FB + j) * 16;
#pragma unroll
      for (int l = 0; l < 8; ++l)
        y[std::size_t(t0 + 2 * l + hi) * rows + row] = acc[i][j][l];
    }
}

__global__ void Reference(const _Float16* w, const _Float16* x, float* y,
                          int tokens, int rows, int k) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (row >= rows)
    return;
  float s = 0, a = 0;
  for (int i = 0; i < k; ++i) {
    const float p =
        float(x[std::size_t(t) * k + i]) * float(w[std::size_t(row) * k + i]);
    s += p;
    a += fabsf(p);
  }
  y[std::size_t(t) * rows + row] = s;
  y[std::size_t(tokens) * rows + std::size_t(t) * rows + row] = a;
}

__global__ void Fill(_Float16* p, std::size_t n, unsigned seed) {
  for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    unsigned h = unsigned(i) * 2654435761U ^ seed;
    h ^= h >> 13;
    h *= 0x5bd1e995U;
    h ^= h >> 15;
    p[i] = _Float16((float(h & 0xffff) / 65535.F - 0.5F) * 0.25F);
  }
}

struct Shape {
  const char* name;
  int rows, k;
};

template<int BM, int BN, int WM, int WN, int KST, int DB, int Occ>
void Run(const char* label, const Shape* shapes, int nshapes, int tokens,
         const _Float16* w, const _Float16* x, float* y, const float* ref,
         int group) {
  auto kernel = Gemm<BM, BN, WM, WN, KST, DB, Occ>;
  std::printf("%-28s g%-2d", label, group);
  double sum_t = 0, sum_f = 0;
  for (int s = 0; s < nshapes; ++s) {
    const Shape sh = shapes[s];
    const dim3 grid(tokens / BN, sh.rows / BM);
    hipEvent_t e0, e1;
    HIP_OK(hipEventCreate(&e0));
    HIP_OK(hipEventCreate(&e1));
    std::vector<float> ms;
    for (int it = 0; it < 8; ++it) {
      HIP_OK(hipEventRecord(e0));
      kernel<<<grid, WM * WN * 32>>>(w, x, y, tokens, sh.rows, sh.k, group);
      HIP_OK(hipEventRecord(e1));
      HIP_OK(hipEventSynchronize(e1));
      float t = 0;
      HIP_OK(hipEventElapsedTime(&t, e0, e1));
      if (it >= 2)
        ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    const double t = ms[ms.size() / 2];
    const double f = 2.0 * tokens * double(sh.rows) * sh.k;
    sum_t += t;
    sum_f += f;
    if (s == 0 && ref) {
      const std::size_t n = std::size_t(tokens) * sh.rows;
      std::vector<float> got(n), want(2 * n);
      HIP_OK(hipMemcpy(got.data(), y, n * 4, hipMemcpyDeviceToHost));
      HIP_OK(hipMemcpy(want.data(), ref, 2 * n * 4, hipMemcpyDeviceToHost));
      double worst = 0;
      for (std::size_t i = 0; i < n; ++i)
        worst = std::max(
            worst, std::fabs(double(got[i]) - want[i]) / (want[n + i] + 1e-6));
      std::printf(" [err/|p| %.1e]", worst);
    }
    std::printf(" %s %7.0f us %5.1f TF |", sh.name, t * 1e3, f / t * 1e-9);
    HIP_OK(hipEventDestroy(e0));
    HIP_OK(hipEventDestroy(e1));
  }
  std::printf(" all %5.1f TF\n", sum_f / sum_t * 1e-9);
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  const int tokens = argc > 1 ? std::atoi(argv[1]) : 2048;
  // q27 projections: fused gate/up, down, GDN qkv, attention/GDN out.
  const Shape shapes[] = {{"gateup", 34816, 5120},
                          {"down", 5120, 17408},
                          {"qkv", 10240, 5120},
                          {"out", 5120, 6144}};
  const int n = 4;
  std::size_t wmax = 0, ymax = 0;
  for (const auto& s : shapes) {
    wmax = std::max(wmax, std::size_t(s.rows) * s.k);
    ymax = std::max(ymax, std::size_t(tokens) * s.rows);
  }
  _Float16 *w, *x;
  float *y, *ref;
  HIP_OK(hipMalloc(&w, wmax * 2));
  HIP_OK(hipMalloc(&x, std::size_t(tokens) * 17408 * 2));
  HIP_OK(hipMalloc(&y, ymax * 4));
  HIP_OK(hipMalloc(&ref, 2 * std::size_t(tokens) * 34816 * 4));
  Fill<<<1024, 256>>>(w, wmax, 1);
  Fill<<<1024, 256>>>(x, std::size_t(tokens) * 17408, 2);
  Reference<<<dim3(34816 / 256, tokens), 256>>>(w, x, ref, tokens, 34816, 5120);
  HIP_OK(hipDeviceSynchronize());
#define RUN(BM, BN, WM, WN, KST, MODE, OCC, G)                               \
  Run<BM, BN, WM, WN, KST, MODE, OCC>(#BM "x" #BN " w" #WM "x" #WN " k" #KST \
                                          " m" #MODE " o" #OCC,              \
                                      shapes, n, tokens, w, x, y, ref, G)
  // Modes: 0 one buffer (shared kernel), 1 double buffer, 2 LDS+WMMA only,
  // 3 one buffer with loads two stages ahead.
  RUN(256, 256, 8, 4, 4, 0, 1, 1);
  RUN(256, 256, 8, 4, 4, 4, 1, 1);
  RUN(256, 256, 8, 4, 4, 2, 1, 1);
  RUN(256, 256, 4, 4, 4, 4, 1, 1);
  RUN(256, 128, 4, 2, 4, 0, 1, 1);
  RUN(256, 128, 4, 2, 4, 4, 1, 1);
  RUN(128, 128, 2, 2, 4, 0, 1, 1);
  RUN(128, 128, 2, 2, 4, 4, 1, 1);
  RUN(128, 128, 2, 2, 4, 1, 1, 1);
  RUN(128, 128, 2, 2, 2, 0, 2, 1);
  return 0;
}
