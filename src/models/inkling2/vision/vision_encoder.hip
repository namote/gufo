// Inkling 2 Mini vision encoder: kernels + host driver. MIT.
// Reference: llama.cpp tools/mtmd/models/inkling2v.cpp, mtmd-graph.cpp
// (build_vit, build_inp, resize_position_embeddings, build_rope_2d,
// build_patch_merge_permute) at e412c6f.
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "mmproj_gguf.hpp"
#include "src/kernels/rocm/attention/dense_rows.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/gemm/tiled.hpp"
#include "src/kernels/rocm/w8a8/block_dot.hpp"
#include "vision_encoder.hpp"

namespace gufo::models::inkling2::vision {
namespace {

constexpr int kT_F32 = 0, kT_F16 = 1, kT_Q8 = 8, kT_BF16 = 30;
constexpr int kEmbd = 1024, kHeads = 16, kHeadDim = 64, kFfn = 4096,
              kLayers = 23;
constexpr int kPosGrid = 32;  // learned position table is 32 x 32
constexpr int kPatchElems = kPatch * kPatch * 3;  // 1200

typedef float v8f __attribute__((ext_vector_type(8)));

enum Epi { kEpiStore = 0, kEpiGelu = 1, kEpiResScale = 2 };

__device__ __forceinline__ float gelu_erf(float x) {
  return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

// f32 -> f16 of a value first rounded to f32: the empty asm keeps the
// compiler from fusing the producing FMA into a single-rounding v_fma_mix.
__device__ __forceinline__ _Float16 to_h(float x) {
  asm("" : "+v"(x));
  return (_Float16)x;
}

// f16(a * b) rounded once, as the scaled f32 -> f16 conversion compiles
// (v_fma_mixlo_f16 a, b, -0).
__device__ __forceinline__ _Float16 mul_to_h(float a, float b) {
  uint32_t r;
  asm("v_fma_mixlo_f16 %0, %1, %2, neg(0)" : "=v"(r) : "v"(a), "v"(b));
  return __builtin_bit_cast(_Float16, uint16_t(r));
}

__device__ __forceinline__ void epilogue(float v, int m, int n, int ldc,
                                         const float* bias, const float* ls,
                                         float* C, int epi) {
  if (bias)
    v += bias[n];
  if (epi == kEpiGelu)
    v = gelu_erf(v);
  float* c = C + size_t(m) * ldc + n;
  if (epi == kEpiResScale)
    *c += ls[n] * v;
  else
    *c = v;
}

// The value of lane ln of the other 16-lane half (ln ^ 16).
// Vision epilogues for the shared GEMM's F32 output fragments.
enum FastEpi { kFStore = 0, kFResScale = 1, kFGeluH = 2, kFQkv = 3 };

struct FastEpiArgs {
  const float* bias;  // [N] or null
  const float* ls;    // kFResScale
  float* C;           // kFStore / kFResScale (f32, row stride ldc)
  int ldc;
  _Float16* H;  // kFGeluH: f16 rows (stride ldc); kFQkv: Q rows (stride 1024)
  // kFQkv: Q (scaled by qscale), K and V^T (per column, keys contiguous,
  // stride ldvt), 2-D RoPE on Q and K from rope[pos][16] = (cos, sin).
  _Float16 *K16, *VT;
  int ldvt, gw;
  float qscale;
  const float2* rope;
};

// kFQkv epilogue for one 16-row tile of the wave: columns 0..1023 -> Q,
// 1024..2047 -> K (bias, 2-D RoPE, f16; Q also scaled by qscale), 2048.. ->
// V^T (bias, f16). The section is uniform per wave.
template<int TN>
__device__ __forceinline__ void qkv_epilogue(const v8f (&acc)[TN], int mrow,
                                             int ncol, int M, int lane,
                                             const FastEpiArgs& e) {
  const int ln = lane & 15, hi = lane >> 4;
  const int sec = ncol >> 10;  // 0 Q, 1 K, 2 V
#pragma unroll
  for (int tn = 0; tn < TN; tn++) {
    const int n = ncol + 16 * tn + ln, c = n & 1023;
    const float bn = e.bias[n];
    if (sec == 2) {
      // V^T: gather 8 consecutive rows per lane, one 16-byte store
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; i++)
        v[i] = acc[tn][i] + bn;
      float r[4];
#pragma unroll
      for (int j = 0; j < 4; j++)
        r[j] = gufo::hip::XorLane(hi ? v[j] : v[4 + j],16);
      typedef _Float16 v8h __attribute__((ext_vector_type(8)));
      v8h o;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        o[2 * j] = to_h(hi ? r[j] : v[j]);
        o[2 * j + 1] = to_h(hi ? v[4 + j] : r[j]);
      }
      if (mrow < M)  // rows up to ldvt (a multiple of 128) are masked
        *reinterpret_cast<v8h*>(e.VT + size_t(c) * e.ldvt + mrow + 8 * hi) = o;
      continue;
    }
    const int d = c & 63, half = d >> 5, i2 = (d & 31) >> 1;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int m = mrow + 2 * i + hi;
      const float x = acc[tn][i] + bn;
      const float px = __shfl_xor(x, 1);
      const int pos = min(m, M - 1);
      const int pw = pos == 0 ? 0 : (pos - 1) % e.gw + 1,
                ph = pos == 0 ? 0 : (pos - 1) / e.gw + 1;
      const float2 cs = e.rope[(half == 0 ? pw : ph) * 16 + i2];
      // k_rope's contraction: x0 cs - x1 sn = fma(x0, cs, -(x1 sn)),
      // x0 sn + x1 cs = fma(x1, cs, x0 sn)
      const float y = (d & 1) == 0 ? __builtin_fmaf(x, cs.x, -(px * cs.y))
                                   : __builtin_fmaf(x, cs.x, px * cs.y);
      if (m < M) {
        if (sec == 0)
          e.H[size_t(m) * kEmbd + c] = mul_to_h(y, e.qscale);
        else
          e.K16[size_t(m) * kEmbd + c] = to_h(y);
      }
    }
  }
}

template<int Epi>
struct VisionOutput {
  FastEpiArgs ep;
  __device__ void Write(v8f acc, unsigned t, unsigned r, unsigned tokens,
                        unsigned rows) const {
    const unsigned lane = threadIdx.x % 32, col = r + lane % 16;
    if constexpr (Epi == kFQkv) {
      const v8f fragment[]{acc};
      qkv_epilogue(fragment, t, r, tokens, lane, ep);
    } else {
      if (col >= rows)
        return;
      const float bias = ep.bias ? ep.bias[col] : 0;
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned token = t + 2 * i + lane / 16;
        if (token >= tokens)
          continue;
        const float v = acc[i] + bias;
        const auto off = size_t(token) * ep.ldc + col;
        if constexpr (Epi == kFGeluH)
          ep.H[off] = to_h(gelu_erf(v));
        else if constexpr (Epi == kFResScale)
          ep.C[off] += ep.ls[col] * v;
        else
          ep.C[off] = v;
      }
    }
  }
};
template<class W>
struct VisionRefRows {
  const W* weights;
  const float *x, *bias, *scale;
  float* y;
  int ldw, ldx, ldy, epi;
  template<unsigned Tokens>
  __device__ void Project(unsigned r, unsigned t, unsigned n,
                          unsigned k) const {
    float sums[Tokens];
    const auto* w = weights + size_t(r) * ldw;
    if constexpr (std::is_same_v<W, ::gufo::hip::Q8_0Block>) {
      for (unsigned j = 0; j < n; ++j)
        sums[j] = ::gufo::hip::Q8BlockLaneDot(w, 0, x + (size_t(t) + j) * ldx,
                                              k, threadIdx.x % 32);
    } else
      ::gufo::hip::gemm::RowDots(w, x + size_t(t) * ldx, k, ldx, n, sums);
    if (threadIdx.x % 32 == 0)
      for (unsigned j = 0; j < n; ++j)
        epilogue(sums[j], t + j, r, ldy, bias, scale, y, epi);
  }
};

// ---- elementwise / small kernels
// ------------------------------------------------------------

// u8 image (w x h, RGB) -> patches [n_patch][1200] (c, y, x order = the
// patch_embd weight layout), with -1 padding (in 0..255 units, as mtmd does)
// and (v - mean*255) / (std*255) normalisation.
__global__ void k_patchify(const uint8_t* __restrict__ img, int w, int h,
                           int gw, int gh, const float* mean255,
                           const float* std255, float* __restrict__ P) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size_t(gw) * gh * kPatchElems)
    return;
  const int p = int(idx / kPatchElems), e = int(idx % kPatchElems);
  const int c = e / (kPatch * kPatch), y = (e / kPatch) % kPatch,
            x = e % kPatch;
  const int X = (p % gw) * kPatch + x, Y = (p / gw) * kPatch + y;
  const float raw =
      (X < w && Y < h) ? float(img[(size_t(Y) * w + X) * 3 + c]) : -1.0f;
  P[idx] = (raw - mean255[c]) / std255[c];
}

// X[0] = class_embd + class_pos_embd; X[1 + p] = E[p] + bilinear(pos_table,
// 32x32 -> gh x gw, align_corners = false)[p]   (ggml_interpolate semantics,
// see ops.cpp upscale_f32).
__global__ void k_embed(const float* __restrict__ E,
                        const float* __restrict__ cls,
                        const float* __restrict__ cls_pos,
                        const float* __restrict__ pos, int gw, int gh,
                        float* __restrict__ X) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int n_pos = gw * gh + 1;
  if (idx >= size_t(n_pos) * kEmbd)
    return;
  const int r = int(idx / kEmbd), e = int(idx % kEmbd);
  if (r == 0) {
    X[idx] = cls[e] + cls_pos[e];
    return;
  }
  const int p = r - 1, px = p % gw, py = p / gw;
  const float sfx = float(gw) / kPosGrid, sfy = float(gh) / kPosGrid;
  const float fx = (float(px) + 0.5f) / sfx - 0.5f,
              fy = (float(py) + 0.5f) / sfy - 0.5f;
  int x0 = int(floorf(fx)), x1 = x0 + 1, y0 = int(floorf(fy)), y1 = y0 + 1;
  x0 = max(0, min(x0, kPosGrid - 1));
  x1 = max(0, min(x1, kPosGrid - 1));
  y0 = max(0, min(y0, kPosGrid - 1));
  y1 = max(0, min(y1, kPosGrid - 1));
  const float dx = fmaxf(0.f, fminf(fx - float(x0), 1.f)),
              dy = fmaxf(0.f, fminf(fy - float(y0), 1.f));
  const float a = pos[size_t(y0 * kPosGrid + x0) * kEmbd + e],
              b = pos[size_t(y0 * kPosGrid + x1) * kEmbd + e];
  const float c = pos[size_t(y1 * kPosGrid + x0) * kEmbd + e],
              d = pos[size_t(y1 * kPosGrid + x1) * kEmbd + e];
  X[idx] =
      E[size_t(p) * kEmbd + e] + (a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) +
                                  c * (1 - dx) * dy + d * dx * dy);
}

// LayerNorm over rows of 1024 (in-place safe: every element is read before any
// is written).
template<typename T>
__global__ void __launch_bounds__(256)
    k_layernorm(const float* x, const float* __restrict__ w,
                const float* __restrict__ b, T* y, int ldy, float eps) {
  __shared__ float red[8];
  const size_t row = size_t(blockIdx.x) * kEmbd;
  float v[4], s = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    v[i] = x[row + threadIdx.x + 256 * i];
    s += v[i];
  }
  auto bsum = [&](float t) {
    for (int o = 16; o; o >>= 1)
      t += __shfl_xor(t, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
      red[threadIdx.x >> 5] = t;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < 8; i++)
      r += red[i];
    return r;
  };
  const float mean = bsum(s) / kEmbd;
  float q = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float d = v[i] - mean;
    q += d * d;
  }
  const float rstd = rsqrtf(bsum(q) / kEmbd + eps);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int e = threadIdx.x + 256 * i;
    float r = (v[i] - mean) * rstd * w[e] + b[e];
    asm("" : "+v"(r));  // round to f32 first (no v_fma_mix for f16 rows)
    y[size_t(blockIdx.x) * ldy + e] = T(r);
  }
}

// 2-D axial RoPE on Q and K [n_pos][1024]: per head, dims 0..31 rotate with
// pos_w (adjacent pairs (2i, 2i+1), theta^(-2i/32)), dims 32..63 with pos_h.
// CLS is (0, 0); patch p is (x + 1, y + 1).
__global__ void k_rope(float* __restrict__ Q, float* __restrict__ K, int gw,
                       int n_pos, float theta) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size_t(n_pos) * kHeads * 32)
    return;
  const int pr = int(idx & 31), head = int((idx >> 5) % kHeads),
            t = int(idx / (32 * kHeads));
  const int half = pr >> 4, i = pr & 15;
  const int pw = t == 0 ? 0 : (t - 1) % gw + 1,
            ph = t == 0 ? 0 : (t - 1) / gw + 1;
  const float pos = float(half == 0 ? pw : ph);
  const float ang = pos * powf(theta, -float(2 * i) / 32.0f);
  float sn, cs;
  sincosf(ang, &sn, &cs);
  const size_t o = size_t(t) * kEmbd + head * kHeadDim + half * 32 + 2 * i;
  float x0 = Q[o], x1 = Q[o + 1];
  Q[o] = x0 * cs - x1 * sn;
  Q[o + 1] = x0 * sn + x1 * cs;
  x0 = K[o];
  x1 = K[o + 1];
  K[o] = x0 * cs - x1 * sn;
  K[o + 1] = x0 * sn + x1 * cs;
}

// cos/sin of the 2-D RoPE angles: rope[pos][i] = (cos, sin)(pos *
// theta^(-2i/32)), the same expressions as k_rope.
__global__ void k_rope_table(float2* __restrict__ rope, int n_pos_max,
                             float theta) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_pos_max * 16)
    return;
  const int i = idx & 15;
  const float pos = float(idx >> 4);
  const float ang = pos * powf(theta, -float(2 * i) / 32.0f);
  float sn, cs;
  sincosf(ang, &sn, &cs);
  rope[idx] = make_float2(cs, sn);
}

// X rows 1.. (patches, raster) -> M[token (i, j)][(dh, dw, e)] = patch (2i +
// dh, 2j + dw)
// (== ggml build_patch_merge_permute; tokens in raster order of the merged
// grid).
__global__ void k_merge(const float* __restrict__ X, int gw, int tw,
                        float* __restrict__ M, size_t total) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int tok = int(idx / (4 * kEmbd)), f = int(idx % (4 * kEmbd));
  const int dh = f / (2 * kEmbd), dw = (f / kEmbd) & 1, e = f % kEmbd;
  const int ti = tok / tw, tj = tok % tw;
  const int p = (2 * ti + dh) * gw + (2 * tj + dw);
  M[idx] = X[size_t(1 + p) * kEmbd + e];
}

// k_merge writing f16 rows (stride ldm) for the projector GEMM.
__global__ void k_merge_h(const float* __restrict__ X, int gw, int tw,
                          _Float16* __restrict__ M, int ldm, size_t total) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total)
    return;
  const int tok = int(idx / (4 * kEmbd)), f = int(idx % (4 * kEmbd));
  const int dh = f / (2 * kEmbd), dw = (f / kEmbd) & 1, e = f % kEmbd;
  const int ti = tok / tw, tj = tok % tw;
  const int p = (2 * ti + dh) * gw + (2 * tj + dw);
  M[size_t(tok) * ldm + f] = (_Float16)X[size_t(1 + p) * kEmbd + e];
}

// Test aid: x -> Q8_0 -> x per 32-block (d = fp16(amax/127), q = round(x/d)),
// as ggml's quantize_row_q8_0.
__global__ void k_q8_roundtrip(const float* __restrict__ x,
                               float* __restrict__ y, size_t n_blocks) {
  const size_t b = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= n_blocks)
    return;
  const float* p = x + b * 32;
  float amax = 0.f;
  for (int i = 0; i < 32; i++)
    amax = fmaxf(amax, fabsf(p[i]));
  const float d = amax / 127.f, id = d ? 1.f / d : 0.f;
  const float dh = __half2float(__float2half(d));
  for (int i = 0; i < 32; i++)
    y[b * 32 + i] = roundf(p[i] * id) * dh;
}

// ---- host
// ---------------------------------------------------------------------------------------

#define HIPOK(call)                                               \
  do {                                                            \
    hipError_t e_ = (call);                                       \
    if (e_ != hipSuccess) {                                       \
      if (err)                                                    \
        *err = std::string(#call) + ": " + hipGetErrorString(e_); \
      return false;                                               \
    }                                                             \
  } while (0)

struct DevLinear {
  const uint8_t* w = nullptr;
  int type = 0, n = 0, k = 0;
  size_t rowbytes = 0;
};

struct DevLayer {
  const float *ln1_w, *ln1_b, *ln2_w, *ln2_b, *ls1, *ls2;
  const float *bq, *bk, *bv, *bo, *b_up, *b_down;
  const float* bqkv = nullptr;  // fast mode: bq | bk | bv
  DevLinear q, k, v, o, up, down;
  DevLinear qkv;  // fast mode: Wq | Wk | Wv (q, k, v stay empty)
};

size_t RowBytesOf(int type, size_t k) {
  switch (type) {
    case kT_F32:
      return k * 4;
    case kT_F16:
    case kT_BF16:
      return k * 2;
    case kT_Q8:
      return k / 32 * 34;
  }
  return 0;
}

float HalfToF(uint16_t h) {
  const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
  float v;
  if (e == 0)
    v = std::ldexp(float(m), -24);
  else if (e == 31)
    v = m ? NAN : INFINITY;
  else
    v = std::ldexp(float(m | 1024), int(e) - 25);
  return s ? -v : v;
}

}  // namespace

struct VisionEncoder::Impl {
  Options opt;
  bool loaded = false;
  float eps = 1e-5f;
  float theta = 10000.f;
  int proj_dim = 0;
  std::vector<void*> allocs;
  const float *d_cls = nullptr, *d_cls_pos = nullptr, *d_pos = nullptr,
              *d_pre_w = nullptr, *d_pre_b = nullptr;
  const float *d_mean255 = nullptr, *d_std255 = nullptr;
  DevLinear patch, proj1, proj2;
  const float *b_proj1 = nullptr, *b_proj2 = nullptr;
  DevLayer layers[kLayers];

  // workspace (grown on demand)
  struct Buf {
    float* p = nullptr;
    size_t cap = 0;
  };
  // exact mode: f32 activations
  Buf X, XN, Q, K, V, O, H, OUT, QA;
  // fast mode: X f32 residual, f16 rows XH (LN output, attention output,
  // merged tokens), Q16/K16, VT (V^T), HH (FFN hidden, projector hidden), PF
  // (patches), EF (patch embeddings), RP (RoPE table)
  Buf XH, Q16, K16, VT, HH, PF, EF, RP;
  bool exact = false;  // exact reference mode: original weight types, FP32 FMA
                       // GEMMs, FP32 attention
  const char* tap_dir =
      nullptr;  // set by tests: dump X after each stage to this directory
  void Tap(hipStream_t s, const char* name, const float* dev, int rows,
           int cols) {
    if (!tap_dir)
      return;
    hipStreamSynchronize(s);
    std::vector<float> h(size_t(rows) * cols);
    hipMemcpy(h.data(), dev, h.size() * 4, hipMemcpyDeviceToHost);
    std::string path = std::string(tap_dir) + "/" + name + ".bin";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f)
      return;
    int hdr[4] = {rows, cols, 0, 0};
    std::fwrite(hdr, 4, 4, f);
    std::fwrite(h.data(), 4, h.size(), f);
    std::fclose(f);
  }
  uint8_t* d_img = nullptr;
  size_t img_cap = 0;
  size_t ws_bytes = 0;

  ~Impl() {
    for (void* p : allocs)
      hipFree(p);
    for (Buf* b : {&X, &XN, &Q, &K, &V, &O, &H, &OUT, &QA, &XH, &Q16, &K16, &VT,
                   &HH, &PF, &EF, &RP})
      if (b->p)
        hipFree(b->p);
    if (d_img)
      hipFree(d_img);
  }

  bool Upload(const void* host, size_t bytes, const void** dev,
              std::string* err) {
    void* d = nullptr;
    HIPOK(hipMalloc(&d, std::max<size_t>(bytes, 16)));
    allocs.push_back(d);
    HIPOK(hipMemcpy(d, host, bytes, hipMemcpyHostToDevice));
    *dev = d;
    return true;
  }
  // small tensor -> F32 device array (F32/F16/BF16 sources)
  bool UploadF32(const MmprojTensor* t, uint64_t expect, const float** dev,
                 std::string* err) {
    if (!t) {
      if (err)
        *err = "missing tensor";
      return false;
    }
    if (t->nelem() != expect) {
      if (err)
        *err = "bad shape: " + t->name;
      return false;
    }
    std::vector<float> f(expect);
    for (uint64_t i = 0; i < expect; i++) {
      if (t->type == kT_F32)
        std::memcpy(&f[i], t->data + i * 4, 4);
      else if (t->type == kT_F16) {
        uint16_t h;
        std::memcpy(&h, t->data + i * 2, 2);
        f[i] = HalfToF(h);
      } else if (t->type == kT_BF16) {
        uint16_t h;
        std::memcpy(&h, t->data + i * 2, 2);
        uint32_t u = uint32_t(h) << 16;
        std::memcpy(&f[i], &u, 4);
      } else {
        if (err)
          *err = "unsupported small tensor type: " + t->name;
        return false;
      }
    }
    return Upload(f.data(), expect * 4, reinterpret_cast<const void**>(dev),
                  err);
  }
  bool UploadLinear(const MmprojTensor* t, int n, int k, DevLinear* out,
                    std::string* err) {
    if (!t) {
      if (err)
        *err = "missing linear tensor";
      return false;
    }
    if (t->ne.size() != 2 || t->ne[0] != uint64_t(k) ||
        t->ne[1] != uint64_t(n)) {
      if (err)
        *err = "bad shape: " + t->name;
      return false;
    }
    if (!RowBytesOf(t->type, k) || (t->type == kT_Q8 && k % 32) || k % 16) {
      if (err)
        *err = "unsupported type/shape: " + t->name;
      return false;
    }
    const void* d;
    if (exact) {
      if (!Upload(t->data, t->nbytes, &d, err))
        return false;
      out->w = static_cast<const uint8_t*>(d);
      out->type = t->type;
      out->n = n;
      out->k = k;
      out->rowbytes = RowBytesOf(t->type, k);
      return true;
    }
    // fast mode: dequantise once to f16 (Q8_0 -> f16 rounds each d*q to 11
    // bits)
    const int ldh = k + 16;
    const size_t count = size_t(n) * ldh;
    const auto h = std::make_unique_for_overwrite<_Float16[]>(count);
    DequantF16(t, n, k, h.get(), ldh);
    if (!Upload(h.get(), count * 2, &d, err))
      return false;
    out->w = static_cast<const uint8_t*>(d);
    out->type = kT_F16;
    out->n = n;
    out->k = k;
    out->rowbytes = size_t(ldh) * 2;
    return true;
  }
  // Rows of t -> f16 rows of h (stride ldh; the ldh - k pad halves are
  // zeroed), split across host threads.
  static void DequantF16(const MmprojTensor* t, int n, int k, _Float16* h,
                         int ldh) {
    auto rows = [&](int r0, int r1) {
      for (int r = r0; r < r1; r++) {
        DequantRow(t->type, t->data + size_t(r) * RowBytesOf(t->type, k), k,
                   h + size_t(r) * ldh);
        std::fill(h + size_t(r) * ldh + k, h + size_t(r + 1) * ldh,
                  (_Float16)0);
      }
    };
    const int nt =
        int(std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
    const int per = (n + nt - 1) / nt;
    std::vector<std::thread> pool;
    for (int i = 1; i < nt && i * per < n; i++)
      pool.emplace_back(rows, i * per, std::min(n, (i + 1) * per));
    rows(0, std::min(n, per));
    for (std::thread& th : pool)
      th.join();
  }
  static void DequantRow(int type, const uint8_t* row, int k, _Float16* out) {
    for (int c = 0; c < k; c++) {
      float v;
      if (type == kT_F32)
        std::memcpy(&v, row + size_t(c) * 4, 4);
      else if (type == kT_F16) {
        uint16_t u;
        std::memcpy(&u, row + size_t(c) * 2, 2);
        v = HalfToF(u);
      } else if (type == kT_BF16) {
        uint16_t u;
        std::memcpy(&u, row + size_t(c) * 2, 2);
        uint32_t x = uint32_t(u) << 16;
        std::memcpy(&v, &x, 4);
      } else {
        const uint8_t* b = row + size_t(c / 32) * 34;
        uint16_t u;
        std::memcpy(&u, b, 2);
        v = HalfToF(u) * float(int8_t(b[2 + c % 32]));
      }
      out[c] = (_Float16)v;
    }
  }
  // fast mode: Wq | Wk | Wv as one f16 [3 * 1024][1024 + 16] linear
  bool UploadQkv(const MmprojTensor* const (&t)[3], DevLinear* out,
                 std::string* err) {
    constexpr int ldh = kEmbd + 16;
    const size_t count = size_t(3) * kEmbd * ldh;
    const auto h = std::make_unique_for_overwrite<_Float16[]>(count);
    for (int i = 0; i < 3; i++) {
      if (!t[i] || t[i]->ne.size() != 2 || t[i]->ne[0] != uint64_t(kEmbd) ||
          t[i]->ne[1] != uint64_t(kEmbd) || !RowBytesOf(t[i]->type, kEmbd)) {
        if (err)
          *err = "bad or missing attention q/k/v weight";
        return false;
      }
      DequantF16(t[i], kEmbd, kEmbd, h.get() + size_t(i) * kEmbd * ldh, ldh);
    }
    const void* d;
    if (!Upload(h.get(), count * 2, &d, err))
      return false;
    *out = {static_cast<const uint8_t*>(d), kT_F16, 3 * kEmbd, kEmbd,
            size_t(ldh) * 2};
    return true;
  }
  bool Grow(Buf& b, size_t n, std::string* err) {
    if (b.cap >= n)
      return true;
    if (b.p) {
      hipFree(b.p);
      ws_bytes -= b.cap * 4;
      b.p = nullptr;
      b.cap = 0;
    }
    HIPOK(hipMalloc(reinterpret_cast<void**>(&b.p), n * 4));
    b.cap = n;
    ws_bytes += n * 4;
    return true;
  }

  // Exact mode: C = epi(A W^T + bias) with the file's weight types, FP32.
  void Gemm(hipStream_t s, const DevLinear& L, const float* A, int lda, int M,
            float* C, int ldc, const float* bias, const float* ls, int epi) {
    if (opt.emulate_q8_acts && L.type == kT_Q8 && lda == L.k) {
      const size_t nb = size_t(M) * L.k / 32;
      k_q8_roundtrip<<<unsigned((nb + 255) / 256), 256, 0, s>>>(A, QA.p, nb);
      A = QA.p;
    }
    const auto dense = [&](const auto* weights) {
      using W = std::remove_cv_t<std::remove_pointer_t<decltype(weights)>>;
      ::gufo::hip::gemm::LaunchRowMap(
          VisionRefRows<W>{weights, A, bias, ls, C, int(L.rowbytes / sizeof(W)),
                           lda, ldc, epi},
          M, L.n, L.k, s);
    };
    switch (L.type) {
      case kT_F32:
        dense(reinterpret_cast<const float*>(L.w));
        break;
      case kT_F16:
        dense(reinterpret_cast<const __half*>(L.w));
        break;
      case kT_BF16:
        dense(reinterpret_cast<const hip_bfloat16*>(L.w));
        break;
      default:
        dense(reinterpret_cast<const ::gufo::hip::Q8_0Block*>(L.w));
    }
  }

  // Fast mode: f16 A rows (stride lda) times the f16 linear L.
  template<int EPI>
  void FastGemm(hipStream_t s, const DevLinear& L, const _Float16* A, int lda,
                int M, const FastEpiArgs& ep) {
    const _Float16* W = reinterpret_cast<const _Float16*>(L.w);
    const int ldw = int(L.rowbytes / 2);
    const ::gufo::hip::gemm::LinearTile<false, _Float16, _Float16,
                                        VisionOutput<EPI>>
        tile{W, A,   size_t(ldw), size_t(lda), 0, unsigned(M), unsigned(L.n),
             0, {ep}};
    ::gufo::hip::gemm::TiledGemm<false, 128, 128, 4, 2>
        <<<dim3((L.n + 127) / 128, (M + 127) / 128), 256, 0, s>>>(tile, L.k);
  }
  bool EncodeFast(hipStream_t s, int iw, int ih, const ImagePlan& plan,
                  std::string* err);
};

VisionEncoder::VisionEncoder() : impl_(new Impl) {}
VisionEncoder::~VisionEncoder() = default;
int VisionEncoder::embedding_dim() const {
  return impl_->proj_dim;
}
size_t VisionEncoder::device_bytes() const {
  size_t b = impl_->ws_bytes;
  return b;  // weights tracked separately by the caller via hipMemGetInfo if
             // needed
}

bool VisionEncoder::Load(const std::string& path, std::string* err,
                         bool exact_reference) {
  Impl& m = *impl_;
  m.exact = exact_reference;
  MmprojGguf g;
  if (!g.Open(path, err))
    return false;
  auto fail = [&](const std::string& s) {
    if (err)
      *err = s;
    return false;
  };
  std::string proj;
  if (!g.GetStr("clip.vision.projector_type", &proj) || proj != "inkling2v")
    return fail("projector_type is not inkling2v");
  uint32_t u;
  auto need = [&](const char* key, uint32_t want) {
    return g.GetU32(key, &u) && u == want;
  };
  if (!need("clip.vision.block_count", kLayers) ||
      !need("clip.vision.embedding_length", kEmbd) ||
      !need("clip.vision.attention.head_count", kHeads) ||
      !need("clip.vision.feed_forward_length", kFfn) ||
      !need("clip.vision.patch_size", kPatch) ||
      !need("clip.vision.spatial_merge_size", kMerge))
    return fail(
        "unexpected clip.vision hyper-parameters (want 23 layers, 1024, 16 "
        "heads, 4096, patch 20, merge 2)");
  if (!g.GetU32("clip.vision.projection_dim", &u))
    return fail("missing projection_dim");
  m.proj_dim = int(u);
  if (!exact_reference && (m.proj_dim <= 0 || m.proj_dim % 128))
    return fail("projection_dim must be a positive multiple of 128");
  if (!g.GetF32("clip.vision.attention.layer_norm_epsilon", &m.eps))
    m.eps = 1e-5f;
  std::vector<float> mean, stdv;
  if (!g.GetF32Array("clip.vision.image_mean", &mean) ||
      !g.GetF32Array("clip.vision.image_std", &stdv) || mean.size() != 3 ||
      stdv.size() != 3)
    return fail("missing image_mean/image_std");
  for (int c = 0; c < 3; c++) {
    mean[c] *= 255.f;
    stdv[c] *= 255.f;
  }
  if (!m.Upload(mean.data(), 12, reinterpret_cast<const void**>(&m.d_mean255),
                err))
    return false;
  if (!m.Upload(stdv.data(), 12, reinterpret_cast<const void**>(&m.d_std255),
                err))
    return false;

  if (!m.UploadF32(g.Find("v.class_embd"), kEmbd, &m.d_cls, err))
    return false;
  if (!m.UploadF32(g.Find("v.class_position_embd.weight"), kEmbd, &m.d_cls_pos,
                   err))
    return false;
  if (!m.UploadF32(g.Find("v.position_embd.weight"),
                   uint64_t(kPosGrid) * kPosGrid * kEmbd, &m.d_pos, err))
    return false;
  if (!m.UploadF32(g.Find("v.pre_ln.weight"), kEmbd, &m.d_pre_w, err))
    return false;
  if (!m.UploadF32(g.Find("v.pre_ln.bias"), kEmbd, &m.d_pre_b, err))
    return false;
  {  // patch embedding: kept F32 (K = 1200 is not a multiple of 32)
    const MmprojTensor* t = g.Find("v.patch_embd.weight");
    if (!t || t->nelem() != uint64_t(kEmbd) * kPatchElems)
      return fail("bad v.patch_embd.weight");
    std::vector<float> f(t->nelem());
    for (uint64_t i = 0; i < f.size(); i++) {
      if (t->type == kT_F32)
        std::memcpy(&f[i], t->data + i * 4, 4);
      else if (t->type == kT_F16) {
        uint16_t h;
        std::memcpy(&h, t->data + i * 2, 2);
        f[i] = HalfToF(h);
      } else if (t->type == kT_BF16) {
        uint16_t h;
        std::memcpy(&h, t->data + i * 2, 2);
        uint32_t x = uint32_t(h) << 16;
        std::memcpy(&f[i], &x, 4);
      } else
        return fail("unsupported patch_embd type");
    }
    const void* d;
    if (!m.Upload(f.data(), f.size() * 4, &d, err))
      return false;
    m.patch = {static_cast<const uint8_t*>(d), kT_F32, kEmbd, kPatchElems,
               size_t(kPatchElems) * 4};
  }
  for (int i = 0; i < kLayers; i++) {
    DevLayer& L = m.layers[i];
    const std::string p = "v.blk." + std::to_string(i) + ".";
    auto f1 = [&](const char* n, const float** d, uint64_t cnt) {
      return m.UploadF32(g.Find(p + n), cnt, d, err);
    };
    if (!f1("ln1.weight", &L.ln1_w, kEmbd) ||
        !f1("ln1.bias", &L.ln1_b, kEmbd) ||
        !f1("ln2.weight", &L.ln2_w, kEmbd) ||
        !f1("ln2.bias", &L.ln2_b, kEmbd) || !f1("ls1.weight", &L.ls1, kEmbd) ||
        !f1("ls2.weight", &L.ls2, kEmbd) || !f1("attn_q.bias", &L.bq, kEmbd) ||
        !f1("attn_k.bias", &L.bk, kEmbd) || !f1("attn_v.bias", &L.bv, kEmbd) ||
        !f1("attn_out.bias", &L.bo, kEmbd) ||
        !f1("ffn_up.bias", &L.b_up, kFfn) ||
        !f1("ffn_down.bias", &L.b_down, kEmbd))
      return false;
    if (m.exact) {
      if (!m.UploadLinear(g.Find(p + "attn_q.weight"), kEmbd, kEmbd, &L.q,
                          err) ||
          !m.UploadLinear(g.Find(p + "attn_k.weight"), kEmbd, kEmbd, &L.k,
                          err) ||
          !m.UploadLinear(g.Find(p + "attn_v.weight"), kEmbd, kEmbd, &L.v, err))
        return false;
    } else {
      const MmprojTensor* const qkv[3] = {g.Find(p + "attn_q.weight"),
                                          g.Find(p + "attn_k.weight"),
                                          g.Find(p + "attn_v.weight")};
      if (!m.UploadQkv(qkv, &L.qkv, err))
        return false;
      void* d = nullptr;
      if (hipMalloc(&d, 3 * kEmbd * sizeof(float)) != hipSuccess)
        return fail("hipMalloc failed for the q/k/v bias");
      m.allocs.push_back(d);
      float* b = static_cast<float*>(d);
      if (hipMemcpy(b, L.bq, kEmbd * 4, hipMemcpyDeviceToDevice) !=
              hipSuccess ||
          hipMemcpy(b + kEmbd, L.bk, kEmbd * 4, hipMemcpyDeviceToDevice) !=
              hipSuccess ||
          hipMemcpy(b + 2 * kEmbd, L.bv, kEmbd * 4, hipMemcpyDeviceToDevice) !=
              hipSuccess)
        return fail("q/k/v bias copy failed");
      L.bqkv = b;
    }
    if (!m.UploadLinear(g.Find(p + "attn_out.weight"), kEmbd, kEmbd, &L.o,
                        err) ||
        !m.UploadLinear(g.Find(p + "ffn_up.weight"), kFfn, kEmbd, &L.up, err) ||
        !m.UploadLinear(g.Find(p + "ffn_down.weight"), kEmbd, kFfn, &L.down,
                        err))
      return false;
  }
  const int merged = 4 * kEmbd;
  if (!m.UploadLinear(g.Find("mm.1.weight"), merged, merged, &m.proj1, err) ||
      !m.UploadLinear(g.Find("mm.2.weight"), m.proj_dim, merged, &m.proj2, err))
    return false;
  // optional projector biases (absent in the shipped file)
  if (g.Find("mm.1.bias") &&
      !m.UploadF32(g.Find("mm.1.bias"), merged, &m.b_proj1, err))
    return false;
  if (g.Find("mm.2.bias") &&
      !m.UploadF32(g.Find("mm.2.bias"), uint64_t(m.proj_dim), &m.b_proj2, err))
    return false;
  m.loaded = true;
  return true;
}

void VisionEncoder::ReleaseWorkspace() {
  Impl& m = *impl_;
  for (Impl::Buf* b :
       {&m.X, &m.XN, &m.Q, &m.K, &m.V, &m.O, &m.H, &m.OUT, &m.QA, &m.XH, &m.Q16,
        &m.K16, &m.VT, &m.HH, &m.PF, &m.EF, &m.RP}) {
    if (b->p)
      hipFree(b->p);
    b->p = nullptr;
    b->cap = 0;
  }
  if (m.d_img)
    hipFree(m.d_img);
  m.d_img = nullptr;
  m.img_cap = 0;
  m.ws_bytes = 0;
}

bool VisionEncoder::Encode(const uint8_t* rgb, int w, int h, hipStream_t s,
                           Result* out, std::string* err) {
  Impl& m = *impl_;
  if (!m.loaded) {
    if (err)
      *err = "encoder not loaded";
    return false;
  }
  if (w <= 0 || h <= 0) {
    if (err)
      *err = "empty image";
    return false;
  }
  const ImagePlan plan = PlanImage(w, h);
  ImageU8 scratch;
  const uint8_t* px = rgb;
  int iw = w, ih = h;
  if (plan.downscaled) {
    ImageU8 src;
    src.w = w;
    src.h = h;
    src.rgb.assign(rgb, rgb + size_t(w) * h * 3);
    const ImageU8& r = ApplyPlan(src, plan, &scratch);
    iw = r.w;
    ih = r.h;
    px = r.rgb.data();
  }
  const int gw = plan.grid_w, gh = plan.grid_h, np = gw * gh, n_pos = np + 1,
            tw = plan.tok_w, nt = plan.n_tokens;
  const size_t img_bytes = size_t(iw) * ih * 3;
  if (m.img_cap < img_bytes) {
    if (m.d_img)
      hipFree(m.d_img);
    m.d_img = nullptr;
    HIPOK(hipMalloc(reinterpret_cast<void**>(&m.d_img), img_bytes));
    m.img_cap = img_bytes;
  }
  const size_t sz_pos = size_t(n_pos) * kEmbd;
  if (m.exact) {
    if (!m.Grow(m.X, sz_pos, err) || !m.Grow(m.XN, sz_pos, err) ||
        !m.Grow(m.Q, sz_pos, err) || !m.Grow(m.K, sz_pos, err) ||
        !m.Grow(m.V, sz_pos, err) || !m.Grow(m.O, sz_pos, err) ||
        !m.Grow(m.H, std::max(size_t(n_pos) * kFfn, size_t(np) * kPatchElems),
                err) ||
        !m.Grow(m.OUT, size_t(nt) * m.proj_dim, err) ||
        (m.opt.emulate_q8_acts && !m.Grow(m.QA, size_t(n_pos) * kFfn, err)))
      return false;
  }
  // The upload is synchronous w.r.t. the host buffer so the caller may reuse
  // `rgb` right away.
  HIPOK(hipMemcpyAsync(m.d_img, px, img_bytes, hipMemcpyHostToDevice, s));
  HIPOK(hipStreamSynchronize(s));
  if (!m.exact) {
    if (!m.EncodeFast(s, iw, ih, plan, err))
      return false;
    out->embd = m.OUT.p;
    out->n_tokens = nt;
    out->tok_w = plan.tok_w;
    out->tok_h = plan.tok_h;
    out->dim = m.proj_dim;
    out->plan = plan;
    return true;
  }

  auto blocks = [](size_t n, int t) { return unsigned((n + t - 1) / t); };
  k_patchify<<<blocks(size_t(np) * kPatchElems, 256), 256, 0, s>>>(
      m.d_img, iw, ih, gw, gh, m.d_mean255, m.d_std255, m.H.p);
  m.Gemm(s, m.patch, m.H.p, kPatchElems, np, m.Q.p, kEmbd, nullptr, nullptr,
         kEpiStore);  // E -> Q
  k_embed<<<blocks(sz_pos, 256), 256, 0, s>>>(m.Q.p, m.d_cls, m.d_cls_pos,
                                              m.d_pos, gw, gh, m.X.p);
  m.Tap(s, "embeddings", m.X.p, n_pos, kEmbd);
  k_layernorm<<<n_pos, 256, 0, s>>>(m.X.p, m.d_pre_w, m.d_pre_b, m.X.p, kEmbd,
                                    m.eps);
  m.Tap(s, "pre_ln", m.X.p, n_pos, kEmbd);

  const float scale = 1.0f / std::sqrt(float(kHeadDim));
  for (int il = 0; il < kLayers; il++) {
    const DevLayer& L = m.layers[il];
    k_layernorm<<<n_pos, 256, 0, s>>>(m.X.p, L.ln1_w, L.ln1_b, m.XN.p, kEmbd,
                                      m.eps);
    m.Gemm(s, L.q, m.XN.p, kEmbd, n_pos, m.Q.p, kEmbd, L.bq, nullptr,
           kEpiStore);
    m.Gemm(s, L.k, m.XN.p, kEmbd, n_pos, m.K.p, kEmbd, L.bk, nullptr,
           kEpiStore);
    m.Gemm(s, L.v, m.XN.p, kEmbd, n_pos, m.V.p, kEmbd, L.bv, nullptr,
           kEpiStore);
    k_rope<<<blocks(size_t(n_pos) * kHeads * 32, 256), 256, 0, s>>>(
        m.Q.p, m.K.p, gw, n_pos, m.theta);
    gufo::hip::attention::LaunchPerQuery<kHeadDim>(
        gufo::hip::attention::DenseRows<float>{
            m.Q.p, m.K.p, m.V.p, m.O.p, unsigned(n_pos), kHeadDim, 1, kEmbd,
            kEmbd, kEmbd, 1, kHeadDim, kEmbd, scale},
        n_pos, kHeads, 1, s);
    if (m.tap_dir && il == 0)
      m.Tap(s, "attnO-0", m.O.p, n_pos, kEmbd);
    m.Gemm(s, L.o, m.O.p, kEmbd, n_pos, m.X.p, kEmbd, L.bo, L.ls1,
           kEpiResScale);
    k_layernorm<<<n_pos, 256, 0, s>>>(m.X.p, L.ln2_w, L.ln2_b, m.XN.p, kEmbd,
                                      m.eps);
    m.Gemm(s, L.up, m.XN.p, kEmbd, n_pos, m.H.p, kFfn, L.b_up, nullptr,
           kEpiGelu);
    m.Gemm(s, L.down, m.H.p, kFfn, n_pos, m.X.p, kEmbd, L.b_down, L.ls2,
           kEpiResScale);
    if (m.tap_dir)
      m.Tap(s, ("layer_out-" + std::to_string(il)).c_str(), m.X.p, n_pos,
            kEmbd);
  }
  const size_t total = size_t(nt) * 4 * kEmbd;
  k_merge<<<blocks(total, 256), 256, 0, s>>>(m.X.p, gw, tw, m.Q.p, total);
  m.Gemm(s, m.proj1, m.Q.p, 4 * kEmbd, nt, m.K.p, 4 * kEmbd, m.b_proj1, nullptr,
         kEpiGelu);
  m.Gemm(s, m.proj2, m.K.p, 4 * kEmbd, nt, m.OUT.p, m.proj_dim, m.b_proj2,
         nullptr, kEpiStore);
  HIPOK(hipGetLastError());
  m.Tap(s, "projected", m.OUT.p, nt, m.proj_dim);

  out->embd = m.OUT.p;
  out->n_tokens = nt;
  out->tok_w = plan.tok_w;
  out->tok_h = plan.tok_h;
  out->dim = m.proj_dim;
  out->plan = plan;
  return true;
}

// Fast path. Per layer: LN1 -> f16, one Q|K|V GEMM (RoPE, Q scale, f16 and
// V^T in the epilogue), attention (f16 out), O GEMM (+= ls1 * ...), LN2 ->
// f16, up GEMM (GELU -> f16), down GEMM (+= ls2 * ...). Every output is the
// same WMMA sequence on the same f16 operands as the unfused kernels.
bool VisionEncoder::Impl::EncodeFast(hipStream_t s, int iw, int ih,
                                     const ImagePlan& plan, std::string* err) {
  Impl& m = *this;
  const int gw = plan.grid_w, gh = plan.grid_h, np = gw * gh, n_pos = np + 1,
            tw = plan.tok_w, nt = plan.n_tokens;
  constexpr int ldx = kEmbd + 16, ldf = kFfn + 16, ldm = 4 * kEmbd + 16;
  const int ldvt = (n_pos + 127) / 128 * 128;
  const int pos_max = std::max(gw, gh) + 1;
  auto halves = [](size_t n) { return (n + 1) / 2 + 8; };
  if (!m.Grow(m.X, size_t(n_pos) * kEmbd, err) ||
      !m.Grow(m.XH, halves(std::max(size_t(n_pos) * ldx, size_t(nt) * ldm)),
              err) ||
      !m.Grow(m.Q16, halves(size_t(n_pos) * kEmbd), err) ||
      !m.Grow(m.K16, halves(size_t(n_pos) * kEmbd), err) ||
      !m.Grow(m.VT, halves(size_t(kEmbd) * ldvt), err) ||
      !m.Grow(m.HH, halves(std::max(size_t(n_pos) * ldf, size_t(nt) * ldm)),
              err) ||
      !m.Grow(m.PF, size_t(np) * kPatchElems, err) ||
      !m.Grow(m.EF, size_t(np) * kEmbd, err) ||
      !m.Grow(m.RP, size_t(pos_max) * 16 * 2, err) ||
      !m.Grow(m.OUT, size_t(nt) * m.proj_dim, err))
    return false;
  _Float16* XH = reinterpret_cast<_Float16*>(m.XH.p);
  _Float16* HH = reinterpret_cast<_Float16*>(m.HH.p);
  _Float16* Q16 = reinterpret_cast<_Float16*>(m.Q16.p);
  _Float16* K16 = reinterpret_cast<_Float16*>(m.K16.p);
  _Float16* VT = reinterpret_cast<_Float16*>(m.VT.p);
  float2* rope = reinterpret_cast<float2*>(m.RP.p);
  auto blocks = [](size_t n, int t) { return unsigned((n + t - 1) / t); };

  k_patchify<<<blocks(size_t(np) * kPatchElems, 256), 256, 0, s>>>(
      m.d_img, iw, ih, gw, gh, m.d_mean255, m.d_std255, m.PF.p);
  Gemm(s, m.patch, m.PF.p, kPatchElems, np, m.EF.p, kEmbd, nullptr, nullptr,
       kEpiStore);
  k_embed<<<blocks(size_t(n_pos) * kEmbd, 256), 256, 0, s>>>(
      m.EF.p, m.d_cls, m.d_cls_pos, m.d_pos, gw, gh, m.X.p);
  k_layernorm<<<n_pos, 256, 0, s>>>(m.X.p, m.d_pre_w, m.d_pre_b, m.X.p, kEmbd,
                                    m.eps);
  k_rope_table<<<blocks(size_t(pos_max) * 16, 256), 256, 0, s>>>(rope, pos_max,
                                                                 m.theta);

  const float scale = 1.0f / std::sqrt(float(kHeadDim));
  FastEpiArgs qkv{};
  qkv.H = Q16;
  qkv.K16 = K16;
  qkv.VT = VT;
  qkv.ldvt = ldvt;
  qkv.gw = gw;
  qkv.qscale = scale * 1.4426950408889634f;
  qkv.rope = rope;
  for (int il = 0; il < kLayers; il++) {
    const DevLayer& L = m.layers[il];
    k_layernorm<<<n_pos, 256, 0, s>>>(m.X.p, L.ln1_w, L.ln1_b, XH, ldx, m.eps);
    qkv.bias = L.bqkv;
    m.FastGemm<kFQkv>(s, L.qkv, XH, ldx, n_pos, qkv);
    gufo::hip::attention::LaunchWmmaRows<kHeadDim>(
        gufo::hip::attention::DenseRows<_Float16>{
            Q16, K16, VT, XH, unsigned(n_pos), kHeadDim, 1, kEmbd, kEmbd, 1,
            unsigned(ldvt), unsigned(kHeadDim * ldvt), unsigned(ldx),
            0.6931471805599453F},
        n_pos, kHeads, s);
    FastEpiArgs o{};
    o.bias = L.bo;
    o.ls = L.ls1;
    o.C = m.X.p;
    o.ldc = kEmbd;
    m.FastGemm<kFResScale>(s, L.o, XH, ldx, n_pos, o);
    k_layernorm<<<n_pos, 256, 0, s>>>(m.X.p, L.ln2_w, L.ln2_b, XH, ldx, m.eps);
    FastEpiArgs up{};
    up.bias = L.b_up;
    up.H = HH;
    up.ldc = ldf;
    m.FastGemm<kFGeluH>(s, L.up, XH, ldx, n_pos, up);
    FastEpiArgs down{};
    down.bias = L.b_down;
    down.ls = L.ls2;
    down.C = m.X.p;
    down.ldc = kEmbd;
    m.FastGemm<kFResScale>(s, L.down, HH, ldf, n_pos, down);
  }
  const size_t total = size_t(nt) * 4 * kEmbd;
  k_merge_h<<<blocks(total, 256), 256, 0, s>>>(m.X.p, gw, tw, XH, ldm, total);
  FastEpiArgs p1{};
  p1.bias = m.b_proj1;
  p1.H = HH;
  p1.ldc = ldm;
  m.FastGemm<kFGeluH>(s, m.proj1, XH, ldm, nt, p1);
  FastEpiArgs p2{};
  p2.bias = m.b_proj2;
  p2.C = m.OUT.p;
  p2.ldc = m.proj_dim;
  m.FastGemm<kFStore>(s, m.proj2, HH, ldm, nt, p2);
  HIPOK(hipGetLastError());
  return true;
}

}  // namespace gufo::models::inkling2::vision
