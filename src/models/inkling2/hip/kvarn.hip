// KVarN kernels of Inkling 2 Mini's global visits (hip/kvarn.hpp,
// plan/inkling2/I5-DESIGN.md §3-4). Correct first: SIMT attention, the
// shared quantizer tile; the faster forms are the design's kernel plan.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "src/core/hip/detail/kvarn_device.hpp"
#include "src/core/hip/kvarn_layout.hpp"
#include "src/models/inkling2/hip/kvarn.hpp"
#include "src/models/inkling2/kvarn_record.hpp"

namespace gufo::models::inkling2::fast {
namespace {

namespace kd = ::gufo::hip::kvarn_detail;
using ::gufo::hip::KvarnFp16Row;
using ::gufo::hip::KvarnRecordLayout;
using ::gufo::hip::KvarnValueOrder;

constexpr unsigned kGroup = 128;      // positions per group
constexpr unsigned kPairDim = 256;    // channels of a record (a KV-head pair)
constexpr unsigned kRow = 1024;       // f16 of one K or V row (8 heads)
constexpr unsigned kHd = 128;         // head width
constexpr unsigned kNkv = 8;          // KV heads
constexpr unsigned kNr = 3;           // query heads per KV head
constexpr int kWin = 1024;            // relative-bias extent
constexpr unsigned kRd = 16;          // relative-bias features
constexpr float kRotation = 0.0625F;  // 1 / sqrt(256)

void Check(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 kvarn ") + what + ": " +
                             hipGetErrorString(e));
}

/// KvarnRecordOffset (kvarn_layout.hpp) in 32-bit arithmetic.
__device__ __forceinline__ std::size_t RecordOffset(const KvarnFormat& f,
                                                    unsigned row) {
  const unsigned gpp = static_cast<unsigned>(f.groups_per_page);
  const unsigned sub = (row / gpp) * static_cast<unsigned>(kKvarnPageSubRows) +
                       (row % gpp) * static_cast<unsigned>(f.group_sub_rows);
  return static_cast<std::size_t>(sub) * kKvarnSubRowBytes;
}

__device__ __forceinline__ void Unpack8(const uint4& raw, float (&y)[8]) {
  const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const __half2 h = __builtin_bit_cast(__half2, words[i]);
    y[2 * i] = __low2float(h);
    y[2 * i + 1] = __high2float(h);
  }
}

__device__ __forceinline__ uint4 Pack8(const float (&y)[8], float scale) {
  _Float16 h[8];
#pragma unroll
  for (unsigned j = 0; j < 8; ++j)
    h[j] = static_cast<_Float16>(y[j] * scale);
  return __builtin_bit_cast(uint4, h);
}

// ---------------------------------------------------------------------------
// Group quantizer: one 512-thread block per (pair, K or V, job). The job's
// 128 FP16 rows (unrotated) are rotated into staging, with the numerics of
// Qwen's LaunchKvarnWriteRows (FP16 rows, Fwht256, x 1/16, one FP16
// rounding), then quantized by the shared tile into the job's record.
// ---------------------------------------------------------------------------
struct FlushArgs {
  // Rows mode (pos != null): job r is row r of a decode/verification step.
  const SlotEntry* slot;
  const int* pos;
  // Groups mode: job j is group first_group + j of linear rows k / v.
  const __half* k;
  const __half* v;
  std::uint8_t* rec;
  unsigned first_group;
  KvarnFormat f;
  __half* staging;
};

template<int VBits, KvarnValueOrder Order, int KBits>
__global__ __launch_bounds__(512) void kvarn_flush(FlushArgs a) {
  const unsigned pair = blockIdx.x, job = blockIdx.z;
  const bool key = blockIdx.y == 0;
  const __half* src;
  std::uint8_t* rec;
  unsigned group;
  bool ring;
  if (a.pos != nullptr) {
    const unsigned end = static_cast<unsigned>(a.pos[job]) + 1;
    if (end % kGroup != 0 || end < 2 * kGroup)
      return;  // the whole block: no group ends at this row
    group = end / kGroup - 1;
    const SlotEntry* sl = a.slot + static_cast<std::size_t>(job) * 48;
    src = static_cast<const __half*>(key ? sl->k : sl->v);
    rec = static_cast<std::uint8_t*>(sl->rec);
    ring = true;
  } else {
    group = a.first_group + job;
    src = key ? a.k : a.v;
    rec = a.rec;
    ring = false;
  }
  __half* tile =
      a.staging +
      ((static_cast<std::size_t>(job) * 2 + (key ? 0 : 1)) * kKvarnPairs +
       pair) *
          kGroup * kPairDim;
  const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll 1
  for (unsigned i = 0; i < 8; ++i) {
    const unsigned u = 8 * wave + i, p = group * kGroup + u;
    const unsigned row = ring ? KvarnFp16Row(p) : p;
    const uint4 raw = *reinterpret_cast<const uint4*>(
        src + static_cast<std::size_t>(row) * kRow + pair * kPairDim +
        8 * lane);
    float y[8];
    Unpack8(raw, y);
    kd::Fwht256(y, lane);
    *reinterpret_cast<uint4*>(tile + u * kPairDim + 8 * lane) =
        Pack8(y, kRotation);
  }
  __syncthreads();
  kd::KvarnQuantizeTile<VBits, Order, KBits>(
      tile, kPairDim,
      rec + RecordOffset(a.f, group - 1) + pair * a.f.record_bytes, key);
}

// ---------------------------------------------------------------------------
// Prefill pack: one wave per (position, K or V), the four pairs in turn:
// the plane's FP16 rows copied, records dequantized in float, rotated back
// and rounded once to FP16 (Qwen's KvarnPackHeadsKernel numerics).
// ---------------------------------------------------------------------------
struct PackArgs {
  const __half* pk;
  const __half* pv;
  const std::uint8_t* rec;
  __half* wk;
  __half* wv;
  unsigned start;
  KvarnFormat f;
};

template<int VBits, KvarnValueOrder Order, int KBits>
__global__ __launch_bounds__(256) void kvarn_pack(PackArgs a) {
  constexpr KvarnRecordLayout R = ::gufo::hip::KvarnRecord(VBits, Order, KBits);
  const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32;
  const unsigned item = blockIdx.x * 8 + wave;
  const unsigned t = item / 2;
  const bool key = item % 2 == 0;
  if (t >= a.start)
    return;  // the whole wave
  const unsigned quantized_end =
      a.start >= 2 * kGroup ? a.start / kGroup * kGroup : kGroup;
  const __half* plane = key ? a.pk : a.pv;
  __half* ws = key ? a.wk : a.wv;
  for (unsigned pair = 0; pair < kKvarnPairs; ++pair) {
    __half* dst =
        ws + static_cast<std::size_t>(t) * kRow + pair * kPairDim + 8 * lane;
    if (t < kGroup || t >= quantized_end) {
      const unsigned row = KvarnFp16Row(t);
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(
          plane + static_cast<std::size_t>(row) * kRow + pair * kPairDim +
          8 * lane);
      continue;
    }
    const unsigned group = t / kGroup, u = t % kGroup;
    const std::uint8_t* record =
        a.rec + RecordOffset(a.f, group - 1) + pair * R.bytes;
    float y[8];
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned c = 8 * lane + j;
      y[j] = key ? kvarn::KeyValue(record, R, u, c, KBits)
                 : kvarn::ValueValue(record, R, u, c, VBits, Order);
    }
    kd::Fwht256(y, lane);
    *reinterpret_cast<uint4*>(dst) = Pack8(y, kRotation);
  }
}

// ---------------------------------------------------------------------------
// Prefill store: the chunk's rows the plane keeps. Positions below 128 (the
// sink) and the last kKvarnTailRingTokens positions map to distinct rows.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void kvarn_store(const __half* wk,
                                                   const __half* wv, __half* pk,
                                                   __half* pv, unsigned first,
                                                   unsigned end) {
  const unsigned t = first + blockIdx.x;
  const bool key = blockIdx.y == 0;
  if (t >= ::gufo::hip::kKvarnSinkTokens &&
      t + ::gufo::hip::kKvarnTailRingTokens < end)
    return;
  const unsigned row = KvarnFp16Row(t);
  const uint4* src =
      reinterpret_cast<const uint4*>((key ? wk : wv) + std::size_t{t} * kRow);
  uint4* dst =
      reinterpret_cast<uint4*>((key ? pk : pv) + std::size_t{row} * kRow);
  dst[threadIdx.x] = src[threadIdx.x];
}

// ---------------------------------------------------------------------------
// Decode / verification attention partials: one 128-thread block per (KV
// head, split, row). AttnDecode's split partition (row_chunk in fast.hip,
// position only), so a verification row runs the block a decode at its
// position runs. Tiles of at most 128 positions inside one region: the sink
// and the tail from the FP16 plane (q . k in the original frame), quantized
// groups from records in the pair's rotated frame. One online softmax for
// both; the rotated V sum is turned back at the end and its head half added.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1)
    v += __shfl_xor(v, m, 32);
  return v;
}
__device__ __forceinline__ float WaveMax(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1)
    v = fmaxf(v, __shfl_xor(v, m, 32));
  return v;
}

/// ia::tau_of (fast.hip).
__device__ __forceinline__ float TauOf(int pos, float floor_, float alpha) {
  const float x = static_cast<float>(pos + 1) / floor_;
  return 1.0F + alpha * logf(fmaxf(1.0F, x));
}
/// ia::row_chunk of a global visit (fast.hip): the split length at p.
__device__ __forceinline__ int RowChunk(int p) {
  int b = 2048;
  while (b < p + 1)
    b *= 2;
  const int c = min(max(b / 32, 128), 2048);
  return max(c, (b / 256 + 63) / 64 * 64);
}

/// Block-wide max or sum of three values (every thread gets the result).
__device__ __forceinline__ void BlockReduce3(float (&v)[kNr], bool max,
                                             float (*red)[kNr]) {
  const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
#pragma unroll
  for (unsigned h = 0; h < kNr; ++h) {
    const float r = max ? WaveMax(v[h]) : WaveSum(v[h]);
    if (lane == 0)
      red[wave][h] = r;
  }
  __syncthreads();
#pragma unroll
  for (unsigned h = 0; h < kNr; ++h) {
    float r = red[0][h];
#pragma unroll
    for (unsigned w = 1; w < 4; ++w)
      r = max ? fmaxf(r, red[w][h]) : r + red[w][h];
    v[h] = r;
  }
  __syncthreads();
}

template<int VBits, KvarnValueOrder Order, int KBits>
__global__ __launch_bounds__(128) void kvarn_attn_decode(AttnArgs a,
                                                         KvarnFormat f) {
  constexpr KvarnRecordLayout R = ::gufo::hip::KvarnRecord(VBits, Order, KBits);
  __shared__ float sQ[kNr][kHd];        // q as the FP16 kernels round it
  __shared__ float sQt[kNr][kPairDim];  // H [q; 0] / 16 or H [0; q] / 16
  __shared__ float sR[kNr][kRd];        // the bias query, FP16-rounded
  __shared__ float sA[kNr][kPairDim];   // q~ * kscale of the tile's group
  __shared__ float sP[kNr][kGroup];     // the tile's p (times vscale)
  __shared__ float sO[kNr][kPairDim];   // the rotated V sum, rotated back
  __shared__ float sRed[4][kNr];
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const int kvh = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int tk = static_cast<int>(blockIdx.z);
  const int p0 = a.pos[tk];
  const SlotEntry* slot = a.slot + static_cast<std::size_t>(tk) * 48;
  const auto* kc = static_cast<const __half*>(slot->k);
  const auto* vc = static_cast<const __half*>(slot->v);
  const auto* rec = static_cast<const std::uint8_t*>(slot->rec);
  const float* aq = a.q + static_cast<std::size_t>(tk) * a.ldp;
  const float* ar = a.r + static_cast<std::size_t>(tk) * a.ldp;
  const auto* bt = static_cast<const __half*>(a.bt);
  const int chunk = RowChunk(p0);
  const int lo = split * chunk;
  const int hi = min(lo + chunk, p0 + 1);
  const unsigned pair = static_cast<unsigned>(kvh) / 2;
  const unsigned half = static_cast<unsigned>(kvh) % 2;
  const float tau = TauOf(p0, a.tau_floor, a.tau_alpha);

  // Q and R of the KV head's 3 query heads, as attn_decode prepares them.
  if (wave < kNr) {
    const int h = kvh * 3 + static_cast<int>(wave);
    float4 x = reinterpret_cast<const float4*>(aq + h * kHd)[lane];
    const float4 s = reinterpret_cast<const float4*>(a.qscale + h * kHd)[lane];
    x.x *= s.x;
    x.y *= s.y;
    x.z *= s.z;
    x.w *= s.w;
    const float ss = WaveSum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
    const float sc = fminf(1.0F, a.qk_thr / (sqrtf(ss) + 1e-6F)) * tau *
                     0.08838834764831845F;
    sQ[wave][4 * lane + 0] = __half2float(__float2half_rn(x.x * sc));
    sQ[wave][4 * lane + 1] = __half2float(__float2half_rn(x.y * sc));
    sQ[wave][4 * lane + 2] = __half2float(__float2half_rn(x.z * sc));
    sQ[wave][4 * lane + 3] = __half2float(__float2half_rn(x.w * sc));
    float rv = 0.0F;
    if (lane < kRd)
      rv = ar[h * kRd + lane] * a.rclip[h * kRd + lane];
    const float rs = WaveSum(rv * rv);
    const float rf = fminf(1.0F, a.r_thr / (sqrtf(rs) + 1e-6F)) * tau;
    if (lane < kRd)
      sR[wave][lane] = __half2float(__float2half_rn(rv * rf));
  }
  __syncthreads();
  // q in the pair's rotated frame: the record is H [k_2p; k_2p+1] / 16.
  if (wave < kNr) {
    float y[8];
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned idx = 8 * lane + j;
      y[j] = idx / kHd == half ? sQ[wave][idx % kHd] : 0.0F;
    }
    kd::Fwht256(y, lane);
#pragma unroll
    for (unsigned j = 0; j < 8; ++j)
      sQt[wave][8 * lane + j] = y[j] * kRotation;
  }
  __syncthreads();

  float m[kNr], l[kNr], o[kNr], ot[kNr][2];
#pragma unroll
  for (unsigned h = 0; h < kNr; ++h) {
    m[h] = -INFINITY;
    l[h] = 0.0F;
    o[h] = 0.0F;
    ot[h][0] = ot[h][1] = 0.0F;
  }
  // Positions [128, quantized_end) are records (KvarnReadGroups(p0) groups).
  const int quantized_end =
      p0 >= static_cast<int>(2 * kGroup) ? p0 / kGroup * kGroup : kGroup;
  for (int t0 = lo; t0 < hi;) {
    bool quantized = false;
    int t1;
    if (t0 < static_cast<int>(kGroup)) {
      t1 = min(hi, static_cast<int>(kGroup));
    } else if (t0 < quantized_end) {
      quantized = true;
      t1 = min(min(hi, quantized_end),
               (t0 / static_cast<int>(kGroup) + 1) * static_cast<int>(kGroup));
    } else {
      t1 = min(hi, t0 + static_cast<int>(kGroup));
    }
    const int n = t1 - t0;
    const unsigned u0 = static_cast<unsigned>(t0) % kGroup;
    const std::uint8_t* record =
        quantized ? rec + RecordOffset(f, t0 / kGroup - 1) + pair * R.bytes
                  : nullptr;
    // A group's key scales folded into q: score = kcol (sum a_c code + b).
    float b[kNr] = {0.0F, 0.0F, 0.0F};
    if (quantized) {
#pragma unroll
      for (unsigned k = 0; k < 2; ++k) {
        const unsigned c = tid + k * kHd;
        const float ks = kvarn::Half(record + R.k_scale + 2 * c);
        const float kz = kvarn::Half(record + R.k_zero + 2 * c);
#pragma unroll
        for (unsigned h = 0; h < kNr; ++h) {
          sA[h][c] = sQt[h][c] * ks;
          b[h] = fmaf(sQt[h][c], kz, b[h]);
        }
      }
      BlockReduce3(b, false, sRed);  // also orders sA before its reads
    }
    const int t = t0 + static_cast<int>(tid);
    const bool valid = static_cast<int>(tid) < n;
    float s[kNr];
#pragma unroll
    for (unsigned h = 0; h < kNr; ++h)
      s[h] = -INFINITY;
    if (valid) {
      float acc[kNr] = {0.0F, 0.0F, 0.0F};
      if (quantized) {
        const unsigned u = u0 + tid;
        for (unsigned g8 = 0; g8 < kPairDim / 8; ++g8) {
          unsigned codes[8];
          kvarn::TokenMajorCodes8(record + R.k_codes, u, g8, KBits, codes);
#pragma unroll
          for (unsigned j = 0; j < 8; ++j)
#pragma unroll
            for (unsigned h = 0; h < kNr; ++h)
              acc[h] =
                  fmaf(sA[h][8 * g8 + j], static_cast<float>(codes[j]), acc[h]);
        }
        const float column = kvarn::Half(record + R.k_column + 2 * u);
#pragma unroll
        for (unsigned h = 0; h < kNr; ++h)
          s[h] = column * (acc[h] + b[h]);
      } else {
        const __half* kp =
            kc + static_cast<std::size_t>(KvarnFp16Row(t)) * kRow + kvh * kHd;
        for (unsigned d = 0; d < kHd; d += 8) {
          float y[8];
          Unpack8(*reinterpret_cast<const uint4*>(kp + d), y);
#pragma unroll
          for (unsigned j = 0; j < 8; ++j)
#pragma unroll
            for (unsigned h = 0; h < kNr; ++h)
              acc[h] = fmaf(sQ[h][d + j], y[j], acc[h]);
        }
#pragma unroll
        for (unsigned h = 0; h < kNr; ++h)
          s[h] = acc[h];
      }
      const int dist = p0 - t;
      if (dist < kWin) {
        const __half* bias = bt + static_cast<std::size_t>(dist) * kRd;
#pragma unroll
        for (unsigned i = 0; i < kRd; ++i) {
          const float bv = __half2float(bias[i]);
#pragma unroll
          for (unsigned h = 0; h < kNr; ++h)
            s[h] = fmaf(sR[h][i], bv, s[h]);
        }
      }
    }
    // Online softmax over the tile.
    float tile_max[kNr] = {s[0], s[1], s[2]};
    BlockReduce3(tile_max, true, sRed);
    float alpha[kNr], p[kNr];
#pragma unroll
    for (unsigned h = 0; h < kNr; ++h) {
      const float mn = fmaxf(m[h], tile_max[h]);
      alpha[h] = m[h] == -INFINITY ? 0.0F : __expf(m[h] - mn);
      p[h] = s[h] == -INFINITY ? 0.0F : __expf(s[h] - mn);
      m[h] = mn;
    }
    float sum[kNr] = {p[0], p[1], p[2]};
    BlockReduce3(sum, false, sRed);
#pragma unroll
    for (unsigned h = 0; h < kNr; ++h) {
      l[h] = l[h] * alpha[h] + sum[h];
      o[h] *= alpha[h];
      ot[h][0] *= alpha[h];
      ot[h][1] *= alpha[h];
    }
    if (quantized) {
      // V = (code vscale_t + vzero_t) vcol_c: fold the token scales into p.
      float z[kNr] = {0.0F, 0.0F, 0.0F};
      if (valid) {
        const unsigned u = u0 + tid;
        const float vs = kvarn::Half(record + R.v_scale + 2 * u);
        const float vz = kvarn::Half(record + R.v_zero + 2 * u);
#pragma unroll
        for (unsigned h = 0; h < kNr; ++h) {
          sP[h][tid] = p[h] * vs;
          z[h] = p[h] * vz;
        }
      } else {
#pragma unroll
        for (unsigned h = 0; h < kNr; ++h)
          sP[h][tid] = 0.0F;
      }
      BlockReduce3(z, false, sRed);  // also orders sP before its reads
#pragma unroll
      for (unsigned k = 0; k < 2; ++k) {
        const unsigned c = tid + k * kHd;
        float acc[kNr] = {0.0F, 0.0F, 0.0F};
        for (unsigned i = 0; i * 16 < static_cast<unsigned>(n); ++i) {
          unsigned codes[16];
          kvarn::ValueCodes16(record, R, c, u0 / 16 + i, VBits, Order, codes);
#pragma unroll
          for (unsigned j = 0; j < 16; ++j)
#pragma unroll
            for (unsigned h = 0; h < kNr; ++h)
              acc[h] =
                  fmaf(sP[h][16 * i + j], static_cast<float>(codes[j]), acc[h]);
        }
        const float column = kvarn::Half(record + R.v_column + 2 * c);
#pragma unroll
        for (unsigned h = 0; h < kNr; ++h)
          ot[h][k] = fmaf(column, acc[h] + z[h], ot[h][k]);
      }
    } else {
#pragma unroll
      for (unsigned h = 0; h < kNr; ++h)
        sP[h][tid] = valid ? p[h] : 0.0F;
      __syncthreads();
      for (int j = 0; j < n; ++j) {
        const float v = __half2float(
            vc[static_cast<std::size_t>(KvarnFp16Row(t0 + j)) * kRow +
               kvh * kHd + tid]);
#pragma unroll
        for (unsigned h = 0; h < kNr; ++h)
          o[h] = fmaf(sP[h][j], v, o[h]);
      }
    }
    __syncthreads();  // sA and sP are rewritten by the next tile
    t0 = t1;
  }
  // The rotated part back to the pair's frame (H / 16), the head's half.
#pragma unroll
  for (unsigned h = 0; h < kNr; ++h) {
    sO[h][tid] = ot[h][0];
    sO[h][tid + kHd] = ot[h][1];
  }
  __syncthreads();
  for (unsigned len = 1; len < kPairDim; len <<= 1) {
    const unsigned i = (tid / len) * 2 * len + tid % len;
#pragma unroll
    for (unsigned h = 0; h < kNr; ++h) {
      const float x = sO[h][i], y = sO[h][i + len];
      sO[h][i] = x + y;
      sO[h][i + len] = x - y;
    }
    __syncthreads();
  }
  const std::size_t base =
      (static_cast<std::size_t>(split) * kNkv + static_cast<std::size_t>(kvh)) *
      12;
  float* ws_o = a.ws_o + static_cast<std::size_t>(tk) * a.ws_tok * kHd;
  float* ws_m = a.ws_m + static_cast<std::size_t>(tk) * a.ws_tok;
  float* ws_l = a.ws_l + static_cast<std::size_t>(tk) * a.ws_tok;
#pragma unroll
  for (unsigned h = 0; h < kNr; ++h)
    ws_o[(base + h) * kHd + tid] =
        fmaf(kRotation, sO[h][half * kHd + tid], o[h]);
  if (tid < kNr) {
    ws_m[base + tid] = m[tid];
    ws_l[base + tid] = l[tid];
  }
}

}  // namespace

void KvarnFlushRows(hipStream_t s, const SlotEntry* slot, const int* pos,
                    int nb, const KvarnFormat& f, __half* staging) {
  if (nb <= 0 || nb > static_cast<int>(kKvarnMaxJobs))
    throw std::invalid_argument("inkling2 kvarn: flush rows out of range");
  FlushArgs a{};
  a.slot = slot;
  a.pos = pos;
  a.f = f;
  a.staging = staging;
  const dim3 grid(kKvarnPairs, 2, static_cast<unsigned>(nb));
  switch (f.value_bits) {
    case 2:
      kvarn_flush<2, KvarnValueOrder::kChannelMajor, 4><<<grid, 512, 0, s>>>(a);
      break;
    case 4:
      kvarn_flush<4, KvarnValueOrder::kChannelMajor, 4><<<grid, 512, 0, s>>>(a);
      break;
    default:
      kvarn_flush<6, KvarnValueOrder::kTokenMajor, 6><<<grid, 512, 0, s>>>(a);
      break;
  }
  Check("flush rows");
}

void KvarnQuantizeGroups(hipStream_t s, const void* k, const void* v, void* rec,
                         unsigned first_group, unsigned groups,
                         const KvarnFormat& f, __half* staging) {
  if (groups == 0)
    return;
  if (first_group == 0 || groups > kKvarnMaxJobs)
    throw std::invalid_argument("inkling2 kvarn: groups out of range");
  FlushArgs a{};
  a.k = static_cast<const __half*>(k);
  a.v = static_cast<const __half*>(v);
  a.rec = static_cast<std::uint8_t*>(rec);
  a.first_group = first_group;
  a.f = f;
  a.staging = staging;
  const dim3 grid(kKvarnPairs, 2, groups);
  switch (f.value_bits) {
    case 2:
      kvarn_flush<2, KvarnValueOrder::kChannelMajor, 4><<<grid, 512, 0, s>>>(a);
      break;
    case 4:
      kvarn_flush<4, KvarnValueOrder::kChannelMajor, 4><<<grid, 512, 0, s>>>(a);
      break;
    default:
      kvarn_flush<6, KvarnValueOrder::kTokenMajor, 6><<<grid, 512, 0, s>>>(a);
      break;
  }
  Check("quantize groups");
}

void KvarnPack(hipStream_t s, const void* plane_k, const void* plane_v,
               const void* rec, void* ws_k, void* ws_v, unsigned start,
               const KvarnFormat& f) {
  if (start == 0)
    return;
  PackArgs a{};
  a.pk = static_cast<const __half*>(plane_k);
  a.pv = static_cast<const __half*>(plane_v);
  a.rec = static_cast<const std::uint8_t*>(rec);
  a.wk = static_cast<__half*>(ws_k);
  a.wv = static_cast<__half*>(ws_v);
  a.start = start;
  a.f = f;
  const unsigned blocks = (2 * start + 7) / 8;
  switch (f.value_bits) {
    case 2:
      kvarn_pack<2, KvarnValueOrder::kChannelMajor, 4>
          <<<blocks, 256, 0, s>>>(a);
      break;
    case 4:
      kvarn_pack<4, KvarnValueOrder::kChannelMajor, 4>
          <<<blocks, 256, 0, s>>>(a);
      break;
    default:
      kvarn_pack<6, KvarnValueOrder::kTokenMajor, 6><<<blocks, 256, 0, s>>>(a);
      break;
  }
  Check("pack");
}

void KvarnStoreChunk(hipStream_t s, const void* ws_k, const void* ws_v,
                     void* plane_k, void* plane_v, unsigned first,
                     unsigned end) {
  if (end <= first)
    return;
  kvarn_store<<<dim3(end - first, 2), 128, 0, s>>>(
      static_cast<const __half*>(ws_k), static_cast<const __half*>(ws_v),
      static_cast<__half*>(plane_k), static_cast<__half*>(plane_v), first, end);
  Check("store chunk");
}

void KvarnAttnDecode(hipStream_t s, const AttnArgs& a, const KvarnFormat& f,
                     int nb) {
  const dim3 grid(kNkv, static_cast<unsigned>(a.nsplit),
                  static_cast<unsigned>(nb));
  switch (f.value_bits) {
    case 2:
      kvarn_attn_decode<2, KvarnValueOrder::kChannelMajor, 4>
          <<<grid, 128, 0, s>>>(a, f);
      break;
    case 4:
      kvarn_attn_decode<4, KvarnValueOrder::kChannelMajor, 4>
          <<<grid, 128, 0, s>>>(a, f);
      break;
    default:
      kvarn_attn_decode<6, KvarnValueOrder::kTokenMajor, 6>
          <<<grid, 128, 0, s>>>(a, f);
      break;
  }
  Check("attn decode");
  AttnReduce(s, a, nb);
}

}  // namespace gufo::models::inkling2::fast
