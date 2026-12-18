// Chunked prefill of the gated delta recurrence (LaunchGdnChunks).
//
// A pass is Gated DeltaNet over its delta sub-steps p = t * steps + s (key
// k_{t,s}, value v_{t,s}, beta_{t,s}, log-decay g_p = log decay_t at s == 0
// and 0 after; token t's output after sub-step t * steps + steps - 1). One
// workgroup owns one value head's kDeltaChunkValues state rows in F32
// registers and walks the pass in chunks of C = kDeltaChunk sub-steps. With
// G_r the chunk's inclusive cumulative log-decay and S0 the state before it:
//   A[r][m] = beta_r exp(G_r - G_m) k_r.k_m  (m < r),
//   (I + A) W = beta (V - exp(G) K S0^T),
//   o_r = exp(G_r) S0 q_r + sum_{m<=r} exp(G_r - G_m) (q_r.k_m) w_m,
//   S_r = exp(G_r) S0 + sum_{m<=r} exp(G_r - G_m) w_m k_m^T,
// the end state at r = C - 1 and a checkpoint at its own r. The derivation
// and the error bound are checked on the host by delta_chunk_math_test.
//
// Precision: the matrix products run as F16 WMMA with F32 accumulation; the
// F16 operands are the keys and queries (L2-normalized), an F16 copy of S0,
// the masked q.k products and the pseudo-values W (each decay folded in by
// an F32 multiply first). A, the triangular solve, the cumulative
// log-decays and the state itself stay F32, and every exponential is of a
// non-positive difference, so strong decay only underflows towards zero.
//
// Work per chunk and workgroup (four waves): K K^T and Q K^T on the 10
// lower 16x16 blocks, K S0^T and Q S0^T for the wave's 16 sub-steps, a
// blocked forward substitution (each wave solves its diagonal block, the
// later waves subtract it), P W for the outputs and W^T K for the state.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "src/kernels/rocm/gemm/tiled.hpp"
#include "src/kernels/rocm/recurrent/delta_chunks.hpp"
#include "src/kernels/rocm/recurrent/gates.hpp"
#include "src/kernels/rocm/recurrent/shape.hpp"
#include "src/kernels/rocm/recurrent/state.hpp"

namespace gufo::hip::recurrent {
namespace {
using gemm::Fragment;
using gemm::HalfFragment;

constexpr unsigned kC = kDeltaChunk;
constexpr unsigned kD = kDeltaHeadTile;
constexpr unsigned kV = kDeltaChunkValues;
constexpr unsigned kWaves = kC / 16;  // one 16-sub-step block per wave
constexpr unsigned kChunkThreads = kWaves * 32;
constexpr unsigned kBlocks = kC / 16;
constexpr unsigned kTriBlocks = kBlocks * (kBlocks + 1) / 2;
// Eight halves of row padding move consecutive rows to other LDS banks.
constexpr unsigned kKeyPitch = kD + 8;
constexpr unsigned kStepPitch = kC + 8;
static_assert(kV == 32, "the solve maps one value row to one lane");
static_assert(kD % 16 == 0 && kC % 16 == 0 && kV % 16 == 0);
// Four state tiles per wave cover the kV x kD state rows.
static_assert(kWaves * 4 == (kV / 16) * (kD / 16));

__host__ __device__ constexpr unsigned Tri(unsigned b, unsigned c) {
  return b * (b + 1) / 2 + c;
}

// Each region holds one array per phase of a chunk: the keys (K, then K^T
// in place), S0 (then the solve's W), A (then W^T and its decayed form), P
// (then a checkpoint's weights). Queries stay in their wave's registers.
struct ChunkLds {
  union {
    alignas(16) _Float16 k[kC][kKeyPitch];
    alignas(16) _Float16 kt[kD][kStepPitch];  // K^T
  } keys;
  union {
    alignas(16) _Float16 s0[kV][kKeyPitch];
    alignas(16) float w[kC][kV];
  } state;
  union {
    alignas(16) float a[kTriBlocks][16][16];
    struct {
      alignas(16) _Float16 wt[kV][kStepPitch];  // W^T
      alignas(16) _Float16 wd[kV][kStepPitch];  // (exp(G_last - G) W)^T
    } solved;
  } tri;
  union {
    alignas(16) _Float16 p[kTriBlocks][16][16];
    alignas(16) _Float16 wc[kV][kStepPitch];  // a checkpoint's weights
  } r4;
  float beta[kC], gamma[kC];
};
// Three workgroups share a WGP's 128 KB: a head with two value tiles (48
// workgroups at 24 heads) then runs in one round of the 60 slots, not two
// of 40 (KNOWHOW, chunked GDN 2026-12-19).
static_assert(3 * sizeof(ChunkLds) <= 128 * 1024);

__device__ __forceinline__ HalfFragment Frag(const _Float16* p) {
  union {
    HalfFragment f;
    uint4 u[2];
  } x;
  x.u[0] = reinterpret_cast<const uint4*>(p)[0];
  x.u[1] = reinterpret_cast<const uint4*>(p)[1];
  return x.f;
}
__device__ __forceinline__ Fragment Mma(HalfFragment a, HalfFragment b,
                                        Fragment c) {
  return gemm::Accumulate<false>(a, b, c);
}
/// An F16 operand; out-of-range values saturate as an FP16 state does.
__device__ __forceinline__ _Float16 Operand(float x) {
  return static_cast<_Float16>(::gufo::hip::detail::SaturateRecurrentHalf(x));
}
template<typename StateT>
__device__ __forceinline__ float LoadState(const StateT* p) {
  if constexpr (std::is_same_v<StateT, float>)
    return *p;
  else
    return __half2float(*p);
}
template<typename StateT>
__device__ __forceinline__ void StoreState(StateT* p, float x) {
  if constexpr (std::is_same_v<StateT, float>)
    *p = x;
  else
    *p = __float2half_rn(::gufo::hip::detail::SaturateRecurrentHalf(x));
}

struct ChunkArgs {
  const float *conv_out, *qn, *kn, *alpha_beta, *a, *dt;
  void* state;
  float* raw;
  void* checkpoint;
  std::uint32_t n_tokens, k_heads, v_heads, values, steps;
  std::uint32_t checkpoint_tokens;
};

/// grid (v_heads, values / kV), kChunkThreads threads. Wave w owns
/// sub-step block w of every chunk (its K S0^T, Q S0^T, rows of the solve
/// and outputs) and the state tiles of value block w % 2, key blocks
/// 4 (w / 2) .. 4 (w / 2) + 3.
template<typename StateT>
__launch_bounds__(kChunkThreads) __global__
    void GdnChunkKernel(ChunkArgs args) {
  __shared__ ChunkLds lds;
  const unsigned h = blockIdx.x, j0 = blockIdx.y * kV;
  const unsigned tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const unsigned sub = lane & 15, half = lane >> 4;
  const unsigned steps = args.steps, k_heads = args.k_heads;
  const unsigned v_heads = args.v_heads, values = args.values;
  const unsigned kh = h % k_heads;
  const std::size_t total = std::size_t{args.n_tokens} * steps;
  const std::size_t channels = std::size_t{1 + steps} * k_heads * kD +
                               std::size_t{steps} * v_heads * values;
  const std::size_t v_base = std::size_t{1 + steps} * k_heads * kD +
                             std::size_t{h} * steps * values + j0;
  const float a_h = args.a[h], dt_h = args.dt[h];
  const float q_scale = rsqrtf(static_cast<float>(kD));
  const bool has_checkpoint = args.checkpoint != nullptr &&
                              args.checkpoint_tokens != 0 &&
                              args.checkpoint_tokens <= args.n_tokens;
  const std::size_t checkpoint_end =
      has_checkpoint ? std::size_t{args.checkpoint_tokens} * steps - 1 : 0;

  // The state tiles in registers: element i of tile u is value row
  // 16 jt + 2 i + half, key 16 (it0 + u) + sub.
  const unsigned jt = wave & 1, it0 = 4 * (wave >> 1);
  // The lane's first state element in `base`; element i of tile u is
  // 2 kD i + 16 u past it. The empty asm makes every use compute its own
  // pointer, so the compiler does not hold 32 load addresses in registers
  // across the chunk loop for the stores after it (it spilled them).
  const std::size_t lane_offset =
      (std::size_t{h} * values + j0 + 16 * jt + half) * kD + 16 * it0 + sub;
  const auto lane_state = [&](void* base) {
    StateT* p = static_cast<StateT*>(base) + lane_offset;
    asm volatile("" : "+v"(p));
    return p;
  };
  const auto element = [](unsigned u, unsigned i) {
    return 2 * kD * i + 16 * u;
  };
  Fragment S[4];
  {
    const StateT* const state = lane_state(args.state);
#pragma unroll
    for (unsigned u = 0; u < 4; ++u)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        S[u][i] = LoadState(state + element(u, i));
  }
  const auto publish_s0 = [&] {
#pragma unroll
    for (unsigned u = 0; u < 4; ++u)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        lds.state.s0[16 * jt + 2 * i + half][16 * (it0 + u) + sub] =
            Operand(S[u][i]);
  };
  // The state after chunk sub-step `last` with the weights in `weights`
  // (exp(G_last - G_m) w_m for m <= last, zero after) into `out`.
  const auto advance = [&](Fragment(&out)[4],
                           const _Float16 (*weights)[kStepPitch], float decay) {
#pragma unroll
    for (unsigned u = 0; u < 4; ++u) {
      Fragment acc;
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        acc[i] = decay * S[u][i];
#pragma unroll
      for (unsigned kc = 0; kc < kC / 16; ++kc)
        acc = Mma(Frag(weights[16 * jt + sub] + 16 * kc),
                  Frag(lds.keys.kt[16 * (it0 + u) + sub] + 16 * kc), acc);
      out[u] = acc;
    }
  };
  publish_s0();

  for (std::size_t base = 0; base < total; base += kC) {
    // The chunk's keys (F16) and gates; past the pass every operand is
    // zero, which leaves the state and earlier rows unchanged.
    // Rows by wave, four keys a lane: the LDS offsets are constants.
    static_assert(kD == 4 * 32);
    for (unsigned r = wave; r < kC; r += kWaves) {
      const unsigned c = 4 * lane;
      const std::size_t p = base + r;
      float4 kv{};
      if (p < total) {
        const std::size_t t = p / steps, s = p % steps;
        kv = *reinterpret_cast<const float4*>(
            args.kn + ((t * k_heads + kh) * steps + s) * kD + c);
      }
      lds.keys.k[r][c] = static_cast<_Float16>(kv.x);
      lds.keys.k[r][c + 1] = static_cast<_Float16>(kv.y);
      lds.keys.k[r][c + 2] = static_cast<_Float16>(kv.z);
      lds.keys.k[r][c + 3] = static_cast<_Float16>(kv.w);
    }
    if (tid < kC) {
      const std::size_t p = base + tid;
      float b = 0, g = 0;
      if (p < total) {
        const std::size_t t = p / steps, s = p % steps;
        const float* row = args.alpha_beta + t * (1 + steps) * v_heads;
        b = Beta(row[v_heads + h * steps + s]);
        if (s == 0)
          g = LogDecay(row[h], a_h, dt_h);
      }
      lds.beta[tid] = b;
      lds.gamma[tid] = g;
    }
    __syncthreads();
    // Inclusive cumulative log-decay over the chunk (wave 0, two per lane).
    if (wave == 0) {
      const float g0 = lds.gamma[2 * lane], g1 = lds.gamma[2 * lane + 1];
      float scan = g0 + g1;
#pragma unroll
      for (unsigned offset = 1; offset < 32; offset <<= 1) {
        const float other = __shfl_up(scan, offset, 32);
        if (lane >= offset)
          scan += other;
      }
      const float before = scan - (g0 + g1);
      lds.gamma[2 * lane] = before + g0;
      lds.gamma[2 * lane + 1] = before + g0 + g1;
    }
    __syncthreads();

    // P = exp(G_r - G_m) q_r.k_m (F16, m <= r) on the blocks of the wave's
    // query rows, with K S0^T and Q S0^T for its sub-step block; the query
    // row is read from global one K16 step at a time.
    const std::size_t qp = base + 16 * wave + sub;
    const float* const qrow =
        qp < total ? args.qn + ((qp / steps) * k_heads + kh) * kD : nullptr;
    Fragment pacc[kBlocks]{}, ks[2]{}, qs[2]{};
#pragma unroll
    for (unsigned kk = 0; kk < kD / 16; ++kk) {
      HalfFragment qf;
#pragma unroll
      for (unsigned i = 0; i < 16; i += 4) {
        float4 v{};
        if (qrow)
          v = *reinterpret_cast<const float4*>(qrow + 16 * kk + i);
        qf[i] = static_cast<_Float16>(v.x);
        qf[i + 1] = static_cast<_Float16>(v.y);
        qf[i + 2] = static_cast<_Float16>(v.z);
        qf[i + 3] = static_cast<_Float16>(v.w);
      }
      const HalfFragment kf = Frag(lds.keys.k[16 * wave + sub] + 16 * kk);
#pragma unroll
      for (unsigned n0 = 0; n0 < 2; ++n0) {
        const HalfFragment sf = Frag(lds.state.s0[16 * n0 + sub] + 16 * kk);
        ks[n0] = Mma(kf, sf, ks[n0]);
        qs[n0] = Mma(qf, sf, qs[n0]);
      }
#pragma unroll
      for (unsigned c = 0; c < kBlocks; ++c)
        if (c <= wave)
          pacc[c] = Mma(qf, Frag(lds.keys.k[16 * c + sub] + 16 * kk), pacc[c]);
    }
#pragma unroll
    for (unsigned c = 0; c < kBlocks; ++c) {
      if (c > wave)
        continue;
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned r = 16 * wave + 2 * i + half, m = 16 * c + sub;
        const float ratio = m <= r ? __expf(lds.gamma[r] - lds.gamma[m]) : 0.0F;
        lds.r4.p[Tri(wave, c)][2 * i + half][sub] = Operand(ratio * pacc[c][i]);
      }
    }
    // A (F32, strictly lower) on the lower 16x16 blocks: wave w takes
    // 4 - w of them beside its w + 1 blocks of P, five per wave.
    const unsigned a_first = kBlocks * wave - wave * (wave - 1) / 2;
    for (unsigned tri = a_first; tri < a_first + kBlocks - wave; ++tri) {
      unsigned b = 0;
      while (Tri(b + 1, 0) <= tri)
        ++b;
      const unsigned c = tri - Tri(b, 0);
      Fragment acc{};
#pragma unroll
      for (unsigned kk = 0; kk < kD / 16; ++kk)
        acc = Mma(Frag(lds.keys.k[16 * b + sub] + 16 * kk),
                  Frag(lds.keys.k[16 * c + sub] + 16 * kk), acc);
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned r = 16 * b + 2 * i + half, m = 16 * c + sub;
        lds.tri.a[tri][2 * i + half][sub] =
            m < r ? lds.beta[r] * __expf(lds.gamma[r] - lds.gamma[m]) * acc[i]
                  : 0.0F;
      }
    }
    // K^T in place, through registers, two sub-steps of a key per word
    // (the barrier between the reads and the writes also orders every read
    // of K and S0 above before K^T and W overwrite them).
    {
      // Key i = wave + kWaves n, sub-steps 2 lane and 2 lane + 1, so every
      // LDS offset past the lane's base is a constant.
      static_assert(kC == 2 * 32);
      constexpr unsigned kPer = kD / kWaves;
      const unsigned m = 2 * lane;
      std::uint32_t moved[kPer];
#pragma unroll
      for (unsigned n = 0; n < kPer; ++n) {
        const unsigned i = wave + kWaves * n;
        moved[n] = __builtin_bit_cast(std::uint16_t, lds.keys.k[m][i]) |
                   std::uint32_t{
                       __builtin_bit_cast(std::uint16_t, lds.keys.k[m + 1][i])}
                       << 16;
      }
      __syncthreads();
#pragma unroll
      for (unsigned n = 0; n < kPer; ++n) {
        const unsigned i = wave + kWaves * n;
        *reinterpret_cast<std::uint32_t*>(&lds.keys.kt[i][m]) = moved[n];
      }
    }
    // The right-hand side beta (v - exp(G) K S0^T) and the outputs' state
    // term exp(G) Q S0^T, in the wave's registers.
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const unsigned r = 16 * wave + 2 * i + half;
      const std::size_t p = base + r;
      const float decay = __expf(lds.gamma[r]);
      const float b = lds.beta[r];
#pragma unroll
      for (unsigned n0 = 0; n0 < 2; ++n0) {
        float v = 0;
        if (p < total) {
          const std::size_t t = p / steps, s = p % steps;
          v = args.conv_out[t * channels + v_base + s * values + 16 * n0 + sub];
        }
        ks[n0][i] = b * (v - decay * ks[n0][i]);
        qs[n0][i] *= decay;
      }
    }
#pragma unroll
    for (unsigned n0 = 0; n0 < 2; ++n0)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        lds.state.w[16 * wave + 2 * i + half][16 * n0 + sub] = ks[n0][i];
    __syncthreads();
    // (I + A) W = rhs by 16-row blocks, one value row per lane: wave c
    // solves its diagonal block, then every later wave subtracts it from
    // its own rows. A wave's own rows are only touched by that wave.
    auto& w = lds.state.w;
    for (unsigned c = 0; c < kBlocks; ++c) {
      if (wave == c) {
        const auto& diag = lds.tri.a[Tri(c, c)];
        float x[16];
#pragma unroll
        for (unsigned ii = 0; ii < 16; ++ii)
          x[ii] = w[16 * c + ii][lane];
#pragma unroll
        for (unsigned ii = 1; ii < 16; ++ii)
#pragma unroll
          for (unsigned mm = 0; mm < ii; ++mm)
            x[ii] -= diag[ii][mm] * x[mm];
#pragma unroll
        for (unsigned ii = 0; ii < 16; ++ii)
          w[16 * c + ii][lane] = x[ii];
      }
      __syncthreads();
      if (wave > c) {
        const auto& block = lds.tri.a[Tri(wave, c)];
        float solved[16];
#pragma unroll
        for (unsigned mm = 0; mm < 16; ++mm)
          solved[mm] = w[16 * c + mm][lane];
#pragma unroll
        for (unsigned ii = 0; ii < 16; ++ii) {
          float x = w[16 * wave + ii][lane];
#pragma unroll
          for (unsigned mm = 0; mm < 16; ++mm)
            x -= block[ii][mm] * solved[mm];
          w[16 * wave + ii][lane] = x;
        }
      }
    }
    // W^T and the end state's decayed W^T as F16 operands.
    const float g_last = lds.gamma[kC - 1];
    for (unsigned m = wave; m < kC; m += kWaves) {
      const unsigned j = lane;
      const float x = w[m][j];
      lds.tri.solved.wt[j][m] = Operand(x);
      lds.tri.solved.wd[j][m] = Operand(__expf(g_last - lds.gamma[m]) * x);
    }
    __syncthreads();
    // Outputs o = exp(G) Q S0^T + P W at the token ends.
#pragma unroll
    for (unsigned n0 = 0; n0 < 2; ++n0) {
      Fragment o = qs[n0];
      for (unsigned c = 0; c <= wave; ++c)
        o = Mma(Frag(lds.r4.p[Tri(wave, c)][sub]),
                Frag(lds.tri.solved.wt[16 * n0 + sub] + 16 * c), o);
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const std::size_t p = base + 16 * wave + 2 * i + half;
        if (p < total && p % steps == steps - 1)
          args.raw[(p / steps) * v_heads * values + std::size_t{h} * values +
                   j0 + 16 * n0 + sub] = o[i] * q_scale;
      }
    }
    // A checkpoint inside this chunk: the state at its last sub-step.
    if (has_checkpoint && checkpoint_end >= base &&
        checkpoint_end < base + kC) {
      const unsigned last = static_cast<unsigned>(checkpoint_end - base);
      const float g_point = lds.gamma[last];
      __syncthreads();  // every wave has read P
      for (unsigned m = wave; m < kC; m += kWaves) {
        const unsigned j = lane;
        lds.r4.wc[j][m] =
            m <= last ? Operand(__expf(g_point - lds.gamma[m]) * w[m][j])
                      : static_cast<_Float16>(0.0F);
      }
      __syncthreads();
      Fragment point[4];
      advance(point, lds.r4.wc, __expf(g_point));
      StateT* const out = lane_state(args.checkpoint);
#pragma unroll
      for (unsigned u = 0; u < 4; ++u)
#pragma unroll
        for (unsigned i = 0; i < 8; ++i)
          StoreState(out + element(u, i), point[u][i]);
    }
    advance(S, lds.tri.solved.wd, __expf(g_last));
    __syncthreads();  // K^T and W are read; the next chunk reloads them
    publish_s0();
  }
  StateT* const out = lane_state(args.state);
#pragma unroll
  for (unsigned u = 0; u < 4; ++u)
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
      StoreState(out + element(u, i), S[u][i]);
}

}  // namespace

bool LaunchGdnChunks(const float* conv_out, const float* qn, const float* kn,
                     const float* alpha_beta, const float* a, const float* dt,
                     void* state, GdnStateFormat format, float* raw,
                     std::uint32_t n_tokens, std::uint32_t k_heads,
                     std::uint32_t v_heads, const GdnHeads& heads,
                     GdnCheckpoint checkpoint, hipStream_t stream) {
  if (!ChunkedDeltaShape(heads.keys, heads.values) || heads.steps == 0 ||
      k_heads == 0 || v_heads == 0)
    return false;
  if (n_tokens == 0)
    return true;
  const ChunkArgs args{
      conv_out, qn,      kn,           alpha_beta,       a,
      dt,       state,   raw,          checkpoint.state, n_tokens,
      k_heads,  v_heads, heads.values, heads.steps,      checkpoint.tokens};
  const dim3 grid(v_heads, heads.values / kV);
  if (format == GdnStateFormat::kFp16)
    GdnChunkKernel<__half><<<grid, kChunkThreads, 0, stream>>>(args);
  else
    GdnChunkKernel<float><<<grid, kChunkThreads, 0, stream>>>(args);
  return true;
}

const void* GdnChunksCodeObject() noexcept {
  return reinterpret_cast<const void*>(GdnChunkKernel<float>);
}

}  // namespace gufo::hip::recurrent
