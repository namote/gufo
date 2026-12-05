// Recurrent layers: Gated DeltaNet prep, recurrence, epilogue and
// rollback, the SSM four-tap convolution, the PLE gate/convolution/inject,
// and the rolling history and snapshot copies they share.
// HIP kernels follow the layouts and operator formulas in reference.cpp.

#include <cassert>

#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace {

__global__ void PleGateKernel(const float* key_n, const float* query_n,
                              const float* value, float* gated,
                              std::uint32_t hidden, std::uint32_t streams) {
  __shared__ float shared[32];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  const std::size_t base = (static_cast<std::size_t>(t) * streams + s) * hidden;
  float dot = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    dot += key_n[base + i] * query_n[base + i];
  }
  dot = BlockSum(dot, shared);
  const float sc = dot * rsqrtf(static_cast<float>(hidden));
  const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
  const float sign = sc < 0.0f ? -1.0f : (sc > 0.0f ? 1.0f : 0.0f);
  const float gate = SigmoidF(sign * mag);
  const float* v = value + static_cast<std::size_t>(t) * hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    gated[base + i] = v[i] * gate;
  }
}

__global__ void PleConvKernel(const float* in, const float* w,
                              const float* history, float* out,
                              std::uint32_t n_tokens, std::uint32_t channels,
                              std::uint32_t kernel, std::uint32_t dilation,
                              std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tokens) * channels) {
    return;
  }
  const std::uint32_t t = idx / channels;
  const std::uint32_t c = idx % channels;
  float acc = 0.0f;
  for (std::uint32_t k = 0; k < kernel; ++k) {
    const std::int32_t src_t =
        static_cast<std::int32_t>(t) -
        static_cast<std::int32_t>((kernel - 1 - k) * dilation);
    const float v =
        src_t >= 0
            ? in[static_cast<std::size_t>(src_t) * channels + c]
            : history[static_cast<std::size_t>(hist + src_t) * channels + c];
    acc += w[static_cast<std::size_t>(c) * kernel + k] * v;
  }
  out[idx] = SiluF(acc);
}

/// New history row j is row (n_tokens + j) of [history ; in].
__global__ void HistoryShiftKernel(const float* in, std::uint32_t in_stride,
                                   const float* history, float* scratch,
                                   std::uint32_t n_tokens,
                                   std::uint32_t channels, std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(hist) * channels) {
    return;
  }
  const std::uint32_t j = idx / channels;
  const std::uint32_t c = idx % channels;
  const std::uint32_t src = n_tokens + j;
  scratch[idx] = src < hist
                     ? history[static_cast<std::size_t>(src) * channels + c]
                     : in[static_cast<std::size_t>(src - hist) * in_stride + c];
}

__global__ void PleInjectKernel(float* res, const float* gated,
                                const float* conv, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    res[i] += gated[i] + conv[i];
  }
}

/// L2-normalizes the convolved q and k of one (token, key head) into the
/// packed [t][kh][d] buffers the recurrence streams from, so the serial loop
/// carries no block-wide reductions. One wave per (token, head) row.
constexpr unsigned kGdnDim = 128;

/// GdnPrepKernel's normalization of one (token, key head) row for one lane
/// of a wave32: qv/kv hold elements r * 32 + lane on entry and the scaled
/// values on return. Every step is pinned to the sequence the original
/// kernel compiled to under fast-math (product, then FMA chain, butterfly
/// sum whose last step adds eps to the partner first, rsqrt, product).
/// Normalizing inside GdnKernel instead did not keep these bits: chunked
/// decode calls and prefill checkpoints then differed in the last ulp.
__device__ __forceinline__ void GdnPrepRow(float (&qv)[kGdnDim / 32],
                                           float (&kv)[kGdnDim / 32],
                                           float eps) {
  float qs = Materialize(qv[0] * qv[0]);
  float ks = Materialize(kv[0] * kv[0]);
#pragma unroll
  for (std::uint32_t r = 1; r < kGdnDim / 32; ++r) {
    qs = Materialize(__builtin_fmaf(qv[r], qv[r], qs));
    ks = Materialize(__builtin_fmaf(kv[r], kv[r], ks));
  }
#pragma unroll
  for (int offset = 16; offset > 1; offset >>= 1) {
    qs = Materialize(qs + XorLane(qs, offset));
    ks = Materialize(ks + XorLane(ks, offset));
  }
  qs = Materialize(Materialize(eps + XorLane(qs, 1)) + qs);
  ks = Materialize(Materialize(eps + XorLane(ks, 1)) + ks);
  qs = Materialize(rsqrtf(qs));
  ks = Materialize(rsqrtf(ks));
#pragma unroll
  for (std::uint32_t r = 0; r < kGdnDim / 32; ++r) {
    qv[r] = Materialize(qv[r] * qs);
    kv[r] = Materialize(kv[r] * ks);
  }
}

template<bool kBatch>
__global__ void GdnPrepKernel(const float* conv_out, float* qn, float* kn,
                              std::uint32_t n_rows, std::uint32_t k_heads,
                              std::uint32_t channels, float eps,
                              const GdnBatchItem* batch, std::uint32_t active) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    conv_out = item.conv_scratch;
    qn = item.qn;
    kn = item.kn;
    n_rows = item.n_tokens * k_heads;
  }
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= n_rows) {
    return;
  }
  const std::uint32_t t = row / k_heads;
  const std::uint32_t kh = row % k_heads;
  const float* conv = conv_out + static_cast<std::size_t>(t) * channels;
  const std::uint32_t per_lane = d / warpSize;
  float qv[d / 32];
  float kv[d / 32];
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    qv[r] = conv[kh * d + i];
    kv[r] = conv[k_heads * d + kh * d + i];
  }
  GdnPrepRow(qv, kv, eps);
  float* q_out = qn + static_cast<std::size_t>(row) * d;
  float* k_out = kn + static_cast<std::size_t>(row) * d;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    q_out[i] = qv[r];
    k_out[i] = kv[r];
  }
}

template<int kMask>
__device__ __forceinline__ float GdnXorAddDpp(float x) {
  const int y = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x),
                                            0x160 | kMask, 0xF, 0xF, false);
  return x + __builtin_bit_cast(float, y);
}

__device__ __forceinline__ void GdnRowReduce(float& u, float& p) {
  u = GdnXorAddDpp<1>(u);
  p = GdnXorAddDpp<1>(p);
  u = GdnXorAddDpp<2>(u);
  p = GdnXorAddDpp<2>(p);
}

// GDN state element access (GdnStateFormat). FP32 is the stored value;
// FP16 widens on load and rounds to nearest on store, saturated to the
// finite FP16 range so an outlier cannot become infinity. NaN stays NaN.
__device__ __forceinline__ float GdnSaturateHalf(float x) {
  constexpr float kMax = 65504.0F;
  return __builtin_isnan(x) ? x : fminf(fmaxf(x, -kMax), kMax);
}
__device__ __forceinline__ __half2 GdnStateHalf2(float a, float b) {
  return __floats2half2_rn(GdnSaturateHalf(a), GdnSaturateHalf(b));
}
__device__ __forceinline__ float4 GdnLoadState4(const float* row,
                                                std::size_t vector_index) {
  return reinterpret_cast<const float4*>(row)[vector_index];
}
__device__ __forceinline__ float4 GdnLoadState4(const __half* row,
                                                std::size_t vector_index) {
  const auto pair = reinterpret_cast<const uint2*>(row)[vector_index];
  const float2 lo = __half22float2(__builtin_bit_cast(__half2, pair.x));
  const float2 hi = __half22float2(__builtin_bit_cast(__half2, pair.y));
  return {lo.x, lo.y, hi.x, hi.y};
}
__device__ __forceinline__ void GdnStoreState4(float* row,
                                               std::size_t vector_index,
                                               float4 value) {
  reinterpret_cast<float4*>(row)[vector_index] = value;
}
__device__ __forceinline__ void GdnStoreState4(__half* row,
                                               std::size_t vector_index,
                                               float4 value) {
  reinterpret_cast<uint2*>(row)[vector_index] = {
      __builtin_bit_cast(unsigned int, GdnStateHalf2(value.x, value.y)),
      __builtin_bit_cast(unsigned int, GdnStateHalf2(value.z, value.w))};
}
__device__ __forceinline__ float GdnLoadState(const float* state,
                                              std::size_t i) {
  return state[i];
}
__device__ __forceinline__ float GdnLoadState(const __half* state,
                                              std::size_t i) {
  return __half2float(state[i]);
}
__device__ __forceinline__ void GdnStoreState(float* state, std::size_t i,
                                              float value) {
  state[i] = value;
}
__device__ __forceinline__ void GdnStoreState(__half* state, std::size_t i,
                                              float value) {
  state[i] = __float2half_rn(GdnSaturateHalf(value));
}

/// Window geometry of the prefill kernels (GdnPrefillKernel): four tokens
/// staged per LDS slot, three windows of loads in flight.
constexpr int kGdnWindow = 4;
constexpr int kGdnWindowsAhead = 3;
constexpr int kGdnRows = 2;         // state rows per lane
constexpr int kGdnConvHistory = 3;  // four-tap convolution

/// SsmConv4Kernel<..., stable=true>'s arithmetic for one channel and token:
/// w0..w2 are tokens t-3..t-1 and v is token t.
__device__ __forceinline__ float GdnStableConv4(float4 taps, float w0, float w1,
                                                float w2, float v) {
  float acc = Materialize(Materialize(taps.x) * Materialize(w0));
  acc = Materialize(__builtin_fmaf(Materialize(taps.y), Materialize(w1), acc));
  acc = Materialize(__builtin_fmaf(Materialize(taps.z), Materialize(w2), acc));
  acc = Materialize(__builtin_fmaf(Materialize(taps.w), Materialize(v), acc));
  return SiluF(acc);
}

/// grid (value heads, row groups): each block owns kGdnRowsPerBlock state
/// rows of one head, kGdnLanes threads per row, each lane a contiguous
/// slice of the key dimension. Rows of the delta rule are independent, so
/// splitting a head over blocks only re-reads its q/k. The token loop is
/// serial; every reduction stays inside a lane group, so the loop runs
/// barrier-free. The raw attention rows go out unnormalized;
/// GdnEpilogueKernel finishes them.
constexpr unsigned kGdnLanes = 4;
constexpr unsigned kGdnRowsPerBlock = 32;

/// Record t of an n-token deferred speculative batch (GdnRollbackRowFloats).
__device__ __forceinline__ float* GdnRecord(const RollbackRows& rows,
                                            std::uint32_t t, std::uint32_t n,
                                            std::uint32_t k_heads,
                                            std::uint32_t v_heads) {
  return t + 1 == n && t != 0
             ? rows.rows[0] + GdnRollbackRecordFloats(k_heads, v_heads, kGdnDim)
             : rows.rows[t];
}

// The original vector kernel rounds error*key and then beta*correction for
// the last element of each lane, fusing the state decay into that result.
// HIP's FP intrinsics alone still permit reassociation of this three-product
// expression under fast-math. Keep its actual instruction sequence explicit.
__device__ __forceinline__ float GdnLastUpdate(float state, float decay,
                                               float error, float key,
                                               float beta) {
  float value;
  asm volatile(
      "v_mul_f32 %0, %1, %2\n\t"
      "v_mul_f32 %0, %0, %3\n\t"
      "v_fma_f32 %0, %4, %5, %0"
      : "=&v"(value)
      : "v"(error), "v"(key), "v"(beta), "v"(state), "v"(decay));
  return value;
}

/// An FP16 state's rounding on store (GdnStoreState), as the float the next
/// load would return.
__device__ __forceinline__ float GdnHalfRound(float x) {
  return __half2float(__float2half_rn(GdnSaturateHalf(x)));
}

/// One update row (GdnRollbackRecordFloats layout) applied to state element
/// k of row j of head h: RestoreGdnStateElement's arithmetic, which is the
/// recurrence's (the last element of each lane slice through
/// GdnLastUpdate on its undecayed value).
__device__ __forceinline__ float GdnReplayElement(float value, float decay,
                                                  float beta, float error,
                                                  float key, bool last) {
  return last ? GdnLastUpdate(value, decay, error, key, beta)
              : __fmaf_rn(beta, __fmul_rn(error, key), __fmul_rn(value, decay));
}

/// The chained rows of GdnChainWords `w` applied to one lane's slice of a
/// state row (GdnKernel's mapping: head h, key head kh, row j, elements i0
/// onwards), with an FP16 state's roundings where `w.round` marks them.
template<typename StateT>
__device__ __forceinline__ void GdnReplayChain(
    float (&row)[kGdnDim / kGdnLanes], const GdnChainWords& w,
    const float* ring, std::uint32_t h, std::uint32_t kh, std::uint32_t j,
    std::uint32_t i0, std::uint32_t k_heads, std::uint32_t v_heads) {
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t slice = d / kGdnLanes;
  const std::size_t row_floats = GdnRollbackRecordFloats(k_heads, v_heads, d);
  for (std::uint32_t t = 0; t < w.rows; ++t) {
    const std::uint32_t slot = (w.start + t) % kGdnChainSlots;
    const float* update = ring + slot * row_floats;
    const float decay = update[k_heads * d + h];
    const float beta = update[k_heads * d + v_heads + h];
    const float error = update[k_heads * d + 2 * v_heads + h * d + j];
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i)
      row[i] = GdnReplayElement(row[i], decay, beta, error,
                                update[kh * d + i0 + i], i + 1 == slice);
    if constexpr (!std::is_same_v<StateT, float>) {
      if (((w.round >> slot) & 1U) != 0) {
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          row[i] = GdnHalfRound(row[i]);
      }
    }
  }
}

/// The ring slot that receives update row t of a chained pass: the slots
/// after the chain it replays.
__device__ __forceinline__ float* GdnChainRow(const GdnChain& chain,
                                              const GdnChainWords& w,
                                              std::uint32_t t,
                                              std::uint32_t k_heads,
                                              std::uint32_t v_heads) {
  return chain.ring + std::size_t{(w.start + w.rows + t) % kGdnChainSlots} *
                          GdnRollbackRecordFloats(k_heads, v_heads, kGdnDim);
}

template<bool kBatch, typename StateT = float>
__launch_bounds__(kGdnRowsPerBlock* kGdnLanes) __global__
    void GdnKernel(const float* conv_out, const float* qn, const float* kn,
                   const float* alpha_beta, const float* a, const float* dt,
                   StateT* state, float* raw, RollbackRows snapshots,
                   std::uint32_t n_tokens, std::uint32_t k_heads,
                   std::uint32_t v_heads, const GdnBatchItem* batch,
                   std::uint32_t active, GdnCheckpoint checkpoint,
                   GdnChain chain) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    conv_out = item.conv_scratch;
    qn = item.qn;
    kn = item.kn;
    alpha_beta = item.alpha_beta;
    state = static_cast<StateT*>(item.state);
    raw = item.raw;
    n_tokens = item.n_tokens;
  }
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t slice = d / kGdnLanes;
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t kh = h % k_heads;
  const std::uint32_t j =
      blockIdx.y * kGdnRowsPerBlock + threadIdx.x / kGdnLanes;
  const std::uint32_t lane = threadIdx.x % kGdnLanes;
  const std::uint32_t i0 = lane * slice;
  const std::uint32_t channels = 2 * k_heads * d + v_heads * d;
  const float a_h = a[h];
  const float dt_h = dt[h];
  StateT* S = state + static_cast<std::size_t>(h) * d * d + j * d + i0;
  float row[slice];
  static_assert(slice % 4 == 0);
  // FP32 keeps its scalar loads and stores (unchanged code); FP16 moves
  // four halves per access.
  if constexpr (std::is_same_v<StateT, float>) {
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      row[i] = S[i];
    }
  } else {
#pragma unroll
    for (std::uint32_t i = 0; i < slice; i += 4) {
      const float4 v = GdnLoadState4(S, i / 4);
      row[i] = v.x;
      row[i + 1] = v.y;
      row[i + 2] = v.z;
      row[i + 3] = v.w;
    }
  }
  // A wide verification's last segment (chain.store_to) stores its end
  // state elsewhere; everything else stores in place.
  StateT* const O = chain.store_to != nullptr
                        ? static_cast<StateT*>(chain.store_to) + (S - state)
                        : S;
  const auto store_state = [&] {
    if constexpr (std::is_same_v<StateT, float>) {
#pragma unroll
      for (std::uint32_t i = 0; i < slice; ++i) {
        O[i] = row[i];
      }
    } else {
#pragma unroll
      for (std::uint32_t i = 0; i < slice; i += 4) {
        GdnStoreState4(O, i / 4, {row[i], row[i + 1], row[i + 2], row[i + 3]});
      }
    }
  };
  // A chained state (GdnChainWords): replay the rows the state in memory
  // lacks, and store the result only when the host flushes the chain.
  const bool chained =
      !kBatch && chain.words != nullptr && chain.ring != nullptr;
  GdnChainWords words{};
  if (chained) {
    words = *chain.words;
    GdnReplayChain<StateT>(row, words, chain.ring, h, kh, j, i0, k_heads,
                           v_heads);
    if (words.flush != 0)
      store_state();
  }
  const float q_scale = rsqrtf(static_cast<float>(d));
  const bool deferred = !chained &&
                        (kBatch ? batch[blockIdx.z].state_snapshots.rows[0]
                                : snapshots.rows[0]) != nullptr &&
                        n_tokens > 1;
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const float* q = qn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
    const float* k = kn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
    const float vv = conv_out[static_cast<std::size_t>(t) * channels +
                              2 * k_heads * d + h * d + j];
    const float alpha = alpha_beta[t * 2 * v_heads + h];
    const float beta = alpha_beta[t * 2 * v_heads + v_heads + h];
    const float decay = __expf(a_h * SoftplusF(alpha + dt_h));
    const float b = SigmoidF(beta);
    float kr[slice];
    float u = 0.0f;
    const float last = row[slice - 1];
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      kr[i] = k[i];
      row[i] *= decay;
      u += row[i] * kr[i];
    }
#pragma unroll
    for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1) {
      u += XorLane(u, off);
    }
    const float error = vv - u;
    float acc = 0.0f;
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i) {
      // Preserve the original kernel's contraction: round error*key, then
      // fuse beta*correction into the decayed state. Materializing error*beta
      // for rollback would change this order under fast-math.
      const float correction = __fmul_rn(error, kr[i]);
      row[i] = i + 1 == slice ? GdnLastUpdate(last, decay, error, kr[i], b)
                              : __fmaf_rn(b, correction, row[i]);
      acc += row[i] * q[i];
    }
#pragma unroll
    for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1) {
      acc += XorLane(acc, off);
    }
    if (lane == 0) {
      raw[static_cast<std::size_t>(t) * v_heads * d + h * d + j] =
          acc * q_scale;
    }
    if constexpr (!kBatch) {
      if (checkpoint.state != nullptr && t + 1 == checkpoint.tokens) {
        StateT* target = static_cast<StateT*>(checkpoint.state) +
                         static_cast<std::size_t>(h) * d * d + j * d + i0;
        if constexpr (std::is_same_v<StateT, float>) {
#pragma unroll
          for (std::uint32_t i = 0; i < slice; ++i)
            target[i] = row[i];
        } else {
#pragma unroll
          for (std::uint32_t i = 0; i < slice; i += 4)
            GdnStoreState4(target, i / 4,
                           {row[i], row[i + 1], row[i + 2], row[i + 3]});
        }
      }
    }
    if (deferred || chained) {
      // A chained pass's update rows go to the ring, in the records' layout.
      float* snap = chained
                        ? GdnChainRow(chain, words, t, k_heads, v_heads)
                        : GdnRecord(kBatch ? batch[blockIdx.z].state_snapshots
                                           : snapshots,
                                    t, n_tokens, k_heads, v_heads);
      if (j == 0 && h < k_heads) {
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i)
          snap[h * d + i0 + i] = kr[i];
      }
      if (lane == 0) {
        if (j == 0) {
          snap[k_heads * d + h] = decay;
          snap[k_heads * d + v_heads + h] = b;
        }
        snap[k_heads * d + 2 * v_heads + h * d + j] = error;
      }
    }
  }
  // A speculative batch keeps the state it started from; RestoreGdnState
  // commits the accepted prefix from the records (no 3 MB/layer snapshot).
  // A chained pass leaves its rows to the next one. A wide verification's
  // inner segment (chain.store) stores its end state as well.
  if ((deferred && !chain.store) || chained)
    return;
  store_state();
}

/// RestoreGdnStateKernel's commit of state element `i`: read from `src`
/// (or `state` when null), replay `keep` records, store to `state`.
template<typename StateT>
__device__ __forceinline__ void RestoreGdnStateElement(
    StateT* state, const StateT* src, const RollbackRows& snapshots,
    std::uint32_t keep, std::uint32_t n, std::uint32_t k_heads,
    std::uint32_t v_heads, std::size_t i) {
  // No rows from a source: a bit copy (an FP16 store would saturate +-Inf).
  if (keep == 0 && src != nullptr) {
    state[i] = src[i];
    return;
  }
  constexpr std::uint32_t d = kGdnDim;
  const auto h = i / (d * d);
  const auto j = (i / d) % d;
  const auto k = i % d;
  float value = GdnLoadState(src != nullptr ? src : state, i);
  for (std::uint32_t t = 0; t < keep; ++t) {
    const auto* update = GdnRecord(snapshots, t, n, k_heads, v_heads);
    const float key = update[(h % k_heads) * d + k];
    const float decay = update[k_heads * d + h];
    const float beta = update[k_heads * d + v_heads + h];
    const float error = update[k_heads * d + 2 * v_heads + h * d + j];
    const float correction = __fmul_rn(error, key);
    value = (k + 1) % (d / kGdnLanes) == 0
                ? GdnLastUpdate(value, decay, error, key, beta)
                : __fmaf_rn(beta, correction, __fmul_rn(value, decay));
  }
  GdnStoreState(state, i, value);
}

template<typename StateT>
__global__ void RestoreGdnStateKernel(StateT* state, const StateT* src,
                                      RollbackRows snapshots,
                                      std::uint32_t keep, std::uint32_t n,
                                      std::uint32_t k_heads,
                                      std::uint32_t v_heads) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{v_heads} * kGdnDim * kGdnDim)
    return;
  RestoreGdnStateElement(state, src, snapshots, keep, n, k_heads, v_heads, i);
}

/// Every layer's RestoreGdnState and convolution history copy in one launch:
/// grid row y is layer y; its threads cover the state, then the history.
template<typename StateT>
__global__ void RestoreGdnLayersKernel(GdnRestoreLayers layers,
                                       std::uint32_t keep, std::uint32_t n,
                                       std::uint32_t k_heads,
                                       std::uint32_t v_heads,
                                       std::uint32_t conv_elems) {
  const std::size_t states = std::size_t{v_heads} * kGdnDim * kGdnDim;
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::uint32_t l = blockIdx.y;
  if (i < states) {
    RestoreGdnStateElement(static_cast<StateT*>(layers.state[l]),
                           static_cast<const StateT*>(layers.src[l]),
                           layers.rows[l], keep, n, k_heads, v_heads, i);
    return;
  }
  const std::size_t c = i - states;
  if (layers.conv_src[l] != nullptr && c < conv_elems)
    layers.conv[l][c] = layers.conv_src[l][c];
}

/// Per-head RMSNorm of the raw attention rows and the sigmoid output gate,
/// one wave per (token, head) row.
/// A non-null `out_q8` receives the row quantized into the tiled Q8 layout
/// of the ssm_out projection (K = v_heads * d) in place of the F32 row:
/// each wave-wide slice of 32 lanes is one K block. Otherwise a non-null
/// `out_q8_1` also receives the F32 rows' unpadded Q8_1 rows. Non-empty
/// `slabs` (F32 rows only; k == v_heads * d) also receive each token's F32
/// row rotated for the EXL3 output projection.
template<bool kBatch>
__global__ void GdnEpilogueKernel(const float* raw, const float* z,
                                  std::uint32_t z_stride, const float* norm_w,
                                  float* out, void* out_q8, __half* out_half,
                                  std::uint32_t n_rows, std::uint32_t v_heads,
                                  float eps, const GdnBatchItem* batch,
                                  std::uint32_t active, void* out_q8_1,
                                  std::uint32_t out_half_stride = 0,
                                  Exl3InputSlabs slabs = {}) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    raw = item.raw;
    z = item.z;
    out = item.out;
    n_rows = item.n_tokens * v_heads;
  }
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::size_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= n_rows) {
    return;
  }
  // z rows are [t][v_heads*d] with a caller-side row stride.
  const float* zrow = z + (row / v_heads) * z_stride + (row % v_heads) * d;
  const std::uint32_t per_lane = d / warpSize;
  const float* src = raw + row * d;
  float v[d / 32];
  float ss = 0.0f;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    v[r] = src[r * warpSize + lane];
    ss += v[r] * v[r];
  }
  const float scale = rsqrtf(WaveSum(ss) / static_cast<float>(d) + eps);
  if (out_q8 == nullptr) {
    float values[d / 32];
#pragma unroll
    for (std::uint32_t r = 0; r < per_lane; ++r) {
      const std::uint32_t i = r * warpSize + lane;
      const float value = v[r] * scale * norm_w[i] * SigmoidF(zrow[i]);
      values[r] = value;
      if (out_half != nullptr) {
        const auto offset =
            out_half_stride != 0
                ? (row / v_heads) * out_half_stride + (row % v_heads) * d
                : row * d;
        out_half[offset + i] = __float2half_rn(value);
      } else {
        out[row * d + i] = value;
        if (out_q8_1 != nullptr)
          QuantizeQ8_1Lane(value, out_q8_1, row * d + i);
      }
    }
    if constexpr (!kBatch) {
      if (slabs.count != 0 && out_half == nullptr) {
        // The head row is one segment; lane l takes elements 4l .. 4l + 3,
        // held as values[l / 8] by lanes (4l + j) % 32.
        static_assert(d == hip::exl3::kSegment && d / 32 == 4);
        float seg[4];
#pragma unroll
        for (std::uint32_t j = 0; j < 4; ++j) {
          const int source = static_cast<int>((4 * lane + j) % warpSize);
          float pick = 0.0f;
#pragma unroll
          for (std::uint32_t r = 0; r < 4; ++r) {
            const float moved = __shfl(values[r], source, warpSize);
            pick = lane / 8 == r ? moved : pick;
          }
          seg[j] = pick;
        }
        RotateIntoSlabs(seg, lane, (row % v_heads) * d + 4 * lane,
                        row / v_heads, slabs);
      }
    }
    return;
  }
  const std::size_t tok = row / v_heads;
  const std::size_t head = row % v_heads;
  const std::size_t num_blocks = (static_cast<std::size_t>(v_heads) * d) / 32;
  const std::size_t tl = tok % kQ8ActTileTokens;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    const float n = v[r] * scale * norm_w[i] * SigmoidF(zrow[i]);
    float max_abs = fabsf(n);
    for (int off = 16; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    const float dq = max_abs / 127.0F;
    const float id = (dq != 0.0F) ? (1.0F / dq) : 0.0F;
    const auto q = static_cast<std::int8_t>(roundf(n * id));
    const std::size_t kb = ((head * d) + (r * warpSize)) / 32;
    std::int8_t* tile =
        Q8ActTile(out_q8, num_blocks, tok / kQ8ActTileTokens, kb);
    tile[((lane >> 4u) * 256) + (tl * 16) + (lane & 15u)] = q;
    if (lane == 0) {
      *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                (tl * sizeof(float))) = dq;
    }
  }
}

/// Per-head RMSNorm and sigmoid output gate of one (token, head) row of the
/// raw attention, `row` = token * v_heads + head, by one wave: lane `lane`
/// holds elements r * 32 + lane of the row in v[r], of z in zv[r] and of the
/// norm weights in nw[r]. Writes the layouts GdnEpilogueKernel documents
/// (no EXL3 slabs). The products, sums and FMA are spelled out, since inlined
/// in the prefill kernels fast-math reorders them (upstream #895).
__device__ __forceinline__ void GdnEpilogueRow(
    const float (&v)[kGdnDim / 32], const float (&zv)[kGdnDim / 32],
    const float (&nw)[kGdnDim / 32], std::size_t row, std::uint32_t lane,
    std::uint32_t v_heads, float eps, float* out, void* out_q8,
    __half* out_half, void* out_q8_1, std::uint32_t out_half_stride) {
  constexpr std::uint32_t d = kGdnDim;
  const std::uint32_t per_lane = d / warpSize;
  float ss = v[0] * v[0];
#pragma unroll
  for (std::uint32_t r = 1; r < per_lane; ++r) {
    ss = __builtin_fmaf(v[r], v[r], ss);
  }
  const float total = Materialize(WaveSum(ss));
  const float scale =
      rsqrtf(__builtin_fmaf(total, 1.0F / static_cast<float>(d), eps));
  const auto normed = [&](std::uint32_t r) {
    return Materialize(Materialize(v[r] * scale) * nw[r]) * SigmoidF(zv[r]);
  };
  if (out_q8 == nullptr) {
#pragma unroll
    for (std::uint32_t r = 0; r < per_lane; ++r) {
      const std::uint32_t i = r * warpSize + lane;
      const float value = normed(r);
      if (out_half != nullptr) {
        const auto offset =
            out_half_stride != 0
                ? (row / v_heads) * out_half_stride + (row % v_heads) * d
                : row * d;
        out_half[offset + i] = __float2half_rn(value);
      } else {
        out[row * d + i] = value;
        if (out_q8_1 != nullptr)
          QuantizeQ8_1Lane(value, out_q8_1, row * d + i);
      }
    }
    return;
  }
  const std::size_t tok = row / v_heads;
  const std::size_t head = row % v_heads;
  const std::size_t num_blocks = (static_cast<std::size_t>(v_heads) * d) / 32;
  const std::size_t tl = tok % kQ8ActTileTokens;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const float n = normed(r);
    float max_abs = fabsf(n);
    for (int off = 16; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, XorLane(max_abs, off));
    }
    const float dq = max_abs / 127.0F;
    const float id = (dq != 0.0F) ? (1.0F / dq) : 0.0F;
    const auto q = static_cast<std::int8_t>(roundf(n * id));
    const std::size_t kb = ((head * d) + (r * warpSize)) / 32;
    std::int8_t* tile =
        Q8ActTile(out_q8, num_blocks, tok / kQ8ActTileTokens, kb);
    tile[((lane >> 4u) * 256) + (tl * 16) + (lane & 15u)] = q;
    if (lane == 0) {
      *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                (tl * sizeof(float))) = dq;
    }
  }
}

/// The q/k scales of one token: lane l holds float4 l (natural order) of the
/// key head's q and k rows. Returns 1/|k|, 1/(|q| sqrt(d)) and k.q, equal in
/// every lane (the butterfly is symmetric). The products and sums of the
/// former standalone norm kernel are spelled out: inlined, fast-math
/// reassociated them (and added eps before the last butterfly step). Both
/// prefill kernels use it, so the convolving one matches the separate route.
struct GdnQkScales {
  float inv_k;
  float q_scale;
  float kq;
};
__device__ __forceinline__ GdnQkScales GdnTokenScales(float4 q4, float4 k4,
                                                      float eps) {
  const auto dot4 = [](float4 x, float4 y) {
    return Materialize(__builtin_fmaf(
        x.w, y.w,
        __builtin_fmaf(x.z, y.z, __builtin_fmaf(x.y, y.y, x.x * y.x))));
  };
  float qs = dot4(q4, q4);
  float ks = dot4(k4, k4);
  float kq = dot4(k4, q4);
#pragma unroll
  for (unsigned offset = 16; offset > 0; offset >>= 1) {
    qs = Materialize(qs + XorLane(qs, offset));
    ks = Materialize(ks + XorLane(ks, offset));
    kq = Materialize(kq + XorLane(kq, offset));
  }
  return {rsqrtf(ks + eps),
          rsqrtf(qs + eps) * rsqrtf(static_cast<float>(kGdnDim)), kq};
}

__device__ __forceinline__ float GdnUniform(float x) {
  return __builtin_bit_cast(
      float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, x)));
}

/// One token of the prefill recurrence for this lane's kGdnRows state rows
/// (GdnPrefillKernel's lane layout): decays the rows, forms u = S k and
/// p = S q, applies the delta rule and writes each row's raw output to
/// `o_row` (LDS). q4/k4 are the token's LDS q/k rows ([i][segment] order) and
/// v_row its LDS v row. Each row's u and p are one sequential FMA chain over
/// its 32 keys in natural order, the first term a plain product, and every
/// row keeps its DPP reduction.
template<int kRows, int kVec, int kLanesPerRow, typename RowLocal>
__device__ __forceinline__ void GdnPrefillToken(
    float4 (&s)[kRows][kVec], const float4* q4, const float4* k4,
    const float* v_row, float* o_row, int segment, float decay, float inv_k,
    float q_scale, float kq, float beta, RowLocal row_local) {
  float u[kRows];
  float p[kRows];
  float4 kc[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    const float4 qv = q4[(i * kLanesPerRow) + segment];
    kc[i] = k4[(i * kLanesPerRow) + segment];
#pragma unroll
    for (int rr = 0; rr < kRows; ++rr) {
      s[rr][i].x *= decay;
      s[rr][i].y *= decay;
      s[rr][i].z *= decay;
      s[rr][i].w *= decay;
      if (i == 0) {
        u[rr] = s[rr][i].x * kc[i].x;
        p[rr] = s[rr][i].x * qv.x;
      } else {
        u[rr] = __builtin_fmaf(s[rr][i].x, kc[i].x, u[rr]);
        p[rr] = __builtin_fmaf(s[rr][i].x, qv.x, p[rr]);
      }
      u[rr] = __builtin_fmaf(s[rr][i].y, kc[i].y, u[rr]);
      p[rr] = __builtin_fmaf(s[rr][i].y, qv.y, p[rr]);
      u[rr] = __builtin_fmaf(s[rr][i].z, kc[i].z, u[rr]);
      p[rr] = __builtin_fmaf(s[rr][i].z, qv.z, p[rr]);
      u[rr] = __builtin_fmaf(s[rr][i].w, kc[i].w, u[rr]);
      p[rr] = __builtin_fmaf(s[rr][i].w, qv.w, p[rr]);
    }
  }
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    GdnRowReduce(u[rr], p[rr]);
    const int row = row_local(rr);
    // (v - u * inv_k) * beta with the product fused into the subtract.
    float delta = __builtin_fmaf(-u[rr], inv_k, v_row[row]) * beta;
    // Keeps fast-math from folding beta * inv_k across the two products.
    asm volatile("" : "+v"(delta));
    const float update = delta * inv_k;
    // The row's four lanes hold the same reduced value and store it
    // together: a branch here would split the rows' code into separate
    // blocks and serialize their FMA chains.
    o_row[row] = __builtin_fmaf(kq, update, p[rr]) * q_scale;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      s[rr][i].x = __builtin_fmaf(update, kc[i].x, s[rr][i].x);
      s[rr][i].y = __builtin_fmaf(update, kc[i].y, s[rr][i].y);
      s[rr][i].z = __builtin_fmaf(update, kc[i].z, s[rr][i].z);
      s[rr][i].w = __builtin_fmaf(update, kc[i].w, s[rr][i].w);
    }
  }
}

/// Only LDS needs ordering at the prefill window barriers; a full
/// __syncthreads would also drain the loads still in flight for later
/// windows.
__device__ __forceinline__ void GdnLdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

// Two-row LDS reuse adapted from mikealanni/gufo f450218743bc (MIT).
/// Prefill Gated DeltaNet of one value head per block over convolved rows
/// (upstream #895): the q/k norms and gates, the row-split recurrence and the
/// epilogue in one launch, so the recurrent state and every row still depend
/// only on the rows before them: any split of a prompt into prefill passes
/// gives the same bytes. Decode (GdnPrepRow) does not: it adds the norm eps
/// to a partial sum of squares (before the last butterfly step) and sums in
/// another order, where these passes (GdnTokenScales, the
/// reference's L2Norm) add it after the full sum, so a token decoded one at
/// a time can differ in the last bits from the same token in a prefill pass.
/// Upstream gufo has the same split.
///
/// Recurrence: four lanes own the 32-key slices of a row, eight row groups
/// share a wave and each lane carries kGdnRows state rows; eight waves cover
/// the head's 128 rows. A token's q/k slices are read from LDS once per lane
/// and applied to both rows.
///
/// Windows of four tokens pass through LDS slots; loads run three windows
/// ahead (the conv output is far larger than the caches). Every thread issues
/// the same three loads per window, so the compiler's in-order wait for a
/// window's registers does not also drain the later windows' loads: waves
/// 0-3 load one token's q and k (lane l: float4 l), whose norms and q.k they
/// reduce at commit; waves 4-7 one token's v rows and z; every lane a gate,
/// which lanes 0 and 1 of the v waves keep. The finished rows of a window
/// wait in LDS for the epilogue, which waves 0-3 run after even windows and
/// 4-7 after odd ones (wave w takes token w % 4). Each instance writes one
/// GdnOutput layout; `state` and the checkpoint are StateT (GdnStateFormat).
constexpr int kGdnPrefillWaves = 8;

enum class GdnOutput { kF32, kF32Q8_1, kHalf, kQ8 };

/// GdnPrefillKernel's in-pass checkpoint as upstream's multi-checkpoint
/// form: up to kGdnPassCheckpoints (state, rows) pairs, found by a loop over a
/// runtime count. One checkpoint is all a pass carries (GdnCheckpoint), but
/// this shape of the check inside the token loop changes how the compiler
/// schedules the u/p FMA chains: with it the token step dual-issues like
/// upstream's (kHalf/FP32 state: 478 against 331 VOPD over the kernel, same
/// VGPRs; the traced gap was about 8 ms per 2048-row pass, FN-F). The array
/// and the loop over a runtime count exist only for that code generation:
/// do not fold them back into one compare. The launcher fills entry 0 only,
/// so the stores are the same. GdnPrefillConvKernel keeps GdnCheckpoint: the
/// same form lowered its FP32 instance from 597 to 531 VOPD.
constexpr std::uint32_t kGdnPassCheckpoints = 4;
struct GdnPassCheckpoints {
  void* state[kGdnPassCheckpoints] = {};
  std::uint32_t tokens[kGdnPassCheckpoints] = {};
  std::uint32_t count = 0;
};
__device__ __forceinline__ void* GdnPassCheckpointState(
    const GdnPassCheckpoints& c, std::uint32_t rows) {
  for (std::uint32_t i = 0; i < c.count; ++i)
    if (c.tokens[i] == rows)
      return c.state[i];
  return nullptr;
}

template<GdnOutput kOutput, typename StateT>
__launch_bounds__(kGdnPrefillWaves * 32) __global__
    void GdnPrefillKernel(const float* conv_out, const float* alpha_beta,
                          const float* a, const float* dt, const float* z,
                          std::uint32_t z_stride, const float* norm_w,
                          StateT* state, float* out, void* out_q8,
                          __half* out_half, void* out_q8_1,
                          std::uint32_t out_half_stride, std::uint32_t n_tokens,
                          std::uint32_t k_heads, std::uint32_t v_heads,
                          float eps, GdnPassCheckpoints checkpoint) {
  constexpr int kRows = kGdnRows;
  constexpr int kWaves = kGdnPrefillWaves;
  constexpr int d = kGdnDim;
  constexpr int kKeysPerLane = 32;
  constexpr int kVec = kKeysPerLane / 4;
  constexpr int kLanesPerRow = d / kKeysPerLane;
  constexpr int kRowsPerWave = (32 / kLanesPerRow) * kRows;
  constexpr int kW = kGdnWindow;
  constexpr int kAhead = kGdnWindowsAhead;
  constexpr int kPerLane = d / 32;
  static_assert(kRowsPerWave * kWaves == d, "one head per block");
  static_assert(2 * kW == kWaves, "one load wave per token for q/k and v");
  static_assert(d == 32 * 4, "one float4 of q, k, v or z per lane and token");
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int segment = lane % kLanesPerRow;
  const int row_group = lane / kLanesPerRow;
  const int kh = h % k_heads;
  const int vec0 = segment * kVec;
  const int channels = 2 * k_heads * d + v_heads * d;
  const int last = static_cast<int>(n_tokens) - 1;
  const int n_windows = (static_cast<int>(n_tokens) + kW - 1) / kW;

  // Row rr of this lane within the head.
  const auto row_local = [&](int rr) {
    return wave * kRowsPerWave + rr * (32 / kLanesPerRow) + row_group;
  };

  // q and k rows, the head's v rows and the three scales and two gates per
  // token in two window slots; the raw output rows in two, and z in three:
  // a window's z is committed with it, while the previous window's epilogue
  // may still read its own.
  __shared__ float4 s_qk[2][2][kW][d / 4];
  __shared__ float4 s_v[2][kW][d / 4];
  __shared__ float s_misc[2][kW][5];
  __shared__ float s_o[2][kW][d];
  __shared__ float4 s_z[3][kW][d / 4];

  float4 s[kRows][kVec];
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    const StateT* state_row =
        state + (static_cast<std::size_t>(h) * d + row_local(rr)) * d;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      s[rr][i] = GdnLoadState4(state_row, vec0 + i);
    }
  }

  const bool qk_wave = wave < kW;
  const int load_token = wave % kW;
  // q or v, then k or z: float4 `lane` of the token's rows.
  const float* src0 =
      conv_out + (qk_wave ? kh * d : (2 * k_heads + h) * d) + lane * 4;
  const float* src1 = qk_wave ? src0 + k_heads * d : z + h * d + lane * 4;
  const std::size_t stride1 = qk_wave ? channels : z_stride;
  // Even lanes load alpha, odd lanes beta.
  const float* gate_src = alpha_beta + h + (lane % 2 == 1 ? v_heads : 0);
  const float a_h = a[h];
  const float dt_h = dt[h];
  // A token's 32 q/k float4 are stored [i][segment] so the four segments of
  // a row's lanes read adjacent 16-byte chunks.
  const int qk_slot = ((lane % kVec) * kLanesPerRow) + (lane / kVec);

  struct Window {
    float4 x0;
    float4 x1;
    float gate;
  };
  Window r0;
  Window r1;
  Window r2;
  // Past the last token the rows are clamped to it and never used.
  const auto load_window = [&](int w, Window& r) {
    const auto t = static_cast<std::size_t>(min((w * kW) + load_token, last));
    r.x0 = *reinterpret_cast<const float4*>(src0 + t * channels);
    r.x1 = *reinterpret_cast<const float4*>(src1 + t * stride1);
    r.gate = gate_src[t * 2 * v_heads];
  };
  const auto commit_window = [&](const Window& r, int lds, int zslot) {
    if (qk_wave) {
      s_qk[lds][0][load_token][qk_slot] = r.x0;
      s_qk[lds][1][load_token][qk_slot] = r.x1;
      const GdnQkScales scales = GdnTokenScales(r.x0, r.x1, eps);
      if (lane == 0) {
        s_misc[lds][load_token][0] = scales.inv_k;
        s_misc[lds][load_token][1] = scales.q_scale;
        s_misc[lds][load_token][2] = scales.kq;
      }
    } else {
      s_v[lds][load_token][lane] = r.x0;
      s_z[zslot][load_token][lane] = r.x1;
      if (lane == 0) {
        s_misc[lds][load_token][3] = __expf(a_h * SoftplusF(r.gate + dt_h));
      } else if (lane == 1) {
        s_misc[lds][load_token][4] = SigmoidF(r.gate);
      }
    }
  };

  const int epilogue_group = wave / kW;
  float nw[kPerLane];
#pragma unroll
  for (int r = 0; r < kPerLane; ++r) {
    nw[r] = norm_w[r * 32 + lane];
  }
  const auto epilogue = [&](int w, int zslot) {
    const int t = (w * kW) + load_token;
    if (t >= static_cast<int>(n_tokens)) {
      return;
    }
    const auto* zrow = reinterpret_cast<const float*>(s_z[zslot][load_token]);
    float v[kPerLane];
    float zv[kPerLane];
#pragma unroll
    for (int r = 0; r < kPerLane; ++r) {
      v[r] = s_o[w & 1][load_token][r * 32 + lane];
      zv[r] = zrow[r * 32 + lane];
    }
    GdnEpilogueRow(
        v, zv, nw, (static_cast<std::size_t>(t) * v_heads) + h, lane, v_heads,
        eps, out, kOutput == GdnOutput::kQ8 ? out_q8 : nullptr,
        kOutput == GdnOutput::kHalf ? out_half : nullptr,
        kOutput == GdnOutput::kF32Q8_1 ? out_q8_1 : nullptr, out_half_stride);
  };

  load_window(0, r0);
  load_window(1, r1);
  load_window(2, r2);
  commit_window(r0, 0, 0);
  GdnLdsBarrier();
  // Window w = 3m + k: `cur` held it (committed already) and takes window
  // w + 3; `next` holds window w + 1, committed after this window's tokens.
  const auto window = [&](int w, int k, Window& cur, const Window& next) {
    if (w >= n_windows) {
      return;
    }
    const int lds = w & 1;
    load_window(w + kAhead, cur);
    const int t_end = min(kW, static_cast<int>(n_tokens) - (w * kW));
    for (int tl = 0; tl < t_end; ++tl) {
      // Wave-uniform: from an SGPR, the decays pair into dual issues.
      const float decay = GdnUniform(s_misc[lds][tl][3]);
      GdnPrefillToken<kRows, kVec, kLanesPerRow>(
          s, s_qk[lds][0][tl], s_qk[lds][1][tl],
          reinterpret_cast<const float*>(s_v[lds][tl]), s_o[lds][tl], segment,
          decay, s_misc[lds][tl][0], s_misc[lds][tl][1], s_misc[lds][tl][2],
          s_misc[lds][tl][4], row_local);
      if (void* const captured =
              GdnPassCheckpointState(checkpoint, w * kW + tl + 1)) {
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
          StateT* target =
              static_cast<StateT*>(captured) +
              (static_cast<std::size_t>(h) * d + row_local(rr)) * d;
#pragma unroll
          for (int i = 0; i < kVec; ++i)
            GdnStoreState4(target, vec0 + i, s[rr][i]);
        }
      }
    }
    // The other q/k/v slot was last read one window ago (before the
    // previous barrier), so window w + 1 goes in without a second barrier.
    // Its output rows were read by the previous window's epilogue, which
    // finished before this window started.
    if (w + 1 < n_windows) {
      commit_window(next, lds ^ 1, (k + 1) % 3);
    }
    GdnLdsBarrier();
    if (epilogue_group == lds) {
      epilogue(w, k);
    }
  };
  for (int w = 0; w < n_windows; w += kAhead) {
    window(w, 0, r0, r1);
    window(w + 1, 1, r1, r2);
    window(w + 2, 2, r2, r0);
  }
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    StateT* state_row =
        state + (static_cast<std::size_t>(h) * d + row_local(rr)) * d;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      GdnStoreState4(state_row, vec0 + i, s[rr][i]);
    }
  }
}

/// GdnPrefillKernel for EXL3's raw projection: the block also convolves its
/// own q, k and v channels (the stable four-tap convolution, history read
/// from conv_state; the caller shifts history after this kernel), so the
/// convolved rows never round-trip through memory. F32 output rows only.
/// Threads 0-127 take q|k channel pairs, 128-191 the head's v channel pairs
/// and 192-255 its z pairs; each loads one float2 per token of a window and
/// a gate, so the loads stay uniform as in GdnPrefillKernel. Every wave
/// computes a token's q/k scales from LDS in the token loop with
/// GdnTokenScales, so outputs, state and checkpoints equal the separate
/// convolution followed by GdnPrefillKernel.
template<typename StateT>
__launch_bounds__(kGdnPrefillWaves * 32) __global__
    void GdnPrefillConvKernel(const float* qkv, std::uint32_t qkv_stride,
                              const float* conv_w, const float* conv_state,
                              const float* alpha_beta, const float* a,
                              const float* dt, const float* z,
                              std::uint32_t z_stride, const float* norm_w,
                              StateT* state, float* out, std::uint32_t n_tokens,
                              std::uint32_t k_heads, std::uint32_t v_heads,
                              float eps, GdnCheckpoint checkpoint) {
  constexpr int kRows = kGdnRows;
  constexpr int kWaves = kGdnPrefillWaves;
  constexpr int d = kGdnDim;
  constexpr int kKeysPerLane = 32;
  constexpr int kVec = kKeysPerLane / 4;
  constexpr int kLanesPerRow = d / kKeysPerLane;
  constexpr int kRowsPerWave = (32 / kLanesPerRow) * kRows;
  constexpr int kW = kGdnWindow;
  constexpr int kAhead = kGdnWindowsAhead;
  constexpr int kPerLane = d / 32;
  constexpr int kQkThreads = d;     // q and k: d / 2 pairs each
  constexpr int kVThreads = d / 2;  // v pairs
  static_assert(kRowsPerWave * kWaves == d, "one head per block");
  static_assert(2 * kW == kWaves, "two epilogue wave groups of kW tokens");
  static_assert(kQkThreads + 2 * kVThreads == kWaves * 32,
                "q|k pairs, v pairs, then z pairs");
  const int h = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int segment = lane % kLanesPerRow;
  const int row_group = lane / kLanesPerRow;
  const int kh = h % k_heads;
  const int vec0 = segment * kVec;
  const int channels = 2 * k_heads * d + v_heads * d;
  const int last = static_cast<int>(n_tokens) - 1;
  const int n_windows = (static_cast<int>(n_tokens) + kW - 1) / kW;

  const auto row_local = [&](int rr) {
    return wave * kRowsPerWave + rr * (32 / kLanesPerRow) + row_group;
  };

  __shared__ float4 s_qk[2][2][kW][d / 4];
  __shared__ float4 s_v[2][kW][d / 4];
  __shared__ float s_misc[2][kW][5];
  __shared__ float s_o[2][kW][d];
  __shared__ float4 s_z[3][kW][d / 4];

  float4 s[kRows][kVec];
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    const StateT* state_row =
        state + (static_cast<std::size_t>(h) * d + row_local(rr)) * d;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      s[rr][i] = GdnLoadState4(state_row, vec0 + i);
    }
  }

  // Channel pair of this thread. q|k: channels cq_ch, cq_ch + 1 of the key
  // head's q (or k) row go to half cq_half of LDS float4 cq_slot.
  const bool is_qk = tid < kQkThreads;
  const bool is_z = tid >= kQkThreads + kVThreads;
  const int cq_which = (tid >> 6) & 1;
  const int cq_vec = (tid >> 1) & 31;
  const int cq_half = tid & 1;
  const int cq_slot = ((cq_vec % kVec) * kLanesPerRow) + (cq_vec / kVec);
  const int pair = (tid - kQkThreads) % kVThreads;  // v or z pair
  const int ch = is_qk ? ((cq_which == 0 ? kh : k_heads + kh) * d) +
                             (cq_vec * 4) + (cq_half * 2)
                       : (2 * k_heads * d) + (h * d) + (2 * pair);
  const float* src = is_z ? z + (h * d) + (2 * pair) : qkv + ch;
  const std::size_t stride = is_z ? z_stride : qkv_stride;
  float4 tap0{};
  float4 tap1{};
  // hist[i] holds raw token t0 - 3 + i of the next window to convolve.
  float2 hist[kGdnConvHistory]{};
  if (!is_z) {
    const auto* taps = reinterpret_cast<const float4*>(conv_w);
    tap0 = taps[ch];
    tap1 = taps[ch + 1];
#pragma unroll
    for (int i = 0; i < kGdnConvHistory; ++i) {
      hist[i] = *reinterpret_cast<const float2*>(
          conv_state + (static_cast<std::size_t>(i) * channels) + ch);
    }
  }
  // Gates: thread t loads token (t % 8) / 2's alpha (even) or beta (odd);
  // threads 0-7 keep theirs.
  const int g_tok = (tid % (2 * kW)) / 2;
  const bool g_beta = (tid % 2) == 1;
  const float* gate_src = alpha_beta + h + (g_beta ? v_heads : 0);
  const float a_h = a[h];
  const float dt_h = dt[h];

  struct Window {
    float2 x[kW];
    float gate;
  };
  Window r0;
  Window r1;
  Window r2;
  const auto load_window = [&](int w, Window& r) {
#pragma unroll
    for (int tl = 0; tl < kW; ++tl) {
      const auto t = static_cast<std::size_t>(min((w * kW) + tl, last));
      r.x[tl] = *reinterpret_cast<const float2*>(src + t * stride);
    }
    const auto t = static_cast<std::size_t>(min((w * kW) + g_tok, last));
    r.gate = gate_src[t * 2 * v_heads];
  };
  // Windows commit in token order, so the history registers always hold the
  // three raw tokens before the window being convolved.
  const auto commit_window = [&](const Window& r, int lds, int zslot) {
#pragma unroll
    for (int tl = 0; tl < kW; ++tl) {
      const float2 x = r.x[tl];
      if (is_z) {
        reinterpret_cast<float2*>(s_z[zslot][tl])[pair] = x;
        continue;
      }
      float2 y;
      y.x = GdnStableConv4(tap0, hist[0].x, hist[1].x, hist[2].x, x.x);
      y.y = GdnStableConv4(tap1, hist[0].y, hist[1].y, hist[2].y, x.y);
      hist[0] = hist[1];
      hist[1] = hist[2];
      hist[2] = x;
      if (is_qk)
        reinterpret_cast<float2*>(&s_qk[lds][cq_which][tl][cq_slot])[cq_half] =
            y;
      else
        reinterpret_cast<float2*>(s_v[lds][tl])[pair] = y;
    }
    if (tid < 2 * kW) {
      s_misc[lds][g_tok][g_beta ? 4 : 3] =
          g_beta ? SigmoidF(r.gate) : __expf(a_h * SoftplusF(r.gate + dt_h));
    }
  };

  const int epilogue_group = wave / kW;
  const int epilogue_token = wave % kW;
  float nw[kPerLane];
#pragma unroll
  for (int r = 0; r < kPerLane; ++r) {
    nw[r] = norm_w[r * 32 + lane];
  }
  const auto epilogue = [&](int w, int zslot) {
    const int t = (w * kW) + epilogue_token;
    if (t >= static_cast<int>(n_tokens)) {
      return;
    }
    const auto* zrow =
        reinterpret_cast<const float*>(s_z[zslot][epilogue_token]);
    float v[kPerLane];
    float zv[kPerLane];
#pragma unroll
    for (int r = 0; r < kPerLane; ++r) {
      v[r] = s_o[w & 1][epilogue_token][r * 32 + lane];
      zv[r] = zrow[r * 32 + lane];
    }
    GdnEpilogueRow(v, zv, nw, (static_cast<std::size_t>(t) * v_heads) + h, lane,
                   v_heads, eps, out, nullptr, nullptr, nullptr, 0);
  };

  // A token's q/k float4 L in natural order, as GdnPrefillKernel's lane L
  // holds it at commit.
  const int scale_slot = ((lane % kVec) * kLanesPerRow) + (lane / kVec);
  load_window(0, r0);
  load_window(1, r1);
  load_window(2, r2);
  commit_window(r0, 0, 0);
  GdnLdsBarrier();
  const auto window = [&](int w, int k, Window& cur, const Window& next) {
    if (w >= n_windows) {
      return;
    }
    const int lds = w & 1;
    load_window(w + kAhead, cur);
    const int t_end = min(kW, static_cast<int>(n_tokens) - (w * kW));
    for (int tl = 0; tl < t_end; ++tl) {
      const float4* q4 = s_qk[lds][0][tl];
      const float4* k4 = s_qk[lds][1][tl];
      const GdnQkScales scales =
          GdnTokenScales(q4[scale_slot], k4[scale_slot], eps);
      const float decay = GdnUniform(s_misc[lds][tl][3]);
      GdnPrefillToken<kRows, kVec, kLanesPerRow>(
          s, q4, k4, reinterpret_cast<const float*>(s_v[lds][tl]), s_o[lds][tl],
          segment, decay, GdnUniform(scales.inv_k), GdnUniform(scales.q_scale),
          GdnUniform(scales.kq), s_misc[lds][tl][4], row_local);
      if (checkpoint.state != nullptr &&
          w * kW + tl + 1 == static_cast<int>(checkpoint.tokens)) {
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
          StateT* target =
              static_cast<StateT*>(checkpoint.state) +
              (static_cast<std::size_t>(h) * d + row_local(rr)) * d;
#pragma unroll
          for (int i = 0; i < kVec; ++i)
            GdnStoreState4(target, vec0 + i, s[rr][i]);
        }
      }
    }
    if (w + 1 < n_windows) {
      commit_window(next, lds ^ 1, (k + 1) % 3);
    }
    GdnLdsBarrier();
    if (epilogue_group == lds) {
      epilogue(w, k);
    }
  };
  for (int w = 0; w < n_windows; w += kAhead) {
    window(w, 0, r0, r1);
    window(w + 1, 1, r1, r2);
    window(w + 2, 2, r2, r0);
  }
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    StateT* state_row =
        state + (static_cast<std::size_t>(h) * d + row_local(rr)) * d;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      GdnStoreState4(state_row, vec0 + i, s[rr][i]);
    }
  }
}

/// Row j of the rolling state after token t is row (t + 1 + j) of the
/// concatenation [history ; rows], for any history depth `hist`.
__global__ void RollingSnapshotKernel(
    const float* rows, std::uint32_t row_stride, const float* history,
    RollbackRows snapshots, std::uint32_t n_tokens, std::uint32_t channels,
    std::uint32_t hist) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t per_token = static_cast<std::size_t>(hist) * channels;
  if (idx >= per_token * n_tokens) {
    return;
  }
  const std::uint32_t t = idx / per_token;
  const std::uint32_t j = (idx % per_token) / channels;
  const std::uint32_t c = idx % channels;
  const std::uint32_t src = t + 1 + j;
  snapshots.rows[t][idx % per_token] =
      src < hist ? history[static_cast<std::size_t>(src) * channels + c]
                 : rows[static_cast<std::size_t>(src - hist) * row_stride + c];
}

/// Causal conv over the chunk with the rolling state, SiLU applied.
__global__ void SsmConvKernel(const float* qkv, std::uint32_t qkv_stride,
                              const float* w, const float* conv_state,
                              float* out, std::uint32_t n_tokens,
                              std::uint32_t channels, std::uint32_t kernel) {
  const std::size_t idx =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (idx >= static_cast<std::size_t>(n_tokens) * channels) {
    return;
  }
  const std::uint32_t t = idx / channels;
  const std::uint32_t c = idx % channels;
  float acc = 0.0f;
  for (std::uint32_t k = 0; k < kernel; ++k) {
    const std::int32_t src_t = static_cast<std::int32_t>(t) -
                               static_cast<std::int32_t>(kernel - 1 - k);
    const float v =
        src_t >= 0 ? qkv[static_cast<std::size_t>(src_t) * qkv_stride + c]
                   : conv_state[static_cast<std::size_t>(kernel - 1 + src_t) *
                                    channels +
                                c];
    acc += w[static_cast<std::size_t>(c) * kernel + k] * v;
  }
  out[idx] = SiluF(acc);
}

constexpr std::uint32_t kSsmConvTokensPerThread = 8;
template<bool kSaveHistory, bool kBatch, bool stable = false>
__global__ void SsmConv4Kernel(const float* qkv, std::uint32_t qkv_stride,
                               const float* w, float* conv_state, float* out,
                               std::uint32_t n_tokens, std::uint32_t channels,
                               RollbackRows snapshots,
                               const GdnBatchItem* batch,
                               std::uint32_t active) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    qkv = item.qkv;
    conv_state = item.conv_state;
    out = item.conv_scratch;
    n_tokens = item.n_tokens;
  }
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) {
    return;
  }
  const std::uint32_t t0 = blockIdx.y * kSsmConvTokensPerThread;
  const float4 taps = *reinterpret_cast<const float4*>(w + c * kSsmConvTaps);
  // window[i] holds token t0 - 3 + i.
  float window[kSsmConvTaps - 1];
#pragma unroll
  for (std::uint32_t i = 0; i < kSsmConvTaps - 1; ++i) {
    const std::int32_t src_t =
        static_cast<std::int32_t>(t0) - 3 + static_cast<std::int32_t>(i);
    window[i] =
        src_t >= 0
            ? qkv[static_cast<std::size_t>(src_t) * qkv_stride + c]
            : conv_state[static_cast<std::size_t>(kSsmConvTaps - 1 + src_t) *
                             channels +
                         c];
  }
#pragma unroll
  for (std::uint32_t i = 0; i < kSsmConvTokensPerThread; ++i) {
    const std::uint32_t t = t0 + i;
    if (t >= n_tokens) {
      break;
    }
    const float v = qkv[static_cast<std::size_t>(t) * qkv_stride + c];
    float acc;
    if constexpr (stable) {
      // EXL3 keeps the same multiply then three FMA boundaries for every
      // token tile, independent of history-saving and chunk width.
      acc = Materialize(Materialize(taps.x) * Materialize(window[0]));
      acc = Materialize(
          __builtin_fmaf(Materialize(taps.y), Materialize(window[1]), acc));
      acc = Materialize(
          __builtin_fmaf(Materialize(taps.z), Materialize(window[2]), acc));
      acc =
          Materialize(__builtin_fmaf(Materialize(taps.w), Materialize(v), acc));
    } else {
      acc = taps.x * window[0] + taps.y * window[1] + taps.z * window[2] +
            taps.w * v;
    }
    out[static_cast<std::size_t>(t) * channels + c] = SiluF(acc);
    window[0] = window[1];
    window[1] = window[2];
    window[2] = v;
    if constexpr (kSaveHistory) {
      if ((kBatch ? batch[blockIdx.z].conv_snapshots.rows[0]
                  : snapshots.rows[0]) != nullptr &&
          t + 1 < n_tokens) {
        float* snapshot = kBatch ? batch[blockIdx.z].conv_snapshots.rows[t]
                                 : snapshots.rows[t];
#pragma unroll
        for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
          snapshot[std::size_t{j} * channels + c] = window[j];
      }
    }
  }
  if constexpr (kSaveHistory) {
    // Only one token tile may update history: each channel then has one
    // owner, which has already consumed all three original history values.
#pragma unroll
    for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
      conv_state[std::size_t{j} * channels + c] = window[j];
  }
}

__global__ void CopyKernel(const float* src, float* dst, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    dst[i] = src[i];
  }
}

/// Counters of GdnDecodeFusedKernel, zero between launches.
struct GdnFusedState {
  unsigned done[3];  ///< convolution, norm and recurrence blocks finished
  unsigned exited;   ///< epilogue blocks finished
  unsigned ab_done;  ///< alpha/beta projection blocks finished
};

/// A decode pass's Gated DeltaNet (one to eight rows, with or without the
/// deferred speculative records) in one launch (upstream #1459):
/// SsmConv4Kernel<true, false>, GdnPrepKernel<false>, GdnKernel<false> and
/// GdnEpilogueKernel<false> (F32 rows, optional Q8_1 rows) as consecutive
/// block ranges of the grid, each range waiting for the one before it. The
/// recurrence blocks read their state rows while the convolution and the
/// norms run. Blocks are dispatched in index order, so a waiting range never
/// holds wave slots a range it waits for still needs. Every value keeps its
/// kernel's lane mapping, products, FMA operands and reductions (the
/// recurrence maps two of GdnKernel's 128-thread blocks to one block; the
/// convolution takes SsmConv4Value, the separate kernel's rounding order).
/// With `ab_tokens` rows, the launch starts with SmallGemmKernel's whole-pass
/// rows of the alpha/beta projection (eight per block), which the recurrence
/// waits for as well. The state rows are stored non-temporally (upstream
/// #1459): they leave the cache as they are written rather than as dirty
/// evictions during the next layer's expert reads. With a chained state
/// (GdnChain) the recurrence blocks first replay the chain's rows (before
/// waiting for the norms, so the replay overlaps the convolution), store
/// the state only when the host flushes, write their update rows to the
/// ring and store no state after the pass.
template<WeightType ab_type, unsigned ab_tokens, typename StateT>
__launch_bounds__(kThreads) __global__ void GdnDecodeFusedKernel(
    const void* ab_w, const float* ab_x, std::uint32_t ab_k, float* ab_out,
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    std::uint32_t z_stride, const float* alpha_beta, const float* conv_w,
    const float* a, const float* dt, const float* norm_w, float* conv_state,
    float* conv_out, float* qn, float* kn, float* raw, StateT* state,
    float* out, void* out_q8_1, RollbackRows state_snapshots,
    RollbackRows conv_snapshots, std::uint32_t n_tokens, std::uint32_t k_heads,
    std::uint32_t v_heads, float eps, GdnFusedState* st, GdnChain chain) {
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t kWaves = kThreads / 32;
  constexpr std::uint32_t kGdnBlocksPerHead = d * kGdnLanes / kThreads;
  const std::uint32_t channels = 2 * k_heads * d + v_heads * d;
  const std::uint32_t conv_blocks = channels / kThreads;
  const std::uint32_t prep_blocks = (n_tokens * k_heads + kWaves - 1) / kWaves;
  const std::uint32_t gdn_blocks = v_heads * kGdnBlocksPerHead;
  const std::uint32_t epilogue_blocks =
      (n_tokens * v_heads + kWaves - 1) / kWaves;
  std::uint32_t block = blockIdx.x;
  const std::uint32_t ab_blocks =
      ab_tokens != 0 ? (2 * v_heads + kWaves - 1) / kWaves : 0;

  if constexpr (ab_tokens != 0) {
    if (block < ab_blocks) {
      const std::uint32_t row = block * kWaves + threadIdx.x / warpSize;
      if (row < 2 * v_heads) {
        SmallGemmRow<ab_type, ab_tokens, true>(
            ab_w, ab_x, ab_out, 2 * v_heads, ab_k, row, threadIdx.x % warpSize);
      }
      FusedDone(&st->ab_done);
      return;
    }
    block -= ab_blocks;
  }

  if (block < conv_blocks) {
    // SsmConv4Kernel<true, false>, token tile 0 (n_tokens <= 8).
    const std::uint32_t c = block * kThreads + threadIdx.x;
    const float4 taps =
        *reinterpret_cast<const float4*>(conv_w + c * kSsmConvTaps);
    float window[kSsmConvTaps - 1];
#pragma unroll
    for (std::uint32_t i = 0; i < kSsmConvTaps - 1; ++i) {
      window[i] = conv_state[static_cast<std::size_t>(i) * channels + c];
    }
#pragma unroll
    for (std::uint32_t t = 0; t < kSsmConvTokensPerThread; ++t) {
      if (t >= n_tokens) {
        break;
      }
      const float v = qkv[static_cast<std::size_t>(t) * qkv_stride + c];
      conv_out[static_cast<std::size_t>(t) * channels + c] =
          SsmConv4Value(taps, window[0], window[1], window[2], v);
      window[0] = window[1];
      window[1] = window[2];
      window[2] = v;
      if (conv_snapshots.rows[0] != nullptr && t + 1 < n_tokens) {
        float* snapshot = conv_snapshots.rows[t];
#pragma unroll
        for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
          snapshot[std::size_t{j} * channels + c] = window[j];
      }
    }
#pragma unroll
    for (std::uint32_t j = 0; j < kSsmConvTaps - 1; ++j)
      conv_state[std::size_t{j} * channels + c] = window[j];
    FusedDone(&st->done[0]);
    return;
  }
  block -= conv_blocks;

  if (block < prep_blocks) {
    // GdnPrepKernel<false>.
    FusedWait(&st->done[0], conv_blocks);
    const std::uint32_t lane = threadIdx.x % warpSize;
    const std::uint32_t row = block * kWaves + threadIdx.x / warpSize;
    if (row < n_tokens * k_heads) {
      const std::uint32_t t = row / k_heads;
      const std::uint32_t kh = row % k_heads;
      const float* conv = conv_out + static_cast<std::size_t>(t) * channels;
      constexpr std::uint32_t per_lane = d / 32;
      float qv[d / 32];
      float kv[d / 32];
#pragma unroll
      for (std::uint32_t r = 0; r < per_lane; ++r) {
        const std::uint32_t i = r * warpSize + lane;
        qv[r] = conv[kh * d + i];
        kv[r] = conv[k_heads * d + kh * d + i];
      }
      GdnPrepRow(qv, kv, eps);
      float* q_out = qn + static_cast<std::size_t>(row) * d;
      float* k_out = kn + static_cast<std::size_t>(row) * d;
#pragma unroll
      for (std::uint32_t r = 0; r < per_lane; ++r) {
        const std::uint32_t i = r * warpSize + lane;
        q_out[i] = qv[r];
        k_out[i] = kv[r];
      }
    }
    FusedDone(&st->done[1]);
    return;
  }
  block -= prep_blocks;

  if (block < gdn_blocks) {
    // GdnKernel<false> without in-pass checkpoints.
    constexpr std::uint32_t slice = d / kGdnLanes;
    const std::uint32_t h = block / kGdnBlocksPerHead;
    const std::uint32_t kh = h % k_heads;
    const std::uint32_t j =
        (block % kGdnBlocksPerHead) * (kThreads / kGdnLanes) +
        threadIdx.x / kGdnLanes;
    const std::uint32_t lane = threadIdx.x % kGdnLanes;
    const std::uint32_t i0 = lane * slice;
    const float a_h = a[h];
    const float dt_h = dt[h];
    StateT* S = state + static_cast<std::size_t>(h) * d * d + j * d + i0;
    float row[slice];
    static_assert(slice % 4 == 0);
    if constexpr (std::is_same_v<StateT, float>) {
#pragma unroll
      for (std::uint32_t i = 0; i < slice; ++i) {
        row[i] = S[i];
      }
    } else {
#pragma unroll
      for (std::uint32_t i = 0; i < slice; i += 4) {
        const float4 v = GdnLoadState4(S, i / 4);
        row[i] = v.x;
        row[i + 1] = v.y;
        row[i + 2] = v.z;
        row[i + 3] = v.w;
      }
    }
    // A wide verification's last segment (chain.store_to) stores its end
    // state elsewhere; everything else stores in place.
    StateT* const O = chain.store_to != nullptr
                          ? static_cast<StateT*>(chain.store_to) + (S - state)
                          : S;
    const auto store_state = [&] {
      if constexpr (std::is_same_v<StateT, float>) {
#pragma unroll
        for (std::uint32_t i = 0; i < slice; ++i) {
          __builtin_nontemporal_store(row[i], O + i);
        }
      } else {
#pragma unroll
        for (std::uint32_t i = 0; i < slice; i += 4) {
          auto* words = reinterpret_cast<unsigned int*>(O + i);
          __builtin_nontemporal_store(
              __builtin_bit_cast(unsigned int,
                                 GdnStateHalf2(row[i], row[i + 1])),
              words);
          __builtin_nontemporal_store(
              __builtin_bit_cast(unsigned int,
                                 GdnStateHalf2(row[i + 2], row[i + 3])),
              words + 1);
        }
      }
    };
    // A chained state: replay the rows the state in memory lacks while the
    // convolution and the norms run; store it only when the host flushes.
    const bool chained = chain.words != nullptr && chain.ring != nullptr;
    GdnChainWords chain_words{};
    if (chained) {
      chain_words = *chain.words;
      GdnReplayChain<StateT>(row, chain_words, chain.ring, h, kh, j, i0,
                             k_heads, v_heads);
      if (chain_words.flush != 0)
        store_state();
    }
    FusedWait(&st->done[1], prep_blocks);
    // The gates are uniform per block: a per-lane index keeps their loads
    // off the scalar path, which need not see this launch's writes.
    std::uint32_t ab_lane = 0;
    if constexpr (ab_tokens != 0) {
      FusedWait(&st->ab_done, ab_blocks);
      asm volatile("" : "+v"(ab_lane));
    }
    const float q_scale = rsqrtf(static_cast<float>(d));
    const bool deferred =
        !chained && state_snapshots.rows[0] != nullptr && n_tokens > 1;
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      const float* q =
          qn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
      const float* k =
          kn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
      const float vv = conv_out[static_cast<std::size_t>(t) * channels +
                                2 * k_heads * d + h * d + j];
      const float alpha = alpha_beta[t * 2 * v_heads + h + ab_lane];
      const float beta = alpha_beta[t * 2 * v_heads + v_heads + h + ab_lane];
      const float decay = __expf(a_h * SoftplusF(alpha + dt_h));
      const float b = SigmoidF(beta);
      float kr[slice];
      float u = 0.0f;
      const float last = row[slice - 1];
#pragma unroll
      for (std::uint32_t i = 0; i < slice; ++i) {
        kr[i] = k[i];
        row[i] *= decay;
        u += row[i] * kr[i];
      }
#pragma unroll
      for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1) {
        u += XorLane(u, off);
      }
      const float error = vv - u;
      float acc = 0.0f;
#pragma unroll
      for (std::uint32_t i = 0; i < slice; ++i) {
        const float correction = __fmul_rn(error, kr[i]);
        row[i] = i + 1 == slice ? GdnLastUpdate(last, decay, error, kr[i], b)
                                : __fmaf_rn(b, correction, row[i]);
        acc += row[i] * q[i];
      }
#pragma unroll
      for (unsigned off = kGdnLanes / 2; off > 0; off >>= 1) {
        acc += XorLane(acc, off);
      }
      if (lane == 0) {
        raw[static_cast<std::size_t>(t) * v_heads * d + h * d + j] =
            acc * q_scale;
      }
      if (deferred || chained) {
        // A chained pass's update rows go to the ring, in the records'
        // layout.
        float* snap =
            chained ? GdnChainRow(chain, chain_words, t, k_heads, v_heads)
                    : GdnRecord(state_snapshots, t, n_tokens, k_heads, v_heads);
        if (j == 0 && h < k_heads) {
#pragma unroll
          for (std::uint32_t i = 0; i < slice; ++i)
            snap[h * d + i0 + i] = kr[i];
        }
        if (lane == 0) {
          if (j == 0) {
            snap[k_heads * d + h] = decay;
            snap[k_heads * d + v_heads + h] = b;
          }
          snap[k_heads * d + 2 * v_heads + h * d + j] = error;
        }
      }
    }
    // The epilogue reads only the raw rows: publish them first, so it runs
    // while this block's state rows drain to memory. A speculative batch
    // keeps the state it started from (RestoreGdnState commits it), and a
    // chained pass leaves its rows to the next one. A wide verification's
    // inner segment (chain.store) stores its end state as well.
    FusedDone(&st->done[2]);
    if ((deferred && !chain.store) || chained)
      return;
    store_state();
    return;
  }
  block -= gdn_blocks;

  // GdnEpilogueKernel<false>, F32 rows (and their Q8_1 rows).
  FusedWait(&st->done[2], gdn_blocks);
  {
    const std::uint32_t lane = threadIdx.x % warpSize;
    const std::size_t row = block * kWaves + threadIdx.x / warpSize;
    if (row < n_tokens * v_heads) {
      const float* zrow = z + (row / v_heads) * z_stride + (row % v_heads) * d;
      constexpr std::uint32_t per_lane = d / 32;
      const float* src = raw + row * d;
      float v[d / 32];
      float ss = 0.0f;
#pragma unroll
      for (std::uint32_t r = 0; r < per_lane; ++r) {
        v[r] = src[r * warpSize + lane];
        ss += v[r] * v[r];
      }
      const float scale = rsqrtf(WaveSum(ss) / static_cast<float>(d) + eps);
#pragma unroll
      for (std::uint32_t r = 0; r < per_lane; ++r) {
        const std::uint32_t i = r * warpSize + lane;
        const float value = v[r] * scale * norm_w[i] * SigmoidF(zrow[i]);
        out[row * d + i] = value;
        if (out_q8_1 != nullptr)
          QuantizeQ8_1Lane(value, out_q8_1, row * d + i);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == epilogue_blocks - 1) {
    FusedClear(&st->done[0]);
    FusedClear(&st->done[1]);
    FusedClear(&st->done[2]);
    FusedClear(&st->exited);
    FusedClear(&st->ab_done);
  }
}

// After the fused decode kernels: code placed ahead of them moved AR by up to
// 0.45 % upstream (instruction cache), so new kernels go here.

/// ApplyGdnChains: grid row y is layer y, four consecutive state elements
/// per thread, GdnReplayElement per row with the FP16 roundings of `round`.
template<typename StateT>
__global__ void ApplyGdnChainsKernel(GdnChainLayers layers, std::uint32_t start,
                                     std::uint32_t rows, std::uint32_t round,
                                     std::uint32_t k_heads,
                                     std::uint32_t v_heads) {
  constexpr std::uint32_t d = kGdnDim;
  const std::size_t q = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t i = q * 4;
  if (i >= std::size_t{v_heads} * d * d)
    return;
  auto* state = static_cast<StateT*>(layers.state[blockIdx.y]);
  const float* ring = layers.ring[blockIdx.y];
  const std::size_t row_floats = GdnRollbackRecordFloats(k_heads, v_heads, d);
  const auto h = static_cast<std::uint32_t>(i / (d * d));
  const auto j = static_cast<std::uint32_t>((i / d) % d);
  const auto k0 = static_cast<std::uint32_t>(i % d);
  const float4 base = GdnLoadState4(state, q);
  float value[4] = {base.x, base.y, base.z, base.w};
  for (std::uint32_t t = 0; t < rows; ++t) {
    const std::uint32_t slot = (start + t) % kGdnChainSlots;
    const float* update = ring + slot * row_floats;
    const float decay = update[k_heads * d + h];
    const float beta = update[k_heads * d + v_heads + h];
    const float error = update[k_heads * d + 2 * v_heads + h * d + j];
#pragma unroll
    for (std::uint32_t e = 0; e < 4; ++e) {
      const std::uint32_t k = k0 + e;
      value[e] = GdnReplayElement(value[e], decay, beta, error,
                                  update[(h % k_heads) * d + k],
                                  (k + 1) % (d / kGdnLanes) == 0);
    }
    if constexpr (!std::is_same_v<StateT, float>) {
      if (((round >> slot) & 1U) != 0) {
#pragma unroll
        for (std::uint32_t e = 0; e < 4; ++e)
          value[e] = GdnHalfRound(value[e]);
      }
    }
  }
  GdnStoreState4(state, q, {value[0], value[1], value[2], value[3]});
}

/// CopyGdnHistories: grid row y is layer y.
__global__ void CopyGdnHistoriesKernel(GdnRestoreLayers layers,
                                       std::uint32_t conv_elems) {
  const std::size_t c = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::uint32_t l = blockIdx.y;
  if (layers.conv_src[l] != nullptr && c < conv_elems)
    layers.conv[l][c] = layers.conv_src[l][c];
}

}  // namespace

void PleGate(const float* key_n, const float* query_n, const float* value,
             float* gated, std::uint32_t n_tokens, std::uint32_t hidden,
             std::uint32_t streams, hipStream_t stream) {
  hipLaunchKernelGGL(PleGateKernel, dim3(n_tokens, streams), dim3(kThreads), 0,
                     stream, key_n, query_n, value, gated, hidden, streams);
}

void PleConv(const float* in, const float* w, float* history,
             float* history_scratch, float* out, RollbackRows snapshots,
             std::uint32_t n_tokens, std::uint32_t channels,
             std::uint32_t kernel, std::uint32_t dilation, hipStream_t stream) {
  const std::uint32_t hist = (kernel - 1) * dilation;
  const std::size_t count = static_cast<std::size_t>(n_tokens) * channels;
  hipLaunchKernelGGL(PleConvKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, in, w, history, out, n_tokens, channels, kernel,
                     dilation, hist);
  if (snapshots.rows[0] != nullptr && n_tokens > 1) {
    const std::size_t saved = static_cast<std::size_t>(n_tokens - 1) * channels;
    hipLaunchKernelGGL(RollingSnapshotKernel, dim3(Blocks(saved * hist)),
                       dim3(kThreads), 0, stream, in, channels, history,
                       snapshots, n_tokens - 1, channels, hist);
  }
  // Device copies stay kernels: a copy engine transfer is not reliably
  // ordered behind the kernels on this stream.
  const std::size_t hist_count = static_cast<std::size_t>(hist) * channels;
  hipLaunchKernelGGL(HistoryShiftKernel, dim3(Blocks(hist_count)),
                     dim3(kThreads), 0, stream, in, channels, history,
                     history_scratch, n_tokens, channels, hist);
  hipLaunchKernelGGL(CopyKernel, dim3(Blocks(hist_count)), dim3(kThreads), 0,
                     stream, history_scratch, history, hist_count);
}

void PleInject(float* res, const float* gated, const float* conv,
               std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(PleInjectKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, res, gated, conv, count);
}

void RestoreGdnState(void* state, GdnStateFormat format, RollbackRows snapshots,
                     std::uint32_t keep, std::uint32_t n, std::uint32_t k_heads,
                     std::uint32_t v_heads, hipStream_t stream,
                     const void* src) {
  const auto count = std::size_t{v_heads} * kGdnDim * kGdnDim;
  const auto blocks = static_cast<unsigned>((count + 255) / 256);
  if (format == GdnStateFormat::kFp16)
    RestoreGdnStateKernel<<<blocks, 256, 0, stream>>>(
        static_cast<__half*>(state), static_cast<const __half*>(src), snapshots,
        keep, n, k_heads, v_heads);
  else
    RestoreGdnStateKernel<<<blocks, 256, 0, stream>>>(
        static_cast<float*>(state), static_cast<const float*>(src), snapshots,
        keep, n, k_heads, v_heads);
}

bool RestoreGdnLayers(const GdnRestoreLayers& layers, GdnStateFormat format,
                      std::uint32_t keep, std::uint32_t n,
                      std::uint32_t k_heads, std::uint32_t v_heads,
                      std::uint32_t conv_elems, hipStream_t stream) {
  if (layers.count <= 0)
    return true;
  if (layers.count > GdnRestoreLayers::kMax)
    return false;
  const auto items = std::size_t{v_heads} * kGdnDim * kGdnDim + conv_elems;
  const dim3 grid(static_cast<unsigned>((items + 255) / 256),
                  static_cast<unsigned>(layers.count));
  if (format == GdnStateFormat::kFp16)
    RestoreGdnLayersKernel<__half><<<grid, 256, 0, stream>>>(
        layers, keep, n, k_heads, v_heads, conv_elems);
  else
    RestoreGdnLayersKernel<float><<<grid, 256, 0, stream>>>(
        layers, keep, n, k_heads, v_heads, conv_elems);
  return true;
}

bool CopyGdnHistories(const GdnRestoreLayers& layers, std::uint32_t conv_elems,
                      hipStream_t stream) {
  if (layers.count <= 0 || conv_elems == 0)
    return true;
  if (layers.count > GdnRestoreLayers::kMax)
    return false;
  const dim3 grid((conv_elems + 255) / 256,
                  static_cast<unsigned>(layers.count));
  CopyGdnHistoriesKernel<<<grid, 256, 0, stream>>>(layers, conv_elems);
  return true;
}

bool ApplyGdnChains(const GdnChainLayers& layers, GdnStateFormat format,
                    std::uint32_t start, std::uint32_t rows,
                    std::uint32_t round, std::uint32_t k_heads,
                    std::uint32_t v_heads, hipStream_t stream) {
  if (layers.count <= 0 || rows == 0)
    return true;
  if (layers.count > GdnChainLayers::kMax || rows > kGdnChainSlots)
    return false;
  const auto items = std::size_t{v_heads} * kGdnDim * kGdnDim / 4;
  const dim3 grid(static_cast<unsigned>((items + 255) / 256),
                  static_cast<unsigned>(layers.count));
  if (format == GdnStateFormat::kFp16)
    ApplyGdnChainsKernel<__half><<<grid, 256, 0, stream>>>(
        layers, start % kGdnChainSlots, rows, round, k_heads, v_heads);
  else
    ApplyGdnChainsKernel<float><<<grid, 256, 0, stream>>>(
        layers, start % kGdnChainSlots, rows, round, k_heads, v_heads);
  return true;
}

void HistoryPrefix(const float* in, std::uint32_t stride, const float* history,
                   float* destination, std::uint32_t tokens,
                   std::uint32_t channels, std::uint32_t history_rows,
                   hipStream_t stream) {
  hipLaunchKernelGGL(HistoryShiftKernel,
                     dim3(Blocks(std::size_t{history_rows} * channels)),
                     dim3(kThreads), 0, stream, in, stride, history,
                     destination, tokens, channels, history_rows);
}

std::size_t GdnFusedStateBytes() {
  return sizeof(GdnFusedState);
}

bool GatedDeltaNet(
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    std::uint32_t z_stride, const float* alpha_beta, const float* conv_w,
    const float* a, const float* dt, const float* norm_w, float* conv_state,
    float* conv_scratch, float* qn, float* kn, float* raw, void* state,
    float* out, void* out_q8, RollbackRows state_snapshots,
    RollbackRows conv_snapshots, std::uint32_t n_tokens, std::uint32_t k_heads,
    std::uint32_t v_heads, std::uint32_t d, std::uint32_t kernel,
    bool row_split, bool convolved, float eps, hipStream_t stream,
    __half* out_half, GdnCheckpoint checkpoint, std::uint32_t out_half_stride,
    void* out_q8_1, hipEvent_t z_ready, bool stable_conv,
    Exl3InputSlabs* out_slabs, GdnStateFormat state_format, void* fused_state,
    GdnAlphaBeta projection, bool* fused_route, GdnChain chain) {
  if (fused_route != nullptr)
    *fused_route = false;
  // Every kernel below is written for 128-wide heads.
  if (d != kGdnDim)
    return false;
  static_assert(kSsmConvTokensPerThread <= kGdnChainSlots - kGdnChainRows);
  // A chained state exists only for decode passes of the single-tile
  // routes (fused or GdnKernel<false>); refuse anything else before the
  // first launch.
  const bool chained = chain.words != nullptr && chain.ring != nullptr;
  if (chained && (convolved || row_split || kernel != kSsmConvTaps ||
                  n_tokens > kSsmConvTokensPerThread ||
                  state_snapshots.rows[0] != nullptr ||
                  checkpoint.state != nullptr || checkpoint.history != nullptr))
    return false;
  // An unchained pass keeps only the store request of a wide segment.
  if (!chained)
    chain = GdnChain{.store = chain.store, .store_to = chain.store_to};
  if (n_tokens == 0) {
    if (out_slabs != nullptr)
      out_slabs->count = 0;
    return true;
  }
  const bool half_state = state_format == GdnStateFormat::kFp16;
  const std::uint32_t channels = 2 * k_heads * d + v_heads * d;
  const std::size_t count = static_cast<std::size_t>(n_tokens) * channels;
  if (checkpoint.history != nullptr)
    HistoryPrefix(qkv, qkv_stride, conv_state, checkpoint.history,
                  checkpoint.tokens, channels, kernel - 1, stream);
  void* const out_q8_1_rows =
      out_q8 == nullptr && out_half == nullptr ? out_q8_1 : nullptr;
  // Prefill (row split, 128-wide heads, no rollback rows): norms, gates,
  // recurrence and epilogue in one launch. The fused prefill kernels do not
  // rotate EXL3 slabs: when one of them runs, a slab request (the EXL3
  // prefill producer rotation of the GDN output) is declined below
  // (count = 0) and the caller rotates the stored rows itself.
  const bool prefill_route = row_split && state_snapshots.rows[0] == nullptr;
  const auto aligned = [](const float* p, std::uint32_t stride,
                          std::uint32_t floats) {
    return stride % floats == 0 &&
           reinterpret_cast<std::uintptr_t>(p) % (floats * sizeof(float)) == 0;
  };
  // EXL3 prefill with F32 rows: the prefill kernel also convolves its
  // channels (GdnPrefillConvKernel). It reads channel pairs of qkv and z as
  // float2, so their rows must be 8-byte aligned.
  const bool fused_conv =
      prefill_route && stable_conv && !convolved && kernel == kSsmConvTaps &&
      conv_snapshots.rows[0] == nullptr && out_q8 == nullptr &&
      out_half == nullptr && out_q8_1_rows == nullptr &&
      aligned(qkv, qkv_stride, 2) && aligned(z, z_stride, 2);
  // GdnPrefillKernel reads the convolved rows and z as float4, so their rows
  // must be 16-byte aligned; otherwise the decode kernels run.
  const bool fused_prefill = prefill_route && !fused_conv &&
                             aligned(conv_scratch, channels, 4) &&
                             aligned(z, z_stride, 4);
  // Only the decode kernels' epilogue rotates into EXL3 slabs.
  const bool rotate = out_slabs != nullptr && out_slabs->count == 1 &&
                      !fused_conv && !fused_prefill && out_q8 == nullptr &&
                      out_half == nullptr && out_slabs->k == v_heads * d &&
                      n_tokens <= out_slabs->pass_rows;
  if (out_slabs != nullptr && !rotate)
    out_slabs->count = 0;
  // One token tile: each channel's single owner shifts its history (and
  // writes the rollback rows) in place, replacing the HistoryShift, Copy and
  // RollingSnapshot launches with the same copied values. EXL3's stable
  // instantiation keeps its pinned arithmetic.
  const bool saved_history = !convolved && !fused_conv &&
                             kernel == kSsmConvTaps &&
                             n_tokens <= kSsmConvTokensPerThread;
  // One launch for a GGUF decode pass (GdnDecodeFusedKernel): one token
  // tile, F32 rows (optionally with Q8_1 rows), no in-pass checkpoint, no
  // EXL3 slabs or stable convolution.
  const bool fused_decode =
      fused_state != nullptr && saved_history && !stable_conv &&
      !prefill_route && channels % kThreads == 0 && out_q8 == nullptr &&
      out_half == nullptr && !rotate && checkpoint.state == nullptr &&
      checkpoint.history == nullptr;
  // The fused launch projects alpha/beta too, for the shapes LaunchSmallGemm
  // gives its whole-pass rows. Its recurrence reads them from `alpha_beta`.
  assert(projection.w == nullptr || projection.out == alpha_beta);
  const bool fused_projection =
      fused_decode && projection.w != nullptr && projection.out == alpha_beta &&
      projection.type != WeightType::kQ8_0 &&
      projection.k % (32 * 4 * 4) == 0 &&
      (reinterpret_cast<std::uintptr_t>(projection.w) |
       reinterpret_cast<std::uintptr_t>(projection.x)) %
              16 ==
          0;
  if (projection.w != nullptr && !fused_projection)
    SmallGemm(projection.w, projection.type, projection.x, projection.out,
              n_tokens, 2 * v_heads, projection.k, stream);
  if (!convolved && !fused_conv && !fused_decode) {
    if (saved_history && stable_conv) {
      hipLaunchKernelGGL((SsmConv4Kernel<true, false, true>),
                         dim3(Blocks(channels)), dim3(kThreads), 0, stream, qkv,
                         qkv_stride, conv_w, conv_state, conv_scratch, n_tokens,
                         channels, conv_snapshots, nullptr, 0);
    } else if (stable_conv && kernel == kSsmConvTaps) {
      // Wider EXL3 chunks: the same arithmetic over several token tiles;
      // history updates below use the stream-ordered shift.
      hipLaunchKernelGGL(
          (SsmConv4Kernel<false, false, true>),
          dim3(Blocks(channels), (n_tokens + kSsmConvTokensPerThread - 1) /
                                     kSsmConvTokensPerThread),
          dim3(kThreads), 0, stream, qkv, qkv_stride, conv_w, conv_state,
          conv_scratch, n_tokens, channels, RollbackRows{}, nullptr, 0);
    } else if (saved_history) {
      hipLaunchKernelGGL((SsmConv4Kernel<true, false>), dim3(Blocks(channels)),
                         dim3(kThreads), 0, stream, qkv, qkv_stride, conv_w,
                         conv_state, conv_scratch, n_tokens, channels,
                         conv_snapshots, nullptr, 0);
    } else if (kernel == kSsmConvTaps) {
      hipLaunchKernelGGL(
          (SsmConv4Kernel<false, false>),
          dim3(Blocks(channels), (n_tokens + kSsmConvTokensPerThread - 1) /
                                     kSsmConvTokensPerThread),
          dim3(kThreads), 0, stream, qkv, qkv_stride, conv_w, conv_state,
          conv_scratch, n_tokens, channels, RollbackRows{}, nullptr, 0);
    } else {
      hipLaunchKernelGGL(SsmConvKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                         stream, qkv, qkv_stride, conv_w, conv_state,
                         conv_scratch, n_tokens, channels, kernel);
    }
  }
  // The rolling state is the last kernel-1 projections: [history ; qkv].
  const auto shift_history = [&] {
    const std::uint32_t hist = kernel - 1;
    const std::size_t hist_count = static_cast<std::size_t>(hist) * channels;
    hipLaunchKernelGGL(HistoryShiftKernel, dim3(Blocks(hist_count)),
                       dim3(kThreads), 0, stream, qkv, qkv_stride, conv_state,
                       conv_scratch + count, n_tokens, channels, hist);
    hipLaunchKernelGGL(CopyKernel, dim3(Blocks(hist_count)), dim3(kThreads), 0,
                       stream, conv_scratch + count, conv_state, hist_count);
  };
  // The fused prefill kernels read z from their first token.
  const auto wait_z = [&] {
    return z_ready == nullptr ||
           hipStreamWaitEvent(stream, z_ready, 0) == hipSuccess;
  };
  const unsigned waves = kThreads / 32;
  if (fused_conv) {
    if (!wait_z())
      return false;
    const auto launch = [&]<typename StateT>() {
      hipLaunchKernelGGL((GdnPrefillConvKernel<StateT>), dim3(v_heads),
                         dim3(kGdnPrefillWaves * 32), 0, stream, qkv,
                         qkv_stride, conv_w, conv_state, alpha_beta, a, dt, z,
                         z_stride, norm_w, static_cast<StateT*>(state), out,
                         n_tokens, k_heads, v_heads, eps, checkpoint);
    };
    if (half_state)
      launch.template operator()<__half>();
    else
      launch.template operator()<float>();
    shift_history();
    return true;
  }
  if (!saved_history) {
    if (conv_snapshots.rows[0] != nullptr && n_tokens > 1) {
      const std::size_t saved =
          static_cast<std::size_t>(n_tokens - 1) * channels;
      hipLaunchKernelGGL(RollingSnapshotKernel,
                         dim3(Blocks(saved * (kernel - 1))), dim3(kThreads), 0,
                         stream, qkv, qkv_stride, conv_state, conv_snapshots,
                         n_tokens - 1, channels, kernel - 1);
    }
    shift_history();
  }
  if (fused_prefill) {
    if (!wait_z())
      return false;
    GdnPassCheckpoints pass_checkpoints;
    if (checkpoint.state != nullptr) {
      pass_checkpoints.state[0] = checkpoint.state;
      pass_checkpoints.tokens[0] = checkpoint.tokens;
      pass_checkpoints.count = 1;
    }
    const auto launch = [&]<GdnOutput kOutput, typename StateT>() {
      hipLaunchKernelGGL((GdnPrefillKernel<kOutput, StateT>), dim3(v_heads),
                         dim3(kGdnPrefillWaves * 32), 0, stream, conv_scratch,
                         alpha_beta, a, dt, z, z_stride, norm_w,
                         static_cast<StateT*>(state), out, out_q8, out_half,
                         out_q8_1_rows, out_half_stride, n_tokens, k_heads,
                         v_heads, eps, pass_checkpoints);
    };
    const auto launch_state = [&]<GdnOutput kOutput>() {
      if (half_state)
        launch.template operator()<kOutput, __half>();
      else
        launch.template operator()<kOutput, float>();
    };
    if (out_q8 != nullptr)
      launch_state.template operator()<GdnOutput::kQ8>();
    else if (out_half != nullptr)
      launch_state.template operator()<GdnOutput::kHalf>();
    else if (out_q8_1_rows != nullptr)
      launch_state.template operator()<GdnOutput::kF32Q8_1>();
    else
      launch_state.template operator()<GdnOutput::kF32>();
    return true;
  }
  if (fused_decode) {
    if (!wait_z())
      return false;
    const std::uint32_t blocks = channels / kThreads +
                                 (n_tokens * k_heads + waves - 1) / waves +
                                 v_heads * (kGdnDim * kGdnLanes / kThreads) +
                                 (n_tokens * v_heads + waves - 1) / waves;
    const auto launch =
        [&]<WeightType type, unsigned tokens, typename StateT>() {
          hipLaunchKernelGGL(
              (GdnDecodeFusedKernel<type, tokens, StateT>),
              dim3(blocks +
                   (tokens != 0 ? (2 * v_heads + waves - 1) / waves : 0)),
              dim3(kThreads), 0, stream, projection.w, projection.x,
              projection.k, projection.out, qkv, qkv_stride, z, z_stride,
              alpha_beta, conv_w, a, dt, norm_w, conv_state, conv_scratch, qn,
              kn, raw, static_cast<StateT*>(state), out, out_q8_1_rows,
              state_snapshots, conv_snapshots, n_tokens, k_heads, v_heads, eps,
              static_cast<GdnFusedState*>(fused_state), chain);
        };
    const auto launch_tokens = [&]<WeightType type, typename StateT>() {
      switch (n_tokens) {
        case 1:
          return launch.template operator()<type, 1, StateT>();
        case 2:
          return launch.template operator()<type, 2, StateT>();
        case 3:
          return launch.template operator()<type, 3, StateT>();
        case 4:
          return launch.template operator()<type, 4, StateT>();
        case 5:
          return launch.template operator()<type, 5, StateT>();
        case 6:
          return launch.template operator()<type, 6, StateT>();
        case 7:
          return launch.template operator()<type, 7, StateT>();
        default:
          return launch.template operator()<type, 8, StateT>();
      }
    };
    const auto launch_state = [&]<typename StateT>() {
      if (!fused_projection)
        return launch.template operator()<WeightType::kF32, 0, StateT>();
      switch (projection.type) {
        case WeightType::kF16:
          return launch_tokens.template operator()<WeightType::kF16, StateT>();
        case WeightType::kBF16:
          return launch_tokens.template operator()<WeightType::kBF16, StateT>();
        default:
          return launch_tokens.template operator()<WeightType::kF32, StateT>();
      }
    };
    if (half_state)
      launch_state.template operator()<__half>();
    else
      launch_state.template operator()<float>();
    if (fused_route != nullptr)
      *fused_route = true;
    return true;
  }
  hipLaunchKernelGGL(GdnPrepKernel<false>,
                     dim3((n_tokens * k_heads + waves - 1) / waves),
                     dim3(kThreads), 0, stream, conv_scratch, qn, kn,
                     n_tokens * k_heads, k_heads, channels, eps, nullptr, 0);
  const auto launch = [&]<typename StateT>() {
    hipLaunchKernelGGL(
        (GdnKernel<false, StateT>), dim3(v_heads, kGdnDim / kGdnRowsPerBlock),
        dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream, conv_scratch, qn, kn,
        alpha_beta, a, dt, static_cast<StateT*>(state), raw, state_snapshots,
        n_tokens, k_heads, v_heads, nullptr, 0, checkpoint, chain);
  };
  if (half_state)
    launch.template operator()<__half>();
  else
    launch.template operator()<float>();
  if (!wait_z())
    return false;
  hipLaunchKernelGGL(
      GdnEpilogueKernel<false>, dim3((n_tokens * v_heads + waves - 1) / waves),
      dim3(kThreads), 0, stream, raw, z, z_stride, norm_w, out, out_q8,
      out_half, n_tokens * v_heads, v_heads, eps, nullptr, 0, out_q8_1_rows,
      out_half_stride, rotate ? *out_slabs : Exl3InputSlabs{});
  return true;
}

bool GatedDeltaNetBatch(const GdnBatchItem* items, std::uint32_t count,
                        std::uint32_t max_tokens, std::uint32_t active,
                        std::uint32_t qkv_stride, std::uint32_t z_stride,
                        const float* conv_w, const float* a, const float* dt,
                        const float* norm_w, std::uint32_t k_heads,
                        std::uint32_t v_heads, float eps, hipStream_t stream,
                        bool stable_conv, GdnStateFormat state_format) {
  if (items == nullptr || count == 0 || count > 8 || max_tokens == 0 ||
      max_tokens > kSsmConvTokensPerThread)
    return false;
  const auto channels = (2 * k_heads + v_heads) * kGdnDim;
  constexpr auto waves = kThreads / 32;
  const auto conv = stable_conv ? SsmConv4Kernel<true, true, true>
                                : SsmConv4Kernel<true, true, false>;
  hipLaunchKernelGGL(conv, dim3(Blocks(channels), 1, count), dim3(kThreads), 0,
                     stream, nullptr, qkv_stride, conv_w, nullptr, nullptr,
                     max_tokens, channels, RollbackRows{}, items, active);
  hipLaunchKernelGGL(GdnPrepKernel<true>,
                     dim3((max_tokens * k_heads + waves - 1) / waves, 1, count),
                     dim3(kThreads), 0, stream, nullptr, nullptr, nullptr,
                     max_tokens * k_heads, k_heads, channels, eps, items,
                     active);
  const auto launch = [&]<typename StateT>() {
    hipLaunchKernelGGL((GdnKernel<true, StateT>),
                       dim3(v_heads, kGdnDim / kGdnRowsPerBlock, count),
                       dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream, nullptr,
                       nullptr, nullptr, nullptr, a, dt,
                       static_cast<StateT*>(nullptr), nullptr, RollbackRows{},
                       max_tokens, k_heads, v_heads, items, active,
                       GdnCheckpoint{}, GdnChain{});
  };
  if (state_format == GdnStateFormat::kFp16)
    launch.template operator()<__half>();
  else
    launch.template operator()<float>();
  hipLaunchKernelGGL(GdnEpilogueKernel<true>,
                     dim3((max_tokens * v_heads + waves - 1) / waves, 1, count),
                     dim3(kThreads), 0, stream, nullptr, nullptr, z_stride,
                     norm_w, nullptr, nullptr, nullptr, max_tokens * v_heads,
                     v_heads, eps, items, active, nullptr);
  return hipGetLastError() == hipSuccess;
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kCodeObject{PleGateKernel};

}  // namespace gufo::models::qwen4exp::rocm
