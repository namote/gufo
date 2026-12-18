#include <cassert>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "src/kernels/rocm/gemm/fp32_projection.hpp"
#include "src/kernels/rocm/recurrent/conv.hpp"
#include "src/kernels/rocm/recurrent/delta_chunks.hpp"
#include "src/kernels/rocm/recurrent/gates.hpp"
#include "src/kernels/rocm/recurrent/gdn.hpp"
#include "src/kernels/rocm/recurrent/head_gate.hpp"
#include "src/kernels/rocm/recurrent/history.hpp"
#include "src/kernels/rocm/recurrent/rule.hpp"
#include "src/kernels/rocm/recurrent/ssm.hpp"
#include "src/kernels/rocm/recurrent/state.hpp"
#include "src/kernels/rocm/w8a8/row_q8.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::recurrent {

namespace {
using attention::Blocks;
using attention::FusedClear;
using attention::FusedDone;
using attention::FusedWait;
using attention::kThreads;
using attention::ProjectDot;
using attention::SigmoidF;
using w8a8::Materialize;
using w8a8::QuantizeQ8_1Lane;

// One thread owns all the history and retained prefixes of its channel.
__global__ void HistoryShiftKernel(const float* input, unsigned stride,
                                   const float* history, float* output,
                                   unsigned tokens, unsigned channels,
                                   unsigned depth, RollbackRows snapshots) {
  const auto c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels)
    return;
  if (snapshots.At(0)) {
    for (unsigned t = 1; t < tokens; ++t)
      StoreHistory(input + c, stride, history + c, snapshots.At(t - 1) + c,
                   channels, depth, t);
  }
  StoreHistory(input + c, stride, history + c, output + c, channels, depth,
               tokens);
}

/// L2-normalizes the convolved q and keys of one (token, key head) into the
/// packed [t][kh][keys] and [t][kh][step][keys] buffers the recurrence
/// streams from, so the serial loop carries no block-wide reductions. One
/// wave per (token, head) row. Every key width is one stripe (GdnHeadShape).
constexpr unsigned kGdnDim = kDeltaHeadTile;

/// GdnPrepKernel's normalization of one q or k head row for one lane of a
/// wave32: v holds elements r * 32 + lane on entry and the scaled values on
/// return. Every step is pinned to the sequence the original kernel
/// compiled to under fast-math (product, then FMA chain, butterfly sum
/// whose last step adds eps to the partner first, rsqrt, product).
/// Normalizing inside GdnKernel instead did not keep these bits: chunked
/// decode calls and prefill checkpoints then differed in the last ulp.
__device__ __forceinline__ void GdnNormalizeRow(float (&v)[kGdnDim / 32],
                                                float eps) {
  float s = Materialize(v[0] * v[0]);
#pragma unroll
  for (std::uint32_t r = 1; r < kGdnDim / 32; ++r)
    s = Materialize(__builtin_fmaf(v[r], v[r], s));
#pragma unroll
  for (int offset = 16; offset > 1; offset >>= 1)
    s = Materialize(s + XorLane(s, offset));
  s = Materialize(Materialize(eps + XorLane(s, 1)) + s);
  s = Materialize(rsqrtf(s));
#pragma unroll
  for (std::uint32_t r = 0; r < kGdnDim / 32; ++r)
    v[r] = Materialize(v[r] * s);
}

__device__ __forceinline__ void PrepareQkRow(const float* conv_out, float* qn,
                                             float* kn, unsigned row,
                                             unsigned k_heads,
                                             unsigned channels, unsigned steps,
                                             float eps) {
  constexpr unsigned d = kGdnDim;
  const unsigned lane = threadIdx.x % warpSize;
  const std::uint32_t t = row / k_heads;
  const std::uint32_t kh = row % k_heads;
  const float* conv = conv_out + static_cast<std::size_t>(t) * channels;
  const float* keys = conv + (k_heads + kh * steps) * d;
  const std::uint32_t per_lane = d / warpSize;
  float qv[d / 32];
  float kv[d / 32];
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    qv[r] = conv[kh * d + i];
    kv[r] = keys[i];
  }
  GdnNormalizeRow(qv, eps);
  GdnNormalizeRow(kv, eps);
  float* q_out = qn + static_cast<std::size_t>(row) * d;
  float* k_out = kn + static_cast<std::size_t>(row) * steps * d;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    q_out[i] = qv[r];
    k_out[i] = kv[r];
  }
  // The later delta steps' keys of a Gated DeltaProduct head.
  for (std::uint32_t s = 1; s < steps; ++s) {
#pragma unroll
    for (std::uint32_t r = 0; r < per_lane; ++r)
      kv[r] = keys[s * d + r * warpSize + lane];
    GdnNormalizeRow(kv, eps);
#pragma unroll
    for (std::uint32_t r = 0; r < per_lane; ++r)
      k_out[s * d + r * warpSize + lane] = kv[r];
  }
}

template<bool kBatch>
__global__ void GdnPrepKernel(const float* conv_out, float* qn, float* kn,
                              std::uint32_t n_rows, std::uint32_t k_heads,
                              std::uint32_t channels, std::uint32_t steps,
                              float eps, const GdnBatchItem* batch,
                              std::uint32_t active) {
  if constexpr (kBatch) {
    if ((active & (1U << blockIdx.z)) == 0)
      return;
    const auto& item = batch[blockIdx.z];
    conv_out = item.conv_scratch;
    qn = item.qn;
    kn = item.kn;
    n_rows = item.n_tokens * k_heads;
  }
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= n_rows) {
    return;
  }
  PrepareQkRow(conv_out, qn, kn, row, k_heads, channels, steps, eps);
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
                                            const GdnRecordLayout& layout) {
  return t + 1 == n && t != 0 ? rows.At(0) + layout.Floats() : rows.At(t);
}

/// An FP16 state's rounding on store (StoreRecurrentState4), as the float the
/// next load would return.
__device__ __forceinline__ float GdnHalfRound(float x) {
  return __half2float(
      __float2half_rn(::gufo::hip::detail::SaturateRecurrentHalf(x)));
}

/// Replay a stored rank-one correction with the same F32 arithmetic as
/// the forward pass, before the selected storage rounding boundary: the
/// token's first step decays the state, its later steps do not.
__device__ __forceinline__ float GdnReplayElement(float value, float decay,
                                                  float beta, float error,
                                                  float key) {
  const DeltaRule rule{decay, beta};
  return rule.Correct(rule.DecayState(value), key, rule.Gain(error));
}
__device__ __forceinline__ float GdnReplayStep(float value, float beta,
                                               float error, float key) {
  const DeltaRule rule{1.0F, beta};
  return rule.Correct(value, key, rule.Gain(error));
}

/// The chained rows of GdnChainWords `w` applied to one lane's slice of a
/// state row (GdnKernel's mapping: head h, key head kh, row j, elements i0
/// onwards), with an FP16 state's roundings where `w.round` marks them.
template<typename StateT>
__device__ __forceinline__ void GdnReplayChain(
    float (&row)[kGdnDim / kGdnLanes], const GdnChainWords& w,
    const float* ring, std::uint32_t h, std::uint32_t kh, std::uint32_t j,
    std::uint32_t i0, std::uint32_t steps, const GdnRecordLayout& layout) {
  constexpr std::uint32_t slice = kGdnDim / kGdnLanes;
  const std::size_t row_floats = layout.Floats();
  for (std::uint32_t t = 0; t < w.rows; ++t) {
    const std::uint32_t slot = (w.start + t) % kGdnChainSlots;
    const float* update = ring + slot * row_floats;
    const float decay = update[layout.Decay(h)];
    const float beta = update[layout.Beta(h, 0)];
    const float error = update[layout.Error(h, 0, j)];
    const float* key = update + layout.Key(kh, 0) + i0;
#pragma unroll
    for (std::uint32_t i = 0; i < slice; ++i)
      row[i] = GdnReplayElement(row[i], decay, beta, error, key[i]);
    for (std::uint32_t s = 1; s < steps; ++s) {
      const float beta_s = update[layout.Beta(h, s)];
      const float error_s = update[layout.Error(h, s, j)];
      const float* key_s = update + layout.Key(kh, s) + i0;
#pragma unroll
      for (std::uint32_t i = 0; i < slice; ++i)
        row[i] = GdnReplayStep(row[i], beta_s, error_s, key_s[i]);
    }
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
                                              const GdnRecordLayout& layout) {
  return chain.ring + std::size_t{(w.start + w.rows + t) % kGdnChainSlots} *
                          layout.Floats();
}

/// One delta step of a four-lane state row, shared by the ordinary and fused
/// producer: a token's first step decays the row, its last reads S q.
template<unsigned slice>
__device__ __forceinline__ float UpdateGatedRow(float (&row)[slice],
                                                const float* q, float vv,
                                                float decay, float b,
                                                const float (&kr)[slice],
                                                float& error, bool first,
                                                bool last) {
#pragma clang fp reassociate(off) contract(off)
  float u = 0.0f;
  const DeltaRule rule{decay, b};
#pragma unroll
  for (std::uint32_t i = 0; i < slice; ++i) {
    if (first)
      row[i] = rule.DecayState(row[i]);
    u = __builtin_fmaf(row[i], kr[i], u);
  }
  error = rule.Error(vv, WaveSum<kGdnLanes>(u));
  const float gain = rule.Gain(error);
  float acc = 0.0f;
#pragma unroll
  for (std::uint32_t i = 0; i < slice; ++i) {
    row[i] = rule.Correct(row[i], kr[i], gain);
    if (last)
      acc = __builtin_fmaf(row[i], q[i], acc);
  }
  return last ? WaveSum<kGdnLanes>(acc) : 0.0f;
}

/// `gates(t, 0)` returns token t's decay of head h (Decay) and `gates(t, 1 +
/// s)` its step-s beta (Beta). `prologue` runs once the state row's loads are
/// issued, before any chain replay, so its own reads overlap them. `kSteps`
/// fixes the delta steps per token at compile time (0: `layout.steps`).
template<bool StreamStore, unsigned kSteps, typename StateT, class Prologue,
         class WaitForRows, class Gates, class Publish>
__device__ __forceinline__ void AdvanceStateRow(
    const float* conv_out, const float* qn, const float* kn, StateT* state,
    float* raw, RollbackRows snapshots, unsigned n_tokens,
    const GdnRecordLayout& layout, unsigned h, unsigned j,
    GdnCheckpoint checkpoint, GdnChain chain, Prologue prologue,
    WaitForRows wait_for_rows, Gates gates, Publish publish) {
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t slice = d / kGdnLanes;
  const std::uint32_t steps = kSteps ? kSteps : layout.steps;
  const std::uint32_t k_heads = layout.k_heads, v_heads = layout.v_heads;
  const std::uint32_t values = layout.values;
  const std::uint32_t kh = h % k_heads;
  const std::uint32_t lane = threadIdx.x % kGdnLanes;
  const std::uint32_t i0 = lane * slice;
  const std::uint32_t channels =
      (1 + steps) * k_heads * d + steps * v_heads * values;
  StateT* S = state + (static_cast<std::size_t>(h) * values + j) * d + i0;
  float row[slice];
  static_assert(slice % 4 == 0);
#pragma unroll
  for (std::uint32_t i = 0; i < slice; i += 4) {
    const float4 v = ::gufo::hip::detail::LoadRecurrentState4(S, i / 4);
    row[i] = v.x;
    row[i + 1] = v.y;
    row[i + 2] = v.z;
    row[i + 3] = v.w;
  }
  // A wide verification's last segment (chain.store_to) stores its end
  // state elsewhere; everything else stores in place.
  StateT* const O = chain.store_to != nullptr
                        ? static_cast<StateT*>(chain.store_to) + (S - state)
                        : S;
  const auto store_state = [&](StateT* dest) {
#pragma unroll
    for (unsigned i = 0; i < slice; i += 4) {
      if constexpr (StreamStore && std::is_same_v<StateT, float>) {
#pragma unroll
        for (unsigned c = 0; c < 4; ++c)
          __builtin_nontemporal_store(row[i + c], dest + i + c);
      } else if constexpr (StreamStore) {
        auto* words = reinterpret_cast<unsigned*>(dest + i);
#pragma unroll
        for (unsigned c = 0; c < 2; ++c) {
          const auto half = ::gufo::hip::detail::SaturatedRecurrentHalf2(
              row[i + 2 * c], row[i + 2 * c + 1]);
          __builtin_nontemporal_store(__builtin_bit_cast(unsigned, half),
                                      words + c);
        }
      } else {
        ::gufo::hip::detail::StoreRecurrentState4(
            dest, i / 4, {row[i], row[i + 1], row[i + 2], row[i + 3]});
      }
    }
  };
  prologue();
  // A chained state (GdnChainWords): replay the rows the state in memory
  // lacks, and store the result only when the host flushes the chain.
  const bool chained = chain.words != nullptr && chain.ring != nullptr;
  GdnChainWords words{};
  if (chained) {
    words = *chain.words;
    GdnReplayChain<StateT>(row, words, chain.ring, h, kh, j, i0, steps, layout);
    if (words.flush != 0)
      store_state(O);
  }
  const float q_scale = rsqrtf(static_cast<float>(d));
  // The fused scheduler overlaps the loads and chain replay above with
  // convolution/projection, then acquires their writes before reading a row.
  wait_for_rows();
  const bool deferred = !chained && snapshots.At(0) != nullptr && n_tokens > 1;
  // Step s's update in the records' layout (GdnRecordLayout).
  const auto record = [&](float* snap, std::uint32_t s, const float(&kr)[slice],
                          float decay, float b, float error) {
    if (j == 0 && h < k_heads) {
#pragma unroll
      for (std::uint32_t i = 0; i < slice; ++i)
        snap[layout.Key(h, s) + i0 + i] = kr[i];
    }
    if (lane == 0) {
      if (j == 0) {
        if (s == 0)
          snap[layout.Decay(h)] = decay;
        snap[layout.Beta(h, s)] = b;
      }
      snap[layout.Error(h, s, j)] = error;
    }
  };
  // Keep the token body shared by the first token and the continuation.
#pragma clang loop unroll(disable)
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const float* q = qn + (static_cast<std::size_t>(t) * k_heads + kh) * d + i0;
    const float* k =
        kn + (static_cast<std::size_t>(t) * k_heads + kh) * steps * d + i0;
    const float* v = conv_out + static_cast<std::size_t>(t) * channels +
                     (1 + steps) * k_heads * d + h * steps * values + j;
    // A chained pass's update rows go to the ring, in the records' layout.
    float* snap = nullptr;
    if (deferred || chained)
      snap = chained ? GdnChainRow(chain, words, t, layout)
                     : GdnRecord(snapshots, t, n_tokens, layout);
    const float decay = gates(t, 0);
    float kr[slice], error, b, acc = 0.0f;
    // The earlier delta steps of a Gated DeltaProduct token; the last step
    // reads the output and leaves its record to the end of the token.
    for (std::uint32_t s = 0; s + 1 < steps; ++s) {
      const float vv = v[s * values];
      b = gates(t, 1 + s);
      __builtin_memcpy(kr, k + s * d, sizeof(kr));
      __builtin_amdgcn_sched_barrier(0);
      UpdateGatedRow(row, q, vv, decay, b, kr, error, s == 0, false);
      if (snap)
        record(snap, s, kr, decay, b, error);
    }
    const std::uint32_t last = steps - 1;
    const float vv = v[last * values];
    b = gates(t, steps);
    __builtin_memcpy(kr, k + last * d, sizeof(kr));
    __builtin_amdgcn_sched_barrier(0);
    acc = UpdateGatedRow(row, q, vv, decay, b, kr, error, last == 0, true);
    if (lane == 0) {
      raw[static_cast<std::size_t>(t) * v_heads * values + h * values + j] =
          acc * q_scale;
    }
    if (checkpoint.state && t + 1 == checkpoint.tokens)
      store_state(static_cast<StateT*>(checkpoint.state) + (S - state));
    if (snap)
      record(snap, last, kr, decay, b, error);
  }
  // A speculative batch keeps the state it started from; RestoreGdnState
  // commits the accepted prefix from the records (no 3 MB/layer snapshot).
  // A chained pass leaves its rows to the next one. A wide verification's
  // inner segment (chain.store) stores its end state as well.
  publish();
  if ((deferred && !chain.store) || chained)
    return;
  store_state(O);
}

template<bool kBatch, typename StateT = float, unsigned kSteps = 1>
__launch_bounds__(kGdnRowsPerBlock* kGdnLanes) __global__
    void GdnKernel(const float* conv_out, const float* qn, const float* kn,
                   const float* alpha_beta, const float* a, const float* dt,
                   StateT* state, float* raw, RollbackRows snapshots,
                   std::uint32_t n_tokens, GdnRecordLayout layout,
                   const GdnBatchItem* batch, std::uint32_t active,
                   GdnCheckpoint checkpoint, GdnChain chain) {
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
    snapshots = item.state_snapshots;
    // Packed lanes use their own rollback rows. Make the absence of serial
    // checkpoints and chains visible to the compiler across the launch.
    checkpoint = {};
    chain = {};
  }
  const unsigned j = blockIdx.y * kGdnRowsPerBlock + threadIdx.x / kGdnLanes;
  const unsigned h = blockIdx.x;
  const float a_h = a[h];
  const float dt_h = dt[h];
  const std::uint32_t steps = kSteps ? kSteps : layout.steps;
  const std::uint32_t v_heads = layout.v_heads;
  const auto gates = [&](unsigned t, unsigned m) {
    const float* row = alpha_beta + std::size_t{t} * (1 + steps) * v_heads;
    return m == 0 ? Decay(row[h], a_h, dt_h)
                  : Beta(row[v_heads + h * steps + m - 1]);
  };
  AdvanceStateRow<false, kSteps>(conv_out, qn, kn, state, raw, snapshots,
                                 n_tokens, layout, h, j, checkpoint, chain,
                                 [] {}, [] {}, gates, [] {});
}

// A wave replays one 128-key state row. Its lanes share the gates and
// errors, each updating four adjacent keys in the original token and step
// order.
__device__ __forceinline__ void ReplayGdnState4(float (&value)[4],
                                                const float* update,
                                                const GdnRecordLayout& layout,
                                                std::size_t q) {
  constexpr unsigned d = kGdnDim;
  static_assert(d == 32 * 4);
  const std::size_t row = q / (d / 4);
  const auto h = static_cast<unsigned>(row / layout.values);
  const auto j = static_cast<unsigned>(row % layout.values);
  const unsigned kh = h % layout.k_heads, quad = q % (d / 4) * 4;
  const float decay = update[layout.Decay(h)];
  const float beta = update[layout.Beta(h, 0)];
  const float error = update[layout.Error(h, 0, j)];
  const float* key = update + layout.Key(kh, 0) + quad;
#pragma unroll
  for (unsigned e = 0; e < 4; ++e)
    value[e] = GdnReplayElement(value[e], decay, beta, error, key[e]);
  for (std::uint32_t s = 1; s < layout.steps; ++s) {
    const float beta_s = update[layout.Beta(h, s)];
    const float error_s = update[layout.Error(h, s, j)];
    const float* key_s = update + layout.Key(kh, s) + quad;
#pragma unroll
    for (unsigned e = 0; e < 4; ++e)
      value[e] = GdnReplayStep(value[e], beta_s, error_s, key_s[e]);
  }
}

template<typename StateT>
__device__ __forceinline__ void RestoreGdnState4(
    StateT* state, const StateT* src, const RollbackRows& snapshots,
    std::uint32_t keep, std::uint32_t n, const GdnRecordLayout& layout,
    std::size_t q) {
  if (!keep) {
    // Preserve even FP16 infinities without a saturating store.
    if (src && src != state)
      __builtin_memcpy(state + 4 * q, src + 4 * q, 4 * sizeof(StateT));
    return;
  }
  // Restore also accepts scalar-aligned snapshot slices.
  alignas(float4) StateT packed[4];
  __builtin_memcpy(packed, (src ? src : state) + 4 * q, sizeof(packed));
  const auto base = ::gufo::hip::detail::LoadRecurrentState4(packed, 0);
  float value[4] = {base.x, base.y, base.z, base.w};
  for (std::uint32_t t = 0; t < keep; ++t)
    ReplayGdnState4(value, GdnRecord(snapshots, t, n, layout), layout, q);
  ::gufo::hip::detail::StoreRecurrentState4(
      packed, 0, {value[0], value[1], value[2], value[3]});
  __builtin_memcpy(state + 4 * q, packed, sizeof(packed));
}

__host__ __device__ constexpr std::size_t GdnStateQuads(
    const GdnRecordLayout& layout) {
  return std::size_t{layout.v_heads} * layout.values * kGdnDim / 4;
}

/// Every layer's RestoreGdnState and convolution history copy in one launch:
/// grid row y is layer y; its threads cover the state, then the history.
template<typename StateT, class Layers>
__global__ void RestoreGdnLayersKernel(Layers layers, std::uint32_t keep,
                                       std::uint32_t n, GdnRecordLayout layout,
                                       std::size_t conv_elems) {
  const std::size_t states = GdnStateQuads(layout);
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const auto& layer = [&]() -> const GdnRestoreLayer& {
    if constexpr (std::is_pointer_v<Layers>)
      return layers[blockIdx.y];
    else
      return layers;
  }();
  if (i < states) {
    RestoreGdnState4(static_cast<StateT*>(layer.state),
                     static_cast<const StateT*>(layer.src), layer.rows, keep, n,
                     layout, i);
    return;
  }
  const std::size_t c = i - states;
  if (layer.conv_src != nullptr && c < conv_elems)
    layer.conv[c] = layer.conv_src[c];
}

/// One (token, head) row's output in the gated F32 layout: per-head RMSNorm
/// of the raw attention row and the output gate (`math`; its gate stride is
/// the z row stride), one wave per row, values[r] holding element
/// r * 32 + lane. Head `head`'s norm weights start at norm_w + head *
/// math.weight_stride.
template<unsigned kValues>
__device__ __forceinline__ void GdnHeadRow(float (&values)[kValues],
                                           const float* raw, const float* z,
                                           const float* norm_w,
                                           std::size_t row,
                                           std::uint32_t v_heads,
                                           std::uint32_t width,
                                           const HeadGate& math) {
  const std::size_t head = row % v_heads;
  const float* zrow =
      z ? z + (row / v_heads) * math.gate_stride + head * width : nullptr;
  GatedHeadValues(values, raw + row * width,
                  norm_w ? norm_w + head * math.weight_stride : nullptr, zrow,
                  width, threadIdx.x % warpSize, math.epsilon, math.activation,
                  true, math.order);
}

/// Per-head RMSNorm of the raw attention rows and the output gate
/// (GdnHeadRow), one wave per (token, head) row of `width` values.
/// A non-null `out_q8` receives the row quantized into the tiled Q8 layout
/// of the ssm_out projection (K = v_heads * width) in place of the F32 row:
/// each wave-wide slice of 32 lanes is one K block. Otherwise a non-null
/// `out_q8_1` also receives the F32 rows' unpadded Q8_1 rows. Non-empty
/// `slabs` (F32 rows only; width 128, k == v_heads * width) also receive
/// each token's F32 row rotated for the EXL3 output projection.
template<bool kBatch>
__global__ void GdnEpilogueKernel(const float* raw, const float* z,
                                  const float* norm_w, float* out, void* out_q8,
                                  std::uint32_t n_rows, std::uint32_t v_heads,
                                  std::uint32_t width, HeadGate math,
                                  const GdnBatchItem* batch,
                                  std::uint32_t active, void* out_q8_1,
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
  float values[d / 32];
  GdnHeadRow(values, raw, z, norm_w, row, v_heads, width, math);
  if (out_q8 == nullptr) {
#pragma unroll
    for (std::uint32_t r = 0; r < d / 32; ++r) {
      if (r * warpSize >= width)
        break;
      const auto i = r * warpSize + lane;
      out[row * width + i] = values[r];
      if (out_q8_1)
        QuantizeQ8_1Lane(values[r], out_q8_1, row * width + i);
    }
    if constexpr (!kBatch) {
      if (slabs.count != 0) {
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
  const std::size_t num_blocks = (static_cast<std::size_t>(v_heads) * width) / 32;
#pragma unroll
  for (std::uint32_t r = 0; r < d / 32; ++r) {
    if (r * warpSize >= width)
      break;
    const float n = values[r];
    const std::size_t kb = ((head * width) + (r * warpSize)) / 32;
    ::gufo::hip::StoreQ8PayloadLane(out_q8, num_blocks, tok, kb, lane,
                                    ::gufo::hip::QuantizeQ8WaveLane(n));
  }
}

/// Causal conv over the chunk with the rolling state, SiLU applied.
__global__ void SsmConvKernel(const float* qkv, std::uint32_t qkv_stride,
                              const float* w, const float* conv_state,
                              float* out, std::uint32_t n_tokens,
                              std::uint32_t channels, std::uint32_t kernel,
                              std::uint32_t dilation) {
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
    const float v = src_t >= 0
                        ? qkv[static_cast<std::size_t>(src_t) * qkv_stride + c]
                        : conv_state[static_cast<std::size_t>(
                                         (kernel - 1) * dilation + src_t) *
                                         channels +
                                     c];
    acc += w[static_cast<std::size_t>(c) * kernel + k] * v;
  }
  out[idx] = acc * SigmoidF(acc);
}

// Each active request owns its history and rollback pointer table.
struct BatchConvRows {
  const GdnBatchItem* items;
  unsigned active, stride, channels;
  __device__ hip::recurrent::ConvRows operator()(unsigned index) const {
    if (!(active & (1U << index)))
      return {};
    const auto& item = items[index];
    return {item.qkv,
            item.conv_state,
            item.conv_scratch,
            item.conv_state,
            item.n_tokens,
            channels,
            stride,
            channels,
            false,
            item.conv_snapshots.At(0) ? item.conv_snapshots.device : nullptr};
  }
};

/// Counters of GdnDecodeFusedKernel, zero between launches.
struct GdnFusedState {
  unsigned done[2];  ///< convolution (with the norms), recurrence blocks done
  unsigned exited;   ///< epilogue blocks finished
};

/// The rows the projection-tiled convolution leaves for its consumer: the
/// first kSsmConvTaps - 1 rows of every tile after the first, whose windows
/// reach into the previous tile, convolved from the projected rows `qkv`
/// with the tile's operand order (the row-split prefill's boundary rows).
/// grid (channel blocks, tiles after the first, kSsmConvTaps - 1).
__global__ void ConvBoundaryKernel(const float* qkv, std::uint32_t qkv_stride,
                                   const float* conv_w, float* conv_out,
                                   std::uint32_t n_tokens,
                                   std::uint32_t channels) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t pos =
      (blockIdx.y + 1) * kSsmProjectionTileTokens + blockIdx.z;
  if (c >= channels || pos >= n_tokens)
    return;
  const auto x = [&](std::uint32_t age) {
    return qkv[std::size_t{pos - age} * qkv_stride + c];
  };
  const float4 taps = *reinterpret_cast<const float4*>(conv_w + c * 4);
  conv_out[std::size_t{pos} * channels + c] =
      Conv4Value<false>(taps, x(3), x(2), x(1), x(0));
}

/// Fused one-tile decode scheduler (upstream #1459). Two producer ranges
/// and the epilogue: the convolution blocks also normalize their own Q/K
/// head rows from LDS (no norm range); the recurrence blocks load their
/// state rows, compute their head's gates (and alpha/beta projection rows)
/// once per block and replay any chain while the convolution runs, then
/// advance the state; the epilogue gates the result. Blocks dispatch in
/// index order so a waiting range cannot occupy the slots needed by an
/// earlier range. Non-temporal state stores reduce dirty cache evictions
/// during the next layer's expert reads. `kSteps` 0 takes the delta steps
/// per token from `layout` and its gates from dynamic LDS
/// (GdnFusedGateBytes).
template<WeightType ab_type, unsigned ab_tokens, typename StateT,
         unsigned kSteps>
__launch_bounds__(kThreads) __global__ void GdnDecodeFusedKernel(
    const void* ab_w, const float* ab_x, std::uint32_t ab_k, float* ab_out,
    const float* qkv, std::uint32_t qkv_stride, const float* z,
    const float* alpha_beta, const float* conv_w, const float* a,
    const float* dt, const float* norm_w, float* conv_state, float* conv_out,
    float* qn, float* kn, float* raw, StateT* state, float* out,
    void* out_q8_1, RollbackRows state_snapshots, RollbackRows conv_snapshots,
    std::uint32_t tokens, GdnRecordLayout layout, float eps, HeadGate math,
    GdnFusedState* st, GdnChain chain) {
  const auto n_tokens = ab_tokens ? ab_tokens : tokens;
  constexpr std::uint32_t d = kGdnDim;
  constexpr std::uint32_t kWaves = kThreads / 32;
  const std::uint32_t steps = kSteps ? kSteps : layout.steps;
  const std::uint32_t k_heads = layout.k_heads, v_heads = layout.v_heads;
  const std::uint32_t values = layout.values;
  const std::uint32_t blocks_per_head = values * kGdnLanes / kThreads;
  const std::uint32_t channels =
      (1 + steps) * k_heads * d + steps * v_heads * values;
  const std::uint32_t conv_blocks = channels / kThreads;
  const std::uint32_t gdn_blocks = v_heads * blocks_per_head;
  const std::uint32_t epilogue_blocks =
      (n_tokens * v_heads + kWaves - 1) / kWaves;
  std::uint32_t block = blockIdx.x;
  if (block < conv_blocks) {
    const ConvRows rows{
        qkv,        conv_state,
        conv_out,   conv_state,
        n_tokens,   channels,
        qkv_stride, channels,
        false,      conv_snapshots.At(0) ? conv_snapshots.device : nullptr};
    constexpr unsigned kTile = ab_tokens ? ab_tokens : kRecurrentTileRows;
    __shared__ float tile[kTile * kThreads];
    ConvolveChannel<false, kTile>(
        rows, conv_w, block * kThreads + threadIdx.x, 0, n_tokens, tile);
    __syncthreads();
    // GdnPrepKernel's rows of this block's q/key heads (d channels each),
    // one wave per (token, head), read from the tile.
    static_assert(kThreads % d == 0);
    constexpr std::uint32_t kHeads = kThreads / d;
    for (std::uint32_t r = threadIdx.x / warpSize; r < n_tokens * kHeads;
         r += kWaves) {
      const std::uint32_t t = r / kHeads;
      const std::uint32_t local = r % kHeads;
      const std::uint32_t head = block * kHeads + local;
      if (head >= (1 + steps) * k_heads)
        continue;
      float v[d / 32];
#pragma unroll
      for (std::uint32_t i = 0; i < d / 32; ++i)
        v[i] = tile[t * kThreads + local * d + i * warpSize +
                    threadIdx.x % warpSize];
      GdnNormalizeRow(v, eps);
      float* dest =
          head < k_heads
              ? qn + (std::size_t{t} * k_heads + head) * d
              : kn + (std::size_t{t} * k_heads * steps + head - k_heads) * d;
#pragma unroll
      for (std::uint32_t i = 0; i < d / 32; ++i)
        dest[i * warpSize + threadIdx.x % warpSize] = v[i];
    }
    FusedDone(&st->done[0]);
    return;
  }
  block -= conv_blocks;

  if (block < gdn_blocks) {
    const unsigned h = block / blocks_per_head;
    const unsigned j = (block % blocks_per_head) * (kThreads / kGdnLanes) +
                       threadIdx.x / kGdnLanes;
    // Head h's gates, computed once per block instead of by every lane in
    // the loop: gate i of (1 + steps) * n_tokens (token i / (1 + steps);
    // decay from alpha for the first, the steps' betas after it) by wave
    // i % kWaves, with its projection row when this launch projects
    // alpha/beta. Runs once the state loads are issued, overlapping them and
    // the convolution.
    constexpr unsigned kGateTokens =
        ab_tokens ? ab_tokens : kRecurrentTileRows;
    __shared__ float fixed_gates[kSteps ? (1 + kSteps) * kGateTokens : 1];
    extern __shared__ float step_gates[];
    float* const gates = kSteps ? fixed_gates : step_gates;
    const std::uint32_t per_token = 1 + steps;
    const auto project = [&] {
      for (std::uint32_t i = threadIdx.x / warpSize; i < per_token * n_tokens;
           i += kWaves) {
        const std::uint32_t t = i / per_token, m = i % per_token;
        const std::uint32_t row = m == 0 ? h : v_heads + h * steps + m - 1;
        float value;
        if constexpr (ab_tokens != 0) {
          value = ProjectDot<ab_type>(ab_w, ab_x + std::size_t{t} * ab_k, ab_k,
                                      row);
          if (threadIdx.x % warpSize == 0 && block % blocks_per_head == 0)
            ab_out[std::size_t{t} * per_token * v_heads + row] = value;
        } else {
          value = alpha_beta[t * per_token * v_heads + row];
        }
        if (threadIdx.x % warpSize == 0)
          gates[i] = m == 0 ? Decay(value, a[h], dt[h]) : Beta(value);
      }
    };
    const auto acquire = [&] {
      FusedWait(&st->done[0], conv_blocks);
    };
    AdvanceStateRow<true, kSteps>(
        conv_out, qn, kn, state, raw, state_snapshots, n_tokens, layout, h, j,
        GdnCheckpoint{}, chain, project, acquire,
        [&](unsigned t, unsigned m) { return gates[per_token * t + m]; },
        [&] { FusedDone(&st->done[1]); });
    return;
  }
  block -= gdn_blocks;

  // GdnEpilogueKernel<false>, F32 rows (and their Q8_1 rows).
  FusedWait(&st->done[1], gdn_blocks);
  {
    const std::uint32_t lane = threadIdx.x % warpSize;
    const std::size_t row = block * kWaves + threadIdx.x / warpSize;
    if (row < n_tokens * v_heads) {
      float head_values[d / 32];
      GdnHeadRow(head_values, raw, z, norm_w, row, v_heads, values, math);
#pragma unroll
      for (unsigned r = 0; r < d / 32; ++r) {
        if (r * warpSize >= values)
          break;
        const auto i = r * warpSize + lane;
        const float value = head_values[r];
        out[row * values + i] = value;
        if (out_q8_1 != nullptr)
          QuantizeQ8_1Lane(value, out_q8_1, row * values + i);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(&st->exited, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_AGENT) == epilogue_blocks - 1) {
    FusedClear(&st->done[0]);
    FusedClear(&st->done[1]);
    FusedClear(&st->exited);
  }
}

/// Dynamic LDS of a GdnDecodeFusedKernel<..., 0> launch: the gates of a
/// tile of tokens.
constexpr std::size_t GdnFusedGateBytes(std::uint32_t steps) {
  return std::size_t{1 + steps} * kRecurrentTileRows * sizeof(float);
}

// After the fused decode kernels: code placed ahead of them moved AR by up to
// 0.45 % upstream (instruction cache), so new kernels go here.

/// ApplyGdnChains: grid row y is layer y, four consecutive state elements
/// per thread, GdnReplayElement per row with the FP16 roundings of `round`.
template<typename StateT>
__global__ void ApplyGdnChainsKernel(const GdnChainLayer* layers,
                                     std::uint32_t start, std::uint32_t rows,
                                     std::uint32_t round,
                                     GdnRecordLayout layout) {
  const std::size_t q = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (q >= GdnStateQuads(layout))
    return;
  auto* state = static_cast<StateT*>(layers[blockIdx.y].state);
  const float* ring = layers[blockIdx.y].ring;
  const std::size_t row_floats = layout.Floats();
  const float4 base = ::gufo::hip::detail::LoadRecurrentState4(state, q);
  float value[4] = {base.x, base.y, base.z, base.w};
  for (std::uint32_t t = 0; t < rows; ++t) {
    const std::uint32_t slot = (start + t) % kGdnChainSlots;
    const float* update = ring + slot * row_floats;
    ReplayGdnState4(value, update, layout, q);
    if constexpr (!std::is_same_v<StateT, float>) {
      if (((round >> slot) & 1U) != 0) {
#pragma unroll
        for (std::uint32_t e = 0; e < 4; ++e)
          value[e] = GdnHalfRound(value[e]);
      }
    }
  }
  ::gufo::hip::detail::StoreRecurrentState4(
      state, q, {value[0], value[1], value[2], value[3]});
}

/// CopyGdnHistories: grid row y is layer y.
__global__ void CopyGdnHistoriesKernel(const GdnRestoreLayer* layers,
                                       std::size_t conv_elems) {
  const std::size_t c = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::uint32_t l = blockIdx.y;
  if (layers[l].conv_src != nullptr && c < conv_elems)
    layers[l].conv[c] = layers[l].conv_src[c];
}

}  // namespace

namespace {
/// The heads every recurrent kernel here takes (GdnHeadShape, one step or
/// more); the void launchers refuse others by throwing.
bool GdnHeadsSupported(const GdnHeads& heads) {
  return GdnHeadShape(heads.keys, heads.values) && heads.steps != 0;
}
void RequireGdnHeads(const GdnHeads& heads) {
  if (!GdnHeadsSupported(heads))
    throw std::invalid_argument("unsupported gated delta heads");
}
}  // namespace

void PleConv(const float* in, const float* w, float* history, float* out,
             RollbackRows snapshots, std::uint32_t n_tokens,
             std::uint32_t channels, std::uint32_t kernel,
             std::uint32_t dilation, hipStream_t stream) {
  const std::uint32_t hist = (kernel - 1) * dilation;
  const std::size_t count = static_cast<std::size_t>(n_tokens) * channels;
  hipLaunchKernelGGL(SsmConvKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, in, channels, w, history, out, n_tokens, channels,
                     kernel, dilation);
  HistoryShiftKernel<<<Blocks(channels), kThreads, 0, stream>>>(
      in, channels, history, history, n_tokens, channels, hist, snapshots);
}

void RestoreGdnState(void* state, GdnStateFormat format, RollbackRows snapshots,
                     std::uint32_t keep, std::uint32_t n, std::uint32_t k_heads,
                     std::uint32_t v_heads, const GdnHeads& heads,
                     hipStream_t stream, const void* src) {
  RequireGdnHeads(heads);
  const GdnRestoreLayer layer{state, src, snapshots};
  const GdnRecordLayout layout(k_heads, v_heads, heads);
  const auto blocks = Blocks(GdnStateQuads(layout));
  if (format == GdnStateFormat::kFp16)
    RestoreGdnLayersKernel<__half>
        <<<blocks, 256, 0, stream>>>(layer, keep, n, layout, 0);
  else
    RestoreGdnLayersKernel<float>
        <<<blocks, 256, 0, stream>>>(layer, keep, n, layout, 0);
}

void RestoreGdnLayers(std::span<const GdnRestoreLayer> layers,
                      GdnStateFormat format, std::uint32_t keep,
                      std::uint32_t n, std::uint32_t k_heads,
                      std::uint32_t v_heads, const GdnHeads& heads,
                      std::size_t conv_elems, hipStream_t stream) {
  if (layers.empty())
    return;
  RequireGdnHeads(heads);
  const GdnRecordLayout layout(k_heads, v_heads, heads);
  const auto items = GdnStateQuads(layout) + conv_elems;
  const dim3 grid(static_cast<unsigned>((items + 255) / 256),
                  static_cast<unsigned>(layers.size()));
  if (format == GdnStateFormat::kFp16)
    RestoreGdnLayersKernel<__half><<<grid, 256, 0, stream>>>(
        layers.data(), keep, n, layout, conv_elems);
  else
    RestoreGdnLayersKernel<float><<<grid, 256, 0, stream>>>(
        layers.data(), keep, n, layout, conv_elems);
}

void CopyGdnHistories(std::span<const GdnRestoreLayer> layers,
                      std::size_t conv_elems, hipStream_t stream) {
  if (layers.empty() || conv_elems == 0)
    return;
  const dim3 grid((conv_elems + 255) / 256,
                  static_cast<unsigned>(layers.size()));
  CopyGdnHistoriesKernel<<<grid, 256, 0, stream>>>(layers.data(), conv_elems);
}

bool ApplyGdnChains(std::span<const GdnChainLayer> layers,
                    GdnStateFormat format, std::uint32_t start,
                    std::uint32_t rows, std::uint32_t round,
                    std::uint32_t k_heads, std::uint32_t v_heads,
                    const GdnHeads& heads, hipStream_t stream) {
  if (layers.empty() || rows == 0)
    return true;
  if (rows > kGdnChainSlots || !GdnHeadsSupported(heads))
    return false;
  const GdnRecordLayout layout(k_heads, v_heads, heads);
  const auto items = GdnStateQuads(layout);
  const dim3 grid(static_cast<unsigned>((items + 255) / 256),
                  static_cast<unsigned>(layers.size()));
  if (format == GdnStateFormat::kFp16)
    ApplyGdnChainsKernel<__half><<<grid, 256, 0, stream>>>(
        layers.data(), start % kGdnChainSlots, rows, round, layout);
  else
    ApplyGdnChainsKernel<float><<<grid, 256, 0, stream>>>(
        layers.data(), start % kGdnChainSlots, rows, round, layout);
  return true;
}

void HistoryPrefix(const float* in, std::uint32_t stride, const float* history,
                   float* destination, std::uint32_t tokens,
                   std::uint32_t channels, std::uint32_t history_rows,
                   hipStream_t stream) {
  HistoryShiftKernel<<<Blocks(channels), kThreads, 0, stream>>>(
      in, stride, history, destination, tokens, channels, history_rows, {});
}

std::size_t GdnFusedStateBytes() {
  return sizeof(GdnFusedState);
}

bool GatedDeltaNet(const float* qkv, std::uint32_t qkv_stride, const float* z,
                   std::uint32_t z_stride, const float* alpha_beta,
                   const float* conv_w, const float* a, const float* dt,
                   const float* norm_w, float* conv_state, float* conv_scratch,
                   float* qn, float* kn, float* raw, void* state, float* out,
                   void* out_q8, RollbackRows state_snapshots,
                   RollbackRows conv_snapshots, std::uint32_t n_tokens,
                   std::uint32_t k_heads, std::uint32_t v_heads,
                   const GdnHeads& heads, std::uint32_t kernel, bool row_split,
                   bool convolved, float eps, hipStream_t stream,
                   __half* out_half, GdnCheckpoint checkpoint,
                   std::uint32_t out_half_stride, void* out_q8_1,
                   bool stable_conv, Exl3InputSlabs* out_slabs,
                   GdnStateFormat state_format, void* fused_state,
                   GdnAlphaBeta projection, bool* fused_route, GdnChain chain) {
  if (fused_route != nullptr)
    *fused_route = false;
  // Every kernel below takes one key stripe per head (GdnHeadShape).
  if (!GdnHeadsSupported(heads) || k_heads == 0 || v_heads == 0)
    return false;
  const std::uint32_t values = heads.values, steps = heads.steps;
  const GdnRecordLayout layout(k_heads, v_heads, heads);
  static_assert(kRecurrentTileRows <= kGdnChainSlots - kGdnChainRows);
  // A chained state exists only for decode passes of the single-tile
  // routes (fused or GdnKernel<false>); refuse anything else before the
  // first launch.
  const bool chained = chain.words != nullptr && chain.ring != nullptr;
  if (chained &&
      (convolved || row_split || kernel != kSsmConvTaps ||
       n_tokens > kRecurrentTileRows || state_snapshots.At(0) != nullptr ||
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
  const std::uint32_t channels = heads.Channels(k_heads, v_heads);
  const HeadGate gate{heads.gate,
                      heads.norm_eps.value_or(eps),
                      z_stride,
                      out_half ? out_half_stride : 0,
                      heads.order,
                      heads.head_weights ? values : 0U};
  const std::size_t count = static_cast<std::size_t>(n_tokens) * channels;
  void* const out_q8_1_rows =
      out_q8 == nullptr && out_half == nullptr ? out_q8_1 : nullptr;
  // A long prefill pass without records runs in chunks (LaunchGdnChunks);
  // shorter ones keep the row-split tile (whole square heads of one step)
  // or the token-serial kernel.
  const bool chunked = row_split && !chained && !chain.store &&
                       state_snapshots.At(0) == nullptr &&
                       ChunkedDeltaShape(heads.keys, values) &&
                       ChunkedDeltaRows(n_tokens * steps);
  const bool prefill_route =
      !chunked && row_split && ResidentDeltaShape(heads.keys, values) &&
      steps == 1 &&
      state_snapshots.At(0) == nullptr &&
      reinterpret_cast<std::uintptr_t>(conv_scratch) % alignof(float4) == 0;
  const bool rotate = out_slabs != nullptr && out_slabs->count == 1 &&
                      out_q8 == nullptr && out_half == nullptr &&
                      values == hip::exl3::kSegment &&
                      out_slabs->k == v_heads * values &&
                      n_tokens <= out_slabs->pass_rows;
  if (out_slabs != nullptr && !rotate)
    out_slabs->count = 0;
  void* const prefill_output = out_half ? static_cast<void*>(out_half)
                               : out_q8 ? out_q8
                                        : out;
  const bool fused_prefill = prefill_route && prefill_output && !rotate &&
                             FusedDeltaRowsShape(n_tokens);
  const bool fuse_conv = fused_prefill && !convolved && stable_conv && conv_w &&
                         qkv && qkv_stride >= channels && conv_state &&
                         kernel == kSsmConvTaps && !conv_snapshots.At(0);
  const bool prefill_history = fused_prefill && convolved &&
                               kernel == kSsmConvTaps && k_heads <= v_heads &&
                               conv_snapshots.At(0) == nullptr;
  const bool tiled_boundary = convolved && n_tokens > kSsmProjectionTileTokens;
  if (tiled_boundary &&
      (!conv_w || !qkv || !conv_state || kernel != kSsmConvTaps ||
       (!chunked && (!fused_prefill || !prefill_history))))
    return false;
  if (checkpoint.history != nullptr)
    HistoryPrefix(qkv, qkv_stride, conv_state, checkpoint.history,
                  checkpoint.tokens, channels, kernel - 1, stream);
  // One token tile: each channel's single owner shifts its history (and
  // writes the rollback rows) in place, replacing the HistoryShift, Copy and
  // RollingSnapshot launches with the same copied values. EXL3's stable
  // instantiation keeps its pinned arithmetic.
  const bool saved_history =
      !convolved && kernel == kSsmConvTaps && n_tokens <= kRecurrentTileRows;
  // One launch for a GGUF decode pass (GdnDecodeFusedKernel): one token
  // tile, F32 rows (optionally with Q8_1 rows), no in-pass checkpoint, no
  // EXL3 slabs or stable convolution.
  const bool fused_decode =
      fused_state != nullptr && saved_history && !stable_conv &&
      !prefill_route && channels % kThreads == 0 &&
      values * kGdnLanes % kThreads == 0 && out_q8 == nullptr &&
      out_half == nullptr && !rotate && checkpoint.state == nullptr &&
      checkpoint.history == nullptr;
  // The recurrence reads the fused alpha/beta projections from `alpha_beta`.
  assert(projection.w == nullptr || projection.out == alpha_beta);
  const bool fused_projection =
      fused_decode && projection.w != nullptr && projection.out == alpha_beta &&
      projection.type != WeightType::kQ8_0 && projection.x && projection.k;
  // Unfused, the same rows in the fused launch's order (GdnAlphaBetaRows).
  if (projection.w != nullptr && !fused_projection &&
      !GdnAlphaBetaRows(projection, n_tokens, heads.GateRows(v_heads), stream))
    return false;
  if (!convolved && !fused_decode && !fuse_conv) {
    if (kernel == kSsmConvTaps) {
      const hip::recurrent::ConvRows rows{qkv,
                                          conv_state,
                                          conv_scratch,
                                          saved_history ? conv_state : nullptr,
                                          n_tokens,
                                          channels,
                                          qkv_stride,
                                          channels,
                                          false,
                                          saved_history && conv_snapshots.At(0)
                                              ? conv_snapshots.device
                                              : nullptr};
      const unsigned tiles = saved_history ? 1 : RecurrentTiles(n_tokens);
      const unsigned span = saved_history ? 0 : kRecurrentTileRows;
      const auto launch = [&]<bool Stable>() {
        hip::recurrent::Conv4Kernel<Stable>
            <<<dim3(Blocks(channels), tiles), kThreads, 0, stream>>>(
                rows, conv_w, span, span);
      };
      if (stable_conv)
        launch.template operator()<true>();
      else
        launch.template operator()<false>();
    } else {
      hipLaunchKernelGGL(SsmConvKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                         stream, qkv, qkv_stride, conv_w, conv_state,
                         conv_scratch, n_tokens, channels, kernel, 1);
    }
  }
  const unsigned waves = kThreads / 32;
  const auto shift_history = [&] {
    HistoryShiftKernel<<<Blocks(channels), kThreads, 0, stream>>>(
        qkv, qkv_stride, conv_state, conv_state, n_tokens, channels, kernel - 1,
        conv_snapshots);
  };
  if (!saved_history && !prefill_history && !fuse_conv)
    shift_history();
  if (fused_decode) {
    const std::uint32_t blocks = channels / kThreads +
                                 v_heads * (values * kGdnLanes / kThreads) +
                                 (n_tokens * v_heads + waves - 1) / waves;
    const auto launch = [&]<WeightType type, unsigned tokens, typename StateT,
                            unsigned kSteps>() {
      hipLaunchKernelGGL(
          (GdnDecodeFusedKernel<type, tokens, StateT, kSteps>), dim3(blocks),
          dim3(kThreads), kSteps ? 0 : GdnFusedGateBytes(steps), stream,
          projection.w, projection.x, projection.k, projection.out, qkv,
          qkv_stride, z, alpha_beta, conv_w, a, dt, norm_w, conv_state,
          conv_scratch, qn, kn, raw, static_cast<StateT*>(state), out,
          out_q8_1_rows, state_snapshots, conv_snapshots, n_tokens, layout,
          eps, gate, static_cast<GdnFusedState*>(fused_state), chain);
    };
    const auto launch_tokens = [&]<WeightType type, typename StateT,
                                   unsigned kSteps>() {
      switch (n_tokens) {
        case 1:
          return launch.template operator()<type, 1, StateT, kSteps>();
        case 2:
          return launch.template operator()<type, 2, StateT, kSteps>();
        case 3:
          return launch.template operator()<type, 3, StateT, kSteps>();
        case 4:
          return launch.template operator()<type, 4, StateT, kSteps>();
        case 5:
          return launch.template operator()<type, 5, StateT, kSteps>();
        case 6:
          return launch.template operator()<type, 6, StateT, kSteps>();
        case 7:
          return launch.template operator()<type, 7, StateT, kSteps>();
        default:
          return launch
              .template operator()<type, kRecurrentTileRows, StateT, kSteps>();
      }
    };
    const auto launch_state = [&]<typename StateT, unsigned kSteps>() {
      if (!fused_projection)
        return launch.template operator()<WeightType::kF32, 0, StateT, kSteps>();
      switch (projection.type) {
        case WeightType::kF16:
          return launch_tokens
              .template operator()<WeightType::kF16, StateT, kSteps>();
        case WeightType::kBF16:
          return launch_tokens
              .template operator()<WeightType::kBF16, StateT, kSteps>();
        default:
          return launch_tokens
              .template operator()<WeightType::kF32, StateT, kSteps>();
      }
    };
    // One step (Gated DeltaNet) compiles its step loop away.
    const auto launch_steps = [&]<typename StateT>() {
      if (steps == 1)
        launch_state.template operator()<StateT, 1>();
      else
        launch_state.template operator()<StateT, 0>();
    };
    if (half_state)
      launch_steps.template operator()<__half>();
    else
      launch_steps.template operator()<float>();
    if (fused_route != nullptr)
      *fused_route = true;
    return true;
  }
  if (prefill_route) {
    const auto format = out_half ? HeadOutput::kHalf
                        : out_q8 ? HeadOutput::kTiledQ8
                                 : HeadOutput::kFloat;
    ::gufo::hip::LaunchDeltaRows(
        fuse_conv ? qkv : conv_scratch, qn, alpha_beta,
        ::gufo::hip::RecurrentStateIo::InPlace(nullptr, state), raw, 0,
        n_tokens, k_heads, v_heads,
        half_state ? ::gufo::hip::RecurrentStateStorage::kFp16
                   : ::gufo::hip::RecurrentStateStorage::kFp32,
        stream, eps, a, dt, checkpoint.state, checkpoint.tokens,
        fuse_conv ? qkv_stride : 0,
        fused_prefill
            ? DeltaRowsOutput{.rows = prefill_output,
                              .packed = out_q8_1_rows,
                              .weight = norm_w,
                              .gate = z,
                              .math = gate,
                              .format = format,
                              .history_input = qkv,
                              .history = prefill_history || fuse_conv
                                             ? conv_state
                                             : nullptr,
                              .history_stride = qkv_stride,
                              .boundary_taps = tiled_boundary || fuse_conv
                                                   ? conv_w
                                                   : nullptr,
                              .boundary_out = conv_scratch,
                              .raw_conv = fuse_conv}
            : DeltaRowsOutput{});
    // CTAs sharing a key head all read the old history.
    if (fuse_conv)
      shift_history();
    if (fused_prefill)
      return true;
  } else {
    if (tiled_boundary)
      ConvBoundaryKernel<<<dim3(Blocks(channels),
                                (n_tokens - 1) / kSsmProjectionTileTokens,
                                kSsmConvTaps - 1),
                           kThreads, 0, stream>>>(qkv, qkv_stride, conv_w,
                                                  conv_scratch, n_tokens,
                                                  channels);
    hipLaunchKernelGGL(GdnPrepKernel<false>,
                       dim3((n_tokens * k_heads + waves - 1) / waves),
                       dim3(kThreads), 0, stream, conv_scratch, qn, kn,
                       n_tokens * k_heads, k_heads, channels, steps, eps,
                       nullptr, 0);
    const auto launch = [&]<typename StateT, unsigned kSteps>() {
      hipLaunchKernelGGL((GdnKernel<false, StateT, kSteps>),
                         dim3(v_heads, values / kGdnRowsPerBlock),
                         dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream,
                         conv_scratch, qn, kn, alpha_beta, a, dt,
                         static_cast<StateT*>(state), raw, state_snapshots,
                         n_tokens, layout, nullptr, 0, checkpoint, chain);
    };
    const auto launch_steps = [&]<typename StateT>() {
      if (steps == 1)
        launch.template operator()<StateT, 1>();
      else
        launch.template operator()<StateT, 0>();
    };
    if (chunked) {
      if (!LaunchGdnChunks(conv_scratch, qn, kn, alpha_beta, a, dt, state,
                           state_format, raw, n_tokens, k_heads, v_heads,
                           heads, checkpoint, stream))
        return false;
    } else if (half_state)
      launch_steps.template operator()<__half>();
    else
      launch_steps.template operator()<float>();
  }
  if (!out_q8 && !out_q8_1_rows && !rotate) {
    StoreGatedHeads(raw, norm_w, z,
                    out_half ? static_cast<void*>(out_half) : out, n_tokens,
                    std::size_t{v_heads} * values, v_heads, values,
                    out_half ? HeadOutput::kHalf : HeadOutput::kFloat, nullptr,
                    stream, gate);
  } else {
    hipLaunchKernelGGL(GdnEpilogueKernel<false>,
                       dim3((n_tokens * v_heads + waves - 1) / waves),
                       dim3(kThreads), 0, stream, raw, z, norm_w, out, out_q8,
                       n_tokens * v_heads, v_heads, values, gate, nullptr, 0,
                       out_q8_1_rows, rotate ? *out_slabs : Exl3InputSlabs{});
  }
  return true;
}

namespace {
template<WeightType Type>
__global__ void AlphaBetaRowsKernel(const void* w, const float* x,
                                    std::uint32_t k, float* out,
                                    std::uint32_t rows, std::uint32_t dots) {
  const std::uint32_t dot =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (dot >= dots)
    return;
  const std::uint32_t t = dot / rows, row = dot % rows;
  const float value = ProjectDot<Type>(w, x + std::size_t{t} * k, k, row);
  if (threadIdx.x % warpSize == 0)
    out[std::size_t{t} * rows + row] = value;
}
}  // namespace

bool GdnAlphaBetaRows(const GdnAlphaBeta& projection, std::uint32_t tokens,
                      std::uint32_t rows, hipStream_t stream) {
  if (!projection.w || !projection.x || !projection.out || !projection.k ||
      !tokens || !rows)
    return false;
  const std::uint32_t dots = tokens * rows;
  constexpr std::uint32_t waves = kThreads / 32;
  const dim3 grid((dots + waves - 1) / waves);
  const auto launch = [&]<WeightType Type>() {
    hipLaunchKernelGGL(AlphaBetaRowsKernel<Type>, grid, dim3(kThreads), 0,
                       stream, projection.w, projection.x, projection.k,
                       projection.out, rows, dots);
  };
  switch (projection.type) {
    case WeightType::kF16:
      launch.template operator()<WeightType::kF16>();
      break;
    case WeightType::kBF16:
      launch.template operator()<WeightType::kBF16>();
      break;
    case WeightType::kF32:
      launch.template operator()<WeightType::kF32>();
      break;
    default:
      return false;
  }
  return hipGetLastError() == hipSuccess;
}

bool GatedDeltaNetBatch(const GdnBatchItem* items, std::uint32_t count,
                        std::uint32_t max_tokens, std::uint32_t active,
                        std::uint32_t qkv_stride, std::uint32_t z_stride,
                        const float* conv_w, const float* a, const float* dt,
                        const float* norm_w, std::uint32_t k_heads,
                        std::uint32_t v_heads, const GdnHeads& heads,
                        float eps, hipStream_t stream, bool stable_conv,
                        GdnStateFormat state_format) {
  if (!items || !count ||
      count > std::numeric_limits<decltype(active)>::digits || !max_tokens ||
      !k_heads || !v_heads || !GdnHeadsSupported(heads) ||
      max_tokens >
          std::numeric_limits<unsigned>::max() / std::max(k_heads, v_heads))
    return false;
  const auto channels = heads.Channels(k_heads, v_heads);
  const GdnRecordLayout layout(k_heads, v_heads, heads);
  constexpr auto waves = kThreads / 32;
  const auto conv = [&]<bool Stable>() {
    hip::recurrent::Conv4Kernel<Stable>
        <<<dim3(Blocks(channels), 1, count), kThreads, 0, stream>>>(
            BatchConvRows{items, active, qkv_stride, channels}, conv_w, 0, 0);
  };
  if (stable_conv)
    conv.template operator()<true>();
  else
    conv.template operator()<false>();
  hipLaunchKernelGGL(GdnPrepKernel<true>,
                     dim3((max_tokens * k_heads - 1) / waves + 1, 1, count),
                     dim3(kThreads), 0, stream, nullptr, nullptr, nullptr,
                     max_tokens * k_heads, k_heads, channels, heads.steps, eps,
                     items, active);
  const auto launch = [&]<typename StateT, unsigned kSteps>() {
    hipLaunchKernelGGL((GdnKernel<true, StateT, kSteps>),
                       dim3(v_heads, heads.values / kGdnRowsPerBlock, count),
                       dim3(kGdnRowsPerBlock * kGdnLanes), 0, stream, nullptr,
                       nullptr, nullptr, nullptr, a, dt,
                       static_cast<StateT*>(nullptr), nullptr, RollbackRows{},
                       max_tokens, layout, items, active, GdnCheckpoint{},
                       GdnChain{});
  };
  const auto launch_steps = [&]<typename StateT>() {
    if (heads.steps == 1)
      launch.template operator()<StateT, 1>();
    else
      launch.template operator()<StateT, 0>();
  };
  if (state_format == GdnStateFormat::kFp16)
    launch_steps.template operator()<__half>();
  else
    launch_steps.template operator()<float>();
  const HeadGate gate{heads.gate,  heads.norm_eps.value_or(eps),
                      z_stride,    0,
                      heads.order, heads.head_weights ? heads.values : 0U};
  hipLaunchKernelGGL(GdnEpilogueKernel<true>,
                     dim3((max_tokens * v_heads - 1) / waves + 1, 1, count),
                     dim3(kThreads), 0, stream, nullptr, nullptr, norm_w,
                     nullptr, nullptr, max_tokens * v_heads, v_heads,
                     heads.values, gate, items, active, nullptr);
  return hipGetLastError() == hipSuccess;
}

const void* DeltaRowsCodeObject() noexcept;
const void* HeadGateCodeObject() noexcept;

hipError_t PrepareGdnModule() {
  hipFuncAttributes attrs{};
  for (const void* kernel : {reinterpret_cast<const void*>(HistoryShiftKernel),
                             DeltaRowsCodeObject(), HeadGateCodeObject(),
                             GdnChunksCodeObject()}) {
    if (auto status = hipFuncGetAttributes(&attrs, kernel);
        status != hipSuccess)
      return status;
  }
  return hipSuccess;
}

}  // namespace gufo::hip::recurrent
