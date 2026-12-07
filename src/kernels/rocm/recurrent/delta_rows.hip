// Token-serial DeltaNet recurrence with independent state-row groups.
// Prologues compute per-head K/Q norms, the raw K.Q dot product, alpha and
// beta. Convolution history advances after all readers of the old history
// finish. The recurrence applies the shared scales to its dot products and
// rank-one update, then the epilogue normalizes and gates output.
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "src/kernels/rocm/recurrent/conv.hpp"
#include "src/kernels/rocm/recurrent/epilogue.hpp"
#include "src/kernels/rocm/recurrent/gates.hpp"
#include "src/kernels/rocm/recurrent/head_gate.hpp"
#include "src/kernels/rocm/recurrent/history.hpp"
#include "src/kernels/rocm/recurrent/rule.hpp"
#include "src/kernels/rocm/recurrent/shape.hpp"
#include "src/kernels/rocm/recurrent/ssm.hpp"
#include "src/kernels/rocm/recurrent/state.hpp"
#include "src/kernels/rocm/w8a8/row_q8.hpp"

namespace gufo::hip {

constexpr int kRowSplitDim = recurrent::kDeltaHeadTile;

// Measured prefill crossover between one and two state rows per lane.
constexpr std::size_t kRowSplitSmallBatch = 2048;

__device__ __forceinline__ float3 DeltaKqScales(float4 q4, float4 k4,
                                                float eps) {
  float k_sq = (k4.x * k4.x) + (k4.y * k4.y) + (k4.z * k4.z) + (k4.w * k4.w);
  float q_sq = (q4.x * q4.x) + (q4.y * q4.y) + (q4.z * q4.z) + (q4.w * q4.w);
  float kq = (k4.x * q4.x) + (k4.y * q4.y) + (k4.z * q4.z) + (k4.w * q4.w);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    k_sq += __shfl_xor(k_sq, offset);
    q_sq += __shfl_xor(q_sq, offset);
    kq += __shfl_xor(kq, offset);
  }
  return {1.0F / sqrtf(k_sq + eps),
          (1.0F / sqrtf(static_cast<float>(kRowSplitDim))) *
              (1.0F / sqrtf(q_sq + eps)),
          kq};
}

// One wave per (token, key head). 128 keys is exactly four values per lane, so
// the three reductions are a single butterfly with no LDS and no barrier.
__launch_bounds__(32) __global__
    void BatchedDeltaNetPrepKqKernel(const float* __restrict__ conv_out,
                                     float* __restrict__ kq_scales,
                                     std::size_t qkv_size,
                                     std::uint32_t num_key_heads, float eps) {
  const std::uint32_t kh = blockIdx.x;
  const std::size_t t = blockIdx.y;
  const int lane = static_cast<int>(threadIdx.x);

  const float* conv_t = conv_out + (t * qkv_size);
  const auto* qp = reinterpret_cast<const float4*>(
      conv_t + (static_cast<std::size_t>(kh) * kRowSplitDim));
  const auto* kp = reinterpret_cast<const float4*>(
      conv_t + (static_cast<std::size_t>(num_key_heads) * kRowSplitDim) +
      (static_cast<std::size_t>(kh) * kRowSplitDim));
  const float4 q4 = qp[lane];
  const float4 k4 = kp[lane];

  const float3 scales = DeltaKqScales(q4, k4, eps);
  if (lane == 0) {
    float* out = kq_scales + (((t * num_key_heads) + kh) * 3);
    out[0] = scales.x;
    out[1] = scales.y;
    out[2] = scales.z;
  }
}

// Softplus gate and beta sigmoid, per (token, value head). Uniform across the
// state rows, so hoisting it out of the recurrence removes it from every one of
// the 16 waves that now share a head. `conv_in` is the same buffer as
// `conv_state` on an in-place pass, so neither is restrict.
__launch_bounds__(256) __global__ void BatchedDeltaNetPrepAlphaBetaKernel(
    const float* __restrict__ alpha_buf, const float* __restrict__ beta_buf,
    const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt,
    float* __restrict__ ab, std::size_t count, std::uint32_t num_heads,
    const float* __restrict__ qkv_in, const float* conv_in, float* conv_state,
    std::size_t batch_size, std::size_t qkv_size) {
  const std::size_t i =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
  if (i < qkv_size) {
    recurrent::StoreHistory(qkv_in + i, qkv_size, conv_in + 4 * i,
                            conv_state + 4 * i, 1, 4, batch_size);
  }
  if (i >= count) {
    return;
  }
  const std::uint32_t h = static_cast<std::uint32_t>(i % num_heads);
  const float dt = (ssm_dt != nullptr) ? ssm_dt[h] : 0.0F;
  const float a_val = (ssm_a != nullptr) ? ssm_a[h] : -0.05F;
  const float alpha_in = (alpha_buf != nullptr) ? alpha_buf[i] : 0.0F;
  const float beta_in = (beta_buf != nullptr) ? beta_buf[i] : 0.0F;

  ab[i * 2] = recurrent::Decay(alpha_in, a_val, dt);
  ab[i * 2 + 1] = recurrent::Beta(beta_in);
}

namespace {

// __shfl_xor lowers to ds_bpermute_b32, which takes the LDS path. For xor masks
// inside a 16-lane DPP row the same exchange is an ALU-path DPP modifier
// (ROW_XMASK, gfx10 and later).
template<int kMask>
__device__ __forceinline__ float XorAddDpp(float x) {
  const int y = __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x),
                                            0x160 | kMask, 0xF, 0xF, false);
  return x + __builtin_bit_cast(float, y);
}

template<int kLanesPerRow>
__device__ __forceinline__ void RowReduce2(float& u, float& p) {
  if (kLanesPerRow > 1) {
    u = XorAddDpp<1>(u);
    p = XorAddDpp<1>(p);
  }
  if (kLanesPerRow > 2) {
    u = XorAddDpp<2>(u);
    p = XorAddDpp<2>(p);
  }
  if (kLanesPerRow > 4) {
    u = XorAddDpp<4>(u);
    p = XorAddDpp<4>(p);
  }
  if (kLanesPerRow > 8) {
    u = XorAddDpp<8>(u);
    p = XorAddDpp<8>(p);
  }
}

}  // namespace

// kKeysPerLane lanes cooperate on one state row and each lane carries
// kRowsPerLane independent rows, so the resident wave count is
// num_heads * 16384 / (32 * kKeysPerLane * kRowsPerLane). Every base pointer is
// block-uniform and advances by one scalar add per token, and every
// lane-dependent index is loop-invariant, which keeps the token loop free of
// 64-bit address arithmetic.
//
// A `kDiverge` pass loads the state from `deltanet_in` (the buffer pinned for
// rollback) and stores to `deltanet_state`; in place, `deltanet_in` is unused
// and the single restrict pointer keeps today's aliasing contract and code.
template<detail::RecurrentStateElement StateT, int kKeysPerLane,
         int kRowsPerLane, bool kPrefetch, bool kDiverge, bool FuseHead,
         bool FuseConv>
__launch_bounds__(256) __global__ void BatchedDeltaNetRowSplitKernel(
    const float* __restrict__ conv_out, const float* __restrict__ kq_scales,
    const float* __restrict__ ab, StateT* __restrict__ deltanet_state,
    float* __restrict__ raw_out, std::uint32_t layer_idx, unsigned batch_size,
    std::size_t qkv_size, std::size_t inner_size, unsigned num_key_heads,
    unsigned num_heads, const StateT* __restrict__ deltanet_in,
    const float* decay_weights, const float* time_bias, StateT* checkpoint,
    unsigned checkpoint_rows, recurrent::DeltaRowsOutput output, float eps) {
  constexpr int kLanesPerRow = kRowSplitDim / kKeysPerLane;
  constexpr int kRowGroups = 32 / kLanesPerRow;
  constexpr int kRowsPerWave = kRowGroups * kRowsPerLane;
  constexpr int kRowsPerBlock = kRowsPerWave * 8;
  constexpr int kVec = kKeysPerLane / 4;
  static_assert(kKeysPerLane % 4 == 0, "float4 state and k/q loads");
  static_assert(kLanesPerRow <= 32, "a row group must fit in one wave");

  constexpr unsigned window = recurrent::kRecurrentTileRows;
  static_assert(!FuseHead || (kRowsPerBlock == kRowSplitDim &&
                              window == kRowsPerBlock / kRowsPerWave));
  constexpr unsigned slots = FuseHead ? 2 : 1;
  constexpr unsigned frames = FuseHead ? window : 1;
  constexpr unsigned keys = FuseHead ? kRowSplitDim / 4 : 1;
  constexpr unsigned rows = FuseHead ? kRowSplitDim : 1;
  // Alternate the input and result slots so the next input can be published
  // by the same barrier that hands the current result to the epilogue.
  __shared__ float4 staged_q[slots][frames][keys];
  __shared__ float4 staged_k[slots][frames][keys];
  __shared__
      __attribute__((aligned(16))) float staged_rows[slots][frames][rows];
  __shared__ float staged_scales[slots][frames][5];

  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int seg = lane % kLanesPerRow;
  const int grp = lane / kLanesPerRow;
  const int row0 = (static_cast<int>(blockIdx.x) * kRowsPerBlock) +
                   (wave * kRowsPerWave) + grp;
  const int kh = h % num_key_heads;
  const int kq_idx = seg * kVec;

  const std::size_t head_offset =
      (((static_cast<std::size_t>(layer_idx) * num_heads) + h)) * kRowSplitDim *
      kRowSplitDim;
  const StateT* state_in = kDiverge ? deltanet_in : deltanet_state;
  const StateT* s_head_in = state_in + head_offset;
  StateT* s_head = deltanet_state + head_offset;

  float4 s_reg[kRowsPerLane][kVec];
#pragma unroll
  for (int r = 0; r < kRowsPerLane; ++r) {
    const StateT* src =
        s_head_in +
        (static_cast<std::size_t>(row0 + (r * kRowGroups)) * kRowSplitDim);
#pragma unroll
    for (int vi = 0; vi < kVec; ++vi) {
      s_reg[r][vi] = detail::LoadRecurrentState4(src, kq_idx + vi);
    }
  }

  // Block-uniform bases; only these advance in the token loop.
  const float* q_base = conv_out + (kh * kRowSplitDim);
  const float* k_base = conv_out + ((num_key_heads + kh) * kRowSplitDim);
  const float* v_base =
      conv_out + ((2 * num_key_heads * kRowSplitDim) + (h * kRowSplitDim));
  const float* kq_base = FuseHead ? nullptr : kq_scales + (kh * 3);
  const float* ab_base = ab + (decay_weights ? h : h * 2);
  // The F32 in-place form stores the final gated row over the raw row.
  // Separate destinations still expose the raw values to their caller.
  const bool expose_raw = raw_out && (!FuseHead || output.rows != raw_out);
  float* o_base = expose_raw ? raw_out + (h * kRowSplitDim) : nullptr;

  struct HeadInput {
    float4 q, k, v;
    float gate;
  };
  const auto fetch = [&](unsigned token, const float* q, const float* k,
                         const float* v, const float* gates) -> HeadInput {
    if (token >= batch_size || unsigned(wave) >= batch_size - token)
      return {};
    const auto offset = wave * qkv_size + lane * 4;
    const unsigned pos = token + wave;
    const bool boundary =
        output.boundary_taps && pos >= recurrent::kSsmProjectionTileTokens &&
        pos % recurrent::kSsmProjectionTileTokens < recurrent::kSsmConvTaps - 1;
    const auto load = [&](const float* input, unsigned head, bool owner) {
      if (!FuseConv && !boundary)
        return *reinterpret_cast<const float4*>(input + offset);
      const unsigned c = head * kRowSplitDim + lane * 4;
      const auto stride = std::ptrdiff_t(output.history_stride);
      const auto* row = output.history_input + std::size_t(pos) * stride + c;
      const auto sample = [&](unsigned j, unsigned age) {
        if constexpr (FuseConv) {
          if (pos < age)
            return output
                .history[(pos + recurrent::kSsmConvTaps - 1 - age) *
                             (2 * num_key_heads + num_heads) * kRowSplitDim +
                         c + j];
        }
        return row[std::ptrdiff_t(j) - age * stride];
      };
      float value[4];
#pragma unroll
      for (unsigned j = 0; j < 4; ++j) {
        const auto w =
            reinterpret_cast<const float4*>(output.boundary_taps)[c + j];
        if constexpr (FuseConv)
          value[j] = recurrent::Conv4Value<true>(w, sample(j, 3), sample(j, 2),
                                                 sample(j, 1), row[j]);
        else
          value[j] =
              recurrent::Conv4Value(w, row[j - 3 * stride], row[j - 2 * stride],
                                    row[j - stride], row[j]);
      }
      const auto result = __builtin_bit_cast(float4, value);
      if (!FuseConv && owner)
        *reinterpret_cast<float4*>(output.boundary_out +
                                   std::size_t(pos) * qkv_size + c) = result;
      return result;
    };
    const bool owns_key = unsigned(h) < num_key_heads;
    const auto* ab = gates + std::size_t(wave) * num_heads * 2;
    return {load(q, kh, owns_key), load(k, num_key_heads + kh, owns_key),
            load(v, 2 * num_key_heads + h, true),
            lane < 2 ? ab[lane ? (decay_weights ? num_heads : 1) : 0] : 0.F};
  };
  const auto stage = [&](unsigned token, unsigned slot, HeadInput in) {
    if (unsigned(wave) >= batch_size - token)
      return;
    const unsigned key = (lane % kVec) * kLanesPerRow + lane / kVec;
    staged_q[slot][wave][key] = in.q;
    staged_k[slot][wave][key] = in.k;
    *reinterpret_cast<float4*>(staged_rows[slot][wave] + lane * 4) = in.v;
    const float3 scales = DeltaKqScales(in.q, in.k, eps);
    auto* dst = staged_scales[slot][wave];
    if (lane == 0) {
      dst[0] = scales.x;
      dst[1] = scales.y;
      dst[2] = scales.z;
      dst[3] = decay_weights
                   ? recurrent::Decay(in.gate, decay_weights[h], time_bias[h])
                   : in.gate;
    } else if (lane == 1) {
      dst[4] = decay_weights ? recurrent::Beta(in.gate) : in.gate;
    }
  };
  if constexpr (FuseHead) {
    stage(0, 0, fetch(0, q_base, k_base, v_base, ab_base));
    __syncthreads();
  }

  float4 k_next[kVec];
  float4 q_next[kVec];
  if (kPrefetch) {
    const auto* kp = reinterpret_cast<const float4*>(k_base);
    const auto* qp = reinterpret_cast<const float4*>(q_base);
#pragma unroll
    for (int vi = 0; vi < kVec; ++vi) {
      k_next[vi] = kp[kq_idx + vi];
      q_next[vi] = qp[kq_idx + vi];
    }
  }

  HeadInput next{};
  for (unsigned t = 0; t < batch_size; ++t) {
    float4 kv[kVec];
    float4 qv[kVec];
    const unsigned frame = t % window;
    const unsigned slot = (t / window) % 2;
    if constexpr (FuseHead) {
      // Fetch the following window before computing the current one. Its
      // register strips reach LDS only when the current window is complete.
      if (frame == 0 && batch_size - t > window)
        next = fetch(t + window, q_base + window * qkv_size,
                     k_base + window * qkv_size, v_base + window * qkv_size,
                     ab_base + window * num_heads * 2);
#pragma unroll
      for (int vi = 0; vi < kVec; ++vi) {
        const auto key = vi * kLanesPerRow + seg;
        kv[vi] = staged_k[slot][frame][key];
        qv[vi] = staged_q[slot][frame][key];
      }
    } else if (kPrefetch) {
#pragma unroll
      for (int vi = 0; vi < kVec; ++vi) {
        kv[vi] = k_next[vi];
        qv[vi] = q_next[vi];
      }
      if (t + 1 < batch_size) {
        const auto* kp = reinterpret_cast<const float4*>(k_base + qkv_size);
        const auto* qp = reinterpret_cast<const float4*>(q_base + qkv_size);
#pragma unroll
        for (int vi = 0; vi < kVec; ++vi) {
          k_next[vi] = kp[kq_idx + vi];
          q_next[vi] = qp[kq_idx + vi];
        }
      }
    } else {
      const auto* kp = reinterpret_cast<const float4*>(k_base);
      const auto* qp = reinterpret_cast<const float4*>(q_base);
#pragma unroll
      for (int vi = 0; vi < kVec; ++vi) {
        kv[vi] = kp[kq_idx + vi];
        qv[vi] = qp[kq_idx + vi];
      }
    }

    const auto* scales = FuseHead ? staged_scales[slot][frame] : kq_base;
    const float inv_k_norm = scales[0];
    const float q_scale = scales[1];
    const float kq_dot = inv_k_norm * q_scale * scales[2];
    const float alpha_h =
        FuseHead ? scales[3]
        : decay_weights
            ? recurrent::Decay(ab_base[0], decay_weights[h], time_bias[h])
            : ab_base[0];
    const float beta_h = FuseHead        ? scales[4]
                         : decay_weights ? recurrent::Beta(ab_base[num_heads])
                                         : ab_base[1];
    // Each state row belongs to one subgroup, which reads its value
    // before the subgroup's first lane replaces it with the result.
    const auto* values = FuseHead ? staged_rows[slot][frame] : v_base;

    const recurrent::DeltaRule rule{alpha_h, beta_h};
#pragma unroll
    for (int r = 0; r < kRowsPerLane; ++r) {
      float u = 0.0F;
      float p = 0.0F;
#pragma unroll
      for (int vi = 0; vi < kVec; ++vi) {
        const float4 decayed = rule.DecayState(s_reg[r][vi]);
        s_reg[r][vi] = decayed;
        u += rule.Dot(decayed, kv[vi]);
        p += rule.Dot(decayed, qv[vi]);
      }
      RowReduce2<kLanesPerRow>(u, p);
      const int row = row0 + (r * kRowGroups);
      const float d = rule.Gain(rule.Error(values[row], u * inv_k_norm));
      if (seg == 0) {
        const float value = rule.Correct(p * q_scale, kq_dot, d);
        if constexpr (FuseHead)
          staged_rows[slot][frame][row] = value;
        if (o_base)
          o_base[row] = value;
      }
      const float dk = d * inv_k_norm;
#pragma unroll
      for (int vi = 0; vi < kVec; ++vi) {
        s_reg[r][vi] = rule.Correct(s_reg[r][vi], kv[vi], dk);
      }
    }

    if (checkpoint && t + 1 == checkpoint_rows) {
#pragma unroll
      for (int r = 0; r < kRowsPerLane; ++r) {
        StateT* dst =
            checkpoint + head_offset + (row0 + r * kRowGroups) * kRowSplitDim;
#pragma unroll
        for (int vi = 0; vi < kVec; ++vi)
          detail::StoreRecurrentState4(dst, kq_idx + vi, s_reg[r][vi]);
      }
    }
    if constexpr (FuseHead) {
      if (frame + 1 == window || t + 1 == batch_size) {
        if (t + 1 < batch_size)
          stage(t + 1, slot ^ 1, next);
        __syncthreads();
        if (unsigned(wave) <= frame) {
          const std::size_t token = t - frame + wave;
          const auto head = h * kRowSplitDim;
          const auto* gate =
              output.gate ? output.gate + token * output.math.gate_stride + head
                          : nullptr;
          float values[kRowSplitDim / 32];
          recurrent::GatedHeadValues(
              values, staged_rows[slot][wave], output.weight, gate,
              kRowSplitDim, lane, output.math.epsilon, output.math.activation);
          const auto dest = token * output.math.output_stride + head + lane;
#pragma unroll
          for (unsigned j = 0; j < kRowSplitDim / 32; ++j) {
            const auto i = dest + j * 32;
            const float v = values[j];
            if (output.format == recurrent::HeadOutput::kTiledQ8) {
              const auto sample = QuantizeQ8WaveLane(v);
              const unsigned block = head / 32 + j;
              if (output.tiled_sums)
                StoreQ8ActLane<true>(output.rows, batch_size, inner_size / 32,
                                     token, block, lane, sample.scale,
                                     sample.code);
              else
                StoreQ8PayloadLane(output.rows, inner_size / 32, token, block,
                                   lane, sample);
            } else if (output.format == recurrent::HeadOutput::kHalf) {
              static_cast<__half*>(output.rows)[i] = __float2half_rn(v);
            } else {
              static_cast<float*>(output.rows)[i] = v;
              if (output.packed)
                w8a8::QuantizeQ8_1Lane(v, output.packed, i);
            }
          }
        }
      }
    }
    q_base += qkv_size;
    k_base += qkv_size;
    v_base += qkv_size;
    ab_base += num_heads * 2;
    if constexpr (!FuseHead)
      kq_base += num_key_heads * 3;
    if (o_base)
      o_base += inner_size;
  }

#pragma unroll
  for (int r = 0; r < kRowsPerLane; ++r) {
    StateT* dst = s_head + (static_cast<std::size_t>(row0 + (r * kRowGroups)) *
                            kRowSplitDim);
#pragma unroll
    for (int vi = 0; vi < kVec; ++vi) {
      detail::StoreRecurrentState4(dst, kq_idx + vi, s_reg[r][vi]);
    }
  }

  if constexpr (FuseHead) {
    // The convolution has already consumed the old history. Each value
    // head owns its V channels, and the first key-head CTAs own Q and K.
    if (!FuseConv && output.history && tid < kRowSplitDim) {
      const auto shift = [&](unsigned head) {
        const auto c = head * kRowSplitDim + tid;
        recurrent::StoreHistory(output.history_input + c, output.history_stride,
                                output.history + c, output.history + c,
                                (2 * num_key_heads + num_heads) * kRowSplitDim,
                                recurrent::kSsmConvTaps - 1, batch_size);
      };
      if (unsigned(h) < num_key_heads) {
        shift(h);
        shift(num_key_heads + h);
      }
      shift(2 * num_key_heads + h);
    }
  }
}

// Rows of the state covered by one 256-thread block for a given register tile.
template<int kKeysPerLane, int kRowsPerLane>
constexpr unsigned int RowSplitRowsPerBlock() {
  return static_cast<unsigned int>(
      ((32 / (kRowSplitDim / kKeysPerLane)) * kRowsPerLane) * 8);
}

bool IsDeltaNetRowSplitSupported(std::uint32_t key_dim,
                                 std::uint32_t val_dim) noexcept {
  return recurrent::ResidentDeltaShape(key_dim, val_dim);
}

void LaunchDeltaRows(const float* conv_out, float* kq_scales,
                     const float* alpha_beta, RecurrentStateIo state,
                     float* out_buf, unsigned layer_idx, unsigned batch_size,
                     unsigned num_key_heads, unsigned num_heads,
                     RecurrentStateStorage state_storage, hipStream_t stream,
                     float eps, const float* decay_weights,
                     const float* time_bias, void* checkpoint,
                     unsigned checkpoint_rows, std::size_t conv_stride,
                     recurrent::DeltaRowsOutput output) {
  if (!batch_size)
    return;
  constexpr unsigned val_dim = kRowSplitDim;
  const auto qkv_size =
      conv_stride ? conv_stride
                  : (2 * num_key_heads + num_heads) * std::size_t{kRowSplitDim};
  const auto inner_size = num_heads * std::size_t{kRowSplitDim};
  if (!output.rows)
    BatchedDeltaNetPrepKqKernel<<<dim3(num_key_heads, batch_size), 32, 0,
                                  stream>>>(conv_out, kq_scales, qkv_size,
                                            num_key_heads, eps);
  if (!output.math.output_stride)
    output.math.output_stride = inner_size;
  const auto launch = [&]<typename StateT, int kRowsPerLane, bool kPrefetch,
                          bool kDiverge, bool FuseHead, bool FuseConv>() {
    const dim3 grid(val_dim / RowSplitRowsPerBlock<32, kRowsPerLane>(),
                    num_heads);
    BatchedDeltaNetRowSplitKernel<StateT, 32, kRowsPerLane, kPrefetch, kDiverge,
                                  FuseHead, FuseConv><<<grid, 256, 0, stream>>>(
        conv_out, kq_scales, alpha_beta,
        static_cast<StateT*>(state.recurrent_out), out_buf, layer_idx,
        batch_size, qkv_size, inner_size, num_key_heads, num_heads,
        static_cast<const StateT*>(state.recurrent_in), decay_weights,
        time_bias, static_cast<StateT*>(checkpoint), checkpoint_rows, output,
        eps);
  };
  const auto launch_diverge =
      [&]<typename StateT, int kRowsPerLane, bool kPrefetch, bool FuseHead,
          bool FuseConv>() {
        if (state.Diverges())
          launch.template operator()<StateT, kRowsPerLane, kPrefetch, true,
                                     FuseHead, FuseConv>();
        else
          launch.template operator()<StateT, kRowsPerLane, kPrefetch, false,
                                     FuseHead, FuseConv>();
      };
  const auto launch_tile = [&]<int kRowsPerLane, bool kPrefetch,
                               bool FuseHead = false, bool FuseConv = false>() {
    if (state_storage == RecurrentStateStorage::kBf16)
      launch_diverge.template
      operator()<hip_bfloat16, kRowsPerLane, kPrefetch, FuseHead, FuseConv>();
    else if (state_storage == RecurrentStateStorage::kFp16)
      launch_diverge.template
      operator()<__half, kRowsPerLane, kPrefetch, FuseHead, FuseConv>();
    else
      launch_diverge.template
      operator()<float, kRowsPerLane, kPrefetch, FuseHead, FuseConv>();
  };

  // Two register tiles cover the useful range. The 32-key / one-row tile keeps
  // the shortest reduction and wins while the live k/q working set still fits
  // the vector caches; past a few thousand tokens the blocks drift far enough
  // apart in the token index that halving the k/q traffic with a second row
  // matters more than the extra registers.
  if (output.rows) {
    if (output.raw_conv)
      launch_tile.template operator()<2, false, true, true>();
    else
      launch_tile.template operator()<2, false, true>();
    if (output.tiled_sums)
      LaunchZeroQ8ActTail<true>(output.rows, batch_size, inner_size, stream);
    return;
  }
  if (batch_size <= kRowSplitSmallBatch) {
    launch_tile.template operator()<1, false>();
  } else {
    launch_tile.template operator()<2, true>();
  }
}

void LaunchBatchedSSMConvRecurrenceRowSplit(
    const float* qkv_in, const float* conv_weights, RecurrentStateIo state,
    float* conv_out, const float* alpha_buf, const float* beta_buf,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    const float* gate, float* out_buf, void* q8_out, float* kq_scales,
    float* alpha_beta, std::uint32_t layer_idx, std::size_t batch_size,
    std::size_t qkv_size, std::uint32_t num_key_heads, std::uint32_t num_heads,
    std::uint32_t key_dim, std::uint32_t val_dim, hipStream_t stream,
    RecurrentStateStorage state_storage, void* fp16_out,
    const std::uint32_t* out_signs) {
  if (!batch_size)
    return;
  if (!IsDeltaNetRowSplitSupported(key_dim, val_dim)) {
    throw std::invalid_argument(
        "row-split recurrent state requires 128x128 matrices");
  }
  const std::size_t block_size = 256;
  const std::size_t grid_x = (qkv_size + block_size - 1) / block_size;
  const dim3 conv_grid(static_cast<unsigned int>(grid_x),
                       static_cast<unsigned int>(batch_size));
  const std::size_t conv_layer_offset =
      static_cast<std::size_t>(layer_idx) * qkv_size * 4;
  const float* conv_layer_in = state.conv_in + conv_layer_offset;
  float* conv_layer_state = state.conv_out + conv_layer_offset;

  recurrent::Conv4Kernel<<<conv_grid, block_size, 0, stream>>>(
      recurrent::ConvRows{qkv_in, conv_layer_in, conv_out, nullptr, batch_size,
                          qkv_size, qkv_size, qkv_size, true},
      conv_weights, 1, 1);

  const std::size_t ab_count = batch_size * num_heads;
  const std::size_t prep_count = std::max(ab_count, qkv_size);
  BatchedDeltaNetPrepAlphaBetaKernel<<<
      static_cast<unsigned int>((prep_count + 255) / 256), 256, 0, stream>>>(
      alpha_buf, beta_buf, ssm_a, ssm_dt, alpha_beta, ab_count, num_heads,
      qkv_in, conv_layer_in, conv_layer_state, batch_size, qkv_size);

  const std::size_t inner_size = static_cast<std::size_t>(num_heads) * val_dim;
  const auto format = fp16_out ? recurrent::HeadOutput::kHalf
                      : q8_out ? recurrent::HeadOutput::kTiledQ8
                               : recurrent::HeadOutput::kFloat;
  void* const output = fp16_out ? fp16_out : q8_out ? q8_out : out_buf;
  const bool fuse = !out_signs && recurrent::FusedDeltaRowsShape(batch_size);
  LaunchDeltaRows(
      conv_out, kq_scales, alpha_beta, state, out_buf, layer_idx, batch_size,
      num_key_heads, num_heads, state_storage, stream, 1e-6F, nullptr, nullptr,
      nullptr, 0, qkv_size,
      fuse ? recurrent::DeltaRowsOutput{output,
                                        nullptr,
                                        ssm_norm,
                                        gate,
                                        {recurrent::GateActivation::kSilu,
                                         1e-6F, inner_size, inner_size},
                                        format,
                                        format ==
                                            recurrent::HeadOutput::kTiledQ8}
           : recurrent::DeltaRowsOutput{});
  if (fuse)
    return;
  recurrent::StoreGatedHeads(out_buf, ssm_norm, gate, output, batch_size,
                             inner_size, num_heads, val_dim, format, out_signs,
                             stream);
}

namespace recurrent {
const void* DeltaRowsCodeObject() noexcept {
  return reinterpret_cast<const void*>(BatchedDeltaNetPrepKqKernel);
}
}  // namespace recurrent
}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
