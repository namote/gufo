#pragma once

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/recurrent/gates.hpp"
#include "src/kernels/rocm/recurrent/rule.hpp"
#include "src/kernels/rocm/recurrent/shape.hpp"
#include "src/kernels/rocm/recurrent/ssm.hpp"
#include "src/kernels/rocm/recurrent/state.hpp"

namespace gufo::hip {

// The state tile is loaded once before the row loop and stored once after it.
// A `Diverge` pass loads from `deltanet_in` (the buffer pinned for rollback)
// and stores to `deltanet_state`; in place, `deltanet_in` is unused and the
// single restrict pointer keeps today's aliasing contract and code. The generic
// path keeps per-row storage transitions, so only its first row reads the
// pinned tile. Per-sequence launches take both pointers from the sequence and
// may alias per block.
template<detail::RecurrentStateElement StateT, bool Resident = false,
         bool WriteOutput = true, bool Diverge = false,
         typename Sequences = std::nullptr_t>
__launch_bounds__(Resident ? 128 : 256, 1) __global__
    void DeltaNetRecurrenceKernel(
        const float* __restrict__ conv_out, StateT* __restrict__ deltanet_state,
        const float* __restrict__ alpha_buf, const float* __restrict__ beta_buf,
        const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt,
        const float* __restrict__ ssm_norm, const float* __restrict__ gate,
        float* __restrict__ out_buf, std::uint32_t layer_idx,
        std::uint32_t num_key_heads, std::uint32_t num_heads,
        std::uint32_t key_dimension, std::uint32_t value_dimension,
        SsmReplayCapture replay_capture, std::uint32_t rows,
        std::size_t conv_row_stride, std::size_t projection_row_stride,
        std::size_t inner_row_stride,
        const StateT* __restrict__ deltanet_in = nullptr,
        Sequences sequences = {}) {
  const StateT* state_in = Diverge ? deltanet_in : deltanet_state;
  StateT* state_out = deltanet_state;
  if constexpr (!std::is_same_v<Sequences, std::nullptr_t>) {
    static_assert(Diverge, "per-sequence launches decide aliasing per block");
    const auto& sequence = sequences[blockIdx.y];
    state_in = static_cast<const StateT*>(sequence.state.recurrent_in);
    state_out = static_cast<StateT*>(sequence.state.recurrent_out);
    replay_capture = sequence.replay;
    rows = sequence.rows;
    const std::size_t offset = sequence.row_offset;
    conv_out += offset * conv_row_stride;
    if (alpha_buf)
      alpha_buf += offset * projection_row_stride;
    if (beta_buf)
      beta_buf += offset * projection_row_stride;
    if (gate)
      gate += offset * inner_row_stride;
    if (out_buf)
      out_buf += offset * inner_row_stride;
  }
  // BF16 keeps its per-token storage transitions (the rejected #138 route).

  constexpr unsigned threads = Resident ? 128 : 256;
  const std::uint32_t key_dim = Resident ? 128 : key_dimension;
  const std::uint32_t val_dim = Resident ? 128 : value_dimension;
  const std::uint32_t h = blockIdx.x;
  if (h >= num_heads)
    return;

  const std::size_t tid = threadIdx.x;
  __builtin_assume(tid < threads);
  // The vector path stages one wave's four-wide loads. Wider or unaligned
  // heads stream normalized operands directly from their packed row.
  const bool vector_tile =
      Resident || (key_dim <= recurrent::kDeltaHeadTile && key_dim % 4 == 0);

  // opt-c191-ssm-rows: block `h` owns head h's recurrent state exclusively, so
  // walking `rows` consecutive verification rows here reproduces exactly the
  // sequence of updates that `rows` separate launches produced.
  __shared__ float s_k[recurrent::kDeltaHeadTile];
  __shared__ float s_q[recurrent::kDeltaHeadTile];
  __shared__ float s_norm[2];
  __shared__ float s_warp_k[8];
  __shared__ float s_warp_q[8];
  __shared__ float s_val_warp[8];

  const std::size_t head_offset =
      (static_cast<std::size_t>(layer_idx) * num_heads + h) * key_dim * val_dim;
  const StateT* s_matrix_in = state_in + head_offset;
  StateT* s_matrix = state_out + head_offset;

  // Keep each state row in FP32 registers across the verification/replay
  // block; FP16 storage therefore rounds once per pass. Generic shapes and
  // BF16 storage retain their per-token storage transitions.
  float4 resident[Resident ? 32 : 1];
  if constexpr (Resident) {
#pragma unroll
    for (std::size_t vi = 0; vi < 32; ++vi)
      resident[vi] = detail::LoadRecurrentState4(s_matrix_in + tid * 128, vi);
  }

  for (std::uint32_t row = 0; row < rows; ++row) {
    const float* q_ptr =
        conv_out + (static_cast<std::size_t>(row) * conv_row_stride);
    const float* k_ptr = q_ptr + (num_key_heads * key_dim);
    const float* v_ptr = q_ptr + (num_key_heads * key_dim * 2);

    const std::uint32_t kh_idx = h % num_key_heads;
    const float* q_h = q_ptr + (kh_idx * key_dim);
    const float* k_h = k_ptr + (kh_idx * key_dim);
    const float* v_h = v_ptr + (h * val_dim);
    float* o_h = nullptr;
    if constexpr (WriteOutput) {
      o_h = out_buf + (static_cast<std::size_t>(row) * inner_row_stride) +
            (h * val_dim);
    }
    const float* row_alpha = (alpha_buf != nullptr)
                                 ? alpha_buf + (static_cast<std::size_t>(row) *
                                                projection_row_stride)
                                 : nullptr;
    const float* row_beta =
        (beta_buf != nullptr)
            ? beta_buf + (static_cast<std::size_t>(row) * projection_row_stride)
            : nullptr;
    const float* row_gate =
        (gate != nullptr)
            ? gate + (static_cast<std::size_t>(row) * inner_row_stride)
            : nullptr;

    // 1. Decay & learning rate: alpha = exp(ssm_a * softplus(alpha + dt)), beta
    // = sigmoid(beta)
    const float dt = (ssm_dt != nullptr) ? ssm_dt[h] : 0.0F;
    const float a_val = (ssm_a != nullptr) ? ssm_a[h] : -0.05F;
    const float alpha_in = (row_alpha != nullptr) ? row_alpha[h] : 0.0F;
    const float beta_in = (row_beta != nullptr) ? row_beta[h] : 0.0F;

    if (tid == 0 && replay_capture.alpha != nullptr &&
        replay_capture.beta != nullptr && replay_capture.position != nullptr &&
        replay_capture.enabled != nullptr && replay_capture.enabled[0] != 0U) {
      const auto offset =
          recurrent::ReplaySlot(layer_idx, replay_capture.capacity,
                                replay_capture.position[row]) *
              num_heads +
          h;
      replay_capture.alpha[offset] = alpha_in;
      replay_capture.beta[offset] = beta_in;
    }

    const float alpha_h = recurrent::Decay(alpha_in, a_val, dt);
    const float beta_h = recurrent::Beta(beta_in);

    const recurrent::DeltaRule rule{alpha_h, beta_h};

    // 2. Normalize key ||k_h||_2 and query ||q_h||_2 in parallel
    const std::size_t lane_id = tid & 31u;
    const std::size_t warp_id = tid >> 5u;

    float local_k_sq = 0.0F;
    float local_q_sq = 0.0F;
    for (unsigned c = tid; c < key_dim; c += threads) {
      const float k = k_h[c];
      local_k_sq += k * k;
      if (vector_tile)
        s_k[c] = k;
      if constexpr (WriteOutput) {
        const float q = q_h[c];
        local_q_sq += q * q;
        if (vector_tile)
          s_q[c] = q;
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      local_k_sq += __shfl_xor(local_k_sq, off);
      if constexpr (WriteOutput)
        local_q_sq += __shfl_xor(local_q_sq, off);
    }
    if (lane_id == 0) {
      s_warp_k[warp_id] = local_k_sq;
      if constexpr (WriteOutput)
        s_warp_q[warp_id] = local_q_sq;
    }
    __syncthreads();

    float inv_k_norm = 0.0F;
    float inv_q_norm = 0.0F;
    // Resident waves repeat the same ordered four-term sum. This removes the
    // broadcast barrier without changing the normalization arithmetic.
    if (Resident || tid == 0) {
      float k_sq = 0.0F, q_sq = 0.0F;
      constexpr unsigned num_warps = threads / 32;
      for (std::size_t w = 0; w < num_warps; ++w) {
        k_sq += s_warp_k[w];
        if constexpr (WriteOutput)
          q_sq += s_warp_q[w];
      }
      inv_k_norm = 1.0F / sqrtf(k_sq + 1e-6F);
      if constexpr (WriteOutput)
        inv_q_norm = 1.0F / sqrtf(q_sq + 1e-6F);
      if constexpr (!Resident) {
        s_norm[0] = inv_k_norm;
        if constexpr (WriteOutput)
          s_norm[1] = inv_q_norm;
      }
    }
    if constexpr (!Resident) {
      __syncthreads();
      inv_k_norm = s_norm[0];
      if constexpr (WriteOutput)
        inv_q_norm = s_norm[1];
    }

    const float q_scale =
        WriteOutput ? (1.0F / sqrtf(static_cast<float>(key_dim))) * inv_q_norm
                    : 0.0F;
    if (vector_tile && tid < key_dim) {
      s_k[tid] *= inv_k_norm;
      if constexpr (WriteOutput)
        s_q[tid] *= q_scale;
    }
    __syncthreads();

    // 3. Associative retrieval & state update with vectorized float4
    for (std::size_t j = tid; j < val_dim; j += threads) {
      StateT* s_row = s_matrix + (j * key_dim);
      // Only the first row of a diverging pass reads the pinned tile; later
      // rows read what this launch stored.
      const StateT* s_row_in =
          (Diverge && row == 0) ? s_matrix_in + (j * key_dim) : s_row;
      if (!vector_tile) {
        float prediction = 0;
        for (unsigned c = 0; c < key_dim; ++c)
          prediction +=
              rule.Dot(rule.DecayState(static_cast<float>(s_row_in[c])),
                       k_h[c] * inv_k_norm);
        const float delta = rule.Gain(rule.Error(v_h[j], prediction));
        float y = 0;
        for (unsigned c = 0; c < key_dim; ++c) {
          const float value =
              rule.Correct(rule.DecayState(static_cast<float>(s_row_in[c])),
                           k_h[c] * inv_k_norm, delta);
          if constexpr (std::is_same_v<StateT, __half>)
            s_row[c] = __float2half_rn(detail::SaturateRecurrentHalf(value));
          else
            s_row[c] = static_cast<StateT>(value);
          if constexpr (WriteOutput)
            y += rule.Dot(value, q_h[c] * q_scale);
        }
        if constexpr (WriteOutput)
          o_h[j] = y;
        continue;
      }
      const float4* k4 = reinterpret_cast<const float4*>(s_k);
      const float4* q4 = reinterpret_cast<const float4*>(s_q);

      const std::size_t key_vec = Resident ? 32 : key_dim / 4;

      float u_j = 0.0F;
#pragma unroll
      for (std::size_t vi = 0; vi < key_vec; ++vi) {
        float4 st;
        if constexpr (Resident)
          st = resident[vi];
        else
          st = detail::LoadRecurrentState4(s_row_in, vi);
        const float4 kv = k4[vi];
        st = rule.DecayState(st);
        if constexpr (Resident) {
          asm volatile(""
                       : "+v"(st.x), "+v"(st.y), "+v"(st.z), "+v"(st.w)
                       :
                       : "memory");
          resident[vi] = st;
        }
        u_j += rule.Dot(st, kv);
      }
      const float d_j = rule.Gain(rule.Error(v_h[j], u_j));

      float o_j = 0.0F;
#pragma unroll
      for (std::size_t vi = 0; vi < key_vec; ++vi) {
        float4 st;
        if constexpr (Resident)
          st = resident[vi];
        else
          st = rule.DecayState(detail::LoadRecurrentState4(s_row_in, vi));
        const float4 kv = k4[vi];
        const float4 qv = WriteOutput ? q4[vi] : float4{};
        st = rule.Correct(st, kv, d_j);
        if constexpr (Resident) {
          asm volatile(""
                       : "+v"(st.x), "+v"(st.y), "+v"(st.z), "+v"(st.w)
                       :
                       : "memory");
          resident[vi] = st;
        } else
          detail::StoreRecurrentState4(s_row, vi, st);
        if constexpr (WriteOutput)
          o_j += rule.Dot(st, qv);
        if constexpr (Resident && WriteOutput)
          asm volatile("" : "+v"(o_j) : : "memory");
      }
      if constexpr (WriteOutput)
        o_h[j] = o_j;
    }
    __syncthreads();

    // Replay only consumes recurrent state. The barrier above prevents the
    // next row from overwriting shared keys while another wave uses them.
    if constexpr (!WriteOutput)
      continue;

    // 4. Per-head RMSNorm on o_h with warp reductions
    float val_sq = 0.0F;
    for (unsigned j = tid; j < val_dim; j += threads)
      val_sq += o_h[j] * o_h[j];
    for (int off = 16; off > 0; off >>= 1) {
      val_sq += __shfl_xor(val_sq, off);
    }
    if (lane_id == 0) {
      s_val_warp[warp_id] = val_sq;
    }
    __syncthreads();

    float rms = 0.0F;
    if (Resident || tid == 0) {
      float total_sq = 0.0F;
      constexpr unsigned num_warps = threads / 32;
      for (std::size_t w = 0; w < num_warps; ++w) {
        total_sq += s_val_warp[w];
      }
      const float mean_sq = total_sq / static_cast<float>(val_dim);
      rms = rsqrtf(mean_sq + 1e-6F);
      if constexpr (!Resident)
        s_norm[0] = rms;
    }
    if constexpr (!Resident) {
      __syncthreads();
      rms = s_norm[0];
    }

    for (unsigned j = tid; j < val_dim; j += threads) {
      const float w = (ssm_norm != nullptr) ? ssm_norm[j] : 1.0F;
      float val = o_h[j] * rms * w;
      if (row_gate != nullptr) {
        const float g = row_gate[h * val_dim + j];
        const float sig = activation::GatedValue(1.0F, g);
        val *= (g * sig);  // SiLU gating
      }
      o_h[j] = val;
    }
    __syncthreads();
  }
  if constexpr (Resident) {
    // Transpose four float4 columns within each four-lane group. Each store
    // then writes 64 contiguous bytes per value row, without changing layout.
    const unsigned peer = tid & 3U;
    const std::size_t group_row = (tid & ~std::size_t{3}) * 128;
#pragma unroll
    for (std::size_t vi = 0; vi < 32; vi += 4) {
      // Scalar selections keep the exchanges in registers. Selecting float4
      // aggregates here materializes private storage in the generated code.
      float ax = resident[vi].x, ay = resident[vi].y, az = resident[vi].z,
            aw = resident[vi].w;
      float bx = resident[vi + 1].x, by = resident[vi + 1].y,
            bz = resident[vi + 1].z, bw = resident[vi + 1].w;
      float cx = resident[vi + 2].x, cy = resident[vi + 2].y,
            cz = resident[vi + 2].z, cw = resident[vi + 2].w;
      float dx = resident[vi + 3].x, dy = resident[vi + 3].y,
            dz = resident[vi + 3].z, dw = resident[vi + 3].w;
      // Bound exchange temporaries to this group to prevent hoisting/spills.
      asm volatile(""
                   : "+v"(ax), "+v"(ay), "+v"(az), "+v"(aw), "+v"(bx), "+v"(by),
                     "+v"(bz), "+v"(bw), "+v"(cx), "+v"(cy), "+v"(cz), "+v"(cw),
                     "+v"(dx), "+v"(dy), "+v"(dz), "+v"(dw)
                   :
                   : "memory");
      const auto transpose = [&](float& left, float& right, unsigned bit) {
        const bool other = (tid & bit) != 0;
        const float received = __shfl_xor(other ? left : right, bit);
        left = other ? received : left;
        right = other ? right : received;
      };
      transpose(ax, bx, 1);
      transpose(ay, by, 1);
      transpose(az, bz, 1);
      transpose(aw, bw, 1);
      transpose(cx, dx, 1);
      transpose(cy, dy, 1);
      transpose(cz, dz, 1);
      transpose(cw, dw, 1);
      transpose(ax, cx, 2);
      transpose(ay, cy, 2);
      transpose(az, cz, 2);
      transpose(aw, cw, 2);
      transpose(bx, dx, 2);
      transpose(by, dy, 2);
      transpose(bz, dz, 2);
      transpose(bw, dw, 2);
      detail::StoreRecurrentState4(s_matrix + group_row, vi + peer,
                                   float4{ax, ay, az, aw});
      detail::StoreRecurrentState4(s_matrix + group_row + 128, vi + peer,
                                   float4{bx, by, bz, bw});
      detail::StoreRecurrentState4(s_matrix + group_row + 256, vi + peer,
                                   float4{cx, cy, cz, cw});
      detail::StoreRecurrentState4(s_matrix + group_row + 384, vi + peer,
                                   float4{dx, dy, dz, dw});
      asm volatile("" ::: "memory");
    }
  }
}

}  // namespace gufo::hip
