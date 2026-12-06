#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/core/hip/detail/gemv_dispatcher.hpp"
#include "src/kernels/rocm/gemm/row_group.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"

namespace gufo::hip {

template<std::uint32_t WavesPerBlock>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void Wave32FusedQuantSwiGLUGEMVKernel_1Row(const void* __restrict__ gate_w,
                                               core::GgmlType gate_type,
                                               const void* __restrict__ up_w,
                                               core::GgmlType up_type,
                                               const float* __restrict__ x,
                                               float* __restrict__ out,
                                               std::size_t M, std::size_t K) {
  const std::size_t tid = threadIdx.x;
  const std::size_t lane_id = tid & 31u;
  const std::size_t warp_id = tid >> 5u;
  const std::size_t m = (blockIdx.x * WavesPerBlock) + warp_id;
  if (m >= M) {
    return;
  }

  const float dot_gate =
      QuantWarpBlockDot(gate_type, gate_w, m, x, K, lane_id, 0, 1);
  const float dot_up = QuantWarpBlockDot(up_type, up_w, m, x, K, lane_id, 0, 1);

  if (lane_id == 0) {
    const float sig_g = 1.0F / (1.0F + expf(-dot_gate));
    out[m] = (dot_gate * sig_g) * dot_up;
  }
}

template<std::uint32_t WavesPerBlock,
         core::GgmlType StaticType = core::GgmlType::kF32,
         core::GgmlType StaticUpType = StaticType>
__launch_bounds__(WavesPerBlock * 32, 4) __global__
    void Wave32FusedQuantSwiGLUGEMVKernel_2Rows(const void* __restrict__ gate_w,
                                                core::GgmlType gate_type,
                                                const void* __restrict__ up_w,
                                                core::GgmlType up_type,
                                                const float* __restrict__ x,
                                                float* __restrict__ out,
                                                std::size_t M, std::size_t K) {
  if constexpr (StaticType != core::GgmlType::kF32) {
    gate_type = StaticType;
  }
  if constexpr (StaticUpType != core::GgmlType::kF32) {
    up_type = StaticUpType;
  }
  const std::size_t tid = threadIdx.x;
  const std::size_t lane_id = tid & 31u;
  const std::size_t warp_id = tid >> 5u;
  const std::size_t pair_idx = (blockIdx.x * WavesPerBlock) + warp_id;
  const std::size_t m0 = pair_idx * 2;
  const std::size_t m1 = m0 + 1;
  if (m0 >= M) {
    return;
  }

  const auto dot = [&](const void* weight, core::GgmlType type,
                       std::size_t row) {
    return QuantWarpBlockDot(type, weight, row, x, K, lane_id, 0, 1);
  };
  const float dot_g0 = dot(gate_w, gate_type, m0),
              dot_u0 = dot(up_w, up_type, m0);
  const float dot_g1 = m1 < M ? dot(gate_w, gate_type, m1) : 0.0F;
  const float dot_u1 = m1 < M ? dot(up_w, up_type, m1) : 0.0F;

  if (lane_id == 0) {
    const float sig_g0 = 1.0F / (1.0F + expf(-dot_g0));
    out[m0] = (dot_g0 * sig_g0) * dot_u0;
    if (m1 < M) {
      const float sig_g1 = 1.0F / (1.0F + expf(-dot_g1));
      out[m1] = (dot_g1 * sig_g1) * dot_u1;
    }
  }
}

void LaunchFusedSwiGLUGEMV(const void* gate_w, core::GgmlType gate_type,
                           const void* up_w, core::GgmlType up_type,
                           const float* x, float* out,
                           std::size_t intermediate_size,
                           std::size_t hidden_size, hipStream_t stream) {
  const auto dense = [](core::GgmlType t) {
    return t == core::GgmlType::kBF16 || t == core::GgmlType::kF16 ||
           t == core::GgmlType::kF32;
  };
  if (dense(gate_type) || dense(up_type)) {
    const gemm::SwiGluRows map{{gate_w, gate_type, nullptr, intermediate_size},
                               {up_w, up_type, nullptr, intermediate_size},
                               x,
                               out};
    gemm::LaunchRowMap(map, 1, intermediate_size, hidden_size, stream);
    return;
  }
  {
    constexpr std::uint32_t kWavesPerBlock = 4;
    constexpr std::uint32_t kBlockThreads = kWavesPerBlock * 32;

    if (intermediate_size >= 2 && (intermediate_size % 2 == 0)) {
      const std::size_t num_pairs = intermediate_size / 2;
      const std::size_t grid =
          (num_pairs + kWavesPerBlock - 1) / kWavesPerBlock;
      const auto launch = [&]<core::GgmlType StaticType,
                              core::GgmlType StaticUpType = StaticType>() {
        Wave32FusedQuantSwiGLUGEMVKernel_2Rows<kWavesPerBlock, StaticType,
                                               StaticUpType>
            <<<grid, kBlockThreads, 0, stream>>>(
                gate_w, gate_type, up_w, up_type, x, out, intermediate_size,
                hidden_size);
      };
      if (gate_type == up_type) {
        switch (gate_type) {
          case core::GgmlType::kQ4_K:
            launch.template operator()<core::GgmlType::kQ4_K>();
            return;
          case core::GgmlType::kQ5_K:
            launch.template operator()<core::GgmlType::kQ5_K>();
            return;
          case core::GgmlType::kIQ4_XS:
            launch.template operator()<core::GgmlType::kIQ4_XS>();
            return;
          default:
            break;
        }
      }
      // Mixed-format FFNs benefit from specializing each projection while
      // keeping the same dot products and SwiGLU arithmetic.
      if (gate_type == core::GgmlType::kQ4_K) {
        if (up_type == core::GgmlType::kQ5_K) {
          launch.template
          operator()<core::GgmlType::kQ4_K, core::GgmlType::kQ5_K>();
          return;
        }
        if (up_type == core::GgmlType::kIQ4_XS) {
          launch.template
          operator()<core::GgmlType::kQ4_K, core::GgmlType::kIQ4_XS>();
          return;
        }
      }
      if (gate_type == core::GgmlType::kIQ4_XS) {
        if (up_type == core::GgmlType::kQ4_K) {
          launch.template
          operator()<core::GgmlType::kIQ4_XS, core::GgmlType::kQ4_K>();
          return;
        }
        if (up_type == core::GgmlType::kQ5_K) {
          launch.template
          operator()<core::GgmlType::kIQ4_XS, core::GgmlType::kQ5_K>();
          return;
        }
      }
      launch.template operator()<core::GgmlType::kF32>();
      return;
    }

    const std::size_t grid =
        (intermediate_size + kWavesPerBlock - 1) / kWavesPerBlock;
    Wave32FusedQuantSwiGLUGEMVKernel_1Row<kWavesPerBlock>
        <<<grid, kBlockThreads, 0, stream>>>(gate_w, gate_type, up_w, up_type,
                                             x, out, intermediate_size,
                                             hidden_size);
    return;
  }
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
