#include "src/kernels/rocm/activation/swiglu.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <utility>

#include "src/kernels/rocm/elementwise/rotation.hpp"
#include "src/kernels/rocm/elementwise/rows.hpp"
#include "src/kernels/rocm/gemm/half_wmma.hpp"
#include "src/kernels/rocm/norm/rows.hpp"

namespace gufo::hip {
void LaunchBatchedRMSNormFp16(const float* x, const float* residual,
                              const float* weight, float* sum_out, void* out,
                              std::size_t batch, std::size_t dim, float eps,
                              hipStream_t stream, const std::uint32_t* signs) {
  norm::RmsRows(x, dim, weight, nullptr, dim, dim, batch, eps, stream,
                static_cast<_Float16*>(out), nullptr, 1, signs, residual,
                sum_out);
}
void LaunchBatchedSwiGLURotateFp16(const float* gate, const float* up,
                                   void* out_fp16, std::size_t batch,
                                   std::size_t k, const std::uint32_t* signs,
                                   hipStream_t stream) {
  auto* out = static_cast<_Float16*>(out_fp16);
  elementwise::RotateSegments(
      k, batch, signs,
      [gate, up] __device__(std::size_t i) {
        const float g = gate[i];
        return (g * activation::GatedValue(1.F, g)) * up[i];
      },
      [out] __device__(std::size_t i, float v) {
        out[i] = static_cast<_Float16>(v);
      },
      stream);
}
void LaunchFloatToFp16(const float* x, void* y, std::size_t n,
                       hipStream_t stream) {
  elementwise::Convert(x, static_cast<_Float16*>(y), n, stream);
}
void LaunchBatchedSwiGLUFp16(const float* gate, const float* up, void* out,
                             std::size_t n, hipStream_t stream) {
  activation::SwiGlu(gate, up, nullptr, nullptr, 1, n, n, stream,
                     static_cast<__half*>(out));
}
template<HalfEpilogue Epilogue>
void DirectGemm(gufo::core::GgmlType type, const void* w, const void* x,
                float* y, std::size_t batch, std::size_t m, std::size_t k,
                const float* gate, hipStream_t stream) {
  const auto launch = [&]<gufo::core::GgmlType Type>() {
    constexpr bool LargeKvTile = Type == gufo::core::GgmlType::kQ4_K ||
                                 Type == gufo::core::GgmlType::kQ5_K ||
                                 Type == gufo::core::GgmlType::kQ6_K ||
                                 Type == gufo::core::GgmlType::kQ8_0;
    const auto large = [&]<bool Full>() {
      HalfPrefillGemmKernel<256, 256, 8, 4, Type, Epilogue, Full>
          <<<dim3((batch + 255) / 256, (m + 255) / 256), 1024, 0, stream>>>(
              w, static_cast<const short*>(x), y, batch, m, k, gate);
    };
    if (Epilogue == HalfEpilogue::kSwiGLU || m >= 4096 ||
        (LargeKvTile && m >= 1024 && batch >= 1024)) {
      // Only Q4/Q5 benefit from removing the tail checks on complete tiles.
      // Other formats retain the general kernel's better register schedule.
      if constexpr (Type == gufo::core::GgmlType::kQ4_K ||
                    Type == gufo::core::GgmlType::kQ5_K) {
        if (m % 256 == 0 && batch % 256 == 0) {
          large.template operator()<true>();
          return;
        }
      }
      large.template operator()<false>();
    } else if constexpr (Epilogue != HalfEpilogue::kSwiGLU) {
      if (m >= 1024) {
        HalfPrefillGemmKernel<64, 128, 2, 4, Type, Epilogue>
            <<<dim3((batch + 127) / 128, (m + 63) / 64), 256, 0, stream>>>(
                w, static_cast<const short*>(x), y, batch, m, k, nullptr);
      } else {
        HalfPrefillGemmKernel<32, 64, 2, 2, Type, Epilogue>
            <<<dim3((batch + 63) / 64, (m + 31) / 32), 128, 0, stream>>>(
                w, static_cast<const short*>(x), y, batch, m, k, nullptr);
      }
    }
  };
  using enum core::GgmlType;
  if (!DispatchHalfWeights<kIQ4_NL, kQ8_0, kQ3_K, kIQ3_S>(type, launch))
    throw std::runtime_error("unexpected half prefill weight format");
}
namespace {
// Slice partials [slice][token][row] summed in slice order.
__global__ void SumSplitPartials(const float* __restrict__ partials,
                                 float* __restrict__ y, unsigned slices,
                                 std::size_t n) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  float sum = partials[i];
  for (unsigned z = 1; z < slices; ++z)
    sum = __fadd_rn(sum, partials[z * n + i]);
  y[i] = sum;
}
}  // namespace

bool UnquantizedF16Gemm(const void* w, const __half* x, float* y,
                        std::size_t rows, std::size_t m, std::size_t k,
                        hipStream_t stream, float* split_partials,
                        std::size_t input_stride, std::size_t output_stride) {
  input_stride = input_stride ? input_stride : k;
  output_stride = output_stride ? output_stride : m;
  if (!w || !x || !y || !rows || !m || !k || input_stride < k ||
      output_stride < m || !std::in_range<int>(rows) ||
      !std::in_range<int>(m) || !std::in_range<int>(k))
    return false;
  using enum HalfEpilogue;
  const auto launch = [&]<int BM, int BN, int WN, bool Whole,
                          HalfEpilogue Epilogue = kStore>(dim3 grid) {
    HalfPrefillGemmKernel<BM, BN, 4, WN, core::GgmlType::kF16, Epilogue, Whole>
        <<<grid, 4 * WN * 32, 0, stream>>>(
            w, reinterpret_cast<const short*>(x),
            Epilogue == kSplitKStore ? split_partials : y, rows, m, k, nullptr,
            nullptr, nullptr, 3, input_stride, output_stride);
  };
  const dim3 grid((rows + 63) / 64, (m + 127) / 128);
  const bool skinny = rows <= 16, aligned = k % 16 == 0;
  dim3 split_grid(grid.x, (m + kF16SplitTile - 1) / kF16SplitTile);
  const auto tiles = std::size_t(split_grid.x) * split_grid.y;
  // Only deep K pays for the slice partials and their sum (KNOWHOW 11h).
  if (split_partials && aligned && k >= 64 * 64 && output_stride == m &&
      grid.x <= 2 && tiles < kF16SplitMaxBlocks / 2)
    split_grid.z = std::min(kF16SplitMaxBlocks / tiles,
                            k / (8 * std::clamp<std::size_t>(rows, 16, 64)));
  const bool split = split_grid.z > 1;
  if (!split && aligned)
    launch.template operator()<128, 64, 2, true>(grid);
  else if (!split)
    launch.template operator()<128, 64, 2, false>(grid);
  if (!split)
    return hipGetLastError() == hipSuccess;
  if (skinny)
    launch.template operator()<64, 16, 1, true, kSplitKStore>(split_grid);
  else
    launch.template operator()<64, 64, 2, true, kSplitKStore>(split_grid);
  const std::size_t n = rows * m;
  SumSplitPartials<<<(n + 255) / 256, 256, 0, stream>>>(split_partials, y,
                                                        split_grid.z, n);
  return hipGetLastError() == hipSuccess;
}

void LaunchBatchedQuantGEMMFp16(gufo::core::GgmlType type, const void* w,
                                const void* x, float* y, std::size_t batch,
                                std::size_t m, std::size_t k,
                                hipStream_t stream) {
  DirectGemm<HalfEpilogue::kStore>(type, w, x, y, batch, m, k, nullptr, stream);
}
void LaunchBatchedQuantGEMMSwiGLUFp16(gufo::core::GgmlType type, const void* w,
                                      const void* x, const float* gate, void* y,
                                      std::size_t batch, std::size_t m,
                                      std::size_t k, hipStream_t stream) {
  DirectGemm<HalfEpilogue::kSwiGLU>(type, w, x, static_cast<float*>(y), batch,
                                    m, k, gate, stream);
}

void LaunchBatchedQuantGEMMResidualFp16(gufo::core::GgmlType type,
                                        const void* w, const void* x,
                                        float* residual, std::size_t batch,
                                        std::size_t m, std::size_t k,
                                        hipStream_t stream) {
  DirectGemm<HalfEpilogue::kResidual>(type, w, x, residual, batch, m, k,
                                      nullptr, stream);
}

bool TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
    gufo::core::GgmlType gate_type, gufo::core::GgmlType up_type,
    const void* gate_weights, const void* up_weights, const void* x, void* y,
    std::size_t batch, std::size_t m, std::size_t k, void* token_fragments,
    hipStream_t stream) {
  if (!SupportsDualHalfGate(gate_type, up_type, k) || !batch || !m || !k)
    return false;
  // Tokens in registers from fragment-major tiles, weights alone through LDS:
  // 3-7 % faster than the LDS-fed 256x256 tile at 512-2048 rows, permute
  // included (KNOWHOW "C01c").
  const std::size_t chunks = HalfTokenFragmentBytes(batch, k) / 16;
  HalfTokenFragmentsKernel<<<(chunks + 255) / 256, 256, 0, stream>>>(
      static_cast<const uint4*>(x), static_cast<uint4*>(token_fragments),
      batch, k / 16, k / 8, chunks);
  const auto launch =
      [&]<gufo::core::GgmlType Type, gufo::core::GgmlType UpType = Type>() {
        const auto tile = [&]<bool Full>() {
          HalfPrefillGemmKernel<128, 256, 1, 8, Type, HalfEpilogue::kGateUp,
                                Full, UpType, 0, 0, 4, true>
              <<<dim3((batch + 255) / 256, (m + 63) / 64), 256, 0, stream>>>(
                  gate_weights, static_cast<const short*>(token_fragments),
                  static_cast<float*>(y), batch, m, k, nullptr, up_weights);
        };
        if constexpr ((Type == gufo::core::GgmlType::kQ4_K ||
                       Type == gufo::core::GgmlType::kQ5_K) &&
                      (UpType == gufo::core::GgmlType::kQ4_K ||
                       UpType == gufo::core::GgmlType::kQ5_K)) {
          if (m % 64 == 0 && batch % 256 == 0) {
            tile.template operator()<true>();
            return;
          }
        }
        tile.template operator()<false>();
      };
  return DispatchDualHalfGate(gate_type, up_type, launch);
}

}  // namespace gufo::hip
#endif
