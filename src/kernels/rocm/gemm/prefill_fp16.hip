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
                              hipStream_t stream, const std::uint32_t* signs,
                              HalfLayout layout) {
  norm::RmsRows(x, dim, weight, nullptr, dim, dim, batch, eps, stream,
                static_cast<_Float16*>(out), nullptr, 1, signs, residual,
                sum_out, nullptr, layout);
}
void LaunchBatchedSwiGLURotateFp16(const float* gate, const float* up,
                                   void* out_fp16, std::size_t batch,
                                   std::size_t k, const std::uint32_t* signs,
                                   hipStream_t stream, HalfLayout layout) {
  auto* out = static_cast<_Float16*>(out_fp16);
  const bool fragments = layout == HalfLayout::kFragments;
  elementwise::RotateSegments(
      k, batch, signs,
      [gate, up] __device__(std::size_t i) {
        const float g = gate[i];
        return (g * activation::GatedValue(1.F, g)) * up[i];
      },
      [out, k, fragments] __device__(std::size_t i, float v) {
        out[fragments ? HalfFragmentOffset(i / k, i % k, k) : i] =
            static_cast<_Float16>(v);
      },
      stream);
}
void LaunchFloatToFp16(const float* x, void* y, std::size_t n,
                       hipStream_t stream) {
  elementwise::Convert(x, static_cast<_Float16*>(y), n, stream);
}
namespace {
// One thread per 8 consecutive values of a row: one 16-byte fragment store.
__global__ void FloatToHalfFragmentsKernel(const float4* __restrict__ x,
                                           uint4* __restrict__ y,
                                           std::size_t k, std::size_t chunks) {
  const std::size_t c = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (c >= chunks)
    return;
  const float4 lo = x[2 * c], hi = x[2 * c + 1];
  const _Float16 h[8] = {
      static_cast<_Float16>(lo.x), static_cast<_Float16>(lo.y),
      static_cast<_Float16>(lo.z), static_cast<_Float16>(lo.w),
      static_cast<_Float16>(hi.x), static_cast<_Float16>(hi.y),
      static_cast<_Float16>(hi.z), static_cast<_Float16>(hi.w)};
  const std::size_t row = c / (k / 8), col = (c % (k / 8)) * 8;
  y[HalfFragmentOffset(row, col, k) / 8] = __builtin_bit_cast(uint4, h);
}
}  // namespace
void LaunchFloatToHalfFragments(const float* x, void* y, std::size_t rows,
                                std::size_t k, hipStream_t stream) {
  if (!HalfFragmentWidth(k))
    throw std::invalid_argument("fragment-major FP16 rows need k % 16 == 0");
  const std::size_t chunks = rows * k / 8;
  if (chunks)
    FloatToHalfFragmentsKernel<<<(chunks + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const float4*>(x), static_cast<uint4*>(y), k, chunks);
}
void LaunchBatchedSwiGLUFp16(const float* gate, const float* up, void* out,
                             std::size_t n, hipStream_t stream) {
  activation::SwiGlu(gate, up, nullptr, nullptr, 1, n, n, stream,
                     static_cast<__half*>(out));
}
template<HalfEpilogue Epilogue, HalfTokens Tokens>
void DirectGemm(gufo::core::GgmlType type, const void* w, const void* x,
                float* y, std::size_t batch, std::size_t m, std::size_t k,
                const float* gate, hipStream_t stream) {
  const auto launch = [&]<gufo::core::GgmlType Type>() {
    constexpr bool LargeKvTile = Type == gufo::core::GgmlType::kQ4_K ||
                                 Type == gufo::core::GgmlType::kQ5_K ||
                                 Type == gufo::core::GgmlType::kQ6_K ||
                                 Type == gufo::core::GgmlType::kQ8_0;
    constexpr bool Q45 = Type == gufo::core::GgmlType::kQ4_K ||
                         Type == gufo::core::GgmlType::kQ5_K;
    if constexpr (Tokens == HalfTokens::kFragments &&
                  Type != gufo::core::GgmlType::kIQ3_S) {
      // Tokens in registers, weights alone through LDS (KNOWHOW "C07").
      // IQ3_S keeps its own operand orientation on the LDS-fed loop.
      if (HalfRegisterTokens(m, k)) {
        const auto tile = [&]<bool Full>() {
          HalfPrefillGemmKernel<128, 256, 1, 8, Type, Epilogue, Full, Type, 0,
                                0, 4, HalfTokens::kRegisters>
              <<<dim3((batch + 255) / 256, (m + 127) / 128), 256, 0,
                 stream>>>(w, static_cast<const short*>(x), y, batch, m, k,
                           gate);
        };
        if (Q45 && m % 128 == 0 && batch % 256 == 0)
          tile.template operator()<Q45>();
        else
          tile.template operator()<false>();
        return;
      }
    }
    const auto large = [&]<bool Full>() {
      HalfPrefillGemmKernel<256, 256, 8, 4, Type, Epilogue, Full, Type, 0, 0,
                            4, Tokens>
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
        HalfPrefillGemmKernel<64, 128, 2, 4, Type, Epilogue, false, Type, 0,
                              0, 4, Tokens>
            <<<dim3((batch + 127) / 128, (m + 63) / 64), 256, 0, stream>>>(
                w, static_cast<const short*>(x), y, batch, m, k, nullptr);
      } else {
        HalfPrefillGemmKernel<32, 64, 2, 2, Type, Epilogue, false, Type, 0, 0,
                              4, Tokens>
            <<<dim3((batch + 63) / 64, (m + 31) / 32), 128, 0, stream>>>(
                w, static_cast<const short*>(x), y, batch, m, k, nullptr);
      }
    }
  };
  using enum core::GgmlType;
  if (!DispatchHalfWeights<kIQ4_NL, kQ8_0, kQ3_K, kIQ3_S>(type, launch))
    throw std::runtime_error("unexpected half prefill weight format");
}
template<HalfEpilogue Epilogue>
void LayoutGemm(HalfLayout layout, gufo::core::GgmlType type, const void* w,
                const void* x, float* y, std::size_t batch, std::size_t m,
                std::size_t k, const float* gate, hipStream_t stream) {
  if (layout == HalfLayout::kFragments &&
      (!HalfFragmentWidth(k) ||
       (Epilogue == HalfEpilogue::kSwiGLU && !HalfFragmentWidth(m))))
    throw std::invalid_argument("fragment-major FP16 rows need k % 16 == 0");
  if (layout == HalfLayout::kFragments)
    DirectGemm<Epilogue, HalfTokens::kFragments>(type, w, x, y, batch, m, k,
                                                 gate, stream);
  else
    DirectGemm<Epilogue, HalfTokens::kRows>(type, w, x, y, batch, m, k, gate,
                                            stream);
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
  for (unsigned z = 1; z < slices; ++z) {
#pragma clang fp contract(off) reassociate(off)
    sum = sum + partials[z * n + i];
  }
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
  const std::size_t slices = F16Slices(k);
  const int slice_steps = slices > 1 ? int(kF16SliceK / 16) : 0;
  const auto launch = [&]<int BM, int BN, int WN, bool Whole,
                          HalfEpilogue Epilogue = kStore>(dim3 grid) {
    HalfPrefillGemmKernel<BM, BN, 4, WN, core::GgmlType::kF16, Epilogue, Whole>
        <<<grid, 4 * WN * 32, 0, stream>>>(
            w, reinterpret_cast<const short*>(x),
            Epilogue == kSplitKStore ? split_partials : y, rows, m, k, nullptr,
            nullptr, nullptr, 3, input_stride, output_stride, slice_steps);
  };
  const dim3 grid((rows + 63) / 64, (m + 127) / 128);
  const bool skinny = rows <= 16, aligned = k % 16 == 0;
  const dim3 split_grid(grid.x, (m + kF16SplitTile - 1) / kF16SplitTile,
                        slices);
  // Only deep K pays for the slice partials and their sum (KNOWHOW 11h).
  const bool split = split_partials && slices > 1 && output_stride == m &&
                     rows <= kF16SplitMaxRows &&
                     std::size_t(split_grid.x) * split_grid.y <
                         kF16SplitMaxTiles &&
                     slices * rows * m <= kF16SplitPartialFloats;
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
  SumSplitPartials<<<(n + 255) / 256, 256, 0, stream>>>(
      split_partials, y, unsigned(slices), n);
  return hipGetLastError() == hipSuccess;
}

void LaunchBatchedQuantGEMMFp16(gufo::core::GgmlType type, const void* w,
                                const void* x, float* y, std::size_t batch,
                                std::size_t m, std::size_t k,
                                hipStream_t stream, HalfLayout layout) {
  LayoutGemm<HalfEpilogue::kStore>(layout, type, w, x, y, batch, m, k, nullptr,
                                   stream);
}
void LaunchBatchedQuantGEMMSwiGLUFp16(gufo::core::GgmlType type, const void* w,
                                      const void* x, const float* gate, void* y,
                                      std::size_t batch, std::size_t m,
                                      std::size_t k, hipStream_t stream,
                                      HalfLayout layout) {
  LayoutGemm<HalfEpilogue::kSwiGLU>(layout, type, w, x, static_cast<float*>(y),
                                    batch, m, k, gate, stream);
}

void LaunchBatchedQuantGEMMResidualFp16(gufo::core::GgmlType type,
                                        const void* w, const void* x,
                                        float* residual, std::size_t batch,
                                        std::size_t m, std::size_t k,
                                        hipStream_t stream, HalfLayout layout) {
  LayoutGemm<HalfEpilogue::kResidual>(layout, type, w, x, residual, batch, m,
                                      k, nullptr, stream);
}

bool TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
    gufo::core::GgmlType gate_type, gufo::core::GgmlType up_type,
    const void* gate_weights, const void* up_weights, const void* x, void* y,
    std::size_t batch, std::size_t m, std::size_t k, hipStream_t stream) {
  if (!SupportsDualHalfGate(gate_type, up_type, k) || !HalfFragmentWidth(m) ||
      !batch || !m || !k)
    return false;
  // Tokens in registers from fragment-major tiles, weights alone through LDS:
  // 3-7 % faster than the LDS-fed 256x256 tile at 512-2048 rows (KNOWHOW
  // "C01c").
  const auto launch =
      [&]<gufo::core::GgmlType Type, gufo::core::GgmlType UpType = Type>() {
        const auto tile = [&]<bool Full>() {
          HalfPrefillGemmKernel<128, 256, 1, 8, Type, HalfEpilogue::kGateUp,
                                Full, UpType, 0, 0, 4, HalfTokens::kRegisters>
              <<<dim3((batch + 255) / 256, (m + 63) / 64), 256, 0, stream>>>(
                  gate_weights, static_cast<const short*>(x),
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
