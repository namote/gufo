#if defined(ENGINE_ENABLE_HIP)
#include "src/kernels/rocm/gemm/half_wmma.hpp"

namespace gufo::hip {
namespace {
__global__ void HalfNorm(const float* x, const float* residual,
                         const float* weight, float* sum_out, __half* out,
                         std::size_t dim, float eps) {
  const std::size_t row = blockIdx.x, tid = threadIdx.x, base = row * dim;
  float sum_sq = 0;
  for (std::size_t i = tid; i < dim; i += 256) {
    const float v =
        residual ? __fadd_rn(x[base + i], residual[base + i]) : x[base + i];
    sum_sq = __fmaf_rn(v, v, sum_sq);
  }
  __shared__ float sums[256];
  sums[tid] = sum_sq;
  __syncthreads();
  for (unsigned stride = 128; stride; stride /= 2) {
    if (tid < stride)
      sums[tid] += sums[tid + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / static_cast<float>(dim) + eps);
  for (std::size_t i = tid; i < dim; i += 256) {
    const float v =
        residual ? __fadd_rn(x[base + i], residual[base + i]) : x[base + i];
    if (sum_out)
      sum_out[base + i] = v;
    out[base + i] = RoundActivation(__fmul_rn(v * inv, weight[i]));
  }
}
// Normalize in F32 and rotate in LDS before narrowing the row.
__global__ void HalfNormRotated(const float* __restrict__ x,
                                const float* __restrict__ weight,
                                __half* __restrict__ out, std::size_t dim,
                                float eps,
                                const std::uint32_t* __restrict__ signs) {
  extern __shared__ float s_row[];
  const unsigned row = blockIdx.x, tid = threadIdx.x;
  const std::size_t base = std::size_t(row) * dim;
  float sum_sq = 0;
  for (std::size_t i = tid; i < dim; i += 256) {
    const float v = x[base + i];
    sum_sq = __fmaf_rn(v, v, sum_sq);
  }
  __shared__ float sums[256];
  sums[tid] = sum_sq;
  __syncthreads();
  for (unsigned stride = 128; stride; stride /= 2) {
    if (tid < stride)
      sums[tid] += sums[tid + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / static_cast<float>(dim) + eps);
  for (std::size_t i = tid; i < dim; i += 256) {
    s_row[i] = __fmul_rn(x[base + i] * inv, weight[i]);
  }
  __syncthreads();
  hadamard::RotateRowSegments<32>(s_row, dim, signs, tid, 256);
  __syncthreads();
  for (std::size_t i = tid; i < dim; i += 256) {
    out[base + i] = __float2half_rn(s_row[i]);
  }
}

// SiLU(gate) * up in FP32, rotated per 128-element segment by one wave, then
// rounded to FP16. Lane l owns elements 4l..4l+3 of its segment.
__launch_bounds__(256) __global__
    void SwiGLURotateFp16(const float* __restrict__ gate,
                          const float* __restrict__ up,
                          __half* __restrict__ out, std::size_t segments,
                          std::size_t row_segments,
                          const std::uint32_t* __restrict__ signs) {
  const std::size_t segment = std::size_t(blockIdx.x) * 8 + threadIdx.x / 32;
  if (segment >= segments) {
    return;
  }
  const unsigned lane = threadIdx.x % 32;
  const std::size_t first = segment * hadamard::kSegment + lane * 4;
  float v[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const float g = gate[first + j];
    const float sig = 1.0F / (1.0F + expf(-g));
    v[j] = __fmul_rn(g * sig, up[first + j]);
  }
  hadamard::RotateSegmentLanes<4>(
      v, signs + (segment % row_segments) * hadamard::kSignWordsPerSegment,
      lane);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    out[first + j] = __float2half_rn(v[j]);
  }
}

__global__ void HalfCast(const float* x, __half* y, std::size_t n) {
  auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = __float2half_rn(x[i]);
}

__global__ void SwiGLUFp16(const float* gate, const float* up, __half* out,
                           std::size_t n) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float g = gate[i];
  const float sig = 1.0F / (1.0F + expf(-g));
  out[i] = __float2half_rn(__fmul_rn(g * sig, up[i]));
}
}  // namespace
void LaunchBatchedRMSNormFp16(const float* x, const float* residual,
                              const float* weight, float* sum_out, void* out,
                              std::size_t batch, std::size_t dim, float eps,
                              hipStream_t stream) {
  HalfNorm<<<batch, 256, 0, stream>>>(x, residual, weight, sum_out,
                                      static_cast<__half*>(out), dim, eps);
}
void LaunchBatchedRMSNormRotatedFp16(const float* x, const float* weight,
                                     void* out, std::size_t batch,
                                     std::size_t dim, float eps,
                                     const std::uint32_t* signs,
                                     hipStream_t stream) {
  const std::size_t lds = dim * sizeof(float);
  HalfNormRotated<<<batch, 256, lds, stream>>>(
      x, weight, static_cast<__half*>(out), dim, eps, signs);
}
void LaunchBatchedSwiGLURotateFp16(const float* gate, const float* up,
                                   void* out_fp16, std::size_t batch,
                                   std::size_t k, const std::uint32_t* signs,
                                   hipStream_t stream) {
  const std::size_t row_segments = k / hadamard::kSegment;
  const std::size_t segments = batch * row_segments;
  if (segments == 0) {
    return;
  }
  SwiGLURotateFp16<<<static_cast<unsigned>((segments + 7) / 8), 256, 0,
                     stream>>>(gate, up, static_cast<__half*>(out_fp16),
                               segments, row_segments, signs);
}
void LaunchFloatToFp16(const float* x, void* y, std::size_t n,
                       hipStream_t stream) {
  HalfCast<<<(n + 255) / 256, 256, 0, stream>>>(x, static_cast<__half*>(y), n);
}
void LaunchBatchedSwiGLUFp16(const float* gate, const float* up, void* out,
                             std::size_t n, hipStream_t stream) {
  if (n == 0)
    return;
  SwiGLUFp16<<<(n + 255) / 256, 256, 0, stream>>>(gate, up,
                                                  static_cast<__half*>(out), n);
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
  using gufo::core::GgmlType;
  switch (type) {
    case GgmlType::kQ4_K:
      launch.template operator()<GgmlType::kQ4_K>();
      break;
    case GgmlType::kQ5_K:
      launch.template operator()<GgmlType::kQ5_K>();
      break;
    case GgmlType::kQ6_K:
      launch.template operator()<GgmlType::kQ6_K>();
      break;
    case GgmlType::kIQ4_XS:
      launch.template operator()<GgmlType::kIQ4_XS>();
      break;
    case GgmlType::kIQ4_NL:
      launch.template operator()<GgmlType::kIQ4_NL>();
      break;
    case GgmlType::kQ8_0:
      launch.template operator()<GgmlType::kQ8_0>();
      break;
    case GgmlType::kQ3_K:
      launch.template operator()<GgmlType::kQ3_K>();
      break;
    case GgmlType::kIQ3_S:
      launch.template operator()<GgmlType::kIQ3_S>();
      break;
    default:
      throw std::runtime_error("unexpected half prefill weight format");
  }
}
void LaunchPlainF16PrefillGemm(const void* w, const void* x, float* y,
                               std::size_t rows, std::uint32_t m,
                               std::uint32_t k, hipStream_t stream) {
  if (w == nullptr || x == nullptr || y == nullptr || m == 0 || k == 0 ||
      k % 16 != 0) {
    throw std::invalid_argument("plain F16 prefill GEMM: unsupported call");
  }
  if (rows == 0)
    return;
  gemm::LaunchTiled<false>(static_cast<const __half*>(w),
                           static_cast<const __half*>(x), y, rows, m, k, k, k,
                           m, stream);
  HIP_CHECK(hipGetLastError());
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
    std::size_t batch, std::size_t m, std::size_t k, hipStream_t stream) {
  const auto launch =
      [&]<gufo::core::GgmlType Type, gufo::core::GgmlType UpType = Type>() {
        const auto tile = [&]<bool Full>() {
          HalfPrefillGemmKernel<256, 256, 8, 4, Type, HalfEpilogue::kGateUp,
                                Full, UpType>
              <<<dim3((batch + 255) / 256, (m + 127) / 128), 1024, 0, stream>>>(
                  gate_weights, static_cast<const short*>(x),
                  static_cast<float*>(y), batch, m, k, nullptr, up_weights);
        };
        if constexpr ((Type == gufo::core::GgmlType::kQ4_K ||
                       Type == gufo::core::GgmlType::kQ5_K) &&
                      (UpType == gufo::core::GgmlType::kQ4_K ||
                       UpType == gufo::core::GgmlType::kQ5_K)) {
          if (m % 128 == 0 && batch % 256 == 0) {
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
