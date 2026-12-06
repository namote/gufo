#include <hip/hip_bfloat16.h>

#include <stdexcept>

#include "src/core/hip/hip_utils.hpp"
#include "src/kernels/rocm/ggml/dispatch.hpp"
#include "src/kernels/rocm/ggml/prefill.hpp"
#include "src/kernels/rocm/w8a8/blocked_gemm.hpp"
#include "src/kernels/rocm/w8a8/gemm.hpp"

namespace gufo::hip::ggml {
namespace {
template<core::GgmlType WType>
void LaunchKQuantWmmaGEMMTyped(const void* w, const void* q8_1_x, float* y,
                               std::size_t batch, std::size_t m, std::size_t k,
                               hipStream_t stream) {
  if (batch <= 8) {
    constexpr int kBM = 128;
    const dim3 grid(1, static_cast<unsigned int>((m + kBM - 1) / kBM));
    if (m >= (3 * k)) {
      WKQuantA8BlockedWmmaGEMMKernel<kBM, 32, 4, 4, 2, WType>
          <<<grid, 256, 0, stream>>>(w, q8_1_x, y, batch, m, k);
    } else {
      WKQuantA8BlockedWmmaGEMMKernel<kBM, 16, 4, 8, 1, WType>
          <<<grid, 256, 0, stream>>>(w, q8_1_x, y, batch, m, k);
    }
    return;
  }
  if (batch >= 96) {
    constexpr int kBM = 128;
    constexpr int kBN = 128;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    // WM=4/WN=2 (2 row subtiles and 4 token subtiles per wave). The mirror
    // shape WM=2/WN=4 halves the per-token activation sums the offset term
    // needs, but measured far worse -- pp2048 464 -> 372 -- because four row
    // subtiles per wave hold twice the A-fragment and scale state.
    WKQuantA8BlockedWmmaGEMMKernel<kBM, kBN, 2, 4, 2, WType>
        <<<grid, 256, 0, stream>>>(w, q8_1_x, y, batch, m, k);
    return;
  }
  constexpr int kBM = 128;
  constexpr int kBN = 64;
  const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                  static_cast<unsigned int>((m + kBM - 1) / kBM));
  WKQuantA8BlockedWmmaGEMMKernel<kBM, kBN, 4, 8, 1, WType>
      <<<grid, 256, 0, stream>>>(w, q8_1_x, y, batch, m, k);
}

}  // namespace

static void DispatchTiled(core::GgmlType type, const void* w, const void* x,
                          float* y, std::size_t tokens, std::size_t outputs,
                          std::size_t k, hipStream_t stream) {
  using T = core::GgmlType;
  const auto block = QuantBlockQK(type);
  if (!block || k % block != 0)
    throw std::invalid_argument("GGML prefill requires complete weight blocks");
  if (detail::TryLaunchQuantPrefillWave64(type, w, x, y, tokens, outputs, k,
                                          stream))
    return;
  const bool supported = VisitFormat(type, [&]<T Format>() {
    if constexpr (Format == T::kQ8_0) {
      if (!w8a8::Gemm(w, x, y, tokens, outputs, k, stream))
        throw std::invalid_argument("unsupported Q8_0 prefill shape");
    } else {
      LaunchKQuantWmmaGEMMTyped<Format>(w, x, y, tokens, outputs, k, stream);
    }
  });
  if (!supported)
    throw std::invalid_argument("unsupported GGML prefill format");
}
void PrefillTiled(core::GgmlType type, const void* w, const void* x, float* y,
                  std::size_t tokens, std::size_t outputs, std::size_t k,
                  hipStream_t stream) {
  if (!tokens || !outputs || !k)
    return;
  if (!w || !x || !y)
    throw std::invalid_argument("null GGML prefill operand");
  DispatchTiled(type, w, x, y, tokens, outputs, k, stream);
  HIP_CHECK(hipGetLastError());
}
}  // namespace gufo::hip::ggml

namespace gufo::hip {
namespace {
__global__ void DecodeBf16(core::GgmlType type, const void* weights,
                           hip_bfloat16* out, std::size_t count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= count / 16)
    return;
  QuantSub16 sub;
  DecodeQuantSub16(type, weights, i, sub);
#pragma unroll
  for (unsigned j = 0; j < 16; ++j)
    out[i * 16 + j] = hip_bfloat16(sub.scale * sub.q[j] - sub.offset);
}
}  // namespace

void LaunchDequantizeToBf16(core::GgmlType type, const void* w,
                            hip_bfloat16* out, std::size_t elements,
                            hipStream_t stream) {
  if (!elements)
    return;
  const auto block = QuantBlockQK(type);
  if (!block || elements % block)
    throw std::invalid_argument("GGML unpack requires whole weight blocks");
  DecodeBf16<<<(elements / 16 + 127) / 128, 128, 0, stream>>>(type, w, out,
                                                              elements);
  HIP_CHECK(hipGetLastError());
}
}  // namespace gufo::hip
