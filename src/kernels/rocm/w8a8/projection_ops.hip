#include <stdexcept>

#include "src/kernels/rocm/elementwise/rows.hpp"
#include "src/kernels/rocm/gemm/q8_half.hpp"
#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/kernels/rocm/w8a8/gemm.hpp"
#include "src/kernels/rocm/w8a8/projection_ops.hpp"
#include "src/kernels/rocm/w8a8/quantize.hpp"
#include "src/kernels/rocm/w8a8/row_q8.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::w8a8 {

bool HcDownSiluQ8_1(const void* w, const void* x, float* lo, float scale,
                    std::uint32_t tokens, std::uint32_t padded, void* quantized,
                    hipStream_t stream, std::uint32_t k,
                    std::uint32_t channels) {
  const auto stride = ggml::PackedRowsBytes(1, k) / sizeof(Q8_1Block);
  return PackedGemm(w, nullptr, x, lo, tokens, channels, k, stride, stream,
                    PackedOrder::kDecode, quantized, padded, scale);
}

hipError_t PrepareHcDecodeKernels() {
  hipFuncAttributes attributes{};
  for (const auto* anchor : {
           reinterpret_cast<const void*>(Wave64Anchor()),
           reinterpret_cast<const void*>(QuantizeTiles<Layout::kInline, float>),
       }) {
    if (const auto status = hipFuncGetAttributes(&attributes, anchor);
        status != hipSuccess)
      return status;
  }
  return PreparePacked();
}

std::size_t Q8TiledBytes(std::size_t batch, std::size_t k) {
  // The executor also reuses this reservation for padded packed-row batches.
  constexpr std::size_t kMacroTokens = 128;
  const std::size_t padded =
      (batch + kMacroTokens - 1) / kMacroTokens * kMacroTokens;
  return hip::Q8ActTiledBytes(padded, k);
}

void QuantizeQ8Tiled(const float* x, void* out, std::size_t batch,
                     std::size_t k, hipStream_t stream) {
  if (k % 32 != 0)
    throw std::invalid_argument("QuantizeQ8Tiled needs whole Q8 blocks");
  QuantizeTiled<Layout::kInline>(x, out, batch, k, stream);
}

bool HcDownF16Gemm(const void* w, const void* x, __half* out,
                   std::uint32_t tokens, hipStream_t stream, std::uint32_t m,
                   std::uint32_t k) {
  return SiluHalfGemm(w, x, out, tokens, m, k, stream, 0.25F);
}

void QuantizeHalfQ8_0(const void* half, void* quantized, std::size_t count,
                      hipStream_t stream) {
  QuantizeTiled<Layout::kWeight>(static_cast<const __half*>(half), quantized,
                                 count / 32, 32, stream);
}

bool W8A8Gemm(const void* w, const void* x_tiled, float* out, std::size_t batch,
              std::size_t m, std::size_t k, hipStream_t stream) {
  return Gemm(w, x_tiled, out, batch, m, k, stream);
}

void NarrowHalf(const float* x, __half* out, std::size_t count,
                hipStream_t stream) {
  elementwise::Convert(x, out, count, stream);
}

bool Q8HalfGemm(const void* w, const __half* x, float* out, std::size_t batch,
                std::size_t m, std::size_t k, std::size_t ldx,
                hipStream_t stream) {
  if (!m || !k || !batch || k % 32)
    return false;
  gemm::LaunchQ8HalfPrefill(w, x, batch, m, k, ldx,
                            gemm::LinearOutput<float>{out, m}, stream);
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::hip::w8a8
