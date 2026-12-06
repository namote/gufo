// Bind the shared Q8 projection operators to the executor code objects.
#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/kernels/rocm/w8a8/gemm.hpp"
#include "src/kernels/rocm/w8a8/quantize.hpp"
#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels_internal.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace q8 = ::gufo::hip::w8a8;

bool HcDownSiluQ8_1(const void* w, const void* x, float* lo, float scale,
                    std::uint32_t tokens, std::uint32_t padded, void* quantized,
                    hipStream_t stream, std::uint32_t k,
                    std::uint32_t channels) {
  const auto stride =
      ::gufo::hip::ggml::PackedRowsBytes(1, k) / sizeof(Q8_1Block);
  return q8::PackedGemm(w, nullptr, x, lo, tokens, channels, k, stride, stream,
                        quantized, padded, scale);
}

hipError_t PrepareHcDecodeKernels() {
  return q8::PreparePacked();
}

std::size_t Q8TiledBytes(std::size_t batch, std::size_t k) {
  // The executor also reuses this reservation for padded packed-row batches.
  constexpr std::size_t kMacroTokens = 128;
  const std::size_t padded =
      (batch + kMacroTokens - 1) / kMacroTokens * kMacroTokens;
  return ::gufo::hip::Q8ActTiledBytes(padded, k);
}

void QuantizeQ8Tiled(const float* x, void* out, std::size_t batch,
                     std::size_t k, hipStream_t stream) {
  if (k % 32 != 0)
    throw std::invalid_argument("QuantizeQ8Tiled needs whole Q8 blocks");
  q8::QuantizeTiled<q8::Layout::kInline>(x, out, nullptr, batch, k, stream);
}

bool HcDownF16Gemm(const void* w, const void* x, __half* out,
                   std::uint32_t tokens, hipStream_t stream, std::uint32_t m,
                   std::uint32_t k) {
  return q8::SiluHalfGemm(w, x, out, tokens, m, k, stream, 0.25F);
}

void QuantizeHalfQ8_0(const void* half, void* quantized, std::size_t count,
                      hipStream_t stream) {
  q8::QuantizeTiled<q8::Layout::kWeight>(static_cast<const __half*>(half),
                                         quantized, nullptr, count / 32, 32,
                                         stream);
}

bool W8A8Gemm(const void* w, const void* x_tiled, float* out, std::size_t batch,
              std::size_t m, std::size_t k, hipStream_t stream) {
  return q8::Gemm(w, x_tiled, out, batch, m, k, stream);
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kWave64CodeObject{q8::Wave64Anchor()};
const CodeObjectAnchor kCodeObject{
    q8::QuantizeTiles<q8::Layout::kInline, float>};

}  // namespace gufo::models::qwen4exp::rocm
