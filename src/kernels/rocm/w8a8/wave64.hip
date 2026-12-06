#include "src/kernels/rocm/w8a8/blocked_gemm.hpp"
#include "src/kernels/rocm/w8a8/gemm.hpp"
namespace gufo::hip::w8a8 {
void GemmWave64(Tile tile, const void* w, const void* x, float* y,
                std::size_t tokens, std::size_t m, std::size_t k,
                hipStream_t stream) {
  const dim3 grid((tokens + 127) / 128, (m + 127) / 128);
  if (tile == Tile::kWave64Rows)
    WKQuantA8BlockedWmmaGEMMKernel<128, 128, 2, 4, 1, core::GgmlType::kQ8_0, 64>
        <<<grid, 256, 0, stream>>>(w, x, y, tokens, m, k);
  else
    WKQuantA8BlockedWmmaGEMMKernel<128, 128, 2, 2, 2, core::GgmlType::kQ8_0, 64>
        <<<grid, 256, 0, stream>>>(w, x, y, tokens, m, k);
}
Anchor Wave64Anchor() {
  return reinterpret_cast<Anchor>(
      WKQuantA8BlockedWmmaGEMMKernel<128, 128, 2, 4, 1, core::GgmlType::kQ8_0,
                                     64>);
}
}  // namespace gufo::hip::w8a8
