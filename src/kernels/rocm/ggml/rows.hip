#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/kernels/rocm/w8a8/gemm.hpp"
#include "src/kernels/rocm/w8a8/quantize.hpp"
#include "src/kernels/rocm/w8a8/row_q8.hpp"

namespace gufo::hip::ggml {
hipError_t PackRows(const float* input, void* output, unsigned rows, unsigned k,
                    hipStream_t stream) {
  if (!input || !output || !rows || !k)
    return hipErrorInvalidValue;
  const size_t padded = ((size_t(k) + 31) / 32) * 32;
  const w8a8::RowView view{k, padded, rows, 1, k, 0, 0};
  w8a8::PackQ8Rows<false><<<dim3((padded + 255) / 256, rows), 256, 0, stream>>>(
      input, output, view, nullptr, nullptr, nullptr);
  return hipGetLastError();
}
hipError_t PackTiles(const float* input, void* output, unsigned rows,
                     unsigned k, hipStream_t stream) {
  if (!input || !output || !rows || !k || k % 32)
    return hipErrorInvalidValue;
  w8a8::QuantizeTiled<w8a8::Layout::kReciprocalScale>(input, output, nullptr,
                                                      rows, k, stream);
  return hipGetLastError();
}
bool ProjectPacked(core::GgmlType type, const void* weights, const void* gate,
                   const void* x, float* out, unsigned m, unsigned tokens,
                   unsigned k, hipStream_t stream) {
  if (type == core::GgmlType::kQ8_0)
    return w8a8::PackedGemm(weights, gate, x, out, tokens, m, k, k / 32,
                            stream);
  return ProjectIndexed(type, gate ? gate : weights, gate ? weights : nullptr,
                        x, out, nullptr, m, k, {.pairs = tokens},
                        Input::kPackedQ8, stream);
}
hipError_t PrepareRows() {
  if (auto status = moe::PrepareGrouping(); status != hipSuccess)
    return status;
  hipFuncAttributes attributes{};
  return hipFuncGetAttributes(
      &attributes, reinterpret_cast<const void*>(w8a8::PackQ8Rows<false>));
}
}  // namespace gufo::hip::ggml
