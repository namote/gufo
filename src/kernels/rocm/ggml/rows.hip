#include <array>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/weights/kernel_registry.hpp"
#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/kernels/rocm/w8a8/gemm.hpp"
#include "src/kernels/rocm/w8a8/quantize.hpp"
#include "src/kernels/rocm/w8a8/row_q8.hpp"

namespace gufo::hip::ggml {
hipError_t PackRows(const float* input, void* output, unsigned rows, unsigned k,
                    hipStream_t stream) {
  if (!input || !output || !PackRowsShape(rows) || !k)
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
  w8a8::QuantizeTiled<w8a8::Layout::kReciprocalScale>(input, output, rows, k,
                                                      stream);
  return hipGetLastError();
}
namespace {
using core::GgmlType;
template<GgmlType Type, w8a8::PackedOrder Order = w8a8::PackedOrder::kAutomatic>
bool Packed(const void* weights, const void* gate, const void* x, float* out,
            unsigned m, unsigned tokens, unsigned k, hipStream_t stream) {
  if constexpr (Type == GgmlType::kQ8_0)
    return w8a8::PackedGemm(weights, gate, x, out, tokens, m, k, k / 32, stream,
                            Order);
  return ProjectIndexed(Type, gate ? gate : weights, gate ? weights : nullptr,
                        x, out, nullptr, m, k, {.pairs = tokens},
                        Input::kPackedQ8, stream);
}
template<GgmlType Type>
bool TiledHead(const void* weights, const void*, const void* x, float* out,
               unsigned m, unsigned tokens, unsigned k, hipStream_t stream) {
  return ProjectIndexed(Type, weights, nullptr, x, out, nullptr, m, k,
                        {.pairs = tokens}, Input::kTiledQ8, stream);
}
template<GgmlType Type>
bool WholeBlocks(unsigned k) {
  return k && k % quant::QuantizedBlockElements(Type) == 0;
}
using PackedRegistry =
    core::weights::KernelRegistry<unsigned, PackedProjection>;
constexpr PackedRegistry::Entry kPackedProjections[]{
    {{"projection", GgmlType::kQ8_0, "blocks"},
     WholeBlocks<GgmlType::kQ8_0>,
     Packed<GgmlType::kQ8_0>},
    {{"projection", GgmlType::kQ6_K, "blocks"},
     WholeBlocks<GgmlType::kQ6_K>,
     Packed<GgmlType::kQ6_K>},
    {{"gated", GgmlType::kQ8_0, "blocks"},
     WholeBlocks<GgmlType::kQ8_0>,
     Packed<GgmlType::kQ8_0>},
    {{"tiled_head", GgmlType::kQ6_K, "blocks"},
     WholeBlocks<GgmlType::kQ6_K>,
     TiledHead<GgmlType::kQ6_K>},
    {{"decode_order", GgmlType::kQ8_0, "blocks"},
     WholeBlocks<GgmlType::kQ8_0>,
     Packed<GgmlType::kQ8_0, w8a8::PackedOrder::kDecode>},
};
constexpr PackedRegistry kPackedRegistry(kPackedProjections);
}  // namespace

PackedProjection ResolvePackedProjection(PackedOp op, core::GgmlType type,
                                         unsigned k) {
  constexpr std::array<std::string_view, 4> ops{"projection", "gated",
                                                "tiled_head", "decode_order"};
  return kPackedRegistry.Resolve(ops[static_cast<unsigned>(op)], type, k);
}
bool ProjectPacked(core::GgmlType type, const void* weights, const void* gate,
                   const void* x, float* out, unsigned m, unsigned tokens,
                   unsigned k, hipStream_t stream) {
  if (type == core::GgmlType::kQ8_0)
    return Packed<GgmlType::kQ8_0>(weights, gate, x, out, m, tokens, k, stream);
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
