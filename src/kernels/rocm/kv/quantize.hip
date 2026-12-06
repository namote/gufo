#include "src/kernels/rocm/kv/block_groups.hpp"
#include "src/kernels/rocm/kv/cell.hpp"
#include "src/kernels/rocm/kv/quantize_groups.hpp"
#include "src/kernels/rocm/kv/ring_copy.hpp"
namespace gufo::hip::kv {
namespace {
template<int Bits, unsigned Width>
void QuantizeBoundary(const __half* k_fp16, const __half* v_fp16,
                      std::uint8_t* records, const std::uint32_t* kv_blocks,
                      std::uint32_t kv_heads, const std::uint32_t* start_pos,
                      std::uint32_t n_tokens, hipStream_t stream) {
  constexpr auto order = KvarnValueOrder::kTokenMajor;
  BlockGroups map{k_fp16,
                  v_fp16,
                  records,
                  kv_blocks,
                  0,
                  0,
                  KvarnRecord(Bits, order, Bits, Width).bytes,
                  kv_heads,
                  Width,
                  0,
                  ~0U,
                  attention::kKvarnRingTokens,
                  start_pos,
                  n_tokens};
  QuantizeGroupsKernel<Bits, order, Bits, Width>
      <<<dim3(kv_heads, 1, 2), 512, 0, stream>>>(map);
}

template<int Bits, unsigned Width>
void QuantizeBlocks(const __half* k_rows, const __half* v_rows,
                    std::size_t fp16_layer_elements, std::uint8_t* records,
                    std::size_t records_layer_pitch,
                    const std::uint32_t* kv_blocks, std::uint32_t kv_heads,
                    std::uint32_t layers, std::uint32_t first_group,
                    std::uint32_t groups, hipStream_t stream,
                    std::uint32_t staging_first) {
  constexpr auto order = KvarnValueOrder::kTokenMajor;
  BlockGroups map{k_rows,
                  v_rows,
                  records,
                  kv_blocks,
                  fp16_layer_elements,
                  records_layer_pitch,
                  KvarnRecord(Bits, order, Bits, Width).bytes,
                  kv_heads,
                  Width,
                  first_group,
                  staging_first,
                  attention::kKvarnRingTokens};
  QuantizeGroupsKernel<Bits, order, Bits, Width>
      <<<dim3(kv_heads, groups, 2 * layers), 512, 0, stream>>>(map);
}

}  // namespace

KvarnQuantizers ResolveKvarnQuantizers(int bits, unsigned width) {
  KvarnQuantizers result{};
  attention::DispatchKvarnBits(bits, [&]<int Bits>() {
    VisitKvarnWidth(width, [&]<unsigned Width>() {
      result = {QuantizeBoundary<Bits, Width>, QuantizeBlocks<Bits, Width>};
    });
  });
  return result;
}

void KvarnQuantizePassBoundary(const __half* k_fp16, const __half* v_fp16,
                               std::uint8_t* records,
                               const std::uint32_t* kv_blocks,
                               std::uint32_t kv_heads,
                               const std::uint32_t* start_pos,
                               std::uint32_t n_tokens, hipStream_t stream,
                               int bits, unsigned width) {
  if (n_tokens == 0)
    return;
  ResolveKvarnQuantizers(bits, width)
      .boundary(k_fp16, v_fp16, records, kv_blocks, kv_heads, start_pos,
                n_tokens, stream);
}

void KvarnQuantizeGroups(const __half* k_rows, const __half* v_rows,
                         std::size_t fp16_layer_elements, std::uint8_t* records,
                         std::size_t records_layer_pitch,
                         const std::uint32_t* kv_blocks, std::uint32_t kv_heads,
                         std::uint32_t layers, std::uint32_t first_group,
                         std::uint32_t groups, hipStream_t stream,
                         std::uint32_t staging_first, int bits,
                         unsigned width) {
  if (groups == 0 || layers == 0)
    return;
  if (first_group == 0)
    throw std::invalid_argument("KVarN group 0 is the FP16 sink");
  ResolveKvarnQuantizers(bits, width)
      .groups(k_rows, v_rows, fp16_layer_elements, records, records_layer_pitch,
              kv_blocks, kv_heads, layers, first_group, groups, stream,
              staging_first);
}

namespace {
__global__ void CopyPlaneRows(const __half* k, const __half* v, __half* out_k,
                              __half* out_v, unsigned width,
                              unsigned staging_first, unsigned ring,
                              TokenRange first, TokenRange second,
                              bool to_ring) {
  const unsigned i = blockIdx.x;
  const unsigned pos =
      i < first.Count() ? first.begin + i : second.begin + (i - first.Count());
  const std::size_t plane = KvarnFp16Row(pos, ring),
                    linear = pos - staging_first;
  const auto* src = (blockIdx.y ? v : k) + (to_ring ? linear : plane) * width;
  auto* dst = (blockIdx.y ? out_v : out_k) + (to_ring ? plane : linear) * width;
  // KVarN head widths are multiples of one 32-lane wave.
  for (unsigned j = threadIdx.x; j < width / 8; j += blockDim.x)
    reinterpret_cast<uint4*>(dst)[j] = reinterpret_cast<const uint4*>(src)[j];
}
}  // namespace
hipError_t CopyRingRows(const __half* k, const __half* v, __half* out_k,
                        __half* out_v, unsigned width, unsigned staging_first,
                        unsigned ring, TokenRange first, TokenRange second,
                        bool to_ring, hipStream_t stream) {
  const auto rows = first.Count() + second.Count();
  if (!rows)
    return hipSuccess;
  if (!k || !v || !out_k || !out_v || !ring || !width || width % 8)
    return hipErrorInvalidValue;
  CopyPlaneRows<<<dim3(rows, 2), 128, 0, stream>>>(
      k, v, out_k, out_v, width, staging_first, ring, first, second, to_ring);
  return hipGetLastError();
}
hipError_t PrepareQuantizer() {
  hipFuncAttributes attrs{};
  return hipFuncGetAttributes(
      &attrs, reinterpret_cast<const void*>(
                  QuantizeGroupsKernel<4, KvarnValueOrder::kTokenMajor, 4,
                                       KvarnTileWidth(8), BlockGroups>));
}
}  // namespace gufo::hip::kv
