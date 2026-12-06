// KVarN group and pass-boundary writers.
#include "src/models/qwen4exp/kernels/rocm/attention_launch.hpp"
#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels_internal.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

/// One token-major record tile per block: (KV head, group, layer, K or
/// V), from the rotated FP16 tail ring or a staging buffer
/// (hip::kvarn_detail::KvarnQuantizeTile).
template<int Bits>
__launch_bounds__(512) __global__ void KvarnQuantizeGroupsKernel(
    const __half* __restrict__ k_rows, const __half* __restrict__ v_rows,
    std::size_t fp16_layer_elements, std::uint8_t* __restrict__ records,
    std::size_t records_layer_pitch, const std::uint32_t* kv_blocks,
    std::uint32_t kv_heads, std::uint32_t first_group,
    std::uint32_t staging_first) {
  const std::uint32_t kv = blockIdx.x;
  const std::uint32_t group = first_group + blockIdx.y;
  const std::uint32_t layer = blockIdx.z >> 1;
  const bool key = (blockIdx.z & 1) == 0;
  const std::size_t row_width = std::size_t{kv_heads} * hip::kKvarnHeadDim;
  const __half* src =
      (key ? k_rows : v_rows) + layer * fp16_layer_elements +
      KvarnFp16RowOf(group * hip::kKvarnGroupTokens, staging_first) *
          row_width +
      kv * hip::kKvarnHeadDim;
  std::uint8_t* record =
      records + layer * records_layer_pitch +
      KvarnRecordOffset<Bits>(kv_blocks, kv_heads, group, kv);
  hip::kvarn_detail::KvarnQuantizeTile<Bits, kKvarnOrder, Bits>(src, row_width,
                                                                record, key);
}

/// KvarnQuantizePassBoundary: the group ending inside the pass, if any.
template<int Bits>
__launch_bounds__(512) __global__ void KvarnQuantizeBoundaryKernel(
    const __half* __restrict__ k_rows, const __half* __restrict__ v_rows,
    std::uint8_t* __restrict__ records, const std::uint32_t* kv_blocks,
    std::uint32_t kv_heads, const std::uint32_t* __restrict__ start_pos,
    std::uint32_t n_tokens) {
  const std::uint32_t start = *start_pos;
  const std::uint32_t last_end = max(
      hip::kKvarnSinkTokens,
      (start + n_tokens - 1) >> hip::kKvarnGroupShift << hip::kKvarnGroupShift);
  if (!(last_end > start && last_end > hip::kKvarnSinkTokens))
    return;
  const std::uint32_t group = (last_end >> hip::kKvarnGroupShift) - 1;
  const std::uint32_t kv = blockIdx.x;
  const bool key = blockIdx.z == 0;
  const std::size_t row_width = std::size_t{kv_heads} * hip::kKvarnHeadDim;
  const __half* src =
      (key ? k_rows : v_rows) +
      KvarnPlaneRow(group * hip::kKvarnGroupTokens) * row_width +
      kv * hip::kKvarnHeadDim;
  hip::kvarn_detail::KvarnQuantizeTile<Bits, kKvarnOrder, Bits>(
      src, row_width,
      records + KvarnRecordOffset<Bits>(kv_blocks, kv_heads, group, kv), key);
}

template<int Bits>
void QuantizeBoundary(const __half* k_fp16, const __half* v_fp16,
                      std::uint8_t* records, const std::uint32_t* kv_blocks,
                      std::uint32_t kv_heads, const std::uint32_t* start_pos,
                      std::uint32_t n_tokens, hipStream_t stream) {
  hipLaunchKernelGGL(KvarnQuantizeBoundaryKernel<Bits>, dim3(kv_heads, 1, 2),
                     dim3(512), 0, stream, k_fp16, v_fp16, records, kv_blocks,
                     kv_heads, start_pos, n_tokens);
}

template<int Bits>
void QuantizeGroups(const __half* k_rows, const __half* v_rows,
                    std::size_t fp16_layer_elements, std::uint8_t* records,
                    std::size_t records_layer_pitch,
                    const std::uint32_t* kv_blocks, std::uint32_t kv_heads,
                    std::uint32_t layers, std::uint32_t first_group,
                    std::uint32_t groups, hipStream_t stream,
                    std::uint32_t staging_first) {
  hipLaunchKernelGGL(
      KvarnQuantizeGroupsKernel<Bits>, dim3(kv_heads, groups, 2 * layers),
      dim3(512), 0, stream, k_rows, v_rows, fp16_layer_elements, records,
      records_layer_pitch, kv_blocks, kv_heads, first_group, staging_first);
}

}  // namespace

KvarnQuantizers ResolveKvarnQuantizers(int bits) {
  KvarnQuantizers result{};
  DispatchKvarnBits(bits, [&]<int Bits>() {
    result = {QuantizeBoundary<Bits>, QuantizeGroups<Bits>};
  });
  return result;
}

void KvarnQuantizePassBoundary(const __half* k_fp16, const __half* v_fp16,
                               std::uint8_t* records,
                               const std::uint32_t* kv_blocks,
                               std::uint32_t kv_heads,
                               const std::uint32_t* start_pos,
                               std::uint32_t n_tokens, hipStream_t stream,
                               int bits) {
  if (n_tokens == 0)
    return;
  ResolveKvarnQuantizers(bits).boundary(k_fp16, v_fp16, records, kv_blocks,
                                        kv_heads, start_pos, n_tokens, stream);
}

void KvarnQuantizeGroups(const __half* k_rows, const __half* v_rows,
                         std::size_t fp16_layer_elements, std::uint8_t* records,
                         std::size_t records_layer_pitch,
                         const std::uint32_t* kv_blocks, std::uint32_t kv_heads,
                         std::uint32_t layers, std::uint32_t first_group,
                         std::uint32_t groups, hipStream_t stream,
                         std::uint32_t staging_first, int bits) {
  if (groups == 0 || layers == 0)
    return;
  if (first_group == 0)
    throw std::invalid_argument("KVarN group 0 is the FP16 sink");
  ResolveKvarnQuantizers(bits).groups(
      k_rows, v_rows, fp16_layer_elements, records, records_layer_pitch,
      kv_blocks, kv_heads, layers, first_group, groups, stream, staging_first);
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kCodeObject{KvarnQuantizeGroupsKernel<4>};

}  // namespace gufo::models::qwen4exp::rocm
