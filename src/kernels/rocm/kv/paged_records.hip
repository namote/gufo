#include "src/kernels/rocm/kv/block_address.hpp"
#include "src/kernels/rocm/kv/pack.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include "src/core/hip/hip_utils.hpp"
#include "src/kernels/rocm/kv/block_groups.hpp"
#include "src/kernels/rocm/kv/paged_records.hpp"
#include "src/kernels/rocm/kv/record_codes.hpp"
#include "src/kernels/rocm/kv/ring_copy.hpp"
#include "src/kernels/rocm/kv/rotation.hpp"
namespace gufo::hip {
namespace kv {
namespace {
constexpr unsigned kGroup = kKvarnGroupTokens;
struct RowWrite {
  const float *k, *v;
  __half *pk, *pv;
  const unsigned* pos;
  unsigned first, staging, heads, width;
  __device__ RowPointers<float, __half> operator()(unsigned t, unsigned h,
                                                   bool key) const {
    const unsigned p = (pos ? *pos : first) + t;
    const size_t row = staging == ~0U ? KvarnFp16Row(p) : p - staging;
    return {(key ? k : v) + (size_t{t} * heads + h) * width,
            (key ? pk : pv) + (row * heads + h) * width};
  }
};
void Write(RowWrite write, unsigned rows, hipStream_t stream) {
  VisitKvarnWidth(write.width, [&]<unsigned Width>() {
    RotateKvRows<Width, true>(rows, write.heads, write, stream);
  });
}
void Flush(BlockGroups map, int bits, dim3 grid, hipStream_t stream) {
  if (bits == 2)
    QuantizeGroups<2, KvarnValueOrder::kChannelMajor, 4>(map.width, grid, map,
                                                         stream);
  else if (bits == 4)
    QuantizeGroups<4, KvarnValueOrder::kChannelMajor, 4>(map.width, grid, map,
                                                         stream);
  else
    throw std::invalid_argument("KVarN value codes are 2 or 4 bits");
}
template<int VBits, unsigned kDim>
struct RotatedPrefix {
  PackArgs a;
  template<bool key, unsigned channels>
  __device__ void Read(unsigned head, unsigned t, unsigned lane,
                       __half (&out)[channels]) const {
    static_assert(channels == kDim / 32);
    using Records =
        attention::PagedPairRecords<4, VBits, KvarnValueOrder::kChannelMajor,
                                    kDim>;
    const unsigned kv = a.first_head + head;
    float y[channels];
    if (t >= a.start) {
      const auto* src = (key ? a.k : a.v) +
                        (std::size_t{t - a.start} * a.kv_heads + kv) * kDim +
                        channels * lane;
#pragma unroll
      for (unsigned j = 0; j < channels; ++j)
        out[j] = __float2half_rn(src[j]);
      return;
    }
    if (t >= kGroup && t < kGroup * (1 + a.groups)) {
      const auto* record =
          a.records + (RecordRow(a.blocks, t / kGroup) * a.kv_heads + kv) *
                          Records::layout.bytes;
#pragma unroll
      for (unsigned j = 0; j < channels; ++j)
        y[j] = Records{}.template Read<key>(record, t % kGroup,
                                            channels * lane + j);
    } else {
      const auto* src =
          (key ? a.k_rows : a.v_rows) +
          (std::size_t{KvarnFp16Row(t)} * a.kv_heads + kv) * kDim +
          channels * lane;
#pragma unroll
      for (unsigned j = 0; j < channels; ++j)
        y[j] = attention::ReadKv<attention::KvFormat::kFp16>(src[j]);
    }
    RotateLane<channels>(y, out, lane);
  }
};

}  // namespace
void PackRecords(PackArgs a, unsigned heads, unsigned width, int bits,
                 hipStream_t stream) {
  const dim3 grid(heads, (a.length + 15) / 16);
  VisitKvarnWidth(width, [&]<unsigned Width>() {
    if (bits == 2)
      PackHeadTiles<Width><<<grid, 256, 0, stream>>>(
          RotatedPrefix<2, Width>{a}, a.packed_k, a.packed_v, a.length);
    else if (bits == 4)
      PackHeadTiles<Width><<<grid, 256, 0, stream>>>(
          RotatedPrefix<4, Width>{a}, a.packed_k, a.packed_v, a.length);
    else
      throw std::invalid_argument("KVarN value codes are 2 or 4 bits");
  });
}
void StoreChunk(const float* k, const float* v, const KvarnKvView& kv,
                unsigned layer, unsigned start, unsigned rows,
                const KvarnPrefillPlan& plan, std::span<std::uint16_t> staging,
                hipStream_t stream) {
  const unsigned length = start + rows, kKvHeads = kv.kv_heads;
  const std::size_t kRowWidth = std::size_t{kKvHeads} * kv.head_dim,
                    kFp16LayerElements = kKvarnFp16Tokens * kRowWidth;
  // Store the chunk. Rows in the sink go straight there.
  const std::uint32_t end = length;
  const std::uint32_t sink_end = std::min(end, kKvarnSinkTokens);
  if (start < sink_end)
    LaunchKvarnWriteRows(k, v, kv, layer, nullptr, start, sink_end - start,
                         stream);
  if (end <= kKvarnSinkTokens)
    return;
  // Staging holds positions [target, end): the ring's rows before the chunk
  // (one partial group, consecutive in the ring), then the chunk's own.
  const std::uint32_t target = plan.target;
  auto* staging_k = reinterpret_cast<__half*>(staging.data());
  auto* staging_v = staging_k + KvarnStagingRows(rows) * kRowWidth;
  auto* ring_k = static_cast<__half*>(kv.k_rows) + layer * kFp16LayerElements;
  auto* ring_v = static_cast<__half*>(kv.v_rows) + layer * kFp16LayerElements;
  HIP_CHECK(CopyRingRows(ring_k, ring_v, staging_k, staging_v, kRowWidth,
                         target, kKvarnTailRingTokens, {target, start}, {},
                         false, stream));
  const std::uint32_t first_row = std::max(start, kKvarnSinkTokens);
  const size_t skip = size_t{first_row - start} * kRowWidth;
  Write({k + skip, v + skip, staging_k, staging_v, nullptr, first_row, target,
         kKvHeads, kv.head_dim},
        end - first_row, stream);
  const std::uint32_t complete_end = end >> kKvarnGroupShift
                                                << kKvarnGroupShift;
  if (complete_end > target) {
    const dim3 grid(kKvHeads, (complete_end - target) >> kKvarnGroupShift, 2);
    std::uint8_t* records = kv.records + layer * kv.records_layer_pitch;
    const unsigned first_group = target >> kKvarnGroupShift;
    Flush({staging_k, staging_v, records, kv.blocks, 0, kv.records_layer_pitch,
           KvarnRecord(kv.value_bits, KvarnValueOrder::kChannelMajor, 4,
                       kv.head_dim)
               .bytes,
           kKvHeads, kv.head_dim, first_group, target, kKvarnTailRingTokens},
          kv.value_bits, grid, stream);
  }
  // The incomplete group stays FP16 in the ring.
  const std::uint32_t leftover = std::max(target, complete_end);
  HIP_CHECK(CopyRingRows(staging_k, staging_v, ring_k, ring_v, kRowWidth,
                         target, kKvarnTailRingTokens, {leftover, end}, {},
                         true, stream));
}
}  // namespace kv
void LaunchKvarnWriteRows(const float* k, const float* v, const KvarnKvView& kv,
                          unsigned layer, const unsigned* d_pos, unsigned start,
                          unsigned rows, hipStream_t stream) {
  if (!kv.kv_heads)
    throw std::invalid_argument("KVarN needs a KV head");
  if (!rows)
    return;
  const size_t offset =
      size_t{layer} * kKvarnFp16Tokens * kv.kv_heads * kv.head_dim;
  kv::Write({k, v, static_cast<__half*>(kv.k_rows) + offset,
             static_cast<__half*>(kv.v_rows) + offset, d_pos, start, ~0U,
             kv.kv_heads, kv.head_dim},
            rows, stream);
}
void LaunchKvarnFlush(const KvarnKvView& kv, unsigned layers,
                      unsigned first_group, unsigned groups, hipStream_t stream,
                      unsigned first_layer) {
  if (!kv.kv_heads)
    throw std::invalid_argument("KVarN needs a KV head");
  if (!groups || !layers)
    return;
  if (!first_group)
    throw std::invalid_argument("KVarN group 0 is the FP16 sink");
  const size_t stride = size_t{kKvarnFp16Tokens} * kv.kv_heads * kv.head_dim;
  const size_t offset = first_layer * stride;
  kv::Flush({static_cast<const __half*>(kv.k_rows) + offset,
             static_cast<const __half*>(kv.v_rows) + offset,
             kv.records + first_layer * kv.records_layer_pitch, kv.blocks,
             stride, kv.records_layer_pitch,
             KvarnRecord(kv.value_bits, KvarnValueOrder::kChannelMajor, 4,
                         kv.head_dim)
                 .bytes,
             kv.kv_heads, kv.head_dim, first_group, ~0U, kKvarnTailRingTokens},
            kv.value_bits, dim3(kv.kv_heads, groups, 2 * layers), stream);
}
}  // namespace gufo::hip
#endif
