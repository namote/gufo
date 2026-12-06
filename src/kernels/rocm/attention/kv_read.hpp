#pragma once

#include <hip/hip_runtime.h>

#include "src/core/hip/kv_block_table.hpp"
#include "src/kernels/rocm/attention/cell.hpp"
#include "src/kernels/rocm/attention/kv_value.hpp"
#include "src/kernels/rocm/attention/kvarn_view.hpp"
#include "src/kernels/rocm/attention/record_codes.hpp"

namespace gufo::hip::attention {

/// Row of token position `pos` in one layer of a K/V plane: through the
/// session's block table, or `pos` itself when `kv_blocks` is null.
__device__ __forceinline__ std::size_t KvRow(const std::uint32_t* kv_blocks,
                                             std::uint32_t pos) {
  return hip::KvRowInLayer(hip::KvBlockTable{kv_blocks, 0}, pos);
}

/// Row of position `pos` in a KVarN FP16 sink/tail ring, or in a staging
/// buffer whose row 0 holds `staging_first`.
__device__ __forceinline__ std::size_t KvarnFp16RowOf(
    std::uint32_t pos, std::uint32_t staging_first) {
  return staging_first == kKvarnRingRows ? KvarnPlaneRow(pos)
                                         : pos - staging_first;
}

/// Row a K/V writer stores position `pos` at: KvRow, or the KVarN FP16 sink
/// and tail ring row for kKvarnFp16RowTag (kernels.hpp).
__device__ __forceinline__ std::size_t KvWriteRow(
    const std::uint32_t* kv_blocks, std::uint32_t pos) {
  if (reinterpret_cast<std::uintptr_t>(kv_blocks) == kKvarnFp16RowTag)
    return KvarnPlaneRow(pos);
  return KvRow(kv_blocks, pos);
}

constexpr auto kKvarnOrder = hip::KvarnValueOrder::kTokenMajor;
template<int Bits>
constexpr auto kKvarnRecord = hip::KvarnRecord(Bits, kKvarnOrder, Bits);

/// Record of global group `group` and KV head `kv` in one layer's plane.
template<int Bits>
__device__ __forceinline__ std::size_t KvarnRecordOffset(
    const std::uint32_t* kv_blocks, std::uint32_t kv_heads, std::uint32_t group,
    std::uint32_t kv) {
  const std::size_t plane_row =
      kv_blocks == nullptr
          ? group
          : std::size_t{kv_blocks[group / hip::kKvarnGroupsPerBlock]} *
                    hip::kKvarnGroupsPerBlock +
                group % hip::kKvarnGroupsPerBlock;
  return (plane_row * kv_heads + kv) * kKvarnRecord<Bits>.bytes;
}

/// Entry `index` of a block table. kUniform: `index` is the same in every
/// lane of the wave, so the read is one scalar load (constant address space).
/// It then waits on its own counter instead of behind the wave's outstanding
/// K/V prefetches, which a vector load of the table would have to do.
template<bool kUniform>
__device__ __forceinline__ std::uint32_t BlockTableEntry(
    const std::uint32_t* table, std::uint32_t index) {
  if constexpr (kUniform) {
    // Only a C-style cast converts between address spaces.
    using ConstantU32 = const __attribute__((address_space(4))) std::uint32_t;
    const auto* constant = (ConstantU32*)table;  // NOLINT
    return constant[__builtin_amdgcn_readfirstlane(index)];
  } else {
    return table[index];
  }
}

/// KvRow for a position that is the same in every lane of the wave, read with
/// a scalar load. Rows of a layer fit 32 bits (a layer holds the pool's
/// blocks x 256 tokens).
__device__ __forceinline__ std::uint32_t UniformKvRow(
    const std::uint32_t* kv_blocks, std::uint32_t pos) {
  pos = __builtin_amdgcn_readfirstlane(pos);
  if (kv_blocks == nullptr)
    return pos;
  return (BlockTableEntry<true>(kv_blocks, pos >> hip::kKvBlockShift)
          << hip::kKvBlockShift) +
         (pos & (hip::kKvBlockTokens - 1));
}

/// Where a query at position `query` reads position j's K and V rows
/// (KvarnReadView), resolved once so that the row loads skip the position
/// tests and the block-table read. Bits 31-30 name the plane, bits 29-0 the
/// row: an FP16 sink or tail ring row, a staging row, or a record row
/// (plane row << 7 | token in its group). The positions of a 16-aligned run
/// that does not cross staging_first or a group start have consecutive
/// sources.
///
/// A prompt chunk's view (`cells`) gives a query the records of the groups
/// that ended before its 2048-token cell (KvarnCellStart; groups its own
/// chunk completed are quantized from staging before attention) and FP16
/// rows from the cell start on: a prompt row reads the same values whatever
/// pass it runs in (one pass, or a split at a cache boundary or a scheduler
/// budget). Decode and verification rows read every complete group's
/// records (KvarnReadGroups).
constexpr std::uint32_t kKvarnSourceShift = 30;
constexpr std::uint32_t kKvarnSourceRow = (1u << kKvarnSourceShift) - 1;
constexpr std::uint32_t kKvarnFromFp16 = 0;
constexpr std::uint32_t kKvarnFromStaging = 1;
constexpr std::uint32_t kKvarnFromRecord = 2;

/// kUniform: j is the same in every lane (the table read is scalar).
template<bool kUniform = false>
__device__ __forceinline__ std::uint32_t KvarnSource(const KvarnReadView& v,
                                                     std::uint32_t query,
                                                     std::uint32_t j) {
  const std::uint32_t end =
      v.cells ? max(hip::kKvarnSinkTokens, KvarnCellStart(query))
      : v.quant_end != 0
          ? v.quant_end
          : hip::kKvarnGroupTokens * (1 + hip::KvarnReadGroups(query));
  const bool record = j >= hip::kKvarnSinkTokens && j < end;
  if (v.k_staging != nullptr && j >= v.staging_first && !record)
    return (kKvarnFromStaging << kKvarnSourceShift) | (j - v.staging_first);
  if (j < hip::kKvarnSinkTokens)
    return j;
  if (!record)
    return KvarnPlaneRow(j);
  const std::uint32_t group = j >> hip::kKvarnGroupShift;
  // Plane rows stay below 2^23 (a billion tokens) to fit the field.
  const std::uint32_t plane_row =
      v.blocks == nullptr ? group
                          : BlockTableEntry<kUniform>(
                                v.blocks, group / hip::kKvarnGroupsPerBlock) *
                                    hip::kKvarnGroupsPerBlock +
                                group % hip::kKvarnGroupsPerBlock;
  return (kKvarnFromRecord << kKvarnSourceShift) |
         (plane_row << hip::kKvarnGroupShift) |
         (j & (hip::kKvarnGroupTokens - 1));
}

/// Eight FP16 values, dims d0..d0+7 of KV head `kv`, of the K (`key`) or V
/// row at `source` (KvarnSource). Records dequantize as
/// (code * scale + zero) * column in FP32, rounded once to FP16 as the
/// fake-quantized cache stores them. Records are 16-byte aligned, so the
/// eight per-channel factors of d0..d0+7 are one 16-byte load.
template<int Bits, bool key>
__device__ __forceinline__ uint4 KvarnLoad8(const KvarnReadView& v,
                                            std::uint32_t source,
                                            std::uint32_t kv,
                                            std::uint32_t d0) {
  constexpr auto kRecord = kKvarnRecord<Bits>;
  const std::uint32_t plane = source >> kKvarnSourceShift;
  const std::uint32_t row = source & kKvarnSourceRow;
  if (plane != kKvarnFromRecord) {
    const __half* base = plane == kKvarnFromStaging
                             ? (key ? v.k_staging : v.v_staging)
                             : (key ? v.k_fp16 : v.v_fp16);
    return *reinterpret_cast<const uint4*>(
        base + (std::size_t{row} * v.kv_heads + kv) * hip::kKvarnHeadDim + d0);
  }
  const std::uint32_t t = row & (hip::kKvarnGroupTokens - 1);
  const std::uint8_t* record =
      v.records +
      (std::size_t{row >> hip::kKvarnGroupShift} * v.kv_heads + kv) *
          kRecord.bytes;
  constexpr std::size_t codes = key ? kRecord.k_codes : kRecord.v_codes;
  const auto* row_codes = record + codes + t * (hip::kKvarnHeadDim * Bits / 8);
  std::uint64_t bytes = 0;
  std::uint32_t word = 0, high = 0;
  if constexpr (Bits == 8) {
    bytes = reinterpret_cast<const std::uint64_t*>(row_codes)[d0 / 8];
  } else {
    word = reinterpret_cast<const std::uint32_t*>(row_codes)[d0 / 8];
    if constexpr (Bits == 6)
      high = reinterpret_cast<const std::uint16_t*>(
          row_codes + hip::kKvarnHeadDim / 2)[d0 / 8];
  }
  // K: scale and zero per channel, column per token; V the other way.
  const auto* scale = reinterpret_cast<const __half*>(
      record + (key ? kRecord.k_scale : kRecord.v_scale));
  const auto* zero = reinterpret_cast<const __half*>(
      record + (key ? kRecord.k_zero : kRecord.v_zero));
  const auto* column = reinterpret_cast<const __half*>(
      record + (key ? kRecord.k_column : kRecord.v_column));
  union Half8 {
    uint4 u;
    __half h[8];
  };
  Half8 channel_a{};  // K scale or V column
  Half8 channel_b{};  // K zero
  __half token_a{};   // K column or V scale
  __half token_b{};   // V zero
  if constexpr (key) {
    channel_a.u = *reinterpret_cast<const uint4*>(scale + d0);
    channel_b.u = *reinterpret_cast<const uint4*>(zero + d0);
    token_a = column[t];
  } else {
    channel_a.u = *reinterpret_cast<const uint4*>(column + d0);
    token_a = scale[t];
    token_b = zero[t];
  }
  _Float16 h[8];
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    const float code = TokenCode<Bits>(i, bytes, word, high);
    const float s = __half2float(key ? channel_a.h[i] : token_a);
    const float z = __half2float(key ? channel_b.h[i] : token_b);
    const float c = __half2float(key ? token_a : channel_a.h[i]);
    h[i] = static_cast<_Float16>(ReadKv<KvFormat::kKvarn>(code, s, z, c));
  }
  return *reinterpret_cast<const uint4*>(h);
}

}  // namespace gufo::hip::attention
