#pragma once

#include <hip/hip_fp16.h>

#include <cstdint>

namespace gufo::hip::attention {

inline constexpr std::uintptr_t kKvarnFp16RowTag = 1;
inline constexpr std::uint32_t kKvarnRingRows = ~0U;

/// A `kv_blocks` value for the K/V writers (PrepareAttention,
/// AttentionF16Gemm, StoreKv) of a KVarN session: position p goes to row
/// KvarnPlaneRow(p) of the session's FP16 sink and tail ring
/// ([kKvarnPlaneTokens][kv row] per layer) instead of a block-table row.
/// Readers never take it.
inline const std::uint32_t* KvarnFp16Rows() noexcept {
  return reinterpret_cast<const std::uint32_t*>(kKvarnFp16RowTag);
}

/// One layer's KVarN K/V as the attention kernels read it. Position j of a
/// query at position p is
///   * a sink row for j < 128 (from staging in a chunk starting in the sink);
///   * a k4v4 token-major record row for 128 <= j < end: with `cells` (a
///     prompt chunk) end is p's cell start, the groups that ended before its
///     2048-token cell (KvarnCellStart; a chunk quantizes the groups it
///     completes before attention); otherwise quant_end, or with quant_end
///     zero 128 * (1 + hip::KvarnReadGroups(p)), every group that ended at or
///     before p (decode and verification rows);
///   * otherwise a staging row when `k_staging` is set and j >= staging_first
///     (the rows a prompt chunk writes, and the ring rows before it);
///   * otherwise a tail ring row (KvarnPlaneRow).
/// Rows are in the rotated frame: rotate queries in and the context out.
struct KvarnReadView {
  const __half* k_fp16{nullptr};  ///< [kKvarnPlaneTokens][kv_heads * 256]
  const __half* v_fp16{nullptr};
  const __half* k_staging{nullptr};
  const __half* v_staging{nullptr};
  std::uint32_t staging_first{0};
  const std::uint8_t* records{nullptr};  ///< this layer's record plane
  const std::uint32_t* blocks{nullptr};  ///< block table; null: plane row g
  std::uint32_t quant_end{0};
  std::uint32_t kv_heads{0};
  int bits{4};
  /// A prompt chunk's view: a query reads records only before its cell
  /// (KvarnCellStart), FP16 rows from there on (staging and the ring).
  bool cells{false};
};

}  // namespace gufo::hip::attention
