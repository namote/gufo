#pragma once

#include <cstdint>

#include "src/core/hip/kv_block_layout.hpp"

namespace gufo::hip::attention {

/// The selected WMMA tile has LDS space for 2048 mask words, each naming
/// 32 four-token blocks (kWmmaMaskRatio).
inline constexpr std::uint32_t kWmmaMaskTokens = 2048U * 32U * 4U;  // 262144

/// Tokens per indexer key row (selected.hpp): a KV block holds a whole
/// number of key rows.
[[nodiscard]] constexpr bool IndexerKeyRatio(std::uint32_t ratio) noexcept {
  return ratio && ratio <= kKvBlockTokens && kKvBlockTokens % ratio == 0;
}

/// Selection ranks scores by uint32 keys. Weighted (signed) scores take a
/// key that preserves float order: negatives below positives, -0 equal to
/// +0. Unweighted ReLU sums are non-negative and rank by their own bits.
[[nodiscard]] constexpr std::uint32_t OrderedScoreKey(
    std::uint32_t bits) noexcept {
  if (bits == 0x80000000u)
    bits = 0;
  return bits & 0x80000000u ? ~bits : bits | 0x80000000u;
}

// The two-row decode group, sparse index-list compaction and split merge
// identify the compiled per-query launch sequence.
constexpr unsigned PerQueryClass(bool pair, bool compact, bool merge) {
  return unsigned(pair) | unsigned(compact) * 2 | unsigned(merge) * 4;
}
constexpr unsigned kPerQueryClasses = PerQueryClass(true, true, true) + 1;

/// The tiled per-query kernel (AttentionKernel: 256-wide heads, two or four
/// query heads of one KV head per block). Other geometries take the common
/// per-query map. GatheredAttention covers exactly this geometry.
constexpr bool TiledPerQueryShape(std::uint32_t heads, std::uint32_t kv_heads,
                                  std::uint32_t dim) {
  return heads && kv_heads && heads % kv_heads == 0 && dim == 256 &&
         (heads / kv_heads) % 4 == 0;
}

/// GatheredAttention's shape rule, shared by its launcher and the plan gate
/// that routes rows to it: the tiled geometry, compressed blocks
/// (ratio > 0) and split partials (splits >= 2) it merges.
constexpr bool GatheredAttentionShape(std::uint32_t heads,
                                      std::uint32_t kv_heads, std::uint32_t dim,
                                      std::uint32_t ratio,
                                      std::uint32_t splits) {
  return TiledPerQueryShape(heads, kv_heads, dim) && ratio > 0 && splits >= 2;
}

enum class WmmaPrefill : std::uint8_t { kNone, kGroup4, kGroup8, kGroup12 };

/// The WMMA prefill tiles' head geometry (dense and masked): 256-wide heads
/// whose GQA group splits into whole tiles of 4, 8 or 12 query heads. One
/// KV head (MQA) is a group of all query heads.
constexpr WmmaPrefill WmmaPrefillKernel(std::uint32_t heads,
                                        std::uint32_t kv_heads,
                                        std::uint32_t dim) {
  if (!heads || !kv_heads || heads % kv_heads || dim != 256)
    return WmmaPrefill::kNone;
  const auto group = heads / kv_heads;
  if (group % 12 == 0)
    return WmmaPrefill::kGroup12;
  if (group % 8 == 0)
    return WmmaPrefill::kGroup8;
  if (group % 4 == 0)
    return WmmaPrefill::kGroup4;
  return WmmaPrefill::kNone;
}

/// The masked WMMA tile reads its selection in blocks of this many tokens
/// (one block per softmax lane), or token by token (kWmmaTokenRatio, plain
/// F16 cache rows only). Other selection ratios attend their sparse rows
/// with the per-query kernel.
inline constexpr std::uint32_t kWmmaMaskRatio = 4;
inline constexpr std::uint32_t kWmmaTokenRatio = 1;

/// Maximum extent of the selected-block mask for this WMMA tile geometry and
/// selection ratio (the register-held union mask holds kWmmaMaskTokens /
/// kWmmaMaskRatio blocks); 0 when the masked tile does not apply. Token
/// selection reads plain F16 cache rows only (RunWmma refuses it over
/// packed caches). The plan
/// binds per-query attention for a larger sparse extent.
[[nodiscard]] constexpr std::uint32_t WmmaPrefillContextLimit(
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t ratio) noexcept {
  return WmmaPrefillKernel(heads, kv_heads, head_dim) != WmmaPrefill::kNone &&
                 (ratio == kWmmaMaskRatio || ratio == kWmmaTokenRatio)
             ? kWmmaMaskTokens / kWmmaMaskRatio * ratio
             : 0U;
}

/// Whether a pass ending at absolute position `end` (exclusive) needs the
/// indexer. While every query sees at most `top_k` causal positions the
/// selection is all of them, so attention is dense by definition and the
/// indexer's scores are never read.
[[nodiscard]] constexpr bool SparseSelection(std::uint64_t end,
                                             std::uint32_t top_k) noexcept {
  return end > top_k;
}

}  // namespace gufo::hip::attention
