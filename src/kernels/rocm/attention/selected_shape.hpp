#pragma once

#include <cstdint>

namespace gufo::hip::attention {

/// The selected WMMA tile has LDS space for 2048 mask words, each naming
/// 32 four-token blocks.
inline constexpr std::uint32_t kWmmaMaskTokens = 2048U * 32U * 4U;  // 262144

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

constexpr WmmaPrefill WmmaPrefillKernel(std::uint32_t heads,
                                        std::uint32_t kv_heads,
                                        std::uint32_t dim,
                                        std::uint32_t ratio) {
  if (!heads || !kv_heads || heads % kv_heads || dim != 256 || ratio != 4)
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

/// Maximum extent of the selected-block mask for this WMMA tile geometry.
/// The plan binds per-query attention for a larger sparse extent.
[[nodiscard]] constexpr std::uint32_t WmmaPrefillContextLimit(
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t ratio) noexcept {
  return WmmaPrefillKernel(heads, kv_heads, head_dim, ratio) !=
                 WmmaPrefill::kNone
             ? kWmmaMaskTokens
             : 0U;
}

}  // namespace gufo::hip::attention
