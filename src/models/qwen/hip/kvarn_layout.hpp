#ifndef GUFO_MODELS_QWEN_HIP_KVARN_LAYOUT_HPP_
#define GUFO_MODELS_QWEN_HIP_KVARN_LAYOUT_HPP_

// KVarN attention KV storage for Qwen3.8-27B on the shared format of
// src/kernels/rocm/kv/kvarn_layout.hpp: this model's kernel shape (4 KV heads,
// 24 query heads, channel-major values), pool planes and tuned split and
// prefill policies. Host-only arithmetic, so the sizes and the split policy are
// testable without a GPU.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "src/core/hip/kv_block_layout.hpp"
#include "src/kernels/rocm/attention/kvarn_shape.hpp"
#include "src/models/qwen/hip/execution_policy.hpp"

namespace gufo::hip {

[[nodiscard]] constexpr int KvarnValueBits(QwenKvCacheStorage storage) {
  return storage == QwenKvCacheStorage::kKvarnK4V2   ? 2
         : storage == QwenKvCacheStorage::kKvarnK4V4 ? 4
                                                     : 0;
}

/// Planes of a Qwen attention KV block pool for `storage`: FP16 K and V
/// rows, one KVarN record plane, none for the FP32 reference (no pool).
[[nodiscard]] inline std::vector<KvBlockPlane> QwenKvBlockPlanes(
    std::uint32_t layers, std::uint32_t kv_heads, std::uint32_t head_dim,
    QwenKvCacheStorage storage) {
  if (const int bits = KvarnValueBits(storage); bits != 0)
    return {KvarnRecordPlane(layers, kv_heads, bits,
                             KvarnValueOrder::kChannelMajor, 4, head_dim)};
  if (storage != QwenKvCacheStorage::kFp16)
    return {};
  const KvBlockPlane rows{.layers = layers,
                          .row_bytes = static_cast<std::size_t>(kv_heads) *
                                       head_dim * sizeof(std::uint16_t)};
  return {rows, rows};
}

/// A shared Qwen KV block pool for `planes`: block bytes, the blocks one
/// `max_context` session needs, and the pool's blocks: `pool_bytes` worth,
/// or `sessions` full sessions when it is zero. The same bytes hold about
/// 4.9 (k4v2) or 3.7 (k4v4) times the FP16 tokens.
struct QwenKvPoolSize {
  std::size_t block_bytes{0};
  std::size_t session_blocks{0};
  std::size_t blocks{0};
};
[[nodiscard]] inline QwenKvPoolSize SizeQwenKvPool(
    const std::vector<KvBlockPlane>& planes, std::uint32_t max_context,
    std::size_t sessions, std::size_t pool_bytes) {
  QwenKvPoolSize size;
  size.block_bytes = KvBlockGeometry(planes, 1).bytes_per_block();
  size.session_blocks = KvBlockGeometry::BlocksFor(max_context);
  size.blocks = pool_bytes != 0 ? pool_bytes / size.block_bytes
                                : sessions * size.session_blocks;
  return size;
}

}  // namespace gufo::hip

#endif  // GUFO_MODELS_QWEN_HIP_KVARN_LAYOUT_HPP_
