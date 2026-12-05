#ifndef GUFO_CORE_HIP_KV_BLOCK_RETENTION_HPP_
#define GUFO_CORE_HIP_KV_BLOCK_RETENTION_HPP_

// KV-pool blocks retained by the component cache. One pool reference per
// retained block, shared by every checkpoint chunk (all layers and planes)
// that retains it; the reference drops with the last chunk.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "src/core/hip/kv_block_pool.hpp"

namespace gufo::hip {

class KvBlockRetention {
public:
  /// The owner of one retention of `block` of `pool`. A block not retained
  /// yet is retained after `wait()`, which runs outside the lock and must
  /// complete every queued write to the block: once retained, a write copies
  /// the block first. The slot must hold the block, so it is not free.
  template<class Wait>
  [[nodiscard]] std::shared_ptr<const void> Retain(
      const std::shared_ptr<KvBlockPool>& pool, std::uint32_t block,
      Wait&& wait) {
    std::shared_ptr<Retained> retained;
    {
      const std::lock_guard lock(mutex_);
      if (retained_.size() != pool->blocks())
        retained_.resize(pool->blocks());
      retained = retained_[block].lock();
    }
    if (!retained) {
      std::forward<Wait>(wait)();
      const std::lock_guard lock(mutex_);
      retained = retained_[block].lock();
      if (!retained) {
        pool->Retain(std::span(&block, 1));
        try {
          retained = std::make_shared<Retained>(pool, block);
        } catch (...) {
          pool->Release(std::span(&block, 1));
          throw;
        }
        retained_[block] = retained;
      }
    }
    return retained;
  }

  /// Whether `pointer` lies in a block of `pool` that no slot holds any more
  /// (only its retention). False for a null pool or a pointer outside it.
  [[nodiscard]] static bool OnlyRetained(const KvBlockPool* pool,
                                         const void* pointer) {
    if (pool == nullptr)
      return false;
    const auto& geometry = pool->geometry();
    const auto address = reinterpret_cast<std::uintptr_t>(pointer);
    const auto base = reinterpret_cast<std::uintptr_t>(pool->data());
    if (address < base || address - base >= geometry.bytes())
      return false;
    auto offset = static_cast<std::size_t>(address - base);
    std::size_t plane = geometry.planes().size() - 1;
    while (plane > 0 && offset < geometry.plane_offset(plane))
      --plane;
    offset =
        (offset - geometry.plane_offset(plane)) % geometry.layer_pitch(plane);
    const auto block =
        static_cast<std::uint32_t>(offset / geometry.block_bytes(plane));
    return pool->references(block) == 1;
  }

private:
  struct Retained {
    Retained(std::shared_ptr<KvBlockPool> pool, std::uint32_t block)
        : pool(std::move(pool)), block(block) {}
    ~Retained() { pool->Release(std::span(&block, 1)); }
    Retained(const Retained&) = delete;
    Retained& operator=(const Retained&) = delete;
    std::shared_ptr<KvBlockPool> pool;
    std::uint32_t block;
  };

  std::mutex mutex_;
  std::vector<std::weak_ptr<Retained>> retained_;
};

}  // namespace gufo::hip

#endif  // GUFO_CORE_HIP_KV_BLOCK_RETENTION_HPP_
