#pragma once

#include <algorithm>
#include <atomic>
#include <span>

#include "src/core/hip/snapshot_allocator.hpp"

namespace gufo::hip {
struct SnapshotRegistry;
struct SnapshotChunk;

/// Mutable checkpoint state is copied immediately; committed rows borrow
/// append-only device storage until a rewind needs their shared device copy.
/// Byte readers assemble the payload under the same lock used by writers.
class DeferredSnapshot {
public:
  void Materialize();
  [[nodiscard]] std::uint64_t DeviceBytes() const;

  DeferredSnapshot(std::shared_ptr<SnapshotRegistry> registry,
                   std::shared_ptr<void> storage,
                   std::span<std::uint8_t> payload, std::size_t prefix_begin,
                   std::size_t prefix_end, std::size_t extra_bytes);
  const auto& registry() const { return registry_; }
  bool Matches(std::span<const std::uint8_t> bytes) const {
    return payload_ == bytes.data() && payload_bytes_ == bytes.size();
  }
  // Capture a slot into its prefix/extra allocation, or borrow its rows.
  void Capture(SnapshotTransfer&, void* device, std::uint64_t offset,
               std::uint64_t bytes, std::uint64_t row_bytes, std::size_t axis);
  void LimitToLiveRows(std::span<std::uint32_t> rows) const;
  void Reattach() const;
  using Upload = std::function<bool(void*, const std::uint8_t*, std::uint64_t,
                                    const char*, hipMemcpyKind)>;
  bool Restore(const Upload&, bool borrowed, std::uint32_t keep_rows,
               void* device, std::uint64_t offset, std::uint64_t bytes,
               std::uint64_t row_bytes, const char* what) const;

private:
  friend struct SnapshotRegistry;
  struct Saved {
    std::uint64_t offset;
    std::uint64_t bytes;
    std::shared_ptr<const SnapshotChunk> chunk;
  };
  struct Region {
    void* device;
    std::uint8_t* host;
    std::uint64_t bytes;
    // Restore reattaches these rows under the registry lock.
    mutable std::uint64_t live_bytes;
    std::uint64_t pending_bytes;
    std::uint64_t row_bytes;
    std::size_t axis;
    std::vector<Saved> saved;
  };
  /// Materialize with the registry mutex already held.
  void MaterializeLocked();
  std::shared_ptr<SnapshotRegistry> registry_;
  std::shared_ptr<void> storage_;
  std::vector<Region> regions_;
  std::uint8_t* payload_;
  std::size_t payload_bytes_;
  std::uint64_t extra_used_{};
  std::shared_ptr<void> frontier_storage_;
  std::uint8_t* frontier_device_ = nullptr;
  std::uint64_t frontier_offset_ = 0;
  std::uint64_t frontier_bytes_ = 0;
  // The other small non-row regions (indexer ring, draft state, kept rows),
  // also frozen on the device until a byte reader needs them. Copying them
  // into untouched pageable payload pages cost several ms per capture.
  struct Extra {
    std::uint64_t offset;
    std::uint64_t bytes;
    std::uint8_t* device;
  };
  std::vector<Extra> extras_;
  std::shared_ptr<void> extra_storage_;
  std::uint64_t extra_bytes_ = 0;
};

struct SnapshotBlock {
  SnapshotBlock(const std::shared_ptr<SnapshotAllocator>& allocator,
                std::uint64_t bytes)
      : storage(allocator->Allocate(bytes)), capacity(bytes) {}
  std::shared_ptr<void> storage;
  std::uint64_t capacity;
  std::atomic<std::uint32_t> chunks{0};
  std::uint64_t used = 0;
};
struct SnapshotChunk {
  std::shared_ptr<SnapshotBlock> block;
  std::uint8_t* device;
  ~SnapshotChunk() { --block->chunks; }
};
struct SnapshotRegistry {
  SnapshotRegistry(std::shared_ptr<SnapshotAllocator> allocator,
                   std::size_t reuse_bytes)
      : reuse_bytes(reuse_bytes), allocator(std::move(allocator)) {}
  const std::size_t reuse_bytes;
  std::shared_ptr<SnapshotAllocator> allocator;
  std::mutex mutex;
  std::vector<std::weak_ptr<DeferredSnapshot>> pending;
  std::vector<std::weak_ptr<SnapshotBlock>> reserve;
  std::exception_ptr failure;
  void Preserve(std::span<const std::uint32_t> rows);
};

// Provenance describes rows actually copied by a restore, rather than token
// equality: different prefill shapes can produce different KV for the same
// tokens. A branch shares its parent's rows only below its restored frontier.
// These nodes retain metadata alone, never snapshot payloads or device storage.
template<class Rows>
struct SnapshotLineage {
  std::shared_ptr<const SnapshotLineage> parent;
  Rows prefix{};
  std::size_t depth = 0;
  explicit SnapshotLineage(
      std::shared_ptr<const SnapshotLineage> source = nullptr, Rows rows = {})
      : parent(std::move(source)),
        prefix(rows),
        depth(parent ? parent->depth + 1 : 0) {}

  static Rows Common(std::shared_ptr<const SnapshotLineage> left,
                     std::shared_ptr<const SnapshotLineage> right,
                     Rows bounds) {
    const auto ascend = [&](auto& node) {
      for (std::size_t i = 0; i < bounds.size(); ++i)
        bounds[i] = std::min(bounds[i], node->prefix[i]);
      node = node->parent;
    };
    if (!left || !right)
      return {};
    while (left->depth > right->depth)
      ascend(left);
    while (right->depth > left->depth)
      ascend(right);
    while (left != right) {
      if (!left->parent || !right->parent)
        return {};
      ascend(left);
      ascend(right);
    }
    return bounds;
  }
};

// One registry protects the append-only regions of a live session and its
// checkpoint views. Each codec names the independent row axes in Rows.
template<class Rows>
struct SnapshotFrontier {
  using Lineage = SnapshotLineage<Rows>;
  std::shared_ptr<SnapshotRegistry> registry;
  std::shared_ptr<const Lineage> lineage;
  Rows held{};

  void Open(auto&& allocator, std::size_t reuse_bytes) {
    if (!registry)
      registry = std::make_shared<SnapshotRegistry>(allocator(), reuse_bytes);
    if (!lineage)
      lineage = std::make_shared<Lineage>();
  }
  void Include(const Rows& rows) {
    for (std::size_t i = 0; i < held.size(); ++i)
      held[i] = std::max(held[i], rows[i]);
  }
  void Publish(const std::shared_ptr<DeferredSnapshot>& snapshot,
               const Rows& rows) {
    std::lock_guard lock(registry->mutex);
    std::erase_if(registry->pending,
                  [](const auto& entry) { return entry.expired(); });
    registry->pending.push_back(snapshot);
    Include(rows);
  }
  void Preserve(const Rows& rows) {
    Rows keep = held;
    for (std::size_t i = 0; i < keep.size(); ++i)
      keep[i] = std::min(keep[i], rows[i]);
    if (keep == held)
      return;
    std::lock_guard lock(registry->mutex);
    if (registry->failure)
      std::rethrow_exception(registry->failure);
    registry->Preserve(rows);
    held = keep;
  }

  // Publish provenance only after every copy and the session's own state
  // restore have succeeded. Reset outside both locks on a partial write.
  bool Restore(const auto* snapshot, const Rows& live, const Rows& saved,
               auto clamp, auto write, auto reset) {
    bool writing = false;
    try {
      const bool borrowed = snapshot && snapshot->registry() == registry;
      std::unique_lock<std::mutex> target, source;
      if (registry)
        target = std::unique_lock(registry->mutex, std::defer_lock);
      if (snapshot && !borrowed)
        source = std::unique_lock(snapshot->registry()->mutex, std::defer_lock);
      if (target.mutex() && source.mutex())
        std::lock(target, source);
      else if (target.mutex())
        target.lock();
      else if (source.mutex())
        source.lock();
      if (registry && registry->failure)
        std::rethrow_exception(registry->failure);
      if (snapshot && snapshot->registry()->failure)
        std::rethrow_exception(snapshot->registry()->failure);
      Rows keep{};
      if (borrowed) {
        keep = saved;
        snapshot->LimitToLiveRows(keep);
      } else if (snapshot) {
        for (std::size_t i = 0; i < keep.size(); ++i)
          keep[i] = std::min(live[i], saved[i]);
        keep = Lineage::Common(lineage, snapshot->lineage, keep);
      }
      clamp(keep);
      auto branch = snapshot
                        ? std::make_shared<Lineage>(snapshot->lineage, saved)
                        : nullptr;
      if (registry)
        registry->Preserve(keep);
      lineage.reset();
      writing = true;
      if (write(borrowed, keep)) {
        lineage = std::move(branch);
        if (borrowed)
          snapshot->Reattach();
        held = borrowed ? saved : keep;
        return true;
      }
    } catch (...) {
      if (writing)
        reset();
      throw;
    }
    reset();
    return false;
  }
};

}  // namespace gufo::hip
