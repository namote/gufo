#include "src/core/hip/deferred_snapshot.hpp"

#include <algorithm>

#include "src/core/platform/pages.hpp"

namespace gufo::hip {

DeferredSnapshot::DeferredSnapshot(std::shared_ptr<SnapshotRegistry> registry,
                                   std::shared_ptr<void> storage,
                                   std::span<std::uint8_t> payload,
                                   std::size_t prefix_begin,
                                   std::size_t prefix_end,
                                   std::size_t extra_bytes)
    : registry_(std::move(registry)),
      storage_(std::move(storage)),
      payload_(payload.data()),
      payload_bytes_(payload.size()),
      frontier_offset_(prefix_begin),
      frontier_bytes_(prefix_end - prefix_begin),
      extra_bytes_(extra_bytes) {
  if (prefix_end < prefix_begin || prefix_end > payload.size() ||
      extra_bytes > payload.size() - prefix_end)
    throw std::invalid_argument("snapshot storage exceeds its payload");
  if (frontier_bytes_) {
    frontier_storage_ = registry_->allocator->AllocateSpare(frontier_bytes_);
    frontier_device_ = static_cast<std::uint8_t*>(frontier_storage_.get());
  }
  if (extra_bytes)
    extra_storage_ = registry_->allocator->Allocate(extra_bytes);
}

void DeferredSnapshot::Capture(SnapshotTransfer& transfer, void* device,
                               std::uint64_t offset, std::uint64_t bytes,
                               std::uint64_t row_bytes, std::size_t axis) {
  if (row_bytes != 0) {
    regions_.push_back(
        {device, payload_ + offset, bytes, bytes, bytes, row_bytes, axis, {}});
  } else {
    auto* destination = payload_ + offset;
    auto kind = hipMemcpyDeviceToHost;
    if (offset >= frontier_offset_ &&
        offset + bytes <= frontier_offset_ + frontier_bytes_) {
      destination = frontier_device_ + offset - frontier_offset_;
      kind = hipMemcpyDeviceToDevice;
    } else if (extra_storage_) {
      if (extra_used_ + bytes > extra_bytes_)
        throw std::logic_error("snapshot extra regions overflow");
      destination =
          static_cast<std::uint8_t*>(extra_storage_.get()) + extra_used_;
      kind = hipMemcpyDeviceToDevice;
      extras_.push_back({offset, bytes, destination});
      extra_used_ += bytes;
    }
    transfer.Enqueue(destination, device, bytes, kind);
  }
}

void DeferredSnapshot::LimitToLiveRows(std::span<std::uint32_t> rows) const {
  for (const auto& r : regions_)
    rows[r.axis] = std::min(
        rows[r.axis], static_cast<std::uint32_t>(r.live_bytes / r.row_bytes));
}
void DeferredSnapshot::Reattach() const {
  for (const auto& r : regions_)
    r.live_bytes = r.bytes;
}
bool DeferredSnapshot::Restore(const Upload& upload, bool borrowed,
                               std::uint32_t keep_rows, void* device,
                               std::uint64_t offset, std::uint64_t bytes,
                               std::uint64_t row_bytes,
                               const char* what) const {
  const auto original_offset = offset;
  const auto original_bytes = bytes;
  if (row_bytes != 0) {
    const auto skip = std::min(bytes, std::uint64_t{keep_rows} * row_bytes);
    device = static_cast<std::uint8_t*>(device) + skip;
    offset += skip;
    bytes -= skip;
  }
  if (!borrowed && row_bytes != 0) {
    // Fork directly from the source's still-live prefix.
    // Its detached tail is already present in the payload.
    // Hold both registries until the copy completes so a
    // reset or destruction cannot invalidate either side.
    for (const auto& region : regions_) {
      if (region.host != payload_ + original_offset)
        continue;
      const auto skip = offset - original_offset;
      const auto copied = region.live_bytes > skip
                              ? std::min(bytes, region.live_bytes - skip)
                              : 0;
      if (copied != 0) {
        if (!upload(device,
                    static_cast<const std::uint8_t*>(region.device) + skip,
                    copied, what, hipMemcpyDeviceToDevice))
          return false;
      }
      device = static_cast<std::uint8_t*>(device) + copied;
      offset += copied;
      bytes -= copied;
      break;
    }
  }
  if (bytes == 0)
    return true;
  if (row_bytes != 0) {
    for (const auto& region : regions_) {
      if (region.host != payload_ + original_offset || region.saved.empty())
        continue;
      const auto skip = offset - original_offset;
      for (const auto& saved : region.saved) {
        const auto begin = std::max(skip, saved.offset);
        const auto end = std::min(original_bytes, saved.offset + saved.bytes);
        if (begin < end) {
          if (!upload(static_cast<std::uint8_t*>(device) + (begin - skip),
                      saved.chunk->device + (begin - saved.offset), end - begin,
                      what, hipMemcpyDeviceToDevice))
            return false;
        }
      }
      return true;
    }
  }
  const auto* source = payload_ + offset;
  auto kind = hipMemcpyHostToDevice;
  if (frontier_storage_ && offset >= frontier_offset_ &&
      offset + bytes <= frontier_offset_ + frontier_bytes_) {
    source = frontier_device_ + offset - frontier_offset_;
    kind = hipMemcpyDeviceToDevice;
  } else if (extra_storage_ && row_bytes == 0) {
    // The destination may split a ring region differently from the
    // source, so copy every overlapping frozen piece.
    auto* target = static_cast<std::uint8_t*>(device);
    for (const auto& extra : extras_) {
      const auto begin = std::max(offset, extra.offset);
      const auto end = std::min(offset + bytes, extra.offset + extra.bytes);
      if (begin < end && !upload(target + (begin - offset),
                                 extra.device + (begin - extra.offset),
                                 end - begin, what, hipMemcpyDeviceToDevice))
        return false;
    }
    return true;
  }
  return upload(device, source, bytes, what, kind);
}

void DeferredSnapshot::Materialize() {
  std::lock_guard lock(registry_->mutex);
  if (registry_->failure)
    std::rethrow_exception(registry_->failure);
  MaterializeLocked();
}

void DeferredSnapshot::MaterializeLocked() {
  const auto transfer = registry_->allocator->Transfer();
  for (const auto& region : regions_) {
    platform::PopulateWritablePages(region.host, region.bytes);
    for (const auto& saved : region.saved)
      transfer->Enqueue(region.host + saved.offset, saved.chunk->device,
                        saved.bytes);
  }
  transfer->Finish();
  for (auto& region : regions_) {
    if (region.pending_bytes) {
      transfer->Copy(region.host, region.device, region.pending_bytes);
      region.pending_bytes = 0;
    }
  }
  if (frontier_storage_) {
    platform::PopulateWritablePages(payload_ + frontier_offset_,
                                    frontier_bytes_);
    transfer->Copy(payload_ + frontier_offset_, frontier_device_,
                   frontier_bytes_);
    frontier_storage_.reset();
  }
  if (extra_storage_) {
    for (const auto& extra : extras_)
      transfer->Enqueue(payload_ + extra.offset, extra.device, extra.bytes);
    transfer->Finish();
    extras_.clear();
    extra_storage_.reset();
  }
  for (auto& region : regions_)
    region.saved.clear();
}

std::uint64_t DeferredSnapshot::DeviceBytes() const {
  std::lock_guard lock(registry_->mutex);
  std::uint64_t bytes = (frontier_storage_ ? frontier_bytes_ : 0) +
                        (extra_storage_ ? extra_bytes_ : 0);
  std::vector<const SnapshotBlock*> blocks;
  for (const auto& region : regions_)
    for (const auto& saved : region.saved) {
      const auto* block = saved.chunk->block.get();
      if (std::find(blocks.begin(), blocks.end(), block) == blocks.end()) {
        blocks.push_back(block);
        bytes += block->capacity;
      }
    }
  return bytes;
}

void SnapshotRegistry::Preserve(std::span<const std::uint32_t> rows) {
  struct Group {
    void* device;
    std::uint64_t keep;
    std::uint64_t end;
    std::vector<std::pair<DeferredSnapshot::Region*, std::size_t>> regions;
  };
  std::vector<std::shared_ptr<DeferredSnapshot>> snapshots;
  std::vector<Group> groups;
  std::vector<std::shared_ptr<SnapshotBlock>> available;
  // Only overwritten rows need backing storage. Appending borrows K/V in
  // place and does not allocate another context's worth of device pages.
  for (auto it = reserve.begin(); it != reserve.end();) {
    if (auto block = it->lock()) {
      if (block->chunks == 0)
        block->used = 0;
      if (block->used < block->capacity &&
          block->capacity - block->used <= reuse_bytes)
        available.push_back(std::move(block));
      ++it;
    } else {
      it = reserve.erase(it);
    }
  }
  for (auto it = pending.begin(); it != pending.end();) {
    if (auto snapshot = it->lock()) {
      for (auto& region : snapshot->regions_) {
        const auto keep = std::uint64_t{rows[region.axis]} * region.row_bytes;
        if (keep < region.pending_bytes) {
          auto group = std::find_if(
              groups.begin(), groups.end(),
              [&](const auto& entry) { return entry.device == region.device; });
          if (group == groups.end()) {
            groups.push_back({region.device,
                              keep,
                              region.pending_bytes,
                              {{&region, snapshots.size()}}});
          } else {
            group->end = std::max(group->end, region.pending_bytes);
            group->regions.emplace_back(&region, snapshots.size());
          }
        }
      }
      snapshots.push_back(std::move(snapshot));
      ++it;
    } else {
      it = pending.erase(it);
    }
  }
  struct Copy {
    void* device;
    std::uint64_t begin;
    std::uint64_t end;
    std::vector<DeferredSnapshot::Region*> regions;
    std::vector<std::size_t> owners;
  };
  std::vector<Copy> copies;
  for (const auto& group : groups) {
    std::vector<std::uint64_t> ends{group.keep};
    for (const auto& [region, owner] : group.regions) {
      (void)owner;
      ends.push_back(region->pending_bytes);
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    for (std::size_t index = 1; index < ends.size(); ++index) {
      Copy copy{group.device, ends[index - 1], ends[index], {}, {}};
      for (const auto& [region, owner] : group.regions)
        if (region->pending_bytes >= copy.end) {
          copy.regions.push_back(region);
          copy.owners.push_back(owner);
        }
      copies.push_back(std::move(copy));
    }
  }
  // Pack rows with the same consumers together across layers. Each consumer
  // set gets one allocation, so protecting a deep prefix avoids dozens of
  // small allocations. A short checkpoint retains only its own rows and at
  // most bounded slack from a reused block belonging to other consumers.
  std::stable_sort(copies.begin(), copies.end(),
                   [](const auto& left, const auto& right) {
                     return left.owners < right.owners;
                   });
  std::uint64_t capacity = 0;
  for (const auto& block : available)
    capacity += block->capacity - block->used;
  // Allocate before enqueuing any copy or changing a checkpoint. Allocation
  // failure then leaves the source and every retained checkpoint intact.
  std::vector<std::uint64_t> commits;
  std::uint64_t needed = 0;
  for (std::size_t first = 0; first < copies.size();) {
    auto last = first;
    std::uint64_t bytes = 0;
    while (last < copies.size() &&
           copies[last].owners == copies[first].owners) {
      bytes += copies[last].end - copies[last].begin;
      ++last;
    }
    const auto reused = std::min(capacity, bytes);
    capacity -= reused;
    bytes -= reused;
    if (bytes != 0) {
      commits.push_back(bytes);
      needed += bytes;
    }
    first = last;
  }
  bool device = needed == 0 || allocator->Fits(needed);
  if (device) {
    try {
      for (const auto bytes : commits) {
        auto block = std::make_shared<SnapshotBlock>(allocator, bytes);
        reserve.push_back(block);
        available.push_back(std::move(block));
      }
    } catch (const hip::SnapshotDeviceExhausted&) {
      device = false;
    }
  }
  if (!device) {
    // No device room for the overwritten rows: move each affected checkpoint
    // into its host payload, which the snapshot budget already charges. This
    // also releases the device copies it held from earlier rewinds.
    std::vector<bool> affected(snapshots.size());
    for (const auto& copy : copies)
      for (const auto owner : copy.owners)
        affected[owner] = true;
    for (std::size_t index = 0; index < snapshots.size(); ++index)
      if (affected[index])
        snapshots[index]->MaterializeLocked();
    copies.clear();
    available.clear();
  }
  std::size_t block_index = 0;
  std::unique_ptr<SnapshotTransfer> transfer;
  for (auto& copy : copies) {
    for (auto begin = copy.begin; begin < copy.end;) {
      if (block_index < available.size() &&
          available[block_index]->used == available[block_index]->capacity)
        ++block_index;
      if (block_index >= available.size())
        throw std::logic_error(
            "snapshot protection exceeded allocated storage");
      auto& used = available[block_index]->used;
      const auto bytes =
          std::min(available[block_index]->capacity - used, copy.end - begin);
      auto chunk = std::make_shared<SnapshotChunk>();
      chunk->block = available[block_index];
      ++chunk->block->chunks;
      chunk->device =
          static_cast<std::uint8_t*>(chunk->block->storage.get()) + used;
      if (!transfer)
        transfer = allocator->Transfer();
      transfer->Enqueue(chunk->device,
                        static_cast<const std::uint8_t*>(copy.device) + begin,
                        bytes, hipMemcpyDeviceToDevice);
      for (auto* region : copy.regions)
        region->saved.push_back({begin, bytes, chunk});
      used += bytes;
      begin += bytes;
    }
  }
  if (transfer)
    transfer->Finish();
  for (const auto& snapshot : snapshots) {
    for (auto& region : snapshot->regions_) {
      const auto keep = std::uint64_t{rows[region.axis]} * region.row_bytes;
      region.pending_bytes = std::min(region.pending_bytes, keep);
      region.live_bytes = std::min(region.live_bytes, keep);
    }
  }
}

}  // namespace gufo::hip
