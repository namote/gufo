#pragma once

#include <chrono>
#include <functional>
#include <memory>

#include "src/cache/checkpoint.hpp"
#include "src/cache/streaming.hpp"

namespace gufo::server {

// Default room for reassignment snapshots (ComponentCacheResources): one
// 325K-token state (3.2 GB in the measured configuration) with
// margin. A second deep state reassigned before the first is written keeps its
// slot instead.
inline constexpr std::size_t kReassignmentSnapshotBytes = std::size_t{4} << 30;
// Pooled snapshot arenas are freed after this long unused: deep conversations
// rotating through the slots reuse them (a turn and its reassignment come
// seconds apart), while an idle server returns the pinned memory to the host
// and the RAM cache within a minute.
inline constexpr std::chrono::milliseconds kReassignmentSnapshotIdle{60000};
// Default room for held prompt ends (ComponentCacheResources), on a cache
// without a disk: the host copy a request keeps of its complete prompt,
// taken after its first token as a disk cache's prompt-end capture is, so an
// unchanged retry restores it in place (a recurrent state cannot rewind to
// it). It stays with its slot until the slot is reset or has been idle for
// reassignment_snapshot_idle. The room is at most a quarter of the host
// snapshot budget, a point at most a quarter of the room; a new one evicts
// the least recently used idle slot's held prompt end when it does not fit.
// With a disk cache and device-retained rows, the prompt end's queued disk
// write is held the same way, in the rewind arenas, until it publishes.

inline constexpr std::size_t kHeldCaptureBytes = std::size_t{4} << 30;

// Model-independent serving orchestration; the model supplies physical storage
// and binds its ordinary execution facade to adapter-owned slots. There is no
// RAM checkpoint tier: a request continues its slot's live frontier (also
// past its stable boundary while a queued capture attests the fallback),
// rewinds its slot to a point kept there (a rewind point, or the held prompt
// end of the request that left it: in memory within kHeldCaptureBytes without
// a disk, or with one only while its queued disk write is pending), or
// restores a disk checkpoint. Captures go to
// disk through the persistence queue; private states, tails and rows the slot
// cannot lend are copied first into the bounded host arenas of the snapshot
// pool.
struct ComponentCacheResources {
  std::shared_ptr<void> owner;
  std::unique_ptr<cache::Adapter> adapter;
  cache::StreamLease stream;
  // Optional lease from the same pool that keeps a number of streams free;
  // disk writes queue device reads ahead only through it.
  cache::ReserveStreamLease reserve_stream;
  cache::StagingAllocator staging;
  // Optional host bytes the slots pinned and charged to the ledger as they
  // allocated. Serving charges them on top of the cache's budget, and adds
  // them back to the runner's claim, which measures the host after them.
  std::function<std::size_t()> pinned_bytes;
  cache::PersistenceSource::CopyRows copy_observed_rows;
  // At most this many transfers of one capture/restore are in flight before
  // waiting (16 at most). When the shared pool is momentarily exhausted, the
  // batch settles its own leases and retries. One keeps generic providers
  // usable without a pool-capacity contract.
  std::size_t transfer_batch_size{1};
  std::size_t reassignment_batch_size{1};
  // Host bytes (snapshot arenas from `snapshot_allocate`, else `staging`)
  // that captures handed to the disk writer may occupy at once: private
  // states and tails of every capture, and on reassignment the whole
  // idle-slot state, which admission copies there in the foreground before
  // releasing the slot instead of keeping it leased until the writer has
  // read it. A state over the remaining room keeps the slot (SlotHold) where
  // it may, and is otherwise not captured. Zero disables the arenas.
  std::size_t reassignment_snapshot_bytes{kReassignmentSnapshotBytes};
  // Snapshots take arenas of this size (a larger piece takes its own), which
  // return to a pool once written and are reused. Pooled arenas unused for
  // reassignment_snapshot_idle are freed.
  std::size_t reassignment_snapshot_arena_bytes{std::size_t{64} << 20};
  std::chrono::milliseconds reassignment_snapshot_idle{
      kReassignmentSnapshotIdle};
  // Pool the arenas of a short prompt's capture at startup, so the first
  // capture after load does not pin them before its first token.
  bool warm_snapshot_arenas{true};
  // Snapshot-arena bytes held prompt ends may occupy at once (whole arenas;
  // kHeldCaptureBytes) on a cache without a disk, whose snapshot pool grows
  // by this much. Zero keeps no held prompt ends.
  std::size_t held_capture_bytes{kHeldCaptureBytes};
  // Optional allocator of snapshot arenas, `staging` otherwise. The copy
  // overwrites every byte the writer reads, so it need not touch the pages.
  cache::StagingAllocator snapshot_allocate;
  // Optional: false when the host cannot pin that many more snapshot bytes
  // now (beyond the host ceiling every snapshot respects); the slot is kept.
  std::function<bool(std::size_t)> snapshot_room;
};

}  // namespace gufo::server
