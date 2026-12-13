#include "src/core/text/component_text_cache.hpp"

#include "src/core/text/component_text_cache_impl.hpp"

// Component cache admission: slot selection, cold reassignment, row
// reclaim, idle write-back and acquisition.
namespace gufo::server {

ComponentTextCache::ComponentTextCache(
    std::shared_ptr<TextModelRunner> runner, std::size_t count,
    const std::optional<TextRunnerDiskCacheOptions>& disk, std::size_t ceiling)
    : impl_(std::make_unique<Impl>(std::move(runner), count, disk, ceiling)) {}
ComponentTextCache::~ComponentTextCache() {
  // Graceful shutdown: once queued checkpoints are durable, write the live
  // frontiers no checkpoint covers, sharing those checkpoints' chunks. A
  // conversation stopped right after its turn otherwise resumes at its prompt
  // boundary. ~Impl drains these writes.
  if (!impl_->queue)
    return;
  impl_->queue->Drain();
  (void)WriteBackIdle(std::chrono::milliseconds::zero());
}
std::size_t ComponentTextCache::DeferredDeviceBytes(
    std::size_t per_slot) const {
  std::size_t deferred = 0;
  for (const auto& entry : impl_->entries)
    deferred +=
        per_slot - std::min(per_slot, entry->slot->InitialDeviceBytes());
  return deferred;
}
std::size_t ComponentTextCache::capacity() const noexcept {
  return impl_->entries.size();
}

bool ComponentTextCache::CaptureBeforeReset(std::size_t index,
                                            cache::BorrowedLocation location,
                                            std::vector<cache::Token> tokens,
                                            cache::InputIdentity input,
                                            std::string_view reason, bool hold,
                                            bool* held_out) noexcept {
  auto* entry = impl_->entries[index].get();
  const auto started = Clock::now();
  // A write-back still queued from this slot fails once the reset retires the
  // rows it observes: without a durable checkpoint covering the frontier, the
  // capture goes to disk itself, as the write-back would have.
  bool write_back, persist;
  {
    std::shared_ptr<RewindPoint> point;
    {
      const std::lock_guard lock(impl_->mutex);
      if (entry->frontier_dead) {
        if (held_out)
          *held_out = false;
        return false;
      }
      if (entry->drops_reply && entry->rewind &&
          Impl::RewindCurrent(*entry, *entry->rewind))
        point = entry->rewind;
    }
    // No later prompt of this conversation continues the frontier: its
    // rewind point is what goes to disk.
    if (point) {
      (void)impl_->PersistRewind(*entry, point, true, reason);
      if (held_out)
        *held_out = false;
      const std::lock_guard lock(impl_->mutex);
      entry->busy = true;
      return false;
    }
  }
  {
    const std::lock_guard lock(impl_->mutex);
    persist = entry->live_persist;
    write_back =
        persist && impl_->queue &&
        Impl::Durable(*entry) + Impl::kUncoveredCaptureTokens <= tokens.size();
  }
  bool held = false, writing = false;
  const auto log = [&](std::string_view event, std::string_view detail) {
    Logger::Info("cache", std::string("event=") + std::string(event) +
                              " reason=" + std::string(reason) +
                              " slot=" + std::to_string(index + 1) +
                              " tokens=" + std::to_string(tokens.size()) +
                              std::string(detail));
  };
  try {
    Lease lease(std::make_unique<Lease::Impl>(
        impl_.get(), entry, entry->slot->Acquire(location), tokens,
        std::move(input), tokens.size()));
    lease.impl_->write_back = write_back;
    lease.impl_->live_frontier = true;
    lease.impl_->before_reset = true;
    lease.impl_->hold_slot = hold;
    // Only admission holds here: copy the state out instead where it can.
    lease.impl_->snapshot_slot = hold;
    lease.impl_->persist = persist;
    try {
      if (!lease.TryReserveSnapshot(lease.CaptureBytes(), tokens.size(), false,
                                    SnapshotPurpose::kRetry, tokens))
        log("live_frontier_capture_refused", " cause=no_disk_cache");
      else {
        (void)lease.PublishSnapshot(tokens, lease.Capture(), false);
        if (lease.impl_->metrics.disk_queued_bytes == 0)
          // Within the disk step of a checkpoint, or the queue refused it.
          log("live_frontier_capture_refused", " cause=not_queued");
        else
          log("live_frontier_captured",
              " disk_queued_bytes=" +
                  std::to_string(lease.impl_->metrics.disk_queued_bytes) +
                  " ms=" +
                  std::to_string(std::chrono::duration<double, std::milli>(
                                     Clock::now() - started)
                                     .count()));
      }
    } catch (const cache::ResourceExhausted&) {
      log("live_frontier_capture_refused", " cause=byte_capacity");
    } catch (const std::bad_alloc&) {
      log("live_frontier_capture_refused", " cause=allocation_failed");
    } catch (const std::exception& error) {
      // Optional: the request proceeds cold-reassigned, as without a capture.
      log("live_frontier_capture_failed",
          std::string(" error=") + error.what());
    }
    // The capture only reads the slot, which stays valid and busy; the
    // caller's cold lease preserves the rows a new checkpoint borrows and
    // resets it. A held slot belongs to the queued write instead, and
    // returns to idle when it is written (or dropped unwritten).
    held = lease.impl_->held;
    writing = held && lease.impl_->metrics.disk_queued_bytes != 0;
    if (!held)
      lease.impl_->slot.Commit();
    lease.impl_->active = false;
  } catch (const std::exception& error) {
    log("live_frontier_capture_failed", std::string(" error=") + error.what());
  }
  if (held_out)
    *held_out = held;
  // A lease that could not be taken leaves the entry to the caller.
  if (!held) {
    const std::lock_guard lock(impl_->mutex);
    entry->busy = true;
  }
  return writing;
}

void ComponentTextCache::HostObservedRows(std::size_t index) noexcept {
  try {
    auto* entry = impl_->entries[index].get();
    cache::BorrowedLocation location;
    std::vector<cache::Token> tokens;
    cache::InputIdentity input;
    {
      const std::lock_guard lock(impl_->mutex);
      if (!entry->live)
        return;
      location = entry->live_location;
      tokens = entry->live_tokens;
      input = entry->live_input;
    }
    Lease lease(std::make_unique<Lease::Impl>(
        impl_.get(), entry, entry->slot->Acquire(location), tokens,
        std::move(input), tokens.size()));
    Lease::Impl::SnapshotStats stats;
    const auto reason = lease.impl_->HostCopy({}, nullptr, stats);
    if (!reason.empty() || stats.observed)
      Logger::Info("cache", "event=observed_rows_hosted slot=" +
                                std::to_string(index + 1) +
                                " rows=" + std::to_string(stats.observed) +
                                " bytes=" + std::to_string(stats.extra_bytes) +
                                (reason.empty() ? "" : " refused=" + reason));
    // Only read: the slot keeps its generation until the caller resets it.
    lease.impl_->slot.Commit();
    lease.impl_->active = false;
  } catch (const std::exception& error) {
    try {
      Logger::Info("cache", std::string("event=observed_rows_hosted slot=") +
                                std::to_string(index + 1) +
                                " error=" + error.what());
    } catch (...) {
    }
  } catch (...) {
  }
}

bool ComponentTextCache::PrepareAdmission(
    std::span<const ContinuationToken> prompt, const TextPromptContext* context,
    bool reuse, std::size_t stable) {
  std::optional<Impl::Uncovered> uncovered;
  Impl::Entry* entry = nullptr;
  {
    const std::lock_guard lock(impl_->mutex);
    const auto found =
        impl_->Lookup({impl_->identity, prompt, Inputs(prompt.size(), context),
                       stable, reuse});
    // Acquire continues an idle slot from its rewind point.
    if (reuse && impl_->FindRewind(found, prompt,
                                   Inputs(prompt.size(), context), context))
      return true;
    if (found.selected && found.selected->live) {
      const auto& live =
          *impl_->entries.at(found.selected->live->slot.value - 1);
      // Its own frontier is being written: continue it once that is done.
      if (live.writing)
        return false;
      if (!live.busy)
        return true;
    }
    entry = impl_->SelectCold();
    if (!entry)
      // A finishing write returns a slot.
      return std::ranges::none_of(impl_->entries,
                                  [](const auto& e) { return e->writing; });
    if (!impl_->queue)
      return true;
    for (std::size_t i = 0; i < impl_->entries.size(); ++i)
      if (impl_->entries[i].get() == entry)
        uncovered = impl_->UncoveredLive(i);
    if (!uncovered || (entry->held_tried == uncovered->tokens.size() &&
                       entry->held_branch == entry->branch))
      return true;
    entry->held_tried = uncovered->tokens.size();
    entry->held_branch = entry->branch;
    entry->busy = true;
  }
  const bool writing = CaptureBeforeReset(
      uncovered->index, uncovered->location, std::move(uncovered->tokens),
      std::move(uncovered->input), "reassignment", true);
  if (!writing) {
    // Captured from a host snapshot now, or refused: Acquire proceeds as
    // before.
    const std::lock_guard lock(impl_->mutex);
    if (!entry->writing)
      entry->busy = false;
  }
  return !writing;
}

bool ComponentTextCache::HostWritesPending() const {
  if (!impl_->queue)
    return false;
  const auto stats = impl_->queue->Stats();
  return stats.pending != 0 || stats.pinned_bytes != 0;
}

std::size_t ComponentTextCache::HeldPromptEndBytes() const noexcept {
  return impl_->held_arena_bytes.load();
}

bool ComponentTextCache::WriteBackDeferred() const noexcept {
  return impl_->write_back_deferred.load(std::memory_order_relaxed);
}

std::size_t ComponentTextCache::ReleaseIdleRewinds(
    std::chrono::milliseconds idle_for) {
  const auto now = Clock::now();
  {
    // Held prompt ends idle longer than the snapshot arenas' idle period
    // return their pinned memory to the host, as unused arenas do (with or
    // without a disk; a queued write keeps the pieces it reads).
    std::vector<std::shared_ptr<RewindPoint>> idle, rewinds;
    {
      const std::lock_guard lock(impl_->mutex);
      for (auto& entry : impl_->entries) {
        if (entry->busy || now - entry->idle_since <
                               impl_->resources->reassignment_snapshot_idle)
          continue;
        if (entry->prompt_end)
          idle.push_back(std::exchange(entry->prompt_end, {}));
        if (entry->previous)
          idle.push_back(std::exchange(entry->previous, {}));
        // Without a disk, so do stable-boundary rewind points (StableRewind;
        // there is nowhere to write them first). A conversation that
        // rewrites its replies keeps its point until reassignment.
        if (!impl_->queue && entry->rewind && !entry->drops_reply)
          rewinds.push_back(std::exchange(entry->rewind, {}));
      }
    }
    for (const auto& point : rewinds)
      Logger::Info("cache",
                   "schema=component-cache-v1 event=rewind_released "
                   "reason=idle_no_disk tokens=" +
                       std::to_string(point->tokens.size()) +
                       " host_bytes=" + std::to_string(point->host_bytes));
    for (const auto& point : idle)
      Logger::Info("cache",
                   "schema=component-cache-v1 event=held_released tokens=" +
                       std::to_string(point->tokens.size()) +
                       " host_bytes=" + std::to_string(point->host_bytes));
  }
  if (!impl_->queue)
    return 0;
  std::size_t released = 0;
  for (auto& entry : impl_->entries) {
    std::shared_ptr<RewindPoint> uncovered, retired;
    {
      const std::lock_guard lock(impl_->mutex);
      // The scheduler observes no queued requests before maintenance.
      // Be conservative for callers outside it: no slot may be in use.
      if (std::ranges::any_of(impl_->entries,
                              [](const auto& e) { return e->busy; }))
        return released;
      auto& point = entry->rewind;
      if (!point || !point->persist || now - entry->idle_since < idle_for ||
          !entry->live || !entry->holds_rows ||
          !Impl::Prefixes(point->tokens, entry->live_tokens))
        continue;
      // Publication can precede the writer dropping its sources. Neither a
      // pending job nor shared arenas count as memory we can release yet.
      if (std::ranges::any_of(impl_->pending_durable,
                              [&](const auto& capture) {
                                return capture &&
                                       capture->manifest.checkpoint.value ==
                                           point->pending_checkpoint;
                              }) ||
          point->ReleasableArenaBytes() != point->arena_bytes)
        continue;
      if (!impl_->index.HasCheckpoint(
              {impl_->identity, point->tokens, point->inputs},
              point->tokens.size())) {
        uncovered = point;
      } else {
        const auto idle_seconds =
            std::chrono::duration_cast<std::chrono::seconds>(now -
                                                             entry->idle_since)
                .count();
        Logger::Info("cache",
                     "schema=component-cache-v1 event=rewind_released "
                     "reason=idle host_bytes=" +
                         std::to_string(point->host_bytes) +
                         " idle_s=" + std::to_string(idle_seconds));
        // Only the retained references go away; the slot still owns its KV
        // rows and live frontier. ArenaCharge follows the last arena owner.
        if (Impl::RewindCurrent(*entry, *point))
          entry->frontier_dead = true;
        retired = std::exchange(point, {});
        ++released;
      }
    }
    // Unlike ordinary write-back's nearby coverage, release requires this
    // exact boundary. Failures retain the point; PersistRewind bounds idle
    // attempts until another turn commits.
    if (uncovered)
      (void)impl_->PersistRewind(*entry, uncovered, true, "idle", true);
  }
  return released;
}

std::size_t ComponentTextCache::WriteBackIdle(
    std::chrono::milliseconds idle_for) noexcept {
  impl_->write_back_deferred.store(false, std::memory_order_relaxed);
  if (!impl_->queue)
    return 0;
  const auto now = Clock::now();
  std::size_t queued = 0;
  bool deferred = false;
  for (std::size_t i = 0; i < impl_->entries.size(); ++i) {
    auto* entry = impl_->entries[i].get();
    cache::BorrowedLocation location;
    std::vector<cache::Token> tokens;
    cache::InputIdentity input;
    {
      // A conversation that rewrites its replies writes its rewind point
      // instead of the frontier no later prompt continues.
      std::shared_ptr<RewindPoint> point;
      {
        const std::lock_guard lock(impl_->mutex);
        if (entry->drops_reply && entry->rewind && !entry->busy &&
            now - entry->idle_since >= idle_for &&
            Impl::RewindCurrent(*entry, *entry->rewind))
          point = entry->rewind;
      }
      if (point) {
        const auto reason =
            idle_for == std::chrono::milliseconds::zero() ? "shutdown" : "idle";
        queued += impl_->PersistRewind(*entry, point, true, reason) != 0;
        continue;
      }
    }
    {
      const std::lock_guard lock(impl_->mutex);
      const auto size = entry->live_tokens.size();
      // Shutdown (idle_for zero) retries frontiers an earlier attempt could
      // not queue.
      const auto covered =
          idle_for == std::chrono::milliseconds::zero()
              ? Impl::Covered(*entry)
              : std::max(Impl::Covered(*entry), entry->write_back_tried);
      if (entry->frontier_dead || entry->busy || !entry->live ||
          !entry->holds_rows || !entry->live_persist ||
          now - entry->idle_since < idle_for ||
          size < Impl::kUncoveredCaptureTokens ||
          (covered && covered + Impl::kUncoveredCaptureTokens > size))
        continue;
      // A frontier extending a checkpoint of its own lineage still queued
      // would write that checkpoint's chunks again: wait until it is durable
      // (or dropped). The cache destructor writes what is still waiting.
      const auto& live = entry->live_input;
      const auto extends = [&](const auto& prefix, const auto& prefix_input) {
        return prefix.size() < size &&
               At(live, prefix.size()) == prefix_input &&
               std::equal(prefix.begin(), prefix.end(),
                          entry->live_tokens.begin());
      };
      // Only this execution's own pending checkpoints may cover it: the
      // persistence callback adopts no other (DurableCapture::branch).
      if (std::ranges::any_of(impl_->pending_durable, [&](const auto& capture) {
            return capture && capture->branch == entry->branch &&
                   extends(capture->manifest.tokens, capture->manifest.input);
          })) {
        // Written once that write settles: the caller tries again.
        deferred = true;
        continue;
      }
      try {
        tokens = entry->live_tokens;
        input = entry->live_input;
      } catch (const std::bad_alloc&) {
        // This function is noexcept (the destructor runs it): without room
        // for the copy, leave the frontier for a later attempt.
        continue;
      }
      entry->busy = true;
      location = entry->live_location;
    }
    const auto started = Clock::now();
    bool submitted = false, failed = false, held = false;
    try {
      Lease lease(std::make_unique<Lease::Impl>(
          impl_.get(), entry, entry->slot->Acquire(location), tokens,
          std::move(input), tokens.size()));
      lease.impl_->write_back = true;
      lease.impl_->live_frontier = true;
      lease.impl_->hold_slot = true;
      lease.impl_->capture_tokens = tokens;
      try {
        if (auto snapshot = lease.impl_->CaptureDurable()) {
          (void)lease.PublishSnapshot(tokens, std::move(snapshot), false);
          submitted = lease.impl_->metrics.disk_queued_bytes != 0;
        }
      } catch (const std::exception& error) {
        failed = true;
        Logger::Info(
            "cache",
            std::string("event=live_frontier_write_back_failed slot=") +
                std::to_string(i + 1) + " tokens=" +
                std::to_string(tokens.size()) + " error=" + error.what());
      }
      // The capture only reads the slot. Committing keeps its generation, so
      // the live frontier stays valid for the conversation's next turn
      // whether or not it was written. A held slot is committed and returned
      // to idle by its queued write (SlotHold).
      held = lease.impl_->held;
      if (!held)
        lease.impl_->slot.Commit();
      lease.impl_->active = false;
      if (!failed)
        Logger::Info(
            "cache",
            std::string("event=live_frontier_written_back slot=") +
                std::to_string(i + 1) +
                " tokens=" + std::to_string(tokens.size()) +
                " queued=" + (submitted ? "true" : "false") + " ms=" +
                std::to_string(std::chrono::duration<double, std::milli>(
                                   Clock::now() - started)
                                   .count()));
    } catch (const std::exception& error) {
      // Leasing the slot failed: nothing was read and the frontier is as it
      // was.
      Logger::Info("cache",
                   std::string("event=live_frontier_write_back_failed slot=") +
                       std::to_string(i + 1) +
                       " tokens=" + std::to_string(tokens.size()) +
                       " error=" + error.what());
    }
    const std::lock_guard lock(impl_->mutex);
    // Only a queued write covers the frontier (Persist marks it); shutdown
    // retries the rest.
    entry->write_back_tried = tokens.size();
    if (!held)
      entry->busy = false;
    queued += submitted;
  }
  impl_->write_back_deferred.store(deferred, std::memory_order_relaxed);
  return queued;
}

ComponentTextCache::RowReclaim ComponentTextCache::ReclaimRows(
    std::span<const ContinuationToken> prompt, bool reuse,
    const std::function<bool()>& enough, const TextPromptContext* context,
    std::size_t stable) {
  std::vector<const Impl::Entry*> visited;
  bool observed = false;
  std::optional<cache::BorrowedLocation> protected_live;
  {
    const std::lock_guard lock(impl_->mutex);
    auto found = impl_->Lookup({impl_->identity, prompt,
                                Inputs(prompt.size(), context), stable, reuse});
    // Token-equal cold executions can own distinct physical blocks; only the
    // selected live frontier serves this request, including its image
    // identity and stable boundary.
    if (found.selected)
      protected_live = found.selected->live;
    if (reuse)
      if (const auto choice = impl_->FindRewind(
              found, prompt, Inputs(prompt.size(), context), context))
        protected_live = impl_->entries[choice->index]->live_location;
  }
  while (!enough()) {
    Impl::Entry* entry = nullptr;
    std::size_t slot = 0, live_tokens = 0;
    std::optional<Impl::Uncovered> uncovered;
    bool live = false;
    cache::BorrowedLocation location{};
    {
      const std::lock_guard lock(impl_->mutex);
      const auto covered = [&](const Impl::Entry& e) {
        return impl_->index.HasCheckpoint(
            {impl_->identity, e.live_tokens, e.live_input},
            e.live_tokens.size());
      };
      using Rank = std::tuple<bool, bool, std::uint64_t>;
      std::optional<Rank> selected;
      bool busy = false;
      for (std::size_t i = 0; i < impl_->entries.size(); ++i) {
        auto& candidate = impl_->entries[i];
        if (candidate->busy) {
          busy = true;
          continue;
        }
        if (!candidate->holds_rows ||
            std::ranges::find(visited, candidate.get()) != visited.end() ||
            (candidate->live && protected_live &&
             protected_live->slot.value == i + 1))
          continue;
        const Rank rank{bool(candidate->live),
                        candidate->live && !covered(*candidate),
                        candidate->used};
        if (!selected || rank < *selected) {
          entry = candidate.get();
          slot = i + 1;
          selected = rank;
        }
      }
      if (!entry)
        // Rows return later only from a busy slot, a slot a queued disk job
        // still reads, or device rows a disk job keeps until it ends.
        return busy || observed || impl_->WritesHoldDeviceRows()
                   ? RowReclaim::kWaiting
                   : RowReclaim::kExhausted;
      visited.push_back(entry);
      entry->busy = true;
      location = entry->live_location;
      live = bool(entry->live);
    }
    // A queued disk job may still read rows this slot lent it: resetting
    // would wait on the scheduler thread for an active write, or fail a
    // queued one. Leave the slot until the job ends.
    if (live) {
      bool lent = false;
      try {
        auto lease = entry->slot->Acquire(location);
        lent = !lease.ObservedRows().empty();
        lease.Commit();
      } catch (...) {
        lent = true;
      }
      if (lent) {
        const std::lock_guard lock(impl_->mutex);
        entry->busy = false;
        observed = true;
        continue;
      }
    }
    {
      // With a disk cache, the uncovered frontier goes to disk, copied to
      // host memory first (or written from the slot it then keeps until the
      // writer has read it); without one it is dropped.
      const std::lock_guard lock(impl_->mutex);
      uncovered = impl_->UncoveredLive(slot - 1);
      if (uncovered && !impl_->device_components.empty() &&
          (!impl_->queue || !entry->live_persist)) {
        Logger::Info("cache",
                     "event=live_frontier_dropped reason=row_capacity "
                     "cause=no_disk_cache slot=" +
                         std::to_string(slot) +
                         " tokens=" + std::to_string(uncovered->tokens.size()));
        uncovered.reset();
      }
    }
    if (uncovered) {
      const bool device_rows = !impl_->device_components.empty();
      bool held = false;
      (void)CaptureBeforeReset(
          uncovered->index, uncovered->location, std::move(uncovered->tokens),
          std::move(uncovered->input), "row_capacity", device_rows, &held);
      // A held write keeps the slot until the writer, which yields to the
      // model for at most kPersistenceYieldLimit, has read it; the slot then
      // returns, its frontier covered, for a later reclaim.
      if (held)
        continue;
    }
    // Its rewind point retains the slot's rows: written to disk unless
    // covered, then dropped with them.
    impl_->DropRewind(*entry, "row_capacity");
    {
      const std::lock_guard lock(impl_->mutex);
      entry->branch = std::make_shared<const std::uint8_t>(0);
      entry->durable.reset();
      entry->written_back = 0;
      entry->write_back_tried = 0;
      entry->frontier_dead = false;
      live_tokens = entry->live_tokens.size();
      if (entry->live) {
        impl_->index.Erase(*entry->live);
        entry->live.reset();
        entry->live_tokens.clear();
      }
    }
    try {
      // A cold lease resets the slot, which returns its rows; dropping the
      // lease uncommitted leaves it empty.
      (void)entry->slot->Acquire();
    } catch (...) {
      const std::lock_guard lock(impl_->mutex);
      entry->busy = false;
      throw;
    }
    {
      const std::lock_guard lock(impl_->mutex);
      entry->busy = false;
      entry->holds_rows = false;
    }
    Logger::Info("cache",
                 "event=live_frontier_dropped reason=row_capacity "
                 "slot=" +
                     std::to_string(slot) +
                     " tokens=" + std::to_string(live_tokens));
  }
  return RowReclaim::kReady;
}

ComponentTextCache::HeldRows ComponentTextCache::ContinuedTokens(
    std::span<const ContinuationToken> prompt, const TextPromptContext* context,
    bool reuse, std::size_t stable) const {
  const auto input = Inputs(prompt.size(), context);
  const std::lock_guard lock(impl_->mutex);
  const auto found =
      impl_->Lookup({impl_->identity, prompt, input, stable, reuse});
  // A rewind point or held prompt end keeps the slot's blocks up to it; like
  // a live frontier, one serving the whole prompt adds no rows to count.
  if (reuse)
    if (const auto choice = impl_->FindRewind(found, prompt, input, context))
      return choice->boundary >= prompt.size()
                 ? HeldRows{}
                 : HeldRows{.tokens = choice->boundary, .live = true};
  if (!found.selected || found.selected->boundary >= prompt.size())
    return {};
  if (found.selected->live) {
    const auto& entry =
        *impl_->entries.at(found.selected->live->slot.value - 1);
    if (entry.busy || !entry.holds_rows)
      return {};
    return {.tokens = found.selected->boundary, .live = true};
  }
  // A disk restore copies every row into new blocks.
  return {};
}

std::unique_ptr<ComponentTextCache::Lease> ComponentTextCache::Acquire(
    std::span<const ContinuationToken> prompt,
    const std::function<bool()>& cancelled,
    std::shared_ptr<const TextPromptContext> context, bool reuse,
    std::size_t stable, bool stop_at_eos, bool persist) {
  if (cancelled && cancelled())
    return {};
  auto input = Inputs(prompt.size(), context.get());
  cache::PrefixLookup found;
  Impl::Entry* entry = nullptr;
  std::size_t slot_index = 0;
  std::optional<cache::BorrowedLocation> live;
  std::optional<Impl::Uncovered> evicted;
  std::vector<std::size_t> reply_starts, reply_ends;
  std::size_t common = 0;
  // How far the prompt agrees with the closest live frontier (any slot), so
  // a shorter reuse tells where the client's history changed.
  std::size_t live_agreed = 0;
  // The slot's rewind point this request is served from, and whether the
  // request keeps one of its own.
  std::shared_ptr<RewindPoint> rewind;
  bool rewind_wanted = false;
  // `rewind` is the slot's held prompt end.
  bool from_held = false;
  // A queued disk write this request restores from its captured bytes
  // (QueuedPoint) instead of waiting for its publication.
  std::optional<Impl::QueuedHold> queued;
  // Prefill continues a checkpoint exactly only from an aligned position.
  // The complete prompt stays off the alignment for an unchanged retry,
  // which continues it without prefill; a longer prompt takes an aligned
  // boundary instead (TextRunnerCapabilities::prefill_alignment).
  const std::size_t alignment = std::max<std::size_t>(
      1, impl_->runner->Descriptor().capabilities.prefill_alignment);
  {
    const std::lock_guard lock(impl_->mutex);
    if (impl_->catalog)
      impl_->catalog->Reconcile();
    found = impl_->Lookup({impl_->identity, prompt, input, stable, reuse});
    for (const auto& e : impl_->entries)
      if (e->live && live_agreed < prompt.size()) {
        const auto& frontier = e->live_tokens;
        const auto limit = std::min(frontier.size(), prompt.size());
        if (limit <= live_agreed)
          continue;
        const auto agreed = static_cast<std::size_t>(
            std::mismatch(prompt.begin(), prompt.begin() + limit,
                          frontier.begin())
                .first -
            prompt.begin());
        live_agreed = std::max(live_agreed, agreed);
      }
    // A miss reports how far a stored prompt agreed, so an empty cache can
    // be told apart from one holding only incompatible boundaries.
    if (reuse && !found.selected) {
      try {
        common =
            impl_->index.CommonPrefixTokens({impl_->identity, prompt, input});
      } catch (const std::exception&) {
        // Only reported (lookup_result): unknown agreement reads as none.
      }
    }
    if (reuse) {
      if (const auto choice =
              impl_->FindRewind(found, prompt, input, context.get())) {
        entry = impl_->entries[choice->index].get();
        live = entry->live_location;
        rewind = choice->point;
        from_held = choice->held;
      }
      // Being served from the held prompt end does not by itself mark the
      // conversation as rewriting replies (a rewind point does);
      // RewritesReply still decides for a regenerate.
      rewind_wanted =
          (rewind && !from_held) || impl_->RewritesReply(prompt, input);
    }
    // A busy slot's held prompt end of this whole prompt, into a cold slot
    // (HeldElsewhere), when no stored checkpoint and no idle live frontier
    // reaches it (one continued in place keeps priority).
    if (reuse && !entry) {
      const bool whole = impl_->runner->ReusesWholePrompt(context.get());
      const auto reached = impl_->Reached(found, prompt.size(), whole);
      if (auto point = impl_->HeldElsewhere(prompt, input, whole);
          point && reached < point->tokens.size()) {
        rewind = std::move(point);
        from_held = true;
      } else if (auto hold = impl_->HoldQueued(prompt, input, whole);
                 hold && reached < hold->capture->manifest.tokens.size()) {
        queued = std::move(hold);
      }
    }
    if (!entry && !rewind && !queued && found.selected &&
        found.selected->live) {
      const auto location = *found.selected->live;
      auto& selected_entry = *impl_->entries.at(location.slot.value - 1);
      if (!selected_entry.busy) {
        entry = &selected_entry;
        live = location;
        rewind_wanted = rewind_wanted || entry->drops_reply;
      }
    }
    if (!entry)
      entry = impl_->SelectCold();
    if (!entry)
      throw cache::SlotBusy();
    while (impl_->entries[slot_index].get() != entry)
      ++slot_index;
    if (!live)
      evicted = impl_->UncoveredLive(slot_index);
    entry->busy = true;
    entry->holds_rows = true;
    entry->used = ++impl_->clock;
  }
  // Until a lease owns the slot, any failure (an allocation in the tail
  // below) must hand the slot back, or it stays busy for the process.
  try {
    // The live frontier this cold assignment replaces would otherwise be lost;
    // the next turn of that conversation then restores an older checkpoint.
    if (evicted)
      CaptureBeforeReset(evicted->index, evicted->location,
                         std::move(evicted->tokens), std::move(evicted->input),
                         "reassignment", false);
    // Its rewind point goes too: written to disk unless covered.
    if (!live)
      impl_->DropRewind(*entry, "reassignment");
    // Disk jobs still queued may read rows this slot lent them (a prompt-end
    // capture): the cold reset would retire those rows and fail the jobs.
    // Give them host copies first; without room the jobs fail, uncached.
    if (!live)
      HostObservedRows(slot_index);
    {
      const std::lock_guard lock(impl_->mutex);
      if (!live) {
        entry->branch = std::make_shared<const std::uint8_t>(0);
        entry->durable.reset();
        entry->written_back = 0;
        entry->write_back_tried = 0;
        entry->frontier_dead = false;
        entry->drops_reply = false;
      }
      if (entry->live) {
        impl_->index.Erase(*entry->live);
        entry->live.reset();
        entry->live_tokens.clear();
      }
      if (live) {
        reply_starts = std::move(entry->reply_starts);
        reply_ends = std::move(entry->reply_ends);
      }
      entry->reply_starts.clear();
      entry->reply_ends.clear();
    }
  } catch (...) {
    const std::lock_guard lock(impl_->mutex);
    entry->busy = false;
    throw;
  }
  std::unique_ptr<Lease> lease;
  try {
    auto slot = entry->slot->Acquire(live);
    lease = std::make_unique<Lease>(std::make_unique<Lease::Impl>(
        impl_.get(), entry, std::move(slot), prompt, input, stable));
    auto& request = *lease->impl_;
    request.persist = persist;
    request.reuse = reuse;
    request.rewind_wanted = rewind_wanted;
    request.state->SetCancellationCheck(cancelled);
    request.state->SetStopAtEos(stop_at_eos);
    impl_->runner->SetPromptContext(*request.state, context);
    const auto started = Clock::now();
    // Cold Acquire has already reset the slot. Only an attempted restore (or
    // an unusable live frontier) can require another reset before cold use.
    bool clean = !live;
    // A frontier captured between prefill passes cannot select the next token
    // of a prompt that ends there; serve that prompt from a shallower boundary.
    // A request whose last prompt token must run (a detecting dynamic
    // abliteration request) reuses at most all but that token.
    const bool whole_prompt = impl_->runner->ReusesWholePrompt(context.get());
    const auto decodable = [&](std::size_t boundary) {
      return boundary < prompt.size() ||
             (whole_prompt && impl_->runner->HasDecodeFrontier(*request.state));
    };
    // Its pieces are taken now, after the cold reset above: rows this slot
    // lent the write are then read from their host copies.
    if (queued) {
      rewind = impl_->RestorePoint(*queued);
      from_held = bool(rewind);
      if (!rewind) {
        queued.reset();
      } else {
        // The request no longer waits for this write, but the write (and
        // those queued before it) still stops yielding to model work
        // (Impl::hurry) for at most a short replay's longest wait, as when
        // the request waited and the model was idle: the queue drains at the
        // same pace, so later captures do not supersede boundaries queued
        // behind it (disk spacing).
        const std::lock_guard lock(impl_->mutex);
        // Only when no hurry is marked (or it expired), never renewed for
        // the same write, and never displacing a waiting retry's.
        const auto id = queued->capture->manifest.checkpoint.value;
        const auto now = Clock::now();
        if (impl_->hurry != id &&
            (impl_->hurry == 0 || now >= impl_->hurry_until)) {
          impl_->hurry = id;
          impl_->hurry_until =
              now + detail::PublicationWaitEstimate::kShortReplayMaximumWait;
        }
      }
    }
    if (live && !rewind && !decodable(found.selected->boundary)) {
      // The restore or reset below overwrites the live rows: disk jobs still
      // reading rows it lent them get host copies first.
      try {
        Lease::Impl::SnapshotStats stats;
        (void)request.HostCopy({}, nullptr, stats);
      } catch (...) {
      }
      live.reset();
      impl_->DropRewind(*entry, "restore");
      const std::lock_guard lock(impl_->mutex);
      entry->branch = std::make_shared<const std::uint8_t>(0);
      entry->durable.reset();
      entry->written_back = 0;
      entry->write_back_tried = 0;
      entry->frontier_dead = false;
    }
    if (rewind) {
      // Rows of the frontier past the point are overwritten: disk jobs
      // still reading rows it lent them get host copies first.
      try {
        Lease::Impl::SnapshotStats stats;
        (void)request.HostCopy({}, nullptr, stats);
      } catch (...) {
      }
      const auto n = rewind->tokens.size();
      try {
        request.Rewind(*rewind);
        // A held prompt end serving the whole prompt decodes its next token.
        if (n == prompt.size() && !decodable(n))
          throw std::runtime_error("rewound prompt end has no decode frontier");
        Logger::Info(
            "cache",
            "schema=component-cache-v1 event=rewind_restored slot=" +
                std::to_string(slot_index + 1) + " point=" +
                (queued      ? "queued"
                 : from_held ? "held"
                             : "rewind") +
                " tokens=" + std::to_string(n) +
                " host_bytes=" + std::to_string(rewind->host_bytes) +
                " device_bytes=" + std::to_string(rewind->device_bytes) +
                " ms=" +
                std::to_string(std::chrono::duration<double, std::milli>(
                                   Clock::now() - started)
                                   .count()));
        // A new execution from the point: the abandoned frontier's queued
        // writes must not become its lineage. Its durable ancestor stays
        // only when it lies within the point.
        entry->history = std::make_unique<cache::ExecutionHistory>(
            cache::ExecutionHistory::RestoredUnshared(
                impl_->ledger, impl_->resources->adapter->Components(),
                impl_->identity));
        request.rewound = true;
        request.rewound_in_place = bool(live);
        request.restored = rewind->host_bytes;
        // Released after the lock below.
        std::shared_ptr<RewindPoint> stale_prompt_end, stale_rewind,
            stale_previous;
        const std::lock_guard lock(impl_->mutex);
        // A held prompt end this prompt does not repeat belongs to the
        // abandoned frontier.
        if (entry->prompt_end &&
            !Impl::Prefixes(entry->prompt_end->tokens, prompt))
          stale_prompt_end = std::exchange(entry->prompt_end, {});
        // So does such a rewind point (served from the held one): without a
        // disk it has nowhere to go, and its arenas are this request's
        // room for its own (Commit would drop it anyway).
        if (!impl_->queue && entry->rewind &&
            !Impl::Prefixes(entry->rewind->tokens, prompt))
          stale_rewind = std::exchange(entry->rewind, {});
        if (entry->previous && !Impl::Prefixes(entry->previous->tokens, prompt))
          stale_previous = std::exchange(entry->previous, {});
        entry->branch = std::make_shared<const std::uint8_t>(0);
        if (entry->durable &&
            (entry->durable->Manifest().tokens.size() > n ||
             !Impl::Prefixes(entry->durable->Manifest().tokens, prompt)))
          entry->durable.reset();
        entry->written_back = 0;
        entry->write_back_tried = 0;
        entry->frontier_dead = false;
        // Reply edges past the point belong to the abandoned frontier.
        std::erase_if(reply_starts, [&](std::size_t at) { return at >= n; });
        std::erase_if(reply_ends, [&](std::size_t at) { return at > n; });
      } catch (...) {
        try {
          Logger::Info("cache",
                       std::string("schema=component-cache-v1 "
                                   "event=restore_failed source=rewind") +
                           " tokens=" + std::to_string(n) + " reason=\"" +
                           CurrentExceptionReason() + "\"");
        } catch (...) {
        }
        request.rewound = false;
        request.rewound_in_place = false;
        request.restored = 0;
        if (!impl_->resources->adapter->Invalidate(request.slot.Execution()))
          throw;
        clean = true;
        live.reset();
        rewind.reset();
        impl_->DropRewind(*entry, "restore_failed");
        const std::lock_guard lock(impl_->mutex);
        entry->branch = std::make_shared<const std::uint8_t>(0);
        entry->durable.reset();
        entry->written_back = 0;
        entry->write_back_tried = 0;
        entry->frontier_dead = false;
      }
    }
    // A cold slot restored from another slot's held prompt end
    // (HeldElsewhere) is served too.
    bool restored = bool(live) || bool(rewind);
    if (!live && rewind)
      request.cached = rewind->tokens.size();
    if (live) {
      request.cached =
          rewind ? rewind->tokens.size() : found.selected->boundary;
      request.reply_starts = std::move(reply_starts);
      request.reply_ends = std::move(reply_ends);
      // The disk catalog evicts least recently used first. A conversation
      // served from its live frontier never restores its durable lineage,
      // so mark that lineage used too.
      const std::lock_guard lock(impl_->mutex);
      if (impl_->catalog && entry->durable)
        impl_->catalog->Touch(entry->durable->Manifest().checkpoint);
    }
    for (const auto& candidate : found.candidates) {
      if (restored || (cancelled && cancelled()))
        break;
      // Never load a whole-prompt candidate the request cannot use.
      if (candidate.live ||
          (!whole_prompt && candidate.boundary >= prompt.size()) ||
          (candidate.boundary % alignment != 0 &&
           candidate.boundary < prompt.size() && !AnyPosition(candidate)))
        continue;
      try {
        if (candidate.durable && impl_->streaming) {
          clean = false;
          cache::TransferTiming timing;
          const auto id = candidate.durable->Manifest().checkpoint;
          restored = impl_->streaming->Restore(
              id, impl_->digest, *impl_->resources->adapter,
              request.slot.Execution(), timing, {}, {},
              [this](bool private_file, cache::DiskFileId file) {
                const std::lock_guard lock(impl_->mutex);
                impl_->catalog->Invalidate(private_file, file);
              });
          if (restored) {
            request.disk_hit = true;
            request.restored = timing.bytes;
            Logger::Info(
                "cache",
                "schema=component-cache-v1 event=disk_restore tokens=" +
                    std::to_string(candidate.boundary) +
                    " bytes=" + std::to_string(timing.bytes) + " pieces=" +
                    std::to_string(timing.pieces) + " stream_acquire_ms=" +
                    std::to_string(timing.stream_acquire_ns / 1e6) +
                    " stream_wait_ms=" +
                    std::to_string(timing.stream_wait_ns / 1e6) +
                    " filesystem_ms=" +
                    std::to_string(timing.filesystem_ns / 1e6) +
                    " checksum_ms=" + std::to_string(timing.checksum_ns / 1e6) +
                    " staging_wait_ms=" +
                    std::to_string(timing.staging_wait_ns / 1e6));
            entry->history = std::make_unique<cache::ExecutionHistory>(
                cache::ExecutionHistory::RestoredUnshared(
                    impl_->ledger, impl_->resources->adapter->Components(),
                    impl_->identity));
            const std::lock_guard lock(impl_->mutex);
            impl_->catalog->Touch(id);
          }
        }
        if (restored && !decodable(candidate.boundary)) {
          if (!impl_->resources->adapter->Invalidate(request.slot.Execution()))
            throw std::runtime_error("component restore reset failed");
          entry->history.reset();
          request.restored = 0;
          request.disk_hit = false;
          restored = false;
          continue;
        }
        if (restored) {
          request.cached = candidate.boundary;
          const std::lock_guard lock(impl_->mutex);
          // This execution's durable lineage, for chunk reuse and recency of
          // later live turns.
          entry->durable = candidate.durable;
        }
      } catch (...) {
        // The next candidate is tried, so a failed restore only shortens the
        // reuse; name it so that shorter reuse is never silent.
        try {
          Logger::Info("cache",
                       std::string("schema=component-cache-v1 "
                                   "event=restore_failed source=disk") +
                           " tokens=" + std::to_string(candidate.boundary) +
                           " reason=\"" + CurrentExceptionReason() + "\"");
        } catch (...) {
          // Logging must not keep the slot from being reset below.
        }
        if (!impl_->resources->adapter->Invalidate(request.slot.Execution()))
          throw;
        clean = true;
        request.restored = 0;
      }
    }
    if (!restored) {
      if (!clean &&
          !impl_->resources->adapter->Invalidate(request.slot.Execution()))
        throw std::runtime_error("component cold initialization failed");
      entry->history = std::make_unique<cache::ExecutionHistory>(
          cache::ExecutionHistory::Cold(impl_->ledger,
                                        impl_->resources->adapter->Components(),
                                        impl_->identity));
    }
    // Restore/reset may clear the attachment; install this request again.
    impl_->runner->SetPromptContext(*request.state, context);
    request.state->ReconcileCheckpoint(request.cached);
    request.restore_time =
        request.restored
            ? std::chrono::duration<double, std::milli>(Clock::now() - started)
                  .count()
            : 0;
    request.metrics.reuse = request.rewound    ? "rewind"
                            : live             ? "live"
                            : request.disk_hit ? "disk"
                                               : "none";
    request.metrics.selection_reason = static_cast<std::uint32_t>(found.reason);
    request.metrics.selected = request.cached;
    request.metrics.restored_bytes = request.restored;
    for (const auto& candidate : found.candidates) {
      auto& deepest = candidate.live ? request.metrics.deepest_live
                                     : request.metrics.deepest_disk;
      deepest = std::max(deepest, static_cast<std::size_t>(candidate.boundary));
    }
    std::size_t nearest = 0;
    for (const auto& candidate : found.candidates)
      nearest = std::max(nearest, static_cast<std::size_t>(candidate.boundary));
    request.lookup_result = {request.cached      ? ""
                             : !reuse            ? "disabled"
                             : common || nearest ? "no_compatible_boundary"
                                                 : "no_checkpoint",
                             request.cached ? 0 : common,
                             request.cached ? request.cached : nearest};
    Logger::Info("cache",
                 "schema=component-cache-v1 event=acquire reuse=" +
                     request.metrics.reuse +
                     " selected_tokens=" + std::to_string(request.cached) +
                     " restored_bytes=" + std::to_string(request.restored) +
                     " prompt_tokens=" + std::to_string(prompt.size()) +
                     " live_agreed=" + std::to_string(live_agreed) +
                     " whole_prompt=" + (whole_prompt ? "1" : "0"));
    return lease;
  } catch (...) {
    if (lease)
      lease->Invalidate();
    else {
      const std::lock_guard lock(impl_->mutex);
      entry->busy = false;
    }
    throw;
  }
}

std::optional<TextPendingPublication> ComponentTextCache::PendingPublication(
    std::span<const ContinuationToken> prompt, const TextPromptContext* context,
    std::uint64_t checkpoint_id, std::size_t stable) const {
  if (!impl_->queue)
    return std::nullopt;
  const auto input = Inputs(prompt.size(), context);
  const std::size_t alignment = std::max<std::size_t>(
      1, impl_->runner->Descriptor().capabilities.prefill_alignment);
  const bool whole = impl_->runner->ReusesWholePrompt(context);
  const std::lock_guard lock(impl_->mutex);
  const auto found =
      impl_->Lookup({impl_->identity, prompt, input, stable, true});
  std::size_t best = found.selected ? found.selected->boundary : 0;
  // A held prompt end already serves an unchanged retry: nothing to wait for.
  const auto choice = impl_->FindRewind(prompt, input, 0, 0, whole);
  if (choice)
    best = std::max(best, choice->boundary);
  const auto held = impl_->HeldElsewhere(prompt, input, whole);
  if (held)
    best = std::max(best, held->tokens.size());
  // Nor is a queued write Acquire restores from its captured bytes, which it
  // does when no slot's point serves the prompt (QueuedPoint).
  const auto queued =
      choice || held ? nullptr : impl_->QueuedPoint(prompt, input, whole);
  if (queued && impl_->Reached(found, prompt.size(), whole) <
                    queued->manifest.tokens.size())
    best = std::max(best, queued->manifest.tokens.size());
  // What any number of waiting requests can restore: not an idle slot's live
  // frontier or in-place point, which serves the first of them only, nor a
  // queued write reading rows that slot lent it.
  std::size_t shared = held ? held->tokens.size() : 0;
  for (const auto& candidate : found.candidates)
    if (!candidate.live && (whole || candidate.boundary < prompt.size()) &&
        (candidate.boundary % alignment == 0 ||
         candidate.boundary >= prompt.size() || AnyPosition(candidate)))
      shared = std::max<std::size_t>(shared, candidate.boundary);
  if (const auto point =
          queued ? queued : impl_->QueuedPoint(prompt, input, whole);
      point && point->OwnsItsPieces())
    shared = std::max(shared, point->manifest.tokens.size());
  shared = std::min(shared, best);
  std::optional<TextPendingPublication> selected;
  for (const auto& capture : impl_->pending_durable) {
    if (!capture)
      continue;
    const auto id = capture->manifest.checkpoint.value;
    if (checkpoint_id && id != checkpoint_id)
      continue;
    const auto& tokens = capture->manifest.tokens;
    // Acquire skips an unaligned prompt checkpoint below the prompt end.
    if (tokens.size() > prompt.size() ||
        (tokens.size() % alignment != 0 && tokens.size() < prompt.size() &&
         capture->manifest.purpose != cache::CheckpointPurpose::kGenerated) ||
        capture->manifest.input != At(input, tokens.size()) ||
        !std::equal(tokens.begin(), tokens.end(), prompt.begin()))
      continue;
    // The queued capture is already known, independently of the live slot.
    // A retry can arrive before the source's cancellation settles or while
    // it still decodes. Waiting is bounded by the scheduler in either case.
    // An unchanged retry whose own complete prompt is still queued restores
    // it whole once it publishes, where an older stored boundary would
    // re-prefill the gap: it waits as a short replay, up to the short-replay
    // cap (the scheduler's PublicationLimit). A usable live frontier serves
    // it without a restore.
    const bool exact_retry = whole && tokens.size() == prompt.size() &&
                             !(found.selected && found.selected->live) &&
                             prompt.size() - std::min(prompt.size(), best) <=
                                 TextPendingPublication::kMinimumGainTokens;
    const bool short_replay =
        exact_retry ||
        (best == 0 &&
         prompt.size() <= TextPendingPublication::kMinimumGainTokens);
    // The same, when only what every waiter can restore (`shared`) is left.
    const bool shared_short_replay =
        (whole && tokens.size() == prompt.size() &&
         prompt.size() - std::min(prompt.size(), shared) <=
             TextPendingPublication::kMinimumGainTokens) ||
        (shared == 0 &&
         prompt.size() <= TextPendingPublication::kMinimumGainTokens);
    TextPendingPublication candidate{
        id,          best,   tokens.size(),      short_replay,
        exact_retry, shared, shared_short_replay};
    if (!checkpoint_id && !candidate.WorthWaiting())
      continue;
    if (!selected || candidate.pending_tokens > selected->pending_tokens ||
        (candidate.pending_tokens == selected->pending_tokens &&
         id < selected->checkpoint_id))
      selected = candidate;
  }
  // A query with a side effect: when an unchanged retry starts waiting (no
  // tracked job yet), its write stops yielding (Impl::hurry) for at most the
  // retry's longest wait. Re-polls do not renew it.
  // The write a request starts waiting for (no tracked job yet) starts
  // before older ordinary writes (PersistenceQueue::Expedite): a deep queue
  // would otherwise outlast the request's bounded wait.
  if (!checkpoint_id && selected && selected->WorthWaiting())
    (void)impl_->queue->Expedite(cache::CheckpointId{selected->checkpoint_id});
  if (!checkpoint_id && selected && selected->exact_retry &&
      selected->WorthWaiting() && impl_->hurry != selected->checkpoint_id) {
    impl_->hurry = selected->checkpoint_id;
    impl_->hurry_until =
        Clock::now() + detail::PublicationWaitEstimate::kShortReplayMaximumWait;
  }
  return selected;
}

std::size_t ComponentTextCache::CachedPrefixTokens(
    std::span<const ContinuationToken> prompt, const TextPromptContext* context,
    bool common) const {
  // An optional estimate: without metadata room it is zero, not an error.
  try {
    return CachedPrefixTokensOrThrow(prompt, context, common);
  } catch (const std::exception&) {
    return 0;
  }
}
std::size_t ComponentTextCache::CachedPrefixTokensOrThrow(
    std::span<const ContinuationToken> prompt, const TextPromptContext* context,
    bool common) const {
  const auto input = Inputs(prompt.size(), context);
  const std::lock_guard lock(impl_->mutex);
  const cache::PrefixQuery query{impl_->identity, prompt, input};
  if (common) {
    // Captures still queued for the disk count too: with no RAM checkpoint
    // tier, a conversation that just ended may only be on its way to disk
    // (its queued copy can attest a fallback, PendingFallback), and a
    // peer diverging from it should still learn the shared boundary. Their
    // complete input identity gates it, as for index records.
    auto longest = impl_->index.CommonPrefixTokens(query);
    for (const auto& capture : impl_->pending_durable) {
      if (!capture)
        continue;
      const auto& tokens = capture->manifest.tokens;
      const auto boundary = tokens.size();
      const auto expected =
          boundary <= prompt.size() ? input.At(boundary) : input.Complete();
      if (!std::ranges::equal(expected, capture->manifest.input))
        continue;
      const auto agreed = static_cast<std::size_t>(
          std::ranges::mismatch(tokens, prompt).in1 - tokens.begin());
      longest = std::max<cache::Rows>(longest, agreed);
    }
    return longest;
  }
  auto cached = impl_->index.CachedPrefixTokens(query);
  if (const auto choice = impl_->FindRewind(
          prompt, input, 0, 0, impl_->runner->ReusesWholePrompt(context)))
    cached = std::max<cache::Rows>(cached, choice->boundary);
  if (const auto point = impl_->HeldElsewhere(
          prompt, input, impl_->runner->ReusesWholePrompt(context)))
    cached = std::max<cache::Rows>(cached, point->tokens.size());
  return cached >= prompt.size() && !impl_->runner->ReusesWholePrompt(context)
             ? prompt.size() - 1
             : cached;
}
}  // namespace gufo::server
