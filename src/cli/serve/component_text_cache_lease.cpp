// Component cache lease API: lookup results, snapshot capture and
// publication, commit and invalidation.
#include "src/cli/serve/component_text_cache.hpp"
#include "src/cli/serve/component_text_cache_impl.hpp"

namespace gufo::server {

ComponentTextCache::Lease::~Lease() {
  Invalidate();
}
ContinuationState& ComponentTextCache::Lease::state() const {
  return *impl_->state;
}
bool ComponentTextCache::Lease::cache_hit() const noexcept {
  return impl_->cached != 0;
}
std::size_t ComponentTextCache::Lease::cached_tokens() const noexcept {
  return impl_->cached;
}
std::size_t ComponentTextCache::Lease::restored_snapshot_bytes()
    const noexcept {
  return impl_->restored;
}
double ComponentTextCache::Lease::restore_ms() const noexcept {
  return impl_->restore_time;
}
bool ComponentTextCache::Lease::restored_from_disk() const noexcept {
  return impl_->disk_hit;
}
ContinuationLookup ComponentTextCache::Lease::lookup() const noexcept {
  return impl_->lookup_result;
}
bool ComponentTextCache::Lease::HasSnapshotFor(
    std::span<const ContinuationToken> tokens) const {
  // The rewind point this request was served from is that state, immutable.
  if (impl_->rewound && tokens.size() == impl_->cached)
    return true;
  const std::lock_guard lock(impl_->cache->mutex);
  return impl_->cache->index.HasCheckpoint(
      {impl_->cache->identity, tokens,
       cache::InputIdentity(tokens.size(), At(impl_->input, tokens.size()))},
      tokens.size());
}
bool ComponentTextCache::Lease::TryReserveSnapshot(
    std::size_t bytes, std::size_t boundary, bool preserve,
    SnapshotPurpose purpose, std::span<const ContinuationToken> tokens) {
  (void)bytes;
  (void)preserve;
  // Every capture goes to disk, or becomes a rewind point or the held
  // prompt end; grid (history) points were RAM-only edits.
  if (!boundary || boundary > impl_->prompt.size() ||
      purpose == SnapshotPurpose::kHistory ||
      ((!impl_->persist || !impl_->cache->queue) &&
       (purpose == SnapshotPurpose::kBranchPoint ||
        (!impl_->RewindEligible(boundary) &&
         !impl_->HeldEligible(boundary, purpose)))))
    return false;
  if (tokens.empty())
    tokens = std::span<const cache::Token>(impl_->prompt).first(boundary);
  impl_->capture_tokens.assign(tokens.begin(), tokens.end());
  impl_->purpose = purpose;
  return true;
}
void ComponentTextCache::Lease::SkipSnapshot(SnapshotEventReason reason,
                                             std::size_t bytes,
                                             std::size_t boundary) noexcept {
  try {
    Logger::Info("cache",
                 "schema=component-cache-v1 event=snapshot_skipped reason=" +
                     std::to_string(static_cast<unsigned>(reason)) +
                     " tokens=" + std::to_string(boundary) +
                     " bytes=" + std::to_string(bytes));
  } catch (...) {
  }
}

bool ComponentTextCache::Lease::CaptureRefused(std::size_t boundary) const {
  auto& cache = *impl_->cache;
  if (!boundary || boundary > impl_->prompt.size())
    return false;
  // A rewind point or the held prompt end is kept in memory whatever the
  // disk would take.
  if (impl_->RewindEligible(boundary) ||
      impl_->HeldEligible(boundary, SnapshotPurpose::kContinuation))
    return false;
  // Every capture goes to disk (CaptureDurable), which refuses one without a
  // disk cache, for a request that keeps its prompt off the disk, or within
  // the disk step of an earlier checkpoint.
  if (!impl_->persist || !cache.queue || !cache.resources->copy_observed_rows)
    return true;
  // A request that reuses nothing stored (cache_prompt=false, or a miss)
  // asks here as on an empty disk: a prefill split by what the disk holds
  // would change the output bits of identical cold requests (KVarN and the
  // shared pool cannot checkpoint inside a pass). CaptureDurable still drops
  // a capture the disk step refuses, so the disk contents are unchanged. (A
  // reusing miss may still share a boundary peers taught it, by design:
  // TextRunnerPool::Acquire's common-prefix checkpoint.) The runner asks
  // before prefill, so own_anchor only spaces a lease that already queued.
  if (!impl_->reuse || impl_->cached == 0) {
    // Only this request's own captures, planned the same way, space it.
    if (!impl_->own_anchor || boundary < impl_->own_anchor ||
        boundary - impl_->own_anchor >= cache.disk_step)
      return false;
    return boundary != impl_->prompt.size() || impl_->NearRewind(boundary);
  }
  const auto tokens =
      std::span<const cache::Token>(impl_->prompt).first(boundary);
  if (!cache.WithinDiskStep(tokens, At(impl_->input, boundary)))
    return false;
  // The complete prompt is still written within the step (CompletePrompt),
  // unless a checkpoint already holds it or the request's rewind point lies
  // just before it (CaptureDurable).
  return boundary != impl_->prompt.size() || impl_->NearRewind(boundary) ||
         cache.HoldsExactly(tokens, impl_->input);
}
bool ComponentTextCache::Lease::KeepsBranchPoints() const noexcept {
  // As TryReserveSnapshot and CaptureDurable decide for a branch point.
  return impl_->persist && impl_->cache->queue &&
         impl_->cache->resources->copy_observed_rows;
}
std::size_t ComponentTextCache::Lease::CaptureBytes() const {
  return impl_->cache->CaptureCopyBytes(
      *impl_->entry->history,
      impl_->cache->resources->adapter->Positions(impl_->slot.Execution()));
}
std::size_t ComponentTextCache::Lease::CaptureBytes(
    std::size_t boundary) const {
  return impl_->cache->CaptureCopyBytes(
      *impl_->entry->history,
      impl_->cache->resources->adapter->PrefillCheckpointPositions(
          impl_->slot.Execution(), boundary));
}
std::unique_ptr<TextRunnerSnapshot> ComponentTextCache::Lease::Capture() {
  auto& request = *impl_;
  try {
    return request.CaptureDurable();
  } catch (const cache::ResourceExhausted&) {
    Logger::Info("cache",
                 "schema=component-cache-v1 event=capture_refused "
                 "reason=byte_capacity tokens=" +
                     std::to_string(request.capture_tokens.size()));
    throw;
  } catch (const std::exception& error) {
    Logger::Info(
        "cache",
        std::string("schema=component-cache-v1 event=capture_failed reason=") +
            error.what());
    throw;
  }
}
std::size_t ComponentTextCache::Lease::PublishSnapshot(
    std::vector<ContinuationToken>,
    std::shared_ptr<const ContinuationSnapshot> snapshot, bool) {
  const auto* component =
      dynamic_cast<const ComponentSnapshot*>(snapshot.get());
  if (!component || !component->durable)
    return 0;
  // Queuing is optional: a refusal or failure leaves the prompt uncached.
  try {
    const auto started = Clock::now();
    const auto queued = impl_->cache->Persist(component->durable);
    impl_->metrics.disk_queued_bytes += queued;
    if (const auto& manifest = component->durable->manifest;
        queued && SpacingAnchor(manifest.purpose))
      impl_->own_anchor = std::max(impl_->own_anchor, manifest.tokens.size());
    impl_->metrics.disk_enqueue_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - started)
            .count();
    (void)queued;
    // No RAM copy is retained: the snapshot's bytes are on their way to disk.
    return 0;
  } catch (const std::exception& error) {
    Logger::Info("cache", std::string("schema=component-cache-v1 "
                                      "event=persistence_refused reason=") +
                              error.what());
    return 0;
  }
}
std::size_t ComponentTextCache::Lease::Commit(
    std::vector<ContinuationToken> tokens,
    std::shared_ptr<const ContinuationSnapshot> snapshot,
    std::vector<ContinuationToken> live) {
  const auto bytes =
      snapshot ? PublishSnapshot(std::move(tokens), std::move(snapshot), true)
               : 0;
  if (live.empty()) {
    Invalidate();
    return bytes;
  }
  // Before the slot is committed (no execution after that); not for a point
  // the frontier does not extend, which Commit drops.
  if (impl_->rewind_point &&
      !ComponentTextCache::Impl::Prefixes(impl_->rewind_point->tokens, live)) {
    impl_->deferred_rows.clear();
    impl_->deferred_arenas.reset();
    impl_->rewind_point.reset();
  }
  impl_->CompleteRewindRows();
  auto positions =
      impl_->cache->resources->adapter->Positions(impl_->slot.Execution());
  const auto location = impl_->slot.Location();
  impl_->slot.Commit();
  std::shared_ptr<RewindPoint> stale;
  // Held prompt ends released outside the lock.
  std::vector<std::shared_ptr<RewindPoint>> dropped;
  dropped.reserve(4);
  {
    const std::lock_guard lock(impl_->cache->mutex);
    auto& starts = impl_->entry->reply_starts;
    auto& ends = impl_->entry->reply_ends;
    starts = std::move(impl_->reply_starts);
    ends = std::move(impl_->reply_ends);
    if (live.size() > impl_->prompt.size()) {
      starts.push_back(impl_->prompt.size());
      // Before the reply's final token only when that token is framing (an
      // end of turn): a reply cut off inside its text ends at its last token.
      if (impl_->cache->runner->IsControlToken(live.back()))
        ends.push_back(live.size() - 1);
      ends.push_back(live.size());
    }
    impl_->entry->live_tokens = live;
    impl_->entry->live_persist = impl_->persist;
    impl_->entry->live_stable = impl_->stable;
    impl_->entry->drops_reply = impl_->rewind_wanted;
    // A completed turn establishes a new frontier, even on a live continue.
    impl_->entry->frontier_dead = false;
    // An earlier point of this execution stays valid: the slot only appended
    // after it.
    if (impl_->rewind_point)
      impl_->entry->rewind = std::move(impl_->rewind_point);
    // So does a held prompt end; it replaces the slot's.
    if (impl_->held_point) {
      auto& cache = *impl_->cache;
      auto& point = impl_->held_point;
      // A disk one only while its write is still queued (Completed drops it
      // once that write ends); one in memory only (no disk job) stays.
      const bool ended =
          point->pending_checkpoint &&
          std::ranges::none_of(cache.pending_durable, [&](const auto& capture) {
            return capture && capture->manifest.checkpoint.value ==
                                  point->pending_checkpoint;
          });
      dropped.push_back(
          ended ? std::move(point)
                : std::exchange(impl_->entry->prompt_end, std::move(point)));
      point.reset();
    }
    // A point the new frontier does not extend serves no prompt: its rows
    // return now (released below, outside the lock).
    if (impl_->entry->rewind &&
        !ComponentTextCache::Impl::Prefixes(impl_->entry->rewind->tokens, live))
      stale = std::exchange(impl_->entry->rewind, {});
    if (impl_->entry->prompt_end && !ComponentTextCache::Impl::Prefixes(
                                        impl_->entry->prompt_end->tokens, live))
      dropped.push_back(std::exchange(impl_->entry->prompt_end, {}));
    if (impl_->entry->previous && !ComponentTextCache::Impl::Prefixes(
                                      impl_->entry->previous->tokens, live))
      dropped.push_back(std::exchange(impl_->entry->previous, {}));
    impl_->entry->live_input = impl_->input.Through(live.size());
    impl_->entry->live_location = location;
    impl_->entry->idle_since = Clock::now();
    // The slot keeps its state either way; without an index entry the next
    // turn cannot continue it and restores from disk instead.
    try {
      impl_->entry->live = impl_->cache->index.Insert(cache::LiveFrontier{
          location, std::move(live), impl_->cache->identity,
          At(impl_->input, impl_->prompt.size()), std::move(positions)});
    } catch (const std::exception& error) {
      impl_->entry->live.reset();
      impl_->entry->live_tokens.clear();
      try {
        Logger::Info("cache",
                     std::string("schema=component-cache-v1 "
                                 "event=live_frontier_unindexed reason=") +
                         error.what());
      } catch (...) {
      }
    }
    impl_->entry->busy = false;
  }
  impl_->active = false;
  return bytes;
}
void ComponentTextCache::Lease::Invalidate() noexcept {
  if (!impl_ || !impl_->active)
    return;
  try {
    impl_->state->SetCancellationCheck({});
    // Disk jobs this lease queued may still read rows it lent them: the
    // reset below would retire those rows and fail the jobs. Host copies
    // keep them; without room the jobs fail and the prompt stays uncached.
    try {
      Impl::SnapshotStats stats;
      const auto reason = impl_->HostCopy({}, nullptr, stats);
      if (!reason.empty())
        Logger::Info("cache",
                     "event=observed_rows_hosted slot=" +
                         std::to_string(impl_->slot.Location().slot.value) +
                         " refused=" + reason);
    } catch (...) {
    }
    // The deepest rewind point goes to disk before the reset drops it.
    {
      std::shared_ptr<RewindPoint> point;
      {
        const std::lock_guard lock(impl_->cache->mutex);
        point = std::exchange(impl_->entry->rewind, {});
      }
      if (impl_->rewind_point)
        point = std::exchange(impl_->rewind_point, {});
      if (point)
        (void)impl_->cache->PersistRewind(*impl_->entry, point, true,
                                          "invalidated");
    }
    // The held prompt end goes with the reset.
    {
      std::shared_ptr<RewindPoint> held, kept;
      {
        const std::lock_guard lock(impl_->cache->mutex);
        held = std::exchange(impl_->entry->prompt_end, {});
        kept = std::exchange(impl_->entry->previous, {});
      }
      impl_->held_point.reset();
    }
    impl_->slot = {};
    impl_->entry->history.reset();
    const std::lock_guard lock(impl_->cache->mutex);
    impl_->entry->branch.reset();
    impl_->entry->durable.reset();
    impl_->entry->written_back = 0;
    impl_->entry->frontier_dead = false;
    impl_->entry->write_back_tried = 0;
    impl_->entry->busy = false;
  } catch (...) {
  }
  impl_->active = false;
}

ComponentCacheMetrics ComponentTextCache::Lease::Metrics() const {
  auto report = impl_->metrics;
  report.kv_cache_type = impl_->cache->kv_cache_type;
  report.kv_layout_version = impl_->cache->kv_layout_version;
  report.ledger = impl_->cache->ledger.Snapshot();
  if (impl_->cache->queue)
    report.persistence = impl_->cache->queue->Stats();
  for (const auto& entry : impl_->cache->entries) {
    const auto spill = entry->slot->Metrics();
    report.spill.idle_bytes += spill.idle_bytes;
    report.spill.foreground_bytes += spill.foreground_bytes;
    report.spill.idle_copy_ns += spill.idle_copy_ns;
    report.spill.foreground_copy_ns += spill.foreground_copy_ns;
    report.spill.stream_wait_ns += spill.stream_wait_ns;
    report.spill.residual_wait_ns += spill.residual_wait_ns;
    report.spill.reassignments += spill.reassignments;
    report.spill.idle_failures += spill.idle_failures;
  }
  return report;
}
std::optional<ComponentCacheMetrics> ServingCacheLease::Metrics() const {
  return component_ ? std::optional(component_->Metrics()) : std::nullopt;
}

#define FORWARD_RESULT(type, name, qualifiers, args, call)         \
  type ServingCacheLease::name args qualifiers {                   \
    return component_ ? component_->name call : legacy_.name call; \
  }
FORWARD_RESULT(ContinuationState&, state, const, (), ())
FORWARD_RESULT(bool, cache_hit, const noexcept, (), ())
FORWARD_RESULT(std::size_t, cached_tokens, const noexcept, (), ())
FORWARD_RESULT(std::size_t, restored_snapshot_bytes, const noexcept, (), ())
FORWARD_RESULT(double, restore_ms, const noexcept, (), ())
FORWARD_RESULT(bool, restored_from_disk, const noexcept, (), ())
FORWARD_RESULT(ContinuationLookup, lookup, const noexcept, (), ())
FORWARD_RESULT(bool, HasSnapshotFor, const,
               (std::span<const ContinuationToken> tokens), (tokens))
FORWARD_RESULT(bool, TryReserveSnapshot, ,
               (std::size_t bytes, std::size_t boundary, bool preserve,
                SnapshotPurpose purpose,
                std::span<const ContinuationToken> tokens),
               (bytes, boundary, preserve, purpose, tokens))
FORWARD_RESULT(void, SkipSnapshot, noexcept,
               (SnapshotEventReason reason, std::size_t bytes,
                std::size_t boundary),
               (reason, bytes, boundary))
FORWARD_RESULT(std::size_t, PublishSnapshot, ,
               (std::vector<ContinuationToken> tokens,
                std::shared_ptr<const ContinuationSnapshot> snapshot,
                bool preserve),
               (std::move(tokens), std::move(snapshot), preserve))
FORWARD_RESULT(std::size_t, Commit, ,
               (std::vector<ContinuationToken> tokens,
                std::shared_ptr<const ContinuationSnapshot> snapshot,
                std::vector<ContinuationToken> live),
               (std::move(tokens), std::move(snapshot), std::move(live)))
FORWARD_RESULT(void, Invalidate, noexcept, (), ())
#undef FORWARD_RESULT
void ServingCacheLease::AdoptRestoredPrefix(std::size_t tokens,
                                            std::size_t bytes, double ms) {
  if (component_)
    throw std::logic_error("component restore is owned by the component cache");
  legacy_.AdoptRestoredPrefix(tokens, bytes, ms);
}

std::size_t ServingCacheLease::CaptureBytes() const {
  return component_->CaptureBytes();
}
std::size_t ServingCacheLease::CaptureBytes(std::size_t boundary) const {
  return component_->CaptureBytes(boundary);
}
bool ServingCacheLease::CaptureRefused(std::size_t boundary) const {
  return component_ && component_->CaptureRefused(boundary);
}
bool ServingCacheLease::KeepsBranchPoints() const noexcept {
  // The legacy cache keeps branch points in RAM.
  return !component_ || component_->KeepsBranchPoints();
}
std::unique_ptr<TextRunnerSnapshot> ServingCacheLease::Capture() {
  return component_->Capture();
}
}  // namespace gufo::server
