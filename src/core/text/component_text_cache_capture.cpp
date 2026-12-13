// Component cache leases: capture for disk and RAM, rewind points, host
// copies of slot rows.
#include "src/core/text/component_text_cache.hpp"
#include "src/core/text/component_text_cache_impl.hpp"

namespace gufo::server {

std::unique_ptr<TextRunnerSnapshot>
ComponentTextCache::Lease::Impl::CaptureDurable() {
  if (purpose != SnapshotPurpose::kBranchPoint &&
      purpose != SnapshotPurpose::kHistory &&
      RewindEligible(capture_tokens.size()) &&
      std::equal(capture_tokens.begin(), capture_tokens.end(), prompt.begin()))
    // An optional rewind point the arenas refused leaves the ordinary disk
    // capture, as without one.
    if (auto snapshot = CaptureRewind())
      return snapshot;
  if (!persist || !cache->queue || !cache->resources->copy_observed_rows ||
      purpose == SnapshotPurpose::kHistory) {
    // No disk write: the complete prompt is kept as the held prompt end, so
    // an unchanged retry restores it in place.
    if (HeldEligible(capture_tokens.size(), purpose) &&
        std::ranges::equal(capture_tokens, prompt))
      if (auto snapshot = CaptureRewind(true))
        return snapshot;
    throw cache::ResourceExhausted();
  }
  const auto capture_input = At(input, capture_tokens.size());
  // The complete prompt within the disk step is still written, as an
  // off-step prompt end (CheckpointPurpose::kPromptEnd): an unchanged retry,
  // a discarded answer, or a follow-up whose client drops the generated
  // reasoning diverges exactly there. It anchors no spacing, and the next
  // prompt end of the conversation supersedes it (SupersedePromptEnds).
  bool off_step = false;
  if (purpose != SnapshotPurpose::kBranchPoint && !write_back &&
      cache->WithinDiskStep(capture_tokens, capture_input)) {
    const char* refusal = "min_step";
    // A rewind point this request keeps just before the prompt end already
    // serves its retry in place (and goes to disk before its slot is reset).
    if (CompletePrompt() && !NearRewind(capture_tokens.size())) {
      off_step = !cache->HoldsExactly(capture_tokens, input);
      refusal = "covered";
    }
    if (!off_step) {
      Logger::Info(
          "cache",
          std::string("schema=component-cache-v1 event=capture_refused "
                      "reason=") +
              refusal + " tokens=" + std::to_string(capture_tokens.size()));
      return {};
    }
  }
  // The complete prompt's write reads the slot's held prompt end, which
  // serves an unchanged retry in place while the write is queued, also once
  // the frontier has moved on (a regenerate). A point refused (rows the
  // device does not retain, arena room, a full queue) leaves the ordinary
  // capture below.
  if (PromptEndEligible(capture_tokens.size(), purpose) &&
      std::ranges::equal(capture_tokens, prompt))
    if (auto snapshot = CaptureRewind(true, true, off_step))
      return snapshot;
  const auto positions = cache->resources->adapter->Positions(slot.Execution());
  const auto descriptors = cache->resources->adapter->Components();
  struct Copy {
    cache::PayloadRequest request;
    cache::DiskFileId file;
    bool private_file;
  };
  // Every piece this capture writes, for a direct write that reads each one
  // from the slot (or its host snapshot).
  using Piece = SlotPiece;
  std::size_t pieces = 0;
  for (const auto& d : descriptors) {
    const auto p =
        std::ranges::find(positions, d.id, &cache::ComponentPosition::id);
    if (p == positions.end())
      throw std::logic_error("incomplete durable capture positions");
    pieces += d.kind == cache::ComponentKind::kPrivateState
                  ? 1
                  : p->valid_rows / d.rows_per_chunk +
                        bool(p->valid_rows % d.rows_per_chunk);
  }
  // Admit metadata before vectors/owners. No append payload allocation is
  // admitted for the native rows: observations may be retired at any guard.
  auto admission = cache->ledger.Reserve(
      cache::ResourceCategory::kMetadata,
      sizeof(DurableCapture) + sizeof(ComponentSnapshot) +
          capture_tokens.size() * sizeof(cache::Token) + capture_input.size() +
          descriptors.size() * sizeof(cache::DiskComponent) +
          pieces *
              (sizeof(cache::DiskPayload) + sizeof(cache::PersistenceSource) +
               sizeof(Copy) + sizeof(Piece) + 256));
  auto durable = std::make_shared<DurableCapture>();
  durable->metadata = admission.Convert();
  durable->write_back = write_back;
  durable->step_exempt = off_step;
  if (off_step)
    durable->prompt_inputs = input;
  std::shared_ptr<const cache::DiskDescription> ancestor;
  {
    const std::lock_guard lock(cache->mutex);
    durable->branch = entry->branch;
    ancestor = entry->durable;
  }
  if (ancestor) {
    const auto& previous = ancestor->Manifest();
    if (previous.tokens.size() > capture_tokens.size() ||
        !std::equal(previous.tokens.begin(), previous.tokens.end(),
                    capture_tokens.begin()) ||
        previous.input != At(input, previous.tokens.size()))
      ancestor.reset();
    else {
      durable->ancestor_pin = ancestor->Pin();
      if (!durable->ancestor_pin)
        ancestor.reset();
    }
  }
  auto& manifest = durable->manifest;
  manifest.checkpoint = cache::ExecutionHistory::AllocateCheckpointId();
  manifest.lineage =
      ancestor ? ancestor->Manifest().lineage : entry->history->Lineage();
  manifest.compatibility = cache->digest;
  manifest.input = capture_input;
  manifest.tokens = capture_tokens;
  manifest.purpose = purpose == SnapshotPurpose::kBranchPoint
                         ? cache::CheckpointPurpose::kLearned
                     : live_frontier ? cache::CheckpointPurpose::kGenerated
                     : off_step      ? cache::CheckpointPurpose::kPromptEnd
                                     : cache::CheckpointPurpose::kPrompt;
  manifest.components.reserve(descriptors.size());
  durable->sources.reserve(pieces);
  std::vector<Copy> copies;
  copies.reserve(pieces);
  std::vector<Piece> all_pieces;
  all_pieces.reserve(pieces);
  // A capture before a reset that may keep its slot does: the writer then
  // reads every piece from it (SlotHold). Without the slot, the reset right
  // after would retire every row it lends, so it lends none and stages them.
  bool direct = before_reset && hold_slot;
  const bool lend = !before_reset;
  // Whether a request may restore this capture while it is queued
  // (DurableCapture::restorable): no piece inherited from disk or read from
  // a held slot.
  bool restorable = true, inherits = false;
  const auto device_rows = [&](cache::ComponentId id) {
    return std::ranges::find(cache->device_components, id) !=
           cache->device_components.end();
  };
  for (const auto& d : descriptors) {
    const auto p =
        std::ranges::find(positions, d.id, &cache::ComponentPosition::id);
    cache::DiskComponent component{.descriptor = d, .position = *p};
    const auto completed =
        d.kind == cache::ComponentKind::kAppendRows
            ? p->valid_rows / d.rows_per_chunk * d.rows_per_chunk
            : 0;
    cache::Rows inherited = 0;
    if (completed && ancestor) {
      const auto& components = ancestor->Manifest().components;
      const auto previous = std::ranges::find_if(
          components, [&](const auto& c) { return c.descriptor.id == d.id; });
      if (previous != components.end()) {
        const auto chunks = std::min<std::size_t>(previous->chunks.size(),
                                                  completed / d.rows_per_chunk);
        component.chunks.assign(previous->chunks.begin(),
                                previous->chunks.begin() + chunks);
        inherited = chunks * d.rows_per_chunk;
      }
    }
    if (inherited)
      inherits = true;
    // Completed rows the adapter retains in device storage are written from
    // those references, which no later mutation changes. The others are lent
    // as one view, or chunk by chunk when they lie on several runs of device
    // blocks; only rows the slot can neither retain nor lend are staged.
    const bool retains = !direct && device_rows(d.id);
    std::shared_ptr<cache::BorrowedRows> rows;
    std::vector<std::shared_ptr<cache::BorrowedRows>> chunk_rows;
    if (completed) {
      if (inherited != completed && !direct && !retains && lend) {
        auto view = cache->resources->adapter->BorrowRowsView(
            slot.Execution(), d.id, inherited, completed);
        if (!view.empty())
          rows = slot.Observe(d.id, inherited, completed, view);
        else if (completed - inherited > d.rows_per_chunk) {
          chunk_rows.resize((completed - inherited) / d.rows_per_chunk);
          for (std::size_t i = 0; i < chunk_rows.size(); ++i) {
            const auto first = inherited + i * d.rows_per_chunk;
            const auto end = first + d.rows_per_chunk;
            auto chunk = cache->resources->adapter->BorrowRowsView(
                slot.Execution(), d.id, first, end);
            if (!chunk.empty())
              chunk_rows[i] = slot.Observe(d.id, first, end, chunk);
          }
        }
      }
      component.chunks.reserve(completed / d.rows_per_chunk);
    }
    const auto capture = [&](cache::Rows first, cache::Rows end,
                             bool private_file) {
      const bool private_state = d.kind == cache::ComponentKind::kPrivateState;
      const auto bytes = private_state
                             ? cache::PrivateStateBytes(d, p->valid_rows)
                             : (end - first) * d.row_bytes;
      const auto file =
          cache->File(0, cache::ExecutionHistory::AllocateCheckpointId().value);
      all_pieces.push_back({d.id, private_state, first, end, bytes,
                            private_state ? std::size_t{1} : d.row_bytes, file,
                            private_file});
      if (direct)
        return cache::DiskPayload{file, bytes, 0};
      const auto chunk =
          private_file || chunk_rows.empty()
              ? std::shared_ptr<cache::BorrowedRows>{}
              : chunk_rows[(first - inherited) / d.rows_per_chunk];
      if (retains && !private_file) {
        auto retained = cache->resources->adapter->RetainRows(slot.Execution(),
                                                              d.id, first, end);
        if (retained.owner && retained.bytes >= bytes) {
          durable->device_rows = true;
          metrics.device_payload_bytes += bytes;
          auto owner = std::move(retained.owner);
          // Retained rows stay with their slot (as HeldElsewhere's).
          restorable = false;
          durable->sources.emplace_back(
              false, file, bytes, d.row_bytes, owner,
              [owner, copy = cache->resources->copy_observed_rows](
                  std::uint64_t offset, std::span<std::byte> destination,
                  cache::Stream& stream) {
                return copy(
                    {static_cast<const std::byte*>(owner.get()) + offset,
                     destination.size()},
                    destination, stream);
              });
          return cache::DiskPayload{file, bytes, 0};
        }
      }
      if (rows && !private_file) {
        durable->sources.emplace_back(false, file, bytes, d.row_bytes, rows,
                                      (first - inherited) * d.row_bytes,
                                      cache->resources->copy_observed_rows);
        durable->restore_pieces.push_back({d.id,
                                           false,
                                           first,
                                           end,
                                           bytes,
                                           nullptr,
                                           {},
                                           rows,
                                           (first - inherited) * d.row_bytes});
      } else if (chunk) {
        durable->sources.emplace_back(false, file, bytes, d.row_bytes, chunk, 0,
                                      cache->resources->copy_observed_rows);
        durable->restore_pieces.push_back(
            {d.id, false, first, end, bytes, nullptr, {}, chunk, 0});
      } else {
        const cache::PayloadRequest request{
            d.id,
            private_state  ? cache::ResourceCategory::kPrivateState
            : private_file ? cache::ResourceCategory::kPrivateTail
                           : cache::ResourceCategory::kBackingAssigned,
            first, end, bytes};
        copies.push_back({request, file, private_file});
      }
      return cache::DiskPayload{file, bytes, 0};
    };
    if (d.kind == cache::ComponentKind::kPrivateState)
      component.private_state = capture(0, 0, true);
    else {
      for (cache::Rows first = inherited; first < completed;
           first += d.rows_per_chunk)
        component.chunks.push_back(
            capture(first, first + d.rows_per_chunk, false));
      if (completed != p->valid_rows)
        component.tail = capture(completed, p->valid_rows, true);
    }
    manifest.components.push_back(std::move(component));
  }
  // Private states, tails, and rows the slot can neither retain nor lend are
  // copied now into host arenas (the snapshot pool), which the writer reads
  // and returns. A capture that may keep its slot does so instead when the
  // arenas have no room; any other capture is refused.
  if (!direct && !copies.empty()) {
    std::vector<SlotPiece> staged;
    staged.reserve(copies.size());
    std::size_t staged_bytes = 0;
    for (const auto& copy : copies) {
      const auto& r = copy.request;
      const bool private_state =
          r.category == cache::ResourceCategory::kPrivateState;
      staged.push_back({r.component, private_state, r.first, r.end, r.bytes,
                        private_state
                            ? std::size_t{1}
                            : std::ranges::find(descriptors, r.component,
                                                &cache::ComponentDescriptor::id)
                                  ->row_bytes,
                        copy.file, copy.private_file});
      staged_bytes += r.bytes;
    }
    SnapshotStats stats;
    // Before a reset, rows older queued jobs observe from this slot get host
    // copies too (shared with these pieces where they hold the same rows).
    const auto reason = HostCopy(staged, durable.get(), stats, before_reset);
    if (reason.empty()) {
      metrics.captured_bytes += staged_bytes;
      metrics.copied_payload_bytes += staged_bytes;
    } else {
      Logger::Info("cache",
                   "schema=component-cache-v1 event=capture_staging_refused "
                   "reason=" +
                       reason +
                       " tokens=" + std::to_string(capture_tokens.size()) +
                       " bytes=" + std::to_string(staged_bytes) +
                       " held_write=" + (hold_slot ? "true" : "false"));
      // A failed device copy fails the capture; only a lack of arena room
      // falls back to keeping the slot for the writer.
      if (reason == "copy_failed")
        throw std::runtime_error("capture staging copy failed");
      if (!hold_slot)
        throw cache::ResourceExhausted();
      direct = true;
    }
  }
  if (direct && snapshot_slot) {
    // Lent views, retained rows and staged copies taken above are released.
    copies.clear();
    durable->sources.clear();
    durable->restore_pieces.clear();
    durable->device_rows = false;
    const auto started = Clock::now();
    std::size_t bytes = 0;
    for (const auto& piece : all_pieces)
      bytes += piece.bytes;
    SnapshotStats stats;
    const auto reason = SnapshotSlot(all_pieces, *durable, stats);
    const auto fields =
        " slot=" + std::to_string(slot.Location().slot.value) +
        " tokens=" + std::to_string(capture_tokens.size()) +
        " bytes=" + std::to_string(bytes) + " ms=" +
        std::to_string(
            std::chrono::duration<double, std::milli>(Clock::now() - started)
                .count());
    if (reason.empty()) {
      Logger::Info(
          "cache",
          "event=slot_snapshot" + fields +
              " queue_ms=" + std::to_string(stats.queue_ms) +
              " plan_ms=" + std::to_string(stats.plan_ms) +
              " alloc_ms=" + std::to_string(stats.alloc_ms) +
              " copy_ms=" + std::to_string(stats.copy_ms) +
              " attach_ms=" + std::to_string(stats.attach_ms) +
              " sources_ms=" + std::to_string(stats.sources_ms) +
              " pieces=" + std::to_string(stats.pieces) +
              " arenas=" + std::to_string(stats.arenas) +
              " reused_bytes=" + std::to_string(stats.reused_bytes) +
              " allocated_bytes=" + std::to_string(stats.allocated_bytes) +
              " observed_rows=" + std::to_string(stats.observed) +
              " shared_bytes=" + std::to_string(stats.shared_bytes) +
              " extra_bytes=" + std::to_string(stats.extra_bytes));
      durable->host_snapshot = true;
      // Every piece is a host copy now.
      durable->restore_positions = positions;
      durable->restorable = !inherits;
      ++metrics.captures;
      metrics.captured_checkpoint_ids.push_back(
          durable->manifest.checkpoint.value);
      auto snapshot = std::make_unique<ComponentSnapshot>();
      snapshot->bytes = cache->CaptureCopyBytes(*entry->history, positions);
      snapshot->durable = std::move(durable);
      return snapshot;
    }
    Logger::Info("cache", "event=slot_snapshot_fallback reason=" + reason +
                              fields + " held_write=true");
  }
  if (direct) {
    // The queue worker reads every piece from the slot through the bounded
    // disk staging; the sources keep it leased until the job is dropped. Lent
    // views, retained rows and staged copies taken above are released.
    copies.clear();
    durable->sources.clear();
    durable->restore_pieces.clear();
    durable->device_rows = false;
    if (before_reset) {
      // The slot is reset once this write has read it. Rows older jobs
      // still read from it (a prompt-end capture) get host copies first; if
      // they cannot, this write waits its turn so those jobs read them
      // before the hold returns the slot.
      SnapshotStats stats;
      const auto reason = HostCopy({}, nullptr, stats);
      if (!reason.empty())
        durable->jump = false;
      if (!reason.empty() || stats.observed)
        Logger::Info(
            "cache",
            "event=held_write_observed_rows slot=" +
                std::to_string(slot.Location().slot.value) +
                " tokens=" + std::to_string(capture_tokens.size()) +
                (reason.empty()
                     ? " observed_rows=" + std::to_string(stats.observed) +
                           " extra_bytes=" + std::to_string(stats.extra_bytes)
                     : " in_order=true reason=" + reason));
    }
    auto* adapter = cache->resources->adapter.get();
    auto hold = std::make_shared<ComponentTextCache::Impl::SlotHold>(
        cache, entry, std::move(slot));
    held = true;
    durable->holds_slot = true;
    for (const auto& piece : all_pieces) {
      durable->sources.emplace_back(
          piece.private_file, piece.file, piece.bytes, piece.alignment, hold,
          [adapter, hold, piece](std::uint64_t offset,
                                 std::span<std::byte> destination,
                                 cache::Stream& stream) {
            auto& execution = hold->slot.Execution();
            if (piece.private_state)
              return adapter->CapturePrivatePiece(execution, piece.component,
                                                  offset, destination, stream);
            const auto row = piece.bytes / (piece.end - piece.first);
            const auto first = piece.first + offset / row;
            return adapter->CopyRowsOut(execution, piece.component, first,
                                        first + destination.size() / row,
                                        destination, stream);
          });
    }
    ++metrics.captures;
    metrics.captured_checkpoint_ids.push_back(
        durable->manifest.checkpoint.value);
    auto snapshot = std::make_unique<ComponentSnapshot>();
    snapshot->bytes = cache->CaptureCopyBytes(*entry->history, positions);
    snapshot->durable = std::move(durable);
    return snapshot;
  }
  durable->restore_positions = positions;
  durable->restorable = restorable && !inherits;
  // The complete prompt is captured after its first token.
  durable->decodes = CompletePrompt();
  ++metrics.captures;
  metrics.captured_checkpoint_ids.push_back(durable->manifest.checkpoint.value);
  auto snapshot = std::make_unique<ComponentSnapshot>();
  snapshot->bytes = cache->CaptureCopyBytes(*entry->history, positions);
  snapshot->durable = std::move(durable);
  return snapshot;
}

std::unique_ptr<TextRunnerSnapshot>
ComponentTextCache::Lease::Impl::CaptureRewind(bool as_held, bool on_disk,
                                               bool off_step) {
  const auto started = Clock::now();
  const auto n = capture_tokens.size();
  auto& adapter = *cache->resources->adapter;
  const auto positions = adapter.Positions(slot.Execution());
  const auto descriptors = adapter.Components();
  const std::string event = as_held ? "held" : "rewind";
  const auto refused = [&](std::string_view why, std::size_t bytes) {
    Logger::Info("cache", "schema=component-cache-v1 event=" + event +
                              "_refused reason=" + std::string(why) +
                              " tokens=" + std::to_string(n) +
                              " host_bytes=" + std::to_string(bytes));
    return std::unique_ptr<TextRunnerSnapshot>{};
  };
  // Retained rows of an earlier point of this execution are the same device
  // rows: share them instead of retaining each chunk again.
  std::vector<std::shared_ptr<RewindPoint>> previous;
  {
    const std::lock_guard lock(cache->mutex);
    previous = {rewind_point ? rewind_point : entry->rewind, held_point,
                entry->prompt_end, entry->previous};
  }
  std::map<std::pair<std::uint32_t, cache::Rows>, const RewindPoint::Piece*>
      shared;
  for (const auto& earlier : previous)
    if (earlier && earlier->tokens.size() <= n &&
        std::equal(earlier->tokens.begin(), earlier->tokens.end(),
                   capture_tokens.begin()))
      for (const auto& piece : earlier->pieces)
        if (piece.device)
          shared.emplace(std::pair(piece.component.value, piece.first), &piece);
  auto point = std::make_shared<RewindPoint>();
  point->tokens = capture_tokens;
  point->input = At(input, n);
  point->inputs = input.Through(n);
  point->positions = positions;
  point->lineage = entry->history->Lineage();
  point->persist = persist;
  point->decodes = as_held;
  // Host pieces, and the point's piece each fills.
  std::vector<SlotPiece> staged;
  std::vector<std::size_t> staged_at;
  std::size_t reused = 0;
  const auto host = [&](SlotPiece piece) {
    staged_at.push_back(point->pieces.size());
    point->pieces.push_back({piece.component,
                             piece.private_state,
                             piece.first,
                             piece.end,
                             {},
                             {},
                             false});
    point->host_bytes += piece.bytes;
    staged.push_back(piece);
  };
  // A disk prompt end reads what the ordinary capture would only where the
  // device retains rows: without retention (no KV pool) it would copy every
  // row to host memory, so that adapter keeps the ordinary capture. Rows of
  // the components it does not retain, such as token IDs, are small.
  if (on_disk && cache->device_components.empty())
    return {};
  // Without a disk, a rewind point copies its completed rows only when its
  // request commits (CompleteRewindRows), off the first token's path: until
  // then the slot only appends after them, and nothing reads the point but
  // this request. Its private states and tails are copied now.
  const bool defer_rows = !as_held && !on_disk && !cache->queue;
  std::vector<std::pair<std::size_t, SlotPiece>> deferred;
  // Counted in host_bytes once copied.
  std::size_t deferred_bytes = 0;
  for (const auto& d : descriptors) {
    const auto p =
        std::ranges::find(positions, d.id, &cache::ComponentPosition::id);
    if (p == positions.end())
      throw std::logic_error("incomplete rewind capture positions");
    if (d.kind == cache::ComponentKind::kPrivateState) {
      host({d.id,
            true,
            0,
            0,
            cache::PrivateStateBytes(d, p->valid_rows),
            1,
            {},
            true});
      continue;
    }
    const auto completed = p->valid_rows / d.rows_per_chunk * d.rows_per_chunk;
    const bool retains = std::ranges::find(cache->device_components, d.id) !=
                         cache->device_components.end();
    for (cache::Rows first = 0; first < completed; first += d.rows_per_chunk) {
      const auto end = first + d.rows_per_chunk;
      const auto bytes = (end - first) * d.row_bytes;
      if (const auto it = shared.find(std::pair(d.id.value, first));
          it != shared.end() && it->second->end == end) {
        point->pieces.push_back(*it->second);
        point->device_bytes += bytes;
        ++reused;
        continue;
      }
      if (retains) {
        auto retained = adapter.RetainRows(slot.Execution(), d.id, first, end);
        if (retained.owner && retained.bytes >= bytes) {
          const auto* data =
              static_cast<const std::byte*>(retained.owner.get());
          point->pieces.push_back(
              {d.id, false, first, end, std::move(retained.owner),
               std::span<const std::byte>(data, bytes), true});
          point->device_bytes += bytes;
          continue;
        }
      }
      if (defer_rows) {
        deferred.emplace_back(
            point->pieces.size(),
            SlotPiece{d.id, false, first, end, bytes, d.row_bytes, {}, false});
        point->pieces.push_back({d.id, false, first, end, {}, {}, false});
        deferred_bytes += bytes;
        continue;
      }
      host({d.id, false, first, end, bytes, d.row_bytes, {}, false});
    }
    if (completed != p->valid_rows)
      host({d.id,
            false,
            completed,
            p->valid_rows,
            (p->valid_rows - completed) * d.row_bytes,
            d.row_bytes,
            {},
            true});
  }
  // Rewind points of all slots, and their queued disk writes, together
  // occupy at most a quarter of the snapshot arenas, which reassignment
  // snapshots and capture staging share. Held prompt ends have their own
  // room (held_capture_bytes), a quarter of it at most per point, so a
  // deep prompt whose rows the device cannot retain is not copied whole.
  // A held prompt end on the disk is the capture it replaces, held while
  // queued (and after an unpublished write ends): it takes rewind arenas.
  const bool in_memory = as_held && !on_disk;
  const auto budget =
      in_memory ? cache->HeldBudget() : cache->RewindArenaBudget();
  auto& charged_bytes =
      in_memory ? cache->held_arena_bytes : cache->rewind_arena_bytes;
  if (point->host_bytes + deferred_bytes > (in_memory ? budget / 4 : budget))
    return refused("host_cap", point->host_bytes + deferred_bytes);
  point->metadata =
      cache->ledger
          .Reserve(cache::ResourceCategory::kMetadata,
                   sizeof(RewindPoint) + n * sizeof(cache::Token) +
                       point->input.size() +
                       positions.size() * sizeof(cache::ComponentPosition) +
                       point->pieces.size() * sizeof(RewindPoint::Piece))
          .Convert();
  // This point supersedes the slot's older one (and an earlier one of this
  // request), whose device rows it already shares. Their arenas are credited
  // to its reservation, taken before any arena (reassignment snapshots share
  // the pool), but they stay until it is admitted and copied: a refused
  // replacement keeps the older point usable.
  // A held prompt end supersedes the slot's (one per slot) and an earlier
  // one of this request.
  std::size_t credit = 0;
  {
    const std::lock_guard lock(cache->mutex);
    if (as_held) {
      if (held_point)
        credit += held_point->ReleasableArenaBytes();
      if (entry->prompt_end && entry->prompt_end != held_point)
        credit += entry->prompt_end->ReleasableArenaBytes();
    } else {
      if (rewind_point)
        credit += rewind_point->ReleasableArenaBytes();
      if (entry->rewind && entry->rewind != rewind_point &&
          ComponentTextCache::Impl::Prefixes(entry->rewind->tokens,
                                             capture_tokens))
        credit += entry->rewind->ReleasableArenaBytes();
    }
  }
  shared.clear();
  previous.clear();
  // The reservation is held from the exchange on: any later failure or
  // exception returns it, success hands it to the arenas' holder.
  auto arenas = std::make_shared<RewindArenas>();
  // Deferred rows are admitted now with the rest, as when the point was
  // copied whole: the point is charged the arenas one copy of all its host
  // pieces would take (packed as HostCopy packs them), and the part beyond
  // the staged pieces' is reserved for the rows (CompleteRewindRows).
  const auto whole = deferred.empty() ? std::size_t{0} : [&] {
    auto all = staged;
    all.reserve(all.size() + deferred.size());
    for (const auto& [index, piece] : deferred)
      all.push_back(piece);
    return PackedArenaBytes(all);
  }();
  std::size_t reserved = 0;
  const auto admit = [&](std::size_t staged_need) {
    const auto reserve = whole > staged_need ? whole - staged_need : 0;
    const auto need = staged_need + reserve;
    for (;;) {
      auto charged = charged_bytes.load();
      bool fits = true;
      do {
        if (charged + need > budget + std::min(credit, charged)) {
          fits = false;
          break;
        }
      } while (!charged_bytes.compare_exchange_weak(charged, charged + need));
      if (fits) {
        arenas->charge.charged = &charged_bytes;
        arenas->charge.bytes = need;
        reserved = reserve;
        return true;
      }
      // Without room, the least recently used idle slot's held prompt end
      // charged to the same room goes (only one whose arenas its drop
      // returns: a queued disk write may still read the others). In the
      // rewind room those are held prompt ends whose disk write ended
      // unpublished (Completed).
      std::shared_ptr<RewindPoint> victim;
      std::size_t victim_slot = 0;
      {
        const std::lock_guard lock(cache->mutex);
        // A slot's kept previous point (KeepSuperseded) shares the room
        // and goes first.
        ComponentTextCache::Impl::Entry* oldest = nullptr;
        std::shared_ptr<RewindPoint> ComponentTextCache::Impl::Entry::* field =
            nullptr;
        for (std::size_t i = 0; i < cache->entries.size(); ++i) {
          auto& e = *cache->entries[i];
          if (&e == entry || e.busy || (oldest && e.used >= oldest->used))
            continue;
          for (const auto candidate :
               {&ComponentTextCache::Impl::Entry::previous,
                &ComponentTextCache::Impl::Entry::prompt_end})
            if (const auto& point = e.*candidate;
                point && point->ReleasableArenaBytes() &&
                point->ChargedTo(charged_bytes)) {
              oldest = &e;
              field = candidate;
              victim_slot = i + 1;
              break;
            }
        }
        if (!oldest)
          return false;
        victim = std::exchange(oldest->*field, {});
      }
      Logger::Info("cache",
                   "schema=component-cache-v1 event=held_evicted slot=" +
                       std::to_string(victim_slot) +
                       " tokens=" + std::to_string(victim->tokens.size()) +
                       " host_bytes=" + std::to_string(victim->host_bytes) +
                       " for_tokens=" + std::to_string(n));
      victim.reset();
    }
  };
  SnapshotStats stats;
  std::vector<std::shared_ptr<const void>> hosted;
  // HostCopy admits nothing without staged pieces: deferred rows are still
  // reserved here.
  if (staged.empty() && !deferred.empty() && !admit(0))
    return refused("arena_budget", point->host_bytes);
  if (const auto reason =
          HostCopy(staged, nullptr, stats, false, &hosted, admit);
      !reason.empty())
    return refused(reason, point->host_bytes);
  point->arena_bytes = arenas->charge.bytes;
  point->arenas = arenas;
  point->host_pieces = staged.size();
  for (std::size_t i = 0; i < staged.size(); ++i) {
    auto& piece = point->pieces[staged_at[i]];
    const auto* data = static_cast<const std::byte*>(hosted[i].get());
    piece.bytes = {data, staged[i].bytes};
    piece.owner = std::shared_ptr<const void>(arenas, data);
  }
  arenas->arenas = std::move(hosted);
  std::size_t queued = 0;
  if (as_held) {
    if (on_disk) {
      queued =
          cache->PersistRewind(*entry, point, off_step, "prompt_end", true,
                               off_step ? cache::CheckpointPurpose::kPromptEnd
                                        : cache::CheckpointPurpose::kPrompt,
                               false);
      if (!queued)
        return refused("not_queued", point->host_bytes);
      // Counted as the prompt-end capture it replaces.
      ++metrics.captures;
      metrics.device_payload_bytes += point->device_bytes;
      const std::lock_guard lock(cache->mutex);
      metrics.captured_checkpoint_ids.push_back(point->pending_checkpoint);
    }
    // Admitted: the superseded point (and its arenas) goes now.
    std::shared_ptr<RewindPoint> superseded;
    {
      const std::lock_guard lock(cache->mutex);
      superseded = std::exchange(entry->prompt_end, {});
    }
    held_point = point;
  } else {
    // Admitted: the superseded points (and their arenas) go now.
    {
      std::shared_ptr<RewindPoint> superseded;
      {
        const std::lock_guard lock(cache->mutex);
        if (entry->rewind && ComponentTextCache::Impl::Prefixes(
                                 entry->rewind->tokens, capture_tokens))
          superseded = std::exchange(entry->rewind, {});
      }
      rewind_point = point;
      deferred_rows = std::move(deferred);
      deferred_reserved = reserved;
      // Its arenas, with the reservation, until the rows are copied (with no
      // staged piece nothing else holds them).
      deferred_arenas = deferred_rows.empty() ? nullptr : arenas;
      // Released after `superseded`, outside the lock.
      std::string kept;
      const auto replaced = cache->KeepSuperseded(*entry, superseded, kept);
      if (!kept.empty())
        Logger::Info("cache", kept);
    }
    // Also on the disk when its step allows, from the same pieces.
    queued = persist && cache->queue
                 ? cache->PersistRewind(*entry, point, false, "prompt")
                 : 0;
  }
  metrics.captured_bytes += point->host_bytes;
  metrics.copied_payload_bytes += point->host_bytes;
  metrics.disk_queued_bytes += queued;
  Logger::Info(
      "cache",
      "schema=component-cache-v1 event=" + event +
          "_captured slot=" + std::to_string(slot.Location().slot.value) +
          " tokens=" + std::to_string(n) +
          " host_bytes=" + std::to_string(point->host_bytes) +
          " device_bytes=" + std::to_string(point->device_bytes) +
          " pieces=" + std::to_string(point->pieces.size()) +
          " shared_pieces=" + std::to_string(reused) + " deferred_pieces=" +
          std::to_string(as_held ? 0 : deferred_rows.size()) +
          " alloc_ms=" + std::to_string(stats.alloc_ms) +
          " allocated_bytes=" + std::to_string(stats.allocated_bytes) +
          " copy_ms=" + std::to_string(stats.copy_ms) + " ms=" +
          std::to_string(
              std::chrono::duration<double, std::milli>(Clock::now() - started)
                  .count()) +
          " disk_queued_bytes=" + std::to_string(queued));
  auto snapshot = std::make_unique<ComponentSnapshot>();
  snapshot->bytes = cache->CaptureCopyBytes(*entry->history, positions);
  return snapshot;
}

void ComponentTextCache::Lease::Impl::CompleteRewindRows() noexcept {
  if (deferred_rows.empty())
    return;
  auto pending = std::move(deferred_rows);
  deferred_rows.clear();
  // Already in the point's charge (CaptureRewind admitted the rows).
  const auto reserved = std::exchange(deferred_reserved, 0);
  // Released at the end: the copied pieces then own the arenas.
  const auto held_arenas = std::exchange(deferred_arenas, {});
  if (!rewind_point)
    return;
  const auto started = Clock::now();
  auto& point = *rewind_point;
  std::string reason;
  SnapshotStats stats;
  std::size_t bytes = 0;
  // Rewind-arena bytes admitted for these rows and not yet handed to the
  // point's arenas: refunded on any failure.
  std::size_t taken = 0;
  try {
    // The point's arenas (none when its boundary staged nothing: they are
    // made here, charged to the rewind arenas like the others).
    auto arenas = point.arenas.lock();
    if (!arenas)
      arenas = held_arenas;
    if (!arenas) {
      arenas = std::make_shared<RewindArenas>();
      point.arenas = arenas;
      point.arena_bytes = 0;
      point.host_pieces = 0;
    }
    if (!arenas->charge.charged)
      arenas->charge.charged = &cache->rewind_arena_bytes;
    if (arenas->charge.charged != &cache->rewind_arena_bytes)
      reason = "arenas";
    std::vector<SlotPiece> pieces;
    pieces.reserve(pending.size());
    for (const auto& [index, piece] : pending) {
      pieces.push_back(piece);
      bytes += piece.bytes;
    }
    // The reservation covers them, or nearly: HostCopy may pack the
    // pieces in another order, which a standard arena more absorbs (taken
    // whatever the budget, as the boundary's single copy would have). The
    // unused part of the reservation is returned.
    std::size_t refund = 0;
    const auto arena = cache->resources->reassignment_snapshot_arena_bytes;
    const auto admit = [&](std::size_t need) {
      if (need <= reserved) {
        refund = reserved - need;
        return true;
      }
      const auto extra = need - reserved;
      if (reserved && extra <= arena) {
        cache->rewind_arena_bytes.fetch_add(extra);
        taken = extra;
        return true;
      }
      const auto budget = cache->RewindArenaBudget();
      auto charged = cache->rewind_arena_bytes.load();
      do {
        if (charged + extra > budget)
          return false;
      } while (!cache->rewind_arena_bytes.compare_exchange_weak(
          charged, charged + extra));
      taken = extra;
      return true;
    };
    std::vector<std::shared_ptr<const void>> hosted;
    if (reason.empty())
      reason = HostCopy(pieces, nullptr, stats, false, &hosted, admit);
    if (reason.empty()) {
      // Handed to the point's holder first, which returns it with its
      // arenas whatever follows.
      arenas->charge.bytes += std::exchange(taken, 0);
      if (refund) {
        arenas->charge.bytes -= refund;
        cache->rewind_arena_bytes.fetch_sub(refund);
      }
      point.arena_bytes = arenas->charge.bytes;
      arenas->arenas.reserve(arenas->arenas.size() + hosted.size());
      for (std::size_t i = 0; i < pending.size(); ++i) {
        auto& piece = point.pieces[pending[i].first];
        const auto* data = static_cast<const std::byte*>(hosted[i].get());
        piece.bytes = {data, pending[i].second.bytes};
        piece.owner = std::shared_ptr<const void>(arenas, data);
        arenas->arenas.push_back(std::move(hosted[i]));
      }
      point.host_pieces += pending.size();
      point.host_bytes += bytes;
      metrics.captured_bytes += bytes;
      metrics.copied_payload_bytes += bytes;
    }
  } catch (const std::exception& error) {
    reason = error.what();
  } catch (...) {
    reason = "unknown";
  }
  if (taken)
    cache->rewind_arena_bytes.fetch_sub(taken);
  try {
    const auto fields =
        " tokens=" + std::to_string(point.tokens.size()) +
        " bytes=" + std::to_string(bytes) +
        " alloc_ms=" + std::to_string(stats.alloc_ms) +
        " allocated_bytes=" + std::to_string(stats.allocated_bytes) +
        " copy_ms=" + std::to_string(stats.copy_ms) + " ms=" +
        std::to_string(
            std::chrono::duration<double, std::milli>(Clock::now() - started)
                .count());
    Logger::Info(
        "cache",
        reason.empty()
            ? "schema=component-cache-v1 event=rewind_rows_copied" + fields
            : "schema=component-cache-v1 event=rewind_refused "
              "reason=" +
                  reason + fields);
  } catch (...) {
  }
  // An incomplete point serves nothing.
  if (!reason.empty())
    rewind_point.reset();
  // The kept points now hold arenas the pool had free: pin the next
  // boundary capture's (its private states and tails) now, after the
  // request's tokens, so that capture does not allocate before its first
  // token.
  cache->PoolShortCaptureArenas("snapshot_arenas_refilled");
}
void ComponentTextCache::Lease::Impl::Rewind(const RewindPoint& point) {
  auto& resources = *cache->resources;
  auto& adapter = *resources.adapter;
  auto& execution = slot.Execution();
  adapter.BeginRestore(execution, point.positions);
  {
    TransferBatch transfers(
        std::clamp<std::size_t>(resources.transfer_batch_size, 1, 16));
    for (const auto& piece : point.pieces)
      transfers.Add([&] { return resources.stream(); },
                    [&](cache::Stream& stream) {
                      return piece.private_state
                                 ? adapter.LoadPrivate(execution,
                                                       piece.component,
                                                       piece.bytes, stream)
                                 : adapter.CopyRowsIn(
                                       execution, piece.component, piece.first,
                                       piece.end, piece.bytes, stream);
                    });
    transfers.Finish();
  }
  if (!adapter.Validate(execution, point.positions))
    throw std::runtime_error("rewind validation failed");
}

std::string ComponentTextCache::Lease::Impl::SnapshotSlot(
    std::span<const SlotPiece> pieces, DurableCapture& durable,
    SnapshotStats& stats) {
  if (pieces.empty())
    return "empty";
  const auto started = Clock::now();
  const bool queued = !cache->snapshot_pool || cache->CanQueue(durable);
  stats.queue_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - started).count();
  if (!queued)
    return "queue_full";
  // Its job is kept under pressure (a host snapshot).
  return HostCopy(pieces, &durable, stats, true, nullptr, {}, true);
}
std::string ComponentTextCache::Lease::Impl::HostCopy(
    std::span<const SlotPiece> pieces, DurableCapture* durable,
    SnapshotStats& stats, bool with_observed,
    std::vector<std::shared_ptr<const void>>* hosted,
    const std::function<bool(std::size_t)>& admit, bool keep) {
  auto& resources = *cache->resources;
  // Pack the pieces in the order the writer reads them (shared files before
  // private, by file ID), so each arena returns as early as it can. Each
  // piece starts on a page, keeping device reads on the fast path; a piece
  // larger than an arena takes one of its own.
  constexpr std::size_t kPage = 4096;
  const auto page = [](std::size_t bytes) {
    return (bytes + kPage - 1) / kPage * kPage;
  };
  const auto arena_bytes = page(
      std::max<std::size_t>(resources.reassignment_snapshot_arena_bytes, 1));
  // Rows of this slot that disk jobs still queued or writing observe (a
  // prompt-end capture): the reset would retire them unread, so they get host
  // copies too. Rows the frontier snapshot copies are shared from it; only
  // the others (below its first row, from an older ancestor) are read again,
  // chunk by chunk, as extra pieces after the frontier's.
  const auto plan_started = Clock::now();
  const auto observed =
      with_observed ? slot.ObservedRows() : decltype(slot.ObservedRows()){};
  if (pieces.empty() && observed.empty())
    return {};
  if (!cache->snapshot_pool)
    return resources.reassignment_snapshot_bytes ? "no_host_allocator"
                                                 : "disabled";
  const auto descriptors = resources.adapter->Components();
  // The frontier's row pieces by component and first row, for lookups.
  std::vector<std::size_t> by_row;
  by_row.reserve(pieces.size());
  for (std::size_t i = 0; i < pieces.size(); ++i)
    if (!pieces[i].private_state)
      by_row.push_back(i);
  const auto key = [&](std::size_t i) {
    return std::pair(pieces[i].component.value, pieces[i].first);
  };
  std::ranges::sort(by_row, {}, key);
  // The first piece of `component` ending after `row`, or none.
  const auto next_piece = [&](cache::ComponentId component,
                              cache::Rows row) -> const SlotPiece* {
    auto it = std::ranges::upper_bound(by_row, std::pair(component.value, row),
                                       {}, key);
    if (it != by_row.begin() && pieces[*std::prev(it)].component == component &&
        pieces[*std::prev(it)].end > row)
      --it;
    return it != by_row.end() && pieces[*it].component == component
               ? &pieces[*it]
               : nullptr;
  };
  struct Alias {
    std::size_t rows, offset, piece, piece_offset, bytes;
  };
  std::vector<Alias> aliases;
  std::vector<SlotPiece> extras;
  std::vector<std::pair<std::size_t, std::size_t>> extra_targets;
  for (std::size_t r = 0; r < observed.size(); ++r) {
    const auto& rows = *observed[r];
    const auto d = std::ranges::find(descriptors, rows.Component(),
                                     &cache::ComponentDescriptor::id);
    if (d == descriptors.end() ||
        d->kind != cache::ComponentKind::kAppendRows || !d->row_bytes ||
        !d->rows_per_chunk)
      return "observed_rows";
    for (auto row = rows.First(); row < rows.End();) {
      const auto* next = next_piece(rows.Component(), row);
      if (next && next->first <= row) {
        const auto end = std::min(rows.End(), next->end);
        aliases.push_back({r, (row - rows.First()) * d->row_bytes,
                           static_cast<std::size_t>(next - pieces.data()),
                           (row - next->first) * d->row_bytes,
                           (end - row) * d->row_bytes});
        row = end;
        continue;
      }
      auto end = next ? std::min(rows.End(), next->first) : rows.End();
      // Chunk-sized device reads, at chunk boundaries.
      end = std::min(end, (row / d->rows_per_chunk + 1) * d->rows_per_chunk);
      extras.push_back({rows.Component(),
                        false,
                        row,
                        end,
                        (end - row) * d->row_bytes,
                        d->row_bytes,
                        {},
                        false});
      extra_targets.push_back({r, (row - rows.First()) * d->row_bytes});
      row = end;
    }
  }
  // The frontier's pieces, then the extras, each on its own page.
  std::vector<std::size_t> order(pieces.size());
  std::iota(order.begin(), order.end(), 0);
  // Stable: pieces with equal keys (a rewind point's chunks) keep their
  // order, as PackedArenaBytes assumes.
  std::ranges::stable_sort(order, [&](auto a, auto b) {
    return std::tie(pieces[a].private_file, pieces[a].file) <
           std::tie(pieces[b].private_file, pieces[b].file);
  });
  for (std::size_t i = 0; i < extras.size(); ++i)
    order.push_back(pieces.size() + i);
  const auto item = [&](std::size_t i) -> const SlotPiece& {
    return i < pieces.size() ? pieces[i] : extras[i - pieces.size()];
  };
  struct Placement {
    std::size_t arena, offset;
  };
  std::vector<Placement> placement(order.size());
  std::vector<std::size_t> sizes;
  // End of the pieces in the last standard arena; none open at first.
  std::optional<std::size_t> used;
  for (const auto i : order) {
    const auto bytes = item(i).bytes;
    if (bytes > arena_bytes) {
      sizes.push_back(page(bytes));
      placement[i] = {sizes.size() - 1, 0};
      used.reset();
      continue;
    }
    if (!used || page(*used) > arena_bytes - bytes) {
      sizes.push_back(arena_bytes);
      used = 0;
    }
    placement[i] = {sizes.size() - 1, page(*used)};
    used = page(*used) + bytes;
  }
  const auto started = Clock::now();
  stats.plan_ms =
      std::chrono::duration<double, std::milli>(started - plan_started).count();
  stats.pieces = order.size();
  // A caller's own budget, for the whole arenas, before any is taken.
  if (admit &&
      !admit(std::accumulate(sizes.begin(), sizes.end(), std::size_t{0})))
    return "arena_budget";
  const auto take = [&] {
    return cache->snapshot_pool->Take(sizes, [&](std::size_t bytes) {
      return bytes <= HostSnapshotCeilingBytes() &&
             (!resources.snapshot_room || resources.snapshot_room(bytes));
    });
  };
  auto taken = take();
  // Other holders' arenas fill the pool: a capture for the disk supersedes
  // an older queued write for theirs (DisplaceStagedCapture), when it frees
  // what it lacks. Not for one the empty pool would not fit.
  if (const auto need =
          std::accumulate(sizes.begin(), sizes.end(), std::size_t{0});
      durable && taken.refused == "cap" &&
      need <= cache->snapshot_pool->Limit()) {
    const auto free =
        cache->snapshot_pool->Limit() -
        std::min(cache->snapshot_pool->Limit(), cache->snapshot_pool->InUse());
    if (need > free &&
        cache->DisplaceStagedCapture(*durable, keep, need - free))
      taken = take();
  }
  stats.alloc_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - started).count();
  if (!taken.refused.empty()) {
    if (!taken.error.empty())
      Logger::Info(
          "cache",
          std::string("event=slot_snapshot_allocation_failed error=\"") +
              taken.error + "\"");
    return taken.refused;
  }
  stats.reused_bytes = taken.reused;
  stats.taken_bytes =
      std::accumulate(sizes.begin(), sizes.end(), std::size_t{0});
  stats.allocated_bytes = taken.allocated;
  stats.arenas = sizes.size();
  const auto at = [&](std::size_t i) {
    return taken.arenas[placement[i].arena]->Data() + placement[i].offset;
  };
  auto& adapter = *resources.adapter;
  const auto copy_started = Clock::now();
  try {
    // The scheduler runs no other model work meanwhile, so the device reads
    // run at full speed; batch them as the reassignment copy does.
    // An interrupted decode can invalidate the execution state without
    // overwriting its observed prefix rows. Read those through their pinned
    // views, like the disk writer, rather than the adapter's state capture.
    // Pins outlive transfers even when a submission or completion throws.
    std::vector<cache::RowPin> pins;
    pins.reserve(extras.size());
    TransferBatch transfers(
        std::clamp<std::size_t>(std::max(resources.transfer_batch_size,
                                         resources.reassignment_batch_size),
                                1, 16));
    for (std::size_t i = 0; i < order.size(); ++i) {
      const auto& piece = item(i);
      const std::span<std::byte> destination(at(i), piece.bytes);
      if (i >= pieces.size()) {
        const auto [rows, offset] = extra_targets[i - pieces.size()];
        auto pin = observed[rows]->PinOrCopyHosted(offset, destination);
        if (!pin)
          continue;
        const auto source = pin->Bytes().subspan(offset, piece.bytes);
        pins.push_back(std::move(*pin));
        transfers.Add([&] { return resources.stream(); },
                      [&](cache::Stream& stream) {
                        return resources.copy_observed_rows(source, destination,
                                                            stream);
                      });
        continue;
      }
      transfers.Add([&] { return resources.stream(); },
                    [&](cache::Stream& stream) {
                      return piece.private_state
                                 ? adapter.CapturePrivate(slot.Execution(),
                                                          piece.component,
                                                          destination, stream)
                                 : adapter.CopyRowsOut(slot.Execution(),
                                                       piece.component,
                                                       piece.first, piece.end,
                                                       destination, stream);
                    });
    }
    transfers.Finish();
    stats.copy_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - copy_started)
            .count();
    const auto owner = [&](std::size_t i) {
      return std::shared_ptr<const void>(taken.arenas[placement[i].arena],
                                         at(i));
    };
    // Attach each observed range's copies in one call: one lock of its rows,
    // never waiting for the writer's device reads (they hold no lock).
    const auto attach_started = Clock::now();
    std::vector<std::vector<cache::BorrowedRows::HostCopy>> copies(
        observed.size());
    for (const auto& alias : aliases) {
      copies[alias.rows].push_back(
          {alias.offset,
           std::span<const std::byte>(at(alias.piece) + alias.piece_offset,
                                      alias.bytes),
           owner(alias.piece)});
      stats.shared_bytes += alias.bytes;
    }
    for (std::size_t e = 0; e < extras.size(); ++e) {
      const auto i = pieces.size() + e;
      const auto [rows, offset] = extra_targets[e];
      copies[rows].push_back(
          {offset, std::span<const std::byte>(at(i), extras[e].bytes),
           owner(i)});
      stats.extra_bytes += extras[e].bytes;
    }
    for (std::size_t r = 0; r < observed.size(); ++r)
      observed[r]->Host(std::move(copies[r]));
    stats.observed = observed.size();
    const auto sources_started = Clock::now();
    stats.attach_ms = std::chrono::duration<double, std::milli>(
                          sources_started - attach_started)
                          .count();
    if (hosted) {
      hosted->clear();
      for (std::size_t i = 0; i < pieces.size(); ++i)
        hosted->push_back(owner(i));
    }
    for (std::size_t i = 0; durable && i < pieces.size(); ++i) {
      const auto& piece = pieces[i];
      const auto* data = at(i);
      durable->sources.emplace_back(
          piece.private_file, piece.file, piece.bytes, piece.alignment,
          std::shared_ptr<const void>(taken.arenas[placement[i].arena], data),
          std::span<const std::byte>(data, piece.bytes));
      durable->restore_pieces.push_back({piece.component,
                                         piece.private_state,
                                         piece.first,
                                         piece.end,
                                         piece.bytes,
                                         data,
                                         owner(i),
                                         {},
                                         0});
    }
    // Arenas observed rows share (aliases, extras) stay with those rows.
    if (durable && !pieces.empty() && aliases.empty() && extras.empty())
      durable->staged_arena_bytes =
          std::accumulate(sizes.begin(), sizes.end(), std::size_t{0});
    stats.sources_ms = std::chrono::duration<double, std::milli>(
                           Clock::now() - sources_started)
                           .count();
  } catch (const std::exception& error) {
    if (durable) {
      durable->sources.clear();
      durable->restore_pieces.clear();
    }
    Logger::Info("cache",
                 std::string("event=slot_snapshot_copy_failed error=\"") +
                     error.what() + "\"");
    return "copy_failed";
  }
  return {};
}

}  // namespace gufo::server
