#include <cstdlib>
#include <fstream>
#include <future>
#include <new>

#include "tests/cache/tiered_fixture.hpp"

namespace {
bool watch_allocations{};
std::size_t watched_allocations{};
}  // namespace
// Observe physical allocation before a rejected ledger admission.
void* operator new(std::size_t bytes) {
  if (watch_allocations)
    ++watched_allocations;
  if (void* pointer = std::malloc(bytes ? bytes : 1))
    return pointer;
  throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept {
  std::free(pointer);
}
void operator delete(void* pointer, std::size_t) noexcept {
  std::free(pointer);
}

using namespace gufo::cache;
using namespace gufo::cache::testing;
namespace fs = std::filesystem;
namespace {
void DeeperDiskAndRAMEviction() {
  TieredFixture f;
  f.Append(3, 0);
  auto short_checkpoint = f.Capture();
  (void)f.index.Insert(short_checkpoint, f.Resident());
  f.Append(37, 36);
  auto deep = f.Capture();
  const auto id = deep->Id();
  auto durable = f.Publish(*deep);
  const auto durable_entry =
      f.index.Insert(f.adapter.CompatibilityIdentity(), durable);
  {
    auto lookup = f.index.Lookup(f.Query());
    assert(lookup.selected->boundary == 40);
    assert(lookup.reason == SelectionReason::kDeepestDurableCheckpoint);
    assert(lookup.selected->disk_pin);
    assert(f.index.HasCheckpoint(f.Query(), 40));
    assert(!f.index.HasCheckpoint(f.Query(), 41));
    assert(f.disk.TryRetire(id, durable->Epoch()) == DiskRetireResult::kPinned);
  }
  f.index.Erase(durable_entry);
  const auto deep_entry = f.index.Insert(deep, f.Resident());
  {
    auto lookup = f.index.Lookup(f.Query());
    f.index.AttachDurable(lookup.selected->entry, durable);
  }
  std::weak_ptr<const Checkpoint> weak = deep;
  deep.reset();
  f.index.DropResident(deep_entry);
  assert(weak.expired());
  {
    auto lookup = f.index.Lookup(f.Query());
    assert(lookup.selected->boundary == 40 && !lookup.selected->checkpoint);
    assert(lookup.selected->durable == durable);
    assert(f.index.HasCheckpoint(f.Query(), 40));
  }
  auto destination = f.adapter.CreateSlot(f.guard);
  TransferTiming timing;
  assert(f.streams.Restore(id, f.digest, f.adapter, *destination, timing));
  assert(f.adapter.Positions(*destination) == f.adapter.Positions(*f.slot));
  assert(f.adapter.RecurrentHash(*destination) ==
         f.adapter.RecurrentHash(*f.slot));
  for (auto descriptor : f.adapter.Components()) {
    const auto position = f.adapter.Positions(*f.slot)[descriptor.id.value - 1];
    const auto bytes = descriptor.kind == ComponentKind::kPrivateState
                           ? descriptor.state_bytes
                           : descriptor.row_bytes * position.valid_rows;
    std::vector<std::byte> expected(bytes), actual(bytes);
    auto capture = [&](const Slot& slot, auto& buffer) {
      return descriptor.kind == ComponentKind::kPrivateState
                 ? f.adapter.CapturePrivate(slot, descriptor.id, buffer,
                                            f.stream)
                 : f.adapter.CopyRowsOut(slot, descriptor.id, 0,
                                         position.valid_rows, buffer, f.stream);
    };
    assert(capture(*f.slot, expected).Wait() == TransferResult::kSucceeded);
    assert(capture(*destination, actual).Wait() == TransferResult::kSucceeded);
    assert(actual == expected);
  }
  const std::array<Token, 2> next{88, 91};
  f.adapter.Append(*destination, next, next);
  f.adapter.Append(*f.slot, next, next);
  assert(f.adapter.RecurrentHash(*destination) ==
         f.adapter.RecurrentHash(*f.slot));
}
void CorruptionInvalidatesAllDependents() {
  TieredFixture f;
  f.Append(3, 0);
  auto short_checkpoint = f.Capture();
  (void)f.index.Insert(short_checkpoint, f.Resident());
  f.Append(37, 36);
  auto middle = f.Capture();
  auto first = f.Publish(*middle);
  (void)f.index.Insert(f.adapter.CompatibilityIdentity(), first);
  f.Append(8, 8);
  auto deep = f.Capture();
  auto second = f.Publish(*deep);
  const auto second_entry = f.index.Insert(deep, f.Resident());
  f.index.AttachDurable(second_entry, second);
  const auto chunk = first->Manifest().components[0].chunks[0];
  assert(chunk == second->Manifest().components[0].chunks[0]);
  const auto path = f.directory.path / "v2/chunks" / DiskFileName(chunk.file);
  {
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    file.put('\xff');
  }
  auto destination = f.adapter.CreateSlot(f.guard);
  TransferTiming timing;
  bool fallback{};
  assert(!f.streams.Restore(
      deep->Id(), f.digest, f.adapter, *destination, timing, {},
      [&] {
        fallback = true;
        for (auto position : f.adapter.Positions(*destination))
          assert(position.valid_rows == 0);
        auto lookup = f.index.Lookup(f.Query());
        assert(lookup.selected->checkpoint == short_checkpoint);
      },
      [&](bool private_file, DiskFileId file) {
        f.catalog.Invalidate(private_file, file);
      }));
  assert(fallback);
  assert(!first->Pin() && !second->Pin());
  assert(!f.disk.Open(middle->Id()) && !f.disk.Open(deep->Id()));
  assert(f.catalog.ReclaimInvalid() == 2);
  assert(!fs::exists(path));
  assert(f.catalog.Size() == 0);
}
void GlobalLRUAndSharedFiles() {
  TieredFixture f;
  f.Append(8, 4);
  auto first = f.Capture();
  auto a = f.Publish(*first);
  (void)f.index.Insert(f.adapter.CompatibilityIdentity(), a);
  f.Append(8, 8);
  auto second = f.Capture();
  auto b = f.Publish(*second);
  (void)f.index.Insert(f.adapter.CompatibilityIdentity(), b);
  const auto shared = a->Manifest().components[0].chunks[0];
  const auto path = f.directory.path / "v2/chunks" / DiskFileName(shared.file);
  assert(shared == b->Manifest().components[0].chunks[0]);
  auto pin = a->Pin();
  assert(f.catalog.EvictOne());  // Pinned oldest is skipped.
  assert(f.disk.Open(first->Id()) && !f.disk.Open(second->Id()));
  assert(fs::exists(path));
  pin = {};
  // A retired ID can be republished, but its former description cannot pin it.
  auto replacement = f.Publish(*second);
  (void)f.index.Insert(f.adapter.CompatibilityIdentity(), replacement);
  assert(replacement->Epoch() != b->Epoch() && !b->Pin());
  f.catalog.Touch(first->Id());
  assert(f.catalog.EvictOne());
  assert(f.disk.Open(first->Id()) && !f.disk.Open(second->Id()));
  assert(fs::exists(path));
  assert(f.catalog.EvictOne());
  assert(!fs::exists(path) && f.disk.Stats().managed_bytes == 0);
}
void MixedSourcesAndCompatibility() {
  TieredFixture f;
  f.Append(40, 36);
  auto checkpoint = f.Capture();
  auto description = f.Publish(*checkpoint);
  const auto entry = f.index.Insert(checkpoint, f.Resident());
  f.index.AttachDurable(entry, description);
  f.index.SetAvailability(
      entry, {{{1}, true, false}, {{2}, false, true}, {{3}, true, false}});
  {
    auto lookup = f.index.Lookup(f.Query());
    assert(lookup.reason == SelectionReason::kDeepestMixedCheckpoint);
    assert(!lookup.selected->UsesDisk({1}) && lookup.selected->UsesDisk({2}));
    assert(!lookup.selected->UsesDisk({3}));
    assert(lookup.selected->checkpoint == checkpoint &&
           lookup.selected->durable == description);
    assert(f.index.HasCheckpoint(f.Query(), checkpoint->Boundary()));
    f.index.SetAvailability(entry, f.Resident());
    // The retained source plan must survive a later availability replacement.
    assert(lookup.selected->UsesDisk({2}));
  }
  auto digest = f.digest;
  digest[1] = 1;
  f.index.Register({99}, f.adapter.Components(), digest);
  bool rejected{};
  try {
    (void)f.index.Insert(Identity{99}, description);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  auto components = std::vector<ComponentDescriptor>(
      f.adapter.Components().begin(), f.adapter.Components().end());
  components[1].layout_version++;
  f.index.Register({98}, components, f.digest);
  rejected = false;
  try {
    (void)f.index.Insert(Identity{98}, description);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
}
void PublicationCorruptionQuarantinesImmediately() {
  for (bool queued : {false, true}) {
    TieredFixture f;
    f.Append(16, 12);
    auto checkpoint = f.Capture();
    auto description = f.Publish(*checkpoint);
    auto entry = f.index.Insert(checkpoint, f.Resident());
    f.index.AttachDurable(entry, description);
    f.Append(8, 8);
    auto second = f.Capture();
    auto other = f.Publish(*second);
    (void)f.index.Insert(f.adapter.CompatibilityIdentity(), other);
    auto manifest = description->Manifest();
    manifest.checkpoint = {999};
    manifest.components.resize(1);
    const auto chunk = manifest.components[0].chunks[0];
    auto conflicting = manifest;
    conflicting.components[0].chunks[0].checksum ^= 1;
    TransferTiming conflict_timing;
    bool rejected{};
    try {
      f.streams.Write(TieredFile(4, 999), conflicting, {}, conflict_timing);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected && !description->Quarantined());
    assert(description->Pin() && f.index.Lookup(f.Query()).selected);

    {
      std::fstream file(
          f.directory.path / "v2/chunks" / DiskFileName(chunk.file),
          std::ios::binary | std::ios::in | std::ios::out);
      file.put('\xff');
    }
    if (queued) {
      PersistenceQueue queue(f.ledger, f.streams, 1, 1, [] { return true; });
      assert(queue.TrySubmit(
          PersistenceJob(f.ledger, TieredFile(4, 999), manifest, {})));
      queue.Drain();
      assert(queue.Stats().failed == 1);
    } else {
      TransferTiming timing;
      bool failed{};
      try {
        f.streams.Write(TieredFile(4, 999), manifest, {}, timing);
      } catch (const DiskDependencyError& error) {
        failed = !error.private_file && error.file == chunk.file;
      }
      assert(failed);
    }
    assert(description->Quarantined() && other->Quarantined());
    assert(!description->Pin() && !other->Pin());
    assert(!f.disk.Open(checkpoint->Id()) && !f.disk.Open(second->Id()));
    assert(!f.catalog.Find(checkpoint->Id()));
    assert(!f.index.Lookup(f.Query()).selected);
    assert(!f.index.HasCheckpoint(f.Query(), 0));
    // No worker mutates the caller-serialized prefix index/catalog. Cleanup
    // reconciles retained descriptions even after disk-layer invalidation.
    f.catalog.Reconcile();
    assert(f.catalog.ReclaimInvalid() == 2);
    assert(f.disk.Stats().managed_bytes == 0);
    assert(description->Quarantined());
  }
}
void RepublishedQuarantineCannotRehabilitateOldRAM() {
  for (bool direct_removal : {false, true}) {
    TieredFixture f;
    f.Append(16, 12);
    auto checkpoint = f.Capture();
    auto old = f.Publish(*checkpoint);
    auto entry = f.index.Insert(checkpoint, f.Resident());
    f.index.AttachDurable(entry, old);
    auto manifest = old->Manifest();
    manifest.checkpoint = {999};
    manifest.components.resize(1);
    const auto chunk = manifest.components[0].chunks[0];
    {
      std::fstream file(
          f.directory.path / "v2/chunks" / DiskFileName(chunk.file),
          std::ios::binary | std::ios::in | std::ios::out);
      file.put('\xff');
    }
    TransferTiming timing;
    bool failed{};
    try {
      f.streams.Write(TieredFile(4, 999), manifest, {}, timing);
    } catch (const DiskDependencyError&) {
      failed = true;
    }
    assert(failed && old->Quarantined());
    assert(!f.index.Lookup(f.Query()).selected);
    // Direct retirement/republication may precede caller reconciliation. Track
    // must erase the poisoned RAM record before dropping its old marker.
    if (direct_removal) {
      f.index.RemoveDurable(*old);
      assert(!f.index.Lookup(f.Query()).selected);
    }
    assert(f.disk.Retire(checkpoint->Id()));
    auto replacement = f.Publish(*checkpoint);
    assert(replacement->Epoch() != old->Epoch());
    assert(!replacement->Quarantined() && old->Quarantined());
    assert(!f.index.Lookup(f.Query()).selected);
    f.catalog.Reconcile();
    assert(!f.index.Lookup(f.Query()).selected);
    (void)f.index.Insert(f.adapter.CompatibilityIdentity(), replacement);
    assert(f.index.Lookup(f.Query()).selected->durable == replacement);
  }
}
void InvalidUnusedRAMComponentStillSelectsMixed() {
  TieredFixture f;
  LeasedSlot local(f.ledger, f.adapter, f.stream, SlotId{55});
  auto lease = local.Acquire();
  f.tokens = {1, 2, 3, 4, 5, 6, 7, 8};
  f.drafts = {1, 2, 3, 4};
  f.adapter.Append(lease.Execution(), f.tokens, f.drafts);
  auto checkpoint = f.history.Capture(
      {f.tokens, InputIdentity(f.tokens.size()),
       f.adapter.Positions(lease.Execution()), CheckpointPurpose::kPrompt, 1},
      [&](const PayloadRequest& request) {
        auto admission =
            f.ledger.Reserve(ResourceCategory::kBackingFree, request.bytes);
        auto bytes = std::make_shared<std::vector<std::byte>>(request.bytes);
        auto pool = admission.Convert();
        auto assigned = pool.ReserveBacking(request.category);
        if (request.component == kTarget)
          return Payload::Borrowed(
              lease.Borrow(request.component, request.first, request.end,
                           std::move(assigned), bytes, *bytes));
        auto copy =
            request.category == ResourceCategory::kPrivateState
                ? f.adapter.CapturePrivate(lease.Execution(), request.component,
                                           *bytes, f.stream)
                : f.adapter.CopyRowsOut(lease.Execution(), request.component,
                                        request.first, request.end, *bytes,
                                        f.stream);
        assert(copy.Wait() == TransferResult::kSucceeded);
        return Payload::Committed(assigned.Convert(), bytes);
      });
  auto description = f.Publish(*checkpoint, true, &lease.Execution());
  auto entry = f.index.Insert(checkpoint, f.Resident());
  f.index.AttachDurable(entry, description);
  f.index.SetAvailability(
      entry, {{{1}, false, true}, {{2}, true, false}, {{3}, true, false}});
  assert(f.index.Lookup(f.Query()).selected);
  f.adapter.FailNextTransfer();
  lease.Reset();
  assert(!checkpoint->IsValid());
  assert(checkpoint->Components()[1].IsValid());
  assert(checkpoint->Components()[2].IsValid());
  auto lookup = f.index.Lookup(f.Query());
  assert(lookup.reason == SelectionReason::kDeepestMixedCheckpoint);
  assert(lookup.selected->UsesDisk(kTarget));
  assert(!lookup.selected->UsesDisk(kDraft));
  assert(!lookup.selected->UsesDisk({3}));
  // Also resolve a resident-preferred component to disk when its RAM payload
  // alone becomes invalid; the healthy resident components retain preference.
  f.index.SetAvailability(
      entry, {{{1}, true, true}, {{2}, true, false}, {{3}, true, false}});
  auto fallback = f.index.Lookup(f.Query());
  assert(fallback.selected && fallback.selected->UsesDisk(kTarget));
  assert(!fallback.selected->UsesDisk(kDraft));
}
void DurableAvailabilityAdmissionOrder() {
  // Ledger bookkeeping is explicitly outside payload admission. Measure its
  // allocations so the observer rejects any additional plan allocation.
  ResourceLedger bookkeeping{{4096, 4096, 4096, 4096}};
  bookkeeping.FailAfter(LedgerStep::kReserve, 0);
  watched_allocations = 0;
  watch_allocations = true;
  bool bookkeeping_failed{};
  try {
    (void)bookkeeping.Reserve(ResourceCategory::kMetadata, 1);
  } catch (const std::bad_alloc&) {
    bookkeeping_failed = true;
  }
  watch_allocations = false;
  assert(bookkeeping_failed);
  const auto bookkeeping_allocations = watched_allocations;
  for (bool attach : {false, true}) {
    for (auto step : {LedgerStep::kReserve, LedgerStep::kConvert}) {
      TieredFixture f;
      f.Append(16, 12);
      auto checkpoint = f.Capture();
      auto description = f.Publish(*checkpoint);
      auto compatibility = f.adapter.CompatibilityIdentity();
      const auto entry =
          attach ? f.index.Insert(checkpoint, f.Resident()) : IndexEntryId{};
      const auto baseline = f.ledger.Snapshot();
      f.ledger.FailAfter(step, 0);
      watched_allocations = 0;
      watch_allocations = step == LedgerStep::kReserve;
      bool failed{};
      try {
        if (attach)
          f.index.AttachDurable(entry, description);
        else
          (void)f.index.Insert(std::move(compatibility), description);
      } catch (const std::bad_alloc&) {
        failed = true;
      }
      watch_allocations = false;
      f.ledger.ClearFaults();
      assert(failed);
      if (step == LedgerStep::kReserve) {
        assert(watched_allocations == bookkeeping_allocations);
        assert(f.ledger.Snapshot() == baseline);
      } else {
        assert(f.ledger.Snapshot().total_bytes == baseline.total_bytes);
      }
      auto lookup = f.index.Lookup(f.Query());
      if (attach) {
        assert(lookup.selected && lookup.selected->entry == entry);
        assert(!lookup.selected->durable);
      } else {
        assert(!lookup.selected);
      }
    }
  }
}
void CatalogAdmissionFailures() {
  for (auto step : {LedgerStep::kReserve, LedgerStep::kConvert}) {
    TieredFixture f;
    f.Append(16, 12);
    auto checkpoint = f.Capture();
    auto description = f.Publish(*checkpoint, false);
    const auto baseline = f.ledger.Snapshot().total_bytes;
    bool completed{};
    for (unsigned failure = 0; failure < 80 && !completed; ++failure) {
      f.ledger.FailAfter(step, failure);
      try {
        f.catalog.Track(checkpoint->Id());
        completed = true;
      } catch (const std::bad_alloc&) {
      }
      f.ledger.ClearFaults();
      if (!completed) {
        assert(f.catalog.Size() == 0);
        assert(f.ledger.Snapshot().total_bytes == baseline);
      }
    }
    assert(completed && f.catalog.Size() == 1);
    assert(f.catalog.EvictOne());
    assert(f.catalog.Size() == 0);
  }
}
void EvictionDoesNotWaitForYieldingWriter() {
  TieredFixture f;
  f.Append(8, 4);
  auto checkpoint = f.Capture();
  auto description = f.Publish(*checkpoint);
  auto manifest = description->Manifest();
  manifest.checkpoint = {999};
  // Reuse the existing full chunks; private state requires a fresh source, so
  // this narrow optional writer fixture contains only its target component.
  manifest.components.resize(1);
  std::promise<void> yielding;
  std::atomic<bool> observed{};
  PersistenceQueue queue(
      f.ledger, f.streams, 1, 1,
      [&] {
        if (!observed.exchange(true))
          yielding.set_value();
        return false;
      },
      {}, {}, std::chrono::hours(1));
  assert(queue.TrySubmit(
      PersistenceJob(f.ledger, TieredFile(4, 999), manifest, {})));
  yielding.get_future().wait();
  auto eviction =
      std::async(std::launch::async, [&] { return f.catalog.EvictOne(); });
  assert(eviction.wait_for(std::chrono::seconds(2)) ==
         std::future_status::ready);
  assert(!eviction.get());
  queue.Stop();
  assert(f.catalog.EvictOne());
}
void QuarantineRacingPublication() {
  for (unsigned phase : {0, 1, 2}) {
    TieredFixture f;
    f.Append(8, 4);
    auto checkpoint = f.Capture();
    auto description = f.Publish(*checkpoint);
    auto manifest = description->Manifest();
    manifest.checkpoint = {999};
    manifest.components.resize(1);
    const auto file = manifest.components[0].chunks[0].file;
    bool invalidated{}, failed{};
    if (phase) {
      f.disk.SetCrashHook([&](DiskPublicationStep step) {
        if (step ==
            (phase == 1
                 ? DiskPublicationStep::kDependenciesSynced
                 : DiskPublicationStep::kFinalTemporaryDirectorySynced)) {
          f.catalog.Invalidate(false, file);
          invalidated = true;
        }
      });
    }
    TransferTiming timing;
    try {
      f.streams.Write(TieredFile(4, 999), manifest, {}, timing, {}, [&] {
        if (!phase && !invalidated) {
          f.catalog.Invalidate(false, file);
          invalidated = true;
        }
        return true;
      });
    } catch (const std::exception&) {
      failed = true;
    }
    assert(failed && invalidated);
    assert(!f.disk.Open({999}) && !description->Pin());
    f.disk.SetCrashHook({});
    if (phase == 2) {
      f.disk.ReclaimOrphans();
      f.disk.WaitForReclamation();
    }
    assert(f.catalog.ReclaimInvalid() == 1);
    assert(f.disk.Stats().managed_bytes == 0);
  }
}
// A deferred retirement takes its victim out of lookup at once and leaves
// its unlinks and syncs for after the owner's lock: meanwhile lookups,
// opens and retirement attempts on other threads return without waiting
// for that disk work (held here as long as the test likes), and no
// publication or retirement can touch the files it is about to remove.
void DeferredRetirementLeavesLookupFirst() {
  TieredFixture f;
  f.Append(8, 4);
  auto first = f.Capture();
  auto a = f.Publish(*first);
  (void)f.index.Insert(f.adapter.CompatibilityIdentity(), a);
  f.Append(8, 8);
  auto second = f.Capture();
  auto b = f.Publish(*second);
  (void)f.index.Insert(f.adapter.CompatibilityIdentity(), b);
  const auto shared = a->Manifest().components[0].chunks[0];
  assert(shared == b->Manifest().components[0].chunks[0]);
  const auto shared_path =
      f.directory.path / "v2/chunks" / DiskFileName(shared.file);
  const auto manifest_path = f.directory.path / "v2/manifests" /
                             DiskFileName(TieredFile(4, first->Id().value));
  assert(fs::exists(manifest_path));
  const auto before = f.disk.Stats().managed_bytes;
  std::shared_ptr<const DiskDescription> evicted;
  DiskRetirement retirement;
  assert(f.catalog.EvictOne(&evicted, &retirement));
  assert(retirement && evicted);
  assert(evicted->Manifest().checkpoint == first->Id());
  // Retired from every lookup; its files are still there.
  assert(!f.catalog.Find(first->Id()) && !a->Pin());
  assert(!f.disk.Open(first->Id()) && f.catalog.Size() == 1);
  assert(fs::exists(manifest_path) && fs::exists(shared_path));
  assert(f.disk.Stats().managed_bytes == before);
  auto other = std::async(std::launch::async, [&] {
    return f.catalog.Find(second->Id()) && f.disk.Open(second->Id()) &&
           b->Pin() &&
           f.disk.TryRetire(second->Id(), b->Epoch()) ==
               DiskRetireResult::kBusy;
  });
  assert(other.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
  assert(other.get());
  retirement.Finish();
  assert(!retirement);
  // The manifest is gone; the chunk the survivor shares stays.
  assert(!fs::exists(manifest_path) && fs::exists(shared_path));
  assert(f.disk.Stats().managed_bytes < before);
  assert(f.disk.Open(second->Id()));
  {
    // Destruction finishes an unfinished retirement.
    DiskRetirement last;
    assert(f.catalog.EvictOne(nullptr, &last) && last);
    assert(!f.disk.Open(second->Id()) && fs::exists(shared_path));
  }
  assert(!fs::exists(shared_path) && f.disk.Stats().managed_bytes == 0);
}
}  // namespace
// Upstream #1471, adapted to the LRU catalog: past its allowance the owner
// retires least recently used checkpoints, one EvictOne at a time, until the
// disk metadata is an eighth below it (Track itself retires nothing), and
// startup retires the oldest recovered ones the same way.
std::vector<std::uint64_t> RetireForMetadata(DiskCatalog& catalog) {
  std::vector<std::uint64_t> retired;
  if (!catalog.OverMetadataAllowance())
    return retired;
  for (std::size_t i = 0; i < DiskCatalog::kMetadataEvictions; ++i) {
    std::shared_ptr<const DiskDescription> evicted;
    if (!catalog.AboveMetadataTarget() || !catalog.EvictOne(&evicted))
      break;
    retired.push_back(evicted->Manifest().checkpoint.value);
  }
  return retired;
}
void MetadataAllowance() {
  constexpr int kCheckpoints = 4;
  // The same publications with no allowance give each step's footprint.
  std::vector<std::size_t> bytes;
  std::size_t without_first{};
  {
    TieredFixture probe;
    // Kept alive as below: later captures share their chunks.
    std::vector<std::shared_ptr<const Checkpoint>> kept;
    for (int i = 0; i < kCheckpoints; ++i) {
      probe.Append(8, 4);
      kept.push_back(probe.Capture());
      (void)probe.Publish(*kept.back());
      bytes.push_back(probe.catalog.MetadataBytes());
    }
    assert(probe.catalog.MetadataAllowance() == SIZE_MAX);
    assert(!probe.catalog.OverMetadataAllowance());
    for (int i = 1; i < kCheckpoints; ++i)
      assert(bytes[i] > bytes[i - 1]);
    assert(probe.catalog.EvictOne());
    without_first = probe.catalog.MetadataBytes();
    assert(without_first < bytes.back());
    // Retiring every record returns every counted byte.
    while (probe.catalog.EvictOne()) {
    }
    assert(probe.catalog.Size() == 0 && probe.catalog.MetadataBytes() == 0);
  }
  TieredFixture f;
  // Room for the last three with an eighth to spare, not for all four.
  const auto allowance = without_first * 8 / 7 + 8;
  assert(bytes[2] <= allowance && bytes[3] > allowance);
  DiskCatalog limited(f.ledger, f.disk, f.index, allowance);
  std::vector<std::shared_ptr<const Checkpoint>> checkpoints;
  for (int i = 0; i < kCheckpoints; ++i) {
    f.Append(8, 4);
    checkpoints.push_back(f.Capture());
    (void)f.Publish(*checkpoints.back(), false);
    limited.Track(checkpoints.back()->Id());
    assert(limited.Find(checkpoints.back()->Id()));
    assert(limited.MetadataBytes() == bytes[i]);
    // Under the allowance nothing retires.
    if (i + 1 < kCheckpoints)
      assert(RetireForMetadata(limited).empty());
  }
  // Tracking the fourth went over; retiring the oldest made room with an
  // eighth to spare.
  assert(limited.OverMetadataAllowance());
  assert(RetireForMetadata(limited) ==
         std::vector<std::uint64_t>{checkpoints[0]->Id().value});
  assert(!f.disk.Open(checkpoints[0]->Id()));
  for (int i = 1; i < kCheckpoints; ++i)
    assert(f.disk.Open(checkpoints[i]->Id()));
  assert(limited.Size() == kCheckpoints - 1);
  assert(limited.MetadataBytes() == without_first);
  assert(!limited.OverMetadataAllowance() && !limited.AboveMetadataTarget());
  // A use protects a checkpoint, and a pin skips it: the next retirement
  // takes the oldest unused, unpinned one.
  limited.Touch(checkpoints[1]->Id());
  auto pinned = limited.Find(checkpoints[2]->Id());
  auto pin = pinned->Pin();
  f.Append(8, 4);
  checkpoints.push_back(f.Capture());
  (void)f.Publish(*checkpoints.back(), false);
  limited.Track(checkpoints.back()->Id());
  assert(limited.OverMetadataAllowance());
  const auto retired = RetireForMetadata(limited);
  assert(!retired.empty() && retired.front() == checkpoints[3]->Id().value);
  assert(f.disk.Open(checkpoints[2]->Id()));
  assert(limited.Find(checkpoints.back()->Id()));
  assert(!limited.AboveMetadataTarget());
  pin = {};
  // Startup: recovered checkpoints over the allowance retire, oldest (by
  // creation) first, while pins hold theirs; tracking still works after.
  {
    DiskCatalog tiny(f.ledger, f.disk, f.index, 1);
    assert(tiny.OverMetadataAllowance());
    std::vector<std::uint64_t> fitted;
    auto held = tiny.Find(checkpoints.back()->Id());
    auto held_pin = held->Pin();
    const auto evicted = tiny.FitMetadata([&](const auto& victim) {
      fitted.push_back(victim->Manifest().checkpoint.value);
    });
    assert(evicted == fitted.size() && evicted >= 1);
    assert(std::is_sorted(fitted.begin(), fitted.end()));
    assert(f.disk.Open(checkpoints.back()->Id()));
    assert(tiny.Size() == 1);
    held_pin = {};
    f.Append(8, 4);
    checkpoints.push_back(f.Capture());
    (void)f.Publish(*checkpoints.back(), false);
    tiny.Track(checkpoints.back()->Id());
    assert(tiny.Find(checkpoints.back()->Id()) && tiny.Size() == 2);
  }
  // No allowance: FitMetadata retires nothing.
  DiskCatalog unlimited(f.ledger, f.disk, f.index);
  assert(unlimited.FitMetadata() == 0 && unlimited.Size() == 2);
}
int main() {
  DeeperDiskAndRAMEviction();
  CorruptionInvalidatesAllDependents();
  GlobalLRUAndSharedFiles();
  MixedSourcesAndCompatibility();
  PublicationCorruptionQuarantinesImmediately();
  RepublishedQuarantineCannotRehabilitateOldRAM();
  InvalidUnusedRAMComponentStillSelectsMixed();
  DurableAvailabilityAdmissionOrder();
  CatalogAdmissionFailures();
  EvictionDoesNotWaitForYieldingWriter();
  QuarantineRacingPublication();
  DeferredRetirementLeavesLookupFirst();
  MetadataAllowance();
}
