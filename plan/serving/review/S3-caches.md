# S3 review: caches

Scope: `src/cli/serve/{component_text_cache.*, continuation_cache.*,
continuation_disk_store.*, snapshot_pool.hpp, persistence_identity.*}` and
`src/cache/*`, plus their tests. Read-only review at `8d68d88b6`.
Production (Flash-Next c03) runs `ComponentTextCache` with `cache::DiskStore`.
`ContinuationCache` and `ContinuationDiskStore` serve only runners without a
component cache (DeepSeek and the other legacy runners; `text_model_runner.cpp:735-797`).

No confirmed wrong-response, cross-model or cross-input cache hit was found.
The confirmed defects all concern the disk store's handling of failures.

## Bugs

1. **CONFIRMED (medium): bytes from a failed disk publication are leaked until restart, and eviction deletes good checkpoints to make room for them.**
   - `WriteFile` adds every written byte to `stats.managed_bytes` (`src/cache/disk.cpp:1024-1031`).
   - If `Publish` fails after it starts writing payloads, the catch block (`disk.cpp:1593-1603`) only pops the candidate entry. It does not remove the temporaries in `tmp/` or the payloads already renamed into `chunks/` or `private/`. The comment calls this deliberate ("retain every byte as an orphan").
   - Nothing reclaims them while the server runs: `ReclaimOrphans` is called only at startup (`component_text_cache.cpp:1055`).
   - The leaked bytes still count against `--cache-disk-bytes`. Later publications raise `DiskCapacityExhausted`, and `ReclaimDisk` (`component_text_cache.cpp:1523-1547`) answers by evicting real LRU checkpoints. Orphans can never be evicted, so repeated failures can empty the cache while the budget still reads as full.
   - What triggers it: ENOSPC or EIO, a checksum mismatch, a quarantined dependency, or `borrowed persistence source retired/spill failed` thrown from a source read (`streaming.cpp:343`).
   - Fix (risk: none to keys): unlink the `created` temporaries and the not-yet-referenced renamed payloads in the catch block, or schedule `ReclaimOrphans` at the next idle point after a failed publication.

2. **CONFIRMED (medium): one I/O error disables disk publication and eviction until restart.**
   - `recovery_required` is set when a failure happens after the manifest write was attempted (`disk.cpp:1597-1598`), or when any unlink or sync in `Retire` fails (`disk.cpp:2024-2029`).
   - From then on, `RequireRecovered` makes every `Publish` and `Retire` throw (`disk.cpp:946-951`). Only `Reclaim()` clears the flag (`disk.cpp:995-1021`), and that runs only at startup (see bug 1).
   - Effect: a single transient EIO or ENOSPC during a manifest-directory sync silently turns the 100 GB disk cache read-only for the rest of the process. Every write is refused, and eviction refuses too.
   - Fix (risk: none to keys): when publication or retirement finds `recovery_required`, call `ReclaimOrphans()` (asynchronously, on the persistence worker) and retry after `WaitForReclamation`. Log once at Warn.

3. **PLAUSIBLE (low-medium): two scans over every stored disk reference per publication, under `index_mutex`.**
   - `Publish` attests dependencies by walking every entry's every chunk reference under `index_mutex` (`disk.cpp:1253-1273`). It then repeats the walk in `ValidateCandidate` under the same lock (`disk.cpp:768-794`).
   - `DiskStore::Open`, `Pin` and `Describe` take the same lock and also scan linearly (`disk.cpp:1821, 1982, 2059`). `DiskCatalog::Find` calls `Pin` on lookup paths.
   - With a full 100 GB store of deep 262K-token lineages, request-side lookups can stall for the length of a publication's scan.
   - What would settle it: measure `metadata_lock_ns` and lookup latency with a full store. A per-file reverse map (the catalog already keeps one: `disk_catalog.cpp:52-55`) would make both scans proportional to the candidate's size.

4. **PLAUSIBLE (low): a slot can stay `busy` forever after an exception in the cold-admission tail.**
   - `ComponentTextCache::Acquire` sets `entry->busy = true` (`component_text_cache.cpp:4265`).
   - It then runs `CaptureBeforeReset`, `DropRewind` and `HostObservedRows`, plus the `make_shared` and vector moves at 4283-4304, all before the `try` at 4306. That `try`'s catch is what clears `busy` (4609-4616).
   - A `bad_alloc` (or any other throw from those helpers) loses the slot until restart, which permanently shrinks the 8-session capacity.
   - What would settle it: fault injection on these calls. Fix: move them inside the try, or add a scope guard that clears `busy`.

5. **PLAUSIBLE (low): `std::terminate` on a `bad_alloc` in `WriteBackIdle`.**
   - `WriteBackIdle` is `noexcept` (`component_text_cache.cpp:3842`). It copies `live_tokens` and `live_input` under the lock (3910-3912) outside any try: up to 4 MB at 1M tokens.
   - It is also reached from the destructor (3523).
   - `HostObservedRows` and `PersistRewind` wrap the same work in a try block; this function does not.

6. **PLAUSIBLE (low): a checkpoint-presence query can throw `ResourceExhausted`.**
   - `PrefixIndex::HasCheckpoint` (`prefix_index.cpp:757-783`) goes through `Candidate`. For a record that has both a RAM and a disk copy, `Candidate` reserves ledger metadata (`prefix_index.cpp:419-425`).
   - Under metadata pressure, a yes/no query therefore throws. Callers include `SelectCold` (`component_text_cache.cpp:1574`) and `UncoveredLive` (806). In `Acquire` this happens before `busy` is set, so the request fails instead of being admitted cold.
   - Fix: a non-charging presence check.

7. **PLAUSIBLE (low, configuration): sharing a cache directory between a component-cache server and a legacy server deletes the legacy cache.**
   - At startup, `DiskStore::CleanupLegacy` unlinks every root-level `.kvc` file with the `GUFO` magic and every `.tmp-*` file (`disk.cpp:1636-1670`).
   - `ContinuationDiskStore` writes exactly those files and locks the directory with a different lock (`flock` on the directory vs `LOCK`).
   - A Flash-Next server and a DeepSeek server started with the same `--cache-disk-directory` therefore wipe each other's cache, including in-flight `.tmp-` writes.
   - Fix: refuse a directory that holds the other format's lock, or document one directory per server.

8. **PLAUSIBLE (low, legacy path only): `ContinuationDiskStore` deletes valid files on transient errors.**
   - `RestoreLongestPrefix` removes the entry on any `ReadImage` failure (`continuation_disk_store.cpp:1343-1353`), and that includes `kIoFailure` (for example EMFILE).
   - It also removes the entry when `RestorePersistentSnapshot` throws (1381-1391), which includes a device-allocation failure unrelated to the file.

9. **Minor, legacy path only: `ContinuationDiskStore` startup reads and SHA-256-verifies every file in the directory** (`continuation_disk_store.cpp:858-940`). At 100 GB that is a full read on every start.

10. **Minor, legacy path only: concurrent disk restores miss.** A restore holds `operation_gate` for the whole multi-GB read and restore (`continuation_disk_store.cpp:1597-1604`), so a second session's restore at the same moment gets `kBusy` and prefills cold.

11. **PLAUSIBLE (very low): a stale stop token stays on a released slot.** `SlotLease::Release` (`src/cache/slot.cpp:801-815`) does not clear `state_->stop`. No path was found that reads it outside a lease. Clearing it in `Release` would make that safe by construction.

## Structure

1. **Split `component_text_cache.cpp` (5,387 lines) by stage.** Risk: none; large but mechanical. Suggested files:
   - prompt-alignment text matching (`TrimmedWhitespace`/`FrontierTextEnd`/`AlignToLiveFrontier`, 4748-4981; pure and testable);
   - persistence (`Persist`, `PersistRewind`, `Completed`, `SupersedePromptEnds`, `FitDiskMetadata`, `ReclaimDisk`; about 1250-1560 and 1715-2001);
   - rewind and held points;
   - admission and row reclaim (`SelectCold`, `PrepareAdmission`, `ReclaimRows`).
2. **One "start a new execution" helper.** Risk: none; about 30 lines. The five-field reset (new `branch`, `durable.reset()`, `written_back`, `write_back_tried`, `frontier_dead`) is copied at 4095, 4286, 4368, 4429 and 4459. `Invalidate` (5299) sets `branch` to null instead, which is safe today only because every comparison guards against null.
3. **Disk store reverse index.** Risk: none to keys; medium size. Give `DiskStore` a (private, file) to entries map. This removes the full scans in `Publish`, `ValidateCandidate`, `Quarantine`, `Retire` and `AnyReferencedFile` (bug 3), and lets `Pin`/`Open`/`Describe` use a map lookup instead of a linear scan.
4. **Retire the legacy `ContinuationCache` + `ContinuationDiskStore` path, or isolate it.** It is about 3,300 lines with its own file format, LRU, prefix tree, identity prefixing and lock scheme, used only by runners without a component cache. Moving those runners to the component cache would delete it, along with `CleanupLegacy`'s cross-format deletion (bug 7). Risk: **behaviour** (changes legacy runners' cache, and their persisted `.kvc` files would be dropped).
5. **The Flash-Next persistence descriptor is half dead.** `QwenFlashNextCompatibilityIdentity` feeds both `persistence_->compatibility_identity` (read only by `ContinuationDiskStore`, which Flash-Next never uses) and `component_identity_`, which the adapter then extends with the KVarN bits and other fields (`qwen4exp/continuation_adapter.cpp:305-321`). The persistence descriptor alone does not include the KVarN bits. Someone reading it could conclude that k4v4 and k8v8 states collide. They do not: the adapter identity is the one that is keyed. Proposal: comment or narrow the descriptor's role. Risk: none, as long as the identity bytes stay the same.
6. **Small cleanups.** Risk: none.
   - Drop `RecordLayoutWithoutPins` and update the test byte expectations (`retention.hpp`).
   - Add one `SameLayout(ComponentDescriptor, ComponentDescriptor)` for `prefix_index.cpp:22-26` and `streaming.cpp:~880-891`.
   - Add one prefill-alignment helper (9 copies in `component_text_cache.cpp`).
   - Move the misplaced `RewindPoint` doc comment (184-194).
   - Remove the dead `(void)queued;` (5140) and the ignored `TryReserveSnapshot` parameters (5023-5024).
7. **Rephrase the model names in shared messages by capability.** `kComponentCacheRejectsDiskStaging` (hpp 25-28) names Qwen27B, Flash-Next, DeepSeek and KVarN. Risk: none.
8. **Retention ranking compares the full input identity** (`retention.cpp:190-194, 220-225, 291-294`). A shorter record's input is the identity at its own boundary, so with image or abliteration prefixes these relations never match. That gives a worse eviction rank, not a wrong hit. Proposal: compare against `input.At(record boundary)`. Risk: **behaviour** (eviction order only; no key change).
9. **`disk_queued_bytes` overstates writes.** `Persist` returns `PayloadBytes(manifest)`, which includes inherited chunks that are not rewritten (`component_text_cache.cpp:1779`). Risk: **behaviour** (metrics only).
10. **Missing tests.** Risk: none.
    - A component-cache restart with a different adapter identity that must miss (extend `RestartAndCorruption`).
    - A disk publication that fails midway, checking `managed_bytes` and later publication (bugs 1 and 2).
11. **Note for the identity owner (would change the persisted key; hold, no change proposed).** The Flash-Next adapter identity includes `PrefillCapacity()` and `DecodeConcurrency()` (`qwen4exp/continuation_adapter.cpp:320-321`). The persistence identity includes `draft_cost_concurrency` and the device-code hash. Changing the session count, a wide-pass setting or the build therefore silently orphans the whole disk cache: old entries age out but are never restored. Device code is intentional. It is worth confirming that the concurrency and prefill-capacity terms really change restored state, because each one throws away 100 GB of cache on a configuration change.

## Looked at, fine

- **Identity completeness (production).**
  - The component cache keys everything on the adapter identity: artifact and MTP fingerprints, chat template ID and reference hash, payload version (covers KVarN and recurrent format), device code, context, position policy, hc mode, recurrent state, KVarN bits, group size and value order, MTP mode and depth, prefill capacity and decode concurrency.
  - The disk manifest stores the SHA-256 of that identity. It is checked at startup indexing (`component_text_cache.cpp:1023`) and again on restore (4498, `streaming.cpp`).
  - Per-request inputs (images, abliteration) enter as input identity with prefix boundaries, compared at every reuse path. Abliteration also has its own restore check (`qwen4exp/continuation_adapter.cpp:1199`).
  - Sharing a chunk across different compatibility digests or lineages is rejected (`disk.cpp:768-794, 803-871`).
- **Disk format.** The manifest is little-endian and length-checked, with CRC-64 over all preceding bytes. It is re-decoded after encoding, and its geometry is validated (`disk.cpp:93-145, 430-528`). Token limit 2M, 64-bit row and byte arithmetic with checked Add/Multiply: no 32-bit overflow at 1M tokens. Legacy `.kvc` format: 16M tokens, uint32 counts checked.
- **Crash ordering.** Each payload is synced before it is renamed, and the directories are synced. The manifest is synced, renamed and its directory synced. Retire unlinks the manifest and syncs before removing dependencies. Startup rejects manifests with missing or wrong-size dependencies or conflicting claims, and blocks writes until orphan reclamation. Crash-hook tests cover every step (`tests/cache/disk_test.cpp`).
- **Reads.** `ReadPayload` checks size, stat identity and CRC (or a cached verification bound to device, inode, size, mtime and ctime), and quarantines on mismatch. Restore keeps destinations non-executable until all dependencies pass.
- **`DiskCatalog`.** LRU and metadata allowance accounting is exception-safe in `Track`/`Erase`. `EvictOne` skips pinned entries and stops on a busy store. Startup fits a lowered budget across all identities.
- **Ledger, prefix index, checkpoint capture, retention `Admit`, persistence queue, `Completion`, slot leases.** Admission happens before mutation, publication uses non-throwing swaps, and failed restores invalidate before fallback. Generation and epoch counters stop rather than wrap. (Not fully audited: `RowState` preservation and the `RunIdle`/`PrepareReassignment` internals in `slot.cpp`, and the `StreamedStore::Write` piece pipeline; they were skimmed for lock order only.)
- **`SnapshotPool`.** Charge and uncharge balance on every refusal and partial-allocation path. Arenas are stable `unique_ptr`s, so no in-use arena is evicted. The trim thread frees outside the lock and joins before the arenas are destroyed.
- **`ContinuationCache`.** Reservations are released on Commit, Skip and Invalidate. A failed restore returns the slot. Capacity checks subtract rather than add.
- **`ContinuationDiskStore`.**
  - Keys are the full identity plus tokens (hash used only for buckets). Files are SHA-256 verified on read.
  - Files are written to a temporary, synced, renamed, and the directory synced.
  - Capacity is made only after the new file is durable.
  - The image identity is prefixed with a length-delimited model identity, so it cannot collide.
