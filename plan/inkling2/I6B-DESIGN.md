# I6b design: scratch remap barrier and upstream shared cache improvements

Branch `ai-tools/port-u4f`, base 72aee10a. Upstream is `upstream/main`
(71440da3). Brief: [I6B-BRIEF.md](I6B-BRIEF.md); notes:
[I6B-NOTES.md](I6B-NOTES.md).

This code serves production Flash-Next and Qwen3.8-27B. Every change below is
CPU-side cache bookkeeping or a code path production does not reach; none
changes a kernel, a stream, a queue or the scheduler.

## Part A: scratch remap barrier (D-I6a-3)

### Upstream evidence

- #1308 `c3018d64`, `docs/internal/state-memory-shared-pages.md` and
  `remap.txt`/`rules.txt`/`idle2.txt`: after `hipMemUnmap` and `hipMemMap` of
  another handle at the same address, kernels, `hipMemcpy` and the copy engine
  keep reaching the **old** page with no error. "Unmap and release the old
  page, then map and write: 0 of 50; the writes went to memory the driver had
  freed." With no pause 15% of remaps were new; `hipDeviceSynchronize`, a
  second unmap or an access change did not help. Upstream named "the pass
  scratch on every wide pass" as one of main's own remaps that needed the
  barrier, and added it to `ScratchArena::MapTransient`.
- #1429 `273c35a8` (Linux 7.0, our host's kernel class): beside another busy
  process the idle time drops no translation (20 of 100 batches new). A driver
  allocation or free of a 4 MiB block flushes them: 100 of 100, 0.07–0.22 ms.
  A 64 KiB block (runtime sub-allocator) does not. Addresses that were never
  mapped are not affected (`fresh.txt`, 60 of 60).
- #1455 `c18c6cf4`: the barrier needs no idle time before the flush (152–161
  µs per barrier against 594–598 µs with it), and the "dirty" stamp must be
  taken after the unmaps, or a barrier that began before them may flush before
  the page tables change.
- The kernel fix landed before Linux 7.4-rc3; this host runs 7.0.0-43.

### Our use

1. **When it remaps.** `hip::ScratchArena::MapTransient` maps the carved
   range with new `hipMemCreate` pages at the reserved addresses;
   `ReleaseTransient` unmaps and `hipMemRelease`s them. The only caller is
   Flash-Next's `Executor::AcquireWidePasses` / `ReleaseWidePasses`
   (`src/models/qwen38_flash_next/runtime/executor.cpp:1531`, `:1585`). The
   first map is at never-mapped addresses (safe); every later map is a remap.
2. **Old pages freed between unmap and remap?** Yes. `Unmap` releases the
   handle at once, so the stale translation points at memory the driver has
   freed and may already have given to another allocation, in this process
   (KV pool, snapshot staging, a session) or in **another process** (the
   production server, through the shared GPU heap on Strix Halo).
3. **Kernels using the new mapping before any flush?** Yes. Right after
   `MapTransient`, `AcquireWidePasses` issues `hipMemsetAsync(base, 0,
   carved_bytes)` and the wide pass follows. Under the hazard, the clear writes
   zeros into the freed pages, and the pass reads and writes the freed pages
   instead of its scratch: silent corruption of whatever owns them, and wrong
   pass results.

So the hazard is real for the code as written. **But production cannot reach
it today:** nothing in the tree sets `Executor::Options::wide_batch` or calls
`AcquireWidePasses` (V3-1 was folded on 2026-11-21,
`plan/upstream-sync2/PLAN.md`; 9b75c8df kept the arena as base code), so
`scratch_arena_` is never reserved. The existing GPU test
`scratch_arena_gpu_test` did remap three times without a flush, so it could
itself write into freed memory.

### Fix (implemented)

The minimal fix upstream also applied, in the arena itself, so any future
caller is safe:

- `ScratchArena::Pages` gains `FlushTranslations()`. The arena sets
  `remapped_` in `ReleaseTransient` after the unmaps (#1455's order), and the
  next `MapTransient` calls the flush after every run is mapped and before it
  returns, so before the clear or any pass. On a failed flush it unmaps
  everything and fails the map (`AcquireWidePasses` then refuses the wide pass
  and the pass runs narrow, as for any map failure).
- `VmmScratchPages()`'s flush is `hip::FlushDeviceTranslations()`:
  `hipDeviceSynchronize`, then free the 4 MiB block the previous flush
  allocated and allocate the next (upstream `remap_barrier_device.cpp`, the
  same as I6a's `HipPageBackend::FlushTranslations`).
- No idle time, no `RemapBarrier::Enter/Leave/Hold`: the arena has a single
  owner thread, and `ReleaseWidePasses` already drains the executor's streams
  before unmapping.

Cost: one device synchronize plus one 4 MiB driver free and allocation,
0.07–0.22 ms measured upstream (0.15–0.16 ms per barrier in #1455), once per
`MapTransient` after the first. It fires **zero times** on the Flash-Next
decode and prefill paths in production, because the wide pass is not wired.
If V3-1 is ever revived it fires once per lone wide prompt, against a pass of
seconds. 27B does not use the arena. It holds 4 MiB of device memory after the
first flush.

Not changed: the Inkling backend (`src/ext/session_state_hip.cpp`, I6a) keeps
its own identical flush and its own 4 MiB block; merging them would touch the
I6a code for no behavioural gain.

### Tests

- CPU `scratch_arena_test`: the first map flushes nothing; a release alone
  flushes nothing; every map after a release flushes exactly once, after all
  its runs; a failed flush leaves nothing mapped and the next map flushes
  again; a map whose run fails flushes nothing and the next map flushes.
- GPU stress for I8 (`scratch_arena_gpu_test`, built, not run): 300 rounds of
  map, clear, write, release through a backend that also maps every new page
  at a never-used witness address; each round a kernel must read zeros
  through the arena after the clear and the witness must hold what a kernel
  wrote through the arena. There is deliberately no unflushed mode: its stale
  writes would land in freed memory another process may own. Run it beside a
  busy GPU process (a serving model) for the strongest check.

## Part B: upstream shared cache improvements

Our component cache differs from upstream's in one decisive way: since
c597eed1 (2026-11-18) Qwen27B, Flash-Next and Inkling keep **no RAM
checkpoint tier**, no committed backing pool and no RAM restore. Reuse is the
live frontier, a rewind point, then disk through 1 MiB staging. Upstream
items that move RAM-tier memory therefore have nothing to act on here.

| Item | Upstream change | Ours | Decision | Regression risk (Flash-Next, 27B) |
| --- | --- | --- | --- | --- |
| #1271 `f5c0b20b` | Restores read and checksum 8 pieces in parallel on reader threads into 8 MiB staging; a worker warms a checkpoint into the page cache while its request waits for admission (`disk_warm`). | One reader reads, checks and copies in order through 1 MiB; 8 helper threads warm files up to 64 MiB ahead and the M1 rule drops every page once consumed (`bc13fb23`). Measured 256K (17 GB) disk restores of 3.2–3.8 s on production, at the QLC SSD's rate (3.3–5 GB/s, DISKREAD-RESULTS.md). | **Skip.** The reader already runs at the device's rate on this SSD; warming ahead of admission puts pages in the page cache that M1 keeps out, and conflicts with the helpers' drop logic. 510 lines in `streaming.cpp` over our held-write and read-ahead work. Revisit with a GPU timeline that shows checksum or copy time on the critical path. | None (not taken). |
| #1291 `49e5ae81` | Restores beside running decoders copy on the SDMA copy engine (HSA async copy), outside every stream and compute queue; the scheduler keeps decoding during a restore; 2.2 GB restore beside decode 2.6 s → 0.25 s upstream. | Transfer streams share the two hardware queues with decode (`GPU_MAX_HW_QUEUES=2`): known cost, e.g. held-write device reads at ~270 MB/s while a peer decodes (KNOWHOW 11-16). Restores run in the scheduler step, decoders paused. | **Decision needed** (not ported). It would help a real bottleneck of ours, but it is 1.2K lines across a new HSA copy engine, the transfer pool, the scheduler and the adapters, a new hardware path in the queue setup frozen after the U4-3 stall (2026-11-10), and it cannot be checked without the GPU. Recommend a separate work item with its own GPU window. #1299 builds on it. | High if ported; none now. |
| #1275 `e4a6856f` | At idle, under host memory pressure (MemAvailable below max(CmaFree, 4 GiB)), the RAM cache evicts checkpoints and unmaps backing until 2 GiB above; 503 `insufficient_memory` while far below. | No RAM cache. Host memory beyond metadata is the pooled snapshot arenas (≤ 4 GiB pinned, freed 60 s after last use) and, for Inkling, state pages already bounded by the host floor (I6a). | **Skip.** Nothing comparable to give back except idle arenas that leave within 60 s. Releasing them early under pressure is a small possible follow-up (open decision below); the 503 refusal changes request behaviour and is not taken. | None. |
| #1448 `9b233c20` | Publication collects the store's attestation of every dependency in one pass over stored manifests, instead of one scan per dependency (and one more per reused chunk's checksum, and one per written file). | Same quadratic code: `Referenced()` and `Verify()`'s conflict scan per dependency, `find_if` over buffers/sources per file, and a manifest rewrite per written file. A deep Flash-Next checkpoint has ~18K files and a 100 GiB store hundreds of thousands of references: seconds of writer CPU under the I/O lock, part of it under `index_mutex`. | **Port** (adapted to our write loop: write-behind, syncfs, batch syncs). Also applied the same batching to **retirement** (`Retire`'s `Referenced()` per retired file), which upstream still has: eviction runs on the queue worker under the cache mutex. | Low. Same acceptance and rejection rules; CPU tests cover conflicts, inherited checksums, capacity refusal, full ledger, shared-file retirement. |
| #1327 `e7e38411` | The store's manifest is shared (`shared_ptr`) by descriptions and snapshots, and charged once. | Every `Describe()` (one per catalog record and lookup) and `Open()` (every restore) copied the manifest, token list and chunk references, and charged it again: disk metadata held twice. | **Port.** Halves disk-tier metadata (production saw 0.27 → 0.49 GB of catalog metadata on 11-18) and removes a full manifest copy per restore. | Low. Manifests are immutable once durable; checksums are filled in before the entry becomes durable. |
| #1471 `71440da3` | A disk metadata allowance (`max(RAM budget / 32, 16 MiB)`): a publication that would exceed it first retires other disk checkpoints (ranked order), to an eighth below, at most 16; startup retires recovered ones over it. Off when the RAM cache is off. | Disk checkpoints keep whole token lists and chunk references (quadratic in a conversation's length). The ledger is metadata only, 256 MiB + disk/64 (1.8 GiB for production's 100 GiB). When full, every publication fails (`persistence_incomplete`), `publication_untracked`, commits and lookups degrade: the 11-18 production incident class. Nothing retires disk checkpoints for metadata. | **Adapt.** Allowance = the disk share of the ledger, `max(disk budget / 64, 16 MiB)` (1.56 GiB in production), leaving the 256 MiB base for the index, histories and in-flight persistence. Retirement uses our existing global LRU (`EvictOne`), not upstream's ranking, and runs **outside** `Track`: after a publication is tracked, the queue worker retires one checkpoint per hold of the cache mutex (as `ReclaimDisk` does), at most 16 per publication, starting only above the allowance and stopping an eighth below it (hysteresis). Startup fits recovered checkpoints after orphan reclamation, advisory (a failure is logged, the server starts). Logs `event=disk_evicted reason=metadata`, `disk_metadata_fit_failed`, `disk_over_metadata_allowance`, and `disk_metadata_allowance_bytes` on the configured line. | Low. Production's catalog was ~0.5 GB of 1.56 GiB, so it should rarely fire; when it fires it retires LRU checkpoints that would otherwise stay while every new publication failed. |
| #1449 `58922286` | After a RAM checkpoint is demoted, its index record keeps the disk availability plan instead of resident flags. | `PrefixIndex::DropResident` is reached only from `RetentionPolicy`, which no serving code instantiates (tests only). | **Skip**: unreachable without a RAM tier. | None. |
| #1444 `86bb63aa` | Keep checkpoints a restore reads out of state-page sheds of the RAM cache. | No RAM cache, no shed. I6a's Inkling restore holds owners of every source page. | **Skip**: not applicable. | None. |
| #1319 `93a1d230` | Duplicate check of `ResourceCharge::ReserveBacking` by sorting, not pairwise (240K blocks took 20 s). | Same pairwise loop; only `CommittedBackingPool` calls it, which serving no longer uses. | **Port** (10 lines and its test): trivially correct, keeps the ledger in step with upstream. | None (unreached). |
| #1326 `24cd17b5` | Keep the reply when a full ledger refuses end-of-turn bookkeeping. | Already: `commit_failed`, `live_frontier_unindexed`, `publication_untracked` (c597eed1). | **Skip**: covered. | None. |
| #1299 `46500f82` | Decoders keep stepping while a restore waits for its capture backing. | Needs #1291 and committed backing. | **Skip**. | None. |
| #1305 `029a1569` | Manifest encoding and CRC-64 in Rust. | No Rust toolchain. | **Skip**. | None. |
| #1318 `60c48924` | Stream MoE weights from disk (ext). | Not used. | **Skip**. | None. |
| #1308 `c3018d64` (cache part) | Flash-Next session pages shared with checkpoints, restore by mapping. | Flash-Next has no demand-mapped KV; I6a took it for Inkling only. | **Skip** for Flash-Next/27B (large, separate design). | None. |
| #1288, #1290, #1285, #1272, #934, #1269, #1063 | RAM retention grace, RAM-off staging, grid checkpoints, committed backing. | No RAM tier / no grid checkpoints for component runners (plan/archive/deferred). | **Skip** (as before). | None. |
| #1283 `ba0cb3b6` | Keep queued turn ends until the persistence queue is full. | Our own full-queue supersede (7f5d13bb) decides this. | **Skip**: ours covers it; kept unchanged. | None. |
| #1253 `3844dafd` | Log each disk eviction. | Already (`disk_evicted reason=lru`). | **Skip**. | None. |
| #1194, #1196, #1195, #1183, #1121, #1104, #1158, #1205, #1270, #1014, #1026, #963, #877, #881, #811, #783, #911, #1010, #1011, #1069 | Earlier items. | Ported or rejected in upstream-sync/upstream-sync2 (survey-upstream.md, archive). | No change. | None. |

Our own fixes are untouched: rewind points, idle rewind release, the
full-queue supersede (7f5d13bb) and `live_agreed` live in code this change
does not edit (`component_text_cache.cpp` changes only the catalog
construction, `Track` and two log helpers).

## Files

- Part A: `src/core/hip/scratch_arena.{hpp,cpp}`, `scratch_arena_vmm.cpp`,
  `tests/core/scratch_arena_test.cpp`, `tests/core/scratch_arena_gpu_test.hip`.
- #1327, #1448, retirement: `src/cache/disk.{hpp,cpp}`,
  `tests/cache/disk_test.cpp` (`SharedManifest`, `RetireKeepsSharedFiles`).
- #1471: `src/cache/disk_catalog.{hpp,cpp}`,
  `src/cli/serve/component_text_cache.cpp`, `tests/cache/tiered_test.cpp`
  (`MetadataAllowance`).
- #1319: `src/cache/ledger.cpp`, `tests/cache/ledger_test.cpp`
  (`LargeBackingGroup`).

## I8 checks

GPU and functional, in the one combined pass:

1. `scratch_arena_gpu_test` (remap stress), alone and beside the running
   production server or a second decode loop; expect 0 of 300 stale rounds.
2. Flash-Next and 27B functional `cache`, `long-context`, `cache-growth`,
   `cache-concurrency` and `continuation` restart persistence: disk
   publication, restore, shared-chunk reuse and eviction exercise #1327,
   #1448 and the retirement change. Compare `event=published` `filesystem_ms`
   and `io_lock_ms`, and `disk_evicted` lines, against main.
3. A long-lived disk cache near its budget (production-like 100 GiB with many
   checkpoints, or a small `--cache-disk-bytes`): `event=disk_evicted
   reason=lru` timing (retirement batching), and no `persistence_incomplete`
   or `publication_untracked` from metadata. Optionally a small disk budget so
   that `reason=metadata` fires (allowance minimum 16 MiB needs about 16 MiB
   of manifests, e.g. a few hundred deep checkpoints).
4. Startup line `disk_metadata_allowance_bytes` present; recovered caches
   below the allowance retire nothing (`reason=metadata entries=` absent).
5. Inkling `inkling2_cache_tree_test` already passes on the CPU; the Inkling
   functional cache suites cover the same store.

No timing check is expected to move on decode or prefill: none of these paths
runs per token.

## Open decisions

- **#1291 restore copies on the SDMA copy engine beside decode.** Valuable for
  our known shared-queue stalls, but a new hardware path in the frozen queue
  setup. Needs its own brief and GPU window.
- **Early release of idle snapshot arenas under host pressure** (the part of
  #1275 that has an analogue here): free pooled arenas when MemAvailable falls
  under the host reserve instead of after 60 s. Small; only matters if
  Inkling and Flash-Next run beside each other (I8's 128 GB question).
