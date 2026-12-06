# I6a design: demand-mapped session state and page lending for Inkling

Brief: [I6A-BRIEF.md](I6A-BRIEF.md). Notes: [I6A-NOTES.md](I6A-NOTES.md).
Background: [I2-DESIGN.md](I2-DESIGN.md) §3.3, [I4-AUDIT.md](I4-AUDIT.md) §3–4,
[docs/KV-CACHE.md](../../docs/KV-CACHE.md#inkling-2-mini).

Written before the code. Scope: Inkling only. Everything new lives in
`src/ext/` (built only into `gufo_inkling2_hip`) and `src/models/inkling2/`;
the only shared-file edit is the Inkling branch of `inference_backend.cpp`
(`LoadInkling2`).

## 1. What we have and what upstream did

### 1.1 Our tree

| Piece | State |
| --- | --- |
| HIP virtual memory | Works in our ROCm 10.1 closure on gfx1151: `src/core/hip/scratch_arena_vmm.cpp` (Flash-Next's wide-pass scratch, 9b75c8df) reserves address space and maps 2 MiB `hipMemCreate` pages with `hipMemMap`/`hipMemSetAccess`, after checking `hipDeviceAttributeVirtualMemoryManagementSupported` and the minimum granularity. Same calls, same headers, so the build container supports what this item needs. |
| Engine call sites | Already upstream's: every write goes through `Session::BackRows` (`Region::Ensure`, `PrepareWrite`, `SettleRemaps`) and every restore through `Session::PrepareRestore` (`Region::Restore`). The global K/V buffers are declared `kContext` (one region per global K or V stream: 16, 18 with DSpark). |
| `src/ext/session_state.*` | A plain allocator: every buffer one zeroed `hipMalloc`, region calls are no-ops. |
| Cache retention | `cache::Adapter::RetainRows`/`RetainsRows`/`OnlyRetained` exist (Qwen 27B and Flash-Next paged KV pools). With `RetainsRows`, a rewind point keeps complete 256-row chunks as device references (`RewindPoint::Piece::device`), charged nothing in the host arenas, and a disk capture writes from them. Restore passes the retained pointer to `CopyRowsIn` as its source. |
| Row admission | The server's `TextModelRunner::RowBlocks`/`ReserveRowBlocks`/`ReleaseRowBlocks` hooks, used by Qwen 27B and Flash-Next pools: admission waits until the pool holds the prompt plus a decode window, one *guarantor* request reserves the whole context, decoders grow in 4,096-token windows (`progressive_row_admission`), and `ComponentTextCache::ReclaimRows` resets idle slots (writing uncovered frontiers to disk first) to return rows. |
| Missing | Shared physical pages (a second mapping of a page), copy-on-write of a session page, the remap barrier, a page ledger, the host floor. |

### 1.2 Upstream (read with `git show`)

| Commit | What it does | Taken |
| --- | --- | --- |
| #1251 `842295e4` | `state_region` (reserve once, map 2 MiB pages on `Ensure`), `state_page_pool` (pre-created pages, map-ahead thread, buddyinfo free floor), `StateLedger` (promised/mapped/pooled, outstanding subtracted from every budget), lending pool pages to the RAM cache (`LendableRange`, dma-buf CPU mapping) | The region and the ledger idea. Not the page pool, map-ahead thread, dma-buf CPU mapping or `LendableRange`: our component cache keeps no RAM tier for these models, its host arenas are pinned host memory of a fixed 4 GiB, so there is no RAM cache to lend state pages to. |
| #1258 `f6346864` | `StateAccount`/`FitSessions`: sessions share the demand-mapped state when more are configured than fit; admission, reclaim, queue, decode growth, preemption | The behaviour, through our existing row-block admission (§3.3) instead of a second account. Not `StateAccount`, `StateReservation` or the scheduler changes (ours already has them for paged KV). |
| #1333 `7314f1d2` | `StateDeclaration` and `mem::SessionState`: the model declares, the core allocates | Already ported in I2 (declaration); the allocator becomes demand-mapped here. |
| #1308 `c3018d64` | `SharedPage`, `PagePark` (a second mapping of a session page as the checkpoint's address), `PrepareWrite` COW, `Region::Restore` mapping, `BeginSharedRestore`, `RemapBarrier` | The park (as a permanent second mapping of every page), COW in `PrepareWrite`, restore by mapping (inside the adapter, §3.4, without `BeginSharedRestore`), the barrier (drain + translation flush, as upstream's `remap_barrier_device.cpp`). Not `RemapBarrier::Enter/Leave/Hold` (§3.6). |
| #1311 `9cde650f` | Finish eager clears before publishing regions | Taken: new pages are cleared and synchronized before they are mapped into a session. |
| #1319 `93a1d230` | Linear-time ledger reservation of large private runs | Not applicable (our cache ledger code is not changed). |
| #1341 `a4d3970d` | Overflow-safe stride check | Already in our `state_declaration.cpp`. |
| #1444 `86bb63aa` | Keep checkpoints a restore reads out of state-page sheds | Not applicable (no shed of RAM-cache pages); its rule (never free a page a restore reads) holds because a restore holds owners of every source page (§3.4). |

Measured facts taken from upstream's `docs/internal/state-memory.md` (gfx1151,
ROCm 10.1, November 2026), not re-measured here:

- Mapping a page a second time: 2–3 µs idle, ~20 µs beside kernels; never waits.
- `hipMemUnmap` waits for every queue of the device: 1.2 µs per page idle,
  1.3–2.3 s per page beside running kernels.
- **Stale translations.** After `hipMemUnmap` + `hipMemMap` of another page at
  the same address, kernels and copies keep reaching the *old* page until the
  device's translations are flushed (Linux before 7.4-rc3; our host runs
  7.0). Freeing and allocating a 4 MiB block through the driver flushes them;
  an address that was never mapped can be used at once.

## 2. Goals restated

1. A session takes device memory only for the global K/V rows it wrote (2 MiB
   pages, 1,024 rows per stream). Default context back to native 1,048,576
   when the host holds it (§5).
2. Rewind points and disk captures keep the session's pages (no copy),
   restore maps them, and a session copies a page only when it would write
   rows a checkpoint keeps.
3. Every page is charged once to an Inkling page ledger that admission reads,
   so neither sessions nor retained checkpoints over-commit the host.
4. Flash-Next and 27B unchanged: no shared code path changes (§7).

## 3. Design

### 3.1 Layers

```
src/ext/session_state.{hpp,cpp}      HIP-free: PageBackend (interface),
                                     StatePages (ledger, park, barrier, graveyard),
                                     Page, Region (whole or demand), SessionState
src/ext/session_state_hip.cpp        HIP: VMM PageBackend, whole allocations,
                                     translation flush, DemandMappingSupported()
src/models/inkling2/session_rows.cpp host: Session::BackRows/EnsureRows/
                                     PrepareRestore/ReleaseRows and the global-row
                                     paths of SessionStateAccess, shared by the
                                     engine and the CPU fake
```

The fake backend of the CPU tests maps a `memfd` with `MAP_FIXED`, so a page
really has two addresses and COW, retention and restore-by-mapping are tested
on real bytes. Only the stale-translation hazard cannot be reproduced on the
CPU (§6, GPU checks).

### 3.2 Pages, park, regions

- **Page**: one 2 MiB physical page (`hipMemCreate` handle). Every page is
  mapped twice from creation: at its **park** address (a slot in address
  space owned by `StatePages`, never remapped while the page lives) and at the
  session address while a session uses it. Cache copies, retention owners,
  disk writes and restore sources use the park address only; the session
  address is used only by the engine's kernels. So a remap of a session
  address can only affect the engine's own launches, which run after the
  barrier.
- **Region** (one global K or V stream): a reserved range of
  `max_context × 2 KiB` and a table of `shared_ptr<Page>` per 1,024 rows.
  `Ensure(rows)` creates the missing pages (cleared through the park and
  synchronized first: #1311), maps them and reports whether any went to a
  *dirty* address (one that lost a mapping since the last barrier).
- **Retention** (`RetainRows`): an owner holding the page and pointing at the
  chunk's park bytes. The page records how far into it rows are retained
  (`retained_end`, the maximum while any owner lives).
- **COW** (`PrepareWrite(first, end, kept)`): a page the write lands in is
  replaced when the write touches retained rows or another session maps the
  page: a new page receives the kept rows `[page start, kept)` by a device copy
  between park addresses, then takes the session address (dirty → barrier).
  With no retained page in the region the check is one atomic load.
- **Barrier** (`StatePages::Settle`): `hipDeviceSynchronize`, then free and
  allocate a 4 MiB block (upstream `FlushTranslations`), up to 3 attempts 1 ms
  apart. Every address stamped before the barrier began is clean after it.
  Run by `BackRows`/`Validate` only when something was mapped at a dirty
  address; growth into never-used addresses needs none.
- **Graveyard**: the last owner of a page may be dropped on any thread (a disk
  writer finishing). Unmapping there could stall seconds beside kernels, so
  the page only moves to a graveyard (still charged) and is unmapped and
  released on the model thread, after a drain, by `Reap()` (called from
  `BackRows`, row admission and slot reset).
- **Park slots** freed by a dead page are dirty until a barrier; they are reused
  only once clean. Fresh slots come from 1 GiB reservations. When more than
  4,096 slots wait to become clean, `BackRows` runs a barrier.

### 3.3 Ledger and admission

`StatePages` counts, in pages:

- `live`: physical pages alive (mapped by a session, retained, or in the
  graveyard). A page is charged once, however many owners it has.
- `reserved`: pages reserved by admitted requests and not mapped yet.
- `cap`: `sessions × pages of one session at full context` (what whole
  allocation would have used, so demand mapping never takes more).

New pages are refused when `live + 1 > cap` (or, for a session with a
reservation, they consume it), or when the host's available memory
(`MemAvailable − CmaFree`, sampled at most every 50 ms) would fall below the
**host floor**: `clamp(MemTotal / 16, 4 GiB, 8 GiB)`, upstream's background
floor.

The runner exposes the ledger through the server's existing row-block hooks,
in blocks of 1,024 rows across every global stream (16 pages = 32 MiB; 36 MiB
with DSpark):

| Hook | Inkling |
| --- | --- |
| `RowBlocks()` | `total = cap / ppb`; `free = min(cap − live − reserved, host room / block − reserved)`; `block_rows = 1024`; `row_guard_rows = 64` (the key-tile margin); `checkpoint_blocks_retained = true`; `progressive_row_admission = true` (only a restore splits a page; see the invariant below) |
| `ReserveRowBlocks(state, rows)` | reserves the pages for `[0, rows)` plus the 2-block margin beyond those the session maps; throws `std::length_error` holding nothing when the ledger or the host lacks them |
| `ReleaseRowBlocks(state)` | returns the unused reservation |

The scheduler then does what upstream #1258 does: queue, guarantor, decode
growth in 4,096-token windows, waits (`event=kv_wait`), and reclaim of idle
slots by `ReclaimRows` (uncovered frontiers to disk first). Resetting a slot
(`Invalidate`) releases its pages (pages a checkpoint retains survive with
the checkpoint), so reclaim frees memory.

**Invariant (no COW debt).** A session writes only at or after its frontier,
and `RetainRows` keeps only rows before it, so appending never COWs. The
frontier moves back only by a restore or a reset; a reset releases every
page, and a restore drops the pages above its target and leaves at most the
target's own page shared. That page is copied by the first write that touches
its retained rows (`PrepareWrite`), which is the only COW.

`per_request_state_bytes` (the load-time claim) becomes the fixed part of a
session (window rings, convolution history, logits: 0.79 GiB) plus the pages
of one block margin; the context part is admitted at run time as above.

### 3.4 Cache: lend and borrow

| Adapter call | Demand-mapped behaviour |
| --- | --- |
| `RetainsRows(id)` | true for the global K/V streams (and the drafter's global layer) |
| `RetainRows(slot, id, first, end)` | `end ≤` the slot's position and `[first, end)` inside one page: synchronize the engine once per capture, return an owner of the page pointing at the park bytes. Charged nothing new: the page is already live. |
| `OnlyRetained(ptr)` | the page of that park address is mapped by no session |
| `BorrowRowsView` | empty (session addresses can change under COW; the cache retains instead) |
| `CopyRowsOut` / window and conv captures | global rows read through the park addresses of the current pages |
| `BeginRestore(target)` | starts a staged page table per region |
| `CopyRowsIn(first, end, src)` | per page: when `src` is the park address of page Q at the same offset and the page has no private copy, record Q (no copy). Otherwise give the page a private copy (the session's own page when nobody else holds it, else a new page, which receives the rows recorded from Q), and copy `src` into it through its park address. |
| `Validate` | for every staged page, the final page (private copy or Q) takes the session address unless it is already there; pages above the target page are released; a barrier when an address was dirty. Then the window states as before. |
| `Invalidate` | releases every page of the slot (reclaim frees them) |

So a same-session rewind restores every complete page by keeping it (no copy,
no remap), copies only the page that holds the boundary (a private copy of up to
2 MiB per stream, 32 MiB in all), and a restore from another conversation's
rewind point maps the retained pages. A disk restore writes host pieces into
the session's own pages when nobody else holds them, and into new pages
otherwise.

Rewind cap: a rewind point's host part is the 172.4 MB private state plus the
partial chunk (at most 255 rows × 32 KiB = 8 MB), whatever its depth, so
`host_cap` (1 GiB) no longer binds by depth; the retained rows are charged to
the page ledger instead (only once the session stops mapping them).

### 3.5 Failure and pressure

| Event | Behaviour |
| --- | --- |
| No VMM, or a granularity that does not divide 2 MiB | Every buffer is allocated whole as before (I2), `RetainsRows` is false, `RowBlocks` is empty, the default context stays 262,144. Logged as `event=inkling2_state_memory mode=whole` (and the engine's `session state allocated whole: <reason>`). No option switches it: one behaviour per device. |
| `Ensure` cannot create a page (cap, host floor, `hipMemCreate`) | `BackRows` throws before the pass: the request fails with `inkling2: state memory: ...`; nothing was written. Admission normally prevents this. |
| COW cannot create a page | same as above (rare: only the first write into the restored boundary page) |
| A restore load cannot create a page | the load fails, the restore is refused (`Validate` false), the slot is reset: cold prefill (advisory, as every cache failure) |
| Barrier flush fails 3 times | the write or restore that needed it fails as above; the next barrier tries again |
| Another process takes memory after load | the host floor refuses new pages; admission (`free_blocks`) sees the smaller room; idle slots are reclaimed |

### 3.6 Threads

All unmaps happen on the model thread (the scheduler thread drives the
runner and the cache's admission, restore and reset) after
`hipDeviceSynchronize`, so they never run beside kernels. Cache worker
threads only copy through park addresses and drop owners (graveyard).
Upstream's `RemapBarrier::Enter/Leave/Hold` protect copy threads that use
remapped addresses; ours never use session addresses, so the drain inside the
barrier suffices.

## 4. Memory numbers (computed)

Per session: 16 global streams × 2 KiB = **32 KiB per token** (18 streams, 36
KiB with DSpark), mapped in steps of 1,024 tokens (32 MiB). Fixed part
(window rings 80 × (1,024 + 4,096) × 2 KiB = 800 MiB, convolution 3.8 MB,
logits 0.8 MB): **0.79 GiB** (0.83 GiB with DSpark).

| Context | Whole allocation (before) | Demand-mapped, idle/new session | Demand-mapped, full |
| --- | ---: | ---: | ---: |
| 32,768 | 1.0 + 0.79 GiB | 0.79 GiB + 32 MiB per 1,024 tokens written | 1.79 GiB |
| 262,144 | 8.0 + 0.79 GiB | same | 8.79 GiB |
| 1,048,576 | 32.0 + 0.79 GiB | same | 32.79 GiB |

Address space only: 32 GiB per session per 1M context, plus park slots
equal to the live pages.

## 5. Default context

`LoadInkling2` without `--context`:

- demand mapping unavailable: 262,144, as before;
- otherwise native (1,048,576) when the host, after the weights (the GGUF
  size) and every session's fixed part, still holds one session's full
  context above the host floor:
  `available − weights − sessions × 0.79 GiB − floor ≥ native × 32 KiB`;
- otherwise the largest of 524,288, 262,144, 131,072, 65,536 and 32,768 that
  fits, else 32,768; logged as `event=inkling2_default_context context=N
  native_context=... reason=...`.

On the 128 GB host alone (~120 GB available, 22 GB of weights, 8 GiB floor)
1M fits with room to spare (needs 32 GiB of ~90 GB). The guarantor request
reserves its full context in the ledger only (no memory), and every page is
still created against the host floor, so a process started later (Flash-Next)
is not starved below the floor by Inkling: Inkling's new requests wait or
fail first. Flash-Next (113 GB) and Inkling's 22 GB of weights do not fit
together on 128 GB anyway; that choice stays with I8 (PLAN §3 I8).

## 6. Tests

CPU (this item, `build/b1/build.sh --run ...`):

- `inkling2_state_memory_test` (new): regions on the memfd backend: demand
  mapping and the ledger, host floor, retention + COW (kept rows copied, the
  retained bytes unchanged after the session writes), restore staging (no-op
  for same pages, map for another page, private copy for mixed pages),
  graveyard and reap, dirty-address barrier accounting, park slot reuse,
  reservations, the whole-allocation fallback, `ChooseDefaultContext`.
- `inkling2_cache_tree_test`: the fake engine's global streams on the real
  regions (memfd backend), so every existing cache test (live frontier,
  checkpoints, in-pass capture, learned points, rewind, idle write-back, disk)
  runs with retention, plus new cases: a rewind point past the old 27.5k cap
  (`device_bytes`), a same-session rewind restore without row copies, restore
  of another slot's retained point, and ledger bytes back to zero after reset.
- `inkling2_descriptor_test`: the runner's `RowBlocks` contract with the pool.

GPU, for I8 (built here, not run): §8.

## 7. Flash-Next and 27B isolation

- New code is in `src/ext/` (compiled only into `gufo_inkling2_hip`) and
  `src/models/inkling2/`. `src/core`, `src/cache`, `src/cli/serve` component
  cache, scheduler and pool code are not changed.
- `inference_backend.cpp`: only `LoadInkling2` (default context, session count
  passed to the runner).
- Evidence: `git diff --stat` limited to those paths; the shared CPU tests
  (`component_text_cache_test`, `text_generation_scheduler_test`,
  `scratch_arena_test`) and the Flash-Next/27B targets build unchanged.

## 8. GPU checks for I8

1. Demand mapping: `--sessions 2 --context 1048576`, a 40k-token prompt:
   `hipMemGetInfo` and `MemAvailable` drop by about 1.25 GiB per session plus
   the fixed 0.79 GiB, not 32 GiB; the load log shows
   `event=inkling2_state_memory mode=demand`.
2. Copy-on-write after a borrow, and 3. restore by mapping:
   `inkling2_cache_test --model <gguf> --ids <ids.bin>` section 1b (added
   here, built in b1): slot E prefills, retains every complete chunk
   (`RetainRows`), continues, rewinds in place onto its retained pages, then
   slot F restores the same pages by mapping. Both continuations must equal
   the uninterrupted run (exact, or within the measured noise floor) and the
   retained bytes must be unchanged after every write (`PASS pages: rewind
   kept N pages and copied M, mapped restore placed K; copy-on-write C;
   barriers B (… ms)`). On our GGUF and UD-Q4_K_XL, and with `--dspark`.
   In the server, `rewind_restored` and the `event=usage` state counters
   (`state_kept`, `state_swaps`, `state_cows`, `state_settles`).
4. Stale translations: run (2) and (3) while a second session decodes, 200
   rounds; any mismatch fails (the barrier is the only defence).
5. Memory at 32k, 262k and 1M: weights, fixed, pages mapped, ledger free
   blocks after a full-depth request (32 MiB per 1,024 tokens).
6. Rewind past 27.5k tokens: `rewind_captured` at 60k with `device_bytes`
   ≈ 1.9 GB and `host_bytes` ≤ 181 MB; no `host_cap` refusal.
7. Pressure: start a 20 GB allocator beside the server: new pages refused at
   the floor, requests wait (`kv_wait`) or fail with the state memory error,
   no GPU fault.
8. Timing (once, combined pass): prefill and decode tok/s at 8k/32k against
   the I4 build (page mapping cost per 1,024 tokens: 16 × create + clear +
   two maps), and the restore time of a same-session rewind at 32k/100k.

## Decision needed

- **D-I6a-1. Reservation strength.** Reservations are ledger-only: a page is
  created when written, against the host floor. A process that takes memory
  after admission makes a running Inkling request fail at the floor instead of
  starting later itself. Option: commit (create, not map) reserved pages at
  admission, which holds the guarantor's whole context (32 GiB at 1M) like the
  old allocation. Recommendation: ledger-only (this item), measure in I8
  (check 7); revisit only if co-tenancy with a later-started process is
  planned.
- **D-I6a-2. Page pool.** Upstream pre-creates pages and makes new ones only
  from free 2 MiB blocks, because creating pages under low free memory forced
  compaction that evicted every GPU queue for seconds. This item creates pages
  on demand above the host floor (`MemAvailable`, which counts page cache).
  Recommendation: measure compaction stalls in I8 (check 7, plus
  `/proc/vmstat compact_stall`); port the pool only if they appear.
- **D-I6a-3. Flash-Next wide scratch.** Our `ScratchArena::MapTransient`
  remaps pass scratch at the same addresses without upstream's barrier. By
  upstream's measurements its first clear after a remap can reach the freed
  page. Not changed here (Flash-Next unchanged); flag for an I6b check.
