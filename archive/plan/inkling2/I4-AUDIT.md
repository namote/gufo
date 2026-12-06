# I4 audit: Inkling 2 Mini on our cache tree

Brief: [I4-BRIEF.md](I4-BRIEF.md). Notes: [I4-NOTES.md](I4-NOTES.md).
Design background: [I2-DESIGN.md](I2-DESIGN.md) §3.2 and D2.

## 1. What each feature needs, and whether Inkling provides it

`ComponentTextCache` and `TextModelRunner` are model-independent. A feature
works for a model when its adapter and runner provide the contract the cache
uses. "Generic" means the cache does the work itself, and the adapter
conforms through the ordinary `cache::Adapter` calls.

| Feature | What the cache/runner requires | Inkling provides | Status | CPU test |
| --- | --- | --- | --- | --- |
| Live-frontier reuse | `Positions` of a valid slot. `BeforeOverwrite` before every write of append rows (`SessionHooks::BeforeWrite` per ubatch). `IsControlToken` for `AlignToLiveFrontier`. `ReconcileComponentState`, `HasDecodeFrontier` | All of them. The rings are not touched: a continued slot keeps them | works | `LiveFrontierContinuesInPlace` (reuse=`live`, no restore, digest = cold) |
| Prompt checkpoints | `capabilities.snapshot`. Captures of private state in pieces (`CapturePrivatePiece` at any offset). `BorrowRowsView` or `CopyRowsOut` for append rows | 83 private components (meta, logits, conv, 80 window states). The 16 global streams are borrowed from fixed addresses | works | (a), (f) |
| In-pass capture | `in_pass_checkpoint`. `PrefillCheckpointBytes`, then `PrefillThrough` calling the capture while the boundary is readable. `PrefillCheckpointPositions`. Window rows at the boundary still in the ring | `Engine::CanCaptureInPass` (conservative: upstream's 256-row chunks). `Inkling2CacheAdapter::PrefillThrough` exposes `PrefillCheckpoint` (conv scratch, logits). Ring = 1024 + ubatch rows, so the window state of a boundary is intact at the end of its ubatch | works | (a) in-pass (`through_calls == 1`), (d) (rewind points are captured in-pass) |
| Learned branch points | Generic: the runner stops the pass at the boundary and captures it. `prefill_alignment` 1 | Ordinary prefill steps | works | (c) |
| System-prompt boundary | Generic: same path as learned points | — | works (same path as (c)) | — |
| Rewind points | Snapshot arenas (`snapshot_pool`). `RewindArenas`/`ArenaCharge` charge whole arenas against ¼ of the arenas (1 GiB). Optional `RetainsRows`/`RetainRows` keep completed chunks in device storage. Rewind restore = `BeginRestore` + loads + `Validate` | I6a: `RetainRows` on demand-mapped pages; only the private part and partial chunk are host copies. (I4: no `RetainRows`, every piece a host copy, capped near 27.5k tokens) | works, no depth cap | (d), (h) `DeepRewindKeepsPages` |
| Idle write-back | Generic `WriteBackIdle`: borrowed rows plus host-copied private state. The held-slot path when the arenas are full: the writer reads the slot (`CapturePrivatePiece`/`CopyRowsOut` on its own thread) | The adapter's copies are synchronous and safe from other threads. Each one calls `engine_->Synchronize()` first (cost: §4) | works | (e) `IdleWriteBackResumesAfterRestart` |
| Idle rewind release | Generic `ReleaseIdleRewinds` after exact disk publication | — | works | (e) `IdleRewindIsReleased` |
| Disk checkpoints | `descriptor.persistence` (identity, payload version). `Capabilities.persistent_encoding`. Every private component restorable in pieces (`LoadPrivatePiece`, any order). `Validate` checks coverage | Identity from `BuildIdentity` (artifact sha256, tokenizer/template hash, `kStateAbi`, ring rows, ubatch). Window states are staged whole and written into the rings at `Validate` | works | (a), (f) |
| Publication, restore, eviction | Generic (disk store, catalog, LRU) | Nothing model-specific | works | (a), (f), (g) corrupted file |
| Identity separation | Index and disk catalog keyed by the adapter identity | A different identity with the same layout finds nothing. Inkling's entries survive another identity's server on the same directory | works | (f) |
| Full-queue supersede (7f5d13bb) | Generic `PersistenceQueue`: a job whose sources pin no ledger bytes supersedes the oldest replaceable pending one | Inkling captures pin no ledger bytes (`pinned_bytes == 0`) | works | `FullPersistenceQueueSupersedes` |
| `live_agreed` logging | Generic: `event=acquire ... prompt_tokens=N live_agreed=M` in `Acquire` | — | works | present in the test log for every acquire |
| Refused/failed restore (P3b) | Any failed load or false `Validate` latches failure. `Invalidate` returns an empty valid slot | Fixed in I4: staging (window states up to 160 MiB, logits 0.8 MB, coverage) is released on a failed load, on a refused `Validate` and on `Invalidate`. Before, only the window states were dropped, and `clear()` kept the capacity | fixed | (g) |

Other facts the audit checked:

- **Disk staging.** `MinimumStagingBytes` counts only append-row `row_bytes`
  (2 KiB). A 2 MiB window state streams through the 1 MiB staging buffer in
  pieces. `LoadPrivatePiece` takes pieces in any order and splits rows, and
  test (b) restores out-of-order pieces cut inside rows.
- **Capture arenas.** Every private piece is at most 3.8 MB (conv), so all of
  them pack into the 64 MiB arenas. One capture needs 172.4 MB of arena.
  The persistence queue holds 8 jobs, so 8 queued Inkling captures take
  1.38 GB of the 4 GiB arena budget.
- **In-pass rule.** `CanCaptureInPass` keeps upstream's 256-row-chunk test
  (`u_end - first_chunk <= ring_rows`). It is stricter than our private
  window states need (`u_end - boundary <= ubatch`), so it is safe.
- **Window semantics.** A state at position `p` holds rows `[p-1024, p)`,
  zero-padded when `p < 1024`. A continuation at `p` reads rows from `p-1023`
  on. Test (b) checks positions 700, 1024, 2500 and 3333 (the last after the
  1,536-row rings have wrapped twice) and pieces at offsets 0, 2047 and
  end-5000.

## 2. What changed

Inkling-only. No shared cache or server code changed, so Flash-Next and 27B
behaviour is unchanged.

- `src/models/inkling2/state_layout.cpp`: host-only now (in `gufo_inkling2`).
  It also holds the host part of `SessionStateAccess` (stream geometry,
  frontier, hooks, drafter bounds), moved verbatim.
- `src/models/inkling2/state_access.cpp` (new): the HIP copies of
  `SessionStateAccess`, moved verbatim from state_layout.cpp. The ring
  arithmetic is now `ForEachRowPiece` (state_layout.hpp), which the real
  copies and the CPU fake share.
- `src/models/inkling2/cache_adapter.{hpp,cpp}`: P3b. A new
  `Inkling2Slot::ClearStaging()` returns the memory of every staged piece
  (window states, logits, coverage, expected positions, metadata). It runs
  on a failed load, on a refused `Validate`, after a successful `Validate`
  and on `Invalidate`. Loads that race a failure re-check it under the
  restore mutex, so a cleared staging is never indexed. There is a new
  `staged_bytes()` accessor. The unused `<hip/hip_runtime.h>` include is
  gone (the file builds without HIP).
- `src/models/inkling2/CMakeLists.txt`: state_layout.cpp moved to the host
  library, state_access.cpp added to the HIP library, and a new CPU test
  `inkling2_cache_tree_test` (CTest `inkling2.cache_tree`, labels
  `inkling2;cpu`).
- Tests: `src/models/inkling2/tests/cache/{fake_engine.hpp,fake_engine.cpp,
  cache_tree_test.cpp}`.

The fake engine is a link seam. The test links the **real**
`cache_adapter.cpp` and `state_layout.cpp`. `fake_engine.cpp` defines, on host
buffers of the real shapes, the `Engine`/`Session` members the adapter calls
and the HIP copies of `SessionStateAccess`. Its `Forward` makes every row
depend on earlier rows, one of the last 1,024 window rows and the convolution
words. Each request's first selection compares `ContinuationDigest` (position,
logits, all conv words, global rows, the 1,024 window rows) with a cold pass
over the same prompt. Mutation check: shifting the window capture by one row
failed 35 checks, and dropping one restored window row failed 5.

## 3. Checkpoint size (measured on the CPU, real layout)

From `inkling2_cache_tree_test` (real `StateLayout`, vocabulary 200,058; disk
payload checked against a restore in test (f)):

| Part | Bytes | Note |
| --- | ---: | --- |
| 80 window states (40 window visits x K,V x 1024 rows x 2 KiB) | 167,772,160 (160 MiB) | fixed per checkpoint, whatever its depth |
| conv history (48 x 6656 x 3 F32) | 3,833,856 | fixed |
| logits (200,058 F32) | 800,232 | fixed |
| metadata | 64 | fixed |
| **private total** | **172,406,312 (164.4 MiB)** | the test's 512-entry vocabulary gives 171,608,128, matched by the restored payload of (f) |
| 16 global streams (8 global visits x K,V) | 32,768 per token = 32 MiB per 1,024 tokens | shared between checkpoints of one lineage (chunk files) |
| with DSpark | private 180.8 MB (84 window states), 36 KiB per token (18 streams) | DSpark refused on our GGUF until D4 |

Examples at the real vocabulary: 1,500 tokens = 221.6 MB, 2,000 tokens =
237.9 MB, 32k tokens = 1.25 GB, 100k tokens = 3.45 GB. With the test's
512-entry vocabulary, test (f) restored exactly 220,760,128 bytes for 1,500
tokens (private states plus rows), as the layout predicts.

CPU restore of the 2,000-token checkpoint from the disk tier: 61–76 ms
(page cache, memcpy into host buffers). This is not a GPU number.

How it fits the defaults:

- **Capture arenas (4 GiB pinned, 64 MiB arenas).** A disk capture copies only
  the 172.4 MB private part plus a partial-chunk tail of up to 8 MB. Global
  rows are lent. 8 queued captures take 1.38 GB.
- **Rewind points (¼ of the arenas = 1 GiB).** *Updated by I6a
  ([I6A-DESIGN.md](I6A-DESIGN.md)): the global streams are demand-mapped and
  retained (`RetainRows`), so a point copies only the 172.4 MB private part
  and the partial chunk (at most 8 MB), whatever its depth; the cap below is
  gone (CPU test: a point at 30,106 tokens restored with 464 pages kept in
  place). Before I6a:* a point copied everything
  (no `RetainRows`): 172.4 MB + 32 KiB/token. The cap was **at most about
  27,500 tokens**: above it the payload alone exceeds the share
  (`event=rewind_refused reason=host_cap`). From about 26,500 tokens,
  admission already refuses with `reason=arena_budget`, because pieces pack
  into whole 64 MiB arenas charged against the shared quarter. Other points
  still held, and their queued writes, lower the cap further. Those
  boundaries fall back to the ordinary disk capture, as on Flash-Next without
  a KV pool (132 MB + about 28 KiB/token, cap about 33k tokens). Below the
  cap, one deep point fills most of the share.
- **Disk (8 GiB).** Window states are not shared between checkpoints (D2),
  so every checkpoint writes 172.4 MB of private state plus its new rows. At
  the 2,048-token disk step, the private part is 72% of each checkpoint's
  new bytes (172.4 MB against 67 MB of rows). 8 GiB then holds about 36
  checkpoints, about 73k tokens of one growing conversation, before LRU
  evicts. Idle write-back and rewind persistence each add another 172.4 MB.
- **Metadata ledger.** Unchanged by Inkling: 16 chunk files per 256 tokens.

### D2 (private window states vs `kWindowRows`)

Keep private states. Upstream's `kWindowRows` shares 256-row window chunks
only between checkpoints less than about 1,024 tokens apart. Checkpoints the
disk step separates (≥ 2,048 tokens) share no window rows either way, and
upstream keeps up to 1,279 rows per ring (200 MiB, not 160 MiB). Sharing
would help only near-boundary pairs: a learned point next to a prompt
checkpoint, or an idle frontier next to its prompt end. Porting it touches
the shared cache, the disk format and the Rust manifest. Reconsider only if
I8 shows disk traffic from such pairs.

### Recommended checkpoint spacing

**4,096 tokens for Inkling** (shared default 2,048). A checkpoint's fixed
part equals the rows of about 5,260 tokens. At 4,096 the private share falls
to 56%, a growing conversation keeps about 115k tokens on the default 8 GiB
disk (36 checkpoints at 2,048 keep 73k), and a restart re-prefills at most
4,096 tokens: one Inkling pass, about 1 s by upstream's figure, not measured
here. It is not implemented. The step is a `TextRunnerDiskCacheOptions`
field that `LoadInkling2` would set. I8 should measure prefill speed and
disk write time first (§5). Keep 2,048 if a 4,096-token re-prefill costs
more than the saved write.

## 4. Open issues

1. **Rewind cap (resolved by I6a: retained pages, see
   [I6A-DESIGN.md](I6A-DESIGN.md) §3.4).** A rewind point was refused at most about 27.5k tokens
   deep (`host_cap`; from about 26.5k, `arena_budget` because of 64 MiB arena
   packing; lower while other points are held), because every global row is
   a host copy. The fix is
   retained rows. With I6's page lending (#1251/#1258/#1333), the global
   regions could implement `RetainRows` on shared pages. That would also cut
   rewind capture to the 172.4 MB private part.
2. **Capture waits on the shared engine stream.** Every
   `CapturePrivate[Piece]`/`CopyRowsOut` calls `engine_->Synchronize()`,
   that is `hipStreamSynchronize` of the one engine stream all sessions use.
   An idle write-back or held write of one slot therefore waits, per piece,
   behind another session's queued prefill work. With about 100 host-copied pieces per
   checkpoint, that can be seconds while a peer prefills. A per-session event
   (wait only for the slot's own last pass) would remove it. That is an
   engine change, so measure it first in I8.
3. **DSpark state** (drafter rings, Markov vector, `draft_*` metadata) is not
   covered by the CPU test (the fake has no drafter).
   `inkling2_cache_test` covers it on the GPU, for UD-Q4_K_XL only until D4.
4. **Fixed private cost.** 172.4 MB per checkpoint, whatever its depth
   (spacing above).
5. **Images.** Image identity in checkpoints was not part of this audit (the
   cache keys records by `TextPromptContext` input identity generically).
   I8's image smoke test should include a cached second turn.

## 5. GPU checks to add to I8

1. `inkling2_cache_test` on our GGUF and UD-Q4_K_XL: capture/restore bit
   identity, in-pass checkpoints, window states, drafter state.
2. `gufo serve llm --model <inkling gguf> --cache-disk DIR` with the
   functional `cache` suite (`cache_disk_spacing.py`, `continuation.py`
   restart, reasoning replay and rewind) and `long-context`. Check
   `rewind_captured`/`rewind_restored`, `live_frontier_written_back`,
   `rewind_released`, `published purpose=learned`, `live_agreed`.
3. Timing per prompt length (8k, 32k, 100k): capture ms, disk write MB/s and
   restore ms of a checkpoint (172.4 MB + 32 KiB/token). Also cold prefill
   tok/s, to settle the 2,048 vs 4,096 spacing.
4. Idle write-back while another session prefills: write duration and the
   peer's prefill slowdown (open issue 2).
5. A rewind point at 30k tokens: after I6a, `rewind_captured` with
   `device_bytes` ≈ 0.98 GB and `host_bytes` ≤ 181 MB, and `rewind_restored`
   (I6A-DESIGN.md §8 check 6).
6. Memory: pinned arena use with `--sessions 2`, 262k context, a deep
   conversation and queued captures. `snapshot_room` must refuse rather than
   starve the device heap.
