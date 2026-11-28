# I6b notes (worker log)

Branch `ai-tools/port-u4f`, HEAD 72aee10a. Design and decisions:
[I6B-DESIGN.md](I6B-DESIGN.md).

## Part A: scratch remap barrier

- `ScratchArena::MapTransient` is only reached through
  `Executor::AcquireWidePasses` (Flash-Next). Nothing in the tree calls
  `AcquireWidePasses`, and nothing sets `Executor::Options::wide_batch`
  (V3-1 folded 2026-11-21, plan/upstream-sync2/PLAN.md). So `scratch_arena_`
  is never reserved in production: the hazard is real but latent.
- Upstream evidence read: c3018d64 (`docs/internal/state-memory-shared-pages.md`,
  `remap.txt`, `RemapBarrier`), 273c35a8 (#1429, flush.txt/fresh.txt: idle
  time does not flush beside another busy process; a driver-level 4 MiB
  alloc/free does), c18c6cf4 (#1455: drop the idle time, flush only, about
  0.16 ms, and stamp after the unmaps).
- Implemented the flush in the arena (Pages::FlushTranslations,
  hip::FlushDeviceTranslations). CPU test extended; GPU stress test written
  (built, not run). No unflushed GPU mode on purpose (stale writes would hit
  freed memory another process may own; the production server runs on this
  host).

## Part B

- Ported #1327 (shared manifest), #1448 (one-pass attestation) plus the same
  batching for `Retire`, #1319 (sorted duplicate check). Adapted #1471
  (metadata allowance, LRU retirement, allowance = max(disk/64, 16 MiB)).
- Skipped with reasons: #1271, #1275, #1449, #1444, #1326, #1299, #1305,
  #1318, #1253, the #1308 cache part, older items. #1291: decision needed.
- Production config seen on the host (read-only `ps`): Flash-Next, 4 sessions,
  `--cache-disk-bytes 107374182400` → metadata limit ≈ 1.8 GiB, allowance
  1.56 GiB.

## Builds and tests (all through build/b1)

- `build/b1/build.sh <targets>`; `gufo` builds (rc 0).
- CPU: `build/b1/build.sh --run sh -c 'cd build/b1/obj && ctest -L cpu -R
  "scratch_arena_test|continuation_cache_test|component_text_cache_test|persistence_identity_test|text_model_runner_test|continuation_disk_store_test|text_generation_scheduler_test|cache_workloads_test|inkling2.cache_tree|inkling2.state_memory|^cache_"
  -j4'`: all pass except `cache_disk_faults_test`, which fails in the build
  container before any cache code runs (`GLIBC_ABI_DT_X86_64_PLT not found`
  when LD_PRELOADing into /opt/venv python; environment, unrelated).
- `inkling2.cache_tree` passed with the Part B changes; a later rebuild of it
  fails to compile on the parallel I5 agent's in-progress engine edits
  (`fake_engine.cpp`: `Engine::Create`, `Session::BackRows` signatures), not on
  this change.
- Format: `build/b1/checkfmt.sh` clean for every file of this change; the
  remaining violations are in I5's inkling2 files.

## Review

Round 1 (separate Claude reviewer):
- P0: the startup metadata fit ran before orphan reclamation; `Retire`
  throws while `recovery_required` (any rejected manifest), and nothing
  caught it, so the server would not start. Fixed: `FitRecoveredMetadata()`
  runs after reclamation, waits for it, catches and logs.
- P1: `Track` retired up to 16 checkpoints (unlinks and 3 directory syncs
  each) under the cache mutex on every publication past the allowance,
  stalling admission. Fixed: `Track` retires nothing; `FitDiskMetadata()`
  retires one per mutex hold after `Completed`, with hysteresis (start above
  the allowance, stop an eighth below).
- P2: `Retire` allocated after its first unlink (moved before the erase);
  `Incoming()` overestimate (removed); flush single-device (documented); GPU
  test no positive control and single-run witness (noted, static_assert);
  ledger timing bound 2 s → 10 s.

Round 2 (re-review): no P0/P1. P2 fixed: a started metadata fit now continues
over later publications until an eighth below the allowance
(`metadata_fitting`). P2 left open: `FitDiskMetadata`/`FitRecoveredMetadata`
(component level, including the startup-with-a-rejected-manifest case) have
no CPU test; the 16 MiB minimum allowance makes one heavy. The catalog
mechanism is tested (`cache_tiered_test` `MetadataAllowance`); the component
wiring is covered only by the I8 combined pass.
