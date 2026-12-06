# I6a notes

Running notes for [I6A-BRIEF.md](I6A-BRIEF.md); the design is
[I6A-DESIGN.md](I6A-DESIGN.md).

## 2026-11-29

- Read: PLAN §3 I6, I2-DESIGN §3.3/D2, I4-AUDIT, docs/KV-CACHE.md (Inkling,
  limits, component budgets, rewind points), upstream #1251, #1258, #1333,
  #1308 and fixes (`git show`; upstream `docs/internal/state-memory.md` at
  71440da3).
- Findings that shaped the design:
  - Our tree already runs HIP VMM on gfx1151 in the ROCm 10.1 closure
    (`src/core/hip/scratch_arena_vmm.cpp`, Flash-Next wide scratch). No new
    toolchain question.
  - The Inkling engine already calls upstream's region API at every write and
    restore (`BackRows`, `PrepareRestore`); only the allocator was a stub.
  - Our cache already has device retention (`RetainRows`, rewind pieces kept
    as device references) and row-block admission (`RowBlocks`, progressive
    rows, guarantor, `ReclaimRows`) for the Qwen 27B / Flash-Next KV pools.
    So #1258's sharing and #1308's lending reduce to: implement those hooks
    for Inkling on pages. No shared cache or scheduler code changes.
  - Upstream's RAM-cache lending (`LendableRange`, dma-buf CPU mapping) has
    no target here: the component cache keeps no RAM tier for these models.
  - Upstream measured stale device translations after an unmap/map on
    gfx1151 before Linux 7.4-rc3 (our host: 7.0). Every page therefore keeps a
    permanent park mapping that all cache copies use; only kernels use the
    session address, and the barrier (drain + translation flush) runs before
    the first launch after a remap at a used address.
  - Side finding (not changed, D-I6a-3): Flash-Next's
    `ScratchArena::MapTransient` remaps at the same addresses without that
    barrier.
- Parallel agent I7a edits `engine.cpp` (drafter attach, kernel dispatch),
  `dspark*`, `hip/*`, and the Inkling `CMakeLists.txt` (new kernels, plan
  test). My edits to shared files were single atomic replacements after a
  fresh read: engine.cpp (Create: state pages; DeclareState helpers;
  NewSession stream regions; the old Session row functions removed, now in
  session_rows.cpp), engine.hpp (Session/Engine state members), CMakeLists
  (host sources, state memory test, memfd backend).
- Build (CPU) in b1 only: `build/b1/build.sh <targets>`.

### Tests (CPU)

- `build/b1/build.sh inkling2_state_memory_test` then
  `build/b1/build.sh --run /build/obj/src/models/inkling2/inkling2_state_memory_test`:
  OK (8 groups).
- `build/b1/build.sh inkling2_cache_tree_test` then `--run
  .../inkling2_cache_tree_test`: OK, all I4 cases on demand-mapped regions
  plus (h): a rewind point at 30,106 tokens (past the old 27.5k cap) restored
  with 464 pages kept in place and 16 copied; another slot's rewind point
  mapped; whole allocation unchanged. About 50 s.
- Mutation checks: COW disabled in `PrepareWrite` → 11 failures in the state
  memory test; `RetainsRows` false → cache tree test fails ((h) cases).
- `build/b1/build.sh gufo inkling2_cache_test inkling2_cache_tree_test
  inkling2_descriptor_test`: builds (no new warnings in this item's files).
  `inkling2_descriptor_test`: OK.
- `inkling2_cache_test` gains section 1b (GPU, for I8): retain, rewind in
  place, restore by mapping into another slot, retained bytes unchanged.
- Isolation: `git diff --stat -- src/core src/cache src/cli src/models/qwen
  src/models/qwen38_flash_next CMakeLists.txt tests` shows only
  `inference_backend.cpp` (4 hunks, all in `LoadInkling2`). The shared
  `component_text_cache_test` and `text_generation_scheduler_test` binaries
  were up to date against the tree ("no work to do") and pass.
- `build/b1/checkfmt.sh`: PASS (after `--fix` on this item's files only).
- Docs: docs/KV-CACHE.md Inkling section rewritten (session memory, ledger,
  retained pages, no rewind cap, defaults) and a limits-table row;
  I4-AUDIT rewind numbers marked as superseded.

### Review 1 (separate Claude reviewer) and fixes

- P0: the ledger capacity was ctx/1024 pages per stream, but full-context
  admission counts `MappedBlocks(ctx)` = ctx/1024 + 1 (the 64-row guard), so
  the guarantor of a 1-session server could never be admitted. Fixed with
  `CapacityPages` (state_budget), which the test now checks.
- P1: Settle cleared the pending flag before its flush (a race with a
  concurrent SettleIfPending). Fixed: remap stamp versus settled stamp, and
  barriers are serialized.
- P1: a failed Map in Place lost the session's page. Fixed: the old page is
  re-mapped.
- P1: an aborted restore left pages that were written in place. Fixed:
  AbortLoad drops them, with a test.
- P2: the COW copy now runs after the drain. Release and FinishLoad drops
  settle once, so growth after a reset needs no barrier per step.
  `synced_rows` is atomic, and RowBlocks caches pages-per-block.
- Not changed (recorded): unmaps happen on the thread that calls
  Invalidate or destroys a session (the scheduler thread in this server).
  Reservations do not cover COW pages, as for the paged KV pools. There is
  no runner-level RowBlocks unit test (the runner is HIP-only; the
  arithmetic is tested in state_budget). Nits: noexcept vector growth,
  linear park-slot scan, PlanDefaultContext ignoring the pinned arenas, and
  the flush block is never freed.
- Rebuilt and reran state_memory, cache_tree and descriptor: OK. checkfmt:
  PASS.
- Re-review: no P0/P1 left; added the AbortLoad hole comment (P3).
