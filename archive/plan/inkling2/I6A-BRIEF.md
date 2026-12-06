# I6a brief: demand-mapped session state and page lending for Inkling

Read first:
- `plan/inkling2/PLAN.md` §3 I6 (Korean);
- `plan/inkling2/I2-DESIGN.md` §3.3 (session state shim) and D2;
- `plan/inkling2/I4-AUDIT.md` (sizes, rewind cap);
- `docs/KV-CACHE.md`, including the Inkling section;
- `AGENTS.md`.

Branch `ai-tools/port-u4f`, HEAD 1f084fc7.

## Problem

`src/ext/session_state.cpp` allocates every Inkling `kContext` region whole and zeroes it.
- That is 32 KiB per token: 8 GiB per session at the default 262,144 context, and 32 GiB at the native 1M.
- Checkpoints and rewind points copy the global K/V rows into host arenas. A rewind point is therefore capped at about 27.5k tokens.

Upstream solved both. Read these with `git show <sha>` and keep only what applies:
- #1251 `842295e4`: map session state on demand and lend it to the RAM cache;
- #1258 `f6346864`: share session state when more sessions are configured than fit;
- #1333 `7314f1d2`: declare session state and let the core allocate it;
- #1308 `c3018d64`: keep session pages for checkpoints and restore them by mapping;
- fixes #1311 `9cde650f`, #1319 `93a1d230`, #1341 `a4d3970d` and #1444 `86bb63aa`.

## Goal (Inkling only in this item)

1. Inkling session state is demand-mapped. A session commits device memory only for the rows it has written, and the default context goes back to native (1,048,576) if memory accounting allows it. The design decides the default; it must be safe beside a running Flash-Next on a 128 GB host.
2. Checkpoints and rewind points of the global K/V keep (borrow) the session's pages instead of copying them, and restore by mapping. Copy-on-write applies when the session writes into a borrowed page (upstream `BorrowRowsView`/`PrepareWrite`/`SettleRemaps`; the engine code for this is already in our tree from upstream). This removes the ~27.5k rewind cap for Inkling, or raises it as far as the ledger allows.
3. Charge borrowed pages correctly to our ledger and budgets, so the RAM cache cannot over-commit.
4. **Flash-Next and 27B are unchanged.** Keep the new allocator and cache support behind the extension path or new component capabilities that only Inkling declares. If a shared piece must change, prove with existing tests (and new ones) that the other models take the old path.

## Steps

1. Design: write `plan/inkling2/I6A-DESIGN.md` first.
   - Which upstream pieces you take, and which our core already has (check `src/core/hip`, `src/cache`, and VMM APIs such as `hipMemCreate`/`hipMemMap`, including what the build container's ROCm and gfx1151 support).
   - How pages are accounted.
   - How the cache lends and borrows pages.
   - Failure and pressure behaviour.
   - The new default context.
2. Implement, then add CPU tests where possible, using the fakes in `src/models/inkling2/tests/cache/`. List the GPU tests for I8: demand mapping, copy-on-write after a borrow, restore by mapping, and memory numbers at 32k, 262k and 1M.
3. Update `docs/KV-CACHE.md` (Inkling section) and I4-AUDIT's numbers where they change.

## Rules

- No GPU, model or server runs. No production changes.
- Build only with `build/b1/build.sh`. Run CPU tests via `build/b1/build.sh --run ...`. Run `build/b1/checkfmt.sh`.
- Never run `~/projects/_ai.tools` code or `ai-tools/*` images. Do not use Codex. No `pgrep -f`/`pkill -f`.
- Do not touch `tools/exl3_quant/hc/`, `plan/exl3/HC-Q8-CALIBRATION.md`, untracked `plan/research/*.md`, `tools/inkling2/`, `plan/inkling2/FORMAT.md` or `plan/inkling2/I1-RESULTS.md`.
- A parallel agent (I7a) owns:
  - `src/models/inkling2/dspark*`;
  - `src/models/inkling2/hip/dspark*`;
  - `src/models/inkling2/hip/fast*`;
  - the drafter-attach and kernel-dispatch parts of `engine.cpp` and `weights.cpp`.

  Coordinate by editing only state, borrow and allocation code in `engine.cpp`, and re-read before editing.
- Do not commit. Keep notes in `plan/inkling2/I6A-NOTES.md`.
- If you hit a genuinely hard design question (VMM support on gfx1151 or ROCm 10.1, ledger semantics), write it under "Decision needed" with options and a recommendation, then continue with what is unblocked.

## Report (English, concise)

The design summary, the upstream pieces taken, files, tests and their results (commands), the new defaults and memory numbers (computed), the GPU checks for I8, open decisions, and Flash-Next/27B isolation evidence.
