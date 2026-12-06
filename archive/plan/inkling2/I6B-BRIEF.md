# I6b brief: upstream shared cache and memory improvements, plus the scratch remap barrier

Read these first:
- `plan/inkling2/PLAN.md` §3 I6 (Korean)
- `plan/inkling2/I6A-DESIGN.md`: the translation-flush barrier, and D-I6a-3
- `docs/KV-CACHE.md`, all of it
- `AGENTS.md`
- `docs/GFX1151-KNOWHOW.md`: search for memory pressure, fragmentation, compact, scratch arena, MapTransient, and the 11-18 incident

Branch `ai-tools/port-u4f`, HEAD 72aee10a.

**This code serves production Flash-Next and 27B. Correctness and no regression come first.**

## Part A: scratch remap barrier (D-I6a-3), first

`ScratchArena::MapTransient` (`src/core/hip/scratch_arena*`) remaps device pages at the same virtual addresses without a translation-flush barrier. Upstream measured on gfx1151 that a remapped address can keep reaching the old physical page until translations are flushed. Their kernel fix landed before Linux 7.4-rc3; this host runs 7.0.0-43. Read upstream's evidence in #1308 (`c3018d64`): its commit message, docs and code comments.

1. Analyse whether our `MapTransient` use can hit this: a stale translation reading or writing a freed page, which could corrupt another allocation.
   - When does it remap?
   - Are the old pages freed or reused between unmap and remap?
   - Do kernels using the new mapping run before any flush?
2. If the hazard is real, design the minimal fix, for example the same barrier I6a uses (device sync plus a 4 MiB free/alloc), applied only when a remap at a previously-used address happens. Estimate its cost per call and how often it fires on the Flash-Next decode and prefill paths.
3. If the analysis is uncertain, write "Decision needed" with the evidence. The coordinator will get a second opinion. Do not leave a speculative fix in production code.
4. Implement only what the analysis supports. Add a CPU test if feasible, and write a GPU stress test for I8.

## Part B: upstream shared cache improvements

Compare each with our implementation. Port it where it adds something we lack. Skip it with a reason where ours already covers it or it does not apply.

- #1271 `f5c0b20b`: read disk checkpoints in parallel and ahead of admission
- #1291 `49e5ae81`: restore checkpoints beside running decoders on the GPU's copy engine
- #1275 `e4a6856f`: give RAM-cache memory back to the host under memory pressure
- #1448 `9b233c20`: batch disk publication attestation lookups
- #1471 `71440da3`: evict disk checkpoints when their metadata fills its allowance
- #1449 `58922286`: clear resident source flags after demotion
- #1444 `86bb63aa`, #1319 `93a1d230`: check whether they apply to us
- Others in `git log --oneline 72aee10a..upstream/main -- src/cache src/cli/serve/component_text_cache.cpp` that fix bugs we share: list them and triage each.

For each item, write in `plan/inkling2/I6B-DESIGN.md`:
- what upstream changed;
- what ours does;
- the decision: port, adapt, or skip, with the reason;
- the regression risk for Flash-Next and 27B.

Then implement the port and adapt items. Our own fixes must be kept: rewind points, idle rewind release, the full-queue supersede (7f5d13bb), and `live_agreed`. Add or port CPU tests. List the GPU and functional checks for I8.

## Rules

- No GPU, model or server runs. No production changes: do not touch `~/.local/share/gufo`, `llm` or containers.
- Build only with `build/b1/build.sh`. Run CPU tests through `build/b1/build.sh --run ...`. All existing cache, scheduler and runner CPU tests must pass. Check formatting with `build/b1/checkfmt.sh`.
- Never run `~/projects/_ai.tools` code or `ai-tools/*` images. Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Do not touch `tools/exl3_quant/hc/`, `plan/exl3/HC-Q8-CALIBRATION.md`, or the untracked `plan/research/*.md`.
- A parallel agent (I5) owns the Inkling engine, kernels, adapter and runner, `src/cli/kv_cache_type.cpp`, and the KVarN headers. Do not edit those.
- Do not commit. Keep notes in `plan/inkling2/I6B-NOTES.md`.
- Get a separate Claude reviewer subagent to review your diff, fix what it finds, and have it re-review before you report.

## Report (English, concise)

Part A analysis and its outcome. For Part B, a per-item decision table. Files, tests and results (with commands), I8 checks, the reviewer's findings and their fixes, and open decisions.
