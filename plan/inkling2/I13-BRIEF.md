# I13 brief: prompt-end checkpoints exempt from the disk step

The user approved this ("3 수정", 2026-11-29).

Read these first:
- `plan/inkling2/I12-NOTES.md`: the failure table (cache-edits, tool-choice-cache, cache-depth, system-injection, cache-persist, tool-native-schemas, image-cancel)
- `src/cli/serve/component_text_cache.cpp` near line 1493 and `src/cli/serve/text_model_runner.cpp` near line 513 (`capture_refused reason=min_step`)
- `docs/KV-CACHE.md`, `docs/SERVER.md` (continuation cache, `--cache-disk`)
- `docs/GFX1151-KNOWHOW.md`: the checkpoint-spacing and disk entries (I8 chose 2,048)
- commit c597eed1 (the RAM checkpoint tier was removed)
- `AGENTS.md`

Branch `ai-tools/port-u4f`, HEAD b8a0dbb9.

## Problem

Since the RAM tier was removed, every checkpoint goes to disk, and a capture closer than 2,048 tokens to the previous one is refused (`min_step`). The prompt-end capture is often refused, so:
- an unchanged retry, or an edit near the end, restores an older boundary and prefills up to 2,048 extra tokens;
- for Inkling, a follow-up whose client dropped the previous thought diverges at the previous prompt end, and with no checkpoint there the reuse falls back to an older boundary.

This is the same on Flash-Next, 27B and Inkling, and on the production binary.

## Goal

Keep a checkpoint at the prompt end (the boundary just before generation starts) even when it is within the disk step of the previous one, so these cases reuse up to the prompt end. Upstream's suites (`cache-edits`, `tool-choice-cache`, `cache-depth`, `system-injection`, `cache-persist`, `image-cancel`) are the acceptance checks.

Design it yourself. Consider:
- what to exempt: only the prompt end, or also the end of a generated answer;
- how to bound the extra disk writes. For example, replace or evict the previous non-step-aligned prompt-end checkpoint of the same conversation, so each live conversation keeps at most one off-step checkpoint;
- the cost per capture at 8k/32k/100k from KNOWHOW (capture time, bytes), and whether a capture blocks the next request;
- all models: Flash-Next (EXL3, MTP), 27B (DFlash2), Inkling (k6v6, DSpark, sliding window and conv state). It is a shared path.
- the idle write-back and the disk cap (`--cache-disk-bytes`) and eviction.

Write a short design in `I13-DESIGN.md` before coding, then get it reviewed by a separate Claude reviewer subagent.

## Constraints

- No regression: cache restores stay bit-exact, the existing cache and continuation unit tests pass, and no model gets slower in normal use. State the expected extra disk bytes per turn.
- Flash-Next and 27B must keep working, with the same output.
- An I14 agent works in parallel on `src/models/inkling2/hip/`. Do not edit there. You own `src/cli/serve/` and the cache code.

## Workflow

- Build through the shared lock: `flock /home/m2on/projects/gufo/build/b1/.build.lock build/b1/build.sh ...`.
- Run CPU tests through `build/b1/build.sh --run ...`.
- Check formatting with `build/b1/checkfmt.sh` in check mode on your own files only. Never run `--fix` across the tree.
- A separate Claude reviewer subagent reviews the diff. Fix what it finds, then get a re-review.
- **No GPU jobs and no production changes.** Production now runs Inkling. The coordinator runs the GPU window.
- Write the GPU check list into `I13-NOTES.md`, with exact commands:
  - the failing suites above, on Inkling (production config), Flash-Next and 27B;
  - the cache suites `cache`, `long-context` and `cache-growth`, for regressions;
  - disk bytes and capture time per turn, before and after.

## Rules

- Never run `~/projects/_ai.tools` code. `ai-tools/*` docker images are fine.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Do not touch:
  - `tools/exl3_quant/hc/`;
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`.
- Do not commit. Keep notes in `plan/inkling2/I13-NOTES.md`.

## Report (English, concise)

- The design and the files.
- The tests and the review.
- The expected disk cost.
- The GPU check list.
- Open decisions.
