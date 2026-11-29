# I14 brief: smaller tiles for partial NVFP4 expert items in prefill

The user asked for this (2026-11-29).

Read these first:
- `plan/inkling2/I10-NOTES.md`
- `docs/GFX1151-KNOWHOW.md`: the "2026-11-29 Inkling I10–I12" section
- `build/b1/pass-20261129i12/out/x-i10-nvfp4/stdout.log`: the microbench
- `src/models/inkling2/hip/fast.hip`: `k_gu128`, `k_g128`, `g128_unit`, `MoeRoute`
- `tools/bench/inkling2_nvfp4_moe_bench.hip`
- `.agents/skills/optimize-kernel/SKILL.md`, `AGENTS.md`

Branch `ai-tools/port-u4f`, HEAD b8a0dbb9.

## Problem

The NVFP4 expert prefill kernels process each expert's routed tokens in items of 128 rows. An expert with, say, 150 tokens gets one full item and one item of 22 rows, which costs nearly as much as a full one.

The I12 microbench measured this:
- with every expert given exactly 256 pairs (no partial items), gate/up took 9.375 ms;
- with random routing it took 10.08–10.33 ms.

That gap is an upper bound on what partial items cost.

## Goal

Cut the work spent on padding rows of partial items, with **byte-identical output** to the current kernels.

Why it can stay identical: each output element's F32 sum over K keeps the same WMMA k order whatever the row-tile height; only which rows share a tile changes. Prove it with the microbench's byte comparison on random routing and on edge cases:
- 1 row;
- 16, 17, 31, 33, 64 and 127 rows;
- an expert with 0 tokens.

Ideas (choose by measurement in the GPU pass; implement the most promising one or two):
- a 64- or 32-row variant of the kernel for the remainder item, dispatched per item;
- skip dead 16-row WMMA sub-tiles in partial items, if the current loop still computes them;
- order items so partial items do not leave the GPU idle at the tail.

Apply the same to `k_g128` (down) if it shows the same gap. Add microbench cases that time old against new on the random routing and on a realistic routing taken from a real prefill, if one can be recorded cheaply.

## Constraints

- Byte-identical output; decode and verify paths untouched.
- These kernels serve UD-Q4 and our layers 0–19; no other model uses them.
- An I13 agent works in parallel on `src/cli/serve/` and the cache code. Do not edit there. You own `src/models/inkling2/hip/` and `tools/bench/inkling2_nvfp4_moe_bench.hip`.

## Workflow

- Build through the shared lock: `flock /home/m2on/projects/gufo/build/b1/.build.lock build/b1/build.sh ...`, and the bench with its own build script.
- Run CPU tests through `build/b1/build.sh --run ...`.
- Check formatting with `build/b1/checkfmt.sh` in check mode on your own files only. Never run `--fix` across the tree.
- A separate Claude reviewer subagent reviews the diff. Fix what it finds, then get a re-review.
- **No GPU jobs and no production changes.** Production now runs Inkling. The coordinator runs the GPU window.
- Write the GPU check list into `I14-NOTES.md`:
  - microbench bytes and timings;
  - oracle prefill dumps byte-identical to I12 (`build/b1/pass-20261129i12/num/`);
  - `inkling2_cache_test`;
  - engine prefill at 4k/32k/100k against I12 (1,810 / 1,611 / 1,331).
- You may consult a Fable subagent (model "fable") once, if a hard kernel question comes up.

## Rules

- Never run `~/projects/_ai.tools` code. `ai-tools/*` docker images are fine.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Do not touch:
  - `tools/exl3_quant/hc/`;
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`.
- Do not commit. Keep notes in `plan/inkling2/I14-NOTES.md`.

## Report (English, concise)

- What you built and why.
- The files, the tests and the review.
- The GPU check list.
- Open decisions.
