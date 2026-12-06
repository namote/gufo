# I10 brief: Inkling speed, round 2 (upstream ports and the NVFP4 inner loop)

The user approved all open items ("오케이 전부 진행"), 2026-11-29.

Read these first:
- `plan/inkling2/I9-BRIEF.md` (the goal "optimize to the limit" still holds), `I9-DESIGN.md` (rooflines), `I9-NOTES.md`
- `docs/GFX1151-KNOWHOW.md`: the "2026-11-29 Inkling I9 speed" section, including the rejected NVFP4 variants
- `.agents/skills/optimize-kernel/SKILL.md`, `AGENTS.md`

Branch `ai-tools/port-u4f`, HEAD 45321b4a.

## A. Port upstream's Inkling speed commits

Our port started from upstream `e90fbadc` (#1340). These upstream commits on `src/models/inkling2` came later. Some ideas may already be in our code under another form, so check by content, not by ancestry:

| Commit | Title |
| --- | --- |
| ab488285 (#1401) | vision encoder 2–2.5×, bit-identical |
| 4060f397 (#1403) | concurrent and sampled DSpark, in-pass prefill checkpoints |
| 15a22338 (#1409) | fuse loop-controller norms, drop duplicate prefill passes, bit-identical |
| 085ae1bb (#1415) | prefill lone prompts in 4,096-token passes |
| cead7b61 (#1420) | far global-attention prefill tiles without mask, bias and idle rescales |
| 47328daa (#1431) | keep prefetched decode weights in the MALL with DLC expert reads, fuse expert gate/up and down |
| 54340ef0 (#1452) | coalesce controller apply, mix at 576 threads, skip deep global prefetch |
| 859f1934 (#1457) | DSpark acceptance in finer bins above 0.9 |
| 45486593 (#1458) | short follow-up prefill turns |

For each one, write in `I10-NOTES.md` whether it is already present, ported, adapted or rejected, and why. Then:
- Adapt each port to our official-weights path: BF16 and native MXFP8 matrices, the BF16 WMMA prefill, the Q8_0 drafter, KVarN k6v6 default. Upstream tuned for UD-Q4 (Q8_0 matrices), so its gains may differ here.
- Keep our contracts:
  - decode, verify, `VerifyBatch`, `DecodeBatch` and `ProposeBatch` stay bit-exact;
  - prefill stays width-independent per token (`inkling2_cache_test` 22-chunking invariance). #1415 changes the pass size: check it keeps this, or explain what replaces it.
  - checkpoints and restores stay exact;
  - our cache structure (rewind points, idle release, disk) keeps working.
- Upstream reports its own speedups in each commit and in `docs/internal/models/inkling-2-mini/EXPERIMENTS.md`. Copy the claimed numbers into the notes, to compare in the GPU pass.

## B. NVFP4 expert prefill inner loop (`k_gu128` / `k_g128`, 57 % of WMMA peak)

- First ask a Fable subagent (Agent tool, model "fable") once. Give it the kernel source, the I9 measurements (prefetch: same; LDS input: −4 %; 64-k partial sums: −12 %; latency and reads ruled out) and the rooflines. Ask for the most likely way to reach about 80 % of peak on gfx1151 WMMA, given the int8-activation / FP4-weight decode.
- Implement the best idea if it has a concrete basis. Keep the output bit-identical to the current kernels, or measure quality in the GPU pass and put the choice under "Decision needed".
- If #1431's fused gate/up/down overlaps this, do A first and redesign on top of it.
- Add a microbench case to `tools/bench/inkling2_nvfp4_moe_bench.hip` so the GPU pass can time old against new in one run.

## File ownership

An I11 agent works in parallel on the request path. **Do not edit**:
- `src/models/inkling2/runner.cpp`
- `src/models/inkling2/text/`
- `src/cli/serve/`
- `src/ext/`
- `src/core/generation_parse/`
- `tests/functional/`

If a port needs one of these, write it in the notes and tell the coordinator.

## Workflow

- The other agent builds the same `build/b1` tree. Run every build and test through the lock so the two never overlap: `flock /home/m2on/projects/gufo/build/b1/.build.lock build/b1/build.sh ...`.
- Per item:
  - implement;
  - build with `build/b1/build.sh`, and run CPU tests through `build/b1/build.sh --run ...`;
  - check formatting with `build/b1/checkfmt.sh`;
  - a separate Claude reviewer subagent reviews the diff;
  - fix what it finds, then get a re-review.
- **No GPU jobs and no production changes.** The coordinator runs one combined GPU window after I10 and I11 finish.
- Write the GPU check list for the window into `I10-NOTES.md`: correctness first, then speed, with exact commands, and the bench cases that show each port's gain.

## Rules

- Never run `~/projects/_ai.tools` code. `ai-tools/*` docker images are fine.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Do not touch:
  - `tools/exl3_quant/hc/`;
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`.
- Flash-Next and 27B behaviour must not change. List any shared file you touch.
- Do not commit. Keep notes in `plan/inkling2/I10-NOTES.md`.

## Report (English, concise)

- Per commit: present, ported, adapted or rejected, with the reason.
- The NVFP4 result: Fable's advice, and what you built or why you did not.
- The files, the tests and the review findings.
- The GPU check list.
- Open decisions.
