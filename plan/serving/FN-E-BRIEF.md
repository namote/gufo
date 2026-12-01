# FN-E brief: remove register spills in hot GPU kernels

The user approved this on 2026-11-30: "느린 메모리를 쓰는 계산 고치자~". It means: fix the kernels that spill registers to scratch memory.

## Background

`kernel_resources_test` checks every compiled kernel against `tests/.../kernel-resources.json`.
- At 4105c4b1, 16 kernels were over budget.
- FN-C item 9b Change A added a 17th: `DenseF16GEMMKernel<256,128,1,4,2,8,true,...,true>`, the kMixFromRes route, with 256 VGPRs, 27 spills and 64 B scratch.
- The FN-D agent is re-basing that JSON for clang 24 in `/home/m2on/projects/gufo-fnc-all`. Its stale entries are being removed and cold kernels added. It reports that some hot kernels still really spill, with fix proposals. Ask it (SendMessage to `a04e251d6056d3857`) for the list and its proposals before you start. Its notes will be `plan/serving/FN-D-NOTES.md`.

## Goal

For every kernel that really spills on a path production or the benchmarks use, remove the spill or prove it costs nothing:
- Flash-Next GGUF and EXL3 c03;
- Inkling;
- 27B;
- shared kernels.

Keep bits identical where you can. If a fix changes bits, the quality checks decide (KL against the reference).

Options to weigh, chosen per kernel:
- lower the register pressure: a smaller tile, fewer accumulators in flight, `__launch_bounds__` or occupancy hints, or splitting a phase into its own kernel;
- move constant data to LDS or SGPRs;
- recompute instead of keeping a value live;
- for Change A (kMixFromRes), a lower-register tile, or keep the separate up GEMM plus mix where that is faster.

Prioritise by real cost. Use the FN-B and FN-C rocprof traces, in `build/b1/pass-20261130fnb/prof/` and `build/b1/pass-fnc/prof/`, to rank kernels by time on production paths. A spill in a cold kernel matters less.

## Rules on timing

The FN-C GPU windows W2–W4 run unattended until about midnight (`build/b1/pass-fnc/run-rest.sh`; `w4.rc` marks the end). FN-D then runs one short window.
- Until `w4.rc` exists: no builds and no GPU use. Read the code, traces and ISA dumps that already exist, and write the plan and code.
- After that, coordinate with the FN-D agent: builds go through `flock /home/m2on/projects/gufo/build/b1/.build.lock` and run one at a time; GPU windows must not overlap.

## Work

- Work in your own git worktree based on `/home/m2on/projects/gufo-fnc-all`'s current state (staged FN-C plus FN-D edits). Alternatively, coordinate with FN-D and work on disjoint files in fnc-all. Do not clobber either.
- Each kernel change goes: implement, then a separate Claude reviewer subagent, then fix, then re-review.
- Static check per kernel: VGPRs, spills and scratch from the code object, before and after.
- Then one combined GPU window, with production restored afterwards, the usual `llm stop` / `llm start` EXIT-trap pattern and the preflight:
  - the unit and op tests of the touched kernels;
  - the microbench of each kernel, before and after;
  - end-to-end pp/tg on the affected model paths, A B A B against the FN-C candidate;
  - KL where bits change.
- Keep a change only if it is not slower. Revert it otherwise, and record that.
- Update `kernel-resources.json` so the test passes without hiding real spills.

## Rules

- Never run `~/projects/_ai.tools` code. `ai-tools/*` docker images are fine.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Do not touch:
  - `tools/exl3_quant/hc/`;
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`.
- Port 18741 is not ours.
- Never leave production down. No production install. Do not commit.
- Notes go in `plan/serving/FN-E-NOTES.md`. Measurements go in KNOWHOW.
- Send `main` a short message after the plan, after the reviews, and after the GPU window.

## Report (English, concise)

- A table of the kernels: path, time share, VGPR/spill before and after, microbench before and after, and end-to-end effect.
- Bit or KL status.
- Anything left open, and why.
