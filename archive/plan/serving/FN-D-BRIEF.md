# FN-D brief: fix the pre-existing failures found in the FN-C pass

The user decided this on 2026-11-30: "원래있던 실패라도 문제면 고쳐야되지 않나?" A failure that predates FN-C is still fixed if it is a real problem. If the test is wrong, correct the test.

Read these first:
- `plan/serving/FN-C-NOTES.md`
- `/home/m2on/projects/gufo/build/b1/pass-fnc/window1.log`
- `AGENTS.md`

Work in `/home/m2on/projects/gufo-fnc-all`, the merged FN-C tree: detached at 4105c4b1, with uncommitted, staged changes. Do not disturb the staged FN-C changes. Keep your edits in separate files where you can, and list every file you touch.

**Timing rule:** W2–W4 of the FN-C GPU pass run unattended until about 00:00. They are driven by `build/b1/pass-fnc/run-rest.sh`; each window writes `w2.rc` to `w4.rc` when it ends.
- Until `w4.rc` exists (or `run-rest.log` says it stopped), you may do **no builds and no GPU use**, because CPU builds contaminate GPU timing. Read and edit code only.
- After that, build through `flock /home/m2on/projects/gufo/build/b1/.build.lock <the fnc-all build.sh>` and run CPU tests.
- Then run one short GPU window for the affected functional checks, with the usual `llm stop` / `llm start` EXIT-trap pattern and the preflight. Production must be restored afterwards.

## 1. Cold prefill split depends on disk contents (product bug, fix it)

**Symptom.** The c03 K4V4 + pool functional `thinking-tool-cancel` fails intermittently with "cold interrupted stream did not replay". KNOWHOW lines 629 and 4863 record this too.

**Cause** (found in the FN-C pass):
- A `cache_prompt=false` (reuse=false) request still has its prefill pass shape decided by what is on disk. `Lease::CaptureRefused` → `WithinDiskStep` in `src/cli/serve/component_text_cache.cpp` (near line 4218) splits the pass at the 672 boundary only while nothing is stored there yet.
- KVarN and the pool cannot checkpoint inside a pass (`executor_snapshot.cpp:855`), so the first cold run is 672 + 5 rows and the second is 677. The bits differ, and the sampled token flips.

**Goal.** For the same request and settings, a cold, non-reusing request must give the same output every time, whatever the disk holds.
- Decide the pass split from settings only, for example the disk-step grid, with no lookup of stored entries.
- Or make reuse=false requests skip capture-driven splits entirely.

Pick one and justify it. Then:
- check that cache reuse for normal requests is unchanged, and that no extra prefill happens;
- check other models (27B, Inkling) for the same pattern;
- add a unit test that fails before the fix.

## 2. Other pre-existing failures: classify each, then fix or correct

For each, say whether it is a test bug or a product bug, and fix it.

1. **`mtp_audit` "prefill segmentation" check on c03.** It fails on both base and candidate. Find what it checks and why it fails.
2. **`serve_cli_test`.** It asserts help text that `serve.cpp` does not have. Decide which side is right, then fix the test or the help.
3. **`kernel_resources_test`.** 16 kernels are over budget at 4105c4b1, plus FN-C 9b Change A's kMixFromRes GEMM (256 VGPR, 27 spills).
   - Decide whether the budget table is stale, or whether the kernels really spill.
   - If they really spill, list them with a fix proposal. Do not rewrite hot kernels in this brief without measurements.
4. **`cache_disk_faults_test`.** It fails on a glibc mismatch in the pinned container. Fix the test environment, so the test really runs.
5. **`exl3_quant_tools_test`.** Its patch anchor is missing in `tools/exl3_quant/hc/`. That directory is **off-limits**: do not modify it. Only report what the test expects and why the anchor is gone, then propose.
6. **Functional failures from the I12/I13/I17 passes that still fail on Flash-Next or 27B:**
   - `tool-choice-cache`: 86 or 70 tokens prefilled, against a bound of 16;
   - `cache-edits`: `no_compatible_boundary`.

   Diagnose each, and fix it if it is a product problem.

## Workflow

- Each fix goes: implement, then a separate Claude reviewer subagent, then fix, then re-review.
- During the timing windows: no builds and no GPU.
- Afterwards, run one combined short GPU window for the affected checks only: the c03 K4V4 + pool cache suite, run 3× for determinism, `tool-choice-cache` and `cache-edits` on Flash-Next, and `mtp_audit`. Production must be restored afterwards.
- Record every result in `docs/GFX1151-KNOWHOW.md` and in `plan/serving/FN-D-NOTES.md`.

## Rules

- Never run `~/projects/_ai.tools` code. `ai-tools/*` docker images are fine.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Do not touch:
  - `tools/exl3_quant/hc/`;
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`.
- Port 18741 is not ours.
- Never leave production down. No production install. Do not commit.
- Send `main` a short message when the code fixes are reviewed, and again after the GPU check.

## Report (English, concise)

For each failure:
- its classification;
- the cause;
- the fix;
- the review;
- the test result.

Also report anything left open, and why.
