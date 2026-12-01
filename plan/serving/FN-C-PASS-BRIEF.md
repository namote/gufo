# FN-C pass brief: merge check and the combined GPU pass

The user approved FN-C on 2026-11-30 (`plan/serving/FN-C-BRIEF.md`). Every implementation item is done and has been approved by a separate Claude reviewer.

Read these first:
- `plan/serving/FN-C-BRIEF.md`: the goal and the items
- `plan/serving/FN-C-NOTES.md`: each item's change, its review and the files
- `plan/serving/FN-MATCHED-BENCH-NOTES.md`: the FN-B baseline numbers and method
- `/home/m2on/projects/gufo/build/b1/pass-fnc/RUNBOOK.md`, `run-all.sh`, `BUILD-LIST.txt`. The RUNBOOK lists the coverage gaps.
- `docs/GFX1151-KNOWHOW.md`: the preflight and timing rules, and the "2026-11-30 Flash-Next against upstream main" section
- `AGENTS.md`

## State at hand-over

- The four item worktrees are merged into `/home/m2on/projects/gufo-fnc-all`, detached at 4105c4b1 with uncommitted changes.
- `MERGE.md` may be missing. If so, compare the merged tree against the four worktrees (`gufo-fnc-gguf`, `gufo-fnc-cache`, `gufo-fnc-load`, `gufo-fnc-exl3`) and confirm each item's diff is present and correct.
- The build `build/fnc-all` (`./build.sh` under `build/b1/.build.lock`, log `build2.log`) was running at hand-over. Wait on it; do not start a second one.
- A test-only session_test for item 5c's cancelled-pass state was being written in `gufo-fnc-gguf`. Bring it into fnc-all if it is finished; if it is not, write it.
- Upstream b53be212 is built in `/home/m2on/projects/gufo-up-b53be212` (`build/fnb-up/`).
- Production runs Flash-Next on `runtime-20261130a`, c03, 4 sessions, K4V4, a 30 GB pool, and `--hc-mode` fp16 (the default). It is controlled with `llm`.

## Do

1. Build, then run the CPU and unit tests listed in BUILD-LIST/RUNBOOK on fnc-all. Fix any merge breakage, with a separate Claude reviewer.
2. Run `run-all.sh`, about 4 windows and 7.6 h:
   - production restored between windows, using the `llm stop` / `llm start` EXIT-trap pattern;
   - the preflight;
   - no CPU builds during a window;
   - wait on PIDs or rc files.

   The windows:
   - W1: correctness. Flash-Next unit, cache and spec tests; oracle/KL on UD-Q4 and c03, because items 2 and 9b change bits; functional `cache` and `long-context`; `pi_agent.py` 8/8; the loop gate.
   - W2: the FN-B UD-Q4 matrix, A B A B against b53be212. It includes multi-ar C1/C2/C4 on ours, with disk on and off (item 8).
   - W3: c03 and the production config:
     - pp, tg and MTP;
     - the served path;
     - the 116k prompt, wide against narrow (item 4), plus a short request arriving mid-prompt (its TTFT);
     - `--exl3-folded-bytes` on against off (item 9).
   - W4: `--hc-mode fp16` against `q8-calibrated` on the production config. Measure speed (C1 short, the 116k prompt, C4) and quality (fixed-corpus KL/NLL, `pi_agent.py`, the loop gate).
3. Diagnose failures, fix them with a reviewer, and rerun only the affected checks in a later window.
   - If any matched metric is still below upstream beyond 5 % and 10 ms, repeating in both alternations, say why with a profile.
   - The open item "chained/deferred GDN state" (+1.4 % AR upstream) is the next candidate. Propose it; do not implement it in this pass.
4. Record every number in KNOWHOW, under a section "2026-11-30/12-01 Flash-Next FN-C pass", and in `plan/serving/FN-C-NOTES.md`.

## Rules

- Never run `~/projects/_ai.tools` code. `ai-tools/*` docker images are fine.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Do not touch:
  - `tools/exl3_quant/hc/`;
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`.
- Port 18741 belongs to an unrelated `r11_proxy.py`. Leave it alone and use another port.
- Never leave production down. No production install. Do not commit.
- Send the coordinator (`main`) a short message after each window, with its key numbers.

## Report (English, concise)

- Merge and test status.
- Correctness per item.
- The FN-B table: upstream / before (4105c4b1) / after, per request.
- The c03 and production-config table.
- The hc-mode table: speed and quality.
- The wide-pass TTFT effect.
- Remaining losses with causes.
- The production state.
