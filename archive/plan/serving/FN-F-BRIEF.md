# FN-F brief: close the remaining gaps to upstream, and settle the 9 remaining spills

The user approved this on 2026-11-30 ("응"). Standing rule: ours must be at least as fast as upstream main on every matched metric (memory: never-slower-than-upstream).

Read these first:
- `plan/serving/FN-C-NOTES.md`, `FN-D-NOTES.md`, `FN-E-NOTES.md`
- `/home/m2on/projects/gufo/build/b1/pass-fnc/window2.log`: the matched UD-Q4 results
- the rocprof traces in `build/b1/pass-fnc/prof/`: q4-cand, q4d32k-cand, q4tg-cand, q4k4*-ours and q4k4*-cand; plus the upstream traces from FN-B in `build/b1/pass-20261130fnb/prof/`
- `AGENTS.md`

Base: `/home/m2on/projects/gufo-fnc-all`, the current candidate (FN-C + FN-D + FN-E removal), built as `build/fnc-all`. Work in your own worktree from that state, plus main-tree commit b27bf34c if it is needed.

## A. Remaining losses against upstream b53be212

Matched UD-Q4, from W2 (upstream → cand):

| Metric | Upstream | Cand | Gap |
|---|---|---|---|
| AR tg | 31.1 | 30.6 | −1.6 % |
| multi-ar C1 | 31.1 | 30.5 | −2 % |
| AR pp2048 @ d32768 | 1,667 | 1,595 | −4 % |
| MTP pp @ d32768 | 1,609 | 1,545 | −4 % |
| MTP repetitive tg @ d32768 | 156.8 | 150.7 | −4 % |
| served short decode | 45.4 / 75.7 / 39.6 | 43.9 / 70.3 / 38.8 | −2 to −7 % |
| served 116k decode | 49.6 | 47.6 | −4 % |

Upstream is at parity or ahead on d0 prefill, 128K prefill, MTP d0 prefill, MTP mixed tg, multi-ar C2/C4 and the served long prefill.

For each loss:
- profile-diff cand against upstream, from the existing traces; take new ones only in a window;
- name the cause and fix it.

Known candidates:
- chained/deferred GDN state from #1459 (+1.4 % AR upstream; needs a design review of every reader of the GDN state);
- `IndexerDecodeFusedKernel` (+0.3 %, deep context);
- the attention gap at depth: both the d32k prefill and the decode after long context lose, so compare `WmmaCausalAttentionKernel` and the decode `AttentionKernel` against upstream at d32k/116k, after FN-C item 1;
- served short decode: verify cost per cycle against upstream.

## B. The 9 remaining over-budget kernels

FN-D re-based `kernel-resources.json`, so these 9 are what fails:
- KVarN partials rows 7/8, used in production verify;
- SmallBatch Q4_K 6/7;
- HalfPrefill mixed gate-up (27B);
- WmmaCausalAttention;
- others listed in the `kernel_resources_test` output in fnc-all.

FN-E judged them to cost about nothing (spill outside the hot loops, or a single L1 reload) but never measured that.

For each kernel:
- measure the cost with a microbench, the spilling build against a no-spill variant (a smaller tile, launch bounds or a split);
- if it costs anything measurable (beyond noise), fix it;
- if it truly costs nothing, record the evidence and allow it in `kernel-resources.json` with a comment that cites the measurement. The test must pass honestly.

Production paths first: KVarN partials (Flash-Next verify), then the others.

## Timing rules

The FN-D and FN-E GPU windows are running or queued: FN-D is driven by agent a04e251d6056d3857, FN-E by pass-fne/window.sh.
- Until both have finished and production is restored, do static work only: no builds and no GPU. Ask a04e251d6056d3857 when its queue is done.
- Builds go through `flock /home/m2on/projects/gufo/build/b1/.build.lock`.
- Then: implement, separate Claude reviewer, fix, re-review, with CPU tests only.
- Then one combined GPU window, with production restored afterwards, the usual `llm stop` / `llm start` EXIT-trap pattern and the preflight:
  - correctness of the touched paths: unit and op tests; KL if bits change;
  - the W2 matrix A B A B against upstream b53be212 (`/home/m2on/projects/gufo-up-b53be212`, `build/fnb-up/`). Use the UD-Q4 GGUF with `mmproj-BF16.gguf` present for both arms;
  - spill microbenches;
  - MTP acceptance judged over several prompts, not one 128-token greedy reply.

## Rules

- Never run `~/projects/_ai.tools` code. `ai-tools/*` docker images are fine.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Do not touch:
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`.
- Port 18741 is not ours.
- Never leave production down. No production install. Do not commit.
- Notes go in `plan/serving/FN-F-NOTES.md`. Record every measurement in KNOWHOW.
- Message `main` after the static diagnosis, after the reviews, and after the GPU window.

## Report (English, concise)

- The final table: upstream / cand / FN-F, per metric.
- Each fix: its cause and its review.
- The spill table: before and after, with cost or allowance evidence.
- Anything left open, with evidence.
