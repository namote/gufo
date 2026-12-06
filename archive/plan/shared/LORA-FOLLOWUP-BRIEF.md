# Brief: LoRA follow-ups after combined pass 3 (2026-12-06)

Base: `ai-tools/port-u4f` at 778a0cfeb. Read KNOWHOW "Combined pass 3" first
(docs/GFX1151-KNOWHOW.md, top) and its evidence in
`build/combined3-20261206/` (scripts, logs).

## Track LF: adapted sessions keep the fast routes (qwen4exp, 27B)
Measured: Qwen4 synthetic all-projection rank-16 adapter takes prefill
3535 -> 517 tok/s, AR decode 58.5 -> 25.8, MTP 80.9 -> 59.5; 27B head+attn r16
prefill -26 %, d8192 decode -13 %. A rank-16 delta reads ~(in+out)*16 values
per matrix, a few percent of the base weight, so the target is: adapted cost
<= ~10 % prefill and <= ~10 % decode for all-projection r16 on Qwen4, and
less on 27B head+attn. Head-only stays at today's 1-3 %.
1. Profile first (tools/prof/prof.py, rocprofv3 trace on the evidence
   scripts) — but GPU runs only in the combined pass (rules below), so start
   from the code: list every route that `route fallbacks for adapted
   sessions` switches off (qwen4exp route_policy / engine, 27B), the fused
   epilogues that hide the matrix output, the per-session serial loops, and
   the per-expert LoRA launch pattern. Write down the expected cost of each.
2. Design: base matrix keeps its fast/fused route; the delta is a separate
   batched shrink (x A^T, all adapted rows of the batch, all sites that share
   the same input in one launch, e.g. q/k/v/gate/up) and expand-add (B) into
   the materialised output before the fused epilogue consumes it. Where a
   fused epilogue never materialises the output, split it only for the
   adapted sessions' rows or add the delta inside the epilogue. Routed
   experts: grouped shrink/expand by expert over the routed token list
   (Punica SGMV style) that reuses the routing sort the base already does.
   Shared rule by shape, not per-model dims; shared kernels stay in
   `src/kernels/rocm/adapt/`.
3. Fix the latent hazard: side-stream write to `staging_.half_src` if
   shared_expert_ff >= 2048 takes the F16 route (pass-3 open item).
4. Test: the merged-weight test band misses a doubled adapter scale; add a
   check that does (e.g. compare the runtime delta direction and magnitude
   against W+sBA at s and 2s, or a scale-sweep linearity check on logits).
5. Unadapted path stays byte-identical (kerncmp for touched device code,
   c03 greedy in the combined pass).

## Track C27: 27B adapted/unadapted cache divergence
Pass 3 served 27B with a synthetic head+attention adapter and once saw a
one-word difference between "mixed" and "alone" after cache reuse; a
7-request rerun did not reproduce it. Find it by reading code: cache
identity for adapted requests on 27B (`gufo-session-adapt-v1`, checkpoint
keys, prefix restore, DFlash drafter history, fork checkpoint sharing,
continuation adapter `RetainRows`), batch split of adapted vs unadapted
sessions, any per-session state (LoRA scope, head delta, abliteration) that
survives a slot reuse or a restore. Look for a path where an adapted request
restores an unadapted checkpoint or a slot keeps a previous session's
adapter. Also check whether greedy can legitimately differ (batch-size
dependent numerics between "mixed" and "alone"); if so, say exactly which
kernel and fix the test criterion instead. Write a deterministic CPU test
where possible; write the GPU repro script for the combined pass
(alternating adapted/unadapted requests with shared prefixes, many rounds).

## Rules (both tracks)
Production is running (~100 GB of 121 GB). No GPU runs, no model loads, no
`llm` commands; the lead runs one combined GPU pass at the end. Build only
through `/home/m2on/projects/gufo/build/locked-build.sh` (one build at a
time) with `--parallel 4`, check `free -g` first. Second Claude-subagent
review per item, verify findings before acting. check-format must pass.
Single-line Conventional Commits with the attribution lines; never push.
Never `pgrep -f`/`pkill -f`. Hand back: branch, commits, design, expected
costs, the GPU checks and exact commands for the combined pass, open risks.
