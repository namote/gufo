# Brief: Qwen4 — last gaps to upstream and a long-prompt check

State (HEAD `ceb48ea3`, agent D's report in `docs/GFX1151-KNOWHOW.md` top):
prefill and MTP-mode prefill lead upstream `816c2f8a`; MTP own block tg128
81.0 vs 82.4 (-1.6 %), AR tg128 58.45 vs 58.88 (-0.7 %). Under kernel/API
tracing the steady-state reps match upstream, so the remaining gap is outside
steady-state kernels.

## Items

1. **Long prompts (correctness first).** Upstream `kernels/rocm/batch.cpp`
   `Q8RowsThatFit` splits a batched Q8_0 projection whose rows exceed the
   borrowed Q8 scratch ("the MTP in-pass prefill runs every HC stream of the
   prompt, 4 x 3,297 rows at K = 2048 against a 4,224 x 4,096 scratch"). Our
   `executor_batch.cpp` `QuantizeBatch` fails with "batched projection exceeds
   activation scratch" instead. First reproduce on our build (Qwen4 with MTP,
   own block and sidecar, prompts of about 3,300, 8,000 and 40,000 tokens via
   `gufo prompt -f` and `bench -p 8192`), also Flash-Next c03 with MTP on a
   long prompt. If it fails, port the row split (rows are independent, result
   unchanged) and add a CPU/unit or operator test of the split arithmetic.
2. **Lazy code-object loads.** Ours spreads kernels over ~25 code objects that
   load on first launch (first AR token +18 ms vs upstream 0.4 ms; first MTP
   rep ~10 ms). Warm each code object at executor creation (e.g.
   `hipFuncGetAttributes` on one kernel per kernel translation unit, through
   one registry, not scattered calls). Measure load time and first-request
   latency for both Qwen4 and Flash-Next; this changes no output.
3. **Draft passes.** Ours runs 114 draft passes per rep for 97 verified
   drafts; upstream 101 for 100. Find where the extra passes come from
   (drafts after a rejected position? a width controller overshoot? extra
   catch-up passes?) and the extra candidate/sketch kernels per draft pass
   (65 vs 60 launches). Agent D's rejected policy experiments are in KNOWHOW;
   do not repeat them. Greedy output must stay equal to AR.

## Rules

As `GAP-BRIEF.md` (GPU flock wrapper `scratchpad/gpu_run.sh`, `llm stop` /
`llm start`, no builds while timing, structure rules, Flash-Next output
unchanged, accuracy with `scratchpad/impA/kl.py` vs the w2 refs, KNOWHOW entry
per measured result, single-line Conventional Commits, never push). Agent D's
tools: `scratchpad/impD/` (`prof1.sh`, `esegs.py`, `cmpseg.py`, `qb.sh`,
`check.sh`).
