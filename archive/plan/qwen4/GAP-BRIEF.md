# Brief: close the remaining Qwen4 gap to upstream (prefill 17 %, AR decode 4 %)

Starts after both upstream imports (`IMPORT-BRIEF.md`) were merged; matched
window `build/q4perf/w4-20261205T030454/`, recorded at the top of
`docs/GFX1151-KNOWHOW.md`:

| tok/s | upstream 816c2f8a | ours 2d18ccbd |
| --- | ---: | ---: |
| pp2048 (d0 / d8192 / d32768) | 3408 / 3337 / 3175 | 2831 / 2741 / 2635 |
| tg128 (d0 / d8192 / d32768) | 58.86 / 56.42 / 56.19 | 56.50 / 54.09 / 54.15 |
| MTP own block tg128 | 82.30 | 81.10 |

The gap is flat across depth, so it is not attention. The imports copied
every Qwen4 kernel delta upstream lists; what remains is somewhere we route,
launch or allocate differently.

## Method

1. Profile both binaries on the same prompt with `tools/prof/prof.py`
   (pp2048 prefill, then a tg run), same UD-Q4_K_XL GGUF, FP16 KV. Upstream
   build: `/home/m2on/projects/models/eval/gufo-upstream/build/obj/gufo`
   (source `.../gufo-upstream/source`, run through
   `tools/docker/pinned_rocm101.py run --gpu --build-dir <that build> --source <that source>`).
   Ours: build `build/q4r` (RelWithDebInfo, `configure-args q4r`).
2. Compare per-kernel totals and launch counts per layer type. List every
   kernel where ours spends more, plus kernels upstream runs that we do not
   (and the reverse). Wall span vs GPU busy too (host gaps, syncs, allocs).
3. For each gap: find the cause in code (route not taken for a Qwen4 shape,
   different tile, extra pass, missing fusion, wave mode, compiler flags such
   as iterative ILP scheduling on specific TUs) and fix it in our structure
   (profile kernels in `kernels/rocm/qwen4/`, routes via `route_policy.hpp`
   enums decided once; never a negated profile check; Flash-Next device code
   unchanged — check per-kernel code objects as agent A did with `kerncmp.py`).
4. Keep a fix only if it is measurably faster; record kept and rejected
   results in `docs/GFX1151-KNOWHOW.md` in the same commit.

## Rules

- GPU use: only one GPU process at a time; wrap runs in
  `/tmp/claude-1000/-home-m2on-projects-gufo/df54bf79-1910-4869-a684-e8450cbe6ae4/scratchpad/gpu_run.sh`
  (flock). Stop the production service with `llm stop` before GPU work and
  run `llm start` when you finish (also on failure). Never `pgrep -f`/`pkill -f`.
- Do not build while timing. Quick A/B benches are direction only; the lead
  runs the final preflighted window.
- Accuracy after any change that alters Qwen4 numerics: 5- and 10-token
  prompts at batch 1/5/16 vs the F32 reference dumps
  `build/q4perf/w2-20261204T234802/ref{5,10}.bin` with
  `scratchpad/impA/kl.py GPU.bin REF.bin` (current: max KL 0.026, top-1 4/5
  and 9/10); MTP greedy equal to AR; Flash-Next c03 greedy outputs identical
  (`scratchpad/fn/p_*.txt` vs `out_old_*.txt`, excluding the `[Model Load]` line).
- CPU tests (`qwen4exp.*`), `check-format`, Conventional Commit single-line
  messages, commit on your branch, never push.
