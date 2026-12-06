# Brief: combined GPU pass 4 (LoRA fast routes, 2026-12-06)

Candidate: `ai-tools/port-u4f` HEAD (25015abcd or later): merges `lora-fast`
(track LF, plan/shared/LORA-FOLLOWUP-BRIEF.md; design and expected costs in
the KNOWHOW top entry) and `c27-adapt-cache` (KNOWHOW "Combined pass 3"
Open paragraph). Base: the pass-3 candidate (778a0cfeb); reuse pass 3's
binary if it is still in `build/merge`'s history, else build 778a0cfeb into
`build/combined4-20261206/p3`. Reuse pass 3's scripts
(`build/combined3-20261206/scripts/`: gpurun.sh, s1b.sh, q4_acc.sh, s4lora,
timing, gen_lora.py, adapters) — copy them to
`build/combined4-20261206/scripts/`, keep raw outputs there.

## Order (never overlap a build with a GPU/model run)
0. `llm stop`. Build the candidate (`gufo` + every test target used below)
   and the base, one build at a time through `build/locked-build.sh`
   (`--parallel 8` is fine once production is stopped and nothing else runs).
   Only after every build finishes, touch `build/GPU_RUN` (trap removes it)
   and start GPU work.
1. Unadapted unchanged: c03 production greedy 10x300, Flash-Next GGUF (fng),
   27B + DFlash2 (abliteration off/on), Qwen4 logits/NLL/MTP==AR — identical
   to pass 3. kerncmp for the shared LoRA code objects and 27B prefill_fp16.
   Any difference: diagnose (the side-stream hazard fix in
   `executor_dense.cpp` is the expected suspect) and fix.
2. LF GPU checks, exactly as the LF hand-back lists them (in the KNOWHOW LF
   entry): `qwen4exp.lora_ops`; `qwen4exp_lora_model_test` on Qwen4 GGUF
   plain and `--draft mtp`, with `--prompt-tokens 1100` so
   `WmmaAdaptedExperts` runs; EXL3 c03 `--no-reference`; 
   `qwen27b_lora_model_test` (FP16-prefill lines must not skip);
   `inkling2_lora_model_test` (shared kernels changed). Plus full
   `ctest -L gpu`.
3. C27 repro: `tests/functional/lora_cache_identity.py` per its docstring
   (command in KNOWHOW pass-3 Open paragraph), on 27B with the synthetic
   head+attn adapter, `--sessions 4`. Pass = `LORA CACHE IDENTITY OK`.
4. Real adapter regression: Qwen4 multilingual LoRA leakage + mixed
   sessions, equal to pass 3 (or explain bit changes: adapted output may
   change by the LF design; leakage counts must not get worse).
5. c03 functional suites (15) + publication_wait.
6. Timing (TIMING_WINDOW + host_preflight, nothing else running), 2 rounds
   alternated: unadapted candidate vs base for c03 MTP, Qwen4 AR/MTP, 27B
   DFlash2 (must not lose); adapted vs unadapted on the candidate: Qwen4
   AR/MTP with the all-projection r16 and the real head LoRA, 27B head+attn
   r16, `-p 2048 -n 128 -d 0,8192 -r 2`. Compare with pass 3's adapted
   numbers (prefill 517, AR 25.8, MTP 59.5; 27B -26 %/-13 %).
7. Profile the adapted Qwen4 prefill and decode (tools/prof/prof.py or a
   rocprofv3 kernel trace) and list the top remaining adapted costs, for the
   next step (epilogue-fused deltas, batched shrink across same-input
   matrices, F16 hooks for FfnHalfMix/SsmHalfMixer).
8. KNOWHOW entry "Combined pass 4" with every result; commit. Fix real bugs
   (with tests and a second Claude-subagent review). `llm start` at the end,
   confirm ready.

## Rules
Never `pgrep -f`/`pkill -f` or kill by a pattern matching your own shell.
Never modify `~/.local/share/gufo`. One GPU process at a time. Single-line
Conventional Commits with the attribution lines; never push. Hand back:
check table with numbers, timing table, profile top list, bugs fixed, open
items; if handing back early, say exactly what still runs and never leave
TIMING_WINDOW or GPU_RUN behind.
