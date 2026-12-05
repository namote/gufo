# Brief: combined GPU pass after the 2026-12-05 cleanups

Candidate: branch `ai-tools/port-u4f` HEAD (qwen4exp tracks P/X/K, serving
SA/SB, stage G1 merged). Baseline: `gufo-base` built at 8d68d88b6 (before all
cleanups), at
`/home/m2on/projects/gufo/.claude/worktrees/agent-ab92c4d8cb61fac5e/build/trackx/bins/gufo-base`
(same pinned toolchain). The DeepSeek removal runs in parallel and touches no
code tested here. This pass also produces the "before" numbers for stage G4
(plan/shared/PROGRAM.md), so keep every raw result.

## Steps

0. Build the candidate (`gufo` and every test target) in the pinned container
   (`tools/docker/pinned_rocm101.py`, see
   `/tmp/claude-1000/s/783930464610/scratchpad/xbuild.sh`). Production is
   already stopped (`llm status`); do not start it until the end. One GPU
   process at a time: write a flock wrapper first. Recreate the KL tool (the
   old scratchpad was wiped): per-position KL(ref || gpu) and top-1/top-5 from
   the logit dumps `tests/models/qwen4exp/gpu_probe.cpp` writes; refs are in
   `build/q4perf/w2-20261204T234802/` (see KNOWHOW "Qwen4 accuracy bring-up").
1. Correctness, candidate vs baseline (no timing yet):
   - Flash-Next c03 EXL3 with its production flags (`llm status` shows them:
     MTP 7 draft tokens, kvarn-k8v8, 8 sessions x 262144, 25 GiB pool,
     q8-calibrated HC): greedy outputs on a fixed prompt set (Korean, English,
     code, tool call, long ~8K) must be byte-identical to the baseline (all
     changes for c03 were meant to be host-only or byte-identical device code).
   - Flash-Next GGUF UD-Q4_K_XL (`models/llm/qwen-3.8-flash-next-ud-q4-k-xl-gguf`,
     shared Q8_0 MTP): greedy identical to the baseline.
   - Qwen4 (`models/llm/qwen4-35b-a3b-unsloth-ud`, own MTP block): 5/10-token
     KL vs F32 refs, top-1, long-text NLL (gpu_probe --nll), MTP greedy == AR;
     compare to KNOWHOW's last values (max KL 0.0061/0.0124, NLL 1.9224).
   - Qwen 27B (`qwen-3.8-27b-ud-q4-k-xl-gguf`, and EXL3 if quick): greedy vs
     baseline with abliteration OFF (must be identical); ON at strength 0 must
     equal OFF; ON (real strength) KL new FP16 prefill vs baseline FP32 path.
   - Any difference: find the first differing commit (per-commit binaries in
     the track worktrees' `build/*/bins`), diagnose, fix with a test.
2. GPU tests: every `ctest -L gpu` test of qwen4exp, qwen27b, qwen3_asr,
   qwen3_tts, cache backing, inference_backend_gpu_test, plus the new ones
   (`qwen4exp_session_test --pool-only`, `qwen4exp_snapshot_test --kvarn-k4/k6/k8`,
   `qwen4exp.launcher_checks_ops`, `qwen4exp.glue_ops`, `hc_mix_ops_test`),
   and `cache_disk_faults_test` with its LD_PRELOAD library built.
3. Serving functional (`tests/functional/`, against a candidate server on a
   non-production port with the c03 production flags): cache, long-context,
   text-cancel, tool streaming with long reasoning, top_logprobs=20 with 8
   concurrent streams and one slow consumer, disconnect after trailing CRLF,
   image_inputs refusals stay 400, cache_concurrency, memory_admission with a
   small pool.
4. Matched timing, candidate vs baseline, after `tools/bench/host_preflight.sh`
   (no builds running): c03 and Qwen4 `bench -p 2048 -n 128 -d 0,8192 -r 2`
   plus MTP. Expect no change; any loss beyond noise is a bug to find.
5. Record every result in `docs/GFX1151-KNOWHOW.md` (one entry "Combined pass
   after the 2026-12-05 cleanups") and commit. Restart production with
   `llm start` at the end and confirm `llm status` is ready.

## Rules
Never `pgrep -f`/`pkill -f`. Never modify `~/.local/share/gufo`. Keep raw
outputs under `build/combined-20261205/` (not /tmp). Fix real bugs with tests
and a second Claude-subagent review; single-line Conventional Commits with the
attribution lines; never push. Hand back: a table of every check (pass/fail,
numbers), bugs found and fixed, and the baseline numbers stage G4 will compare
against.
