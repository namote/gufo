# Brief: combined GPU pass 2 (2026-12-05 evening)

Candidate: `ai-tools/port-u4f` HEAD (24d9efb93 or later), built in
`build/merge` (already built; rebuild only if HEAD moved). Baseline for
"unchanged" checks: the pass-1 candidate binary is gone, so build
`6d71a2309` (pass 1 candidate + KNOWHOW only) into `build/pass1` with the
pinned container, or reuse `.claude/worktrees/agent-afb39c53d11a62cd6/build/mv/gufo.base`
(76b660713, = pass 1 code + DeepSeek removal). Pass 1 entry in
`docs/GFX1151-KNOWHOW.md` ("Combined pass after the 2026-12-05 cleanups")
has the numbers to compare and its scripts are in
`build/combined-20261205/scripts/` (gpurun.sh lock, kl.py, greedy/probe
clients): reuse them. Production is stopped; restart with `llm start` at the
end only if the lead says so (default: leave it stopped and say so).

New since pass 1: DeepSeek removal; G2 pure moves (shared kernels/host code
moved, kerncmp identical); serving fixes (fork checkpoint sharing, two
functional tests); Qwen4 DFlash-2 drafter (`--speculative dflash2
--dflash-model`); per-session multi-LoRA (output head only, qwen4exp) and
masked AddBatchSites.

## Checks
1. Unchanged paths: c03 production flags greedy 10 prompts and Flash-Next
   GGUF, byte-identical to pass 1 (same prompts as pass 1 `s1/`); 27B
   DFlash2 greedy identical; Qwen4 5/10-token logits identical to pass 1
   dumps, NLL, MTP == AR.
2. GPU tests: everything pass 1 ran, plus `qwen4exp_dflash_test` (with the
   BF16 dir and the Q8_0 GGUF at
   `/home/m2on/projects/models/llm/qwen4-35b-a3b-dflash2/`),
   `qwen_dflash_gpu_test`, `qwen_dflash_noncausal_attention_ops_test`,
   `qwen4exp.lora_ops`, `inference_backend_gpu_test` (fork case must now
   reuse >= 58), the 27B first-request latency (argmax now a separate code
   object).
3. Serving functional: c03 `thinking-tool-cancel` after long-context, tool,
   cache-concurrency and logprobs (the failing order), `tool-streaming`,
   `publication_wait.py`, cache suites.
4. Qwen4 DFlash-2: greedy == AR on the KNOWHOW prompt set; acceptance length
   (accepted tokens per verify) on: the bench filler, real chat prompts
   (Korean, English, code, math) thinking on and off; compare with MTP own
   block on the same prompts. If acceptance is far below the card (greedy
   ~3-5.8 per step on chat/code/math), suspect the tap definition (HC-stream
   mean of the post-layer residual, from strix-llama.cpp): check against
   `dzannotti/Qwen4-35B-A3B-DFlash2-GGUF` README / strix-llama.cpp source
   and SGLang's Qwen4 DFlash capture (radixark/sglang fork), fix, re-measure.
   Both drafter files (BF16, Q8_0).
5. LoRA with the real adapter
   `/home/m2on/projects/models/llm/lora/qwen4-35b-a3b-multilingual-fix/`
   (GGUF and `peft/`): runtime logits vs a CPU F32 merged head (W + scale*BA)
   KL on 5/10-token prompts; Hanzi/cross-script leakage on Korean, Japanese,
   Thai prompts (20+ each, thinking off and on) with and without the adapter
   (count CJK ideographs in non-Chinese answers); MTP == AR with the adapter;
   two sessions mixed (one with, one without) give the same outputs as alone;
   with DFlash-2 + LoRA, check whether the drafter's head takes the LoRA
   (if not, record acceptance impact and fix: the drafter shares the target
   head, so it must apply the same session LoRA).
6. Timing (create `build/TIMING_WINDOW` before, delete after: builds by other
   agents wait on it; run `tools/bench/host_preflight.sh` first): c03 MTP,
   Qwen4 AR / MTP / DFlash-2 (BF16 and Q8_0 drafters) `bench -p 2048 -n 128
   -d 0,8192 -r 2 --temperature 0 --seed 42`, and DFlash-2 vs MTP on real
   chat prompts through `gufo serve` (decode tok/s per request); LoRA on/off
   decode and prefill cost; candidate vs pass-1 numbers for c03/Qwen4 MTP.
7. Record everything in `docs/GFX1151-KNOWHOW.md` (one entry "Combined pass 2")
   and commit. Fix real bugs found (with tests, second Claude-subagent
   review, KNOWHOW); keep raw outputs in `build/combined2-20261205/`.

## Rules
Never `pgrep -f`/`pkill -f`. Never modify `~/.local/share/gufo`. One GPU
process at a time (gpurun.sh). Single-line Conventional Commits with the
attribution lines; never push. Another agent is wiring more LoRA hooks in its
own worktree and builds through `build/locked-build.sh` (waits on
TIMING_WINDOW). Hand back: table of every check, DFlash-2 acceptance and
speed vs MTP, LoRA leakage numbers, bugs fixed, open items.
