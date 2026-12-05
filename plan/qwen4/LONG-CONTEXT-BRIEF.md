# Brief: Qwen4-35B-A3B at 1M context — capacity, KV format, long-prompt check

User question 2026-12-05: "1m 길이로 몇개 올릴수 있어?" Estimate given (not
measured): about 25 GB KV per 1M-token session at FP16, about 14 GB at
kvarn-k8v8 (10 attention layers + MTP, 2 KV heads x 256, plus indexer keys);
with ~34 GiB of weights that is about 3 (FP16) or 5 (k8v8) concurrent full 1M
sessions. Measure it.

## Do

1. **Capacity.** Start `gufo serve` with the Qwen4 UD-Q4_K_XL GGUF and its
   own MTP block (`--mtp-model` = the same file) at 1,048,576 tokens per
   session, FP16 KV and kvarn-k8v8, and find (from the startup log, the
   server's memory report and `hipMemGetInfo`/`rocm-smi`) the per-token KV
   bytes, the pool size the server picks, and how many full 1M sessions fit
   next to weights, scratch and MTP. Compare with the estimate above and the
   production Flash-Next setup (`llm status`: 8 sessions x 262,144, 25 GiB
   kvarn-k8v8 pool). Use a non-production port; production uses 18740.
2. **KV format accuracy.** kvarn-k8v8 (and k4v4 if supported) against FP16
   KV on Qwen4: 5- and 10-token prompt logits vs the F32 references
   (`scratchpad/impA/kl.py`, refs in `build/q4perf/w2-20261204T234802/`), the
   long-text NLL (`gpu_probe --nll`, 3,636 tokens of docs/SERVER.md, as agent
   A did), MTP greedy equal to AR. If a format is not wired for Qwen4, report
   what is missing instead of implementing it.
3. **Long prompts.** Through the server: retrieval (needle in a haystack:
   a unique fact placed at 10 %, 50 % and 90 % depth, ask for it) at about
   128K, 512K and ~1M tokens with the chosen KV format, greedy, thinking off.
   Record prefill time and tok/s, decode tok/s at depth, correctness of the
   answer, and peak memory. Stop at the first failure and diagnose it (crash,
   OOM, wrong answer); fix real bugs with a test.

## Rules

As `plan/qwen4/GAP-BRIEF.md`: one GPU process at a time via the flock
wrapper `scratchpad/gpu_run.sh` (or the pinned container for the server),
`llm stop` before GPU work and `llm start` after (always), never `pgrep -f`/
`pkill -f`, no builds while timing, KNOWHOW entry for every measured result
in the same commit, single-line Conventional Commits, never push,
second-reviewer review of code changes with each finding verified. A large
download is running on the same disk; it does not use the GPU.
