# I8 brief: the combined GPU pass for the Inkling 2 Mini port

Read these first:
- `plan/inkling2/PLAN.md` §3 I8 (Korean)
- `plan/inkling2/I8-CHECKLIST.md`, the master list
- every stage's NOTES file for the exact commands: `I2-NOTES`, `I4-NOTES`, `I5-NOTES`, `I6A-NOTES`, `I6B-NOTES`, `I7A-NOTES`, `I7B-NOTES`, `I3B-NOTES`
- `AGENTS.md`: the focused-test and timing rules
- `docs/GFX1151-KNOWHOW.md`: the preflight and the timing rules

Branch `ai-tools/port-u4f` at HEAD. Do not build during GPU timing: build everything first, then start the window.

## How to run the window

Copy the pattern of `build/b1/pass-20261121v34/window.sh` into a new directory `build/b1/pass-20261129ink/`:

- Wait until production is ready and has been idle for 300 s.
- Run `llm stop` and confirm that no `gufo*` GPU container is left.
- Install an EXIT trap that **always** restores production with `llm start`, waits for ready, removes the experiment container and resets `vm.compaction_proactiveness`.
- Run `tools/bench/host_preflight.sh` and record the result.
- Run each GPU job through `tools/docker/gpu-run.sh --build-dir build/b1` with the model mounts (`~/projects/models/llm/inkling-2-mini-gufo`, `inkling-2-mini-unsloth`, `~/projects/models/eval/inkling2`, plus the Flash-Next and 27B models for the regression part).
- Write each job's rc and a short summary into `window.log`.
- Run the window as one background script. Wait on its PID or an rc file. Never use `pgrep -f` wait loops.
- Production may be down for at most about 4 h in one window. If more is needed, split it into two windows with production restored in between.

## Order (correctness base first; stop and diagnose on a P1-class failure)

1. Kernel unit tests on the GPU: `inkling2_bf16_test`, `inkling2_kvarn_ops_test` (each type), `scratch_arena_gpu_test`, and the existing Qwen and Flash-Next GPU unit tests touched by shared code.
2. Numerics against R-A:
   - `inkling2_oracle` (prefill and `--single`) for our GGUF on the 4 short prompts and the 1.5k/9k long dumps;
   - UD-Q4_K_XL, for context;
   - each KVarN type, on the long dumps.
   - `compare_dumps.py`: record KLD, top-1 agreement and greedy match.
3. Cache:
   - `inkling2_cache_test` (with and without `--dspark`, fp16 and KVarN, our GGUF and UD-Q4);
   - the demand-mapping, copy-on-write and stress checks (I6a §8).
4. Speculative decoding: `inkling2_spec_test` with our BF16 drafter and the unsloth Q8_0 drafter.
5. Server functional tests (`gufo serve llm` on our GGUF, with `--cache-disk`):
   - `tests/functional` suites `cache`, `long-context`, `batch`, `cache-growth`;
   - tools and structured output (`openai_sdk.py --suite tools`, `--suite structured`);
   - the I3b thought→call cases;
   - a `pi_agent.py` replay;
   - an image smoke test with a cached second turn.
   - Use the Inkling sampling preset.
6. Speed:
   - `inkling2_bench`, per the I7a list;
   - a server speed run for decode tok/s, prefill tok/s and TTFT at a few prompt sizes;
   - the I7b A/B items;
   - a `check-kernel-resources` report.
   - Timing is per request and per phase. Never average across requests.
7. Regression of Flash-Next and 27B, because shared code changed in I2, I3b, I6b and I7b:
   - the affected functional suites (`cache`, `long-context`, `batch`, tools and structured) on the candidate binary;
   - a matched speed control against production `runtime-20261127a` for the affected metrics only.
8. Memory coexistence: can Inkling run beside Flash-Next on this 128 GB host, and with what context and KV type? Measure; do not guess.

## Rules

- **Production:** a temporary stop with automatic restore is allowed. Never change the production supervisors, `~/.local/share/gufo/runtime-*` or `llm` config. Never leave production down.
- Never run `~/projects/_ai.tools` code or `ai-tools/*` images. Exception: the existing production supervisor itself runs the `ai-tools/gufo-eval` image, and `llm start` restores it; leave that as is.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Record every measured result, kept or rejected, in `docs/GFX1151-KNOWHOW.md` under a new "2026-11-29 Inkling 2 Mini combined pass" section.
- When something fails:
  - Diagnose it, and fix it where the fix is clear. CPU builds run only between windows.
  - Re-run only the affected checks.
  - A fix needs a separate Claude reviewer subagent to review it before it is accepted.
  - Write unclear failures under "Decision needed" in `plan/inkling2/I8-RESULTS.md`.
- Do not commit. The coordinator commits.
- Decisions to make from measurements, with reasons in I8-RESULTS:
  - D-I5-1: the default KV type.
  - Checkpoint spacing: 2,048 vs 4,096.
  - D7a-1/2/3, D-I6a-1/2, and the I7b A/B items.

## Report (English, concise)

- Pass/fail per checklist section, with the key numbers.
- Decisions taken, and the ones left open.
- Fixes made, and their review.
- Production restore confirmation: the run id and the ready state after each window.
