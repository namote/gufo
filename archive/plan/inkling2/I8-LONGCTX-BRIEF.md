# I8 fix brief: long-context divergence from the official code

## Symptom (I8 window 1–2, `build/b1/pass-20261129ink/num_scores.json`)

- Short prompts (43–55 tokens): our engine vs R-A mean KL 0.003–0.005, top-1 95–98 %.
- Long dumps (`long1k5` 1,476 tokens, `long9k` 9,176 tokens): mean KL 0.11–0.14, p99 KL 2–4, max KL 11–14, top-1 ≈ 88 %.
- UD-Q4_K_XL gives almost the same long-dump numbers as our lossless GGUF. So the weights are not the cause: something that only acts on long input differs between our engine and R-A. Suspects:
  - the 1,024-row sliding window and its ring indexing;
  - the relative-bias cutoff and bucket math;
  - log scaling τ (length-dependent);
  - the sink;
  - global layers (5, 11, 17, 23) and the 3 loop visits;
  - RoPE or position offsets past 1,024 or 4,096;
  - sconv state across chunks;
  - prefill chunk boundaries (the oracle prefills in 1,024-token chunks: see the "forward 1024 tokens" log lines).
- Prefill (`-pf`) and single-step (`-sg`) give similar numbers, so this is not a decode-only path.
- The reference itself may be wrong at long length. It is our `tools/inkling2/reference.py`, running HF transformers 5.24.1 with the official modeling code at `~/.local/share/inkling2-ref/venv`. Check it as carefully as the engine.

## Goal

Find the root cause, fix it in whichever side is wrong, and show long-dump agreement comparable to the short prompts. A small, steady rise with length can be acceptable if it is explained, for example by BF16 accumulation. A step or a spike at a position boundary is a bug.

## Steps

1. **Per-position profile from the existing outputs.** Do not run new GPU jobs yet.
   - Outputs: `build/b1/pass-20261129ink/num/t-long*.bin` and `q4-long*.bin`.
   - References: `~/projects/models/eval/inkling2/ref/long/*.ra.npz`.
   - Format and tool: `src/models/inkling2/tests/oracle/compare_dumps.py`.
   - Plot or tabulate KL and top-1 per position bucket (for example per 64 tokens). Find where the divergence starts (≈1,024? ≈4,096? the first chunk boundary? gradual?).
2. **Read the code side by side** for whatever the profile points at:
   - the official modeling code (in the HF venv, and in `~/projects/models/llm/inkling-2-mini-official/` if shipped there);
   - our reference script;
   - our engine: `src/models/inkling2/engine.cpp`, `hip/`, `config.cpp`;
   - upstream's Inkling, for how upstream validated long context (`git log upstream/main -- src/models/inkling2`, its tests and docs).
3. If needed, add a cheap CPU-side diagnostic. For example, run the HF reference on a 1,100- or 2,100-token prefix with per-layer hidden dumps, then the engine oracle with matching per-layer dumps (if the oracle supports them), and bisect by layer and visit.
4. Implement the fix, with a CPU test if feasible. Get a separate Claude reviewer subagent to review it, fix what it finds, and have it re-review.
5. List the GPU re-checks: the oracle on all 4 short prompts and both long dumps, for our GGUF, UD-Q4 and each KVarN type, plus `inkling2_spec_test` and `inkling2_bf16_test` if kernels changed. The coordinator schedules the GPU window.

## Rules

- **A combined GPU pass (the I8 agent) is running now and owns the GPU and production windows.** Until `build/b1/pass-20261129ink/w2.rc` exists **and** the I8 agent has reported done (the coordinator will message you), do:
  - no GPU jobs;
  - no CPU builds;
  - no heavy CPU work such as full-vocab KL over 9k positions or HF reference runs.

  Reading code and small scripts are fine. Check for `w2.rc` with `ls`. Do not use `pgrep -f` or `pkill -f`.
- After that, build only with `build/b1/build.sh` and run CPU tests through `build/b1/build.sh --run ...`. Check formatting with `build/b1/checkfmt.sh`.
- No production changes. Never run `~/projects/_ai.tools` code or `ai-tools/*` images. Do not use Codex.
- Do not touch:
  - `tools/exl3_quant/hc/`;
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`;
  - the I8 agent's files under `build/b1/pass-20261129ink/` (read only);
  - the I8 agent's uncommitted edits to `src/models/inkling2/tests/cache/cache_test.cpp`, `tests/kvarn/kvarn_ops_test.cpp`, `src/models/inkling2/CMakeLists.txt` and `tests/models/*/CMakeLists.txt`.
- For a genuinely hard question, you may consult a Fable subagent (Agent tool, model "fable") once.
- Do not commit. Keep notes in `plan/inkling2/I8-LONGCTX-NOTES.md`.

## Report (English, concise)

- The per-position profile.
- The root cause, with evidence.
- The fix and the files it touches.
- The CPU tests and their results.
- The reviewer's findings and their fixes.
- The GPU re-check list.
