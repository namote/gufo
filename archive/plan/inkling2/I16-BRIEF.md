# I16 brief: Q8_0 dense, attention and head for Inkling, and the sampling A/B

The user approved both items, 2026-11-29 ("1,2 진행하자~"). This is a quantization the user asked for. It changes weights, so it is decided by measurement and the user.

Read these first:
- `plan/inkling2/I7A-DESIGN.md` §3: the bytes-per-token table (official 5.73 GB/token against 3.85 GB for UD-Q4)
- `plan/inkling2/I9-DESIGN.md` (rooflines), `I12-NOTES.md`
- `src/models/inkling2/draft_precision.hpp` and `dspark_layout.hpp` `QuantizeBf16ToQ8_0`: the existing load-time Q8_0 for the drafter, byte-identical to unsloth's Q8_0 drafter
- `src/models/inkling2/weights.*`, `engine.*`: how UD-Q4's Q8_0 dense/head matrices are dispatched
- `docs/GFX1151-KNOWHOW.md`: the Inkling sections
- `AGENTS.md`

Branch `ai-tools/port-u4f`, HEAD b8a0dbb9.

## Why

Production decodes at 29–30 tok/s at 36–38k context.
- DSpark accepts about 1.6 tokens per round under the official sampling (temperature 1, top_p 1, top_k 0), so it barely beats plain decode (29.8 tok/s at 32k).
- Plain decode is bandwidth-bound: the BF16 dense, attention and head matrices are 3.50 of the 5.73 GB read per token.
- UD-Q4 stores them as Q8_0 and decodes at 46.8 tok/s against our 35.5 tok/s (at 64 tokens).

## Item 2. Q8_0 dense, attention and head at load (CPU work, this agent)

- Add a load-time option that quantizes the BF16 dense/attention matrices (q, gate, k, v, rel, out, sink, conv taps as fits), the controllers if they are on the same path, and the text head to Q8_0. Use the same rule as `QuantizeBf16ToQ8_0`, which is llama.cpp's Q8_0. Then run them on the existing Q8_0 kernels that UD-Q4 already uses.
- Keep layers 20–23 experts on native MXFP8 (already 8-bit) and the NVFP4 experts as they are.
- Prove the quantizer matches unsloth's UD-Q4 tensors byte for byte, where unsloth quantized the same official tensor to Q8_0. Do this as a CPU check, as was done for the drafter.
- Exactness contracts on the new path: batched rows equal the lone decode, verify equals decode, the cache restores bit-exact, and prefill is width-independent. Those are the contracts UD-Q4 already meets on the same kernels; show the tests cover them.
- **Make it an option, not the default.** One canonical long option, for example `--inkling-dense-precision bf16|q8_0` (check the naming against `docs/SERVER.md` and the drafter's option). The user decides the default after the GPU pass.
- Memory: the BF16 copies should not stay resident when Q8_0 is chosen. State the load time and memory.
- If quantizing at load is slow (more than a few seconds), say so. A converter path that writes a separate GGUF is the alternative; do not write one without asking.

## Item 1. Sampling A/B (GPU window only; prepare it here)

Prepare the commands in the notes. The coordinator's window runs them.
- Arms:
  - (a) the official preset: temperature 1, top_p 1, top_k 0;
  - (b) Flash-Next-like: temperature 0.75, top_k 20, top_p 0.95, min_p 0;
  - optionally (c): temperature 0.6, top_k 20.
- Measure, for each arm with DSpark and typical acceptance on, at C1 and C4, on short and ~36k-token coding-agent-like prompts:
  - per-request decode tok/s;
  - accepted tokens per round.
- Combine with item 2: BF16 against Q8_0 dense, for each arm.
- Quality:
  - for Q8_0: oracle KL and top-1 against the f32 and bf16 R-A references on the short prompts, against the BF16 path, with UD-Q4 as context;
  - for each sampling arm: `pi_agent.py` 8/8, the loop gate (seeds 1–4, no repeated lines), and a small answer-quality set. Use the math and code prompts from `~/projects/models/eval/inkling2/` if present, and compare the answers' correctness.

## File ownership

- I13 owns `src/cli/serve/` and the cache code.
- I14 owns `src/models/inkling2/hip/` and `tools/bench/inkling2_nvfp4_moe_bench.hip`.
- You own `weights.*`, `engine.*`, `draft_precision.hpp` / a new `dense_precision.hpp`, the Inkling tests and the options plumbing.

If you need a hip/ change, ask the coordinator. You may need a serve option registration in `src/cli/serve/`; keep it minimal, list it, and tell the coordinator, so I13 knows.

## Workflow

- Build through the shared lock: `flock /home/m2on/projects/gufo/build/b1/.build.lock build/b1/build.sh ...`.
- Run CPU tests through `build/b1/build.sh --run ...`.
- Check formatting with `build/b1/checkfmt.sh` in check mode on your own files only. Never run `--fix` across the tree.
- A separate Claude reviewer subagent reviews the diff. Fix what it finds, then get a re-review.
- **No GPU jobs and no production changes.** Production runs Inkling now.
- Write the GPU check list, with exact commands, into `I16-NOTES.md`.

## Rules

- Never run `~/projects/_ai.tools` code. `ai-tools/*` docker images are fine.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Do not touch:
  - `tools/exl3_quant/hc/`;
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`.
- Do not commit. Keep notes in `plan/inkling2/I16-NOTES.md`.

## Report (English, concise)

- What changed, the files, the tests and the review.
- The byte check against unsloth.
- Load time and memory.
- The GPU check list.
- Open decisions.
