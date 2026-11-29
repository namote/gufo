# I9 brief: Inkling speed on the official weights

The user asked for speed work ("속도개선 가자"), 2026-11-29.

Read these first:
- `plan/inkling2/I8-RESULTS.md`: the speed table and D7a-1/D7a-3
- `plan/inkling2/I7A-DESIGN.md`: the exactness contracts §2, the bandwidth math §3/§4.4, D7a-3
- `docs/GFX1151-KNOWHOW.md`: the Inkling sections, WMMA and prefill entries
- `.agents/skills/optimize-kernel/SKILL.md`
- `AGENTS.md`

Branch `ai-tools/port-u4f`, HEAD ff505eca.

## Where we are (I8)

| | Our GGUF | UD-Q4_K_XL |
| --- | --- | --- |
| Prefill, 32k | 610 tok/s | 2,007 tok/s |
| Decode, 64 / 32k | 34.4 / 29.0 tok/s | 43 / 39 tok/s |

Our GGUF stores these parts in BF16:
- layers 20–23 experts: 8.15 GB, expanded from the official MXFP8 (E4M3 values, a UE8M0 scale per 32);
- attention, dense and the head: 3.2 GB, BF16 in the official checkpoint too.

Q4 stores the same parts as Q8_0 (4.33 and 1.67 GB). The layer 0–19 NVFP4 experts are identical in both files. I8 found that the BF16 matrices of layers 20–23 and the head dominate prefill.

## Work items, in order

### A. Native MXFP8 for the layer 20–23 experts (lossless)

- Store the official E4M3 values and UE8M0 scales as they are, in our own GGUF encoding (fork-only is fine): a new tensor type or a value tensor plus a scale tensor, whichever fits the loader best.
- The converter (`tools/inkling2/convert.py`) and `verify.py` must prove the stored bits equal the official checkpoint.
- An E4M3 value times 2^e is exact in BF16 and F32. So the MXFP8 decode, verify and batched GEMV can use **the same F32 FMA order** as today's BF16 kernels (`I7A-DESIGN` §2) and stay **bit-identical** to the current BF16 path. Make that the target and prove it with a CPU or kernel test against the BF16-expanded weights.
- Expected gain: those experts read 4.3 instead of 8.2 GB in total, so a little less per decode step (only the routed experts are read).
- Keep loading the current BF16-expanded GGUF working, or reject it with a clear message. Choose one and say why.

### B. Faster prefill for the BF16 and MXFP8 matrices (D7a-3)

- Add a WMMA prefill path for the BF16 dense/attention/head matrices and the MXFP8 experts.
- Start from `I7A-DESIGN` §2's exact three-term BF16 split (x = hi + mid + lo, three WMMAs per tile, F32 sums). If a cheaper split (one or two terms) keeps quality, measure it in the GPU pass and choose by quality. The user accepts small bit changes when they buy speed and the quality check passes.
- The constraints that must hold:
  - decode, verify, `VerifyBatch`, `DecodeBatch` and `ProposeBatch` keep their bit-exact contracts (they stay on the VALU path);
  - prefill stays **width-independent per token**: the 22-chunking invariance in `inkling2_cache_test` must still pass bit for bit, or explain why it cannot and what replaces it;
  - checkpoints and restores stay exact.
- Check whether prefill computes the 200k-row head for every row. The server needs only the rows it samples. If it computes them all, skip the rest (the oracle may keep full logits behind its own flag).
- Use upstream's Inkling prefill kernels (`git log upstream/main -- src/models/inkling2`) as a reference for tiling.

### C. Drafter at Q8_0 on load (D7a-1, small)

- I8 measured the unsloth Q8_0 drafter at the same acceptance and +4 % (propose 4.5 vs 6.7 ms).
- Quantize our BF16 drafter to Q8_0 at load, with upstream's rule if upstream has one. This changes only proposals: verification stays exact.
- Make it the default only if the GPU pass confirms it.

## Workflow

- Per item:
  - implement;
  - CPU/unit tests through `build/b1/build.sh --run ...`;
  - a separate Claude reviewer subagent reviews the diff;
  - fix what it finds;
  - re-review.

  No per-item GPU timing.
- After A, B and C pass review, run **one** combined GPU window yourself, with the I8 pattern (`build/b1/pass-20261129ink/window*.sh`, `lib.sh`), in a new `build/b1/pass-20261129i9/`.
  - Production may be stopped for this work (the user allowed it). The EXIT trap must still restore it with `llm start` and wait for ready.
  - Run the preflight first. Build nothing during the window.
  - **Correctness first:**
    - oracle numerics on the 4 short prompts against the **float32** R-A refs where they exist (`~/projects/models/eval/inkling2/ref/f32/`) and the bf16 R-A, plus the long dumps (for context only; see `I8-LONGCTX-NOTES.md` §8: long user-turn prose has a KL floor of about 0.1);
    - `inkling2_bf16_test`, `inkling2_spec_test` (with and without the drafter), `inkling2_cache_test` (fp16 and k6v6 with the drafter);
    - a server smoke run with tools.
  - **Then speed:**
    - `inkling2_bench` prefill at 4k/32k/100k, decode at 64/32k, DSpark at 4k/32k;
    - server TTFT at 8k and 33k.
  - Compare against the I8 numbers above. Timing is per request and per phase, never averaged across requests.
  - Diagnose failures, fix them (reviewed), and re-run only the affected checks.
- Record every measurement, kept or rejected, in `docs/GFX1151-KNOWHOW.md` under a new "2026-11-29 Inkling I9 speed" section.

## Rules

- Never run `~/projects/_ai.tools` code or `ai-tools/*` images. Exception: `llm start`/`llm stop` of the existing production supervisor.
- Never change the supervisors, `~/.local/share/gufo/runtime-*` or the `llm` config.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`. Wait on a PID or an rc file.
- Do not touch:
  - `tools/exl3_quant/hc/`;
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`.
- Flash-Next and 27B behaviour must not change. If you edit a shared kernel or header, run their affected GPU unit tests in the window.
- Keep the new GGUF as a new file next to the old one in `~/projects/models/llm/inkling-2-mini-gufo/`. Do not delete the old one.
- For a genuinely hard kernel question, you may consult a Fable subagent (Agent tool, model "fable").
- Do not commit. Keep notes in `plan/inkling2/I9-NOTES.md` and a short design in `plan/inkling2/I9-DESIGN.md`.

## Report (English, concise)

- Per item: what changed, the files, the tests and the review.
- The before/after speed table.
- The quality numbers.
- Production restore confirmation: the run id and ready.
- Open decisions.
