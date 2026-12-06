# I7a brief: official-precision DSpark and fast BF16 paths for Inkling (D3, D4)

Read first:
- `plan/inkling2/PLAN.md` (Korean);
- `plan/inkling2/I2-DESIGN.md`: D3, D4, and the BF16 notes;
- `plan/inkling2/FORMAT.md`: the DSpark layout and `markov_w2`;
- `plan/inkling2/I1-RESULTS.md`;
- upstream `docs/internal/models/inkling-2-mini/{README,BENCHMARKS,EXPERIMENTS}.md` (via `git show upstream/main:...`);
- `.agents/skills/optimize-kernel/SKILL.md`;
- `docs/GFX1151-KNOWHOW.md`: the parts on WMMA, BF16 and MoE kernels. It is long; search it.

Branch `ai-tools/port-u4f`, HEAD 1f084fc7.

## Background

Our official GGUF (`~/projects/models/llm/inkling-2-mini-gufo/inkling-2-mini-official.gguf`) has:
- BF16 attention, projection and LM-head matrices;
- NVFP4 experts (with per-expert scale) in layers 0–19;
- BF16 experts in layers 20–23.

The upstream engine's fast paths (batched decode, verification, DSpark, `batch_capable()`) need Q8_0 everywhere. With our file it falls back to the generic per-session kernels. Our DSpark file `dspark-inkling-2-mini-official.gguf` has BF16 matrices where the drafter kernels require Q8_0, so `AttachDrafter` refuses it.

## Goal

1. **D4.** DSpark runs with our official-precision drafter. Correctness rule: verification stays exact. The target model's tokens must be what the target alone would produce for greedy or seeded decoding. Drafter precision affects only acceptance.
   - Preferred: BF16 drafter kernels, exact to the official drafter.
   - Allowed only as a documented fallback: converting the drafter matrices to Q8_0 at load time (proposals only).

   Record which one you chose and why.
2. **D3.** `batch_capable()` becomes true for our GGUF. That needs BF16 variants of the fast decode, batched-verify and grouped-MoE paths (`ProjMulti`, `GemvMma`, grouped MoE for the BF16 experts, the BF16 LM head for DSpark).
   - Exactness rule: same math as the generic BF16 path, with exact BF16→F32 conversion and F32 accumulation.
   - Accumulation order may differ from the generic path, which the user accepts if quality holds. Prefer bit-identical where it is cheap.
   - If the fast paths quantize activations to int8 the way the Q8_0 paths do, do NOT do that for the BF16 weights unless it is an explicit, separately documented option that is off by default.
3. NVFP4 layers keep their existing fast path.
4. Keep `UD-Q4_K_XL` working exactly as now.

## Steps

1. Design note `plan/inkling2/I7A-DESIGN.md`:
   - which kernels need BF16 variants;
   - memory and bandwidth math (BF16 experts are about 4× NVFP4);
   - the expected decode cost per token, based on measured gfx1151 ceilings from KNOWHOW;
   - kernel shapes and the WMMA BF16 strategy;
   - the DSpark choice.
2. Implement. Run CPU tests where feasible (shape and plan tests, `weights_test`, `probe_test`, the DSpark loader logic).
   - GPU numerics tests come in I8. Write them now as test code that can run then: oracle dumps against the R-A reference, `inkling2_spec_test` with our drafter, and the bench.
   - List the exact I8 commands.
3. Kernel-resource allowances: note any new scratch or VGPR spills from the compiler output.

## Rules

- No GPU, model or server runs. No production changes.
- Build only with `build/b1/build.sh`. Run CPU tests via `build/b1/build.sh --run ...`. Run `build/b1/checkfmt.sh`.
- Never run `~/projects/_ai.tools` code or `ai-tools/*` images. Do not use Codex. No `pgrep -f`/`pkill -f`.
- Do not touch `tools/exl3_quant/hc/`, `plan/exl3/HC-Q8-CALIBRATION.md`, untracked `plan/research/*.md`, `tools/inkling2/`, `plan/inkling2/FORMAT.md` or `plan/inkling2/I1-RESULTS.md`.
- A parallel agent (I6a) owns:
  - `src/ext/session_state*`;
  - the core memory, cache and ledger code;
  - `src/models/inkling2/cache_adapter*` and `state_layout*`/`state_access*`;
  - the state, borrow and allocation parts of `engine.cpp`.

  Edit only the drafter-attach, kernel-dispatch and plan parts of `engine.cpp`/`weights.cpp`, plus `dspark*`, `hip/dspark*`, `hip/fast*` and new kernel files. Re-read before editing.
- Do not commit. Keep notes in `plan/inkling2/I7A-NOTES.md`.
- For genuinely hard problems (a kernel design dead end, a numerical mismatch you cannot explain), write the question under "Decision needed" and continue.

## Report (English, concise)

Design summary, the DSpark choice, the kernels added, files, tests and results (commands), the expected performance math, the I8 GPU test commands, and open decisions.
