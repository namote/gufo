# I2+I3 brief: bring the upstream extension layer and the Inkling 2 engine into our fork

Read `plan/inkling2/PLAN.md` first (it is in Korean; §2 "본류 구현" and §3 I2/I3 are your scope; §4 lists the risks). Also read `docs/KV-CACHE.md` (our cache design) and `AGENTS.md`. Branch `ai-tools/port-u4f`, repo `/home/m2on/projects/gufo`.

Our fork split from upstream `gufo-org/gufo` at `c92b19c5` (#850). Upstream later added:
- a public extension API: `include/gufo/ext/` (197 files), `src/ext/` (18), `src/mem/` (13) and `src/sched/` (5);
- `src/models/inkling2/` (76 files), built on that API.

Read upstream via `git show upstream/main:<path>` and `git log upstream/main -- <path>`. Do not merge or rebase. Bring files in by hand or with `git checkout upstream/main -- <path>` for whole new directories only, then adapt them.

## Goal

`gufo` (our fork) loads an `inkling2_loop` GGUF and serves Inkling 2 Mini through our existing server, scheduler and component cache. Flash-Next and 27B behaviour must stay unchanged.

## Steps

### 1. Design first: write `plan/inkling2/I2-DESIGN.md` (English) before you change code

- Find the transitive closure of upstream headers and sources that `src/models/inkling2/` needs (the PLAN lists the direct `gufo/ext/*` includes).
- For each piece, decide one of:
  - (a) copy as is;
  - (b) copy and adapt to our core;
  - (c) implement a thin shim over our existing equivalent;
  - (d) not needed.
- Core decisions to justify:
  - How `ext/adapter` and `component_cache_resources` connect to our `src/cli/serve/component_text_cache.cpp`. Our checkpoints, branch points, rewind points, idle release and the disk persistence queue must apply to Inkling (stage I4 finishes this; make the seam now).
  - How `state_memory` / `mem::StateDeclaration` (demand-mapped session state) fits next to our arenas and ledger. Prefer a design where Flash-Next/27B code paths are untouched, e.g. a new allocator used only by extensions.
  - How the provider is registered in our server (our model selection and `--model` flow) and the scheduler.
  - Build system: CMake targets, `extension.cmake`, `kernel-resources.json`, `tools/ci` checks, and `build/b1/build.sh` targets.
- Keep the boundary as small as possible. If the closure grows past roughly 120 files or forces changes in the Flash-Next/27B paths, stop and write that up in the design as the first item under "Decision needed". Then do the parts that are not blocked.

### 2. Implement I2: the extension layer that `src/models/inkling2` needs

- Builds with `build/b1/build.sh <targets>`.
- Copy the upstream unit tests for the copied pieces and make them pass.
- All existing CPU tests still pass. At minimum: `component_text_cache_test`, `cache_streaming_test`, `cache_tiered_test`, `cache_disk_publication_test`, `text_model_runner_test`, `text_generation_scheduler_test`, and whatever `build/b1` lists for CPU.

### 3. Implement I3: import `src/models/inkling2/`, register it and build it

- Keep `THIRD_PARTY.md` and `LICENSE.inkling2`.
- Weight formats: our target GGUF is a lossless conversion of the official checkpoint, made by a parallel agent (tools/inkling2/convert.py).
  - It uses the same tensor names and layout as unsloth `UD-Q8_K_XL` (rev `8078d149`).
  - NVFP4 experts with an F32[128] `ffn_*_exps.scale` in layers 0–19.
  - **BF16** experts in layers 20–23.
  - BF16 attention/projection matrices and F32 small tensors.
  - DSpark drafter at official precision (BF16 rather than Q8_0; layout per llama.cpp `dflash`).
- Make probe/weights/engine accept these. Where the engine only has Q8_0/K-quant matmul paths for large matrices, add exact BF16 paths: decode GEMV, prefill GEMM, and the grouped MoE for BF16 experts. Use F32 accumulation. Correctness first. Simple kernels are fine, note their speed in the design.
- Keep accepting unsloth `UD-Q4_K_XL` too (upstream's target), so we can compare.
- CPU tests: upstream's inkling2 CPU tests (tokenizer and chat-template goldens, weights_test, probe_test, policy_test) pass in our build.
- GPU tests are **not** run now. Note which GPU tests exist (`inkling2_cache_test`, oracle, bench) and how to run them in the final combined pass.

## Rules

- No GPU runs, no model server runs, no production changes. Do not touch `~/.local/share/gufo`, `llm`, or docker containers other than the `build/b1` build container.
- Build only with `build/b1/build.sh`. Run CPU tests via `build/b1/build.sh --run /build/obj/<path>`. Format with `build/b1/fmt.sh -i` and `build/b1/checkfmt.sh`.
- Never run anything from `~/projects/_ai.tools` or any `ai-tools/*` docker image. No `pgrep -f`/`pkill -f`.
- Do not touch `tools/exl3_quant/hc/`, `plan/exl3/HC-Q8-CALIBRATION.md`, untracked `plan/research/*.md`, `tools/inkling2/`, `plan/inkling2/I0-*`, `plan/inkling2/I1-*` or `plan/inkling2/FORMAT.md` (another agent owns those).
- Do not commit. Leave the diff in the working tree.
- Keep running notes in `plan/inkling2/I2-NOTES.md`: done, in progress, next, and decisions. Another agent can then resume from them if you run out of context.
- When you hit a genuinely hard design question, write it under "Decision needed" in I2-DESIGN.md, with the options and your recommendation, and continue with the unblocked parts.

## Report (English, concise)

- Design summary and the file counts per category (a/b/c/d).
- Files changed or added.
- Build and test results with exact commands.
- What is left for I4 (cache seam), I5 (KVarN slot), the BF16 kernels' status, the GPU tests to run later, and the open decisions.
