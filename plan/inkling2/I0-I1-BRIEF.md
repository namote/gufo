# I0+I1 brief: official formulas, reference tools, and the official→GGUF converter

Read `plan/inkling2/PLAN.md` first (it is in Korean; §2 lists the facts already verified, §3 I0 and I1 are your scope). Branch `ai-tools/port-u4f`, repo `/home/m2on/projects/gufo`.

## Inputs

- Official checkpoint: `~/projects/models/llm/inkling-2-mini-official/`. `model-00001-of-00001.safetensors` (18.2 GiB) may still be downloading. Check its size against the HF API value and wait for it if needed. The download is resumable with `curl -C -`. `mtp.safetensors`, `config.json`, `hf_quant_config.json`, tokenizer files and `chat_template.jinja` are complete.
- Upstream gufo implementation, for reference only (read it via git, do not check it out over our tree):
  - `git show upstream/main:src/models/inkling2/...`
  - `upstream/main:docs/internal/models/inkling-2-mini/{README,FORWARD,QUALITY}.md`
  - `upstream/main:src/models/inkling2/THIRD_PARTY.md` (it points at the llama.cpp sources for the `inkling2_loop` layout and DSpark).
- unsloth GGUF for cross-checks: `unsloth/Inkling-2-Mini-GGUF`.
  - Use `Inkling-2-Mini-UD-Q8_K_XL.gguf` (21.3 GB), `mmproj-BF16.gguf` and `dspark-Inkling-2-Mini-Q8_0.gguf`.
  - Pin revision `8078d149286eec7193795413b9e0643da6d11fa1` if it still contains these files.
  - Store them in `~/projects/models/llm/inkling-2-mini-unsloth/`.
  - Header parser example: `/tmp/claude-1000/-home-m2on-projects-gufo/613bb636-fc15-41c5-9fd7-005411dab5fc/scratchpad/ggufhead.py`.

## Tasks

### I0: formulas and reference

1. Get the official `transformers` implementation of `inkling2_loop` (model, NVFP4/MXFP8 dequant, the modelopt/"amax_denominator" weight format, activation quantization `fouroversix_mae`, DSpark/MTP).
   - Create a fresh venv with `uv` outside the repo, at `~/.local/share/inkling2-ref/venv`.
   - Install the transformers version that has `inkling2_loop`, plus CPU torch.
2. Write `plan/inkling2/FORMAT.md` (English) with exact formulas and the source file/line each comes from:
   - NVFP4 dequant: how `weight_scale` (E4M3 per 16), `weight_scale_2`/`outer_scale_denominator` and per-expert `amax` combine. State exactly what the per-expert F32[128] `ffn_*_exps.scale` must hold so ggml's NVFP4 decode, which uses UE4M3 read as `e4m3/2` (see `ggml_hip_ue4m3_to_fp32` in `src/models/qwen38_flash_next/kernels/rocm/mmq/common.hpp`), times that scale reproduces the official value bit-exactly in FP32. If the scale bits must change, say so: that would be lossy.
   - Nibble order and row/column layout of `w13` (gate/up order) and `w2`, versus llama.cpp's `ffn_gate_up_exps`/`ffn_down_exps`.
   - MXFP8 dequant, including how the `[32,32]` weight_block_shape relates to the `[*, 2304, 72]` scale tensor.
   - Activation quantization rules (NVFP4 per-token, MXFP8), so a reference can emulate them.
   - Every non-obvious forward-pass op as the official code computes it: loop controllers, `attn_res`, sconv, relative bias, clips, softcaps, sink, router (`route_scale`, gate bias, softcaps), log scaling, final F32 unembed.
3. Reference tools in `tools/inkling2/` (Python):
   - `reference.py` runs R-A (official weights, BF16/F32 math, no activation quantization) and R-B (R-A plus the official activation quantization). It takes token ids and writes per-position logits, or top-k plus logsumexp, to a `.npz`.
   - **Memory limit:** production Flash-Next keeps about 105 GB of 121 GB in use. Only about 15 GB is free. Do NOT stop production. mmap the safetensors and dequantize only the routed experts per token (or per layer), so peak RSS stays under ~10 GB. Using transformers modules with lazy weights is fine if it fits. If not, write a faithful torch-CPU forward from the official code and check it against transformers on a tiny randomly-initialized config, where transformers itself fits.
   - CPU only, no GPU. Keep thread count ≤ 16.
   - Produce reference dumps for a few short prompts (≤ 64 tokens; use the official chat template). Store them under `~/projects/models/eval/inkling2/ref/` and record the sha256 of the inputs.
   - `compare.py` computes KLD, top-1 agreement and greedy-match length between two dumps.

### I1: converter

4. `tools/inkling2/convert.py`: convert the official safetensors to GGUF in llama.cpp's `inkling2_loop` layout, the same tensor names, shapes and metadata keys the unsloth `8078d149` files use, so the upstream engine reads it.
   - BF16/F32 tensors are copied with the same values.
   - NVFP4 experts: E2M1 nibbles and E4M3 scales stay bit-exact, plus the per-expert F32 scale computed per FORMAT.md.
   - MXFP8 experts are expanded to BF16. This is exact; verify it.
   - Tokenizer, chat template and special tokens come from the official files.
   - Writes to `~/projects/models/llm/inkling-2-mini-gufo/inkling-2-mini-official.gguf`.
5. Also convert:
   - `mtp.safetensors` to a DSpark GGUF in the llama.cpp `dflash` layout the upstream engine reads, at official precision (no Q8_0).
   - The vision tower to an mmproj GGUF (BF16).
6. `tools/inkling2/verify.py`:
   - (a) Re-read our GGUF and compare every tensor with the official values: bits for NVFP4 nibbles and scales, dequantized FP32 equality via the FORMAT.md formula, and BF16 equality for the expanded MXFP8.
   - (b) Compare tensor by tensor with unsloth `UD-Q8_K_XL`, `mmproj-BF16` and DSpark. Report identical / differs (where and why). Where they differ, decide from FORMAT.md which side matches the official formula.
7. Write the sha256 sums and the verify output to `plan/inkling2/I1-RESULTS.md`.

## Rules

- No GPU runs, no model server runs, no production changes. Do not touch `~/.local/share/gufo`, `llm`, or docker.
- Never run anything from `~/projects/_ai.tools` or any `ai-tools/*` docker image. No `pgrep -f`/`pkill -f`.
- Do not touch `tools/exl3_quant/hc/`, `plan/exl3/HC-Q8-CALIBRATION.md`, or untracked `plan/research/*.md`.
- Do not commit. Leave the changes in the working tree, limited to `tools/inkling2/` and `plan/inkling2/`.
- Another agent is porting C++ code (`include/`, `src/ext`, `src/mem` …) at the same time. Do not edit those paths.
- If you are blocked by something genuinely hard (an ambiguous official formula, a scale that cannot be bit-exact), write the question and the evidence into FORMAT.md under "Open questions". Then continue with the rest.

## Report (English, concise)

Formulas found (one line each), tools written, the verify outcome (bit-exact or not, per tensor group), the unsloth comparison outcome, reference dumps produced, open questions, and peak RSS observed.
