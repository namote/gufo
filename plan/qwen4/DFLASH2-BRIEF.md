# Brief: DFlash2 drafter for Qwen4-35B-A3B (2026-12-05)

User idea (2026-12-05): Qwen4 MTP gains only ~1.38x (AR 58.4 -> MTP 80.9
tok/s tg128) against ~1.6x on Flash-Next c03; try a DFlash2 or DSpark
drafter for Qwen4. No public DSpark drafter exists for Qwen4 (DSpark paper
covers Qwen3/Gemma4; Inkling 2 only). A DFlash2 drafter does:

- `RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21` BF16 safetensors (395M params,
  5 causal GQA sliding-window layers, hidden 2048, 16q/2kv heads x 128,
  block 8 = anchor + 7 proposals, target taps at layers [19,23,27,31,35],
  selector rank 256 top-k 16, conv kernel 2 group 16, mask token 248077, no
  own embedding: uses the target's embedding and head). Card: greedy
  acceptance length (tokens per verify step) 4.66 pooled over six suites
  (GSM8K 5.80, HumanEval 4.93, MT-Bench 3.01) with thinking on, SGLang on GB300.
- `dzannotti/Qwen4-35B-A3B-DFlash2-GGUF@cfeef247` Q8_0 GGUF (431 MB) for
  strix-llama.cpp.
- Local: `/home/m2on/projects/models/llm/qwen4-35b-a3b-dflash2/{bf16,gguf}`
  with SOURCE.txt and SHA256SUMS.

Ours: MTP own block accepts ~56 of 97 drafts (KNOWHOW "Qwen4-35B-A3B MTP and
decode against upstream"), i.e. well under 2 tokens per verify.

## Task
1. Read the existing DFlash2 implementation for Qwen 27B
   (`src/models/qwen/dflash_*`, `src/models/qwen/hip/dflash/`,
   `src/models/qwen/hip/kernels/dflash_kernels.hpp`,
   `src/models/qwen/speculative/`, the DFlash runner in
   `src/cli/serve/inference_backend.cpp`) and the KNOWHOW DFlash2 entries.
   Compare its architecture against this drafter's config (selector, conv,
   sliding window, taps, mask token, block 8). List what differs.
2. Design the port so the drafter and its verify loop are shared, not copied:
   the draft model, its kernels and the acceptance logic become model-neutral
   (taps and target embedding/head supplied by the target engine through an
   interface); qwen4exp supplies taps from its HC/DeltaNet trunk (decide what
   a "layer hidden state" tap means with HC streams: check the SGLang
   `radixark/sglang-day0-qwen4@e5465283` capture code — fetch only that file
   via the GitHub web/raw URL — and match it exactly) and block verification of
   8 tokens with DeltaNet state rollback (reuse the MTP verify/checkpoint
   machinery qwen4exp already has).
3. Implement: loader for both the BF16 safetensors and the Q8_0 GGUF, the
   qwen4exp target side, `--speculative dflash --dflash-model <path>` for
   Qwen4 on serve/prompt/bench (same options as 27B, one canonical name),
   greedy and sampled verification, KV/rollback, batch (several sessions).
4. Tests: CPU reference for the draft forward on a tiny synthetic drafter;
   GPU tests written, not run: draft forward vs CPU F32 reference on the real
   drafter, DFlash greedy == AR greedy on Qwen4, mixed batch.

## Rules
Production is running (~100 GB of 121 GB): build ONLY through
`/home/m2on/projects/gufo/build/locked-build.sh` with `--parallel 8`; no GPU,
no `llm` commands, no model loads (the lead runs every GPU check in one
combined pass: greedy equality, acceptance length on the KNOWHOW prompt sets,
tg128 vs MTP at d0/d8192, and on real chat prompts). Other agents are
editing the serving scheduler (fork-cache fix), moving shared code to
src/kernels/rocm and src/core, and building src/core/adapt + LoRA hooks in
qwen4exp: keep your edits to DFlash code, the qwen4exp target-side tap/verify
interface and CLI options; the lead merges. Second Claude-subagent review per
item, verify findings first. check-format must pass. Single-line Conventional
Commits with the attribution lines; never push. Never pgrep -f / pkill -f.
Hand back: branch, commits, architecture differences found, what works, GPU
tests and exact commands for the lead, open risks.
