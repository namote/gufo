# Brief: cross-model duplication survey (read-only stage)

User request 2026-12-05: "우리 일반화 할수 있는건 일반화로 빼고 있는거 맞지?
... 빠른커널도 일반화.. 등등". The cleanups so far generalize inside one
engine (`qwen4exp`) and the serving path. Every model still has its own
kernels and runtime pieces: `src/models/qwen` (Qwen3.x 27B, 45 kernel files),
`qwen4exp` (Flash-Next, Qwen4; 28), `deepseek_v4_flash` (7), `inkling2` (7),
plus `minimax_h3`, `qwen3_tts`, `qwen3_asr`, `embedding_gemma2`,
`qwen_image_21`; `src/core/hip` holds only memory/KV infrastructure. The
llama.cpp mmq code is vendored twice (`deepseek_v4_flash`, `qwen4exp`).
This stage maps what is duplicated and proposes a shared layer; nothing is
edited.

## Find

1. **Kernels and launchers that exist in two or more models** (same math, maybe
   different constants/dims/precision): quantized GEMV/MMQ (incl. the two mmq
   copies and their diffs), WMMA GEMM, RMSNorm and fused norms, activation
   quantizers (Q8/tiled Q8), RoPE/YaRN, softmax/top-k routers, MoE
   gather/scatter/epilogues, attention decode and WMMA prefill, KV writes and
   KVarN quantize/read, GDN/DeltaNet and SSM conv, sampling/argmax heads, MTP
   draft heads, embeddings. For each: the files per model, how they differ
   (constants only vs semantics), which one is fastest per the KNOWHOW record
   (`docs/GFX1151-KNOWHOW.md`), and the shape rule that would select it.
2. **Host concepts duplicated across engines:** route/profile tables, scratch
   arenas, upload/re-encode by role, abliteration/steering (qwen and qwen4exp
   both have it), KV pool/session plumbing, MTP policies and cost tables,
   snapshot/continuation adapters, per-lane batch failure handling.
3. **Proposed shared layer:** where it lives (e.g. `src/kernels/rocm/` for
   device ops with shape-rule selection, `src/core/...` for host pieces), the
   interface (shape + format in, route decided once), and the order of
   extraction, smallest risk first. A planned "per-session additive" layer
   (abliteration + steering + multi-LoRA, `y += f_session(x)` after chosen
   matrices) should fit it.
4. **Risk per item**, given the production rule (Flash-Next c03 device code
   byte-identical per `tools/prof/kerncmp.py`): moving a kernel to another
   translation unit can change its code under fast math/IPO (see the note at
   the top of `src/models/qwen4exp/kernels/rocm/kernels_internal.hpp`). Mark
   each item **identical-expected** (pure move, kerncmp should hold),
   **device code** (needs kerncmp + quality/speed), or **output** (held).
   Note which models have quality references/tests to re-check after a move.

## Rules

Read-only: no edits outside your findings file, no builds, no GPU. Other
agents are editing `src/models/qwen4exp/`, `src/cache/`, `src/core/` in
worktrees right now; read the main checkout at HEAD. Write findings to the
file named in your prompt as Markdown with a summary table at the top
(concept, models, difference, proposed home, risk, payoff). Reply with a
five-line summary only.
