# Program: generalize what can be shared (approved 2026-12-05, "다하자")

Sources: `plan/shared/survey/kernels.md`, `plan/shared/survey/host.md`,
`plan/qwen4/CLEANUP-BRIEF.md`, `plan/serving/CLEANUP-BRIEF.md`.
Production rule throughout: Flash-Next c03 device code byte-identical per
`tools/prof/kerncmp.py` (shared kernels keep the mangled names kerncmp
matches, or kerncmp gets a rename map); output-changing merges are measured
and held for the user. Shared device code is header-only templates
instantiated in each model's own translation unit (compile flags differ).

## Stage 0 (running): qwen4exp tracks X and K; then the combined GPU pass
c03 greedy identical, Qwen4 accuracy set, new GPU tests, matched timing.

## Stage 1: Flash-Next against upstream (plan/flash-next/UPSTREAM-MATCH-BRIEF.md)

## Stage G1 (can run beside stage 0; no qwen4exp files)
- Peer isolation in every runner: 27B and DS4 `AdvanceBatch`/decode in
  `src/cli/serve/inference_backend.cpp` fail only the bad lane (the pool side
  is done in track SA).
- 27B fixes from host.md: `RetainRows` must not drain the shared executor
  stream (`qwen/continuation_adapter.cpp`), abliteration disables only the
  fused residual add, not the whole FP16 prefill
  (`qwen/hip/prefill_chunk.cpp`), the missing `progressive_row_admission` /
  `checkpoint_blocks_retained` / `row_guard_rows` flags (check each against
  27B's own snapshot/continuation code before setting it).
- qwen3_asr / qwen3_tts BF16 text-decoder kernels: one shared header
  (identical-expected; kerncmp on both models' objects).
- Batched additive steering: one masked launch per site instead of one per
  slot (`AddBatchSites`) only if it is outside qwen4exp; else defer to G2.

## Stage G2 (after stage 0 merges)
- Pure moves: shared code living under `models/qwen` (W8A8 wave64 template,
  abliteration rows, EXL3 prefill headers, RoPE positions, GPU argmax) to
  `src/kernels/rocm/...`; host helpers (half/bf16/Q8_0 re-encode,
  hipBLASLt wrappers, VMM pages, KV-block retention, width policy).
- Per-session additive layer (`src/core/adapt/`): abliteration + steering +
  multi-LoRA per host.md section 3 (AdaptationSchema, SessionAdaptation,
  AdaptationPool, AfterMatrix/AtSite hooks, route rule by materialised
  outputs, cache identity unchanged without LoRA, `gufo-session-adapt-v1`
  with LoRA). LoRA loader from origin/feat/ds41-experimental b8973ccb0
  (core/lora_adapter); expert deltas weighted per the model's routing order.
  Quality reference: PEFT-merged weights vs runtime delta, on a synthetic
  adapter until the user names real adapters. `--lora name=path[:scale]`,
  request field `lora`.
- First real adapter (user, 2026-12-05): LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA
  @2142e223, at `/home/m2on/projects/models/llm/lora/qwen4-35b-a3b-multilingual-fix/`
  (llama.cpp GGUF LoRA, F16, 2 tensors, plus the PEFT copy). Rank 24,
  alpha 24 (scale 1.0), target `output.weight` (lm_head) only: suppresses
  Hanzi/cross-script leakage in Korean, Japanese, Thai and other Asian
  languages. So the first hook is the output head: the AR head, the MTP
  draft head and its Q4_K draft-vocab prefix must all take the delta (else
  draft acceptance drops), on GGUF and EXL3 heads. Cost about 12 MB read per
  token next to the head. Quality: merged head W + BA (CPU F32 reference)
  vs runtime logits; Korean/Japanese/Thai leakage counts with and without it;
  MTP greedy == AR with it.
- The layer is general-purpose, not built for this adapter (user,
  2026-12-05: "범용으로 만드려고 하는데 저거 하나만 타겟하는거 아닌거 알지?"):
  - every matrix PEFT/llama.cpp LoRA can target: attention q/k/v/o (incl.
    fused QKV), dense FFN gate/up/down (incl. fused gate/up), routed experts
    (per-expert A/B, weighted in each model's routing order), shared expert,
    output head and MTP heads, embeddings; HC/DeltaNet/indexer projections
    where a model has them; GGUF and EXL3 (rotated inputs folded into A);
  - every text model through the AdaptationSchema hooks, qwen4exp first,
    then 27B, DeepSeek V4 Flash, inkling2;
  - several adapters loaded per server, chosen per request, scale per
    request, and stacking more than one adapter on a session;
  - both formats: llama.cpp GGUF LoRA and PEFT safetensors
    (`adapter_config.json` target_modules mapped to tensor names per model).
  - Tests do not rely on the one real adapter: synthetic random adapters for
    each target kind (attention, fused QKV, FFN, routed experts, shared
    expert, head, MTP head, EXL3) checked against the merged-weight F32
    reference, mixed adapters in one batch, stacking, and the no-adapter
    path byte-identical (kerncmp + c03 greedy).
- Cache adapters (three copies) last, with persisted keys pinned by tests.
- Archive `dynamic_draft_vocab.hpp` + test to `plan/archive/deferred/` with a
  note in `plan/upstream-sync2/PLAN.md` (V2-F2).

## Stage G3: device-code merges, one at a time with kerncmp + quality + speed
W8A8 blocked GEMM and tiled Q8 quantizer (qwen vs qwen4exp), KVarN read
(three copies), WMMA causal prefill attention, dense F16 GEMMs.

## Stage G4: output-changing items, decided by correctness then measured gain
User 2026-12-05: "출력은 바뀌어도되 결정은 맞는쪽으로해 ... 더 좋아지는쪽으로".
No approval gate: for each item take the side that matches the independent
reference (F32 CPU reference, the model's official formula, the protocol),
and among correct sides the one that measures better (quality first, then
speed). Measure quality (KL/NLL/top-1, greedy, MTP == AR) and speed before and
after, on every affected profile including c03; record both in KNOWHOW;
report what changed. Never touch the production install.
- DeltaNet decode q/k norm: eps after the full sum, as the reference and
  prefill do (all qwen4exp profiles, c03 included).
- Fused DeltaNet prefill (upstream 137 ms vs ours 293 ms per KNOWHOW): adopt
  if quality holds.
- `bf16_matrices_as_f16` on embedding/head: keep BF16 where F16 measures
  worse against the reference; keep F16 where it is equal and faster.
- Attention dense prefix across formats (GGUF vs EXL3): one rule, the one
  closer to the reference / faster.
- RMSNorm trees, RoPE formulas, router score functions, argmax tie order:
  each model keeps its own official formula; unify only code that computes the
  same math, choosing the more accurate reduction.
- hc_mix_fused Qwen4 merge and the tiled-Q8 helper (dropped in track K for
  byte identity): merge if quality and speed hold.
- Wide-arena row bytes derived from the carve (dropped in track X): adopt,
  measured at long context.
- Serving policy (choose the correct behaviour): no disk checkpoints when the
  device-code hash is empty; drop session count/prefill capacity from the
  Flash-Next cache key if the state bytes do not depend on them (one-time
  cache invalidation); remove the legacy ContinuationCache/DiskStore path if
  no configuration uses it; reject GGUFs missing required keys; accept JPEGs
  libjpeg only warns about; drop the `gufo-server` alias (one canonical name);
  answer queued requests with an error when the GPU is declared lost.
- DeepSeek V4 Flash is deleted (user, 2026-12-05), so the mmq unification
  and the DS4 DSpark/width items are gone.
