# Survey: duplicated device code (kernels and launchers) across models

Read-only survey of HEAD `14c80a5a8` (main checkout), 2026-12-05. Brief items
1 (duplicated kernels), 3 (proposed shared layer) and 4 (risk per item), for
device code in `src/models/*` and `src/core`. Nothing was built or run; every
"same/different" claim below comes from reading or `diff`-ing source.

Risk labels (brief item 4):

- **identical-expected**: a pure move/rename of a header or a template whose
  instantiating translation unit (TU), flags and namespace stay the same.
  `tools/prof/kerncmp.py` should report `RESULT IDENTICAL`.
- **device code**: the compiled code of at least one consumer changes (new
  TU, other flags, merged template body). Needs kerncmp to list exactly what
  changed, and then quality and speed checks.
- **output**: arithmetic differs today, so unifying changes some model's
  output bits. Held unless that model's owner accepts a quality pass.

## Summary table

| # | Concept | Models (files) | Difference | Proposed home | Risk | Payoff |
|---|---|---|---|---|---|---|
| A | Headers already shared but stored under `src/models/qwen/` | qwen4exp includes qwen's `hip/kernels/prefill_quant_gemm.hpp` (wave64 `WKQuantA8BlockedWmmaGEMMKernel`, tiled-Q8 layout), `hip/kernels/abliteration_row.hpp`, `hip/ops/prefill_fp16.hpp`, `hip/ops/exl3_prefill_bucket.hpp`, `vision/rope.hpp` (`DeviceRope`, `RopePosition`); qwen3_tts calls qwen's `LaunchGPUArgmax` via `hip/ops.hpp` | None: one copy, two consumers | `src/kernels/rocm/{w8a8,session,exl3,rope}/` | identical-expected | Correct ownership, and qwen4exp no longer depends on the qwen tree. Small. Do this first |
| B | Qwen3 BF16 text decoder ops | qwen3_asr `hip/text_ops.hip` and qwen3_tts `hip/talker_ops.hip`: QK-norm+RoPE+cache write, residual+RMSNorm to BF16, SwiGLU, BF16 rounding helpers | Same arithmetic and kernel structure; only identifiers differ (`NormalizeAndRotateHead` diff is names only). Both TUs use the same default flags | `src/kernels/rocm/text_bf16/` header | identical-expected if the shared header keeps `__device__` bodies and each model instantiates it in its current TU; otherwise device code | About 500 duplicated lines. The cleanest real dedupe |
| C | Vendored llama.cpp mmq (two copies) | `deepseek_v4_flash/kernels/rocm/mmq/` (DS4) and `qwen4exp/kernels/rocm/mmq/` (QFN) | Same commit `5c0e946`. After renames: `mma` is cosmetic; `mmq.hpp` keeps NVIDIA branches in DS4 and has a `DS4_ROCM_WMMA_MMQ_Y/NCW` `#define` knob vs a QFN `constexpr`; QFN pins `__fmaf_rn(__fmul_rn(C,dA),dB,acc)` in the MMA accumulate; `vecdotq` QFN adds Q5 bit-pack, `q4_K_scale_pair` and `Q4MoeFragment`; **Q8_1 `ds.y`**: DS4 stores `sum(x)` (upstream), QFN stores `d*sum(q)`; DS4 has `round_scaled_q8` (a Clang-24 contraction guard); `mmvq`/`mmid` diverged completely (QFN: custom decode, MoE grouping, Q6_K head, sketch; DS4: upstream `mul_mat_vec_q` + `mm_ids_helper`) | `src/kernels/rocm/ggml/` (one vendored copy plus a policy struct) | output for DS4 (Q8_1 sum, accumulate pin); device code for QFN | Large (about 9k duplicated lines, one import path for upstream fixes). Speed is unknown and needs measuring |
| D | Tiled Q8 activations + blocked W8A8 WMMA GEMM | qwen `prefill_quant_gemm.hip` (`QuantizeActivationToQ8_1Kernel`, fused norm/SwiGLU/SSM-gate quantizers, `W8A8BlockedWmmaGEMMKernel`), qwen4exp `w8a8.hip.cpp` (`QuantizeQ8Tiled[Vec4]`, `W8A8BlockedWmmaGEMMKernel`, `W8A8TailKernel`) | One fork of the same kernel. qwen: fused SwiGLU-quant epilogue, the `#pragma unroll(BK<=2?BK:1)` spill fix, separate LDS arrays. qwen4exp: grouped raster (#933), one LDS plane reused by the epilogue, `__half` HC-down output, a tail kernel. The quantizer formula is the same, but qwen builds without fast-math and qwen4exp with it (`1/d` may become `rcp`) | `src/kernels/rocm/w8a8/` (template plus epilogue policy) | device code for both; output possible for qwen 27B | Medium. The 27B prefill gets grouped raster; qwen4exp gets the spill fix. Must be measured |
| E | KVarN read side (dequant for attention) | qwen `attention_kvarn.hip` (`KvarnDecodePartialsKernel`, `KvarnPackHeadsKernel`), qwen4exp `attention.hip.cpp` (`KvarnLoad8`/`KvarnSource` in `AttentionKernel` and the WMMA prefill), inkling2 `kvarn.hip` (`kvarn_attn_decode`) | The quantizer tile and FWHT are already shared (`src/core/hip/detail/kvarn_device.hpp`). Each model decodes records and inverse-rotates on its own | `src/core/hip/detail/kvarn_device.hpp` (add `KvarnLoad*`) | device code | Medium. One read contract matches the shared write contract |
| F | WMMA causal prefill attention | qwen `attention_wmma.hip`; qwen4exp `attention.hip.cpp` `WmmaCausalAttentionKernel` ("ported from the Qwen 27B route") and its copy `qwen4/wmma_attention.hip.cpp` (`Qwen4WmmaCausalAttentionKernel`, 16 heads) | Same fragment layout and prefetch scheme. qwen4exp adds KVarN, block-table and sparse-mask union, and fixes heads/dim as constants | `src/kernels/rocm/attention/wmma_prefill.hpp` (template over heads, GQA, dim, mask and KV source) | device code | Medium. Removes the intra-qwen4exp copy too |
| G | Decode attention (paged/online/split-K) | qwen `attention_decode*.hip`, `attention_tile.hip`, `attention_batched.hip`; qwen4exp `AttentionKernel` + `AttentionMergeKernel`; inkling2 `attn_decode*` (relative bias); DS4 `attention_decode_mixed*` (MLA-style, compressed/indexed) | Different semantics per model (gate, sparse selection, relative bias, mixed FP8/raw KV). A common core exists only for online softmax and split-K merge | helpers only: `src/kernels/rocm/attention/online_softmax.hpp` | output if bodies merge; helper-only use for new code | Low now |
| H | Dense F16/BF16 WMMA GEMM | qwen4exp `dense_gemm.hip.cpp` and its copy `qwen4/dense_gemm.hip.cpp` (377 changed lines, epilogue constants); qwen `prefill_fp16.hip` (EXL3 `HalfPrefillGemmKernel`); minimax `dense.hip` and qwen_image `dense.hip` (same lineage: identical `Fragment`/`Load` idiom, `PackDense`); inkling2 `prefill_bf16.hip` `k_bwmma`; DS4 `matmul_f16_*` | Same WMMA 16x16x16 core with different tile/epilogue/packing. Compile flags differ (qwen_image `-O3 -ffp-contract=off`, minimax default with `dit.hip -O2`, inkling2 `-O3`) | `src/kernels/rocm/gemm/wmma_f16.hpp` (core + epilogue policy) | device code; output for the image/video models if contraction changes | Medium. Shape-rule tiles are reused |
| I | hipBLASLt wrappers (launchers) | qwen `hipblaslt_gemm.hip`, qwen4exp `runtime/blaslt.*`, DS4 `ds4_rocm_hipblaslt.hip.hpp`, embedding_gemma2 `hip/blas.cpp`, qwen_image `hip/blas.cpp` | Host code. Plan caching differs (core `hipblaslt_plan_database` is used only by qwen) | `src/core/hip/blaslt/` | identical-expected for device code (host-only); output if a model picks other algos | Medium (5 to 1) |
| J | RMSNorm (+residual, +rotate, +quantize, per-head) | every model: qwen `norm.hip`/`prefill_norm.hip`, qwen4exp `embed_norm.hip.cpp`, DS4 `ds4_rocm_norm*.hpp`, inkling2 `kernels.hip`/`fast.hip`, gemma `ops.hip`, minimax x3, qwen3_asr/tts, qwen_image, vision encoders | Same formula. Reduction trees differ (256-wide LDS tree, wave-shuffle then serial, `BlockSum`), as do FMA pins (qwen `__fmaf_rn`), weight form (`w`, BF16 `w`, gamma rows, scaled), I/O dtypes and BF16 rounding points | `src/kernels/rocm/common/reduce.hpp` + `norm.hpp` for new code | output to merge existing ones | Low (small kernels); value is in new models |
| K | RoPE / YaRN | qwen `rope.hip`, `prefill_rope.hip`, `fused.hip` (three copies in one model), qwen4exp `attention_prep.hip.cpp`/`attention_select.hip.cpp` (YaRN, uses qwen's `RopePosition`), DS4 `ds4_rocm_norm_rope.hip.hpp` (ggml-style YaRN), qwen3_asr/tts, minimax, gemma, qwen_image, vision | Angle formulas differ: `1/powf(theta,e)` + `sinf/cosf` (qwen), `powf` + `sincosf` (qwen4exp), `theta_scale^pair` (DS4), BF16-rounded cos/sin (qwen3_*) | `src/kernels/rocm/rope.hpp` (angle policy plus rotate) | output | Low |
| L | MoE router top-k | qwen4exp `RouterTopKKernel`/`RouterTopKTiles` (softmax, top-k, renorm), DS4 `router_select_warp_topk_kernel` (sqrt-softplus + bias), inkling2 `router_k` (sigmoid + bias) | Different score functions. Only the selection loop is common | `src/kernels/rocm/moe/topk.hpp` (score functor) | output | Low |
| M | MoE ids/gather/scatter/combine | qwen4exp `mmq/mmid.hip.cpp` (rank/bounds/scatter), `routed_f16` scatter, `moe_glue` epilogues, `exl3_moe` buckets; DS4 `mmid.hip.cpp` (`mm_ids_helper`), `moe_*sorted_pairs*`, `moe_sum*`; inkling2 `k_hist`/`k_scatter`/`moe_comb_k` | Same job, separate algorithms. Combine order is a numerical contract (KNOWHOW "Preserve assignment sum order") | `src/kernels/rocm/moe/` (ids map + ordered combine) | device code (ids, integer-only); output (combine) | Medium |
| N | Gated DeltaNet / SSM conv | qwen `ssm_recurrence.hip`, `ssm_row_split.hip`, `deltanet_decode.hpp`, `ssm_decode_recurrence.hip`; qwen4exp `recurrent.hip.cpp` (`GdnPrep/GdnDecodeFused/GdnEpilogue`, `SsmConv[4]`) | Same operator, written separately, each pinned to its own model's reference (`GdnPrepKernel`'s pinned butterfly + eps order, FP16 state option). KNOWHOW 5242: upstream's fused `GdnPrefillKernel` was reverted as not byte-identical | `src/kernels/rocm/recurrent/gdn.hpp` | output | Medium (prefill GDN is 293 vs 137 ms upstream), but it needs a quality pass |
| O | Sampling / argmax / draft heads | qwen `sample.hip` (full sampler, speculative), qwen4exp `mtp.hip.cpp` (partial/finish argmax, penalty argmax, candidate tiles), DS4 `spec_row_argmax`, `dspark_markov_*`; inkling2 `dspark.hip` (`k_argmax2`, a separate DSpark drafter), `k_rows_argmax2`, `k_ls_*` | Tie order and penalty semantics differ. DS4 and inkling2 both implement "DSpark" independently | `src/kernels/rocm/sampling/argmax.hpp` (two-stage argmax with explicit tie rule) | output (ties) | Low/medium |
| P | Embedding lookup / dequant rows | qwen `embed.hip`, `prefill_embed.hip`; qwen4exp `EmbedKernel`; DS4 `embed_token[s]_hc`; inkling2 `embed_k`; gemma, minimax, qwen_image | Format sets differ (Q8_0, IQ4_NL re-encoded, BF16, F16) | `src/kernels/rocm/common/dequant_row.hpp` (per GGML block) | device code (exact integer decode, so values should match) | Low |
| Q | Abliteration / per-session additive | qwen `abliteration.hip` + `abliteration_row.hpp`; qwen4exp `abliteration.hip.cpp` (includes qwen's row header) | Row body already shared (see A) | `src/kernels/rocm/session/` | identical-expected (move); device code when extended | High for the planned steering/LoRA layer |
| R | Reduction/WMMA/conversion helpers | `BlockSum`/`wave_sum`/`wsum`/`warp_reduce_*` in gemma, inkling2 (4 files), qwen4exp `kernels_internal.hpp`, both mmq `common`; WMMA fragment typedefs in about 10 files | Same primitives, different reduction shapes | `src/kernels/rocm/common/` | identical-expected only for new code; device code to retrofit | Enabler for the rest |

## 1. Duplicated kernels, family by family

Compile flags matter for every item below, because the same source compiles to
different code under them. As of HEAD:

| Library / TU | HIP flags beyond the preset (RelWithDebInfo) |
|---|---|
| `gufo_core`: qwen 27B kernels, qwen vision, minimax, `src/core/quant/exl3/*.hip`, `snapshot_copy.hip` | none, so no fast-math. Per file: wave64 TUs, `-fno-slp-vectorize` for `prefill_quant_gemm.hip`/`prefill_quant_wave64.hip`, iterative-ILP for `small_batch_quant16_wave64.hip`, `-O2` for minimax `dit.hip` |
| `gufo_qwen4exp`, `gufo_qwen4exp_mmq` | `-O3 -ffast-math -fno-finite-math-only`; `draft_head`/`kvarn_quantize` use `-fno-fast-math -ffp-contract=off`; `w8a8_wave64` uses wave64 |
| `gufo_deepseek_v4_flash`, `gufo_deepseek_v4_flash_mmq` | `-O3 -ffast-math -fno-finite-math-only` (C++ too) |
| `gufo_inkling2_hip` | `-O3` (no fast-math) |
| `gufo_qwen_image_21` | `-O3 -ffp-contract=off` |
| qwen3_asr, qwen3_tts, embedding_gemma2 | none |

The two mmq copies use **identical** flags. qwen's W8A8 template is already
instantiated in qwen4exp's fast-math wave64 TU (`w8a8_wave64.hip.cpp`) with
its own constants. That is the working precedent: **header-only templates
instantiated in each consumer's own TU** inherit the consumer's flags, so the
shared layer should not be one separately compiled library.

### 1.1 Quantized GEMV / MMQ

- **The two vendored mmq copies (C).** `diff` after normalizing the
  `ds4_ggml_hip_`/`DS4_` prefixes, `__shfl_*_sync` and `nv_bfloat16`:
  - `mma.hpp` and `ggml-common.h`: cosmetic (comment block, one `VOLTA` guard).
  - `mmq.hpp` (387 normalized lines): QFN removed the NVIDIA/Turing/Volta
    branches; DS4 keeps them as dead code on gfx1151. DS4 has build-time
    `DS4_ROCM_WMMA_MMQ_Y`/`_NCW` overrides, QFN fixes them as `constexpr`
    (both default to 64/1). QFN pins the WMMA accumulate as
    `acc = __fmaf_rn(__fmul_rn(C, dA), dB, acc)`; DS4 has `+= C*dA*dB`, which
    fast-math may reassociate. QFN takes the stream-k pool per stream
    (`qfn_pool_for_stream`), DS4 from the context.
  - `vecdotq.hpp` (78 lines): QFN rewrote the Q5 high-bit unpack with a
    multiply trick, factored `q4_K_scale_pair`, and adds `Q4MoeFragment` for
    its MoE decode. These are integer-exact rewrites, so values should match
    and the code changes.
  - `quantize`: **semantic difference.** QFN `quantize_q8_1` stores
    `ds = (d, d*sum(q))` (comment: avoids a min-term rounding bias for
    Q4_1/Q5_1/Q4_K/Q5_K). DS4 stores upstream's `(d, sum(x))`. DS4 also adds
    `round_scaled_q8` (pins the pre-Clang-24 contraction of `roundf(x*s)`),
    plus FP4 quantizers. QFN adds `quantize_q8_1_by_expert`.
  - `mmvq`/`mmid`: no longer the same code. DS4 keeps upstream
    `mul_mat_vec_q`/`mm_ids_helper`. QFN replaced them with its own decode
    kernels (`mul_mat_q8_decode_batch`, `group_moe_slots`,
    `group_moe_batch_split`, the Q6_K dense head, sketch/rescore) and a
    rank/bounds/scatter ids builder. `moe_wave32.hip.cpp` is QFN-only
    (identical to upstream gufo's, KNOWHOW line 246).
  - Fastest: no recorded A/B between the two copies. KNOWHOW line 246
    records QFN decode MoE paths equal to upstream gufo, and the by-expert
    down route measured not faster and rejected.
  - Shape rule: QFN's routes are already shape rules in
    `route_policy.hpp` (`kWideBatchTuned`, `kRoutedDownByExpertK`, mmq
    tiles M ≥ 256 and K % 32 == 0). DS4 chooses inside
    `ds4_rocm_matmul`/`moe_launch`.
- **Model-private quantized GEMVs that duplicate mmq's job.**
  - DS4: `ds4_rocm_q8_decode.hip.hpp` (12 Q8_0 preq GEMVs),
    `ds4_rocm_q8.hip.hpp`, `ds4_rocm_iq2_gate`/`q2_down`, and the large
    `ds4_rocm_moe.hip.hpp` (about 50 MoE GEMV variants by format and tile).
  - qwen: `gemv.hip`, `gemv_quant.hip`, `small_batch_gemm.hpp`,
    `small_batch_wave64.hip`, `small_batch_quant16_wave64.hip`,
    `BatchedQuantGEMVKernel`.
  - qwen4exp: `small_gemm.hip.cpp`, `HcDownSiluQ8Kernel` (re-implements mmq's
    `qfn_q8_hc_down_kernel` row arithmetic).
  - inkling2: `fast.hip` `k_g128`/`k_gu128`/`k_gemm4`, `fast_bf16.hip` `k_bgemv`.
  - These share the "Q8_0 weight · Q8_1 activation, dp4a/sudot4, wave
    butterfly" core but differ in tile, prefetch depth, wave size and the
    rounding point of products. Treat them as **output** to merge.
- **EXL3 GEMV**: already shared (`src/core/quant/exl3/gemv.hip`,
  `src/core/hip/detail/exl3_gemv.hpp`, used by qwen and qwen4exp). Not a
  duplicate.

### 1.2 W8A8 WMMA GEMM and tiled Q8 activations (D)

- One kernel, forked. Header diff of `W8A8BlockedWmmaGEMMKernel` between
  qwen `prefill_quant_gemm.hip:505` and qwen4exp `w8a8.hip.cpp:214`:
  - **qwen4exp** adds `GroupedRasterTile` (upstream #933) with a
    `kRowsFastest` option, a single LDS plane reused by a 16 KB transposing
    epilogue, and `__half` output for HC down.
  - **qwen** keeps the fused SwiGLU-Q8 epilogue (`FusedSwiGluQuant`,
    `StoreActivationSum`) and the Clang-23 spill guard
    `#pragma unroll(BK <= 2 ? BK : 1)`. It also reads token-tile operands
    inside the j loop (a 36-VGPR saving).
- Activation quantizers: qwen `QuantizeActivationToQ8_1Kernel` and the fused
  norm/SwiGLU/SSM-gate variants vs qwen4exp `QuantizeQ8Tiled[Vec4]Kernel`.
  - Same formula (`d = amax/127`, `q = roundf(x * (1/d))`) and same tile
    layout (`kQ8ActTileTokens`, `kQ8ActScaleOffset`).
  - qwen4exp's is compiled with fast-math (`1/d` may become an
    approximate reciprocal), qwen's without.
- Fastest: KNOWHOW line 156 has `W8A8BlockedWmma<64,128>` at 47.0 vs 29.4 in
  the Qwen4 import table. The opt-c163 comment records 58% of the
  55 TOPS int8 ceiling for qwen's tiling. Grouped raster is an upstream
  import on qwen4exp with no 27B measurement.
- Shape rule: `route::HcDownF16Tiles` (rows % 64 == 0, K % 32 == 0),
  `kWave64OutProjections`, and qwen's `gemm_route` (see
  `tests/models/qwen/gemm_route_test.cpp`).

### 1.3 Dense F16/BF16 WMMA GEMM (H)

- In qwen4exp, `dense_gemm.hip.cpp` and `qwen4/dense_gemm.hip.cpp` are a
  deliberate copy (377 changed lines; Qwen4 epilogue constants, renamed
  `Qwen4…`). The copy follows `qwen4/README.md`'s TU-isolation rule. The
  instance tables in `route_policy.hpp` (`kWmmaPrefills`, QKV epilogue
  `{24,2,256,64}`/`{16,2,256,64}`, SSM conv 10240/8192) already express the
  difference as data, so a template over `(heads, kv, dim, channels)`
  replaces both.
- minimax `dense.hip` and qwen_image `dense.hip` share lineage: the same
  `Fragment`/`Accumulator`/`Load` helpers and `PackDense`, 461 changed lines.
  Different flags (qwen_image `-ffp-contract=off`).
- inkling2 `k_bwmma`, qwen `HalfPrefillGemmKernel` (EXL3 fused-decode prefill)
  and DS4 `matmul_f16_*` are separate implementations of the same WMMA core.

### 1.4 Attention (F, G)

- WMMA causal prefill: qwen `attention_wmma.hip` was ported into qwen4exp
  (`attention.hip.cpp:573` says so) and then copied again into
  `qwen4/wmma_attention.hip.cpp` for 16 heads.
  - Same fragment mapping, V-transpose and next-tile prefetch.
  - qwen4exp adds KVarN sources, block tables, sparse union masks and packed
    sparse windows.
  - Fastest: KNOWHOW line 238 (Qwen4 import) shows -9%/-15% prefill without
    the 16-head WMMA attention.
- Non-causal / encoder WMMA attention, independently written in each model:
  gemma `WmmaAttentionKernel`, minimax `WmmaAttention` (CK-derived softmax
  order), qwen_image `FusedAttention`, qwen vision `AttentionRows`,
  qwen3_asr `SegmentedSelfAttentionKernel`, qwen3_tts
  `SlidingCausalAttentionKernel`, and DS4 `attention_mixed_heads32_wmma`.
- Decode attention: semantics differ per model (qwen gate + split-K wave64
  verify; qwen4exp selected blocks + KVarN; inkling2 relative bias; DS4
  compressed/indexed mixed KV). The common pieces are the online-softmax
  update and the split-K merge, and KNOWHOW requires keeping each partial's
  original final addition.

### 1.5 KV writes and KVarN (E)

- Quantize: already shared (`kvarn_device.hpp` `KvarnQuantizeTile`,
  `Fwht256`, two-sum helpers). It is used by qwen `KvarnQuantizeKernel`,
  qwen4exp `KvarnQuantizeGroups/BoundaryKernel` and inkling2
  `kvarn_flush`/`kvarn_store`.
- Read/dequant: three implementations (qwen `KvarnDecodePartialsKernel` +
  `KvarnPackHeadsKernel`, qwen4exp `KvarnLoad8`/`KvarnSource`, inkling2
  `kvarn_attn_decode`).
- Plain KV writes: qwen `WriteKVCache[Ptr]Kernel`,
  `WriteBatchedKVCacheKernel`, fused into `FusedQKNormRoPEKvWriteKernel`;
  qwen4exp `StoreKvKernel`; DS4 `store_raw_kv_batch_kernel`,
  `fp8_kv_quantize_kernel`; inkling2 `k_kv_write`/`k_kv_conv_write`. These are
  layout-specific (block tables vs contiguous) and not worth merging except
  through a common block-table addressing helper (`kv_block_table.hpp` is
  already in core).

### 1.6 Norms, RoPE, activations, reductions (J, K, R)

- RMSNorm exists in every model. Three different reduction trees are in use:
  - qwen/DS4/qwen3_asr: a 256-wide LDS tree.
  - inkling2: wave shuffle, then a serial sum over waves.
  - qwen4exp/gemma: `BlockSum`.
  qwen's cached variant pins `__fmaf_rn(val,val,sum)`. Merging any two
  changes bits; see KNOWHOW "Make FMA association explicit".
- RoPE: four angle formulas (see table K). qwen alone has three RoPE copies
  (`rope.hip`, `prefill_rope.hip`, `fused.hip`) with the same
  `1/powf`+`sinf/cosf`. These are an intra-model dedupe candidate
  (identical-expected only if the expression is shared via a
  `__forceinline__` helper in the same TUs).
- SwiGLU/SiLU/sigmoid-mul: qwen `swiglu.hip` (fused GEMV),
  `prefill_swiglu.hip`; qwen4exp `activation.hip.cpp` (with Q8 variants);
  DS4 `swiglu_kernel`, `moe_mmq_swiglu_weighted_clamp`; qwen3_asr/tts,
  minimax (x3), gemma `GegluKernel`. These are elementwise, and the payoff
  is low.

### 1.7 MoE glue (L, M)

- Router score functions differ (softmax+renorm with a `6.1e-5` floor in
  qwen4exp; sqrt-softplus+bias in DS4; sigmoid+bias in inkling2). The top-k
  selection loop is common.
- Expert ids maps:
  - QFN `mm_ids_rank_kernel`/`bounds`/`scatter` vs DS4 upstream
    `mm_ids_helper`.
  - Plus qwen4exp `RoutedScatterKernel`, DS4
    `moe_*sorted_pairs*`/`moe_build_expert_tiles*`, and inkling2
    `k_hist`/`k_scan_items`/`k_scatter`.
  - All are integer-only, so a merge is device code with no output risk if
    the slot order is kept.
- Combine: qwen4exp `MoeEpilogue[Exact4|Vec4]`, `RoutedCombineKernel`,
  `PrefillCombineKernel`; DS4 `moe_sum[_f16][x2]`; inkling2 `moe_comb_k`.
  Sum order is a contract (KNOWHOW "Preserve assignment sum order in fusion").

### 1.8 Gated DeltaNet / SSM conv (N)

- qwen 27B and qwen4exp implement the same delta-rule recurrence
  independently. qwen has batched, row-split and decode kernels with FP16
  pinning (`ssm_row_split.hip:332–358`). qwen4exp has
  `GdnPrep`/`GdnDecodeFused`/`GdnEpilogue`/rollback kernels with its own
  pinned butterfly and an FP16 state option.
- SSM conv: qwen `SSMConvKernel`, `BatchedSSMConvKernel` (in both
  `ssm_recurrence.hip` and `ssm_row_split.hip`, an intra-model duplicate
  name); qwen4exp `SsmConv[4]Kernel`, `SsmConvBoundaryKernel` (also copied
  into `qwen4/dense_gemm.hip.cpp`); inkling2 `conv_k`/`k_conv_resid`; qwen
  dflash grouped dynamic conv.
- Fastest: KNOWHOW line 5242 has upstream's fused `GdnPrefillKernel` at
  137 ms vs ours at 293 ms (row split + epilogue + prep). It was reverted
  as not byte-identical. That is the largest single speed lever in this
  family, and it is **output**.

### 1.9 Sampling, argmax, draft heads (O)

- Full sampler (penalties, top-k/p, speculative accept/residual) exists
  only in qwen `sample.hip`. qwen3_tts calls qwen's `gufo::hip::LaunchGPUArgmax`
  through `src/models/qwen/hip/ops.hpp` (`talker_runtime.cpp:32,829`); it
  samples codecs on the host.
- qwen4exp has its own argmax/penalty-argmax/candidate tiles for MTP.
  KNOWHOW line 126 compares it with upstream's single
  `ArgmaxConfidenceKernel`: 3 candidate tiles plus partial/finish vs one
  5 µs kernel, about 50 µs per pass.
- DSpark drafter: DS4 (`ds4_dspark_sampling`, `dspark_markov_*`) and inkling2
  (`hip/dspark.hip`) are separate implementations of the same drafter
  family. inkling2 says outright that it is written for speed, not a fixed
  rounding order.
- MTP heads: qwen (`hip/mtp/`, `dflash_kernels.hip`), qwen4exp (`mtp.hip.cpp`,
  `draft_head.hip.cpp` Q4_K sketch). These are model-specific heads over
  shared GEMV/argmax primitives.

### 1.10 Embeddings, dequant rows, conversions (P)

- Every model has an embedding gather (with qwen, qwen4exp and DS4 also
  dequantizing GGUF blocks) plus F32↔F16/BF16 converters (DS4
  `f32_to_f16[_vec4]`, qwen4exp `Narrow*`/`Bf16ToF16`, gemma
  `FloatToBf16Kernel`, minimax `F32ToBf16Kernel`, qwen_image `FloatToBf16`,
  qwen3_* `RoundBfloat16*`).
- Per-format block decode (Q8_0/Q5_K/Q6_K/Q8_K→BF16 in qwen
  `prefill_gemm.hip`, Q8_0→F16 in DS4) is integer-exact plus one scale
  multiply. A shared `dequant_row.hpp` is device code but should be
  value-identical.

## 3. Proposed shared layer

### Where

```
src/kernels/rocm/                 header-only device code, no .hip TUs
  common/   reduce.hpp (wave/block sums with a named tree), wmma.hpp
            (fragment types, Load/Store), convert.hpp (BF16/F16 narrowing
            with explicit rounding), dequant_row.hpp (GGML blocks)
  ggml/     the one vendored llama.cpp copy (mmq, mma, vecdotq, quantize,
            common) + policy.hpp
  w8a8/     q8_tile_layout.hpp, quantize_tiled.hpp, blocked_gemm.hpp
  gemm/     wmma_f16.hpp (core + epilogue policy)
  attention/ wmma_prefill.hpp, online_softmax.hpp
  rope.hpp, moe/{topk,ids,combine}.hpp, sampling/argmax.hpp
  session/  abliteration_row.hpp, additive.hpp (planned)
  text_bf16/ qwen3 BF16 decoder ops (asr + tts)
src/core/hip/detail/kvarn_device.hpp   + KVarN read helpers (E)
src/core/hip/blaslt/                   one hipBLASLt plan/launch wrapper (I)
```

The layer is **header-only on purpose**. Each model keeps its own `.hip` TU
that instantiates the templates under its own flags (fast-math or not,
wave32/64, `-ffp-contract=off`). This is how `WKQuantA8BlockedWmmaGEMMKernel`
already works across qwen and qwen4exp. A separately compiled
`gufo_kernels_rocm` library would force one flag set on every model, and
that is an output change for at least three of them.

### Interface: shape and format in, route decided once

- Each op exposes a descriptor:
  `struct GemmShape { m, n, k, batch; GgmlType w; ActFormat a; }`.
- A constexpr/host rule table maps it to a `Route`. There are three kinds
  of rule, the same as `qwen4exp/route_policy.hpp` already uses:
  - legality: the kernel's real requirement, e.g. `K % 32 == 0`;
  - instance: compiled-for dimensions, with a `static_assert` in the kernel;
  - measured choice: tile/order picked by measurement.
- `Route` is decided once per weight/shape at load or plan time. It is never
  decided per call by profile name, consistent with
  [structure-matters / fast-paths-by-rule].
- Launchers take `(Route, pointers, stream)`. The kernel template
  parameters come from the route's instance entry.
- Numerical policy is a template parameter, never an implicit default:
  - `Q8_1SumMode::{kSumX, kDSumQ}`;
  - `AccumulatePin::{kNone, kFmulFma}`;
  - `ReduceTree::{kLds256, kWaveThenSerial, kBlockSum}`.
  This lets two models share one body while each keeps its bits, and makes
  later convergence a visible, testable one-line change.

### Per-session additive layer

Planned abliteration + steering + multi-LoRA (`y += f_session(x)` after
chosen matrices). It plugs in as a GEMM **post-op**, not as a model feature:

- `session/additive.hpp` defines `SessionAdditive { kind: project-out |
  add-vector | low-rank(A,B,scale); per-row session id }`. It is applied
  after the projections a `Route` marks as `additive_slot`.
- Phase 1 runs it as a separate kernel after the GEMM: today's
  `AbliterateRow` body, a vector add, and for LoRA a small `x·A` GEMV/GEMM
  followed by `·B`. GEMM device code stays untouched (identical-expected
  for the GEMMs; new kernels only).
- Phase 2, optional and only where measured worthwhile, fuses it into the
  W8A8/WMMA epilogue policy. That is device code for the fused routes only.
- Rows of different sessions in one batch carry a per-row session index.
  This is the same per-row descriptor pattern the MoE ids maps use (M), so
  the ids/scan helpers are reused.

### Extraction order (smallest risk first)

1. **A: move the already-shared headers** out of `src/models/qwen/` into
   `src/kernels/rocm/`.
   - Covers `prefill_quant_gemm.hpp`'s `gufo::hip` part,
     `abliteration_row.hpp`, `ops/prefill_fp16.hpp`,
     `ops/exl3_prefill_bucket.hpp` and `vision/rope.hpp`'s device part.
   - Keep namespaces and contents unchanged; only include paths change.
   - Risk: identical-expected. Check: kerncmp on `gufo` (all symbols).
2. **B: qwen3 BF16 text ops** shared by qwen3_asr and qwen3_tts as
   `__device__ __forceinline__` bodies plus kernel templates instantiated in
   each model's existing TU.
   - Keep each model's kernel names via thin `__global__` wrappers, so
     kerncmp matches by name.
   - Risk: identical-expected (same flags, same TU). Check: kerncmp +
     qwen3_asr `text_decoder_hip_test`/`transcription_hip_test`, qwen3_tts
     tests.
3. **Intra-model copies** (no cross-model contract):
   - qwen RoPE angle helper across `rope.hip`/`prefill_rope.hip`/`fused.hip`;
   - qwen `BatchedSSMConvKernel` (two definitions);
   - qwen4exp `qwen4/*` copies turned into instances of the base templates.
   - Risk: qwen RoPE identical-expected (same TU set); qwen4exp `qwen4/`
     is device code by construction, because the README's TU-isolation rule
     exists to keep Flash-Next c03 code unchanged. Do it only with kerncmp
     proving every non-`Qwen4…` symbol identical.
4. **R/P: `common/` helpers and `dequant_row.hpp`**, used by **new** kernels
   and new models only. Do not retrofit existing kernels in this step.
5. **I: one hipBLASLt wrapper.** Host-only; device code identical. Check
   algorithm choices per model (the plan DB pins them) and run one matched
   timing of each consumer's GEMM-heavy phase.
6. **E: KVarN read helpers into `kvarn_device.hpp`**. Device code. Check
   `tests/models/qwen4exp/kvarn_ops_test`, `tests/models/qwen27b/kvarn_decode_test`
   and inkling2 `tests/kvarn`, then a long-context session for each model.
7. **D: W8A8 blocked GEMM + tiled quantizer** as one template with an epilogue
   policy. Device code (qwen 27B possibly output via fast-math difference in
   the quantizer, keep each TU's flags). Check: qwen4exp `projection_ops`,
   `hc_mix_ops`, qwen `gemm_route_test`, qwen27b prefill timing.
8. **C: one mmq copy** with the policy struct:
   - Base it on QFN's tree (it carries the gfx1151 clean-ups and its
     Flash-Next output is the production one).
   - Give DS4 a `kSumX` Q8_1 policy, `round_scaled_q8`, and its
     `mmvq`/`mmid` upstream kernels as a DS4-only file under `ggml/`.
   - Risk: QFN device code (must come out identical by kerncmp, since c03
     must stay byte-identical); DS4 output if it adopts QFN's
     `d*sum(q)`/accumulate pin, otherwise device code.
   - Check: DS4 `projection_test.hip`, `moe_test.hip`, `quantize_test.hip`,
     `quality_test`/`token_goldens`; QFN `routed_wmma_ops`, `projection_ops`,
     `moe_ids_ops`, `qwen4_ops`, plus Flash-Next c03 greedy and Qwen4 logits
     vs F32.
9. **F, H: WMMA prefill attention and dense F16 GEMM templates**. Device
   code; F also replaces `qwen4/wmma_attention`. Check `attention_ops` and
   long-context prefill timing.
10. **J, K, L, N, O (output)**: merge only when a model is already taking a
    quality pass for another reason. N (fused GDN prefill, 293→137 ms
    upstream) is the one with a measured speed reason to accept output
    change. Treat it as its own work item with a quality pass, not as a
    refactor.

## 4. Risk notes and checks per item

- **Production rule.** Flash-Next c03 device code must be byte-identical per
  `tools/prof/kerncmp.py`. kerncmp matches **by mangled symbol name**:
  - Moving a qwen4exp kernel out of its anonymous namespace, or renaming it,
    shows up as `ONLY A`/`ONLY B` even when the bytes are equal.
  - Keep kernel names and namespaces (instantiate shared templates inside
    the existing `namespace gufo::models::qwen4exp::rocm { namespace { … } }`
    wrappers).
  - Or extend kerncmp with a rename map before claiming identity.
- **TU moves change code.** `kernels_internal.hpp`'s note: interprocedural
  constant propagation specializes a helper for the one caller it sees, so a
  helper used by two TUs must be `inline` in a named namespace. Any step
  that changes which TU holds a kernel or its helpers is **device code**,
  even if the text is unchanged.
- **Flags change code.** The same text under fast-math vs not can produce
  different values: `1/d` becomes `rcp`, and contraction/reassociation
  change (KNOWHOW "A division intrinsic/pragma may not defeat fast-math",
  DS4 `round_scaled_q8` comment). Every shared body is compiled by its
  consumer with the consumer's flags. Never "upgrade" a consumer's flags as
  a side effect of sharing.
- **Quality references and tests per model**, to re-check after a move that
  is not identical-expected:
  - qwen4exp (Flash-Next, Qwen4): `tests/models/qwen4exp/*_ops_test`
    (projection, hc_mix, routed_wmma, attention, gdn, kvarn, mtp,
    moe_epilogue, moe_ids, qwen4_ops, exl3_*). Also Flash-Next c03 greedy
    64 tokens vs deployed outputs, Qwen4 UD-Q4 logits vs F32 references
    (max KL, top-1), and MTP greedy == AR.
  - qwen 27B: `tests/models/qwen27b/*` (exl3_kernel, kvarn_decode,
    plain_prefill_stable, rotation_kernels, mtp_reference, dflash) and
    `tests/models/qwen/hip`, `gemm_route_test`.
  - DS4: `tests/models/deepseek_v4_flash/` (projection_test.hip,
    moe_test.hip, quantize_test.hip, attention_test.hip, indexer_test.hip,
    quality_test, token_goldens, official_reference).
  - inkling2: `src/models/inkling2/tests/` (oracle, kvarn, bf16, text, spec).
  - qwen3_asr: `src/models/qwen3_asr/tests/` (text_decoder_hip_test,
    transcription_hip_test, audio_encoder_hip_test). qwen3_tts:
    `tests/models/qwen3_tts`.
  - embedding_gemma2: `tests/models/embedding_gemma2` (embedding/audio
    golden, attention_hip_test). minimax: `tests/models/minimax_h3_*_hip_test`.
    qwen_image: `tests/models/qwen_image_21`.
- **Integer-only kernels** (MoE ids maps, block dequant to the same float,
  KV addressing) are the safest device-code merges: their outputs can be
  compared byte for byte in operator tests, independent of fast-math.
- **Not duplicates**: EXL3 GEMV/rotation (`src/core/quant/exl3`,
  `exl3_gemv.hpp`), the KVarN quantizer tile, Hadamard (`hadamard.hpp`),
  and the KV block table are already in core. DS4's compressor/indexer/HC
  and inkling2's controller/mix kernels have no counterpart elsewhere.
