# Qwen4-35B-A3B host-side audit (src/models/qwen38_flash_next minus kernels/, shared qwen/cli/core, tests, tools)

Read-only audit, no build, no GPU. Line numbers refer to the working tree on 2026-12-04.
Caveat: while auditing, config.cpp/config.hpp/device_model.cpp were being edited by someone else
(new `Geometry` enum, `MatchGeometry`, `GeometryHasKernels`, refusal in `DeviceModel::Upload`).
The tables below treat that work as the in-progress "A/B" gate; everything else is unchanged HEAD.

Class legend: A already generic, B simple constant -> config/profile, C needs new instantiation or
validity check (fast path guarded by Flash-Next dims; fallback must be proven), D design risk.

## 0. Answers to the four direct questions

### (1) GGUF split files (-00001-of-00002.gguf)
Handled generically, no loader change needed (class A).
- `GgufReader::OpenFile` (src/core/gguf_reader.cpp:123-144) reads `split.count` from the opened file;
  if > 1 it calls `OpenSplitFileSet` (:182-300).
- `OpenSplitFileSet` requires `split.no`, `split.tensors.count`, and a filename matching
  `^(.*)-([0-9]+)-of-([0-9]+)\.gguf$` (:199). It derives every sibling name with the same zero
  padding (:210-220), opens all shards, checks `split.no`/`split.count`/version/architecture per shard
  (:239-252), requires the summed tensor count to equal `split.tensors.count` (:271-278), and
  merges all tensors into one index (duplicate names rejected, :292-300). One `GgufMappedRegion` per
  shard is kept in order (:280-287).
- Flash-Next loader uses `OpenArtifactMetadata` (native_metadata.cpp:12-26) -> `GgufReader::OpenFile`,
  so passing shard 1 opens shard 2 automatically. Passing shard 2 as the path also works (the
  `split.no` is taken from the file), assuming the regex matches.
- Shard awareness downstream: `Binder::Get` (weights.cpp:96-119) finds the region containing the
  tensor address and stores `t.shard`/`t.file_offset`, and fails "truncated" if the payload runs
  past the shard. `NgramTable::ForModel` (ngram.cpp:154-156) opens
  `reader.GetMappedRegions()[t.shard].file_descriptor` at `t.file_offset`, i.e. it reads
  `per_layer_token_embd.weight` directly from shard 2's descriptor with direct I/O, never mapped in
  full onto the device. `DeviceModel::Upload` (device_model.cpp:743-770) builds one shard list from
  all regions of the trunk reader, then the MTP reader, then EXL3 checkpoints, and `Copy` uses
  `shard_base + t.shard` (:215). So split trunk weights across two shards upload correctly.
- Not confirmed: `hip::WeightUpload::Create(shards)` behaviour with a 20 GiB shard that holds only
  the PLE table (it should only touch the ranges it copies; I did not open it). `mmap` of the shard is
  lazy, so no RAM cost is expected (guess).
- Fingerprinting: `FingerprintArtifact(..., *reader, ...)` (inference_backend.cpp:4268) takes the
  reader, which spans all shards (I did not open its body; "hashes every shard" is claimed by the
  comment at engine.cpp:~318, so yes).
- The MTP file is passed through `FingerprintArtifactFile` (single path, :4274); fine if the MTP
  GGUF is one file. If the Qwen4 MTP GGUF is also split, `OpenFile` handles it but the file
  fingerprint covers only the first path (guess, did not read the function).

### (2) MTP model file location/loading
- `--mtp-model` / `speculative_config.draft_model_path` -> `ModelOptions::mtp_model_path`
  (inference_backend.cpp:4166-4170, engine.hpp:68). `Model::Load` opens it with
  `OpenArtifactMetadata` (engine.cpp:270-271) and binds with `MtpWeights::Bind(reader, trunk_config)`
  (weights.cpp:300-330). Trunk and MTP must both be GGUF or both EXL3 (engine.cpp:274-279).
- The trunk loader does NOT require `nextn_predict_layers`: `c.nextn_layers = r.U32(key("nextn_predict_layers"), false, 0)`
  (config.cpp:139, optional, default 0). Qwen4 main GGUF (block_count 40, no key) loads as
  num_layers=40, num_layers_all=40, nextn_layers=0. `compress_ratios` must then have exactly 40
  entries (config.cpp:~159 `ratios.size() != c.num_layers_all`). Class A.
- The MTP sidecar is parsed with `Config::FromGguf(reader, require_trunk=false)` and must satisfy
  `nextn_layers == 1`, `num_layers == trunk.num_layers`, plus ~20 equal constants (config.hpp:158-175).
  Hence the Qwen4 MTP GGUF must carry `qwen4exp.block_count = 41` and `nextn_predict_layers = 1`
  (so `num_layers = 40` after subtraction), and `attention.compress_ratios` with 41 entries (the last
  one 0 or 4, config.cpp:~160-170). It must also repeat all the trunk keys (experts, hc, rope, indexer,
  ssm). The sidecar draft block tensor names are `blk.40.*` and `blk.40.nextn.*` (weights.cpp:222-228,
  `m.config.num_layers` = 40 as the layer index). Class C/D, see section "Unknown".
- Contexts must match: `context_length == trunk.context_length` (MtpMatches). The Qwen4 MTP GGUF
  must also say 1048576.
- The MTP block's `MtpMatches` does not compare `ssm_*`, PLE or `geometry`; it compares `hc_low_rank`,
  heads, experts, expert_ff etc. That is sufficient to prevent Flash-Next MTP + Qwen4 trunk mixing.
- The `MtpWeights::Bind` branch does not call `GgufGenerationVocabSize` (copies trunk's,
  weights.cpp:~321, in the uncommitted diff). Fine.
- `kMtpDraftVocab = 98304` draft-head subset, `kMaxMtpDraftTokens` 7 (engine.cpp:209-213): same
  vocabulary, class A.

### (3) MoE routing / Config accessors with the new values
Host-side accessors are all derived and correct for Qwen4 (class A):
- `SsmValueDim()` = 32*128 = 4096; `SsmKeyDim()` = 2048; `SsmConvChannels()` = 2*2048+4096 = 8192;
  `ssm_inner_size != SsmValueDim()` check holds if the GGUF says 4096 (config.cpp validity block).
- `IsLinearLayer(l)` = `l < num_layers && (l+1)%4 != 0`: 40 layers -> attention at 3,7,...,39 (10
  attention layers, 30 linear). `SessionKvPlanes` uses `num_layers / full_attention_interval`
  = 10 (executor_internal.hpp:250). PLE layer 1 is linear; the check at config.cpp:~331 passes.
- `IsPleLayer`, `PleEmbeddingDim()` = 16*128 = 2048, `PleConvHistory()` = (4-1)*3 = 9 rows. Note
  `PleEmbeddingDim == hidden_size` holds in both models (2560 and 2048), so any hidden assumption
  that conflates them is harmless.
- `HcDim()` = 8192; `AttentionQDim()` = 16*256 = 4096; `AttentionKvDim()` = 512 unchanged.
- MoE routing: every host-side use is `c.num_experts`, `c.num_experts_used`, `c.expert_ff`
  (executor_batch.cpp:106-110, executor_moe.cpp:20-47/185/489, executor.cpp:1087/1129/1392,
  executor_internal.hpp:120-126). `kFusedMoeEpilogueSlots` bound is `used <= kFusedMoeEpilogueSlots`
  (executor_hc.cpp:64, executor_moe.cpp:591); 8 <= 10 so the guard stays true. Router top-k with
  256 experts: moe_glue kernels have `n_experts <= 512` paths (kernels auditor's area, but 256
  satisfies `n_experts <= 512` and `top_k <= 32`).
- `WmmaExperts` (executor_moe.cpp:473-483): requires `hidden%256 == 0 && expert_ff%64 == 0`; Qwen4
  2048 and 512 satisfy both. Type gate: gate/up Q4_K or Q5_K and down Q5_1 or Q8_0. With
  `expert_ff = 512` the `ffn_down_exps` columns are 512, so a Q4_K/Q5_K/Q6_K down tensor (256-wide
  blocks) is representable in Qwen4 whereas it was not in Flash-Next (640 % 256 != 0). A UD-Q4_K_XL
  Qwen4 GGUF may well store down experts as Q4_K or Q6_K; then `WmmaExperts` is false and the
  non-WMMA routed GEMV/mmq route is used (kernel auditor), and Q6_K is rejected outright by
  `DeviceModel::Upload` (device_model.cpp:733-742 `supported()`; weights.cpp:38 knows the format).
  This is the single most likely cause of a "works on paper, refuses at load" failure. Class C/D.
- Config-level `expert_ff` limits: executor.cpp:1103-1123 sizes EXL3 scratch from `max(hidden,
  value_dim, q_dim, expert_ff)` (generic).

### (4) Chat template / control tokens
See section 7. Short answer: the prompt is NOT read from the GGUF template; it is a compiled C++
formatter hard-coded to Qwen3.8's effort sentences, and a pinned-SHA gate only guards artifacts whose
`general.name` contains "Qwen3.8". For Qwen4 the gate is silently skipped and the Qwen3.8 formatter
runs: effort "high" renders the `xhigh` sentence, "off"/disabled thinking renders the Qwen3.8
closed-think suffix, and the cache identity still says `qwen38-reasoning-compiled-v3`. Class D, M.

## 1. config.* (loader gate)

| file:line | meaning | class | proposed change |
|---|---|---|---|
| config.cpp:249-263 (HEAD gate; now replaced by `kProfiles` + `MatchGeometry` at :95-109, :296-326) | exact Flash-Next dimension equality | B (in progress) | The in-progress table must carry for Qwen4: layers 40, hidden 2048, hc_low_rank 256, heads 16, ssm_v_heads 32, experts 256/8, expert_ff 512/512, ple_head_dim 128. Verify `ssm_inner_size` 4096 via the existing check. Keep the shared-structure checks (hc_count 4, interval 4, kv 2, head 256, rotary 64, sections 11/11/10/0, indexer 4/128/2048/4, conv 4, ssm head 128, K heads 16, PLE ngram 3/8/conv 4): all equal in Qwen4. |
| config.cpp:~159-176 (compress_ratios) | requires `ratios.size()==num_layers_all`; MTP entry 0 or 4 | A | None. Confirm the Qwen4 GGUF has 40 (trunk) or 41 (MTP file) entries. |
| config.cpp:139-143 | `nextn_predict_layers` optional | A | None. |
| config.cpp (validity block) `context_length > INT32_MAX` | 1048576 fits | A | None. |
| config.hpp:150 `MtpMatches` | compares `num_layers`, all constants but not ssm/ple | A | Optionally also compare `geometry` for a clear error. |
| config.hpp comments (:25-73) "2560, 262144, 48, 6144, ..." | stale doc comments | B | Update comments to say "Flash-Next / Qwen4 value". |
| config.hpp:117-121 `IsLinearLayer`, `MaxContextLength` | generic; `MaxContextLength()` = 1048576 without YaRN | A | None. |

## 2. weights.* / ngram.* / exl3_* (binding)

| file:line | meaning | class | proposed change |
|---|---|---|---|
| weights.cpp:119-134 `Mixer`: `_down.weight` (hc_dim, hc_low_rank), `_up.weight` (hc_low_rank, hc_dim), `_inject.weight` (hc_dim, hc_count) | binds separate down and inject tensors | **C/D (blocker if the premise is right)** | Your note says the Qwen4 GGUF has `hc_attn_down_inject (8192,260)`, i.e. down (256 rows) and inject (4 rows) fused into one tensor of 260 rows. HEAD binds `blk.N.hc_attn_down.weight` + `blk.N.hc_attn_inject.weight` and would fail with "missing tensor" or "has shape [8192, 260, 1], expected [8192, 256, 1]". Add a second binding mode: if `<prefix>_down_inject.weight` exists with rows `hc_low_rank + hc_count`, take views `down = rows [0, hc_low_rank)` and `inject = rows [hc_low_rank, +hc_count)` (TensorRef supports file_offset/data, so these are zero-copy slices; down starts at row 0, inject at `RowBytes()*hc_low_rank`). If the stored type is not F32, the inject view must be converted to F32 on load (the fused fast paths check `m.inject.type == kF32`, executor_hc.cpp:243/466; other types fall to `Dense(m.inject, ...)` with a separate launch). `output_hc` has no inject (matches weights.cpp:279 `Mixer("output_hc", c, false)`; names `output_hc_down`/`output_hc_up` match existing). The name/layout must be verified with `gguf-dump` first (see Unknowns). |
| weights.cpp:122 `_norm.weight` (hc_dim F32) | generic | A | verify exists in Qwen4. |
| weights.cpp:132-147 `Layer`: `attn_qkv`, `attn_gate`, `ssm_*`, `attn_q` (2*q_dim) etc. | all derived from Config | A | None (note `attn_q` rows = 2*4096 = 8192 for Qwen4; `ssm_qkv` rows 8192). |
| weights.cpp:155-157 expert tensor types `{Q4_K,Q5_K,Q6_K,Q5_1,Q8_0}` | accepted GGML types; `cols % block != 0` check at :92 | A | OK: 512 % 256 == 0. Q6_K then fails later in `DeviceModel::Upload` (see section 3). |
| weights.cpp:154-158 `FormatOf` (:20-44) lacks Q4_1, IQ*, Q3_K etc. | UD quants may use other types for some tensors | C | None needed unless a UD file contains them; "unsupported format" error is explicit. |
| weights.cpp:290-291 `per_layer_token_embd.weight` accepted types `{IQ4_NL, BF16}` | Flash-Next table is IQ4_NL | **C (blocker)** | Qwen4 table is Q8_0 (row = 128/32*34 = 136 bytes). `Get` fails with "unsupported format Q8_0". Add `GgmlType::kQ8_0` to the list (FormatOf already knows Q8_0 = {32,34}) and extend ngram.cpp (next row). |
| ngram.cpp:100-103 `NgramTable::Open`: block/bytes only for IQ4_NL (32/18) and BF16 (1/2), else "unsupported n-gram table format" | row byte size and format | **C (blocker)** | Add Q8_0: block 32, 34 bytes -> `row_bytes_ = row_dim/32*34 = 136`. Add a `DecodeRow` branch (ngram.cpp:~236-247): for each of the 4 blocks read the `ggml_half` scale at +0 and 32 int8 at +2, `dst = d * q`. There is a Q8_0 dequantizer elsewhere in src/core/quant (the IQ4_NL branch calls `gufo::quant::DequantizeIQ4_NL`; likely `DequantizeQ8_0` exists, did not verify). Cache sizing `cache_count_ = bit_floor(kCacheBytes / row_bytes_)` (:112) works for any row size. Direct-I/O reads compute page-aligned windows from `row_bytes_` (:278-334): 136-byte rows are not 512-aligned, but the code aligns the window and offsets (`offset + row_bytes_ + kPage - 1 & ~(kPage-1)`), the same as 80-byte IQ4_NL rows. Table index math: `base_offset_ + row * row_bytes_` (:278) with 160,003,584 rows * 136 B = 21.8 GB fits in `uint64`; row is `uint32`, `row * row_bytes_` is `size_t`: OK. The `ReadCached` hash `row * 2654435761U` is uint32 wrap-around: harmless. |
| ngram.cpp:155-156 | uses `weights.config.ple_head_dim` (128) and `t.rows` from the tensor | A | None. |
| weights.cpp:283-294 (PLE `rows < c.ple_rows` check) | table rows must cover offsets+vocab; Qwen4 `ple_rows` = 160,003,584 | A | None (offsets use uint32; 160M < 4.29G). |
| exl3_ngram.cpp:122 `out.dim != 160` | native EXL3 pack n-gram dim | B (only if a Qwen4 EXL3 pack is wanted) | Replace with `config.ple_head_dim` (Validate already compares `c.ple_head_dim != dim` at :253). Not needed for GGUF. |
| exl3_weights.cpp / native_metadata.cpp | all derived from HF config keys | A / unknown | native_metadata.cpp builds `qwen4exp.*` metadata from `qwen4_exp_text` pack config (`qwen::NativePackMetadata(path, "qwen4_exp_text", ...)`, :35). A Qwen4 EXL3 pack would have `model_type qwen4_moe` -> `cli/model_artifact.cpp:~44-47` rejects it ("unsupported EXL3 pack directory"). Class B if EXL3 of Qwen4 is wanted; out of scope for GGUF. |
| weights.cpp:255 `dense` list for `token_embd`/`output` includes Q6_K | but `DeviceModel::Upload` rejects Q6_K for token_embd/output/experts | C | If a Qwen4 UD GGUF has a Q6_K `output.weight` or `token_embd.weight` (UD files often do), load fails. Same constraint as Flash-Next UD-Q4_K_XL, which carried Q8_0 head; confirm Qwen4's types. |

## 3. runtime/*

| file:line | meaning | class | proposed change |
|---|---|---|---|
| device_model.cpp:722-733 (new) `GeometryHasKernels` refusal | gate until kernels validated | A | flip to true for kQwen4_35bA3b after the kernel audit and the tests below. |
| device_model.cpp:733-742 `supported(...)` rejects Q6_K in token_embd, output, any expert, MTP expert | HIP has no Q6_K kernels | C/D | Either allow-list or dequantize-on-load Q6_K to Q8_0/BF16 (cost: memory); or require the user to use a pack without Q6_K. See section 5 "ranked risks". |
| device_model.cpp:229-234 `max_half_cols`/`max_q8_cols` | derived from tensors | A | None. |
| device_model.cpp:578-612 head Q4_K copy `output_.cols % 256` | hidden 2048 % 256 = 0 | A | None. |
| device_model.cpp:652 `cols > 3072` | in the draft-head conversion | A | 2048 <= 3072. |
| executor_hc.cpp:23 `FusedMixer`: `hidden == 2560 && hc_low_rank == 320` | fast path for the fused HC decode (kernel kFusedHidden/kFusedRank 2560/320) | C | Fast path is gated by these constants and falls back to separate kernels. OK for correctness; Qwen4 would run slower until `hc.hip.cpp:1089-1091` kernels are templated (kernel auditor). `m.down.rows == c.hc_low_rank` checks the fused-down variant: with 260-row fused tensor split, `m.down.rows` must be exactly 256 (or the split must happen at bind). |
| executor_hc.cpp:80, 210 `hidden % 128 == 0 && hidden <= 2560` | EXL3 fused combine | A | 2048 satisfies. |
| executor_hc.cpp:369 `fused_projection`: `hidden == 2560 && low_rank == 320` | W8A8 prefill fused HC projection | C | Falls back. Perf. |
| executor_hc.cpp:382-389, executor_batch.cpp:230-231, :941 `rows == 320 && cols == 10240` | EXL3 HC fused down kernel; decode batch projection | C | All EXL3/perf gates; fall back to generic. 256 x 8192 for Qwen4. Replace by `c.hc_low_rank`/`c.HcDim()` once the kernels are templated; not needed for GGUF correctness. |
| executor_batch.cpp:948-949 chunk selector `(w.cols == 2560 && w.rows >= 1024) \|\| (cols == 320 && rows == 10240)` | tile chunking tuned for Flash-Next shapes | C | Falls to `kDecodeRows` default (perf only). |
| executor_attention.cpp:271-273 fused QKV `attn_qkv.rows == 13312 && cols == 2560 && heads == 24` | Flash-Next fused attention projection | C | **Check the else branch**: when false, falls to `Dense(l.attn_qkv, ...)` then `PrepareAttention` (:285-290). Note `l.attn_qkv` is only non-empty if device_model stacks q/k/v (qkv = 2*24*256+2*512 = 13312 for Flash-Next; Qwen4 = 2*16*256 + 1024 = 9216). Device stacking logic (device_model.cpp:285-340) is generic. Correct, slower. |
| executor_gdn.cpp:122 `half_output`: `ssm_out.rows == 2560 && cols == 6144` | prefill F16 epilogue for `ssm_out` | C | Falls to non-half route (correct). The other gates at :132 check `ssm_head_dim == 128` only. |
| executor_batch.cpp:167, :1291 `ssm_head_dim == 128 && ssm_conv_kernel == 4` | GDN batch descriptors | A | true. |
| executor_internal.hpp:209 `kDenseF16MaxCols = 2560` and `kDenseF16MinRows 2048` | F16 dense route only for `cols <= 2560` | A | Qwen4 cols <= 2048 qualifies; the "which shapes win" comment (:200-208) is measured on Flash-Next only. |
| blaslt.cpp:21-27 `OwnF16(type, k == 2560)`, `OwnBf16(k == 2560, m in {512,256,128,64})` | hipBLASLt plan ownership for router/alpha/beta F16 and the indexer q/k BF16 projections | **D (numerics)** | Not a correctness crash, but semantics: the comment (:18-20) says library plans chosen per token count would make row results depend on pass width. For hidden 2048 these projections stop using the "own" plan and revert to the library heuristics: results can differ between prefill widths and decode (breaks logit consistency/continuation checks). Change `k == 2560` to `k == hidden` (pass the model hidden into BlasLt) or add 2048. Indexer q is m = 4*128 = 512, k = 128 -> m=128 rows: same list. |
| executor.cpp:1241 `kvarn && head_dim != kKvarnHeadDim` | 256 | A | None. |
| executor.cpp:1058 `context_capacity_ = max(c.context_length, options.max_context)` | fine for 1M | A | None. |
| executor_internal.hpp:244-276 `SessionKvPlanes`, `IndexerCapacity` (:231-234 `bit_ceil(min(context, top_k + batch))`) | all derived | A | 10 attention layers * 512 * 2 B * 2 (K,V) = 20 KiB/token -> 20 GiB per 1M-token FP16 session (+ pooled indexer 10*128*2/4 per token = 0.6 KiB/token). See D1. |
| executor_snapshot.cpp:472-473 `sizeof(SnapshotHeader) == 112` | layout, no model dims | A | None; `h.ple_elems = PleConvHistory()*HcDim()` derived. |
| continuation_layout.cpp:32 validity; :96-106 sizes derived from Config | generic | A | Layout version/schema per Config; fine. |
| executor_score.cpp / executor_mtp.cpp / executor_ple.cpp | use derived accessors | A | None. |
| executor.cpp:2272-2276 `n / 256 * 144 \| 176 \| 210` | Q4_K/Q5_K/Q6_K row bytes | A | None. |
| engine.hpp:62 `kLoneWidePassRows = 6144`, engine.hpp:61 `kWidePassRows = 14336`; engine.cpp:55-57 | pass sizing | A | Scratch scales with hidden etc., smaller for Qwen4; the wide pass memory estimate (`WidePassStatus`) is derived (generic). |
| engine.cpp:621 `kContext = 512` warm-up | none | A | None. |
| mtp_costs.hpp:12-90 (`kMtpCycleMilliseconds`, `262144U` clamp at :81) | draft-width policy cost table measured on Flash-Next EXL3 c03 | D (perf only) | Qwen4 is a smaller model: per-cycle cost is lower; the width/depth selection (mtp_policy.hpp) will be mistuned (probably choose too-short drafts). Needs `qwen38_flash_next_gpu_probe --cost-audit` re-measurement per geometry and a table selected by `Config::geometry`. Also extend the `min(context, 262144)` interpolation (:81) to cover contexts up to 1M. |

## 4. Context / KV sizing, YaRN, defaults (src/cli, rope_scaling)

| file:line | meaning | class | proposed change |
|---|---|---|---|
| inference_backend.cpp:4035-4062 (`qwen4exp_native_context`, default `max_context = native`) | `--context 0` means native = 1,048,576 for Qwen4 vs 262,144 for Flash-Next | **D** | Default server `--context` quadruples; every session reserves K/V pool pages, snapshot/continuation budgets and wide-pass spare (`kWidePassSpare` 1 GiB) per context. At 20 GiB per full-context FP16 session (`SessionBytes`), `session_count >= 2` with "every session at the full context" (serve.cpp:787, "Must hold one full-context session") on a ~128 GiB LPDDR box that also holds 20+ GiB weights and mmap'd shard 2 can fail to start or starve the page cache. The `PlanDefaultContext` style logic used for Inkling (inference_backend.cpp:4770-4790) does not exist for qwen4exp. Propose: for qwen4exp with `max_context == 0` take `min(native, 262144)` unless the user gives `--context` (or a memory-based planner), and print the chosen value. Unknown how the pool (`--kv-pool`) divides it; not read. |
| rope_scaling.cpp:80-107 `ResolveRopeScaling`; `RopeScalingForContext` | YaRN only above native; native 1,048,576 -> no YaRN needed up to 1M; `kMaxRopePositions = 1<<24` (16.7M) | A | Float positions exact below 2^24: 1M fine. `--enable-yarn` for > 1M would give factor > 1 as before. Update docs `serve.cpp:657, 1336` and `bench.cpp:259`, which say "native 262144". |
| rope_scaling.hpp:22 | comment only | B | trivial. |
| cli/kv_cache_type.cpp:32 (`{"qwen4exp", "Qwen3.8-Flash-Next", "FP16", ...}`), :235-245 | model-name strings used in error/log text | B | Name shows "Qwen3.8-Flash-Next" for Qwen4. Use a per-geometry display name (`Model::config().geometry`). Behaviour (FP16/KVarN/recurrent fp32/bf16 choices) is identical, class A. |
| cli/serve/persistence_identity.cpp:41-48 | `model_kind=qwen38-flash-next`, `chat_template=qwen38-reasoning-compiled-v3`, `state_abi=qwen38-flash-next-rocm-session-v1` | D (cache safety) | `artifact_id` fingerprint already separates models, so stale-cache reuse across models is not possible. But if the Qwen4 prompt formatter differs (see section 7), add a `chat_template=qwen4-...` id so persisted checkpoints from a template change are not reused. State ABI: the SSM/KV layouts are derived from `Config`, but `model_kind` should include the geometry for audit clarity (B). `context_tokens=` already part of the identity (it will be 1048576). |
| core/text_sampling_defaults.hpp:43-46 `TextPreset`: `architecture == "qwen4exp"` -> `kQwen38`; :70-76 non-thinking: `temperature 0.7, top_p 0.8, presence_penalty 1.5` | all qwen4exp GGUFs get Qwen3.8 sampling defaults | **D** | plan/research/IDEAS.md:271 (uncommitted) says "the Qwen4 model card warns that presence_penalty 1.5 in non-thinking mode causes language mixing". Today Qwen4 inherits it. Split by `Geometry` (needs the loaded model's geometry in `TextPreset(config)`; `ModelConfig` has only architecture/num_layers/hidden: use `hidden_size == 2048 && num_layers == 40` (dimension match, like the existing 64/5120 test), or read a GGUF key) and use the Qwen4 card's own sampling table, which I have not seen. |
| cli/prompt/prompt.cpp:304,333,1105,1315,1329; bench.cpp:888,939; inference_backend.cpp:3990-4128 | dispatch is by `general.architecture == "qwen4exp"` | A | Qwen4 reaches the Flash-Next path automatically: good for reuse, but means every Flash-Next-only message ("Qwen3.8-Flash-Next ..." in errors) shows the wrong model name (B). |
| inference_backend.cpp:4151-4162 `ValidateGgufTemplate` | see section 7 | D | |
| inference_backend.cpp:3993-4004 `--abliteration-profiles`, `--hc-mode` | `abliteration` profile identity binds `hidden_size` and `num_layers` (engine.cpp:~296 `LoadAbliterationProfiles(..., c.hidden_size, c.num_layers, identity)`) | A | Profiles trained on Flash-Next are rejected for Qwen4 by dimension; good. |
| mtp_costs.hpp / draft_vocab.hpp | see section 3 | D perf | |

## 5. Other host-side Flash-Next-specific literals (opened, all classified)

- engine.hpp:62 `kLoneWidePassRows = 6144` : scheduling constant, unrelated to GDN width: A.
- continuation_layout.hpp:48 `kContinuationMetadataBytes = 160`: format, A.
- activation_collection.cpp:42-43: token budgets 8192/2048, unrelated: A.
- abliteration.cpp / dynamic_abliteration.cpp: take `hidden_size`/`num_layers` from Config: A. Directions saved for Flash-Next do not apply (shape differs): by design.
- reference.cpp, cpu_ops.cpp: no Flash-Next literals found (grep for 2560/6144/640/48/320/24/160/10 hit nothing real): A. CPU reference is Config-driven, so a CPU oracle for Qwen4 comes for free; useful for the first correctness test without the GPU (class A).
- exl3_hc_q8.cpp, exl3_weights.cpp: 128-wide transforms, derived: A.
- native_metadata.cpp:107 `layers > 1024 || mtp > 1`: generic: A.
- exl3_ngram.cpp:122 `dim != 160`: B, see section 2.

## 6. tests/models/qwen38_flash_next and tools/qwen38_flash_next

CPU/unit tests that hard-code Flash-Next dims and need a Qwen4 fixture or parameterization:
- `config_test.cpp:26-37, :132-160, :224`: `CheckSidecarCompatibility` and the minimal-metadata
  `Parse` fixture use 48/2560/320/512/10/640/24/48/6144 (class C). Add a second metadata map for
  Qwen4 (40/2048/256/256/8/512/16/32/4096; PLE head dim 128; ratios size 40 and 41) and assert:
  (a) `Config::FromGguf` accepts it and reports `geometry == kQwen4_35bA3b`; (b) an MTP sidecar with
  block_count 41 / nextn 1 matches the trunk (`MtpMatches`); (c) the cross-model pairing (Flash-Next
  trunk + Qwen4 sidecar) is rejected; (d) a mixed profile (hidden 2048 with heads 24) is rejected by
  `MatchGeometry`. Most of this is already cheap; this is where the new `GeometryHasKernels` flag
  needs a test too. Estimated S.
- `continuation_layout_test.cpp:19-33` fixture (num_layers 48, hidden 2560, ssm v heads 48): add a
  Qwen4 `Config` sample or parametrize (S). Size assertions (component counts, state bytes) are
  derived but expected numbers are Flash-Next literals.
- `ngram_test.cpp`: add a Q8_0 table case after the `NgramTable` Q8_0 support (row 128 dims, four
  blocks) and one covering `Open(..., GgmlType::kQ8_0)` (S/M). Existing IQ4_NL/BF16 decoding tests stay.
- `snapshot_test.cpp`, `session_test.cpp`, `kvarn_*`, `gdn_ops_test.cpp`, `hc_mix_ops_test.cpp`,
  `projection_ops_test.cpp`, `attention_ops_test.cpp`, `routed_wmma_ops_test.cpp`, `moe_*_ops_test.cpp`,
  `blaslt_ops_test.cpp`, `exl3_*`, `mtp_*`: these are GPU/operator tests; many embed Flash-Next
  shapes in constants (grep hits in 40+ files for the literals, mostly kernel-shape fixtures). They are
  the kernel auditor's domain; each kernel that gets templated needs a Qwen4-shape instantiation in
  its operator test (L in total).
- `rope_scaling*_test.cpp`: `original_context 262144`; add a native-1M case without YaRN (S).
- `native_test.cpp:88` (HC bias 320 literal): EXL3 pack test: leave alone unless Qwen4 EXL3 is built.
- `rq_quality_test.py`, `tools/qwen38_flash_next/{bench,rq_quality,coding_eval,spec,abliteration}`:
  not opened one by one. `f32_reference.py` is likely Flash-Next specific (HF `qwen4_exp`); a Qwen4
  reference needs `qwen4_moe` HF config keys (guess; did not open). `bench/` and `coding_eval/` talk
  HTTP and are geometry-agnostic (guess).
- A real end-to-end fixture needs the GGUF (not present on this host as far as I could check; I did
  not search the whole filesystem: a root-level `find` timed out and I stopped it).

## 7. Chat template, control tokens, reasoning effort

Facts (src/models/qwen/chat_template.{hpp,cpp}, control_tokens.hpp, core/reasoning.hpp):
- Prompt rendering is `QwenChatTemplate::Render` (static). It never evaluates the GGUF's Jinja
  `tokenizer.chat_template`; the GGUF string only picks a `Profile` (`kLegacyChatMl` vs
  `kQwen38Reasoning`) and an SHA-256 check (chat_template.cpp:76-80, 547-574). `GetProfile()` is not
  consumed by the serve path (only persistence_identity writes the fixed string
  `qwen38-reasoning-compiled-v3` and `OfficialTemplateSha256`).
- The pinned-hash enforcement only happens when `IsQwen38Artifact` is true: `general.name` contains
  "Qwen3.8" or the 64-layer/5120-hidden/248320-vocab dense model (chat_template.cpp:82-90). A Qwen4
  GGUF (`general.name` "Qwen4-35B-A3B...", 40 layers, 2048 hidden) is NOT a "Qwen3.8 artifact", so
  `ValidateGgufTemplate` returns true without reading the template (:576-582) and `CreateFromGguf`
  returns a `kLegacyChatMl` profile silently (:560-574). Result: no error, wrong-formatter risk
  invisible. Class D.
- Reasoning effort mapping: `ResolveQwenChatOptions` (chat_template.cpp:32-53) maps provider-neutral
  levels to `{kLow, kMedium, kXHigh}`: minimal/low -> low, medium -> medium, high/xhigh/max -> xhigh.
  `AppendReasoningInstruction` (:144-160) writes, for thinking enabled: low ->
  "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the
  conclusion without unnecessary elaboration."; medium -> nothing; xhigh -> "Reasoning effort is set
  to xhigh. Please think carefully ... clarity in the final answer." The text is placed first in the
  system turn, before tools and the user's system content (:738-747). Thinking disabled -> no
  instruction, and the generation prompt is `<|im_start|>assistant\n<think>\n\n</think>\n\n`
  (:920-929); enabled -> `<|im_start|>assistant\n<think>\n`.
- Control tokens: `kImStart`/`kImEnd`/`kThinkStart`/`kThinkEnd` are string constants in
  control_tokens.hpp; the actual IDs (248045/248046/248068) come from the GGUF vocabulary, and
  `QwenTokenizer::CreateFromGguf` (tokenizer.cpp:332-400) accepts `tokenizer.ggml.pre == "qwen35"`
  (:393). Since Qwen4 shares the Qwen3.5 BPE vocabulary and these three IDs, tokenization and the
  `IsStopToken` path (engine.cpp:420) need no change, provided the Qwen4 GGUF carries
  `tokenizer.ggml.pre = qwen35` (not confirmed, see Unknowns). Class A.

What would need to change for Qwen4 (class D, estimate M):
1. Qwen4 levels are xhigh / high / low / off with the system sentence `Reasoning effort is set to high.`
   (your description). Flash-Next has {low, medium(none), xhigh} with different sentences. Add
   `QwenReasoningEffort::kHigh` (and Qwen4's exact sentence for each of xhigh/high/low, which I
   cannot reproduce without the model's `tokenizer.chat_template`), and a "Qwen4 template family"
   selector in `ChatTemplateOptions` (or a `QwenChatTemplate::Profile::kQwen4Reasoning`) used by
   `AppendReasoningInstruction`, `GenerationPrompt` (does "off" mean `<think>\n\n</think>\n\n` as in
   Qwen3.8? unknown) and `RenderedPromptBound`. The effort mapping in `ResolveQwenChatOptions` must
   become a function of the family: for Qwen4 minimal/low -> low, medium -> ? (Qwen4 has no medium:
   guess high or none), high -> high, xhigh/max -> xhigh, `enabled=false` -> off.
2. Wire the family from the loaded artifact: currently `QwenChatOptions(request, max_context)`
   (inference_backend.cpp:200-210) takes no model identity and `Render` is static. The model identity
   (`Geometry` or a template SHA) must reach `ResolveQwenChatOptions` at the three call sites
   (inference_backend.cpp:201, prompt.cpp:685, :1088, :1410, :1466) and `activation_collection.cpp:116`
   (hard-sets `kMedium`).
3. Pin the Qwen4 GGUF template by SHA (`IsQwen38Artifact` generalization): a Qwen4 artifact should
   FAIL load if its template hash is unknown, as Qwen3.8 does (chat_template.cpp:563), instead of
   silently falling back. Needs the hash(es) of the official and Unsloth Qwen4 templates (not available here).
4. Tool-call/Tool-response syntax: `QwenToolSyntax` (`<tool_call>\n<function=` / `<parameter=`) is the
   Qwen3.5/3.8 XML dialect. Whether Qwen4 uses the same is unknown (Qwen4 may have changed tool
   framing); must be verified from the Qwen4 template, because `ScanQwenToolCall` parses model output
   with these literals.
5. Update `persistence_identity.cpp:44` chat_template id for the Qwen4 formatter (new id, B).
6. Sampling presets (section 4): Qwen4 card advises against presence_penalty 1.5 (IDEAS.md:271).

## 8. Ranked risks

1. HC tensor naming/layout (`hc_*_down_inject` 260 rows vs separate down+inject): loader blocker if
   the premise is right; also determines whether inject is F32 for the fused kernels. Verify first. (M)
2. PLE table is Q8_0, loader and `NgramTable` accept only IQ4_NL/BF16: loader blocker, but small,
   self-contained, CPU-testable. (S)
3. Q6_K anywhere in a UD file (`token_embd`, `output`, `ffn_down_exps`; the Qwen4 down experts are
   now 512-wide so Q4_K/Q6_K are representable): `DeviceModel::Upload` refuses Q6_K. Likely in UD
   quants. Either need a Q6_K path (kernel work) or a conversion at load. (M to L)
4. Chat template/effort/prompt: silent wrong prompt, no pinned hash, "high" mapped to xhigh,
   off-mode suffix unverified, tool syntax unverified. Quality risk, not crash. (M)
5. Kernel fast-path guards on 2560/320/6144/13312/10240 in runtime/*.cpp: all fall back (verified for
   `FusedMixer`, `fused_projection`, attention fused QKV, `half_output`), so correctness should hold
   once the kernels' fallbacks accept the new dims; performance will be below Flash-Next's tuned
   path until templated. (kernels auditor owns the fallback proof.) (L overall, mostly kernels)
6. `blaslt.cpp` `k == 2560` ownership (numerics consistency across pass widths for router/alpha/beta/
   indexer): easy to miss; silent determinism loss. (S)
7. Default `--context 0` = 1,048,576 (4x KV and snapshot budgets per session): memory/startup risk. (S)
8. MTP cost table / policy tuned for Flash-Next EXL3 (perf only). (S to re-measure, no code)
9. Sampling preset, model-name strings, cache identity strings (B). (S)
10. Qwen4 MTP GGUF header shape (block_count 41 + nextn 1 + 41 ratios + `blk.40.*` names) unverified. (S if
    as assumed; could be M if the converter emits a standalone 1-layer file with `blk.0.*`).

## 9. S/M/L summary

- S: geometry table row (done in tree), config_test fixture, Q8_0 PLE (weights.cpp + ngram.cpp + test),
  blaslt `k` parameterization, default-context policy, model-name/identity strings, docs strings, YaRN docs.
- M: HC down+inject fused-tensor binding (including F32 inject conversion), chat template/effort family
  with SHA pin and sampling preset split, MTP file-shape adaptation if converter differs, cost-table audit.
- L: kernel instantiations for 2048/256/16-head/32-v-head/256-expert/512-ff and Q6_K support (kernels
  auditor), operator-test fixtures for each, end-to-end quality verification (correctness first, then perf).

## 10. What I could not determine

- Actual tensor list and dims of the Qwen4 GGUFs (no file found/inspected): exact names for HC mixers
  (`down_inject`), whether `output.weight` exists, which quant types appear (Q6_K?), whether
  `tokenizer.ggml.pre` is `qwen35`, `general.name`, `attention.compress_ratios` length in the trunk
  and MTP files, MTP tensor prefix (`blk.40.` vs `blk.0.`) and `block_count`/`nextn_predict_layers` in
  the MTP file.
- Qwen4's chat template (exact effort sentences, off-mode suffix, whether `<think>` is opened by the
  generation prompt, tool-call syntax, `preserve_thinking` handling).
- Behaviour of `hip::WeightUpload` and `FingerprintArtifact*` with split shards (not opened).
- Whether a Q8_0 dequantizer for 34-byte blocks already exists in `gufo::quant` (likely, not checked).
- tools/qwen38_flash_next/* internals (not opened; guesses above).
- Memory budget on the target box for a 1M-token session (KV math above is mine: 20 KiB/token FP16
  K/V for 10 attention layers; KVarN k4v4 would be about 4x smaller).
