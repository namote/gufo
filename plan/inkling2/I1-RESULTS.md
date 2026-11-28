# I1 results: official → GGUF conversion and verification

Date 2026-11-29, CPU only. The tools are in `tools/inkling2/` and the
formulas in [FORMAT.md](FORMAT.md). The Python venv is
`~/.local/share/inkling2-ref/venv` (Python 3.12, torch 2.15.0+cpu,
transformers 5.24.1).

## Inputs (sha256)

Official `thinkingmachines/Inkling-2-Mini` (`~/projects/models/llm/inkling-2-mini-official/`);
the LFS hashes match the HF API:

```
65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1  model-00001-of-00001.safetensors  (19,526,019,168 B)
7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2  mtp.safetensors                   (635,801,416 B)
7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6  tokenizer.json
a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2  config.json
7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143  hf_quant_config.json
53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc  chat_template.jinja
bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636  tokenizer_config.json
c16f44b3594563d82743ddb0417a2be1bfe3e2000dfad2da4b8f32554593e1a0  special_tokens_map.json
a08737c07a65a8fdf69f7cf086576210e5aad4b241437090b26d7b0c4f7905f7  generation_config.json
d7350adce18c8be4b607f261c8f0f7eabbf720bb7aaf648a43d4f8372bbacc2d  processor_config.json
f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8  tiktoken/tokenizer.model
```

unsloth `unsloth/Inkling-2-Mini-GGUF` revision `8078d149286eec7193795413b9e0643da6d11fa1`
(`~/projects/models/llm/inkling-2-mini-unsloth/`); the hashes match the HF API:

```
2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68  Inkling-2-Mini-UD-Q8_K_XL.gguf   (22,867,452,896 B)
3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0  dspark-Inkling-2-Mini-Q8_0.gguf  (503,889,952 B)
2c165c78790e78a3f45a2d1e9e931083e52ee69d45ff2a0dc9c281fdf1a666e7  mmproj-BF16.gguf                 (641,805,760 B)
```

## Outputs (`~/projects/models/llm/inkling-2-mini-gufo/`)

```
db13de00398349f2e3a5c233cbb1236c64da11fb67ebef7a9d68aab363539ad4  inkling-2-mini-official.gguf         (22,867,452,896 B, 744 tensors)
006fee532e8bc2405bcb107667cdf78e44ab4662b12b84fc999c51374bb45c4e  dspark-inkling-2-mini-official.gguf  (749,404,192 B, 58 tensors)
690151959589fe0be5118501298c2117dbdcfef4675661e27d01fdb6c42657b1  mmproj-inkling-2-mini-official.gguf  (641,805,760 B, 422 tensors)
```

Commands: `python tools/inkling2/convert.py {text,dspark,mmproj}`. Each
writes a `*.sources.json` next to its output, mapping every GGUF tensor
to its official sources. Text conversion takes 43 s with peak RSS 2.2 GB;
DSpark takes 15 s with 5.0 GB (the float64 markov fold); mmproj takes 1 s.

## (a) Our GGUF against the official checkpoint (`verify.py … official`)

Full reports: `~/projects/models/eval/inkling2/verify/verify_{text,dspark,mmproj}.txt`.

| Group | Result |
| --- | --- |
| text: 330 BF16 tensors (attention, embed, unembed with all 201,024 rows, controllers, conv_proj) | **bit-identical** to the official BF16 |
| text: 374 F32 tensors (norms, clips, conv kernels with squeeze or flip+T, rel bias transposed, router, gate bias, attn-res queries, loop_msg_query) | **bit-identical** to the official F32, or to the exact BF16→F32 widening |
| text: 40 NVFP4 experts (layers 0-19) | E2M1 nibbles and E4M3 scale bytes **bit-identical** for all 128 experts of every tensor, after unpacking `block_nvfp4` back to the official order (gate rows = official even rows, up rows = odd rows). Every 16-value block contains a magnitude-6 code; scale bytes 76…126 |
| text: 40 `ffn_*_exps.scale` F32[128] | **bit-identical** to `fl32(amax / 2688.0)`; the denominator is 2688.0 for every tensor |
| text: NVFP4 FP32 dequant | `fl32(kvalues_fp4[n] · ue4m3(s) · scale[e]) == fl32(e2m1[n] · e4m3(s) · fl32(amax[e]/2688))` for all 3,506,176 (nibble, scale byte, expert) triples that occur, and element by element on 4 whole experts per tensor. The only difference: official -0.0 weights (~180 k per `w13` expert) decode as +0.0, which is equal in FP32 |
| text: 8 MXFP8 experts (layers 20-23) → BF16 | **exact**: BF16 widened to F32 equals `e4m3 · 2^(ue8m0-127)` bit for bit for every element of all 128 experts; no value needed rounding |
| text coverage | all 1067 official `model.llm.*` tensors are consumed; tensor set = expectation table (744) |
| text metadata | token count 200,058, eos 200006, chat_template = official file, merges = tokenizer.json, 199,998 BPE strings at their ids, special tokens CONTROL, loop/window/hyperparameters = config |
| DSpark: 27 matrices + 3 BF16 (joint_proj, markov_w1 rows 0-200057) | BF16 **bit-identical** to the official (no Q8_0) |
| DSpark: 22 F32 norms / biases, `mask_embd` (7 copies) | **bit-identical** / exact widening |
| DSpark: `ctx_mix` ×3, `markov_ctx_mix` | equal to `softmax_f32(fuse_weight)` rows (derived) |
| DSpark: `markov_w2.weight` / `.bias` (derived fold `unembed[:200058] @ hidden_out`) | equal to `bf16(f32(f64 fold))` / `f32(f64 fold)`. This is the only rounding in any conversion. The maximum relative error of the BF16 fold against f64 is 0.39 %, the BF16 half-ulp bound of 2^-8 |
| mmproj: 140 BF16 matrices, 282 F32 (patch_embd permuted HWC→CHW, position table, LNs, layer scales, biases) | **bit-identical** / exact widening |

A negative test (flipped bits in an NVFP4 expert, an MXFP8 expert, a BF16
matrix and a `.scale` vector) is reported as 4 FAILs, so the checks are
not vacuous.

**Verdict: the conversion is lossless for every official tensor.** The
NVFP4 nibbles and scales are kept bit for bit, the per-expert scale needs
no ×2 (the ggml `/2` UE4M3 decode cancels against the doubled
`kvalues_fp4`), and MXFP8 → BF16 is exact. The only rounded values are
the derived DSpark `markov_w2` fold, which the upstream engine requires in
this form.

### verify.py output summary

```
text: 897 OK, 0 FAIL -> RESULT text: PASS
dspark: 105 OK, 0 FAIL -> RESULT dspark: PASS
mmproj: 445 OK, 0 FAIL -> RESULT mmproj: PASS
      NVFP4 FP32 identity combinations checked: 3506176
      elapsed 148s, peak RSS 2.27 GB
```

Review: a second reviewer (Codex, 2 rounds) checked the tools and FORMAT.md. Its fixes are applied: strict metadata, shape and type checks in verify.py, compare.py top-k and duplicate handling, rejection of non-finite input in actquant, and narrower FORMAT.md claims.

## (b) Our GGUF against unsloth `8078d149`

| File | Tensors | Metadata |
| --- | --- | --- |
| `Inkling-2-Mini-UD-Q8_K_XL.gguf` | **all 744 identical** in type, shape and bytes: 330 BF16, 374 F32 and 40 NVFP4, including every `ffn_*_exps.scale` | **every KV identical**, including tokens, token types, merges and the chat template. The file sha256 differs only through the order of tensors and KVs |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | 31 identical (28 F32 + `joint_proj`, `markov_w1`, `markov_w2` BF16). 27 differ by design: ours BF16 = official, unsloth Q8_0 (max \|Δ\|/max\|w\| 0.35-0.40 %) | identical except `general.name` (unsloth `Src_B35740`) and `general.file_type` (32 vs 7) |
| `mmproj-BF16.gguf` | **all 422 identical** | all identical |

So unsloth's UD-Q8_K_XL is, tensor for tensor, the lossless conversion of
the official checkpoint; nothing has to be decided against FORMAT.md. Its
DSpark file differs from the official values only in the 27 Q8_0
matrices; our BF16 matrices match the official formula.

**Upstream engine compatibility.** The text GGUF and the mmproj have the
same names, shapes, types and metadata as unsloth, so the upstream engine
reads them. The upstream DSpark loader (`upstream/main:src/models/inkling2/dspark.cpp`,
`I.Q8(...)`) **requires Q8_0** for the 27 layer matrices. Our
official-precision DSpark therefore needs a BF16 path in I3. The
upstream text engine supports only `UD-Q4_K_XL` (dense Q8_0); its
handling of BF16 dense and BF16 layer-20-23 experts is the I3 item
already listed in the plan.

## Reference dumps (I0)

Location: `~/projects/models/eval/inkling2/ref/`. `SHA256SUMS` covers
every `.npz`, and `prompts.json` (sha256 `199cd4f8…`) holds the 4 prompts, rendered with the
official chat template. The template's default thinking-effort system
line comes first; there is no generation prompt, because the model emits
`<|message_model|>` itself. Each dump holds the prompt ids, F32 logits
for every position, top-64 ids and logits, logsumexp, 16 greedy tokens and
a metadata block that includes the sha256 of the int64 ids. Positions per
dump = prompt + 16.

| Prompt | Tokens | ids sha256 (int64 LE) |
| --- | --- | --- |
| capital | 27 | `97f59a86b6c7a22397b0201ef6016d2e1e55d4932958327deba5f5992334d908` |
| code | 28 | `824188daa156fcd54f5a83bccb506fe6ef047ac7b1d8440db6154648fdbb2335` |
| korean | 36 | `902bd40bef81113db19668b5e30434e7295bf9fc2b8c6e4b00727b0188239673` |
| math | 39 | `667ddb090307cf09049fb89078abfbb55aee70be9446325fb635ded1a46abc16` |

Runs: `bf16/*.ra.npz` and `bf16/*.rb.npz` (all 4 prompts), plus the
variants `f32/capital.ra.npz` (`--dtype float32`) and
`hfexact/capital.ra.npz` (`--hf-exact`: transformers' own bf16 path).
Each prompt takes about 6 min on ≤12 threads: a 113 s prefill, then 16
cached steps at 16 s each, dominated by per-expert dequantization. All
greedy continuations start sensibly, e.g. `<|message_model|><|content_thinking|>The user
asks: What is the capital of France? Answer in one`.

`compare.py` (reference first):

| Pair | Prompt | KLD mean | KLD max | top-1 | generated common prefix |
| --- | --- | --- | --- | --- | --- |
| R-A vs R-B | capital | 3.45e-2 | 0.313 | 1.000 | 16/16 |
| R-A vs R-B | code | 6.70e-2 | 0.840 | 0.909 | 16/16 |
| R-A vs R-B | korean | 3.60e-2 | 0.478 | 1.000 | 16/16 |
| R-A vs R-B | math | 3.30e-2 | 0.378 | 0.927 | 16/16 |
| R-A bf16 vs R-A f32 | capital | 4.8e-3 | 0.079 | 0.977 | 16/16 |
| R-A vs `--hf-exact` | capital | 4.0e-3 | 0.044 | 1.000 | 16/16 |

The top-1 misses are near-tie positions inside the system preamble: the
leading greedy match stops at position 5 for code and math. The
activation quantization of R-B moves the distribution about 7-15× more
than either bf16-vs-f32 activations or transformers' bf16 weight and
`amax` rounding. This is the first input for the I3 pass threshold.

### Long-context R-A dumps (top-k + logsumexp only)

These exercise the 1024 sliding window, the relative-bias cutoff at 1024
and log scaling τ (positions above 8192). They live in
`~/projects/models/eval/inkling2/ref/long/` with `SHA256SUMS` and the
prompt JSONs. Each prompt is real text with the official chat template.
The dumps hold top-64 ids and logits plus logsumexp for every position,
with no generation.

The prefill runs in chunks through the transformers cache (`--chunk`).
`selftest_tiny.py` checks that chunked prefill gives bit-identical logits
to one pass on the tiny model (window 8, chunks 3/5/9, τ active). A
second Claude reviewer traced the sliding-window cache, the masks and
`relative_distance`, the conv states, the loop cache copies and the
absolute positions in transformers 5.24.1, and found them equivalent to
one pass; at full scale the GEMM shapes differ, so expect ulp-level
differences rather than bit equality.

| Dump | Source text | Tokens | ids sha256 | Chunk | Wall time | Peak RSS | npz sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `long1k5.ra.npz` | official README.md, HTML stripped | 1476 | `8271c126d3f91c1f43b1f67afea2de3ead8da3cd84e85d8e1677251f26d1338c` | 1024 | 549 s | 5.0 GB | `c5b677ad…169c1c` |
| `long9k.ra.npz` | gufo `docs/KV-CACHE.md` (the text is stored in the prompt JSON) | 9176 | `c6216b2e5a9211e918a892e74463b8a3b6bd9b923188281247a1ea8b61437cc1` | 768 | 3368 s | 7.1 GB | `55f2fc1e…9350b3` |

Both runs used 12 threads; about 280 s per chunk, half of it expert
dequantization.

Teacher-forced next-token top-1 accuracy shows no break at the 1024
window, the chunk boundaries or position 8192:

| Positions | top-1 | mean NLL where the target is in the top 64 |
| --- | --- | --- |
| 9k: 0-1023 | 0.285 | 2.58 |
| 9k: 1024-4095 | 0.373 | 2.37 |
| 9k: 4096-8191 | 0.364 | 2.36 |
| 9k: 8192-9175 | 0.343 | 2.51 |
| 1.5k: whole prompt | 0.423 | ~2.1 |

R-B was not run for these prompts; it is optional.

Peak RSS: reference R-A/R-B 4.49 GB, R-A `--dtype float32` 8.46 GB,
convert ≤ 5.0 GB, verify ≤ 6.3 GB. Production was not touched.
