# Inkling 2 Mini: official numerics and the GGUF layout

Format specification, written 2026-11-29. The formulas below are taken from code
and checked against the data. Every claim gives the file and line it comes
from.

## 0. Sources

| Short name | What | Version |
| --- | --- | --- |
| **ckpt** | `thinkingmachines/Inkling-2-Mini`, `~/projects/models/llm/inkling-2-mini-official/` | `model-00001-of-00001.safetensors` sha256 `65e60f51…3539d1` (19,526,019,168 B), `mtp.safetensors` `7c3b6513…a1d2`; full list in `archive/plan/inkling2/I1-RESULTS.md` |
| **HF** | transformers `models/inkling2_loop/modeling_inkling2_loop.py` | 5.24.1 (PyPI), venv `~/.local/share/inkling2-ref/venv` |
| **HF-load** | transformers `core_model_loading.py`, `conversion_mapping.py` | 5.24.1 |
| **4/6** | `fouroversix` PyTorch reference, `src/fouroversix/quantize/pytorch/reference.py`, `utils.py` | 1.0.5 sdist (MIT, read only, not installed) |
| **lcpp** | llama.cpp `conversion/inkling2.py`, `ggml/src/ggml-common.h`, `ggml-impl.h`, `ggml-quants.c`, `src/models/dspark.cpp` | master `115deee8` (2026-11-28) |
| **gufo** | `src/models/qwen38_flash_next/kernels/rocm/mmq/common.hpp` | this tree |
| **unsloth** | `unsloth/Inkling-2-Mini-GGUF` | revision `8078d149` |

transformers 5.24.1 has no DSpark/MTP model. For the drafter the only
reference is llama.cpp (section 6).

## 1. Checkpoint inventory (`hf_quant_config.json`)

| Group | Tensors | Stored as | `compute_dtype` / activation quantization |
| --- | --- | --- | --- |
| attn-res queries (47), `output_query`, router `gate.bias` (24), two cross-pass query tensors | 74 | F32 | float32, none |
| everything else in the text model and the vision tower | 993 | BF16 | bfloat16, none |
| experts `w13`/`w2`, layers 0-19 | 40 | NVFP4: `U8` packed E2M1 + `F8_E4M3` scale + F32 `amax[128]` + F32 `outer_scale_denominator[1]` | `nvfp4`; activations NVFP4 per-token, `fouroversix_mae` (section 4.1) |
| experts `w13`/`w2`, layers 20-23 | 8 | MXFP8: `F8_E4M3` + `U8` UE8M0 scale | `mxfp8`; activations MXFP8 (section 4.2) |
| `unembed` | 1 | BF16 | bfloat16, `fwd_output_dtype: float32` |
| `mtp.safetensors` | 54 | BF16 | bfloat16, none |

Shapes: `w13` NVFP4 `U8[128, 2304, 1152]` + scale `[128, 2304, 144]`;
`w2` `U8[128, 2304, 576]` + `[128, 2304, 72]`; MXFP8 `w13`
`F8_E4M3[128, 2304, 2304]` + `U8[128, 2304, 72]`, `w2` `[128, 2304, 1152]` +
`[128, 2304, 36]`.

## 2. NVFP4 experts (layers 0-19)

### 2.1 Official dequantization

HF-load `core_model_loading.py:772-819` (`Inkling2LoopDequantizeExperts`):

```
byte_to_values[b] = (E2M1[b & 0xF], E2M1[b >> 4])          # :801-803, even element = low nibble
expert_factor     = amax.float() / denominator.float()       # :804   one F32 rounding
values = byte_to_values[codes].view(..., 16) * block_scale[..., None]   # :813, block_scale = f32(e4m3)
values = values * expert_factor[e]                           # :814   one F32 rounding
output = values.to(param dtype)                              # :815
```

E2M1 = {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, …, -6} (`:782`). So the
official value of weight element `k` of row `r` of expert `e` is, in FP32,

    W[e, r, k] = fl32( (e2m1(n[e,r,k]) * e4m3(s[e, r, k // 16])) * F[e] ),   F[e] = fl32(amax[e] / denom)

The inner product `e2m1 * e4m3` is exact in FP32: at most 2 + 4
significant bits, magnitude at most 2688. So `W` is a single correctly
rounded product.

Data facts. `verify.py` asserts the first one for all 40 tensors and
reports the scale-byte range and the block-code count for every expert
(see I1-RESULTS.md); the `max |e2m1 * e4m3|` check was run on layers 0,
13 and 19:

* `outer_scale_denominator` = 2688.0 = 6 × 448 for every tensor.
* Every 16-value block has at least one code of magnitude 6 (code 7),
  and `max |e2m1 * e4m3|` over an expert is exactly 2688. So
  `amax[e] ≈ max |W[e]|`: it is equal up to the one F32 rounding in
  `amax/2688`, and about 15 % of experts differ from it in the last bit.
  The weights were quantized with the static-6 rule:
  block scale = e4m3(block_max / 6 × 2688 / amax).
* Scale bytes are finite and positive, and none are NaN or negative.

**transformers bf16 artifact.** `from_pretrained(dtype=bfloat16)` casts
the *sources* `amax` and `denominator` to bf16 before this op runs (the
comment at `:792` says so). In bf16 mode the factor is therefore
`bf16(amax)/2688`, which carries up to 2^-9 relative error per expert, and
the result is rounded to bf16. `tools/inkling2/selftest_tiny.py`
confirms both bit for bit. In float32 mode transformers keeps `amax` in F32
and matches the formula above. We treat the F32 formula as official:
the checkpoint stores F32 `amax`, and llama.cpp uses F32 as well.

### 2.2 ggml NVFP4 and the per-expert `.scale`

* `block_nvfp4` (lcpp `ggml-common.h:221-227`): 64 values in 36 bytes:
  `d[4]` (one UE4M3 scale per 16 values), then `qs[32]`.
* `dequantize_row_nvfp4` (lcpp `ggml-quants.c:592-615`): in sub-block
  `s`, byte `qs[8s + j]` holds value `16s + j` in its low nibble and value
  `16s + j + 8` in its high nibble. `y = kvalues_fp4[nibble] * ue4m3(d[s])`.
* `kvalues_fp4` = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12} = 2 × E2M1
  (lcpp `ggml-common.h:1124-1128`).
* `ggml_ue4m3_to_fp32(x)` = E4M3 magnitude of `x` × 0.5, and 0 for `x`
  ∈ {0, 0x7F}, ignoring the sign bit (lcpp `ggml-impl.h:533-547`; the
  same in gufo `common.hpp:612-632`, `ggml_hip_ue4m3_to_fp32`).

Hence `kvalues_fp4[n] * ue4m3(s) = (2 e2m1(n)) * (e4m3(s) / 2) = e2m1(n) * e4m3(s)` exactly in FP32.
The 2 and the 1/2 are powers of two, and both products are exact. **The
two factors of 2 cancel, so the per-expert scale holds the plain official
factor:**

    ffn_gate_up_exps.scale[e] = fl32(w13_weight_amax[e] / w13_weight_outer_scale_denominator)
    ffn_down_exps.scale[e]    = fl32(w2_weight_amax[e]  / w2_weight_outer_scale_denominator)

and `fl32(ggml_decode(n, s) * scale[e]) == W[e, r, k]` in FP32 for every
element. **No scale bits change; the conversion is lossless.** (This is
also lcpp `conversion/inkling2.py:196-209`: `outer_scale = a / d`, with
the scale bytes copied by `_repack_nvfp4_rows`, `:68-77`.)
`verify.py` checks this identity exhaustively over every (nibble, scale
byte, expert) triple that occurs in each tensor (3,506,176 triples), and
directly on whole sampled experts.

Caveats:

* E2M1 code 8 is -0.0 in the official table but 0 in `kvalues_fp4`.
  About 180 k weights per `w13` expert are -0.0 officially and +0.0
  after the ggml decode. They are equal in FP32 arithmetic.
* llama.cpp and the upstream engine apply `.scale` to the GEMM output
  (`y = scale[e] * Σ_k decode(w_k) x_k`), not to each weight. That is
  mathematically equal but not bit-identical to `Σ_k W_k x_k`; the
  summation order already differs between any two GEMM implementations.
* A decoder that read the scale as the full E4M3 value, without the /2,
  would need `scale = F / 2`. That is still exact, but the GGUF
  convention is the halved decode.

### 2.3 Layout: nibbles, rows, gate/up

| | official | transformers | GGUF (`inkling2_loop`) |
| --- | --- | --- | --- |
| `w13` rows | `[128, 2304, ·]`, **interleaved**: row `2i` = gate_i, row `2i+1` = up_i | `Interleave(dim=1)` (HF-load `core_model_loading.py:232-251`, mapping `conversion_mapping.py:2657-2667`) → `gate_up_proj[e] = [gate; up]`; `gate, up = gate_up.chunk(2)` (HF `:809-811`) | `ffn_gate_up_exps.weight` ne `(2304, 2304, 128)`: ggml rows 0-1151 = gate (official even rows), 1152-2303 = up (official odd rows) |
| `w2` rows | `[128, 2304, ·]` | `down_proj` unchanged | `ffn_down_exps.weight` ne `(1152, 2304, 128)`, rows unchanged |
| columns | packed byte `j` = elements `2j` (low nibble), `2j+1` (high nibble); scale `k // 16` | — | 64-column blocks; inside a 16-value sub-block, `qs[j] = v[j] | v[j+8] << 4` |

The scale rows are split into even and odd rows the same way as the
weight rows (lcpp `conversion/inkling2.py:80-85`).

## 3. MXFP8 experts (layers 20-23)

### 3.1 Official dequantization

HF-load `core_model_loading.py:807-810`:

    W[e, r, k] = f32(e4m3(q[e, r, k])) * 2^(s[e, r, k // 32] - 127)

The scale tensor `[128, 2304, 72]` for a `[128, 2304, 2304]` weight means
**one UE8M0 scale per row per 32 columns**, so the block is `[1, 32]`. The
`weight_block_shape: [32, 32]` in `hf_quant_config.json` does not describe
the stored data: within a group of 32 rows, only 68-73 % of the rows have
the same scale as the group's first row, so the scales are not shared
across rows. lcpp warns about the same mismatch and uses the stored shapes
(`conversion/inkling2.py:178-182`). The scale bytes are 113…118.

### 3.2 Expansion to BF16 is exact

`e4m3` has 4 significant bits. Multiplying by a power of two in
2^-14…2^-9 keeps the value inside the BF16 normal range (the smallest
magnitude is 2^-9 · 2^-14 = 2^-23, and the BF16 normal range starts at
2^-126). So `W` has at most 4 significant bits and is exactly a BF16
value. `convert.py` checks that the low 16 bits of every F32 value are
zero, and `verify.py` compares every element of all 8 tensors (all 128
experts) bit for bit. The transformers bf16 path gives the same values,
because its `.to(bf16)` is exact here.

### 3.3 The scale rule (inferred from the weights)

Block maximum `|e4m3|` values over 4 experts each of layers 20 and 22
(1.33 M blocks): 240 (8 %), 256, 288, 320, 352, 384, 416, 448 (12 %).
**224 never occurs**, and neither does any value below 240. Under a ceil
rule (`2^s ≥ amax / 448`), `amax/2^s` would fall in (224, 448], and
roughly 5 % of blocks would round to 224. Under the OCP floor rule
(`s = floor(log2 amax) - 8`), it would fall in [256, 512), so 240 could
not occur. The data is consistent with this rule; the quantized maxima
alone cannot prove it, because the pre-quantization values are unknown and
the 5 % estimate assumes a smooth distribution of block maxima:

    s = the smallest integer with amax · 2^-s < 464   (464 = halfway between 448 and the next E4M3 step)

That is, the OCP floor rule, plus one when the block maximum would round
above 448. Whether exactly 464 (a tie that RNE sends to 448) bumps the
scale is not determined. BF16 activations can hit 464 · 2^k exactly, so
this boundary matters for R-B.
torch 2.15's float→E4M3 cast saturates to 448, so it cannot test this
boundary. `actquant.mxfp8_scale_exponent` implements this rule as a
hypothesis: see Open question 2.

## 4. Activation quantization (what R-B emulates)

### 4.1 NVFP4 activations, `fouroversix_mae`, per token

Config: `{"amax_type": "per_token", "block_size": 16, "format": "nvfp4_e2m1",
"rounding": "nearest", "scale_dtype": "float8_e4m3fn",
"scale_selection_rule": "fouroversix_mae"}`. Our reading of fouroversix
1.0.5, with the tensor amax replaced by the amax of each token row
(`actquant.fake_quant_nvfp4_fouroversix_mae`):

```
A      = max_k |x[t, k]|                                  # per token (row of the expert GEMM input)
enc    = (6 * 256) / A                                    # 4/6 reference.py:207-215; 256 = E4M3 max for 4/6 (utils.py:195-201)
s6     = e4m3( max|block| / 6 * enc )                     # reference.py:216-229
s4     = e4m3( max|block| / 6 * enc * 1.5 )               # scale_expansion_factor 1.5 (reference.py:455-460)
x_b    = block * (1 / ((A / 1536) * s))                   # reference.py:231-244, for s in {s6, s4}
q      = fake_quantize_to_e2m1(x_b)                       # reference.py:15-36: round(2x)/2 below 2, round(x) below 4, 2 round(x/2) above
deq    = q * s * A / 1536                                 # reference.py:269-288
choose s4 when Σ|deq4 - block| < Σ|deq6 - block| (strict) # MAE rule, reference.py:293-305
```

The expert GEMM then uses `deq` in place of the input. Both expert GEMM
inputs are quantized: the bf16 normed hidden state that feeds `w13`
(routing weights multiply the `w2` output, not the input), and the
SwiGLU output that feeds `w2`. Rows with `A = 0` give zeros.

### 4.2 MXFP8 activations

Config: `{"block_size": 32, "format": "mxfp8_e4m3", "rounding": "nearest",
"scale_dtype": "ue8m0"}`. For each 32-element block along K, we use the
scale rule of section 3.3 and `q = e4m3_rne(x · 2^-s) · 2^s`
(`actquant.fake_quant_mxfp8`).

## 5. Forward pass as the official code computes it

Line numbers are for HF 5.24.1 `modeling_inkling2_loop.py`. `RMS(v)` is
`v · rsqrt(mean(v²) + 1e-6)` in F32. "bf16" marks where transformers
rounds the activation in its bf16 mode.

| Op | Formula | HF lines |
| --- | --- | --- |
| token embedding | `x0 = RMSw(embed[id]; embed_norm)` (normed only for token ids) | 1240-1246 |
| RMSNorm | `bf16(w · RMS(x))` with the weight applied in F32 | 731-748 |
| unweighted RMS | `RMS(x)`, eps 1e-6 | 67-77 |
| attention residual (`attention_input`, `mlp_input`, `final_input`) | states = [finished blocks…, current partial]; `S = RMS(states)`; `p = softmax_j(q · S_j / √2304)` (no mask); out = `Σ p_j S_j` (normalized states). Global layers use 3 queries (q, k, v inputs) | 828-853, eager 111-142 |
| block bookkeeping | at `layer % 6 == 0` the layer input is appended to the block states and the residual restarts from `attn_out`; otherwise `residual = input + attn_out` (F32) | 902-905 etc. |
| layer output | `bf16(residual + post_mlp_conv(moe))` | 910, 997, 1062, 1149 |
| Q projection | `Q = Wq · in_q`, per head (24 × 128); `ScaledL2Clip`: `x = x · scale[h]`, `x · min(1, 22.627 / (‖x‖ + 1e-6))`; global layers then multiply by `τ` | 458-476, 190-203, 223-237 |
| log scaling `τ` | `τ = 1 + 0.1 · ln(max((pos + 1) / 8192, 1))`, global layers only, on Q and R after the clip | 205-221 |
| K / V projection | `y = Wk · in_k` (or `Wv · in_v`) → short conv → K: L2 clip to 22.627 with no scale; V: unweighted RMS per head | 478-529 |
| static short conv (SWA K/V, all `attn_sconv`, `mlp_sconv`) | `y_t = (x_t + Σ_{i=0..3} w[c, i] x_{t-3+i}) / √5`, F32, zero history | 329-394 |
| dynamic short conv (global K/V) | `w = static_weight[lag, c] + weight_proj(in)[head(c), lag]`; `y_t = (x_t + Σ_{lag=0..3} w[lag] x_{t-lag}) / 3` (√(2·4+1)) | 396-456 |
| relative bias | `R = L2clip(scale ⊙ Wr in_q, 8.0)` (× `τ` on global layers); `bias[h, q, k] = (R_h · proj)[d]` for `0 ≤ d = q - k < 1024`, else **0** (not clamped) | 239-271, distance 1249-1269 |
| sink | `sink_h = Ws · in_q`; `softmax([scores, sink])[:-1]` in F32, with zero value | 128-141, 619, 710 |
| attention | `scores = Q·K / √128 + bias + mask`; SWA layers mask keys with `q - k ≥ 1024`; GQA 3:1 | 111-142 |
| output gate | `o = Wo · bf16(attn · σ(Wg in_q))` | 531-544 |
| post-attention conv | static conv on `o` (2304 channels) | 899, 1051 |
| loop message gate | `g = Down · [RMS(h), RMS(m)]` (BF16 weight, F32 input cast to bf16), `forget = tanh(Forget · g)`, `gain = tanh(Gain · g)` (F32 weights); `h' = (1 - forget) h + gain m` | 79-96 |
| messages | `MessageAttentionResidual`: query `[12, 4, 2304]` (q, k, v, mlp) over `RMS([prev pass blocks after the first core block…, prev pass output])` | 145-174, 1398-1426 |
| loop schedule | prelude 0-5; core 6-17 three times, each pass restarting from the prelude output and blocks, passes 2 and 3 with messages from the previous pass only; postlude 18-23; separate cache slot per pass (`cache_offset`) | 1363-1441 |
| router | F32: `logits = Wg · h`, `s = σ(logits)`, `idx = top8(s + bias)`, `w = s[idx] / (Σ s[idx] + 1e-20) · 8` | 1152-1173 |
| experts | `[g, u] = W13 · h`; `a = bf16(4 tanh(g/4) · σ(g) · 25 tanh(u/25))` (σ sees the raw g); `y = Σ_e w_e · (W2[e] · a)` accumulated in F32 | 760-812 |
| final | `y = final_input(blocks, h)`, `RMSw(y; norm)`, `logits = 30 tanh(lm_head(y) / 30)` | 1442-1443, 1533-1535 |
| vocab | the lm_head keeps only the first 200,058 rows (`Inkling2UnpadVocab`, HF-load `core_model_loading.py:856-882`); the GGUF keeps all 201,024 rows, and the engine drops rows 200,058+ after the softcap | |

**Logit precision.** `hf_quant_config.json` gives `unembed`
`fwd_output_dtype: float32`, but HF computes `self.lm_head(h).float()`,
which rounds the bf16 GEMM output to bf16 first (`:1534`). R-A follows the
config: BF16 weights, F32 accumulate, and an F32 output that is not
rounded.

**Residual precision.** HF rounds each layer output to bf16 (`:910`).
llama.cpp keeps the residual in F32. R-A follows HF in its default bf16
mode; `--dtype float32` gives the F32-residual variant.

**End of generation.** The only end-of-generation token is 200006
`<|content_model_end_sampling|>`: `config.json` `eos_token_id`,
`generation_config.json`, `special_tokens_map.json` `eos_token`, and the
GGUF `eos`/`eot` keys all name it. `<|end_message|>` (200010) ends every
message, including the model's thinking and tool-call messages, inside one
turn. `<|endoftext|>` (199999) is the pad token. Neither may be treated as
end of generation.

### 5.1 GGUF tensor mapping (text, `inkling2_loop`)

| official (`model.llm.` prefix) | GGUF | transform | type |
| --- | --- | --- | --- |
| `embed.weight` | `token_embd.weight` | — (201,024 rows) | BF16 |
| `embed_norm.weight` | `token_embd_norm.weight` | widen | F32 |
| `unembed.weight` | `output.weight` | — (201,024 rows) | BF16 |
| `norm.weight` | `output_norm.weight` | widen | F32 |
| `attn_res.output_query` | `output_res_query.weight` | — | F32 |
| `attn_res.attn_queries.{i}` | `blk.{i+1}.attn_res_query.weight` | — (`[3, 2304]` on 5, 11, 17, 23) | F32 |
| `attn_res.mlp_queries.{i}` | `blk.{i}.ffn_res_query.weight` | — | F32 |
| `middle_cycle_cross_pass_queries` (q) / `_kv_queries` (kv), `[24, 2304]` | `blk.{6+j}.loop_msg_query.weight` `[4, 2304]` | `stack(q[2j], kv[2j], kv[2j+1], q[2j+1])` (same as HF `Inkling2LoopMergeMessageQueries`, `core_model_loading.py:823-853`) | F32 |
| `layers.i.attn.{wq_du, wk_dv, wv_dv, wo_ud, gate_attn, wr_du, attn_sink_proj}` | `attn_{q, k, v, output, gate, rel, sink_proj}` | — | BF16 |
| `attn.q_l2_clip.scale`, `attn.rel_l2_clip.scale` | `attn_q_clip`, `attn_rel_clip` | widen | F32 |
| `attn.rel_logits_proj.proj` `[16, 1024]` | `attn_rel_bias` ne `(16, 1024)` | transpose | F32 |
| SWA `attn.{k,v}_sconv.weight` `[1024, 1, 4]` | `attn_{k,v}_conv` ne `(4, 1024)` | squeeze (tap 3 = current token) | F32 |
| global `attn.{k,v}_sconv.static_w` `[4, 1024]` (lag 0 = current) | `attn_{k,v}_conv` ne `(4, 1024)` | `flip(0).T` | F32 |
| global `attn.{k,v}_sconv.weight_proj` `[32, 2304]` | `attn_{k,v}_conv_proj` | — | BF16 |
| `attn_norm` / global `{q,k,v}_input_norm` | `attn_norm` / `attn_{q,k,v}_inp_norm` | widen | F32 |
| `attn_sconv.weight`, `mlp_sconv.weight` `[2304, 1, 4]` | `attn_post_conv`, `ffn_post_conv` | squeeze | F32 |
| `mlp_norm`, `mlp.gate.weight`, `mlp.gate.bias` | `ffn_norm`, `ffn_gate_inp`, `exp_probs_b.bias` | widen / — | F32 |
| `controllers.{attn,k,v,mlp}.{down,gain,forget}_weight` (layers 6-17) | `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` | — | BF16 |
| `mlp.experts.w13_weight` (+ scale, amax, denom), 0-19 | `ffn_gate_up_exps.weight` NVFP4 + `.scale` F32[128] | section 2 | NVFP4 |
| `mlp.experts.w2_weight` (+ …), 0-19 | `ffn_down_exps.weight` NVFP4 + `.scale` | section 2 | NVFP4 |
| `mlp.experts.w13/w2_weight` (+ scale), 20-23 | `ffn_gate_up_exps` / `ffn_down_exps` | section 3, deinterleave | BF16 |

"Widen" means BF16 → F32, which is exact. The metadata keys are the ones
in lcpp `conversion/inkling2.py:261-289, 363-369`.

## 6. DSpark drafter (`mtp.safetensors` → `dflash` GGUF)

transformers has no implementation. The layout follows lcpp
`conversion/inkling2.py:400-558`, and the arithmetic follows lcpp
`src/models/dspark.cpp:192-420` (vLLM is cited there for the markov fold).

* `fuse_weight` `[4, 4]` → `blk.{i}.ctx_mix.weight` = `softmax_f32(fuse[i])`
  for the 3 draft layers, and `markov_ctx_mix.weight` = `softmax_f32(fuse[3])`.
  This is a derived value; we compute it exactly like lcpp, and it is
  identical to unsloth's.
* `mask_embed` `[2304]` → `mask_embd.weight` `[7, 2304]` (7 copies), F32.
* `markov_head.markov_w1` → `markov_w1.weight`, first 200,058 rows, BF16.
* `markov_w2 = unembed[:200058] @ markov_head.hidden_out.weight`
  (`[200058, 256]`), and `markov_w2.bias = unembed[:200058] @ hidden_out.bias`.
  These are **derived** tensors: the official head computes
  `lm_head(hidden_out(latent))`. Both are computed in float64, then
  written as `bf16(f32(·))` for the weight and `f32(·)` for the bias (lcpp
  `:394-397, 478-487`). This is the only place where the conversion
  rounds (the maximum relative error is in I1-RESULTS); it is bit-identical
  to unsloth's file, and the upstream engine reads exactly this.
* `markov_head.rnn_proj` → `joint_proj` (BF16 weight, F32 bias). The
  recurrence (lcpp `dspark.cpp:362-379`):
  `joint = concat(state (256), markov_w1 row of the previous token (256), h_i (2304), f_ctx (2304))`; `gate = σ(j0)`,
  `cand = tanh(j1)`; `state = cand + gate (state - cand)`;
  `latent = tanh(j2)`; `logits_i = 30 tanh((base_i + markov_w2 latent + b) / 30)`.
* The 3 transformer layers (q/k/v/o, q_norm/k_norm, `k_proj_ctx`,
  `v_proj_ctx`, `k_norm_ctx`, `dflare_norm` → `ctx_norm`, SwiGLU
  9216) stay in **BF16**; unsloth has them as Q8_0.
* `token_embd_norm` comes from the target's `embed_norm`, and the
  anchor row uses the target embedding.

## 7. Vision tower (mmproj, `clip` / `inkling2v`)

lcpp `conversion/inkling2.py:561-615`: the
`patch_embedding.weight [1024, 1200]` (HWC patches) becomes
`v.patch_embd.weight` F32 `[1024, 3, 20, 20]` through
`reshape(1024, 20, 20, 3).permute(0, 3, 1, 2)`. `proj_in` / `proj_out` become
`mm.1` / `mm.2`, `ls_{1,2}.gamma` become `ls{1,2}.weight`, and `ln_pre`
becomes `v.pre_ln`. The matrices are BF16 and the vectors, biases and
embeddings are F32 (exact widening).

## 8. What R-A and R-B compute (`tools/inkling2/reference.py`)

* The model code is transformers' own `Inkling2LoopForCausalLM`, with
  eager attention. Only the expert module and the weight loading are
  replaced. `selftest_tiny.py` checks this against `from_pretrained` on a
  random tiny checkpoint in the official format: the non-expert
  parameters match bit for bit, and in `--hf-exact` mode the experts and
  logits match exactly (max |Δlogit| = 0); the F32 model is within
  4.9e-5. The selftest does not validate R-B. An independent run of the
  fouroversix reference function bodies (second-reviewer check, 2026-11-29) matched
  `fake_quant_nvfp4_fouroversix_mae` exactly on a 16×256 test input.
* **R-A** (default `--mode ra --dtype bfloat16`): official F32 expert
  weights (no bf16 `amax` artifact and no bf16 weight rounding), bf16
  activations where transformers rounds them, and F32 logits.
* **R-B** (`--mode rb`): R-A plus section 4 applied to both expert GEMM
  inputs.
* `--dtype float32`: every activation in F32. `--hf-exact`: reproduces
  transformers' bf16 path exactly.
* `--chunk N --save-logits topk`: prefills in N-token pieces through the
  transformers cache (equivalent to one pass, see I1-RESULTS) and keeps
  only the top-k ids and logits plus logsumexp per position. This is how
  the 1.5k and 9k long-context dumps were made within the 10 GB RSS limit.

## Pass thresholds: R-A is the anchor, R-B an envelope

Engine pass thresholds (I3, I8) are anchored to **R-A**, which uses the
official weights exactly as dequantized here. **R-B is an envelope only**:
it shows roughly how far NVIDIA-style activation quantization moves the
outputs. It is not a target, because three of its inputs are unverified
(Open questions 1-2): the extent of the per-token amax, the 256-versus-448
E4M3 block-scale constant, and the MXFP8 scale rule. An engine that lands
between R-A and R-B is not thereby "closer to official" than one at R-A.

## Open questions

1. **Per-token amax extent for NVFP4 activations.** We take the amax over
   the whole GEMM input row: K = 2304 for `w13` and 1152 for `w2`. The
   official kernels could instead use a per-token amax over a tensor-parallel
   shard, or a different 4/6 encoding constant (256 versus 448). The
   evidence is the config string plus fouroversix 1.0.5. There is no
   public Inkling runtime code. R-B is therefore "our best emulation",
   not bit-exact.
2. **MXFP8 activation scale rule.** Section 3.3 is inferred from the
   *weights*. We assume the activations use the same rule. The likely
   alternative, DeepGEMM's ceil(amax/448), would change about 5 % of
   block scales by one binade.
3. **`weight_block_shape [32, 32]` for MXFP8.** The stored data has one
   scale per 1 × 32 block. Every loader we know (transformers, llama.cpp)
   uses the stored shapes; we do too.
4. **NVFP4 decoders that drop the sign of zero.** This is harmless for
   arithmetic. A bit comparison of decoded weights must treat -0 and +0
   as equal.
5. **DSpark has no transformers reference.** The drafter numerics are as
   in llama.cpp (and vLLM according to llama.cpp's comments). A pure-F32
   recompute of `lm_head(hidden_out(·))` would avoid the folded-matrix
   rounding in `markov_w2`, but the upstream engine requires the fold.
