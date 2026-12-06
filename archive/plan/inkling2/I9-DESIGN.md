# I9 design: Inkling speed on the official weights

Status: design for [I9-BRIEF.md](I9-BRIEF.md), written with the code. Notes:
[I9-NOTES.md](I9-NOTES.md). Branch `ai-tools/port-u4f`, base `f585d787`.

## A. Native MXFP8 experts (layers 20-23)

Storage (fork-only GGUF types, `tensor_ref.hpp`):

| Tensor | Type id | ne | Bytes |
| --- | --- | --- | --- |
| `blk.N.ffn_gate_up_exps.weight` | `MXFP8_E4M3` = 1000 | (2304, 2304, 128) | 1 per value, the official E4M3 code |
| `blk.N.ffn_gate_up_exps.mx_scale` | `UE8M0` = 1001 | (72, 2304, 128) | 1 per 32 values, the official exponent |
| `blk.N.ffn_down_exps.weight` / `.mx_scale` | same | (1152, 2304, 128) / (36, 2304, 128) | |

Rows are de-interleaved to [gate; up] exactly as the BF16 expansion. A value
tensor plus an exponent tensor (rather than one 33-byte block type) keeps
every row 16-byte aligned for the vector loads. Core sizes neither type
(unsized, like NVFP4); `weights.cpp` sizes them at one byte per element.

Decode rule (`mxfp8.hpp`, constexpr, host and device): E4M3 code q times
2^(e-127) to BF16 bits by integer arithmetic. For 10 <= e <= 246 every
non-NaN code is zero or a normal BF16, so the conversion is exact. The
converter refuses other exponents (official: 113-118) and NaN codes.

Exactness: the MXFP8 kernels convert each 8-value chunk to the BF16 chunk the
expansion stores and then run the unchanged BF16 arithmetic (decode
`MoeGemvBf16`, prefill WMMA tiles). So every output equals the BF16-expanded
GGUF bit for bit. Proof chain: `plan_test` checks the rule against an
independent double decode for all 254 x 237 (code, exponent) pairs;
`verify.py` checks bytes == official and rule == official dequant on every
element of the file; `bf16_test` checks MXFP8 kernel == BF16 kernel on the
expansion; the window compares decode logits of the two GGUFs.

The BF16-expanded GGUF stays loadable (it is what llama.cpp and unsloth's
UD-Q8_K_XL read, it is the A/B control for the bit-identity check, and it
costs no code: both formats share every kernel but the weight load).

Bandwidth: experts 20-23 read 8.46 MB per routed expert instead of 15.9 MB
(gate/up 5.31 MB + 0.17 MB exponents, down 2.65 + 0.08). Per decode token:
4 visits x 8 experts = 0.29 GB instead of 0.51 GB of 5.73 GB (-3.9 %).

## B. BF16 WMMA prefill

`hip/prefill_bf16.{hpp,hip}`.

- `SplitBf16`: F32 activations to nt BF16 planes [nt][n][k]. Every term but
  the last truncated, the last rounded to nearest even: nt = 3 is exact for
  normal F32, nt = 1 is the nearest BF16.
- `k_bwmma`: block of 8 waves, 128 weight rows x BN tokens, the 64-k weight
  step staged in LDS as BF16 (MXFP8 converted on the way), activation
  fragments from the planes. Per output: for each 64-k step, for each 16-k
  sub-step, for each term in order: one BF16 WMMA into one F32 accumulator.
  Configurations: BN 128 (2 x 4 waves of 4 x 2 tiles: dense, 128-pair expert
  items) and BN 32 (4 x 2 waves of 2 x 1 tiles: 32-pair items). Both run the
  same per-output sequence.
- Dense: q, gate, rel (one split of the q input), k, v (their own splits on
  global visits), attn_output (split of the attention output). The sink and
  conv-tap projections stay on the padded F32 `SkinnyPrefill`.
- Experts: `MoeRoute` (the integer tier's items), split of the MoE input,
  gate/up + SITU into nt act planes by sorted position, down into the
  per-pair rows, `MoeTail` (as the integer tier).
- The LM head in prefill already runs only for the rows needed (the last
  row, checkpoint rows, the oracle's sink): it stays on the exact
  `GemvBf16`. I8's "the head dominates prefill" does not hold for the
  server path.

Contracts:

- Decode, verification, `VerifyBatch`, `DecodeBatch`, `ProposeBatch`: unchanged
  (VALU kernels).
- Width independence: the per-output WMMA sequence does not depend on the
  tile, the configuration, the ubatch width or the token's place; the split is
  element-wise; `MoeTail` sums slots in order. So the 22 chunkings of
  `inkling2_cache_test` stay bit-identical. `bf16_test` checks sub-range
  launches against full ones and 32- against 128-pair tiles.
- Prefill bits change against the VALU prefill (prefill was bit-identical to
  decode; it is not anymore, as on the UD-Q4 path). Checkpoints and restores
  copy state, so they stay exact.

Term count: **2 terms is the default (user decision, 2026-11-29)**, on the
round-1 numbers: KL against the float32 R-A on `capital` 2.9e-5 (3 terms
4.7e-5, 1 term 1.2e-3, VALU decode 2.6e-6, UD-Q4 1.7e-3); short prompts
against R-A 0.0027-0.0044, every generated top-1 equal; prefill 1,518 /
1,386 tok/s at 4k / 32k against 1,163 / 1,091 for 3 terms. The split's
second term is rounded to nearest, so 2 terms keep about 17 significant
bits of each activation. The windows' `INKLING2_PREFILL_TERMS` control was removed after r5;
the kernels keep taking 1-3 terms (bf16_test checks 3-term exactness).

Accumulation: chaining every k step through one WMMA accumulator biased
2304-long sums toward zero by about 3e-5 relative (bf16_test, round 2: the
gfx11 WMMA's internal sum is not round-to-nearest). Each 64-k step now
accumulates into a fresh partial sum that is added to the F32 total on the
VALU. The wave layout went from 2 x 4 waves of 4 x 2 tiles to 4 x 2 waves
of 2 x 4 tiles (same 128 x 128 block) so the partial sums fit in registers
without spills.

## C. Q8_0 drafter at load

`Drafter::Open(..., DraftPrecision::kQ8_0)` quantizes a BF16 drafter's 27
layer matrices on the host at load (llama.cpp's `quantize_row_q8_0_ref`:
d = amax / 127, q = roundf(x / d), d as FP16 RNE; `dspark_layout.cpp`,
16 threads) and then takes the Q8_0 drafter's code paths (int8 layer
kernels, int8 Markov table). The bytes equal unsloth's
`dspark-Inkling-2-Mini-Q8_0.gguf` (0 of 8,183,808 blocks differ), so
proposals equal the unsloth drafter's. It is the default since round 1
measured the same acceptance and +4 % DSpark (propose 4.6 vs 6.7 ms); the
tools take `--dspark-as-stored` for the BF16 kernels.

## D. Batched decode and verify

Profile per step (4k, r2): one decode 30.5 ms (GEMVs at 89-91 % of DRAM);
verify R=8 66.6 ms = NVFP4 expert union 29.4 (about 36 distinct experts per
visit, inferred from the per-pair kernel's 212 GB/s), dense + head GEMV
18.5 (12.5 for one row), out-proj 4.8, MXFP8 4.9, attention 3.7; batch 8
89 ms (experts 35, GEMV 18.6, attention over 8 sessions' own KV 12.7).
Kept: one GEMV row per wave for multi-token steps (-2.7 % verify R=8,
-3 % batch 8). Rejected: LDS-staged GEMV inputs (+14 % verify R=8, +2.6 %
one-token decode). The expert union is DRAM-bound and the attention per
session's KV is inherent, so the rest of D is the dense GEMV's 6 ms
excess at 8 rows and the ~3 ms of small latency-bound kernels.

## Rooflines (measured ceilings: DRAM 240.0 GB/s, WMMA bf16 55.3 TFLOPS, VALU 26.1 TFLOPS)

| Phase | Work per unit | Ceiling | Achieved (r6) | Share |
| --- | --- | --- | --- | --- |
| Prefill, 4k | 11.8 GFLOP/token (dense 2 terms 2.58 G MAC, NVFP4 2.8, MXFP8 0.51) | 4,690 tok/s | 1,709 tok/s | 36 % |
| C1 decode, 4k | ~5.5 GB/token | 43.6 tok/s | 34.2 tok/s | 78 % |
| Verify R=8, 4k | ~10 GB/step (expert union inferred) | 42 ms | 65.1 ms | 65 % |
| DSpark propose (Q8_0) | ~0.54 GB | 2.25 ms | 4.3 ms | 52 % |

Prefill time (r3 profile, 4096 tokens): fused dense 23 %, NVFP4 experts
(the integer tier's F16 kernels, shared with UD-Q4) 32 %, MXFP8 experts 6 %,
attention 7 %, mix / norm / tail / controller passes 16 %.
