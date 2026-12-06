# I7a design: official-precision DSpark and fast BF16 decode paths (D3, D4)

Status: design for [I7A-BRIEF.md](I7A-BRIEF.md), written before the code.
Running notes: [I7A-NOTES.md](I7A-NOTES.md). Branch `ai-tools/port-u4f`,
base `1f084fc7`. No GPU run backs any number below: the costs are bandwidth
arithmetic on the measured gfx1151 ceilings of
[GFX1151-KNOWHOW](../../docs/GFX1151-KNOWHOW.md) (DRAM read 240 GB/s, BF16
WMMA 55 TFLOPS, VALU FP32 FMA 24.8 TFLOPS) and on upstream's measured
UD-Q4_K_XL decode (47.4 tok/s at depth 0). I8 measures.

## 1. Where the official GGUF falls off the fast tier today

`Engine::Impl::LayerFast` marks a layer fast only for Q8_0 projections and
Q8_0/NVFP4 experts; `head_fast` only for a Q8_0 LM head. For
`inkling-2-mini-official.gguf` every layer has `proj = oproj = false`,
`tiny = true` (BF16 sink and conv-tap projections), `moe = NVFP4` on 0–19 and
`-1` on 20–23, and `head_fast = false`. Hence:

| Path | Today | Needed for `batch_capable()` |
| --- | --- | --- |
| q / gate / rel / k / v (+ sink, conv taps) decode | `GenericG` (`kk::Gemm`, T = 1) per matrix | one launch over all five (+ tiny), any `nb` |
| attn_output decode | `GenericG` | BF16 GEMV, K = 3072, any `nb` |
| experts 20–23 decode | `RouteBuild` + `kk::MoeGemm` for 8 pairs (one token) | expert-grouped BF16 GEMV for 8 `nb` pairs |
| experts 0–19 | NVFP4 fast path | unchanged |
| LM head decode | `kk::Gemm` + `Softcap`, one row | BF16 GEMV + softcap, any `nb` |
| dense prefill (G) | `kk::Gemm` 8-token tiles: the weights stream once per 8 tokens | same arithmetic, weights read once per 256 tokens (§4.4) |
| DSpark | refused (`AttachDrafter`: Q8_0 embedding and head; `Drafter::Open`: Q8_0 layers) | BF16 drafter, BF16 embedding row, BF16 proposal head |

`DecodeBatch`, `VerifyRows` (> 1), `VerifyBatch`, the runner's batched plans
and DSpark all key off `batch_capable()`.

## 2. The exactness rule decides the kernel family

Two contracts constrain the arithmetic, besides the brief's rule (exact
BF16→F32, F32 accumulation, no int8/F16 activations on BF16 weights):

1. `Engine::Verify`: row i of a verification is **bit for bit** a one-token
   decode of tokens[0..i]. `VerifyBatch` and `DecodeBatch`: every row equals
   that session's lone decode. So a row's arithmetic must not depend on how
   many rows the step has.
2. `Drafter::ProposeBatch`: each session's drafts equal a lone `Propose`.

The Q8_0 tier meets (1) across GEMV and int8 WMMA because its WMMA entries
are **integer** sums (exact in any order) and the float work around them is
replayed in the GEMV's order. A BF16×F32 product sum is a float sum: a BF16
WMMA (16×16×16, internal summation order fixed by the hardware) cannot equal
a VALU GEMV row bit for bit, and a decode step of one row cannot use the
WMMA without paying 16× the tile compute (§3). So:

- **Decode, verification, batched decode: VALU FP32 FMA**, one weight row
  per wave, the per-row and per-token order of the generic `gemm_k` exactly:
  lane `l` takes 8-element chunks `l, l + 32, …`; per chunk
  `s = fma(w7, x7, … fma(w0, x0, 0))`; `acc += s`; xor butterfly 16…1;
  lane 0 writes (then `softcap · tanh(acc / softcap)` for the head, `acc · scale[e]`
  for experts). I checked the built `gemm_k<30,1>` ISA: it is exactly this
  chain (`v_fma_f32 …, 0` then `v_fmac_f32`, then `v_add_f32` into the
  accumulator). The new kernels write the FMAs explicitly, so **every BF16
  output is bit-identical to the generic tier** (prefill, decode, any width),
  not merely "same math". Contract (1) and (2) follow because the row's
  arithmetic never sees the other rows.
- **No activation rounding** anywhere on BF16 weights: x is read as F32.
  The int8 two-plane `quant_act` of the Q8 tier is not used for BF16, and no
  option for it is added.
- **WMMA BF16 is kept for where width-independence is per token, not per
  step: prefill.** An exact split (x = hi + mid + lo, three BF16 terms,
  exact for normal F32; three WMMAs per tile, products exact, F32 sums)
  would make prefill compute-light (§4.4), but it changes prefill bits
  relative to decode-free prefill today and needs its own qualification.
  Not implemented here (decision D7a-3).

## 3. Memory and bandwidth math (per decoded token, one session)

Shapes: dense per visit q 3072×2304, gate 3072×2304, k/v 1024×2304, rel
384×2304, out 2304×3072, sink 24×2304 (+ 2 × 32×2304 conv taps on global
visits) = 26.89 M weights. 48 visits (the core 12 layers three times).
Experts: gate_up 2304×2304, down 2304×1152 = 7.96 M weights per expert, 8 per
visit; NVFP4 on 44 visits (0–5, 3 × 6–17, 18–19), BF16 on 4 (20–23). Head
200,058 × 2304.

| Part | UD-Q4_K_XL (Q8_0 + NVFP4) | official (BF16 + NVFP4) |
| --- | ---: | ---: |
| dense (48 visits) | 1.372 GB (1.0625 B/w) | 2.582 GB (2 B/w) |
| controllers (24 msg visits, BF16 copies) + router (48) | 0.141 GB | 0.141 GB |
| experts 0–19 NVFP4 (44 visits × 8 × 4.48 MB) | 1.577 GB | 1.577 GB |
| experts 20–23 (4 visits × 8) | 0.271 GB (Q8_0, 8.46 MB/expert) | 0.510 GB (BF16, 15.9 MB/expert = 3.55 × NVFP4) |
| LM head (text rows) | 0.490 GB | 0.922 GB |
| **total weights / token** | **3.85 GB** | **5.73 GB** (1.49 ×) |

Upstream measures UD-Q4_K_XL at 47.4 tok/s (21.1 ms) at depth 0, i.e. an
effective 183 GB/s including attention and launch latency. At the same
efficiency the official file decodes in 5.73 / 0.183 ≈ **31 ms (≈ 32 tok/s)**;
the DRAM ceiling bounds it at 23.9 ms (42 tok/s). VALU cost: one FMA per
weight per row plus a shift/and per weight pair: at 120 G weights/s (240 GB/s
BF16) that is ≈ 1.5 % of the FP32 FMA rate per row; 8 rows ≈ 10 %, 64 rows ≈
70 % (still under the DRAM time, so even 64-row copy-draft verifications stay
bandwidth-bound with one weight read).

Batched decode of B sessions: dense + head (3.50 GB) once, experts per
distinct expert. Independent routing gives `128 (1 − (120/128)^B)` distinct
experts per visit (B = 4: 29, B = 8: 52); the shared-prompt bench routes far
more alike (upstream: 8 users 190 tok/s against 47 for one). Upper bound at
B = 8: 3.64 + 10.2 (NVFP4) + 3.28 (BF16) = 17.1 GB per step.

Verification of 8 rows of one session (DSpark anchor + 7): dense + head once
(3.50 GB ≈ 19 ms at 183 GB/s) plus the experts of the 8 consecutive rows
(upstream's UD-Q4 cost model: 55 ms for 8 rows against 20 ms for one; scaled
by our 1.88 × layers-20–23 expert bytes, ≈ 51 ms): **≈ 70 ms per 8-row
step against ≈ 31 ms for one token**. DSpark therefore pays from about 2.3
accepted tokens per cycle; the runner's width policy measures the real costs
online.

Drafter (§5) per proposal: layers 247.5 M weights (BF16 495 MB, Q8_0 263 MB),
proposal head 65,536 rows (BF16 302 MB, Q8_0 copy 160 MB), Markov low-rank
table per step (BF16 33.5 MB, int8 16.8 MB; up to 7 steps). BF16 drafter
≈ 1.03 GB ≈ 5.7 ms per propose, against ≈ 0.54 GB ≈ 3.0 ms for the Q8_0
drafter. Injection per committed token: 3 × (k_ctx + v_ctx) = 14.2 M
weights, 28 MB BF16.

Memory: no new weight copies for the target (the BF16 kernels read the file's
tensors); the BF16 proposal head reads the target head's rows through an
index map instead of a 160 MB Q8_0 copy; the drafter adds a 33.5 MB
transposed BF16 Markov table (in place of the 16.8 MB int8 one).

## 4. Kernels

New files `src/models/inkling2/hip/fast_bf16.{hpp,hip}` (namespace `fast`).

### 4.1 `GemvBf16` — fused BF16 GEMV over up to 8 matrices

```
struct Bf16Mat  { const void* w; int rows; int in; float* y; int ys; const int* rowmap; };
struct Bf16Gemv { Bf16Mat m[8]; int n; int k; const float* x; int ldx; int nb; float softcap; };
```
y_m[b·ys + r] = W_m[rowmap ? rowmap[r] : r] · x[b·ldx + in·k] for tokens
b < nb, K ∈ {1152, 2304, 3072, 9216}.

- Wave = a tile of R rows of one matrix (R = 2 for K ≤ 2304, R = 1 for
  3072 and 9216: the register budget, §4.5), block = 8 waves; the tiles of every matrix are concatenated (a tile never straddles
  two matrices), so q | gate | rel | k | v | sink | k-taps | v-taps is one
  launch with each matrix's own input and output stride (DLayer's d_proj,
  d_sink, d_dyn layouts unchanged).
- Each lane loads its row chunks once into registers (K/256 uint4 per row:
  9 for 2304, 12 for 3072, 5 for 1152 with a guard, 36 for 9216) and then
  walks the tokens in groups of 8, reading x as float4 from global memory
  (L0/L1 hits after the first wave). The weights are therefore read once
  from DRAM per launch, whatever nb is.
- grid.y splits the tokens into groups of 256 (prefill, injection); decode
  and verification steps (nb ≤ 64) are one group.
- Order: §2 (bit-identical to `kk::Gemm`, softcap as `kk::Softcap`).

### 4.2 `MoeGemvBf16` — expert-grouped BF16 GEMV

out[p·ldo + r] = scale[e] · W_e[r] · x[(gdiv ? p / gdiv : p)·ldx] for every
(token, slot) pair p, e = ids[p], grouped by `MoeRouteGroup` (existing
kernel): grid (row tiles, used-expert slot); a block reads its expert's rows
once into registers and loops over that expert's pairs (≤ nb). Same per-pair
arithmetic as `kk::MoeGemm` (`v · scale`, scale 1 when absent). The decode
MoE of a BF16 layer becomes:

`Router → MoeRouteGroup → MoeGemvBf16(gate_up) → kk::Situ → MoeGemvBf16(down) → kk::MoeCombine → ConvResid(nsum 0)`

i.e. the generic sequence with its two GEMMs replaced: bit-identical to the
generic decode for one token, and valid for 8 · nb pairs.

### 4.3 Engine dispatch (`engine.cpp`, kernel-dispatch parts only)

`LayerFast` gains `bproj` (q, gate, rel, k, v BF16 with K 2304; the sink and
conv taps join the same launch when BF16, else `fs::Tiny`), `boproj`
(attn_output BF16), `bmoe` (both expert tensors BF16, n_ff 1152);
`Impl::head_bf16`. DLayer takes the Q8_0 branch first (unchanged), then the
BF16 one, then the generic one. `BatchCapable()` accepts per layer
(proj ∨ bproj) ∧ (oproj ∨ boproj) ∧ tiny ∧ (moe ≥ 0 ∨ bmoe), and
(head_fast ∨ head_bf16). The decode prefetch (`TouchList`) also covers BF16
layers; `CalibrateDecodePrefetch` keeps it only where it pays, as today.
The Q8_0/NVFP4 branches and the UD-Q4_K_XL classification are untouched, so
that file runs exactly the code it runs now (checked by the plan test, §6).

### 4.4 Prefill

`G()` (prefill GEMMs: q/k/v/gate/rel/output projections and the LM head
rows) routes BF16 matrices of a supported K to `GemvBf16`: bit-identical
outputs, weights read once per 256 tokens instead of once per 8. For a
4,096-token pass that removes ≈ 1.3 TB of DRAM traffic (48 visits × 53.8 MB ×
512 tiles) and leaves ≈ 5.3 T FMA on the VALU (≈ 0.45–0.9 s); the expert GEMMs
of layers 20–23 keep `kk::MoeGemm` (VALU-bound already, rows re-read from
L2). A BF16 WMMA prefill (§2) is decision D7a-3.

### 4.5 Kernel shapes summary

| Kernel | Block | Grid | VGPRs (b1 build) |
| --- | --- | --- | --- |
| `k_bgemv<1152, 2>` | 256 (8 waves × 2 rows) | (⌈tiles / 8⌉, ⌈nb / 256⌉) | 127 |
| `k_bgemv<2304, 2>` | 256 | same | 233 |
| `k_bgemv<3072, 1>` | 256 (8 waves × 1 row) | same | 134 |
| `k_bgemv<9216, 1>` | 256 | same | 190 |
| `k_bmoe<2304, 2>` | 256 | (⌈rows / 16⌉, min(128, 8 nb) slots) | 234 |
| `k_bmoe<1152, 2>` | 256 | same | 127 |

The widening of a lane's weights (shift / mask) does not depend on the
token, so the compiler keeps the widened F32 weights across the token loop:
twice the weight registers, but one FMA per weight and token instead of
two VALU operations (prefill is VALU-bound, §4.4). That fits up to 18 chunks
per lane (K 2304 with two rows, K 3072 with one); the 36 chunks of K 9216
(only the drafter's down projection) are made opaque per token (an empty
`asm volatile`) and widened per token. A token's input loads are fenced in
groups of three chunks (`__builtin_amdgcn_sched_barrier`). At 233 VGPRs the
K-2304 kernels hold 6 waves per SIMD, each with 2 rows × 4.6 KB of weight
loads in flight (≈ 4.4 MB over the 80 SIMDs, well above the DRAM
bandwidth-latency product), so decode stays bandwidth-bound.

## 5. DSpark at official precision (D4)

**Choice: BF16 drafter kernels (the brief's preferred option), not a
load-time Q8_0 conversion.** Reasons: the proposals then come from the
official drafter weights as stored (BF16, exact widening, F32 activations
and accumulation), with no derived Q8_0 copy, no conversion pass at load and
no extra artifact to qualify; the cost is ≈ 2.7 ms more per propose (§3),
which the width policy accounts for. The Q8_0-at-load fallback stays
available as decision D7a-1 if I8 shows the propose cost eats the gain.
Verification is unchanged: the target verifies every proposal exactly, so
drafter precision affects only acceptance.

`Drafter::Open` reads the 27 layer matrices as all-Q8_0 (unsloth, today's
path, unchanged) or all-BF16 (ours); a mix is refused. `Drafter::Target`
gains the target's embedding and head types. Each part follows its own
tensor's type:

| Part | Q8_0 drafter (unchanged) | BF16 drafter |
| --- | --- | --- |
| anchor embedding row | Q8_0 row (target Q8_0) | BF16 row when the target embedding is BF16 (either drafter) |
| layer GEMVs | F16 activations → int8 WMMA `Gemv8N` | `GemvBf16` on F32 activations |
| attention output, SwiGLU | F16 | F32 (`out` / `out32` beside the F16 outputs) |
| proposal head (65,536 largest-`markov_w1` rows) | Q8_0 copy + `Gemv8` (target Q8_0) | `GemvBf16` with the row map over the target's BF16 head (target BF16) |
| Markov low-rank table `markov_w2` | int8 transposed + per-row scale | BF16 transposed `[256][R]`, exact |
| injection (k_ctx, v_ctx) | `GemmDense` / `Gemv8N` | `GemvBf16` on the F32 mixes (`ldx = 4 · 2304`) |

The 65,536-row proposal head is a vocabulary restriction of the proposals
(upstream: same acceptance as the full head, which cost 9 %), not a
precision change; kept (decision D7a-2 if exactness to the full head is
wanted). The drafter's context K/V stay F16, like the target's KV.

The pure parts of the loader (drafter type, target compatibility) move to
host-only `dspark_layout.{hpp,cpp}` so the CPU test covers them.

## 6. Tests

CPU (this stage, `build/b1/build.sh --run`):

- `inkling2_plan_test` (new): the per-layer decode-path classification
  (`decode_plan.hpp`, host-only, the same function `InitDecode` uses) on the
  official layout (all BF16 paths, batch capable), the UD-Q4_K_XL layout
  (Q8_0/NVFP4 paths exactly as before), and mixed layouts (not batch
  capable); the `GemvBf16` tile plan (tiles never straddle matrices, every
  row covered once, token groups); the DSpark layout check
  (`dspark_layout`) on synthetic `dflash` GGUFs: Q8_0, BF16, mixed (refused),
  and target compatibility.
- `inkling2_weights_test`, `inkling2_probe_test` (existing).

GPU (built now, run in I8):

- `inkling2_bf16_test` (new): `GemvBf16` and `MoeGemvBf16` against
  `kk::Gemm` / `kk::MoeGemm` / `kk::Softcap` on random BF16 weights, **byte
  for byte**, for K ∈ {1152, 2304, 3072, 9216}, nb ∈ {1, 2, 7, 8, 9, 16, 64,
  300, 2048}, multi-matrix launches with mixed input indices and strides,
  row maps, softcap, expert scales; the drafter's BF16 low-rank logits
  against a host reference.
- `inkling2_spec_test --model <official> --dspark <official drafter>`
  (existing): verification and batched rows equal lone decodes byte for
  byte; DSpark greedy output equals plain decoding.
- `inkling2_oracle` against R-A: `tests/oracle/npz_to_dump.py` (new)
  converts the R-A `.npz` dumps into the oracle's I2OR format and id file.
- `inkling2_bench` for prefill/decode/batch/verify speed.

## 7. Kernel-resource allowances

`check-kernel-resources.py --report` on the b1 objects: `fast_bf16.hip.o`
0 of 6 kernels use scratch, `dspark.hip.o` 0 of 35 (the first build of
`k_bgemv` spilled 200 B at K 3072 and 488 B at K 9216; fixed as in §4.5).
No new allowance in `tools/ci/kernel-resources.json`.

## Decision needed

- **D7a-1.** Keep the BF16 drafter (default here) or convert the drafter to
  Q8_0 at load if I8 measures the ≈ 2.7 ms extra propose cost as a net loss.
- **D7a-2.** Proposal head: 65,536-row subset (default, upstream's measured
  choice) or the full 200,058 rows (exact to the official head, +620 MB read
  per propose in BF16).
- **D7a-3.** BF16 prefill through an exact three-term BF16 WMMA split
  (compute-light, but prefill bits change and need qualification) — after I8
  measures the VALU prefill of §4.4.
