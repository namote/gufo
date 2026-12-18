# Prefill GEMM and WMMA

Citations name the heading in
[docs/GFX1151-KNOWHOW.md](../../../../docs/GFX1151-KNOWHOW.md) (abbreviated)
and its date.

## Hardware behaviour

- **LDS-fed WMMA plateaus**: 2.0 fragment reads per WMMA give 28-30 TFLOPS,
  1.0 give 46-48, 0.5 give 47-50, registers only 48-54. Below about 0.75
  reads/WMMA fewer LDS reads stop helping ("Hardware facts", LDS-fed WMMA
  calibration). The production tile had zero bank conflicts.
- **VALU dequant and WMMA do not overlap on one SIMD** (WMMA 3.07-3.20 ms,
  VALU 3.25, together 6.44: "Hardware facts"). Routed prefill pays decode
  plus GEMM: 51-68 % of decode cost is exposed; dense is limited by tiling,
  topping out at 37-39 TF ("Flash-Next B7 prefill GEMM ceiling screen",
  2026-11-08). Warp-specialized producer/consumer GEMMs lose 12-47 % (same
  entry).
- **Block-scaled int8 GEMMs lose to dequant-to-F16 on gfx1151**: int8 and
  F16 WMMA run at the same rate, and a Q8_0 x Q8_1 GEMM rescales every
  output per K32 block in VALU (about 3 VALU per element per block), which
  the F16 tile (F32 accumulation over all K) does not pay. W8A8 stayed at
  43-58 % of peak; the Q8_0 x F16 tiles reached 60-70 % on >= 1536-output
  shapes ("W8A8 prefill GEMM against the Q8_0 x F16 tiles", 2026-12-19).
- **Separate GEMM and bandwidth streams overlapped only 12-20 %** ("Hardware
  facts"). Carving WGPs off with CU masks lost 5.7 / 8.6 / 17.3 % at PP8192
  (6 / 4 / 2 WGPs) ("Flash-Next B6", 2026-11-08). Measure complete span, not
  summed kernels.
- **A long BF16 WMMA accumulator chain is biased toward zero** (about 3e-5
  relative). A fresh partial per 64-k step plus a VALU F32 add fixed it at no
  measurable cost on that BF16 path ("Inkling I9 speed", 2026-11-29); the same
  technique cost 12 % on F16 NVFP4 kernels (same entry), so measure per
  kernel.

## Rules

- **Compute the ceiling of the current structure first.** B7 bounded routed
  prefill: free routed decode saves at most 358 ms (about 1666 tok/s at
  PP8192); with dense tiling at 46-49 TF as well, about 1770 tok/s was the best
  case for that GEMM structure ("Flash-Next B7"). Useful-FLOP ceilings need the right layer
  count and toolchain (an earlier figure "incorrectly counted 48 full layers":
  "Routed MoE ceiling diagnosis", 2026-11-02).
- **Never fall back to FP32 GEMM in prefill.** An FP32 `SmallGemmStable` was 53 %
  of prefill; restoring FP16 WMMA took one down call 10.4 -> 0.92 ms ("Other:
  Qwen3.8-Flash-Next", plain operands). The same applies to an F32 router
  (hipBLASLt SGEMM 41.3 ms against 7.8 ms F16: "Qwen4 gap to upstream",
  2026-12-05).
- **Screen every real shape with exact outputs before a whole-model run**;
  promote only the shapes that win clearly: K6144/N2560/R2048 -15.05 %, others
  (-0.48 to +4.23 %) did not warrant branches ("Flash-Next dense traversal sweep",
  2026-11-01).
- **Tile wins depend on row count; bound the dispatch where they reverse**:
  -29.22 % at R512, -15.31 % at R2048, +1.78 % at R4096, so dispatch stops at
  2048 ("Flash-Next narrow dense and output-slice batch", 2026-11-01). Watch
  cliffs: an old core fell 26.0 -> 15.5 TFLOPS when rows doubled ("Other:
  Qwen3.8-Flash-Next", dense core migration).
- **GEMV-to-WMMA crossover depends on matrix size**: projections of at least
  2^26 elements switch at 9 rows, others at 17; one WMMA launch cost 1.7-1.9x a
  GEMV pass for FFN but 2.1-4.2x for q/qkv. End to end pp9 +10 % ("Qwen3.8 27B
  EXL3 prefill WMMA threshold", 2026-11-04). The rule is shape-based: use it.
- **Shape rules, not exact dims**: upstream gives 32-row integer tiles to every
  matrix of at least 256 rows; our K-2560-only rule left a new model on 2553
  eight-row GEMVs ("Qwen4 trace comparison", 2026-12-05).
- **Routed GEMM efficiency rises with rows per expert**: 40 / 80 / 160 / 320 /
  640 rows give 22.2 / 29.2 / 29.6 / 31.5 / 34.2 TF ("Flash-Next B7").
- **Larger prefill chunks help GEMMs but cost elsewhere**: caps 8192 / 16384
  gave +1.3 % at 8192 / +2.8 % at 16384, -0.4..-0.7 % at 2048, and +2.14 /
  +6.38 GiB peak memory. At cap 8192 routed GEMMs saved 128 ms while HC
  projections took +65 ms and routing +25 ms. Not adopted ("Flash-Next B7").
- **Issue loads unconditionally** so the compiler emits a static `vmcnt`;
  branch-only loads merge to `vmcnt(0)` and drain the prefetch. `readfirstlane`
  on the wave index makes branches scalar: VGPRs 212 -> 192, down kernel 6.40 ->
  4.89 ms (-24 %) ("Inkling I10-I12", 2026-11-29).
- **Choose the wave/tile layout that avoids scratch**; a 2x4-wave layout
  spilled up to 212 B, 4x2 fit at 232 VGPRs; `sched_barrier` between tiles
  gave +8.6 % prefill ("Inkling I9 speed"). More independent WMMA chains per
  pass (two token tiles) lost to register pressure (1,428 against 1,705 tok/s).
- **Do not clone decode live-row loops into WMMA tiles**: clones hit 231/256
  VGPRs and spilled; reject such variants at compile time ("Prefill live-subtile
  compiler screen", 2026-11-02).
- **Skipping dead subtiles is real but smaller than the logical reduction**:
  2.979682 -> 2.940020 ms, not the 33.4 % logical staging reduction ("Routed
  input staging follow-up", 2026-11-02).
- **Group adjacent loads before arithmetic** with explicit pins: HC combine
  2.02531 -> 1.84565 ms (-8.87 %) ("HC MoE-combine operand loads", 2026-11-02).
- **Non-temporal stores for streaming slabs give small real gains** (+0.1 to
  +0.4 % each); a -15.9 % operator win shrank to 228.7 -> 227.7 ms in the model
  ("Flash-Next B6"). Producer non-temporal stores cut one producer 1.47 -> 1.00
  ms; consumer non-temporal loads lost when the input was warm (+48 %)
  ("Reusable kernel patterns"; "Tried and rejected").
- **Specialize the k loop per live tile count** for small or ragged items
  (small -13.5 %, uniform -3.0 %) ("Inkling I13-I17", 2026-11-29).
- **Before tuning a MoE GEMM, rule out barriers, activation loads and item
  shape with controls**: balanced routing 10.6 against 11.0 ms, double
  buffering no change; the inner loop already ran at about 57-59 % of WMMA peak
  ("Inkling I9 speed").
- **Library GEMMs**: try hipBLASLt heuristics before a custom kernel (half Lt
  7.2 / 9.9 / 17.5x against custom WMMA 3.2 / 6.0 / 6.1x on Gram shapes), but
  check byte-exactness per heuristic and row shift (only one heuristic was
  byte-exact), bound per-shape plan and workspace caches, and persist solution
  IDs, not raw descriptors ("Elide discarded expert-down outputs", 2026-11-05;
  "Tried and rejected": pinned best failed a one-row shift; "Measurement and
  process know-how").
- **Test ragged M across tile-dispatch boundaries**: a small-M hgemm left
  columns unwritten for M 9..32 ("Elide ...").
- **Bound compiler scheduling per TU**: iterative ILP helped selected
  16-row Q4/Q5 kernels; SLP spilled K-quant prefill tiles; disabling it
  recovered Q8 prefill 291 -> 464 tok/s ("Other: Qwen3.8-27B", compiler
  specializations). Record emitted flags, not preset names ("Compilation is
  part of the experiment").
