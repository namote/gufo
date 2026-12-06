# Hyper-connections, DeltaNet/GDN and fusion boundaries

Citations name the heading in
[docs/GFX1151-KNOWHOW.md](../../../../docs/GFX1151-KNOWHOW.md) (abbreviated)
and its date.

## Hyper-connection (HC) mixers

- **Fused mixers depend on the inject-row format.** Every fused inject path
  (deferring combines, `HcCombineMoeF16<..., kInject>`, `HcMixF16Gemm`, the
  decode one-launch mixer) ran only for F32 inject rows; Q8_0 rows sent each of
  80 mixers through norm + quantize + W8A8 (prefill) or 80 extra GEMVs and 40
  quantizes per token (decode). Widening to F32 at upload (exact): pp2048 +15.6
  %, tg128 +2.4 % ("Qwen4 gap to upstream", 2026-12-05).
- **One-launch decode mixer** at the model's rank: +4.2 % tg128 and MTP, byte
  exact against the separate launches at 1-8 tokens ("Qwen4 decode and MTP
  imports", 2026-12-05). Such a mixer must beat production net of every launch
  it replaces at every width; one candidate lost at 8 tokens with a ceiling
  under 1 % ("Upstream U5", 2026-11-09).
- **Two kernels sharing one executor state** must agree on its layout: the
  Qwen4 mixer's eight `parts` counters overlapped the Flash-Next state's ten
  ("Qwen4 decode and MTP imports").
- **Write a normalized input once as FP16 and recompute in the mix**: saved
  85 ms per pass; W8A8 Q8_0 down copies 1.78 -> 0.46 ms/call ("Other:
  Qwen3.8-Flash-Next", HC retained).
- **HC weight precision**: Q8 calibrated weights won on speed (PP2048 1522.02
  against pure F16 1405.17 and BF16 1273.07); smaller resident size is not lower
  weight traffic (pure F16 read 1.882x Q8's payload) ("Flash-Next HC original
  BF16 / pure F16", 2026-11-09). Controlled, fp16 HC cost about 4.5 % decode,
  not the 10 % an uncontrolled estimate gave ("Combined GPU pass and
  deployment", 2026-11-11).
- Dropping a calibrated Q8 sidecar must not fall back to uncalibrated
  re-quantization at load ("Flash-Next quality versus Kyojin", 2026-11-10).
- Small HC projections: a two-iteration prefetch helped the 320 x 10240
  projection; wider prefetch and larger matrices did not (previous skill text).

## Deferred residuals and cached activations

- **A deferred residual must be applied before anything reads it.** A
  deferring FFN combine left `res` without the attention update until the MoE
  combine, but `HcMix` re-normalized `res` for a non-F32 inject: up to 0.43 KL,
  NLL 1.920 -> 1.982. Fix: apply the pending update before that norm; defer
  only where deferring saves a store ("Qwen4 upstream prefill kernel import",
  2026-12-05).
- **Invalidate cached activation identities on every rewrite**: `HcMix`
  rewrote `s_.xn` without invalidating `q8t_src_`, so layer 1 used layer 0's
  norm (position-4 KL 0.4317 -> 0.0027) ("Qwen4 accuracy bring-up",
  2026-12-04). The same pattern may exist on other generic routes.

## DeltaNet / GDN / SSM

- **Alpha/beta upload format gates the fused decode GDN launch** (F32/F16/BF16
  only); a Q8_0 stack cost 30 extra GEMVs per token ("Qwen4 gap to upstream").
- **A recurrence can be VALU-bound while streaming memory**: about 650 MB/call
  at 220 GB/s but 1833 instructions, 271 of them delay; conv/qk-prep fusion 3.3
  -> 2.8 ms ("Other: Qwen3.8-Flash-Next", GDN). Count instructions, not only
  bytes.
- More waves and smaller LDS tiles on GDN were slower (eight waves 3.63
  against 3.30 ms: same entry; smaller-LDS Z tiles -2.72 to -5.16 %: "Flash-Next
  stream scheduling screens", 2026-11-01). Raising VOPD dual-issue (331 -> 478) gave no kernel
  time ("FN-F window 4", 2026-12-01).
- **Keep recurrent state FP32**: FP16 state drifted 50-600x more on Flash-Next
  (decode KL mean 0.0157, top-1 93.0 %) for at most 5 % decode
  ("political-sensitivity direction", V3-4 entry, 2026-11-11). On 27B the
  FP16 drift was small (decode KL mean 3.4e-4), so measure per model.
- **Chunked WMMA DeltaNet** was rejected for F16 operand error and pass-split
  dependence ("Upstream U4 imports", 2026-11-09); a fused GDN prefill that was
  not byte-identical to the separate launches was reverted ("Upstream U4",
  "U5"). That rejection is open again: byte identity no longer rejects
  (AGENTS.md "Structure first").
- Fusing a normalization into the recurrent kernel can break chunk and
  checkpoint invariance; replay the kept prefix from per-token records instead
  of a 3.1 MB/layer snapshot (about -113 MB/session) ("Flash-Next B1", "B2",
  2026-11-07).
- Fuse short convolution/history saves while values are in registers, with
  one owner per channel (previous skill text).

## Fusion boundaries

- A removed dispatch is worth about 3 us; fusion pays only if busy time does
  not grow. Decode tail fusions removed 178 dispatches per token and 1.8 ms
  idle but added 1.9 ms busy ("Flash-Next B4", 2026-11-08). A fused HC-combine
  projection removing about 238 launches per pass gave no gain
  ("political-sensitivity direction", R2-3).
- A large epilogue fused regardless of occupancy cost +28 ms per pass ("Tried
  and rejected"). HC-up + mix (about 13.4 GFLOP/call) is a WMMA epilogue
  fusion, not a GEMV one ("Flash-Next B2").
- Fuse only across qualified storage boundaries; recording an intermediate
  or contracting across a removed store changes results ("Attention,
  reductions and precision-safe fusion").
- Kernels that re-derive another kernel's dot products must pin the order:
  fast math reordered a textually identical k.q sum ("Flash-Next B10 combined
  GPU pass", 2026-11-08).
