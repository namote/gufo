# Bandwidth, decode GEMV and launches

Citations name the heading in
[docs/GFX1151-KNOWHOW.md](../../../../docs/GFX1151-KNOWHOW.md) (abbreviated)
and its date.

## Ceilings (measured, not spec sheet)

| Resource | Measured | Source |
| --- | --- | --- |
| DRAM read / write / copy | 240.07 / 218.37 / 209.23 GB/s (re-measured 240.0 / 219.5 / 209.0) | "Hardware facts"; "Inkling I9 speed", 2026-11-29 |
| WMMA int8 / FP16 / BF16 | 57.02 TOPS / 55.34 / 55.29 TFLOPS | "Hardware facts" |
| VALU FP32 FMA | 24.82 TFLOPS (26.12 in the 2026-11-29 probe) | "Hardware facts"; "Inkling I9 speed" |
| LDS read | 6,781 GB/s | "Inkling I9 speed" |
| MALL | 32 MiB: reused small buffers measure cache, not DRAM | "Hardware facts" |
| Launch | about 2 us per launch (stream 1.95-2.16, graph 1.83-1.98); about 7 us idle per decode dispatch is mostly ramp/drain and dependency latency | "Flash-Next B3 decode dispatch fusion", 2026-11-08 |

Re-measure with `tools/bench/gfx1151_peak.hip` after a toolchain or firmware
change; use `tools/bench/gfx1151_launch_gap.hip` for launch costs.

## Rules

- **Decode is bytes per token over 240 GB/s.** Write down the weight bytes
  read per token; that bound is the target. Tuned GEMVs run at 213-218 GB/s
  (89-91 %); whole-model decode reached 78 % of the roofline because of small
  latency-bound kernels ("Inkling I9 speed", 2026-11-29). A decode at 55 %
  (Qwen4 generic routes, about 133 GB/s) is a lead, not a ceiling ("accuracy
  bring-up", 2026-12-04).
- **Fewer bytes is the biggest decode lever.** Quantizing BF16 dense weights to
  Q8_0 at load cut bytes per token 5.49 -> 3.84 GB and raised decode 35.5/29.9
  -> 50.3/39.0 tok/s (+42 / +31 %) ("Inkling I16", "Inkling I13-I17",
  2026-11-29). A latency gap often equals extra bytes / 240 GB/s (3.2 GB = 13 ms:
  "Inkling I10-I12").
- **Normalize by bandwidth before blaming a kernel**: a heavier bit allocation
  that reads more bytes at the same GB/s is not a slower kernel ("Vemloir
  Flash-Next EXL3 pack", 2026-11-04).
- **Low-bit formats are not automatically faster.** Repeated per-row decode
  and unpack grids can erase byte savings: Q2_K 42.5 ms AR but 186.1 ms for an
  eight-row verify, Q8_0 126.2 / 128.2 ("Other: Qwen3.8-27B", synthetic quant
  survey).
- **Lane-major/DPP GEMV holds near peak from one to eight rows**: 217 GB/s at
  one row, 209 at eight ("Other: Qwen3.8-27B").
- **Dense GEMVs near 210-230 GB/s do not need more prefetch**: register
  prefetch raised VGPRs 36 -> 82 and slowed GDN qkv+z 118.8 -> 122.5 us
  ("Flash-Next B5 routed down tiles", 2026-11-08). Fetch-ahead helped a
  latency-starved trellis decode 216 -> 271 GB/s effective ("Reusable kernel
  patterns").
- **Routed GEMVs lag dense** (gate-up / down): about 155 / 148 GB/s at B3,
  174 / 155 after routed LDS staging (B4), 184 / 168 after B5's routed down
  tiles, while dense GEMVs sat near their ceiling ("Flash-Next B4 serial tails
  undone, routed LDS staging", "B5", 2026-11-08). Routed GEMVs are where decode
  headroom is.
- **Multi-row verify GEMV: one row per wave**, not LDS-staged inputs (LDS
  staging: R=8 76.3 against 66.8 ms, single-token decode +2.6 %) ("Inkling I9
  speed", 2026-11-29). Choose the exact live-row body once per tile instead of
  testing ragged rows every K step (cold gate/up 21.38 / 32.03 % faster:
  "Exact live-row routed verification", 2026-11-02).
- **Narrow K that misses the vector-load path**: load several valid elements
  at once and skip absent steps (HC-up K 320: 11.37 % at R1, 43.63 % at R8)
  ("TG/MTP routed and HC optimization", 2026-11-02).
- **Fewer VGPRs alone is not a win** for occupancy-insensitive GEMVs (38 -> 32
  VGPRs, +0.32 %: "Exact live-row routed verification").
- **Launch counts: a removed dispatch is worth about 3 us of idle.** Fusion pays
  only if busy time does not grow: B3 cut 1442 -> 998 dispatches per token and
  idle 10.5 -> 9.11 ms, but busy rose 21.3 -> 22.9 ms ("Flash-Next B3",
  2026-11-08). Count launches per token by kernel and remove whole passes
  (norm + quantize + GEMV caused by a missing fused route) before
  micro-fusing.
- **Concurrent captured-graph side branches** cut decode idle where fusion
  could not (about 2.5 ms/token, TG +1.1-1.5 %) ("Flash-Next B5", "B2",
  2026-11-07/08). Verify the replay actually launches every branch.
- **Kernarg size, grid size and `HIP_FORCE_DEV_KERNARG` do not matter** (+-0.06 %)
  ("Flash-Next B3").
- **GPU argmax saves little while the host syncs for the token** (about 50
  us/token: "Flash-Next B1 decode glue", 2026-11-07).
- **Lazy code-object loads** cost the first decode token (18.4 ms of launch
  stalls against 0.4 ms: "Qwen4 trace comparison"); load code objects at
  executor creation, skipping ones the model cannot use ("Qwen4 long prompts,
  code-object loads", 2026-12-05;
  "FN-F window 7", 2026-12-01: first request 466.8 -> 215.0 ms).

## Microbenchmark fidelity

- Rotate buffers beyond the 32 MiB MALL: small reused matrices reported
  400-860 GB/s while the cold pass sustained 124 GB/s ("Measurement and process
  know-how"). Use 64 experts / 62.5 MiB or flush ("Exact live-row routed
  verification").
- Match production allocation: gate/up gains on `hipMalloc` buffers
  disappeared with read-only mapped weights; device copies lost 3-8 % cold
  against mapped ("Loads, memory placement and scratch"; previous skill text).
- Effective GB/s is declared bytes / time, not DRAM traffic.
