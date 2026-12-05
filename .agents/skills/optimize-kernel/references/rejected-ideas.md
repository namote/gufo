# Rejected ideas

Measured and lost on gfx1151. Repeat one only with a materially changed path
and a stated reason. Citations name the heading in
[docs/GFX1151-KNOWHOW.md](../../../../docs/GFX1151-KNOWHOW.md) (abbreviated)
and its date; the general table is "Tried and rejected - general lessons".

## Kernels and scheduling

| Idea | Result | Citation |
| --- | --- | --- |
| Producer/consumer WMMA wave specialization | No same-SIMD overlap; warp specialization lost 12-47 % | "Tried and rejected"; "Flash-Next B7", 2026-11-08 |
| Fewer LDS reads at any register cost | Within +-2 % at 242 VGPRs | "Tried and rejected" |
| Larger output tile to cut weight rereads | About 60 % slower | same |
| Larger staging / LDS double buffering | K128 4-8 % slower; double buffer 5.3-7.6 against 3.5-4.6 ms | same |
| Fragment hoist / ping-pong / stagger | 5-15 %, 13-17 %, about 4x slower | same |
| Direct-global operand fragments | 45 % slower | same |
| Split-K for an activation-bound skinny GEMM | 1.17 against 0.91 ms | same |
| Wider per-lane quant decode | 88 -> 120-136 VGPRs, -13 % end to end | same |
| Wider weight prefetch everywhere | Cold control -8-12 %; dense GEMV prefetch 36 -> 82 VGPRs, slower | same; "Flash-Next B5", 2026-11-08 |
| Grid / priority / address-space spelling | Neutral | same |
| CU masks for a prefill side stream | -5.7 / -8.6 / -17.3 % | "Flash-Next B6", 2026-11-08 |
| LDS-staged inputs for multi-row verify GEMV | R=8 76.3 against 66.8 ms | "Inkling I9 speed", 2026-11-29 |
| Two token tiles per WMMA pass | 1,428 against 1,705 tok/s | same |
| Lower launch bounds (MinWaves) to kill spills | +5.6 to +18.3 % slower | "Qwen3.8 27B over-budget spills", 2026-12-01 |
| Full rematerialization in HalfPrefill | +5.3 to +7.7 % slower | same |
| 12-wave blocks | Never more than 2 % faster | "Inkling I13-I17", 2026-11-29 |
| Raising VOPD dual-issue count | No kernel time | "FN-F window 4", 2026-12-01 |
| `s_setprio` | Below the 2 % rule | "Inkling I10-I12", 2026-11-29 |
| Vector global table loads a step ahead | 106.5 against 102.5 ms | "FN-F", Rejected, 2026-12-01 |
| Removing the dense K-tail branch | Largest shape 2.854322 -> 3.025093 | "Dense X3 K-tail audit", 2026-11-02 |
| K32 staging with fewer waves | +21-59 % slower | "Flash-Next matrix follow-up screen", 2026-11-01 |

## MoE and fusion

| Idea | Result | Citation |
| --- | --- | --- |
| Universal hot-expert buckets | Cold experts slowed | "Tried and rejected" |
| Cached dequantized FP16 weights for fused GEMM | -57.30 / -7.31 % on large shapes, 2.286x weight bytes | "Flash-Next narrow dense and output-slice batch", 2026-11-01 |
| Fused gate/up + down-prep removing stores | 12.0-17.2 % slower | "Fused EXL3 gate/up and down-input preparation", 2026-11-07 |
| Wider MoE token tiles with fewer VGPRs | 2.67-9.87 % slower | "EXL3 hot256 with more waves", 2026-11-07 |
| Paired gate/up launches merged | No signal | "Routed K5 gate/up grouped launch screen", 2026-11-02 |
| By-expert routed down at batch 1 | No faster (kept later for verify widths) | "Qwen4 decode and MTP imports", 2026-12-05 |
| Decode tail fusions (router+top-k, restore in GEMV, MoE in next combine) | -1.8 ms idle, +1.9 ms busy | "Flash-Next B4", 2026-11-08 |
| Fused HC-combine projection (about 238 fewer launches) | No gain | "political-sensitivity direction", R2-3, 2026-11-11 |
| Large epilogue fused regardless of occupancy | +28 ms per pass | "Tried and rejected" |
| Chunked WMMA DeltaNet | F16 operand error, pass-split dependence | "Upstream U4 imports", 2026-11-09 |
| More waves / smaller LDS on GDN | 3.63 against 3.30 ms; Z tiles -2.72 to -5.16 % | "Other: Qwen3.8-Flash-Next", GDN; "Flash-Next stream scheduling screens", 2026-11-01 |
| Mixed prefill+decode batching | At most about 15 tok/s against 20 time-shared | "c03 1M YaRN K4V4 serving", S0, 2026-11-11 |

## Precision and memory

| Idea | Result | Citation |
| --- | --- | --- |
| W8A8 HC down | KL +4.135 % for under 0.5 % pp | "Remaining standalone HC prefill down", 2026-11-08 |
| Group-int8 HC decode | +3.5 / 2.4 %, +659 MB, CI crossed quality limits | "Other: Qwen3.8-Flash-Next", HC rejected |
| FP16 recurrent state | Drift 50-600x for at most 5 % decode | "political-sensitivity direction", V3-4 |
| BF16 or pure F16 HC instead of calibrated Q8 | PP2048 -16.36 % (BF16) | "Flash-Next HC original BF16 / pure F16", 2026-11-09 |
| Larger prefill chunk (16384 cap) | +2.8 % at 16384, -0.5 % at 2048, +6.38 GiB | "Flash-Next B7", 2026-11-08 |
| Global memory-policy disable / extra transfer queues | Prefill or decode phases regressed | "Tried and rejected" |
| Complete device copy / blanket streaming hints | About 1 % AR loss | same |
| Non-temporal consumer loads everywhere | Warm +48 %, read-flushed +19 % | same |

## Speculative policy

| Idea | Result | Citation |
| --- | --- | --- |
| Upstream's confidence gate with our width controller | 71.51 / 72.69 against about 80 tok/s | "Qwen4 trace comparison", 2026-12-05 |
| Keep every draft, continue at confidence >= 0.75 | 78.14 / 78.74 against about 80 | same |
| Lookup agreement stop | Never faster, reverted | "political-sensitivity direction", V3 |
| Borrowed vs measured Qwen4 MTP cost table | No measurable difference | "Qwen4 decode and MTP imports", 2026-12-05 |
| Device-chained drafts with host-side stop decisions | Wastes draft work | "Flash-Next B2", 2026-11-07 |
| Logit bias to ban behaviour words | Did not reduce the behaviour | "political-sensitivity direction", re-check grid |
