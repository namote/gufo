# Brief: import upstream's Qwen4 kernels into the `qwen4exp` engine

User decision 2026-12-04: upstream gufo is the floor, not the goal. Importing
its Qwen4 kernels and source wholesale is allowed; the goal is to be faster
than upstream on every matched metric. Keep our structure (one engine, the
profile table in `profiles.hpp`, routes decided once, profile-specific kernels
under `kernels/rocm/qwen4/` with `path@commit` provenance). Starts after the
structure refactor (`STRUCTURE-BRIEF.md`) is committed.

## Where we stand (matched, `build/q4perf/w2-20261204T234802/`)

Same UD-Q4_K_XL GGUF, host preflight before every process, upstream
`816c2f8a` vs ours `b8ea4061`:

| tok/s | upstream | ours | ratio |
| --- | ---: | ---: | ---: |
| pp2048 | 3426 | 2124 | 0.62 |
| pp2048 @ d8192 / d32768 | 3358 / 3182 | 1972 / 1922 | 0.59 / 0.60 |
| tg128 | 58.9 | 54.2 | 0.92 |
| tg128 @ d8192 / d32768 | 56.4 / 56.1 | 52.5 / 52.3 | 0.93 |
| MTP (Q8_0 sidecar) tg128 | 75.8 | 71.9 | 0.95 |

Our Qwen4 runs the generic routes: `route_policy.hpp` turns every
Flash-Next-specific fast path off for Qwen4 shapes.

## Source

Upstream tree exported at `/home/m2on/projects/models/eval/gufo-upstream/source`
(commit `816c2f8a698f787b4bbdb8d928add81c500f1dc9`, also `git show
upstream/main:<path>` in the repo); its engine is
`src/models/qwen4_35b_a3b/`, docs `docs/internal/models/qwen4-35b-a3b/`
(EXPERIMENTS.md credits each kernel with its measured gain). That engine began
as a copy of our Flash-Next engine, so for each kernel diff upstream's file
against our Flash-Next counterpart at the merge base (`git merge-base HEAD
upstream/main`) to isolate exactly what Qwen4 changed. Kernel inventory:
`/home/m2on/projects/models/eval/gufo-upstream/README.txt` section (d).

## Order (largest measured gap first)

1. Prefill attention: `WmmaCausalAttention` for 16 heads (4 queries x 8 heads
   packed rows). Upstream: pp2048 +10 %, +18 % at d8192.
2. Routed experts in prefill: the 128-row routed down route with Q5_K
   (upstream +15 %), the paired Q4_K/Q5_K gate+up with fused SwiGLU, the
   16/48/128-row tiles at Qwen4 widths.
3. Fused prefill GEMMs at Qwen4 widths: `AttentionF16Gemm` (16 query heads),
   `HcDownF16Gemm` (rank 256), `HcMixF16Gemm`, the SSM fused conv and the F16
   SSM output projection with four row tiles, the HC-up row-tile order.
   Upstream: +7 %, +0.6-0.9 %, about +2 %. Upstream rejected the wave64 W8A8
   2048x4096 output projection: skip it.
4. Decode: the one-launch `HcMixQ8Fused` mixer at rank 256 (upstream tg
   +3.6-4.6 %), the decode MoE paths (wave32 batch-split, paired routed
   gate/up for 1-8 tokens) where they differ from ours.
5. MTP: bind the GGUF's own MTP block (`blk.40`, Q5_K dense re-encoded to
   Q8_0 at upload as upstream does): upstream 82.1 tok/s against 75.9 with the
   Q8_0 sidecar. Re-measure the MTP cost table for Qwen4 (`profiles.hpp`
   currently reuses Flash-Next's values, marked unmeasured).

## Rules per kernel

- Qwen4 kernels go in `kernels/rocm/qwen4/` as their own translation units.
  Flash-Next device code must not change (do not edit or move existing
  Flash-Next kernels or helpers they use; compare per-kernel code objects if in
  doubt). The route is enabled for Qwen4 through the profile table / route
  policy, never by a negated profile check.
- Bring upstream's operator tests for the kernel when they exist; otherwise
  write an operator check against the existing reference (CPU oracle or the
  generic route) on the real shapes, including ragged tails (1, 8, 9, 33,
  1023, 1024, 1025 rows).
- After each group: CPU tests, HIP build, operator tests on the GPU, then the
  model accuracy checks (5- and 10-token prompts against the F32 CPU reference
  `reference_probe`, MTP greedy output equal to AR, Korean chat) and a
  preflighted pp/tg run. Record every measured result, kept or rejected, in
  `docs/GFX1151-KNOWHOW.md` in the same commit.
- Flash-Next control in each timing window: c03 with its documented command
  must reproduce PP2048 about 1470 and TG128 about 75 (greedy, MTP 6).

## After parity

Find where ours can beat upstream: decode bandwidth (upstream about 170 GB/s
of the 240 GB/s ceiling; tuned GEMVs here reach 89-91 %), MTP draft width and
batch verification (Flash-Next techniques), KV formats, EXL3 weights. Then
carry the lessons to Flash-Next, measuring first and leaving any change that
alters Flash-Next's production output for the user to approve.
