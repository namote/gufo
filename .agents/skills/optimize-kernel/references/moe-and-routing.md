# MoE and routing

Citations name the heading in
[docs/GFX1151-KNOWHOW.md](../../../../docs/GFX1151-KNOWHOW.md) (abbreviated)
and its date.

## Router

- **Router precision is a speed decision too.** An F32 router ran hipBLASLt
  SGEMM in prefill (41.3 ms per pass against 7.8 ms with `DenseF16GEMM`) and an
  F32 fused kernel in decode (+0.25 ms per token). Once the real root causes
  were fixed, the F16 router was at least as accurate (max KL 0.0124, top-1
  10/10; NLL 1.9224 against 1.9301) and pp2048 rose 3311 -> 3540 (+6.9 %)
  ("Qwen4 gap to upstream", 2026-12-05). F32 had been chosen during bring-up
  for near-tied top-8 choices ("Qwen4 accuracy bring-up", 2026-12-04): a typical
  TEMPORARY workaround.
- Near-tied routing explains residual top-1 flips (6 % decode-vs-prefill flips
  with 256 experts: "Qwen4 accuracy bring-up"); judge with KL/NLL, not top-1
  alone.
- Send non-finite router rows to valid experts at zero weight ("Upstream U6",
  2026-11-09).
- Count routing statistics on the device; host readback and sort on every call
  cost 168 / 115 ms against 7.42 / 0.700 ms at 512 rows (calibration tool) ("Elide discarded expert-down
  outputs", 2026-11-05).

## Prefill experts

- **Measure skew before choosing buckets**: experts above 64 assignments held
  51-67 % early and 80-85 % late, 151-199 experts unused late ("Other:
  Qwen3.8-Flash-Next", routing). Hot 128-token buckets gained 1-8 %; keep compact
  cold classes ("MoE and irregular work"). More bucket classes gave nothing
  once padding-only subtiles were skipped ("Flash-Next compact cold-class
  closure", 2026-11-01).
- **Keep descriptors and counts on the device**; a bounded grid ignores
  descriptors past the device count, no host download ("MoE and irregular
  work").
- **Queue stalls under MES/CWSR**: a routed decode dispatch stalled (preempted
  or not rescheduled) on more than one tile path. A candidate that bundled a
  strided grid capped at y = 80 (64-row gate/up 12,800 -> 1,600 blocks,
  bit-identical, up to +37 VGPRs), finite-safe router rows and scratch
  reserved at load ran 34 hang-loop rounds without a stall; the root cause was
  not established ("Upstream U6", 2026-11-09). A new batch shape on an existing kernel (64 rows
  in one session) needs its own repeated stress run: the second K4V4 run hung
  ("Upstream U5", 2026-11-09).
- **The Q5_K 128-row routed down route was worth 8-10 % prefill** for Qwen4 and
  removed a wide-pass refusal ("Qwen4 upstream prefill kernel import",
  2026-12-05). Check which formats each routed route accepts; a format with no
  routed kernel is refused or falls to the slow path (Q6_K experts were
  refused: "Qwen4 accuracy bring-up").
- **A prefill-sized MoE pass streams every expert once**: about 148 ms + 0.216
  ms/row per pass on Flash-Next. That fixed cost prices small chunks, wide
  scoring passes and mixed prefill/decode batches ("Flash-Next c03 1M YaRN
  K4V4 serving", S0 matrix, 2026-11-11).
- **Skip work that is thrown away**: eliding discarded routed-down GEMMs cut a
  capture loop 17.9 %, byte-exact ("Elide ...", 2026-11-05).
- **Fusion must price the enlarged producer**: a fused gate/up + down-prep kernel
  that removed intermediate stores was 12.0-17.2 % slower ("Fused EXL3 gate/up
  and down-input preparation", 2026-11-07); wider token tiles with fewer VGPRs
  still lost 2.67-9.87 % ("EXL3 hot256 with more waves", 2026-11-07).
- **Share preparation at the real reuse level** (per-token rotation instead of
  per-assignment: 1.79 -> 1.21 ms) and fuse restore/scatter/reduction at the
  consumer (3.10 -> 1.42 ms/layer) ("MoE and irregular work").

## Decode experts

- **Batched decode MoE cost follows (row, expert) slots**; expert overlap
  across rows is the only grouping gain (unique/slots 0.631 at 3 rows). Measure
  it before building a grouped path ("FN-F window 6", "window 7", 2026-12-01).
- **At batch 1, ordering slots by expert saves nothing** (eight slots, eight
  experts): the by-expert routed down was byte-identical and no faster at AR
  (56.60 against 56.73 tok/s), but at verify widths it gave +0.5-1 % MTP
  ("Qwen4 decode and MTP imports"; "trace comparison", 2026-12-05). Measure at
  every width the route serves.
- Test both shared and disjoint routing across requests: weight reuse helps
  shared experts; single-request experts need a compact path (previous skill
  text).
- Merging paired gate/up launches with independent rotations gave no signal
  (+1.07 / +0.07 %) ("Routed K5 gate/up grouped launch screen", 2026-11-02).
- A side stream helps only independent work: routed gate/up overlap gained
  0.61 % ("Flash-Next stream scheduling screens", 2026-11-01).

## Scheduling around the MoE fixed cost

- Time-sharing beats mixed prefill+decode batches when every pass pays a fixed
  weight stream (mixed: at most about 15 tok/s per decoder; time-sharing 20)
  ("Flash-Next c03 1M YaRN K4V4 serving", S0, 2026-11-11).
- Give decoders time credit equal to each prefill chunk's wall time (a
  decoder starved to 3.5 tok/s before; 5.0x after) and let short prefills
  bypass long ones under a bounded budget (TTFT 3.30 -> 2.40 s) (same section;
  "Upstream D8 short-prefill priority", 2026-11-10).
