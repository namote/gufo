# I10 notes

Running notes for [I10-BRIEF.md](I10-BRIEF.md). Branch `ai-tools/port-u4f`, HEAD
`45321b4a` plus uncommitted I10 (and parallel I11) edits.

## A. Upstream's later Inkling speed commits

### Finding: all nine are already in our tree

The brief assumed our port started from upstream `e90fbadc` (#1340). It did
not: `I2-NOTES.md` records the import as `git checkout upstream/main --` /
`git archive upstream/main src/models/inkling2 ...`, and `I2-DESIGN.md` names
that `upstream/main` as `71440da3` (#1471). `71440da3` descends from all nine
commits (`git log e90fbadc..upstream/main -- src/models/inkling2` lists them all
before it). The content check agrees:

- `git diff 45486593 HEAD -- src/models/inkling2/hip/fast.hip` is 12 lines, all
  ours (the KVarN FP16 row of `kvprep_block`, `AttnReduce`).
- `git diff ab488285 HEAD -- .../vision/` is 14 lines: one later upstream
  refinement (a struct per WMMA fragment) and our removal of `set_options`.
- A script (`present.py` in the I10 scratchpad) checked every added line
  (> 12 characters, not a comment) of each commit against HEAD. Every
  commit's lines are present except the ones listed below, and each of those
  is an adaptation already made in I2-I9, not a missing piece.

| Commit | Status | Evidence and the parts adapted to our tree |
| --- | --- | --- |
| ab488285 (#1401) vision 2-2.5x | present | 490/492 lines; the two others are the later struct-per-fragment form. `inkling2_vision_bench` exists. The encoder is shared by both weight sets (mmproj BF16), so no adaptation is needed. |
| 4060f397 (#1403) concurrent/sampled DSpark, in-pass checkpoints | present, adapted | 16-row verify, grouped MoE from 6 rows, device sampling, int8-WMMA drafter, in-pass checkpoints (`kMaxPassCheckpoints` 8, `CanCaptureInPass`). Adapted: `hipHostMalloc` readback became our pinned allocator (75ebc995); the in-pass capability moved to `descriptor.hpp`; `cache_adapter.cpp` checks the window with our cache tree's boundary view; `dspark.cpp`'s copies go through `hipMemcpyAsync`; the cache test's in-pass bounds are `2 * U + 600` for U = 4096. The drafter's int8 WMMA is what I9's Q8_0-at-load drafter runs. |
| 15a22338 (#1409) fused controller norms, mix2304, down LDS rows | present | 224/224 lines. The controllers are F32 in both our GGUFs, so the K4 BF16 copies apply to the official weights unchanged. |
| 085ae1bb (#1415) 4,096-token passes | present, adapted | `Engine::kUbatch = 4096`, the mid-visit cancel point, the lazy yield spill, generic-MoE staging only when needed. Our scheduler runs unsplit single-group passes (runner `PrefillYield{1, ...}`) and no other request joins a pass, so every prompt takes 4,096-token ubatches; `kSharedPassTokens` in `runner.cpp` is defined but unused (dead constant; runner.cpp is I11's file, told to the coordinator), and `ReserveYieldSpill` is never needed. Width independence: the I9 WMMA prefill was qualified at U = 4096 (r6 cache tool: 22 chunkings bit for bit, fp16 + D and k6v6 + D), so #1415's pass size and our 22-chunking contract already coexist. |
| cead7b61 (#1420) far global-attention tiles | present | 59/59 lines. Attention is shared by both weight sets. |
| 47328daa (#1431) MALL prefetch, DLC expert reads, fused gate/up+down | present, adapted | NVFP4 per-pair fused gate/up+down and DLC loads are in `fast.hip`. Adapted in I6-I9: the prefetch lists cover the BF16 matrices (`F.proj || F.bproj`, `F.oproj || F.boproj`), the BF16/MXFP8 expert GEMVs (`fast_bf16.hip` `load_rows_dl`) stream with DLC. Not ported: fusing the MXFP8 gate/up and down into one launch. Layers 20-23 are only 4 of 48 visits per token, so it would save about 4 launch gaps (~20-40 us of a ~29 ms step, < 0.15 %); rejected as not worth a new kernel. |
| 54340ef0 (#1452) coalesced controller apply, mix 576, deep-global prefetch skip | present, adapted | `k_mix` 576 threads, `HW4` controller reads and prefetch; the prefetch skip reads `(F.oproj || F.boproj) && (swa || bucket_ctx < 8192)` for our BF16 output projection. |
| 859f1934 (#1457) finer DSpark acceptance bins | present | `dspark_policy.hpp` equals upstream's (0 diff lines). The bins were fitted on UD-Q4 + Q8_0 drafter; our target is the official weights with the same Q8_0 drafter bytes, and I8 measured the same acceptance on both, so the table stands. |
| 45486593 (#1458) short follow-up turns | present, adapted | `k_gate_v2<16|32, 32>` for small ubatches, `k_gemm4` dead-wave body, `attn_prefill_db` padding waves, `inkling2_bench --tails`. On our path the dense matrices are BF16 on `k_bwmma`, which already skips dead 16-token tiles per wave (`live[t]`); a short turn there is bound by reading the 3.2 GB of BF16 dense weights, not by the products. |

So item A needs no code. The upstream gains are already in the I8/I9
baselines (I8 measured this code). The claimed numbers, for reference in the GPU
pass (all upstream on UD-Q4_K_XL with the Q8_0 drafter, gfx1151, ROCm 10.1):

| Commit | Upstream claim |
| --- | --- |
| #1401 | encoder 34.7 -> 15.0 ms (448^2), 41.9 -> 20.5 (640x480), 206 -> 88 (1280x960), 2710 -> 1067 (2560^2); hashes identical; load 586 -> 125 ms. Ours (I8): 21.2 ms at 640x480, 93.0 at 1280x960, consistent with the fast encoder. |
| #1403 | 8 users sampled 122.1 -> 145.7 tok/s (+19 %), 4 users 100.9 -> 117.0 (+16 %), 1 user sampled +9 %, greedy +3.6 %, prefill 9.3k +1.9 %, 32k +0.4 % |
| #1409 | prefill +1.1 % (512), +3.0 % (2,048), +2.6 % (8,192), +2.2 % (32,768); decode unchanged |
| #1415 | 2,100-2,800-token prompts +12.5-15.2 %, 4k-16k +4.3-7.2 %, < 2,048 unchanged |
| #1420 | prefill +0.3-0.6 % (18k), +1.0-1.4 % (36k), +1.7-1.9 % (71k); global visit replay 28.0 -> 24.0 ms at 30k |
| #1431 | decode step 19.81 -> 18.88 ms, HTTP AR +4.2 %, AR at 8k +3.2 %, DSpark +1.5-6 %, verify 2/5 rows 26.77/40.8 -> 25.79/39.34 ms |
| #1452 | decode +0.6 % (64), +0.7 % (2k), +0.9 % (16k), +1.65 % (32k); verify R=8 47.28 -> 46.62 ms |
| #1457 | DSpark greedy 69.13 -> 69.70 (+0.8 %), seeded T=1 64.43 -> 64.86 (+0.7 %) |
| #1458 | 8 new tokens at 2k 85.9 -> 68.2 ms (+26 %), 16: +22 %, 64: +17 %, 256: +8 %, 512: +2 %; at 32k 8: +21 % |

No GPU A/B is needed for A: there is no "before" in our tree to compare with.
One check is useful because our dense path differs from upstream's: time the
short follow-up turns (`inkling2_bench --tails 8,16,64,256,512`) at 2k and 32k
on our GGUF, to see whether short turns on the BF16 dense path need their own
work (see the GPU list).

## B. NVFP4 expert prefill inner loop

### Fable's advice (one consultation, model "fable", 2026-11-29)

Brief given: the kernel sources, the I9 measurements (double buffer: same;
LDS activations -4 %; 64-k partial sums -12 %; balanced routing +4 %), the
KNOWHOW calibrations (no WMMA/VALU overlap on a SIMD, LDS reads per WMMA vs
TFLOPS, warp specialisation loses), upstream's rejected list and the
rooflines. Note: the prefill kernels are F16 activations x F16-dequantised
NVFP4 weights on F16 WMMA (not int8 activations, as the brief said).

- Verdict: 80 % of peak is not reachable bit-exactly with this kernel
  family. Serial ceiling ~77 % (128-token blocks), ~81 % (256-token blocks);
  a realistic exact target 66-72 % (37-40 TFLOPS).
- Its budget per wave and 64-k step (~1,725 clk): 32 WMMAs 1,024 clk (59 %),
  LDS fragment reads ~130 (7-8 %), dequant VALU + stores ~170 (~10 %),
  activation gathers ~70-100 (~5 %), SIMD idle ~300 (17-18 %). The idle part
  comes from `__syncthreads()` draining the global loads (`vmcnt(0)`) so
  every step's activation gathers are issued after the barrier and needed at
  once.
- Ranked exact ideas:
  1. Shorten the per-step chain in place: (a) prefetch the A fragments of the
     next step right after their last WMMA and use LDS-only barriers, (b)
     `s_setprio` high outside the WMMA run (polarity to be measured), (c) a
     cheaper dequant (~36 instead of ~58 ops per `dq_nv16`). Expected
     57 % -> 62-68 %, 11.0 -> 9.3-10.1 ms. No extra VGPRs or LDS.
  2. 256-token blocks of 16 waves for experts with > 128 pairs (halves the
     dequant per WMMA); needs <= 192 VGPRs to keep two blocks per WGP, which
     it thinks is why upstream's 256-token items lost. +7-8 % on top.
  3. Load only lanes 0-15 of the fragments (probe first with NaN poison).
- Dropped: an F16 pre-pass to global memory (DRAM-bound, 14 ms of re-reads),
  weights as the A operand (symmetric), 64x64 wave tiles. Non-exact int8 /
  iu4 WMMA: per-16 E4M3 scales need F32 rescale per WMMA, lands at ~60 %; not
  pursued.

### What was built (idea 1 a + c in production, b in the bench)

`src/models/inkling2/hip/fast.hip` (Inkling-only; UD-Q4 and the official
layers 0-19 use these kernels, no other model links them):

- `dq_nv16`: one `v_perm` per dword looks up the four magnitudes, the sign
  is OR-ed in, two `v_perm`s per dword spread to F16 halves (12 perms per call
  instead of 24, fewer and/shift/or). **Proof**: a host emulation of
  `v_perm_b32` over all 2^32 dwords gives 0 differing outputs against the I9
  `nib4_to_half` form (`build/b1/i10/dq.cpp`, 2 m 43 s); the bench repeats it
  on the device (`k_dq_check`, all 2^32 dwords, two block scales).
- `k_gu128` and `g128_unit` (`k_g128`: MoE down, and UD-Q4's Q8_0 dense):
  each A fragment is reloaded with the next step's values right after its
  last WMMA of the step; the in-loop `__syncthreads()` became `lds_barrier()`
  (`s_waitcnt lgkmcnt(0); s_barrier`, as `attention_kvarn.hip`'s
  `LdsBarrier`), so the gathers stay in flight across both barriers and the
  dequant. Weight loads are issued before the A reloads so `sstore`'s wait
  does not drain them. Same operands, same WMMA order per accumulator, same
  epilogue: bit-identical by construction (checked in the bench).
- The A loads are unconditional (padding tiles read the item's first row)
  and the last step reloads its own values (clamped index). With loads only
  on live tiles, the compiler's wait for the weight loads before `sstore`
  became `vmcnt(0)` at the branch join and drained the gathers (seen in the
  ISA); now it is `vmcnt(16-17)` in every NTC loop that loads.
- `wave` is `readfirstlane(tid >> 5)` in both kernels, so the live-tile
  branches are scalar (`s_cbranch_scc`) and provably wave-uniform; this also
  cut the registers.
- `g128_unit`: one k loop per live-tile count (the three straight-line
  bodies in one loop took 247 VGPRs) and a `sched_barrier(0)` per 16-k
  sub-step (the compiler hoisted the reloads and needed a second set of A
  registers; letting LDS reads cross gave 240).
- ISA checked: every in-loop `s_barrier` is preceded only by `lgkmcnt` waits
  with the gathers in flight.
- Register use (compiler remarks, I9 -> I10): `k_gu128<NVFP4>` 200 -> 206
  VGPRs, occupancy 7 -> 7; `k_g128` NVFP4 down 186 -> 192 (8 -> 8); Q8 down
  195 -> 197 (7); dense Q8 K=2304 190 -> 197 (8 -> 7), K=3072 203 -> 190
  (7 -> 8). No scratch.

`tools/bench/inkling2_nvfp4_moe_bench.hip` (new cases; the I9 kernels are
copied verbatim as `*_i9`, plus `*_dq` = I9 structure with the I10 dequant
only, the fallback):

- `dq_nv16 I10 vs I9, all 2^32 dwords`: must print 0 halves differ.
- `gu128 I10 (production, again)` vs `gu128 I9`, `gu128 I9 + I10 dequant
  only`, `gu128 I10 + setprio outside WMMA`, `gu128 I10 + setprio on WMMA`:
  times and "vs I9 bytes IDENTICAL".
- `g128 down (production)` vs `g128 down I9` and `... dequant only`.
- Q8_0 (UD-Q4): `gu128 Q8` and `dense Q8 K=2304/3072`, I10 vs I9 bytes.

Review (Claude reviewer, round 1): no P0/P1. P2: the `g128_unit` barriers
sit inside branches on `live`, safe only if the branch is wave-uniform in the
ISA -> fixed with `readfirstlane`. P3: the clamped reload's dead loads (kept,
see above), the inline-asm barrier (kept: gfx11 barriers do not wait for
VMEM; same helper as `attention_kvarn.hip`), the dq check covered all 2^32
values only as w0 -> now also as w1. My own ISA check then found the
`vmcnt(0)` drain above and fixed it.

Re-review (Claude reviewer, round 2): no P0/P1/P2; P2 confirmed fixed (all
branches up to the last in-loop barrier are scalar in the ISA). P3s fixed:
the dense Q8 bench case now has partial items (17, 5 and 106 tokens) so the
padding rows and the per-tile-check body are byte-compared too; a copied
comment reworded. Kept: the dead last-step reload (1/NK extra gathers),
measured as part of the kernel time.

Build: `gufo`, `inkling2_bench`, `_bf16_test`, `_cache_test`, `_spec_test`,
`_oracle`, `_plan_test`, `_policy_test`, `_weights_test` build; the CPU tests
`inkling2_plan_test` and `inkling2_policy_test` pass; `checkfmt.sh` clean.

Not built: idea 2 (256-token blocks). It needs a new kernel, MoeRoute items
of 256 plus remainders, and a hand-trimmed register budget (<= 192); worth a
second round only if idea 1 shows the dequant amortisation still matters
(compare `gu128 balanced routing` against the random case again).

Decision rule for the GPU pass (no decision needed from the user, the bytes
are identical):
- keep each I10 kernel whose time is lower than its I9 copy;
- if a prefetch kernel loses but the dequant-only copy wins, move the
  `*_dq` body into production for that kernel;
- if `setprio outside WMMA` wins over plain I10 by more than noise (> 2 %),
  add it to production `k_gu128` (and try it in `g128_unit`).

## GPU check list (for the coordinator's combined window)

Use the I9 window pattern (`build/b1/pass-20261129i9/lib.sh`: `start_window`,
EXIT trap restores production, preflight first, build nothing in the window).
Variables as in `lib.sh` (`$B` = `/build/obj/src/models/inkling2`, `$T` our
MXFP8 GGUF, `$Q4`, `$D`, `$DU`, `$P` = `/build/pass-20261129i9`). The I10
microbenchmark binary is `/build/i10/bin/inkling2_nvfp4_moe_bench` (built by
`build/b1/i10/bench-build.sh` from the current tree; rebuild it before the
window if `fast.hip` changes again).

Correctness first (all must hold; the change claims identical bytes):

1. Microbenchmark, correctness lines: `job x-i10-nvfp4 /usr/bin/env /build/i10/bin/inkling2_nvfp4_moe_bench 20`
   (the window must mount `build/b1/i10` as `/build/i10`; `GR` mounts
   `build/b1` at `/build`, so it is already there). Every
   `vs I9 bytes` line must say IDENTICAL; both `dq_nv16 ... halves differ`
   lines must be 0.
2. Oracle prefill dumps on our GGUF, byte-compared with I9's final round:
   `for p in capital code korean math long1k5 long9k; do job n-i10-$p-pf $B/inkling2_oracle --model $T --ids $P/ref/$p.ra.ids.bin --ref $P/ref/$p.ra.ref.bin --out $W/num/i10-$p-pf.bin; cmp -s num/i10-$p-pf.bin num/r6-$p-pf.bin && log "$p pf identical to r6" || log "$p pf DIFFERS from r6"; done`
   plus `capital.f32` against `num/r6-capital-pf-f32.bin`. Decode (`--single`)
   is not touched by I10; one control (`capital --single` vs `r6-capital-sg.bin`) suffices.
3. UD-Q4 (the Q8_0 `k_gu128`/`k_g128` paths): oracle prefill on `$Q4` for
   capital/code/long9k, compared with I8's `build/b1/pass-20261129ink/num/q4-*-pf.bin`.
   If they differ, check whether I9 already changed UD-Q4 prefill (no r6 Q4
   dumps exist); the bench's Q8 byte lines are then the deciding evidence.
4. `inkling2_cache_test` (22 chunkings, restores, in-pass checkpoints):
   `$T` fp16 + `$D` and k6v6 + `$D`, `$Q4` fp16 + `$DU` (`--ids $P/tmp/ids12k.bin`).
5. `inkling2_spec_test --model $T --dspark $D` and `--model $Q4 --dspark $DU`
   (decode is untouched; one run each as a regression guard).
6. `inkling2_bf16_test` (shares the engine; quick).

Then speed (after correctness, nothing built in between):

7. Microbenchmark timing lines (same run as 1): `gu128 I9` vs
   `gu128 I10 (production, again)`, the dequant-only and both setprio
   variants; `g128 down I9` vs production vs dequant-only; Q8 cases for
   reference. Fable's expectation: gate/up 11.0 -> 9.3-10.1 ms. Apply the
   decision rule in section B.
8. Engine prefill, matched against I9 r6 (1,709 / 1,539 / 1,282 tok/s at
   4k / 32k / 100k): `job b-pf $B/inkling2_bench --model $T --text $TXT --ctx 131072 --ctxs 4096,32000,100000 --decode 8`.
   NVFP4 experts were 32 % of a 4k prefill, so a 10 % kernel gain is about
   +3 % prefill. Also `$Q4` at 4k/32k (r6: 2,307 / 2,011).
9. Short follow-up turns on our dense BF16 path (A, #1458 check):
   `job b-tails $B/inkling2_bench --model $T --text $TXT --ctxs 2048,32000 --tails 8,16,64,256,512 --decode 8`
   and the same on `$Q4` for comparison (upstream on UD-Q4: 68.2 / 85.7 /
   121.1 / 214.9 / 338.8 ms at 2k). If ours is much slower than Q4 at 8-64
   tokens beyond the BF16 weight-read time (~3.2 GB / 240 GB/s = 13 ms per
   pass), short turns on the BF16 dense path need their own work item.

Record every number (kept or rejected) in `docs/GFX1151-KNOWHOW.md` under the
Inkling section, as the I9 entries do.
