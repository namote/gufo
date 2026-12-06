# FN-E notes: register spills in hot GPU kernels

Brief: `plan/serving/FN-E-BRIEF.md`. Worktree `/home/m2on/projects/gufo-fne`. It is a snapshot of `gufo-fnc-all` taken at 18:52 on 2026-11-30: the FN-C staged changes are in the index, and FN-D's unstaged edits are in the worktree. `build/fne/sync.py` re-syncs every file except FN-E's two files before the build. The build directory is `build/fne`, and its `obj` is seeded from `build/fnc-all/obj`.

## Static audit (no build, no GPU)

The ISA came from the `build/fnc-all/obj` objects, extracted with `build/fne-isa/tools/dis.sh` and disassembled with the pinned llvm 24 objdump. The resources come from the AMDGPU metadata. `build/fne-isa/tools/loops.py` finds back-edges and counts the scratch instructions inside each loop.

| Kernel | Path | VGPR / spill / scratch | Scratch inside the hot loop | Verdict |
|---|---|---|---|---|
| `DenseF16GEMMKernel<256,128,1,4,2,8,…,kMixFromRes>` (FN-C 9b Change A, `HcMixF16ResGemm`) | Flash-Next EXL3 c03 prefill, HC mix, 2 per layer | 256 / 27 / 64 B | about 10 per K step (9–12) in the WMMA loop. The `s_waitcnt vmcnt(0)` on the scratch reloads also waits for the next stage's global prefetch. | **Fix.** Cause: the loop working set is acc 128 + 4 A row tiles 64 + B 16 + F16 prefetch 32 (the Q8_0 HC-mix instance has 225 VGPRs and no spill). The inject-dot epilogue does not spill. |
| `attn_prefill_db<8,32>` (Inkling) | Inkling prefill attention (NTT 8) | 238 / 12 / 20 B | 1 b128 store + 1 b128 load per 32-key tile, in both the far loop and the near loop. The spilled value is the bias-row prefetch `rb`; the store comes right after `gload` and needs `vmcnt(0)`, so the next tile's prefetch latency is fully exposed. | **Fix.** |
| `KvarnDecodePartialsKernel<2/4, 8>` and `<2/4, 7>` | KVarN verification with 7 drafts (Flash-Next production k4v4 with 7 drafts, 27B) | 256 / 38 / 156 B (Rows 8); 256 / 7 / 32 B (Rows 7) | 0 in the quantized group loop. The 34 scratch ops are straight-line code in the FP16 sink/tail block path and the partial write-out, once per FP16 block. | Costs about nothing. Not changed. |
| `HalfPrefillGemmKernel<256,256,8,4,Q4_K,kGateUp,…,IQ4_XS>` | 27B UD-Q4 prefill FFN, mixed gate/up | 192 / 3 / 16 B | 1 L1 reload (`b32`) per stage. It sits in the weight-fetch section, which already has `vmcnt(0)` waits for dependent scale loads. | Marginal. Not changed. |
| `WmmaCausalAttention<32,16,false>` | 27B prefill attention (< 1024 rows or unaligned key_begin) | 256 / 3 / 16 B | 3 `b32` reloads per outer step, in a body of about 8,000 instructions | Marginal. Not changed. |
| `SmallBatchKQuantExactFp32GEMMKernel` Q4_K B6/B7 (wave64, `small_batch_wave64.hip`) | 27B decode/verify, 6–7 rows | 120 / 3 / 16 B | 0 (prologue and epilogue only) | Costs nothing. |
| `SmallBatchKQuantExactFp32GEMMKernel` Q4_K B7, Narrow=false (`prefill_quant_gemm.hip`) | 64-bit index fallback after the wave64 dispatch | 120 / 8 / 36 B | 3–4 per K iteration | Cold fallback. Not changed. |
| `BatchedExactBf16GEMMFp32VecKernel<16,24,…>` | BF16 batch 24 | 256 / 6 / 28 B | 1 per iteration | Cold. Not changed. |
| `DenseF16GEMMKernel<256,128,1,8,1,4,…>` (packed-QKV attention epilogue) | Flash-Next GGUF prefill (3.5 % of q4 pp2048 in the FN-B trace) | 207 / 0 / 544 B private | 0 in the K loop. The accumulators are copied to scratch once after the loop, and the 8-token-tile epilogue loop reads 64 B per tile. That is about 1 KB per lane per block, or about 0.1 ms of the 2.95 ms call. | About 0.1 % of GGUF prefill. Not changed. |

In the FN-B rocprof traces (`pass-20261130fnb/prof/*-ours`), the only dispatched kernel with scratch was the packed-QKV epilogue GEMM (`static_scratch_size` 544). Those traces predate Change A.

## Changes

1. **`dense_gemm.hip.cpp`** (moot and reverted: Change A was dropped). `kARowGroup` is 2 for `kMixFromRes` and `kWaveRowTiles` otherwise. That instance alone takes a separate K-block body: for each group of 2 row tiles it reads that group's A fragments, then for each token tile reads B and does the lo/hi WMMAs, with a `sched_barrier` between groups. B is read from LDS twice per K block.
   - Every accumulator keeps its WMMA sequence, so the output should be bit-identical.
   - Every other instance compiles the old code (`if constexpr`).
   - Added before the build, also bit-identical by construction: the epilogue no longer keeps `float4 v[4]`. Each inject dot accumulates inside the stream loop (`__fmul_rn` at stream 0, then `__fmaf_rn` in stream and component order). This was FN-D's proposal. It gives the allocator slack after the K loop, where the accumulators of the token tiles not yet written are still live.
2. **`fast.hip` `attn_prefill_db`.** When `NV == 1` and `(KT/2)*16 + 2*BTR <= NT` (only `<8,32>`), threads 256–575 load and store the bias rows through `rv[0][0]`, which they never use for V. `<4,32>` is unchanged (`kShareBias` false).
   - The rows written to `sB2` are the same, so the output should be bit-identical.

Review: a separate Claude reviewer subagent found no bugs. Its notes: confirm in the ISA that the extra LDS reads add no new waits; waves 16–17 now issue bias loads (timing only).

clang-format 21.1.8: dense_gemm.hip.cpp is clean. The changed lines of fast.hip are clean (its older violations are elsewhere).

## Change of scope (coordinator, 2026-11-30 ~21:30)

The user dropped 9b Change A (+1.7 % pp2048, but KL +3 % under K4V4) and item 9's EXL3 fold (about 1 %, slightly worse KL). FN-E change 1 (the kMixFromRes spill fix) is therefore moot and has been reverted in gufo-fne. Only the Inkling fix stays.

**Removal in gufo-fnc-all** (unstaged, on top of the FN-C index and FN-D's unstaged hunks):
- `--exl3-folded-bytes` and all its plumbing (bench, serve and help, `TextRunnerCacheOptions`, `ModelOptions`, `Executor::Options`), `FoldExl3Projections`, `Exl3Folded`, `Exl3DensePrefillFolded`, `LaunchExl3FoldedPrefillGemm`, `FoldRotationsF16` and `TestFold`, `src/core/quant/exl3/fold.{hip,hpp}`, `quant_exl3_fold_gpu_test`, `exl3_fold_bench`, `qwen38_flash_next.exl3_folded_prefill`, the SERVER.md line;
- `HcMixF16ResGemm`, the kMixFromRes instance, the `res_mix` route, `HcMixResidual`, `HcMixResInjectParts`, `HcInjectPartsCapacity` (inject scratch back to `HcInjectParts`), the `InjectParts::Sum` change for more than 16 parts, `prefill_hc_res_mix_rows`, `CheckResidualMix`, and the hc_mix half of the glue bench. `CombineAdd` and `HcNorm4` are back in hc.hip.cpp.
- Kept: Change B (chunked buckets), Change C (GDN producer rotation with the merge fix), and rq_logits_probe `--hc-mode`.
- format.cpp/.hpp, prefill_fp16.hip/.hpp, SERVER.md, exl3_format_test.cpp, gpu_probe.cpp and bench.hpp are byte-identical to 4105c4b1 again.
- FN-D's two packed-QKV allowance keys in kernel-resources.json were renamed to the base mangling, which matches build/b1/obj/gufo.
- FN-D's `exl3_mtp_ops.cpp` fixture call lost the `0,` folded-bytes argument.
- Review: a separate Claude reviewer found no problems: nothing left over, B and C intact, no compile hazards, and c03 prefill arithmetic equal to the noa arm. The only difference from noa is that the inject scratch carve is smaller (base layout); that does not change bits.
- clang-format 21.1.8 is clean on the touched C++ files. FN-D was told about a format nit in its own `Exl3FastGroup` hunk.

GPU checks are in `build/b1/pass-fne/window.sh`, after FN-D's window:
- the c03 rq_logits_probe dump must be byte-identical to pass-fnc `qual/c03-noa.bin`, with its KL vs base;
- x3 (model-bench single-ar/single-mtp) and gxm (MTP bench) text sha, cand vs ours (W3: ours e24514881b62);
- Inkling oracle bits and prefill speed, cand vs fne.

## Results

(The static check after the build and the GPU window follow below.)
