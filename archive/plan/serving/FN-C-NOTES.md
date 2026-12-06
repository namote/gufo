# FN-C notes

Brief: `plan/serving/FN-C-BRIEF.md`. Baseline measurements and causes: `plan/serving/FN-MATCHED-BENCH-NOTES.md`,
`docs/GFX1151-KNOWHOW.md` "2026-11-30 Flash-Next against upstream main" (FN-B evidence:
`build/b1/pass-20261130fnb/`, profiles under `prof/`, grouped diffs with `kgroup.py`).

## Working layout (for every FN-C agent)

- Each line of work has its own git worktree, detached at 4105c4b1, and its own build directory seeded
  from `build/b1/obj`. Only the files the worktree changes rebuild:

  | Line | Items | Worktree | Build |
  |---|---|---|---|
  | gguf | 1-6 (serial: attention, GDN prefill, routed prefill, long passes, decode, MTP length) | `/home/m2on/projects/gufo-fnc-gguf` | `build/fnc-gguf/build.sh` |
  | cache | 8 (pending capture reuse) | `/home/m2on/projects/gufo-fnc-cache` | `build/fnc-cache/build.sh` |
  | load | 7 (load time) | `/home/m2on/projects/gufo-fnc-load` | `build/fnc-load/build.sh` |
  | exl3 | 9 (EXL3 fp16 reconstruct prefill) | `/home/m2on/projects/gufo-fnc-exl3` | `build/fnc-exl3/build.sh` |

- **Builds.** Always `flock /home/m2on/projects/gufo/build/b1/.build.lock /home/m2on/projects/gufo/build/fnc-<line>/build.sh <targets>`.
  The default target is `gufo`. `build.sh --run CMD...` runs a command, for example a CPU test, in the same
  pinned ROCm 10.1 environment, with source `/build/source` and objects `/build/obj`.
  - CPU only. No GPU runs while iterating; the GPU belongs to production and to the final combined pass.
  - Production is running and leaves only about 16 GB of host RAM. Build only the targets you need.
- **Formatting.** Run the format check in check mode on your own files only. Use
  `nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py` when nix is
  available; otherwise use `build/b1/checkfmt.sh`.
- **Upstream reference.** b53be212 is in `/home/m2on/projects/gufo-up-b53be212`, read only. Do not
  build it; its build is `build/fnb-up/`. Read upstream commits with `git show <sha>` in the main repo
  (`upstream/main`).
- **Rules.**
  - Do not commit. Do not touch the main tree `/home/m2on/projects/gufo` sources, other lines' worktrees,
    `tools/exl3_quant/hc/`, `plan/exl3/HC-Q8-CALIBRATION.md` or the untracked `plan/research/*.md`.
  - No Codex. No `pgrep -f` / `pkill -f`. Never run `~/projects/_ai.tools` code.
  - Speed over bit-exactness, where a later quality pass decides. The cache, snapshot and rollback
    contracts must hold.
- **Workflow per item.** Implement, then build and run the CPU/unit tests. The coordinator then has a
  separate Claude reviewer review the diff; you fix the findings and the reviewer re-reviews. Record what
  you changed and why in this file under the item's heading: files, design, tests run, open questions
  for the GPU pass.

## Items

(filled in by the line agents)

### 1. Attention

**Cause (static, from the gfx1151 code objects).** Register use was not the problem: our FP16 kernels had
upstream's VGPR counts (decode 114/157, prefill 211/221). The problem was the paged-KV lookup.
The session block table is always present, with or without `--kv-pool-bytes`, because the benchmark's
contiguous cache still goes through `kv_table`. `KvRow(kv_blocks, pos)` did one vector `global_load_b32` of
the table per K/V row inside the inner loops, and the K/V address depends on it. Vector loads count in order
on `vmcnt`, so each table read also waited behind every K/V prefetch already in flight. That broke the
decode batching (8 rows per batch) and the WMMA register prefetch.
- Decode `AttentionKernel<2,0>`: 164 global loads against upstream's 84 (+80 `b32` table reads).
- WMMA dense: 89 against 78.

KVarN made this worse. `KvarnLoad8` ran its position tests and a table read per row. It also tested K
against V at run time (`head == k_head`) and read scale, zero and column as single halves
(3,880 `global_load_d16_b16`). Five inlined tile steps then grew `AttentionKernel<2,4>` to 364 KiB of code
(`<2,6>` to 394 KiB), against 37 KiB upstream.
Tools: `build/fnc-gguf/isa/{extract.sh,regs.py,mix.py}` (clang-offload-bundler, llvm-readelf --notes and
llvm-objdump from the pinned ROCm 10.1 closure). Outputs are in `build/fnc-gguf/isa/{up,before,after}/`.

**Change** (`kernels/rocm/attention.hip.cpp`, `kernels/rocm/kernels_internal.hpp`).
- **Decode `AttentionKernel`.** Every thread resolves its tile lane's row once, when the tile's keys are
  dealt (`set_key`), and writes it to LDS `key_rows[256]` (+1 KiB). For FP16 the row comes from `KvRow`;
  for KVarN it is the new `KvarnSource`, which packs plane, row and token-in-group into one u32. The
  inner loop is then one LDS read plus one vector load per row, the same as upstream with contiguous rows.
  - `load_batch` takes K or V at compile time (`std::true_type`/`std::false_type`).
  - `KvarnLoad8<Bits, key>(view, source, kv, d0)` has only a plane switch left. It reads the eight
    per-channel factors as one 16-byte load (records are 16-byte aligned).
  - The two 8-row batch loops carry `#pragma unroll 1`. For FP16 that is what the compiler already chose:
    80 `b128` loads before and after.
- **Prefill `WmmaCausalAttentionKernel`.** A key tile is the same in every thread. `resolve_rows` moves its
  four block indices to SGPRs (`readfirstlane`) and resolves each block's first row with a scalar
  constant-address-space table read (`BlockTableEntry<true>`, `UniformKvRow`, `KvarnSource<true>`). The
  scalar read waits on `lgkmcnt`, not behind the prefetches. The dense tile needs one read per tile; the
  sparse tile needs up to four. Rows within a 4-token block, and within a 16-aligned dense tile, are
  consecutive: a KV block is 256 tokens, a record group 128, and the ring and the sink are 16-aligned.
  The launcher now throws unless KVarN `staging_first` and `quant_end` are multiples of 16. The executor
  always passes 0 or a group start, and so does `kvarn_ops_test`.
- **What did not change.** FP16 and KVarN math, load values and order are the same, so the output should
  be bit-identical; the GPU pass must confirm this. Launch geometry, splits and LDS of the WMMA kernels are
  unchanged.
  - `attention_select.hip.cpp` (`SelectScoreKernel` `PooledRow`) is unchanged. It does one table read per
    thread before its loads, not in a loop, and its VGPR count equals upstream's (163 vs 164).
  - `dense_prefix` differs from upstream's `dense_extent`: GGUF gets 0, upstream gets `indexer_top_k`.
    That is a numerics choice from cef16057 and was left alone. At tg128 after pp2048 every query is past
    2,048 anyway.

**Register / occupancy table** (wave32; gfx1151 has 1,536 VGPRs per SIMD at a granule of 24, giving
waves per SIMD; blocks per WGP assume 128 KiB of LDS per WGP; no kernel has spills or scratch; "code" is
the kernel's size in the object).

| Kernel | upstream b53be212 | ours before | ours after |
|---|---|---|---|
| decode `AttentionKernel<2>` FP16 | 114 V, 12 w/SIMD, LDS 17,760, 84 gl, 37 KiB | 114 V, 12 w, 17,760, 164 gl, 45 KiB | 115 V, 12 w, 18,784, 89 gl, 38 KiB |
| decode `AttentionKernel<4>` FP16 | 157 V, 9 w, 21,920, 86 gl, 61 KiB | 157 V, 9 w, 21,920, 166 gl, 69 KiB | 158 V, 9 w, 22,944, 91 gl, 61 KiB |
| decode `<2,4>` K4V4 (production decode) | - | 144 V, 10 w, 4,964 gl, 364 KiB | 115 V, 12 w, 489 gl, 90 KiB |
| decode `<4,4>` K4V4 (MTP verify) | - | 189 V, 8 w, 1,486 gl, 161 KiB | 143 V, 10 w, 491 gl, 112 KiB |
| decode `<2,6>` / `<4,6>` K6V6 | - | 144 / 190 V, 394 / 173 KiB | 119 / 160 V, 102 / 124 KiB |
| WMMA dense `<16,16,0>` FP16 (pp d0) | 211 V, 7 w, 3 blk, 27,648, 78 gl | 211 V, 7 w, 89 gl | 213 V, 7 w, 78 gl |
| WMMA sparse `<4,16,1>` FP16 (deep pp) | 221 V, 6 w, 3 blk, 38,192, 192 gl, 52 KiB | 221 V, 6 w, 139 gl, 39 KiB | 214 V, 7 w, 128 gl + 39 s_load, 42 KiB |
| WMMA dense / sparse K4V4 (production pp) | - | 221 / 234 V, 6 w | 210 / 214 V, 7 w |
| `SelectScoreKernel` | 164 V, 18 SGPR spills | 163 V, 18 SGPR spills | unchanged |

(V = VGPRs, w = waves per SIMD, gl = global loads in the kernel. Every WMMA variant stays at 3 resident
256-thread blocks per WGP: 7 or 6 waves per SIMD x 4 SIMDs / 8 waves.)

**Tests.** CPU only.
- Built: `gufo`, `qwen38_flash_next_attention_ops_test`, `_attention_rows_test`, `_kvarn_ops_test` and
  `_select_ops_test`. They link cleanly. No CPU test exercises these kernels: all Flash-Next attention and
  KVarN tests carry the `gpu` label.
- clang-format 21.1.8 is clean on both files.

**Review fixes** (reviewer: no blockers, four nits applied).
- The KVarN 16-alignment throw now comes after the unsupported-shape `return false` guard.
- `runtime/executor.cpp` (session creation) refuses a KV pool or table whose blocks give more than 2^32
  token rows per layer, or 2^23 or more KVarN plane rows. Those are the 32-bit packings of `KvRow` and
  `KvarnSource`.
- `static_assert(kHeadDim / 8 == 32)` backs the "key is the same across a wave" claim in `load_k`.
- `__half token_a{}` is now initialised.
- Rebuilt `gufo` and the four attention/KVarN test targets. clang-format is clean on all three files.

**GPU checks the combined pass must run.**
1. `qwen38_flash_next.attention_ops`, `.attention_rows`, `.select_ops`, `.kvarn_ops` (and `kvarn_ops_test
   --k6v6`), `.mtp_kv`, `.mtp_kv_group` and `.mtp_kv_executor`. They must be bitwise where they were.
   `kvarn_ops` reports its bitwise launch count.
2. Cache and session tests with a pool and with KVarN K4V4: `--kv-cache-type kvarn-k4v4
   --kv-pool-bytes 30000000000`, and also pool-off FP16. Include rollback and rewind
   (`.continuation_layout`, `.snapshot`, `.session`, functional `cache` and `long-context`).
3. Same-output check against before: UD-Q4 FP16 greedy text hashes at d0/d32K, and K4V4 production
   settings, must be identical to 4105c4b1.
4. Timing (rocprofv3, FN-B settings): decode `AttentionKernel` at tg128 (target ≤ upstream's 25 ms, ours was
   48), `WmmaCausalAttentionKernel` at pp2048 d0 (target ≤ 65 ms, ours was 86) and at d32K. Run the same
   on K4V4 with the 30 GB pool (no upstream counterpart; compare before and after).

### 2. GDN prefill

**Port.** Upstream #895 (`a6c53a62`) `GdnPrefillKernel`: one block of 8 waves per value head (grid = v_heads)
does the q/k norms, gates, row-split recurrence and epilogue in one launch, so prefill no longer writes or
reads `raw`, `qn`/`kn` scales or decay/beta. Later upstream changes up to b53be212 (`git log -S GdnPrefillKernel`:
only #1459, `524c5bd0`) touch the kernel only for multi-checkpoint passes (`CheckpointState` over
`GdnCheckpoint.count`). Our `GdnCheckpoint` has one checkpoint per pass, so that piece does not apply; the rest
of the kernel at b53be212 equals `a6c53a62`'s. The arithmetic is upstream's (pinned `GdnEpilogueRow`, the
`dot4` + `Materialize` butterfly for the norms, readfirstlane decay, `s_waitcnt lgkmcnt(0)` + `s_barrier`
window barriers instead of `__syncthreads`, so the three windows of loads in flight are no longer drained).

**Differences from upstream, and why.**
- `GdnPrefillKernel<GdnOutput, StateT>`: the state and the checkpoint are also instantiated for `__half`
  (`--recurrent-state fp16`, GdnLoadState4/GdnStoreState4: widen on load, one saturated rounding on store).
  The arithmetic is the same for both formats.
- The token step is a shared device function `GdnPrefillToken`, the norms `GdnTokenScales`, so both prefill
  kernels use one expression.
- New `GdnPrefillConvKernel<StateT>` for EXL3 (`stable_conv`, F32 rows; upstream has no in-kernel
  convolution). It replaces the old EXL3 route (`GdnPrepAbKernel` + `GdnRowSplitKernel<true>` +
  `GdnEpilogueKernel`). It redesigns the one-launch EXL3 kernel reverted in `4f49f025` with upstream's
  uniform loads: threads 0-127 take q|k channel pairs, 128-191 v pairs and 192-255 z pairs. Each loads one
  float2 per token and a gate per window, convolves with `GdnStableConv4` (history in registers from
  `conv_state`, shifted by the caller afterwards), and stages z in LDS for the epilogue. q/k scales are
  computed per token in the loop by every wave from LDS, with `GdnTokenScales` on the same natural float4
  per lane as GdnPrefillKernel. So the convolving route should equal the separate stable convolution followed
  by GdnPrefillKernel bit for bit (`gdn_stable_route_equality` keeps checking that). It requires qkv and z
  rows 8-byte aligned (even strides); otherwise the separate stable convolution and GdnPrefillKernel run.
- Removed: `GdnRowSplitKernel` (both), `GdnPrepKqKernel`, `GdnPrepAbKernel`, `GdnKqLaneSums`. The decode
  kernels (`GdnPrepKernel`, `GdnKernel`, `GdnEpilogueKernel`, `GatedDeltaNetBatch`) are unchanged.
- Old path kept only for a row-split pass that asks for EXL3 slab rotation (`out_slabs`, at most 8 rows).
  The executor never does this: `Exl3Slabs` returns none in `prefill_phase`, and `MatrixRows` is
  `prefill_phase || rows > 8`. Such a pass takes the decode kernels, which rotate. Speculative/verify passes
  (rollback rows) and the multi-session decode batch also keep the decode kernels, as before. MTP verify,
  ForwardWide and rollback are therefore unchanged.
- The z wait (`z_ready`, GGUF wide prefill with the Z GEMM on the side stream) now comes before the fused
  launch, not before the epilogue, as upstream does. The recurrence can no longer overlap the Z tiles; the
  history shift still does.

**Review fixes (round 1).**
- `GdnPrefillKernel` runs only when `conv_scratch` and z rows are 16-byte aligned (`z_stride % 4 == 0`).
  The conv kernel needs 8-byte qkv and z rows. Otherwise the decode kernels run.
- `GatedDeltaNet` returns early for `n_tokens == 0`.
- The executor_gdn.cpp Z-overlap comment now says the fused kernel waits for Z before its launch; the
  pp512 numbers are marked historical.
- gdn_ops `CheckSplitPasses` also checks an in-pass checkpoint at tokens {1, 2, 3, 4, 5, n} against a
  prefix-only pass (state and history), and that the full pass is unchanged. Its calls cover
  GdnPrefillKernel with fp32 and fp16 state and GdnPrefillConvKernel with fp32 and fp16 state.
- The bench's `stable_route` global moved above the doc comment.

**Bits.** Prefill outputs change against 4105c4b1 (GGUF and EXL3): the epilogue is the pinned
`GdnEpilogueRow`, and the norms use upstream's butterfly instead of `GdnPrepKqKernel`'s. State updates keep the
same per-row FMA order, but scale bits may differ. Split invariance, checkpoints and FP16 state are tested
below. The quality pass decides.

**Files.** `kernels/rocm/recurrent.hip.cpp` (kernels and `GatedDeltaNet` routing), `kernels/rocm/kernels.hpp`
(doc comment only), `runtime/executor_gdn.cpp` (comment only), `tests/models/qwen38_flash_next/gdn_ops_test.cpp`,
`tools/qwen38_flash_next/bench/gdn_prefill_bench.cpp` (optional 3rd argument `exl3|gguf`; default exl3 as before).
`kernels_internal.hpp` is not touched.

**Static check** (`isa/after/recurrent.hip.cpp.notes`, `regs.py`). GdnPrefillKernel: 198-206 VGPRs over the 8
instances, no spills or scratch, LDS 22,688 B, 7 waves per SIMD, 3 blocks per WGP. Upstream's at b53be212 is
201-207 VGPRs with the same LDS. GdnPrefillConvKernel: 211/213 VGPRs, no spills, same occupancy.

**Tests (CPU only).**
- Built: `gufo`, `qwen38_flash_next_gdn_ops_test`, `_projection_ops_test`, `_exl3_ops_test`,
  `_gdn_prefill_bench` and `_continuation_layout_test`. All link; recurrent.hip.cpp compiles without warnings.
- Ran the CPU-labelled `qwen38_flash_next.continuation_layout` and `.exl3_prefill_scratch`: pass. Every GDN
  kernel test is GPU-labelled.
- clang-format 21.1.8 is clean on the four files.
- gdn_ops_test changes:
  - RunCase compares both routes' outputs with an F64 out reference. Raw rows are now checked only on the
    decode route, as upstream does.
  - Added upstream's `CheckSplitPasses`: split passes must match a single pass byte for byte. It covers
    F32/F16-padded/Q8 at 99 rows, F16 at 1,031 rows (tails 1-5, 515), Q8 with FP16 state, and the EXL3 conv
    kernel at 1,031 (F32) and 99 rows (FP16 state).

**Expected effect.** At pp2048 d0 (FN-B, traced) GDN went from 225 + 46 + 17 + 1.3 = 289 ms to about upstream's
137 ms (108 calls). That is about -150 ms of 2048-token prefill, or roughly +10 % pp2048 on UD-Q4 if the rest
is unchanged. EXL3 c03 drops the PrepAb and epilogue launches and the raw round trip; its old
`GdnRowSplit<true>` was 77 ms per 2048 tokens in the B6 profile. Not measured.

**GPU checks for the combined pass.**
1. `qwen38_flash_next.gdn_ops` (now includes split passes in every layout and FP16 state) and
   `.gdn_stable_route_equality` (conv kernel against separate conv + GdnPrefillKernel, bitwise).
2. `.projection_ops` (convolved vs unconvolved prefill, bitwise), `.exl3_gdn_prefill`, `.exl3_prefill_executor`,
   `.exl3_prefill_overlap` and `.exl3_ops`, and the rest of the Flash-Next GPU CTest.
3. `gdn_prefill_bench 2048 20 gguf` and `... exl3`: chunk invariance PASS. Compare mean_ms with 4105c4b1's
   bench (exl3 route) and record it.
4. Snapshot/continuation: `.snapshot`, `.session`, `.continuation_layout`, cache tests, and functional `cache`
   and `long-context` (prompt checkpoints inside prefill passes), with fp32 and `--recurrent-state fp16`.
5. Quality: oracle/KL on UD-Q4 and c03 against 4105c4b1 (bits change).
6. Lost Z/recurrence overlap: GGUF pp512 and pp2048, candidate vs 4105c4b1. GatedDeltaNet now waits for the
   side-stream Z rows before the fused launch; the old route waited only before the epilogue.
7. Timing: rocprofv3 pp2048 d0. Expect `GdnPrefillKernel` about 137 ms total on UD-Q4, and no
   `GdnRowSplit`/`GdnEpilogue`/`GdnPrepKq`/`GdnPrepAb` in prefill. Record `GdnPrefillConvKernel` on c03.

### 3. Routed prefill

**Port.** Upstream #890 (`9fbe7510`), `RoutedPairF16Kernel` (paired Q4_K/Q5_K gate/up + SwiGLU) and
`RoutedDownF16Kernel` (Q5_1/Q8_0 down), over one 128-token tile map. `git log -S` finds no later commit touching
them; the routed section of `kernels.hip.cpp` and its launchers at b53be212 equal `9fbe7510`'s byte for byte.
Our `RoutedF16GEMMKernel` and launchers equalled upstream's pre-#890 code (merge base c92b19c5); the fork had
never changed them. KNOWHOW B4/B5 and the "Routed K5/MoE ceiling/input staging" entries concern the EXL3
routed GEMV/bucket kernels (`exl3_moe.hip.cpp`), not this path, so nothing of ours is overwritten. The kernel
diff applied cleanly to `routed_f16.hip.cpp`, apart from `SwapHalves` (the `v_permlanex16` helper), which went
next to `SpreadHighBits`; `CodesToHalves` already lives in `kernels_internal.hpp`.
- `RoutedF16GEMMKernel` loses its `kPair` path and its 64-row tile. It keeps the 16/48-row tiles for short
  passes and decode batches.
- `RoutedF16Gemm(tile_rows = 128)` launches `RoutedDownF16Kernel`, which needs F16 output and no `swiglu_gate`.
  `RoutedGatedF16Gemm` launches `RoutedPairF16Kernel`.
- Executor (`executor_moe.cpp` `RouteHints`/`MoeExperts`, `executor.hpp`): a wide prefill builds one 128-token
  map, `routed_wide_tiles_`, for gate/up and down. It replaces the 64-token down map plus the 128-token pair
  map (`routed_64_tiles_`, `routed_pair_offset_`, `routed_pair_tiles_` are removed). This also halves the
  tile-map upload. The `3 * RoutedTileCapacity` tile-map allocation (`executor.cpp`) is left unchanged: one 128-token map now needs far less, so it is generous, not tight.
- Doc comments in `kernels.hpp` (`RoutedF16Gemm`, `RoutedGatedF16Gemm`). These hunks are separate from item 2's.

**Formats.** These kernels serve only GGUF prefill: `WmmaExperts` requires Q4_K/Q5_K gate and up, Q5_1/Q8_0
down, and matrix rows. UD-Q4_K_XL uses Q4_K gate/up with Q5_1 down (a few layers Q5_K / Q8_0: profile counts
141+3 pair, 129+15 down). The weights are dequantized to F16 in registers; no F16 copy of the experts is
made. EXL3 (`ffn_gate_exps.exl3`) returns to `Exl3Experts` before this code and is untouched.

**Bits.** Upstream states (and its tests check) that every row equals `RoutedF16GEMMKernel`'s at every tile
height: the same F16 weights, a K16 chain from zero in K order, and one RNE store. So the outputs should be
bit-identical to 4105c4b1, and chunk-invariant against the 16/48-row short-pass route.

**Static check** (`build/fnc-gguf/isa/after/routed_f16.hip.cpp.notes`, `regs.py`). There are no spills and
no scratch.

| Kernel | VGPRs | LDS (B) | Waves per SIMD |
|---|---|---|---|
| Pair Q4_K | 165 | 16,896 | 9 |
| Pair Q5_K | 179 | 16,896 | 8 |
| Down Q5_1 | 164 | 17,408 | 9 |
| Down Q8_0 | 157 | 17,408 | 9 |

These match upstream's profiled kernels at 8-register granularity (168/184/168/160 VGPRs, same LDS). Before,
our pair kernel was 168/176 VGPRs and our 64-row down kernel 96/104 VGPRs with 14,464/17,536 B LDS.

**Tests.**
- `routed_wmma_ops_test` took #890's changes: the `Run` 128-row down cases compare F16 output at 128 rows
  against F32 at 48 rows, plus new Q8_0 97-row cases.
- It also took #875's test-only `CheckPassRoutes`, in its #890 form, which our fork never had. Over model
  shapes (640x2560 top-10, 128 experts, 1,619 tokens) paired must equal separate at 16/48 rows, down at
  128 must equal 16/48, and short passes of 1/7/9/33/95/96 tokens must match the wide pass bit for bit.
  This runs for Q4_K/Q5_K x Q5_1/Q8_0.
- #875's `CheckGatedDecodeShape` is left out. It tests MMQ decode batching, which is unrelated to this item
  and depends on #875 MMQ fixes we may not have.
- `routed_gemm_bench` took #890's changes: one 128-row map, gate/down types as optional arguments, TFLOPS. Review fix: `wide = tokens > 8` and upstream's comment, matching the executor's `WidePrefill` (rows > kVecBatch).
- Built (fnc-gguf): `gufo`, `qwen38_flash_next_routed_wmma_ops_test`, `qwen38_flash_next_routed_gemm_bench`,
  with no warnings. The CPU-labelled `qwen38_flash_next.*` ctest: 15 pass. `activation_collection` and
  `hc_mode` are Not Run because their binaries were not built, which is unrelated. The routed tests are all
  GPU-labelled.
- clang-format 21.1.8 is clean on all six files.

**Dense F16 finding (910 vs 1001 ms).** Tile choice and launch geometry are not the cause. Our
`DenseF16Gemm`/`DenseF16SsmGemm` launchers equal upstream's, and so do the kernel bodies, apart from our paged
KV write row, our F32/half-out variants and upstream's raster. Per variant (FN-B pp2048 d0 DBs), the whole gap
is `DenseF16GEMMKernel<256,128,2,8,1,2,false,true>`, the fused GDN qkv|z projection: 355.6 against 465.8 ms
(216 calls each). Every other variant is equal or faster in ours, and attention is 106 against 118.
- Split by stream: the main-stream QKV tiles are equal (upstream 210.7 ms, ours 204.2 ms over 72 calls).
- The side-stream Z tiles differ: upstream 135.6 ms (1.88 ms per call), ours 252.3 ms (3.50 ms per call).
  Ours ran beside the old `GdnRowSplit`/prep kernels, which filled the GPU. Upstream's Z wait comes before the
  small-grid fused `GdnPrefillKernel`.
- So the gap is overlap accounting from GDN prefill (item 2), not GEMM speed. Item 2 now waits for Z before
  the fused launch, as upstream does. Expect about 135 ms there too, with wall time judged by pp2048, not by
  traced kernel sums.
- #933's `GroupedRasterTile` leaves the block order unchanged for grids of 4,096 tokens or fewer
  (group 0 = grid order). It cannot matter in our 4,096-row chunks or at pp2048, so it belongs with item 4
  (16K-row lone-prompt passes). It is not ported here.

**Expected effect.** Upstream traced routed time at pp2048 d0 is 510+11+285+33 = 839 ms; ours was
526+11+309+34 = 880 ms. That is about -40 ms per 2048-token prefill (~2-3 % of the pp2048 gap), mostly in the
down projection (128-row register-resident tiles against 64-row LDS-staged tiles). Upstream's own measurements
at 26.5K rows: down 32.8 to 28.3 ms, pair 54.4 to 52.3 ms per layer.

**GPU checks for the combined pass.**
1. `qwen38_flash_next.routed_wmma_ops` (includes `CheckPassRoutes`; must pass bitwise).
2. Same-output check: item 2 changes prefill bits against 4105c4b1, so compare a build with items 1-2
   only against one with items 1-3: UD-Q4 greedy hashes and prefill logits must be equal (item 3 is
   expected bit-identical).
3. `qwen38_flash_next_routed_gemm_bench 20 4096` and `... 26541` (q4_k/q5_1, q5_k/q8_0): record TFLOPS
   against upstream's EXPERIMENTS numbers.
4. rocprofv3 pp2048 d0: `RoutedPairF16Kernel` ≈ 521 ms and `RoutedDownF16Kernel` ≈ 318 ms, with 144 calls
   each. Also the side-stream Z part of `DenseF16GEMMKernel<...,2,false,true>` ≈ 135 ms, which tests the
   dense-gap explanation above.
5. Functional `cache` / `long-context` (prefill chunk boundaries cross the 16/48 vs 128 routes).
6. Raw byte comparison (not quality metrics) of one UD-Q4 prefill's final hidden states and logits,
   items 1-2 build against items 1-3 build; any difference is a bisect target.

### 4. Wide lone passes

**Port.** Upstream #1265 (`2e50748f`, 14,208-row lone-prompt passes on transient scratch), #1274 (`425e3513`,
release on idle) and #933's grouped rasters (`0bc453f2`; its 16,384-row default was reverted by #954 and
replaced by #1265). `git log c92b19c5..upstream/main -- src/models/qwen38_flash_next` has no other commit on
`kWidePrefillChunkTokens`/`ScratchArena`/`GroupedRasterTile`. The executor half of #1265 was already in our tree
(9b75c8df: VMM `ScratchArena`, `CarveRows` per pass width incl. EXL3 extras and KVarN staging,
`AcquireWidePasses`/`ReleaseWidePasses`, indexer rings sized by the widest pass) but nothing set `wide_batch`
and `Forward` never switched sets (V3-1 was folded on 2026-11-21). This item connects it.

- `executor_forward.cpp`: a pass with `n > max_batch` (prefill only, not scoring) must fit `pass_rows()` and runs
  on the wide set (`WidePassScope`: `UseRows(wide_s_, ...)`, `wide_pass_running_`), declared before the
  pinned-input drain guard so the narrow set returns only after the pass's work is done or drained.
- `engine.cpp/.hpp`: `kWidePrefillChunkTokens = 14208` (multiple of 128 = KVarN group and of the selection
  block), `exec.wide_batch = min(14208 + 128, max_context)`. `Model::StepThrough/StepCapacity` (wide when the
  scheduler budget exceeds a narrow pass, the remainder too, and the scratch maps), `PlannedThrough/Chunk`,
  `PassThrough/Chunk`, `AcquireWidePasses` (records `WidePassStatus`), `ReleaseWidePasses`,
  `SetHostAvailableSampler` (default `/proc/meminfo` MemAvailable - CmaFree). `Session::Feed` acquires for a
  prefill longer than a narrow pass (bench/CLI paths); `PassTokens` and the `next` lookahead use the current
  pass width. `Evaluate`, `DecodeStep`, `DecodeBatch`, `EvaluateBatch` release first (as upstream).
- Serve (`inference_backend.cpp`): runner `Prefill` / `PrefillThrough` / `PrefillCheckpointBytes` use
  `StepCapacity`/`StepThrough`; sampler = `HostAvailableBytes()` (pinnable, cgroup-aware); `Idle()` override
  releases; logs `event=wide_pass_scratch rows= bytes=` at load, `event=wide_pass status=mapped|refused ...`
  (refusal only when the reason changes), `event=wide_pass_released reason=idle`.
- #1274: `TextModelRunner::Idle()` (text_model_runner.hpp); the scheduler's idle wait calls it on going idle
  and after each idle timer wake (our loop has no 1 s idle tick; the timer is the device-probe /
  write-back interval). Upstream's `TextRunnerPool::Idle` is not needed (the scheduler calls
  `runner_pool->runner()` as for `PollDevice`).
- `continuation_adapter.cpp` `PlanPrefill` plans with `PlannedThrough/Chunk` (upstream); the identity keeps
  `PrefillCapacity()` (4096), as upstream. `bench.cpp` warm-prefix test uses `PlannedChunk`.
- #933: `RasterTile`/`GroupedRasterTile<BN>` in `kernels_internal.hpp` (separate hunk at the end of the
  anonymous namespace), used by `DenseF16GEMMKernel` (dense_gemm.hip.cpp) and the non-`kRowsFastest`
  `W8A8BlockedWmmaGEMMKernel` (w8a8.hip.cpp), byte-for-byte upstream's mapping. Grids of at most 4,096 rows
  keep their order; a narrow pass of 4,097-4,224 rows gets a second group one token tile wide (block order
  only, same arithmetic).

**Differences from upstream, and why.**
- Upstream makes `max_batch` the wide width and adds `narrow_batch`; ours keeps `max_batch` narrow and the
  separate `wide_batch` (9b75c8df's API), so every narrow check (scoring, MTP audit, batch decode) is unchanged.
- Our `AcquireWidePasses(host_available)` takes the host reading from the model (serve passes
  `HostAvailableBytes`), refuses with a reason, zeroes the fresh set after mapping, and the release drains both
  streams first. Floors: device free >= set + 1 GiB (`kWidePassSpare`), host >= 4 GiB + set + 1 GiB.
- **Production stays narrow.** Our scheduler bounds a lone prefill to the 2,048-token admission interval while a
  session is free (`kAdmissionPrefillTokens`, 775aaa2a; user decision 2026-11-21, V3-1). With 4 sessions the
  budget is 2,048 < 4,224, so `StepCapacity` never goes wide: production behaviour is unchanged. Wide passes run
  with `--sessions 1` (FN-B served path), when no session is free, and in `gufo bench`/CLI. Relaxing the
  admission bound is a user decision (arrival wait up to one 14K pass, ~9 s), not made here.
- **EXL3 is enabled too.** The wide set carves the EXL3 extras (rotated/slice/shared input, bucket prefill
  layout for 14,336 rows); B7 (KNOWHOW "Prefill chunk cap") already ran c03 at 16,384-row passes (+2.8 %
  pp16384, then rejected only for its +6.38 GiB resident memory, which the transient set removes).
- KVarN: rows of one pass above the quantized groups read rotated FP16 staging (the KVarN view rule), so a
  wider pass changes KVarN numerics as any other pass split already does (2,048 admission steps, checkpoint
  cuts, 512-token decode-beside budget). Contracts are unchanged; 14,208 keeps passes group-aligned and
  `staging_first`/`quant_end` stay group starts (multiples of 128, so of 16). Upstream also states sparse
  selection groups depend on pass starts, so wide passes are not bit-identical to 4,096-row passes past 2,048
  tokens (upstream: greedy replies byte-identical, retrieval 48/48).
- Not ported: upstream's `split_plan.hpp`/`mtp_audit.cpp` edits (ours has no split_plan; mtp_audit drives an
  executor without `wide_batch`), the ext-header/SURFACE files.

**Review round 1 fixes.**
- Lone only: `Model::AllowWidePasses`; serve sets it to `session_count <= 1`. With one session no other request
  can prefill, capture or decode beside the prompt, so every wide step is lone. With more sessions wide passes are
  off entirely (no mapping, `WidePassStatus().refused = not_allowed`, logged at load), which is stricter than a
  per-step flag (a lone prompt there steps on the 2,048 admission interval anyway). Production (4 sessions) thus
  cannot map the scratch at all.
- Cache plans: `PlannedThrough()` is narrow unless wide passes are allowed, so 4-session servers plan exactly the
  passes they run (no 14,336/14,208 grid snapping); identity keeps 4,096.
- MMQ pool: the executor refuses wide passes (`unavailable=mmq_routed_experts`) when any trunk layer's GGUF
  experts would take the MMQ routed GEMMs (not `WmmaExperts`), whose stack pool only grows. UD-Q4 is all WMMA
  (item 3); EXL3 uses its own route; the MTP block runs experts only on its tail rows (<= 224). No MMQ pool
  query exists, so the pool size is not logged; the gate removes the growth path instead of piecing it.
- `PassTokens` takes the wide capacity only for prompt passes; the bench warm-prefix check uses the width the
  Syncs will take (`AcquireWidePasses() ? PassChunk() : PrefillCapacity()`); releases are timed
  (`unmap_ms`, `releases`) and logged on idle release and with the next mapping.
- Extra GPU checks: 4-session concurrent long prompts log `unavailable=not_allowed` and never `status=mapped`;
  a >14,336-token prompt on production settings has step boundaries equal to 4105c4b1's; GTT after release
  equals the pre-prefill level.

**Round 2 (coordinator: production is --sessions 4 with c03).** Supersedes the round-1 session gate and the
`wide_batch = 0` nit.
- Per-step decision in the scheduler: new `TextRunnerCapabilities::lone_prefill_tokens`. While a session is free,
  a prefill step that is lone (after taking it from the queue: no other prefilling, no capturing, no decoding, no
  `waiting`/`kv_waiting` request; parked idle slots do not count) gets budget `min(prompt, lone_prefill_tokens)`
  instead of the 2,048 admission interval. Any other step keeps today's budgets (admission interval, 512 beside
  decoders, short-peer bounds). Admission runs before every step, so a request arriving during a lone step bounds
  the next step: the arrival waits for at most one lone step. Flash-Next declares the executor's wide width
  (`WidePassStatus().rows`; 0 when wide is unavailable, e.g. the MMQ gate).
- Width: `ModelOptions::wide_pass_rows` = 14,336 for one session (unchanged single-session behaviour, plans wide),
  6,144 for several (`kLoneWidePassRows`, chunk 6,016 = 47 x 128, plans narrow: `plan_wide_passes = false`).
  Wait bound for an arrival = one lone step of <= 6,144 rows: c03 at ~1.3k tok/s 4.7 s, UD-Q4 at ~1.7k tok/s
  3.6 s (slower deep in a 100K+ prompt as attention grows, roughly 5-6 s on c03). 8,192 rows would be 6.3 s on c03,
  14,336 rows 11 s, hence the 6,144 cap. Today's 2,048 steps: ~1.6 s / 1.2 s. The gain in production is mostly
  2,048 -> 6,016-row passes (engine note: 4,096 vs 2,048 already +6-11 % on 24K-102K prompts) plus the raster.
- Planning: multi-session servers plan narrow passes (`PlannedThrough` = 4,224), so grid points stay at 2,048
  multiples (no snapping to 6,016 or 14,208) and the runner cuts a lone step at each planned capture, as it cuts
  admission steps today. Identity keeps 4,096. KVarN/pool in-pass checkpoints are unsupported, so captures end
  steps; boundaries of a lone step therefore only move between captures.
- Memory on production (c03, 4 x 1M YaRN, 30 GB K4V4 pool, MTP, ~104 GB used after ready, ~16 GB host free):
  the 6,144-row c03 set is about 0.53 MiB/row = ~3.2 GiB (UD-Q4 ~2 GiB). Mapping needs device free >= set + 1 GiB
  and host pinnable (MemAvailable - CmaFree within the cgroup) >= 4 GiB floor + set + 1 GiB = ~8.2 GiB on c03, which
  ~16 GB free satisfies with ~8 GB to spare; RAM-cache or disk-staging pins that push it below refuse cleanly
  (`event=wide_pass status=refused reason=host_memory|device_memory`, the step stays narrow). Mapping takes about
  50-90 ms plus a clear once per prompt; release (first decode step or idle) drains the streams, 10-15 ms.
- Permanent cost on a multi-session server: indexer rings stay 8,192 rows (2,048 top-k + 6,144 fits), so no
  per-session cost; 6 GiB of reserved address space (no memory); pinned host staging for 6,144 instead of 4,224
  rows (PLE n-gram rows 1,920 x PleEmbeddingDim x 4 B more, token and tile maps a few MB). Single session: rings
  16,384 rows (+52 MiB), 14 GiB reserved.
- MMQ gate unchanged. (Release when a step turns non-lone: done in round 3.)
- CPU tests: `TestLonePrefillTakesLoneSteps` (lone steps of the declared size; a long arrival during the first lone
  step is admitted before the prompt's next step, which is bounded (<= 2,048); the peer never takes a lone step;
  once the peer is done the prompt is lone again; a prompt beside a decoder never takes one). All scheduler tests
  pass; gufo rebuilt; clang-format clean.
- GPU checks to add: production config (c03, 4 sessions, K4V4 pool, 1M YaRN, MTP) on the 116,803-token prompt,
  wide vs narrow arms (narrow arm: a build with `lone_prefill_tokens` 0 or 4105c4b1+items), plus a short request
  arriving mid-prompt (its TTFT, expected <= one lone step + its own prefill); the log's mapped/refused lines with
  device_free/host_available; GTT after release.

**Round 3 (re-review fixes).**
- Only lone steps go wide: the scheduler passes `lone` down (`Request::Prefill(budget, lone)` ->
  `TextRunnerState::SetLonePrefill`). The Flash-Next runner clamps a non-lone step's wide budget to the narrow
  through (4,224), also for in-pass checkpoint steps and the next-step lookahead. So 3+ long prompts filling every
  session (no free session, budget = whole prompt) keep 4,096-row passes.
- A non-lone step releases a mapped wide set first (`event=wide_pass_released reason=peers`, 10-15 ms), so peers'
  KV-pool growth and snapshot pins are not refused while it is held; at most one remap per arrival.
- Lone chunk alignment: a 6,144-row chunk would need 6,272 wide rows, and bit_ceil(2,048 + 6,272) = 16,384 would
  double the rings, so the chunk stays 6,016. Instead the first admission step after a lone step runs to the next
  2,048 multiple plus one interval (2,176 rows after a 6,016-row step, at most 4,095 <= the narrow pass), so no
  128-row sliver pass. Tracked per request (`after_lone_step`).
- Tests: the arrival case checks the step right after the arrival (2,176 = interval + 128 after a 6,016 lone step)
  and that the runner sees lone/non-lone; a new case with 3 long prompts in 3 sessions checks every step beside
  peers is non-lone. All scheduler tests pass; gufo rebuilt; clang-format clean.

**Memory bounds.** Address space reserved: 14,336 x 1 MiB = 14 GiB VA, no memory. Transient set (mapped only
during wide prompt steps, freed before the next decode step or at idle): about 0.33 MiB/row on UD-Q4 (upstream
4.6 GiB) and about 0.53 MiB/row on EXL3 (~7.6 GiB); the exact figure is logged at load
(`event=wide_pass_scratch bytes=`). Mapping needs device free >= set + 1 GiB and host pinnable >= set + 5 GiB,
never evicts or waits; otherwise the pass stays narrow (`refused=device_memory|host_memory|...`). Permanent cost:
each session's raw indexer ring grows from 8,192 to 16,384 rows (13 rings x 128 x 4 B: +52 MiB per session,
counted by `SessionBytes`), pinned n-gram/tile/token staging for 14,336 rows (already in 9b75c8df).

**Tests.** `projection_ops_test`: new `CheckRasterPassWidths` (W8A8 and F16 rows of a 9,001-row pass against
1,031/4,096-row passes, incl. rows across a 4,096 launch-group edge; shapes 320x10240, 640x2560, 2560x6144,
16384x2560) and upstream's four `Run(9001, ...)` fused-projection cases. `continuation_adapter_test`: plans with
`PlannedChunk/Through` (< 16,384 context). `text_generation_scheduler_test`: `TestIdleNotifiesRunnerWhileIdle`.
Built (fnc-gguf): `gufo`, `text_generation_scheduler_test` (all pass),
`qwen38_flash_next_projection_ops_test`, `qwen38_flash_next_continuation_adapter_test`; CPU-labelled
`qwen38_flash_next.*` + scratch arena: 16 pass, `activation_collection`/`hc_mode` Not Run (binaries not built,
as in item 3). clang-format 21.1.8 clean on the changed files.

**Expected effect.** FN-B served 116,803-token prefill (`--sessions 1`): upstream ran 9 steps of up to 14,336
rows (1742 tok/s) against our 29 x 4,096 (1590); expect most of the -8.7 % back (upstream #952: +2-7 % on
28K-85K prompts, plus the grouped raster). pp2048 at depth is unchanged (a 2,048-row pass is narrow; its depth
prefix prefills wide). Production (4 sessions): no change.

**GPU checks for the combined pass.**
1. `qwen38_flash_next_projection_ops_test` (raster pass widths exact).
2. Served 116,803-token prefill, `--sessions 1`, UD-Q4 and c03: log shows `event=wide_pass status=mapped`,
   `prefill_chunks` ~9 with `max_prefill_chunk_tokens` 14,336; tok/s against FN-B (1742 upstream); then the
   second turn (release at first decode, `wide_pass_released` at idle) and RSS/GTT back to the pre-prefill level.
3. Same on the production settings (K4V4, 30 GB pool, 4 sessions, 1M YaRN, MTP): logs must show no wide pass
   (2,048 admission steps) and unchanged timings; then one run with 1 session, K4V4 + pool + disk cache to
   exercise wide passes with KVarN and the pool (cache restore/rollback contracts).
4. Functional `cache` and `long-context` on the candidate (pass boundaries move), `session_test`,
   `snapshot_test`, `continuation_adapter_test`, MTP spec tests; greedy long-reply equality 4,096 vs wide plan as
   upstream checked (expected not bit-identical past 2,048 tokens; quality decides).
5. `gufo bench` pp16384/pp32768 MTP and AR, UD-Q4 and c03 (EXL3 wide), alternating with 4105c4b1+items 1-3.

### 5a. Decode overlap and prefetch

**Port.** Upstream #1048 (`80786f73`) + #1107 (`365cc5a5`), the decode shared-expert overlap, and #1433
(`f0733481`) + #1453 (`286ddd48`), the MALL weight prefetch with the batched GDN commit. Four separable hunks:

- **A1, shared-expert overlap for GGUF decode** (`executor_moe.cpp` Moe + `CalibrateDecodeOverlap`,
  `executor.hpp`, `executor.cpp` Create, `executor_forward.cpp` Run).
  - Our tree already had #1048's `SharedScope` and the capture-safe `JoinSide`, but the Q8_0 overlap needed
    `ExpertMatrixRows(n)` (> 32 rows or prefill), so 1-8-row decode, MTP verify (8 rows) and batch decode (C2/C4,
    `MoeBatch` -> `Moe` for <= 8 rows) ran the shared expert serially. Now `(ExpertMatrixRows(n) ||
    (decode_overlap_ && n <= kVecBatch))`; 9-32 rows stay serial as upstream.
  - `decode_overlap_` is measured at load as upstream #1107 (`CalibrateDecodeOverlap`: one row through every
    Q8_0-shared layer's `Moe`, eager, both layouts alternated over 4 rounds, the first untimed, fastest pass
    each; ties keep serial). It restores the dispatch state; outputs of the two layouts are identical.
    About 0.1 s at load. Layers without a Q8_0 shared expert are skipped (upstream timed every layer).
  - Run's dispatch tuple became `DispatchState()`/`SavedDispatch()` in `executor.hpp` (our extended tuple,
    unchanged fields), shared by Run and the calibration.
  - Hazard check (ours differs from upstream): the side stream's shared expert quantizes `x` and `shexp_up`
    into the two `s_.x_q8` slots; between fork and `JoinSide` the main stream's routed vector kernels read
    only producer rows (`ReadyQ8` -> `s_.mixed_q8_1`) or the mmq per-stream scratch arena (one per stream, so
    the side stream never shares it), and write only `gate_e/up_e/down_e`. The epilogue joins before reading
    `shexp_out`. Graph capture: the side stream joins through `side_start_` recorded on the capturing stream,
    as for the EXL3 overlap already in the tree.
  - EXL3 decode already overlaps its fused shared MLP (`exl3_decode_overlap`, always on, not calibrated): no
    change there. Not ported: upstream's `capturing_` membership query at the fork (a host query per layer
    in eager batch passes); our `SideCapturing()` guards the fallback synchronizes as before.
- **A2, MALL weight prefetch** (`kernels.hpp` `PrefetchRanges`, `embed_norm.hip.cpp`
  `PrefetchRangesKernel`, `executor.cpp` `PrefetchWeights`/`JoinWeightPrefetch`, `executor_internal.hpp`
  constants, `executor_gdn.cpp`, `executor_attention.cpp`, `executor_forward.cpp`).
  - Same sites and sizes as b53be212: after the input projections of a linear layer (12 MiB of `ssm_out`,
    4 MiB of the FFN mixer's down) and of an attention layer when not sparse (#1453: `attn_out` + FFN mixer
    down), and after each MoE the next layer's attention-mixer down (4 MiB). 16 blocks (#1453's final value),
    one read-only stream with fork/join events. Decode only: `!prefill_phase`, <= 8 rows.
  - Our layouts: `WeightBytes` covers F32/F16/BF16/Q8_0/Q5_1/IQ4_NL/Q4_K/Q5_K/Q6_K and EXL3 (trellis bytes;
    upstream skipped every non-Q8/F16/F32 weight). The mixer down is `DecodeMixerDown(m)`: the Q8_0 copy an EXL3
    model's decode reads under `--hc-mode q8`/`q8-calibrated`, else `down` (GGUF, or F16 under `fp16`).
    MTP draft passes go through the same `Attention` (project_output) and Run: their layer's `attn_out` and
    FFN mixer down are prefetched; empty tensors are skipped.
  - Joins: every `Run` body (eager, recorded or both) ends with `JoinWeightPrefetch` in a scope guard, so a
    capture never ends with the prefetch stream unjoined, also on errors. `PrefetchWeights` does nothing
    outside a Run body (`weight_prefetch_scope_`), so the eager batch paths (`ForwardBatchImpl`,
    `MtpForwardBatch`; they call attention with `project_output = false` anyway) and the calibration never
    leave a prefetch pending. KVarN and paged KV only change what attention reads; the prefetch reads weights.
  - Enabled: `decode_prefetch_ = decode_overlap_` (after review also on EXL3, i.e. off there until measured).
- **A2b, Q4_K grouped list rows** (`mmq/mmvq.hip.cpp`): #1433's `kListRows` 2 -> 40 for the split Q4_K grouped
  gate/up launch (3-8 tokens: MTP verify, C2-C8 batch). Same grid-stride walk over the anchor list in ours;
  per-group arithmetic unchanged (upstream: 8-row verification gate/up 468 -> 443 us).
- **A2c, batched GDN commit** (`kernels.hpp` `GdnRestoreLayers`, `recurrent.hip.cpp`
  `RestoreGdnLayersKernel`, `executor_gdn.cpp` `CommitGdnStates`, `executor_forward.cpp` Rollback). It applies
  to our design, adapted: ours commits the kept prefix from the deferred records into the live state
  (FP32 or FP16, `GdnRecord`), not from a base snapshot as upstream did then. One launch (grid y = layer, up to
  32 layers) runs `RestoreGdnStateElement` (the existing kernel body, factored out, so the arithmetic is the
  same code) and, for a proper prefix, the convolution history copy that Rollback did with 30 memcpys.
  About 60 launches fewer per MTP verification. Fallback to the per-layer loop when more than 32 layers.
  Wide verifications (`RollbackWide`), batch-path segment commits and snapshots/checkpoints are unchanged;
  Rollback still synchronizes before snapshots or captures read the states.

**Tests.** `gdn_ops_test` (GPU): `RestoreGdnLayers` over three layers, FP32 and FP16, every keep of the short
cases, against `RestoreGdnState` and the expected conv rows, a layer without a source keeping its history.
Built (fnc-gguf): `gufo`, `qwen38_flash_next_gdn_ops_test` (no warnings); CPU-labelled `qwen38_flash_next.*`: 15 pass,
`activation_collection`/`hc_mode` Not Run (binaries not built, as in items 3-4). clang-format 21.1.8 clean on the changed
files (`mmq/` is excluded from the check).

**Expected effect** (upstream ROCm 10.1 numbers): A1 about +1.5 % AR and +1.4 % MTP (EXPERIMENTS: serial shared
expert with the prefetch kept 32.0 -> 31.51 AR, 73.46 -> 72.45 MTP); A2 30.5 -> 31.2 tok/s AR tg128 (+2.3 %),
#1453 +1.2 % at d16K; A2b and A2c a few tenths on MTP. Together roughly 3-4 % of the measured 7.1-7.3 % decode
gap; the rest is item 5B (fused GDN decode, router, HC mixer, `mul_mat_vec_q8_ahead`).

**GPU checks for the combined pass.**
1. Load log/behaviour: `decode_overlap_` chosen (add nothing; check via rocprofv3 that a decode trace shows
   the shared expert's `mul_mat_vec` on a second stream and `PrefetchRangesKernel` on a third).
2. `qwen38_flash_next_gdn_ops_test`, `session_test`, `snapshot_test`, MTP spec tests (rollback/commit exact).
3. `gufo bench` UD-Q4 AR tg128 at d0 / 32K / 128K and MTP, A/B against 4105c4b1 + items 1-4; c03 (EXL3, prefetch
   on) AR/MTP A/B — if EXL3 loses, set `decode_prefetch_ = decode_overlap_` for EXL3 too.
4. Multi-session C2/C4 (batch decode, overlap in `MoeBatch` <= 8 rows) and the production K4V4 + 30 GB pool
   config with MTP (KVarN decode, paged KV, graph capture, typical acceptance).
5. Functional `cache` and `long-context` (rollback/snapshot contracts with the batched commit).

### 6. MTP draft length

**Diagnosis (FN-B artifacts `build/b1/pass-20261130fnb/art/smtp-*`, `served.jsonl`).** I found no length-policy loss on
the FN-B workloads; the 4-7 % gap is the cost of each cycle.
- `accepted_per_step` is `accepted / (completion - accepted)` (`tools/gufo/model_bench/llm.py:447`), i.e. accepted
  drafts per *cycle*. Repetitive d0: ours 119 accepted of 119 in 9 cycles (13.22), upstream 120/120 in 8 (15.0).
  That is one cycle. At 32K both take 9 cycles (ours 119/119, upstream 119/122).
- Chains longer than 7 are prompt-lookup copies, not MTP drafts. `--draft-tokens` (max 7, `kMaxMtpDraftTokens`, the
  same in upstream) caps only model drafts. Copy-only cycles verify wide (`max_copy_rows` 64, widths 8 -> 16 -> 32 ->
  64 after two whole copies each). That code is identical to upstream's.
- Where the repetitive cycle goes: upstream's first cycle drafts 7 (each draft gated at p 0.75). Ours keeps the
  length controller's first-cycle width (prior 0.75 per depth, new cost table -> 4 drafts at d0) until acceptance is
  observed. So we start 3 tokens behind and need one more cycle. This first-cycle rule is deliberate. In plan W9
  (`plan/archive/rotated-quant/W9-RESULTS.md`, I1 ABBA) the confidence rule from the first cycle (I1a) made
  `d4_ko_instr_04` (9-token reply) +12.9 ms slower. V1 (the controller's first cycle) removed that regression with
  0 slower prompts. Kept.
- Mixed text: ours is the better policy. d0: 119 drafted / 69 accepted / 59 cycles, against upstream's 138 / 66 / 62.
  32K: 123 / 75 / 53 against 130 / 70 / 58. Ours has fewer cycles and fewer wasted drafts. Per cycle, though, ours
  costs 51.1 against 46.6 ms (d0) and 52.6 against 45.8 ms (32K). The AR gap is 34.6 against 32.1 ms/token (d0) and
  34.7 against 32.3 (32K). The rest is multi-row verification cost (decode attention `<4>`, routed/dense decode),
  which items 1 and 5 address.
- Served path (`--sessions 1`): cycles are equal (231/236, 121/120, 233/233, 105/108), ours drafts fewer, and the time
  per cycle is higher. Same cause.
- Real gap, production only: our confidence rule (Kyojin TierRule, W9 I1: +8.5 to +10.4 % C1 greedy decode against
  the controller) needed `DecodeConcurrency() == 1`. On production `--sessions 4`, a lone greedy request therefore
  fell back to the pre-I1 controller. Upstream gates every lone request (`kMtpAloneGateProbability` 0.75 when
  occupancy <= 1 and not planned, #1459), whatever the session count. FN-B ran `--sessions 1`, so it did not see
  this gap.
- Upstream's rule against ours. Upstream drafts up to `max_draft_tokens` and stops after the first draft with
  full-vocabulary p < 0.75 (0.85 in cohorts; sampled stops at q < 0.95; planned batches drop a final draft below 0.6).
  Ours is the product-of-probabilities tier rule (continue at 0.6, or 0.9 after 3 drafts; keep at 0.3/0.4) over the
  top-64 softmax, with the AR backoff kept. FN-B mixed numbers favour ours, so ours stays. The remaining upstream
  pieces were not ported:
  - the sampled q gate. Our production runs typical acceptance, which accepts more than q predicts. The adaptive
    controller learns that; a fixed 0.95 q gate would cut chains that would have been accepted. V3-2 measured typical
    acceptance on our controller at +8 to +23 %.
  - the C>1 planned-batch gate and drop. Our batched heads return no confidence; this would need a device-side
    confidence. Open item.

**Change.**
- `mtp_policy.hpp`: `MtpConfidenceRuleApplies(sampled, planned_batch, deferred_head, occupancy, explored)`. It is
  true for a serial greedy cycle at occupancy 1 after the first observed cycle, on any session count.
- `engine.cpp` `PrepareDecode`: uses it. The only behavioural change is dropping `DecodeConcurrency() == 1`.
  - Greedy output is unchanged: width never changes greedy tokens.
  - Sampled and typical-acceptance requests, planned batches and deferred heads are untouched.
  - On a multi-session server, the serve path's serial step passes occupancy 1 and only a lone decoder takes it;
    peers decoding together take the batch path. A queued or prefilling peer (`residents > 1`) still disables wide
    copies, as before.
- Options, decided. `--draft-tokens` stays canonical: it caps model drafts per step (Flash-Next 1-7, DFlash2 block
  bound, DSpark proposals). Upstream's "Deprecated and ignored" does not apply: our model reads it, and the
  production supervisor passes 7 (= upstream's per-model default).
  - `--min-draft-tokens` stays live for Qwen dense MTP in `prompt`/`bench` (`SpeculativeVerifier` adaptive floor).
    Every HTTP backend requires 1, so deprecating it in serve would only churn `qwen27b/cli_test.py` (earlier survey:
    "CLI churn; check supervisors before adopting" f4bc1adb).
  - Help text in `serve.cpp` (both parsers) is clarified: `-d`: "Maximum model draft tokens per speculative step;
    prompt-lookup copies may verify more (default: 7)"; `--min-draft-tokens`: "Adaptive draft floor; HTTP backends
    require 1 (default: 1)".
  - `docs/models/qwen3.8-flash-next/README.md` now describes the chain policy.
- Files: `src/models/qwen38_flash_next/mtp_policy.hpp`, `src/models/qwen38_flash_next/engine.cpp` (`PrepareDecode`
  hunk only), `src/cli/serve/serve.cpp`, `tests/models/qwen38_flash_next/mtp_sampling_test.cpp`
  (`CheckConfidenceRule`: scope cases), `docs/models/qwen3.8-flash-next/README.md`.

**Tests (CPU).**
- Built `gufo`, `qwen38_flash_next_mtp_sampling_test` and `prompt_lookup_test`. `qwen38_flash_next.mtp_sampling` and
  `prompt_lookup_test` pass.
- clang-format 21.1.8 is clean on the four C++ files.

**Expected effect.**
- FN-B single-mtp `--sessions 1`: unchanged (same draft counts and hashes). Its gaps close through items 1 and 5.
- Production `--sessions 4`, lone greedy request: from the controller to the I1 rule, expected about +9 % decode.
  This is W9's measured C1 gain; it has not been measured on a 4-session server.
- Lone sampled and typical-acceptance requests: unchanged.

**GPU checks for the combined pass.**
1. single-mtp mixed and repetitive at d0/32K, `--sessions 1`: draft_n / accepted / completion sha must equal the
   pre-item-6 build of the same tree. Timing is the FN-B comparison.
2. Served path on the production config: c03 or UD-Q4, `--sessions 4`, K4V4 30 GB pool, YaRN 4, MTP, typical
   acceptance on.
   - Run `fnb_served.py` greedy C1 with A B A B against 4105c4b1+items 1-5: completion hashes identical, draft counts
     changed, decode per request.
   - Watch the first request on each slot for a one-time stall (a new MTP graph key with candidates is captured per
     session; W9 ABBA2 saw about 0.6 s once).
3. The same server with a sampled typical-acceptance C1 request and a C2/C4 greedy batch: draft counts identical
   to before. This checks the scope.
4. `pi_agent.py` 8/8 and functional `cache`, `long-context` on `--sessions 4`: greedy outputs unchanged.

**Open.**
- First-cycle width on repetitive text (one cycle per request; at most about 6 % on a 128-token reply). Revisit only
  with a trace replay (`spec_sim.py`; the W9 traces were deleted with `_ai.tools`).
- Upstream-style batched confidence (gate 0.85 / drop 0.6) for C>1 greedy.
- Device-side greedy confidence (argmax + logsumexp) instead of the top-64 candidate kernels and readback. This is
  probably under 0.1 ms per cycle and the thresholds would need recalibrating.

#### 5a, after review (reviewer items applied)

- EXL3 prefetch off: `decode_prefetch_ = decode_overlap_` for every model (EXL3 has no Q8_0 shared expert to
  measure, so it stays off). GPU pass: A/B c03 AR/MTP with that line forced on before enabling it.
- Calibration logs its choice: `Executor::decode_overlap_calibration()` -> `Model::DecodeOverlapSummary()` ->
  serve load log `event=decode_overlap measured=1 overlap=0|1 prefetch=0|1 serial_ms= overlap_ms=` (separate
  hunks in `engine.cpp/.hpp` and `inference_backend.cpp`, after the `wide_pass_scratch` line). The overlap must win
  by 2 % (`best[1] < 0.98 * best[0]`); near-ties stay serial. Comment: one eager row is biased against graph
  replay, as upstream.
- `PrefetchWeights` skips a range whose start is not 16-byte aligned; the launch error is asserted in assert
  builds (`hipPeekAtLastError`).
- `gdn_ops_test`: five layers, each with its own initial state, records (scaled copies) and convolution source,
  each compared with its own single-layer `RestoreGdnState` (FP32 and FP16); even layers copy history, odd ones
  keep the sentinel; layer 0 also equals the fixture's expected state.
- Reviewer item 4 skipped as asked. Rebuilt `gufo` + `qwen38_flash_next_gdn_ops_test`; CPU tests and clang-format as
  above.

#### 6, review fixes (reviewer: no blockers)

- `MtpConfidenceRuleApplies` now takes `MtpCycleScope`, a struct with named fields (designated initializers in
  `PrepareDecode`), so the flags cannot be swapped. It uses `occupancy <= 1`, as upstream does.
- Scope, stated precisely in the comment. The serve path's serial step always reports occupancy 1
  (`QwenFlashNextTextRunner::DecodeStep`, inference_backend.cpp ~3503), so every decoder without a batched plan gets
  the rule. Queued, prefilling or capturing peers do not turn it off; they only disable wide copies. This matches
  upstream's lone gate. The "lone greedy request" wording above means this serial-step scope.
- README thresholds were checked against `MtpConfidenceRule::Step`.
  - Continuing needs a product of at least 0.6 to draft the 2nd and 3rd tokens, and at least 0.9 from the 4th.
  - A draft is dropped below 0.3, or below 0.4 from the 4th draft. The first draft is always kept.
- The test uses named scopes and adds an occupancy-0 case.
- `qwen38_flash_next.mtp_sampling` and `prompt_lookup_test` pass. clang-format is clean on all four files.
- `gufo` is up to date. One link attempt failed on another line's half-written `DecodeOverlapSummary` (item 5a); the
  next build had nothing left to do.

### 7. Load time

**Where the 45 s went.** There is no steady load gap. Every `mb`/`served` run starts after `dropc` (drop caches plus
compact), so all loads are cold. Ours loads in 20.4-21.5 s in every UD-Q4 run except the first one,
`sar-ours1` (`load_completed elapsed_ms=66133`). Upstream takes 20.6-21.7 s. EXL3 c03 shows the same pattern:
81 s on its first run, then 32-33 s.
The cause is the full-content GGUF identity (`core::GgufIdentityHex`, SHA-256 over every shard read with
O_DIRECT). `qwen38_flash_next::Model::Load` called `m->ArtifactIdentity()` unconditionally to pass it to
`LoadAbliterationProfiles(...)`, even with no `--abliteration-profile`. The result is cached per
inode/size/mtime/ctime in `$XDG_CACHE_HOME/gufo/gguf-sha256-v1/`. The bench's XDG dir
(`pass-20261130fnb/xdg/ours`) was fresh, so the first run hashed all 111 GB and later runs hit the cache. The
digest file timestamps show this:
`xdg/ours/gufo/gguf-sha256-v1/`: 1930fa2f… 10:18:20.2 (shard 1, 11 MB), ee4bbbd3… 10:18:40.5 (shard 2,
49.9 GB), d529c992… 10:19:00.5 (shard 3, 49.4 GB), 32726587… 10:19:05.4 (shard 4, 12.1 GB). That is 45.2 s at
about 2.46 GB/s, bound by single-thread SHA. The next log line, `decode_scratch_reserved`, is at 01:19:05 UTC,
and load started at 01:17:59. Upstream b53be212 has no abliteration and fingerprints only when the disk cache is
on (`runner.cpp:994`). Our serve path also gates its own `FingerprintArtifact` on `DiskCacheEnabled`. Only the
engine call was ungated.
Configuration dependence: the hash runs again on a first launch with an empty or unwritable XDG cache. It also
runs when a shard's inode, size, mtime or ctime changes, for example after a re-download or copy. With the disk
cache on (production), the serve path still fingerprints model and MTP by design. That cost is one-time per file
stamp.

**Fix.** `src/models/qwen38_flash_next/engine.cpp` (Model::Load) computes `ArtifactIdentity()` only when it
is needed: `!options.abliteration_profiles.empty() || options.abliteration_updates`. `abliteration_updates` comes
from `--allow-profile-updates`, which is off by default. Computing the identity at load in that case keeps the
first runtime PUT from hashing cold for about 45 s under `update_mutex` (review should-fix). `--collect-dir`
computes the identity itself when collection starts. Weights are untouched (byte-identical; the identity was
never an input to weight loading). EXL3 goes through the same call (`NativeArtifactIdentity`), so its first-run
48 s also goes away when no profiles, no profile updates and no disk cache are configured. Review nit 3: a
`runtime_error` thrown from the identity on PUT is not caught by `HandleProfileUpdate`, but the connection
handler's `catch (const std::exception&)` (`http_server.cpp` ~3015) maps it to 500 `server_exception`. It does
not escape, so no change.

**Tests.** `gufo` builds (CPU, fnc-load). `gguf_identity_test` passes. clang-format is clean on engine.cpp.

**Expected effect.** A cold first launch without profiles or disk cache drops from 66 s to about 21 s, the same
as later launches and upstream. Warm launches are unchanged. EXL3 first launch drops from 81 s to about 33 s.
The remaining EXL3 33 s against UD-Q4 21 s is a separate load cost, not studied here.

**GPU pass must check.**
1. With a fresh XDG cache dir, `rm -rf xdg/ours/gufo` then dropc, the first ours UD-Q4 load is about 21 s,
   and no `gguf-sha256-v1` files are written without disk cache or profiles.
2. With `--abliteration-profile`, the profile still loads and its identity check still rejects a profile for
   another model.
3. With `--allow-profile-updates`, the identity is computed at load, so the load is about 45 s longer on an
   empty digest cache, and a runtime PUT of an abliteration profile still works.
4. The disk-cache served path still fingerprints and restores across restarts.
Open: memoizing `ArtifactIdentity()` in Model would avoid rehashing on every PUT and collection run when no XDG
cache is writable. It is not done, to keep the header unchanged.

### 9. EXL3 prefill fp16 reconstruct

**Dropped (user, 2026-11-30): about 1 % and slightly worse KL.** FN-E removed the fold completely from gufo-fnc-all, including the option, executor, kernels, tests, bench and docs (`plan/serving/FN-E-NOTES.md`).

Worktree `/home/m2on/projects/gufo-fnc-exl3` (uncommitted), build `build/fnc-exl3/`.

**Where the c03 pp2048 gap actually is** (FN-B `exl3-ours` vs `q4-ours` rocprofv3 DBs, one layer's kernel sequence, main stream; ~29 ms per EXL3 GDN layer vs ~21.7 ms for UD-Q4):
- dense EXL3 GEMMs already run at the X3 core's ceiling: GDN qkv 2560->10240 2.8 ms (38 TF), z 2560->6144 1.73 ms (37 TF), out 6144->2560 1.77 ms (36 TF), attention q 2560->12288 3.4 ms (38 TF). The brief's "HalfPrefillGemmKernel 2,580 ms" also counts the HC plain-F16 GEMMs (`HalfPrefillGemmKernel<128,64,4,2,kF16>`, ~350 ms of it) and the side-stream shared expert, which overlaps the routed experts.
- per layer the EXL3 path costs extra: HC fp16 path about 3 ms (HC down 10240->320 F16 GEMM 1.0-1.4 ms vs UD-Q4's W8A8 0.43 ms, HcCombine 1.5 vs 1.0 ms, separate HcMixEpilogue ~1.1 ms); routed experts about 1.8 ms (`RotateGateUpTokens` 1.3 ms + `RestoreActivateScaleBuckets` 0.47 ms; the bucket GEMMs themselves are at parity with UD-Q4's routed GEMMs); on GDN layers the z projection runs serially (UD-Q4 runs it beside the recurrence, 3.6 ms hidden); dense input rotations ~0.5 ms.
- B7 (KNOWHOW, Nov 8) already measured the X3 core on FP16 weights from global ("b"): dense qkv/z/q +5..7 %, out -1.5 %, routed at 80 rows/expert -45 % (16.0 vs 29.2 TF), and decode is not the dense limit (a/c 1.06-1.08).
- So the fold can win at most the k=2560 dense GEMM 5-7 % plus the rotations it removes from multi-target calls: an estimated 10-25 ms of ~1,580 ms at pp2048 (about 1 %), not 1,296 -> 1,775. The larger levers are the HC fp16 path, the routed rotation/restore stages and z/recurrence overlap.

**Design (implemented).**
- CPU reference `quant::exl3::FoldRotationsF16` (`src/core/quant/exl3/format.{hpp,cpp}`): W_eff^T = (diag(suh) H_k W' H_n diag(svh))^T as FP16 [n][k]; per 128x128 block, FP32 butterflies along n then along k (HadamardBlocks' order), then ((v * 2^-7) * suh) * svh, one FP16 RNE. `HadamardBlocksImpl` now calls a shared `Butterfly` (same arithmetic).
- GPU `gufo::hip::LaunchExl3FoldRotations` (`src/core/quant/exl3/fold.{hpp,hip}`): one 256-thread workgroup per 128x128 block decodes its 64 tiles (X2b lane decode) into LDS, Butterfly128 along n in registers, transposes each half through LDS, Butterfly128 along k, scales with pinned products and stores 4 FP16 per lane. Bit-identical to the CPU reference by construction (same butterfly order, explicit product order).
- `gufo::hip::LaunchExl3FoldedPrefillGemm` (`src/models/qwen/hip/kernels/prefill_fp16.hip`): the X3 `HalfPrefillGemmKernel` tiles with `kF16` weights and the plain store epilogue (128x64 up to 64 rows, else 256x256 / 128x256 as `PickExl3Tile`); one ascending K16 chain per output, so values do not depend on rows, tile or the output range.
- Executor (`runtime/executor_dense.cpp`, `executor.hpp`, `executor.cpp`): `Executor::Options::exl3_folded_bytes` (default `kExl3FoldedBytes`, now 0, see review round 1) and `kExl3FoldedMaxK` = 2560. At `Executor::Create`, before any session, `FoldExl3Projections` folds the model's dense EXL3 projections with k <= 2560 in layer order (attention q/k/v, indexer q/k, GDN qkv/z; then the MTP layer) into one device pool until the next one does not fit; the shared expert stays fused (it overlaps the routed experts on the side stream). Log line `event=exl3_folded projections=N bytes=B budget=B complete=0|1`.
- `Exl3DensePrefill` splits each call: resident projections -> `Exl3DensePrefillFolded` (x narrowed to FP16 once per piece into the slab the fused route rotates into, then one folded GEMM per projection; a view is a run of the parent's rows), the others -> `Exl3DensePrefillFused` (the previous code, now on spans). New diagnostic `prefill_dense_folded_gemms`.

**Deviations from the brief, and why.**
- No row-count crossover in the dispatch. The prefill contract (`exl3_prefill_ops.cpp` chunk tests, "Always X3, including a singleton/tail; a GEMV row threshold would change the reduction tree when a prompt/checkpoint chunk moves") requires a row's values not to depend on its chunk. A resident projection therefore takes the folded GEMM at every prefill row count; the crossover becomes a per-projection question (fold it or not), measured by the bench below. Small chunks of a resident projection read 2-4x the weight bytes (FP16 vs trellis).
- No LRU across chunks. The weights never change, so the "cache" is a fixed resident set chosen at load as a prefix of layer order within the budget: a function of model and budget only (never of the requests served), bit-exact for every chunk. An LRU over a cyclic 48-layer scan with a 2 GB budget against 3.84 GB of k=2560 dense FP16 weights would evict exactly the entry needed next (0 % hits); folding a non-resident projection per use costs about as much as it saves (B7: qkv fused 5.85 ms vs FP16 5.57 ms at 4096 rows; the fold writes 52 MB).
- No hot-expert batched reconstruct + grouped GEMM. B7: FP16 weights from global lose 45 % on routed shapes at 80 rows/expert; at 640 rows/expert the fused bucket GEMM is already 34.2 TF (the dense ceiling). Reconstructing a 2560x640x3 expert writes 9.8 MB (~50 us) against ~85 us of GEMM at 256 rows. With 2,048-4,096-row chunks (mean 40-80 rows/expert) and 512 x 48 experts (240 GB FP16), neither a per-chunk nor a cached fold can pay. Left out on that evidence; the bench's `shexp_gate_up` row (2560->640) measures the expert shape's crossover directly.

**Memory.** One device pool of at most `exl3_folded_bytes` (2 GiB default), allocated once at executor creation (before the session planner), never grown or evicted; a failed allocation leaves every projection fused. c03: GDN qkv 52.4 MB + z 31.5 MB per linear layer, attention q 62.9 MB + k/v 2.6 MB each per attention layer; 2 GiB holds about the first 26 of 48 layers' k=2560 projections (~323 MB per 3 linear + 1 attention layers). No per-call scratch: the FP16 input reuses the existing rotation slab.

**Tests run (CPU, build/fnc-exl3).** Build of `gufo` + touched targets; `quant_exl3_format_test` (new `TestFold`: four formats, every folded value within half an FP16 unit + the FP32 butterfly bound of the exact double fold, >= 99 % exactly nearest, column ranges equal the full fold, x W_eff equals `GemvReference` within the FP16 weight rounding): OK. clang-format (pinned 21.1.8) on every changed/new file: clean. Builds: `gufo`, `quant_exl3_format_test`, `quant_exl3_fold_gpu_test`, `qwen38_flash_next_exl3_ops_test`, `qwen38_flash_next_exl3_fold_bench`.

**Added for the GPU pass (built, not run).**
- `quant_exl3_fold_gpu_test` (labels gpu;hip;gfx1151;exl3): GPU fold == CPU reference bit for bit (K4 mul1, K5 mcg, K6 3inst, K2.5 mul1, K8 mul1; whole and column ranges); folded GEMM rows bit-identical at 1/33/64/65/257/300 rows (all three tiles) and for an output range; vs FP64 dot.
- `qwen38_flash_next.exl3_folded_prefill` (`exl3_ops_test --folded-prefill-only`): fixture executor with a 1 GiB fold budget; folded and trellis routes both run; logits and every residual row bit-identical for chunks 1/3/8/9/32/33/64; residual relative RMS vs the trellis-route executor < 5e-2 (printed; tune). All other fixture executors pin `exl3_folded_bytes = 0`, so the existing exact count/bit tests keep the trellis route.
- `qwen38_flash_next_exl3_fold_bench` (EXCLUDE_FROM_ALL; `tools/qwen38_flash_next/bench/exl3_fold_bench.hip`): per c03 shape (qkv K5, z K5, q K6, k/v K8, out K6, shexp gate/up and down K6) and 16..8192 rows: fused (rotate + trellis GEMM) vs folded (narrow + FP16 GEMM), GEMMs alone, TF, fold cost and calls to repay it, crossover.

**What the GPU pass must measure.**
1. `qwen38_flash_next_exl3_fold_bench` first (no model, ~3 min): if folded is not faster at 2048/4096 rows for qkv/z/q, set `kExl3FoldedBytes` = 0 (or drop the item) before any model run; if out (k=6144) wins too, raise `kExl3FoldedMaxK`. The 16/64/256-row columns are the cost on short chunks.
2. Correctness: `quant_exl3_fold_gpu_test`, `qwen38_flash_next.exl3_folded_prefill`, then the existing `qwen38_flash_next.*` EXL3 suites (they pin the fold off except model-level runs through the engine), cache/rollback functional suites on c03 (the fold changes c03 prefill bits; decode is unchanged, so prefill-vs-decode consistency checks are as before).
3. Quality on c03 vs the current path: KL256/top-1/NLL on the saved 32,760-position BF16 teacher (`tools/qwen38_flash_next/rq_quality/bf16_reference.py` + `tools/qwen27b/rq_quality/metrics.py`; last recorded 0.041742 / 90.83 % / 2.16205), plus `mtp_audit` (known 0.0070984 oracle gap; must not grow).
4. Speed: c03 pp2048 and pp16k (1,296 tok/s before, fp16 KV, `--hc-mode fp16`), with the budget at 2 GiB and, as a ceiling, at 4 GiB (all k=2560 dense resident); load time and the `event=exl3_folded` line; device memory after load.

**Review round 1 (applied).**
- Default off: `kExl3FoldedBytes` = 0. New canonical option `--exl3-folded-bytes N` on `serve llm` (and its help parser) and `bench`, through `TextRunnerCacheOptions::exl3_folded_bytes` / `ModelOptions::exl3_folded_bytes` -> `Executor::Options`; other architectures refuse a nonzero value. `docs/SERVER.md` lists it.
- Determinism: the resident set depends only on model + budget. Before allocating, `hipMemGetInfo` must show free >= planned pool + `kWidePassSpare` (1 GiB, moved to `executor_internal.hpp`) + `kExl3FoldedFreeFloor` (8 GiB for the sessions sized later); otherwise, or if the allocation fails, nothing is folded and the log says `event=exl3_folded projections=0 ... planned=B refused=device_free|allocation_failed|device_query_failed`. Never a partial set chosen by free memory.
- `alignas(16)` on the fold kernel's LDS union.
- Test: a budget that ends inside a layer (q/k/v + indexer Q folded, indexer K and the output projection fused): exact prefix check, both routes in one call, chunk bits 1/9/33/64. Comments note that only the last chunk's logits exist (residual rows are all compared).
- Quality probes: `gpu_probe.cpp` pins `exl3_folded_bytes = 0`; `rq_logits_probe.cpp` takes an explicit `--exl3-folded-bytes N` (default 0) and records the resident bytes in its metadata (`exl3_folded_bytes`), so a folded KL run is explicit and labelled.
- Bench rows now 16/32/64/128/256 ... 8192 (quick: 16/64/512/2048/4096).
- **Short appends.** Because there is no row-count switch, a resident projection also takes the folded GEMM for short appends and continuation chunks (16-64 rows read the FP16 weight: 2-4x the trellis bytes). The GPU pass must time short appends end to end (cached second turn, functional `cache` replays) with and without the fold. A projection that loses there is excluded from the fold as a whole (`kExl3FoldedMaxK` / the admission list), never by rows.
- GPU pass usage: `--exl3-folded-bytes 2147483648` and `4294967296` (all k=2560 dense resident) against 0; production must be stopped (the free-memory floor needs about planned + 9 GiB free at load).
**Review round 2 (applied).**
- A nonzero `--exl3-folded-bytes` whose planned pool is refused (`device_free`, `allocation_failed`, `device_query_failed`) now fails the load with that reason, instead of continuing unfolded: one binary and one set of flags give one set of prefill bits (the disk cache cannot tell folded from fused prefixes apart).
- A nonzero value on a Flash-Next GGUF model fails at executor creation ("applies only to Flash-Next EXL3 packs"); help texts and `docs/SERVER.md` say so.

### 8. Pending capture reuse

**Cause (re-read from the FN-B logs).** After a 1-token preparation the live frontier sits exactly at the prompt
end (`live_frontier_captured ... tokens=2040`; the sampled token is not advanced). So the frontier itself is the
state the retry needs. It is rejected by the prefix index's stable-prefix rule, not by a missing rollback: a
request may consume a live frontier past its stable boundary (chat framing, here ~2032) only when a checkpoint at
or before that boundary exists ("live frontiers never attest a fallback"). With `--cache-disk` the stable
boundary (2032) and the off-step prompt end (2040) of the preparation were both still queued
(`cache_disk_queued_bytes=363319520` on r4; published only after r5's acquire). The index sees only published
entries, so `PrepareAdmission` reassigned the slot (`live_frontier_captured reason=reassignment`) and r5
prefilled 2040 tokens. `PendingPublication` did not wait, because it looks up with stable 0 and so counted the
live frontier as available. Without a disk nothing was captured at all (`CaptureRefused` true), so there was no
fallback and no prompt-end copy.

**Design.**
1. *Queued captures are found* (`Impl::PendingFallback`, applied in `Impl::Lookup`, the single choke point every
   lookup site uses: Acquire, PrepareAdmission, ReclaimRows, ContinuedTokens, PendingPublication, the disk-step
   check). A capture in `pending_durable` whose tokens prefix the prompt at or before its stable boundary, with
   the same input identity, attests the fallback exactly as a published checkpoint there would. An immediate
   identical retry then continues the live frontier: zero copy, zero prefill, nothing waits for the disk. When
   the frontier has moved on (a full answer, then a regenerate), the existing `PendingPublication` wait still
   applies (bounded at 2 s for short replays); after publication it is a disk restore, as before.
2. *Early prompt-end capture.* Nothing new is scheduled. The complete-prompt capture already runs after the first
   token (`CapturePromptSnapshot` → `CaptureDurable`, async where the scheduler overlaps it). With a disk it was
   already queued during the preparation; the gap was only the lookup (point 1). Without a disk the same capture,
   at the same moment and with the same spacing, now becomes the slot's **held prompt end**. It adds no prefill
   split: the stable boundary is still refused without a disk, and the test asserts a single prefill pass.
3. *Disk-off holding area.* `Entry::held` is one point per slot, built by the rewind-point code path
   (`CaptureRewind(as_held=true)`): host-arena copies of private states and tails, plus retained device rows where
   the adapter retains them and host copies otherwise. `FindRewind` considers it beside the rewind point. A held
   point equal to the whole prompt serves an unchanged retry (`whole` = `ReusesWholePrompt`), and after `Rewind` the
   restore checks `HasDecodeFrontier`. A held point never marks the conversation as dropping replies
   (`rewind_wanted`). Disk mode keeps its write path unchanged: no held points there.
   - **Bound:** `ComponentCacheResources::held_capture_bytes`, default `kHeldCaptureBytes` = **4 GiB** of
     snapshot-arena bytes (whole arenas), counted in `held_arena_bytes`. A single point may take at most a quarter
     (1 GiB), so a deep prompt whose rows the device cannot retain is not copied whole. Without a disk the
     snapshot pool limit grows by the same 4 GiB (`reassignment_snapshot_bytes` + held). Every arena also passes
     the existing `snapshot_room` / `HostSnapshotCeilingBytes` host and heap checks. There is no CLI flag; a runner
     sets the field, and 0 disables holding.
   - **Eviction:** a new point that does not fit evicts the least recently used idle slot's held point (by
     `Entry::used`, only one whose arenas the drop actually returns), logging `event=held_evicted`. Otherwise
     the new point is refused (`held_refused`). A held point is also dropped whenever its slot is reset
     (`DropRewind` on reassignment, restore, row reclaim and restore failure, and `Invalidate`). It is replaced
     by the slot's next held point, and dropped at Commit if the new frontier no longer extends it.

**Files.** `src/cli/serve/component_text_cache.{hpp,cpp}`, `tests/cli/component_text_cache_test.cpp`.

**Tests (CPU, fnc-cache build).** New:
- `PendingStableBoundaryLetsARetryContinueTheLiveFrontier` (disk; writer gated so both captures stay queued):
  the retry gets cached=192/192, no disk hit, no prefill, and the same next token. With `PendingFallback`
  disabled it hangs or fails (cold reset), checked once.
- `HeldPromptEndServesAnImmediateRetry` (no disk): a retry after a 1-token answer and after a 5-token answer
  both restore 192/192 with the same first token. The first request runs a single prefill pass (no split). After
  a slot reset the point is gone. With `held_bytes=0` the old behaviour (cold) holds.
- `HeldPromptEndsAreBoundedAndEvicted`: three conversations, room for two 1 MiB points. The third evicts slot 1
  (`held_evicted slot=1`); slots 2 and 3 retry from memory and slot 1 prefills cold.

Changed: `RefusedCaptureIsKnownBeforePrefill`. Without a disk, the complete prompt is no longer refused, unless
the held room is 0. Results: `component_text_cache_test` passes as a whole and alone. One ctest run aborted in the unchanged `FailedWriteBackKeepsTheLiveFrontier` (`remove_all` raced its own live writer: stable 0, disk mode, so the new code is not on its path); six reruns of it and a full rerun pass. `text_model_runner_test`, `inkling2.cache_tree`, `continuation_cache_test` and `cache_workloads_test` pass. `cache_disk_faults_test` fails in the pinned container on an environment error (`GLIBC_ABI_DT_X86_64_PLT not found` loading the gate library), unrelated to this change. Format check: clean on the three files (pinned clang-format 21.1.8).

**Risks / GPU pass.**
- Flash-Next whole-prompt reuse of a live frontier and of a rewound point relies on `HasDecodeFrontier` (default
  true for Flash-Next). Verify that the FN-B multi-ar retry shows `reuse=live selected_tokens=2040` (disk) and
  `reuse=rewind ... point=held` (no disk), with `prefill_tokens=0`, and that the output matches a cold run.
- No-disk mode now copies the prompt-end state (~180 MB for 2K on UD-Q4) once per request after its first token.
  The FN-B slot snapshot copied 181 MB in 2.7 ms. Check the single-ar and served TG/TTFT rows without a disk for
  a measurable change. With the KV pool, retained rows add no copy but keep pool blocks while the slot lives
  (they are the slot's own blocks).
- Disk mode: a regenerate after a full answer still waits for (or restores from) the published prompt end. That
  is not from host memory, because doing so would need a second host copy or a restore path from a queued job's
  sources; left open.
- The held point is per slot. A retry that lands after its slot was reassigned to another conversation prefills
  cold without a disk (upstream's RAM cache would keep it). Open: keep held points across resets in a global LRU
  when all their pieces are host copies.

#### 8, after review (reviewer items applied)

- **Disk-on held prompt end (design point 1, regenerate).** With a disk cache and an adapter that retains rows in
  device storage (Flash-Next with the KV pool, the production setting), the complete-prompt capture is built by
  `CaptureRewind(as_held, on_disk, off_step)` and written through `PersistRewind` (off-step prompt end:
  `kPromptEnd` purpose and `prompt_inputs`, as before). The write reads retained device rows plus host copies of
  the private states, tails and the small components the adapter does not retain (Flash-Next token rows). That is
  what the ordinary capture reads, apart from the token rows.
  - The point stays as `Entry::prompt_end` only while its job is queued. It is dropped when the publication is
    tracked (`Completed`), or at Commit if the job already published. After a failed write it stays until the
    slot is reset.
  - While queued it serves an unchanged retry, and a regenerate after the frontier has moved on, from host memory
    (`FindRewind` whole-prompt path).
  - It is charged to the rewind arenas (`reassignment_snapshot_bytes / 4` = 1 GiB by default). Extra host memory
    while a job is pending: none beyond the staging copy the ordinary capture already held, except the token rows
    (4 B/token). The pinned arenas are held until publication, as before. On a failed write they are held until
    the slot is reset.
  - Without retention (no KV pool, the FN-B setting) the ordinary capture is unchanged. Copying every row would
    change what the writer reads.
- **Queued fallback (reviewer item 1), not restricted.** Restricting it to kept-under-pressure jobs
  (`host_snapshot || rewind || holds_slot`) would put the FN-B disk multi-ar retry back to a cold prefill: FN-B
  runs with `--kv-pool-bytes 0`, so there is no held prompt end, and the stable-boundary capture is an ordinary
  job. A queued capture that a newer job replaces only costs a later edit after that boundary its reuse, as an
  evicted checkpoint would; it never affects correctness. The comment states this. The optional `live_stable`
  clear was not done.
- **Held memory.** `ReleaseIdleRewinds` (which now also runs without a disk) releases held prompt ends idle for
  `reassignment_snapshot_idle` (60 s), logging `held_released`, not counted in the return value. The held room is
  `min(held_capture_bytes, HostSnapshotBudgetBytes() / 4)`; the default `held_capture_bytes` is 4 GiB.
- `PendingPublication` takes the request's stable boundary (scheduler passes `cache_prefix_tokens`), so it finds
  what Acquire would.
- `ContinuedTokens` counts no rows for a point that serves the whole prompt, like the live branch.
- After a rewind, a held prompt end that the prompt does not repeat is dropped.
- Renamed `Entry::held` to `Entry::prompt_end`. Comments fixed.
- **Test accessor:** `ComponentTextCache::HeldPromptEndBytes()`.
- **Pre-existing test bug:** `FailedWriteBackKeepsTheLiveFrontier` now destroys the cache before `remove_all`.
- **Files added this round:** `src/cli/serve/text_model_runner.{hpp,cpp}` and
  `src/cli/serve/text_generation_scheduler.cpp` (the `stable` argument).
- **New tests:**
  - `HeldPromptEndMemoryReturns`: arena bytes and retained chunks return to 0 after Invalidate, after an image
    prompt (other input identity, not served, slot reset) and after reassignment. A busy slot's point is never
    evicted; the other slot's new one is refused.
  - `QueuedPromptEndServesARegenerate`: disk, retained rows, writer gated. A regenerate after a 5-token answer
    restores 192/192 from host with the same token. After publication the point goes, the next regenerate is a
    disk hit, and retained chunks return to 0.
- **Results:** `component_text_cache_test` passes in full. `text_model_runner_test`, `inkling2.cache_tree`,
  `continuation_cache_test` and `cache_workloads_test` pass. `gufo` builds. Format is clean on all six files.
- **GPU pass:**
  - with the production pool, check for `event=held_captured` with `disk_queued_bytes>0` on prompt ends, and a
    regenerate showing `reuse=rewind ... point=held`;
  - in the FN-B pool-off disk run, check `reuse=live selected_tokens=2040`.

#### 8, re-review fixes

- The held prompt end's disk job now keeps the ordinary capture's queue rules. `PersistRewind(..., keep = false)`
  sets `durable->rewind = false`, so the job is not `KeepUnderPressure`/jump: it may be replaced under pressure,
  supersedes pending ancestors and starts in submission order. Rewind points keep `keep = true`.
  `event=rewind_persisted` logs `kept=`, and `QueuedPromptEndServesARegenerate` asserts `reason=prompt_end ... kept=false`.
- `DropRewind` comment: with a disk, a held prompt end whose write failed is dropped on reset or reassignment and is
  not written again, as the ordinary capture is not.
- Tests: `component_text_cache_test` passes in full (after formatting). `text_model_runner_test`,
  `inkling2.cache_tree`, `continuation_cache_test` and `cache_workloads_test` pass. `gufo` builds. Format is clean.
- **GPU pass, added:** in production-config runs (KV pool, disk), count `persistence_skipped reason=queue_refused`
  (and `pending_full`) against 4105c4b1.

#### 8, second re-review fix

- A held prompt end on the disk is now held only while its write is queued. `Completed` drops the matching
  `Entry::prompt_end` on any end of that job: published, failed or superseded under queue pressure. It is swapped
  out under the mutex and released outside it.
- `Commit` installs a disk point only while its job is still in `pending_durable`. Points held in memory only (no
  disk job) stay as before.
- Before this, a superseded or failed write left the point (~180 MB of rewind arenas) on the slot for the
  conversation's life.
- Comments updated (Entry, DropRewind).
- New test `EndedPromptEndWriteReturnsItsPoint`: every disk write fails. After the writer drains, retained chunks
  are 0 while the live frontier stays, and a regenerate prefills cold. The log shows `held_captured` and
  `persistence_incomplete`. Failure, supersede and publication take the same completion path.
- `component_text_cache_test` passes in full.

### 9b. EXL3 prefill: HC, routed rotations, z overlap

**Change A dropped (user, 2026-11-30): +1.7 % pp2048 but KL +3 % under K4V4.** FN-E removed it completely; Changes B and C stay (`plan/serving/FN-E-NOTES.md`).

Worktree `/home/m2on/projects/gufo-fnc-exl3` (uncommitted, on top of item 9's approved fold change), build `build/fnc-exl3/`. CPU only: nothing below was timed; every saving is an estimate from the FN-B rocprof DBs (`prof/exl3-ours` vs `prof/q4-ours`, pass 8, one GDN layer's dispatch sequence).

**Per-layer evidence (pp2048, exl3-ours, main stream).** Attention-side mixer: HcCombineVec4 0.72 + HC down (X3 `HalfPrefillGemmKernel<128,64,4,2,kF16>`, 32x3 blocks) 1.10 + SiluScale/Narrow 0.02 + HC up (same tile, 32x80, F32 gate) 0.55 + `HcMixEpilogueVec4<float,true>` (FromRes) 1.15 ms = 3.5 ms; UD-Q4: combine 0.97 + W8A8 down 0.42 + fused up/mix (`DenseF16GEMMKernel<256,128,1,4,2,8,true>`) 0.52 = 1.9 ms. FFN side: 1.76 + 1.47 + 0.02 + 0.55 + 1.05 = 4.85 vs 1.92 + 0.44 + 0.50 = 2.86 ms. Routed glue: CountBuckets 0.07-0.10, DescribeBuckets 0.01, FillBucketSlots 0.26-0.30, RotateGateUpTokens 1.22-1.41, RestoreActivateScaleBuckets 0.48 ms; UD-Q4's ExpertCounts+PadBounds+Scatter 0.025 ms. GDN: rotate 0.18 + z GEMM 1.76 + qkv 2.81 serial; GdnEpilogue 0.68 then `Exl3RotateRowsGrouped` 0.33 ms for the output projection.

**Change A: fused fp16-HC up projection and mix (bits change within FP32 reassociation; KL check needed).**
- Design. `HcMixF16ResGemm` (`kernels/rocm/dense_gemm.hip.cpp`, declared in `kernels.hpp` with `HcMixResidual`, `HcMixResInjectParts`): the GGUF route's HcMixF16Gemm tile (256 gate rows = 64 hidden x 4 streams, 128 tokens, row group 8) over the F16 up weights (`kHalfWeights`), with a new `kMixFromRes` epilogue. The gate never leaves the tile; the epilogue recomputes the F32 norm exactly as `HcMixEpilogueVec4FromRes` (deferred prior via `CombineAdd`, `HcNorm4`, one FMA per stream in order, x0.25, F16 RNE copy), and writes the inject partials of its 64 hidden lanes (one product + FMAs in stream/component order, fixed xor tree over the token's 16 lanes), 40 parts per logit instead of 3. `kHcMix` with raw F16 weights accumulates one K16 chain in K order (a second accumulator set would not fit: 256 VGPRs); `kTwoChains` keeps every existing instance unchanged. `CombineAdd`/`HcNorm4` moved from `hc.hip.cpp` to `kernels_internal.hpp` (one definition for both readers).
- Executor (`executor_hc.cpp` `HcMix`): `res_mix` when EXL3 prefill, the norm comes from the deferred residual (`norm_from_res`), F16 up 10240x320, hidden 2560: down unchanged, then SiluScale, `NarrowActivations(lo -> hc_gate as F16)`, then the fused kernel writes mixed (F32) and x_half; `inject_parts_ = 40`. The inject scratch and `RowScratch` stride now use `HcInjectPartsCapacity` (max of 10 and 40 parts). Every prefill chunk of such a mixer takes the route (MatrixRows is always true in prefill), so a row's bits do not depend on its chunk. Mixers without a deferred norm (first layer, PLE layers) keep the old route, by layer, not by rows.
- What changes numerically: the gate's FP32 sum order (X3 one chain with tokens as WMMA A vs DenseF16 one chain with weights as A; possibly bit-identical, unverified) and the inject logits' partition (3 -> 40 parts). Norm, mix and F16 copy keep the old expression. Expected: KL within noise; the quality pass decides.
- Expected: removes the F32 gate write + read (2 x 84 MB) and one launch per mixer; up+mix 1.65-1.7 ms -> ~0.75-0.85 ms (estimate: res 84 + prior 21 + outputs 31 MB at ~200 GB/s, against the GGUF fused 0.52 ms over 73 MB). About 0.85 ms per mixer, **~1.7 ms per layer, ~80 ms per pp2048 forward (~+5 %)**.
- Not done, open lead: the HC down GEMM itself (1.10/1.47 ms vs W8A8 0.43). W8A8 activations were rejected on quality (KNOWHOW "Remaining standalone HC prefill down": KL +4.1 %); the tile was already swept (prefill_tile_variants_bench: 128x64 fastest, 0.76 ms in the bench vs 1.1-1.47 in the model, where the combine's non-temporal x_half stores leave the 42 MB input in DRAM). Candidates for a measured screen: split-K by stream (4 x K 2560, fixed-order reduce fused with SiluScale + narrow; bits change), or plain stores for x_half in the fp16 route.

**Change B: chunked expert-bucket build (exact).**
- Design (`kernels/rocm/exl3_moe.{hpp,hip.cpp}`): `Exl3BuildExpertBuckets` takes an optional temp scratch; with it, a counting sort over 256-slot chunks: `CountBucketChunks` (LDS histogram per chunk), `ScanBucketChunks` (thread per expert, exclusive over chunks, total into offsets[e+1]), the existing `DescribeBuckets`, `FillBucketChunks` (place = expert offset + earlier chunks' rows + rank among the chunk's earlier slots). Same per-expert assignment order as `FillBucketSlots`, so offsets, slots, inverse and descriptors are byte-identical and nothing downstream changes. Atomics only count. `PrefillExperts` lends the gate/up FP16 slab (`scratch.input`, written only by the rotation that follows, stream order) as the 128 x 512 x 4 B scratch. Without temp (or > 1024 experts) the old kernels run.
- Expected: CountBuckets + FillBucketSlots 0.33-0.40 -> ~0.04 ms (O(assignments) instead of 512 x assignments reads; a few short kernels), **~0.3 ms per layer, ~15 ms per pp2048 forward (~1 %)**.

**Change C: GDN output projection input rotated by the GDN epilogue (exact).**
- Design: `Exl3InputSlabs::row_major` (prefill layout [row][k]); `RotateIntoSlabs` row-major branch with `RotateInputSegment`'s arithmetic (= `Exl3RotateRowsGrouped`'s). `LinearAttention` (`executor_gdn.cpp`), EXL3 prefill with an unfolded full ssm_out: passes the dense prefill slab (`Exl3DenseRotationSlab()`, factored out of `Exl3DensePrefillFused`) to `GatedDeltaNet`, whose epilogue already had the decode-side rotation; it records `exl3_prefill_rotated_` {x, rows, linear}. `Exl3DensePrefill` takes that marker (any call clears it); `Exl3DensePrefillFused` skips `LaunchExl3RotateRowsGrouped` when it covers the whole single-piece, single-projection call. New diagnostic `prefill_dense_prerotated` (rotation_groups still counts every group, so existing exact counts hold). The F32 gdn_out store is kept.
- Expected: removes the 0.33 ms rotation per GDN layer (adds a little to GdnEpilogue's 0.68 ms), **~0.3 ms per GDN layer, ~11 ms per forward (36 layers, ~0.7 %)**.

**Not changed, with evidence.**
- (b) routed rotation/restore fusion. `RotateGateUpTokens` writes 2 x 8 FP16 rows per token (168 MB at 2,048 tokens, ~140 GB/s: write-bound, already non-temporal, B6 P1). Fusing it into the X3 bucket GEMM's B loader needs a 128-wide Hadamard per token row across two K stages (StageK 4 = 64 K) recomputed for every output tile (5 per gate/up), VALU work that does not overlap WMMA on gfx1151 (KNOWHOW B7: routed a/c 1.27-1.39, decode already exposed); folding suh into the weights is impossible (suh precedes H). Fusing the restore into the up GEMM is the rejected paired gate/up kernel (KNOWHOW "Fused EXL3 gate/up", 12-17 % slower). Left; Change B takes the cheap exact part of the routed glue.
- (c) z overlap. KNOWHOW "Flash-Next stream scheduling screens (2026-11-01)" measured it on EXL3 at 2,048 rows: late Z +0.54 % (7.89 -> 7.85 ms), simultaneous Z -0.51 %; final stream selection kept only shared/routed. EXL3's z GEMM is 1.76 ms (UD-Q4's 3.48 ms, which is why overlap pays there; UD-Q4's GdnRowSplit also runs 3.1 ms beside it vs EXL3's 2.1 ms alone). Not re-measured.
- (d) qkv/z input rotation from the HC mix (0.18 ms): the fused mix tile holds 64 hidden lanes, not a 128 segment, so it cannot rotate there. Attention-layer q/k/v/out rotations (12 layers) left.

**Total estimate:** ~2.3 ms per GDN layer (~105-110 ms per pp2048 forward of ~1,460 ms): pp2048 ~1,404 -> ~1,510 tok/s on the profiled binary (+7-8 %). Still short of ~1,775: the remaining gap is the HC down GEMM (~1.7 ms/layer), RotateGateUpTokens + restore (~1.8 ms/layer) and GDN out/attention rotations.

**Tests (CPU).** Build of `gufo`, `qwen38_flash_next_hc_mix_ops_test`, `qwen38_flash_next_exl3_moe_kernel_test`, `qwen38_flash_next_exl3_ops_test`, `qwen38_flash_next_exl3_prefill_glue_bench`: OK (pinned ROCm 10.1, GCC 16 host). clang-format (pinned 21.1.8) on every changed file: applied, whitespace only. CPU ctest `-L cpu -R "qwen38_flash_next|quant_exl3"`: all 20 pass (18 + `quant_exl3_coverage_test` and `activation_collection`, built separately). No CPU unit test covers these GPU kernels.

**Added for the GPU pass (built, not run).**
- `qwen38_flash_next.hc_mix_ops` `CheckResidualMix(7, 300)`: fused vs PlainPrefillGemm + HcMixEpilogueVec4FromRes (prior, inject): mixed within 1e-5 relative, inject logits within 1e-4, prints the bit-identical count; chunk splits 1/33/128/129 byte-identical.
- `qwen38_flash_next.exl3_moe_kernel` `ChunkedBuckets` (512 experts, 1/255/256/257/16384/32768 assignments, skewed): every output byte-equal to the per-expert route.
- `exl3_prefill_ops` GDN fixture: `prefill_dense_prerotated` == chunks (the existing residual/state bit and count checks stay).
- `qwen38_flash_next_exl3_prefill_glue_bench` (EXCLUDE_FROM_ALL, ~1 min, no model): old vs new µs for hc_mix and buckets at 512/2048/4096 rows, with the equality checks.

**What the GPU pass must check.**
1. The glue bench first; then `hc_mix_ops`, `exl3_moe_kernel`, `exl3_ops` (prefill cases), and ISA/spills of the new `DenseF16GEMMKernel<...,true(kMixFromRes)>` (`tools/prof/isa_mix.py`).
2. Quality on c03 (`--hc-mode fp16`): KL256/top-1/NLL vs the BF16 teacher (last 0.041742 / 90.83 % / 2.16205) and `mtp_audit`; only Change A changes bits. Changes B and C must leave c03 prefill logits byte-identical (run them first alone if A's KL is ambiguous).
3. Speed: c03 pp2048/pp16k fp16 KV and production settings; a rocprof of one forward to confirm the per-layer savings above.

**9b review round 1 (applied).** Reviewer: no blockers.
- Change C exactness test: `ExecutorTestAccess::SetProducerRotation` (member `exl3_producer_rotation_`, always on in production) lets the GDN fixture run the whole prompt with the separate grouped rotation and compare residual rows and logits byte for byte against the epilogue's rotation; `prefill_dense_prerotated` is expected 0 with it off.
- New diagnostic `prefill_hc_res_mix_rows` (rows through HcMixF16ResGemm). No fixture reaches the route (fixtures are 640 wide), so the GPU pass must see it nonzero on c03 with `--hc-mode fp16` (and the route's KL check is what qualifies Change A).
- `LinearAttention` clears `exl3_prefill_rotated_` after the ssm_out call.
- `InjectParts::Sum` beyond 16 parts (the fused mix's 40) now adds in the same pinned order from zero (`Materialize`).
- Tests: `CheckResidualMix` also without a prior update (300 rows), without inject (129), and with neither (1 row); the stray Q8_0 doc comment is back above `MakeQ8_0`. `ChunkedBuckets` adds unrouted slots (-1 and == experts, 4097 / 777 assignments) and a 300-expert bank (16- and 32-row tiles).

### 5b. Decode fusions

**Scope.** The #1459 (`524c5bd0`) / #894 (`eb1d52e6`) decode pieces, ported one hunk at a time into the
gguf worktree on top of 5a. Done in this session: steps 1, 2, 3 (GDN part) and 6. Not done: the indexer
fusion, #894's fused HC mixer (+ `moe_out`, next-projection warming, four-iteration one-row down tiles) and
the chained/deferred GDN state (step 5) — see "Open" below. Every ported piece is on by default, GGUF only;
EXL3 never takes the new routes (its router goes through `Exl3Projection`/`RouterTopKTiles`, its GDN
through the stable convolution and slab rotation), so EXL3 is unchanged.

- **1. `mul_mat_vec_q8_ahead` for one-row dense GEMVs** (`mmq/mmvq.hip.cpp` `launch_q8`). Ours already had the
  kernel (the draft block's `<20>` route, same body as upstream). Added upstream's two dispatch branches: one
  token, `k % (32*8*5) == 0` -> `<5>` (K 2560: the one-row Q8_0 projections of the hidden state and the output head),
  `k % (32*8*4) == 0` -> `<4>` (K 6144: `ssm_out`, `attn_out`). The lane's blocks, products and FMA order
  are `mul_mat_vec_q8<1, false>`'s (the K bound is a whole number of `steps * 8` blocks), so outputs keep
  their bits. Upstream: AR +0.3 %, output head 2.98 -> 2.90 ms/token.
- **2. `RouterFusedKernel`** (`moe_glue.hip.cpp` kernel + `RouterFused`/`RouterFusedStateBytes`, `kernels.hpp`,
  `executor_moe.cpp` Moe, `executor.cpp`/`.hpp` `router_fused_state_`). One launch: `SmallGemmRow` whole-pass
  rows (8 waves per block) of the router (`num_experts + 1` rows incl. the shared gate), then one
  `RouterTopKBody` block per token waiting on a counter (`FusedDone`/`FusedWait`, producers at lower block
  indices), the last top-k block zeroing the counters. Taken for a GGUF decode/verify/batch pass (`!MatrixRows`,
  1-8 rows) with an F32/F16/BF16 router, 16-byte aligned operands and `K % 512 == 0`, i.e. exactly where Dense
  launched the `kWhole` SmallGemm; otherwise Dense + RouterTopK as before. Same arithmetic per wave/block
  (our NaN-row fallback in the top-k body included). Refactors for it: `SmallGemmKernel`'s body is now
  `SmallGemmRow` in `kernels_internal.hpp` (all template knobs kept, the kernel calls it); `RouterTopKBody`
  takes the token index; `FusedDone`/`FusedWait`/`FusedClear` in `kernels_internal.hpp`. Upstream: router +
  alpha/beta-in-GDN together AR +0.2 %, MTP +0.3 % (802 -> 718 launches/token).
- **3. `GdnDecodeFusedKernel`** (`recurrent.hip.cpp` kernel + `GatedDeltaNet` route, `GdnAlphaBeta`,
  `GdnFusedStateBytes` in `kernels.hpp`; `executor_gdn.cpp` LinearAttention; `executor.cpp`/`.hpp`
  `gdn_fused_state_`; `SsmConv4Value` moved from `dense_gemm.hip.cpp` to `kernels_internal.hpp`). One launch per
  GDN layer for a decode pass of 1-8 rows: [alpha/beta SmallGemmRow rows] -> SsmConv4 (one token tile, history
  and conv rollback rows in place) -> GdnPrep (`GdnPrepRow`) -> recurrence (two of GdnKernel's 128-thread
  blocks per 256-thread block, the same lane mapping and pinned update; deferred speculative records via
  `GdnRecord`, live state untouched for n > 1 as before) -> epilogue (GdnEpilogueKernel<false>'s F32 row
  expression, optional Q8_1 rows), each range waiting on the previous range's counter. Adapted to ours: FP32
  and FP16 state (`StateT` template, FP16 rounding/saturation as `GdnStoreState4`), our deferred-record layout
  (no first-row snapshot, unlike upstream at that point), our Q8_1 epilogue rows. The convolution uses
  `SsmConv4Value` (the separate kernel's documented order), not the unpinned expression. Recurrence publishes
  its raw rows before storing the state, and the state stores are non-temporal (upstream's "NT stores" item,
  AR +0.4 %; bits unchanged). Route conditions: fused state given, `saved_history` (n <= 8, kernel 4, not
  convolved), not `stable_conv` (EXL3), d 128, `channels % 256 == 0`, no `out_q8`/`out_half`/slabs/checkpoint,
  not the prefill route. The alpha/beta projection moves into the launch when LinearAttention would have run
  it as SmallGemm (GGUF, F32/F16/BF16, `!MatrixRows`, not side-branched); inside GatedDeltaNet it falls back
  to SmallGemm when the fused route or the whole-pass shape does not apply, so the values are the same either
  way. Launches per GDN layer: 5 -> 1 (36 layers: about 144 fewer per token). Upstream: fused GDN +0.6 % AR
  (about 1.9 us per removed launch), NT stores +0.4 % AR. Not ported: `IndexerDecodeFusedKernel` (sparse passes
  past 2,048 tokens only, upstream +0.3 % at d4096/d32768) — next.
- **6. `NgramTable::KeepWarm`** (`ngram.cpp/.hpp`). Applies: our PLE n-gram table reads rows with direct I/O
  from the SSD (GGUF and native EXL3 tables; EXL3 parts are on the first part's device). Ported as upstream:
  a warmer thread, started only with direct I/O, reads one page at `base_offset_` every 10 ms while
  decode-sized gathers (< 1024 jobs) arrived in the last 250 ms, skipping while a gather is in flight; joined
  in the destructor. Upstream (WD SN7100 behind dm-crypt): 1.03 -> 0.22 ms per first-pass gather, the
  GPU no longer idles on PLE layers; combined with the fused GDN AR +1.4 % at d0. Rows already in the 128 MiB
  row cache are unaffected.

**Tests (GPU, added; not run — CPU-only iteration).**
- `gdn_ops_test`: `CheckFusedDecode` for n = 1..8 x {FP32, FP16 state} x {plain, speculative (records + conv
  rollback rows)} x {F32 rows, + Q8_1 rows} x {alpha/beta given, projected by the launch (F16, K 2560)}:
  `GatedDeltaNet` with the fused state against the separate launches (`fused_state = nullptr`, SmallGemm
  fallback), byte for byte on outputs, Q8_1 rows, conv history, state, alpha/beta, records and conv rows;
  three passes each; the counters must be zero after.
- `moe_ids_ops_test`: `CheckRouterFused` for 1..8 tokens x {F32, F16, BF16} (513 x 2560 router, 512 experts,
  top-10): `RouterFused` against `SmallGemm` + `RouterTopK`, byte for byte on logits, weights and IDs, three
  launches, counters zero after.

**Built / checked (CPU).** fnc-gguf: `gufo`, `qwen38_flash_next_gdn_ops_test`, `qwen38_flash_next_moe_ids_ops_test`
(no new warnings; the `RowElement`/`RowBytes` -Wswitch warnings in `kernels_internal.hpp` predate 5b). CPU-labelled
`qwen38_flash_next.*`: 15 pass, `activation_collection`/`hc_mode` Not Run (binaries not built, as before).
clang-format 21.1.8 clean on every file 5b touched (`mmq/` is excluded from the check).

**Expected gain** (upstream ROCm 10.1 per-change numbers, not additive in general): q8 read-ahead +0.3 %, router
+0.2 %, fused GDN +0.6 %, NT state stores +0.4 %, KeepWarm up to +0.8 % (SSD-dependent, first-pass rows):
about 1.5-2 % AR of the remaining ~3.5 % gap after 5a. MTP: about +0.5-1 %.

**GPU checks for the combined pass.**
1. `qwen38_flash_next_gdn_ops_test` (incl. the new fused section) and `qwen38_flash_next_moe_ids_ops_test`. If
   the fused GDN differs only in the convolution (SsmConv4Value vs the unpinned SsmConv4Kernel expression),
   switch SsmConv4Kernel<…, stable=false> to SsmConv4Value too (upstream did) rather than unpinning the fused one.
2. Greedy hashes AR = MTP on UD-Q4 (d0/d4K/d32K), MTP spec/session/snapshot tests (records/rollback exact), C2/C4
   batch decode (router fused via Moe <= 8 rows), K4V4 + 30 GB pool production config.
3. `gufo bench` UD-Q4 AR/MTP A/B against the 5a build; rocprofv3 decode trace: `RouterFusedKernel`,
   `GdnDecodeFusedKernel<…>` and `mul_mat_vec_q8_ahead<5>/<4>` present, `RouterTopKKernel`/`SsmConv4Kernel`/
   `GdnPrepKernel`/`GdnKernel`/`GdnEpilogueKernel` absent from GGUF decode. Instruction-cache note (upstream):
   the fused kernels are ~22 KB; placement shifts of 0.1-0.45 % AR are possible.
4. KeepWarm: first-pass decode with rows from the SSD (fresh process), PLE gather wait (A/B).

**Open (not done in this session, in value order).**
- #894 `HcMixQ8FusedKernel` for GGUF decode (combine + Q8_0 down + SiLU/Q8_1 + Q8_0 up + mix epilogue: 5 launches
  -> 1 per mixer, 96 mixers/token), then `HcFusedMix::moe_out` (MoE epilogue folded in, +0.5 %), next-projection
  warming (+0.6 %) and the four-iteration one-row down tiles (+0.4 %). KNOWHOW's U4-5 rejection was for EXL3
  (slab rotation the fused kernel lacks); GGUF has no rotation, and the U4-5 bench showed the fused mixer 4.6 us
  faster at one row. Port from b53be212's version (the bench copy `tools/qwen38_flash_next/bench/experiments/
  hc_mix_fused_bench.hip` is the November-1 kernel), keeping our combine/epilogue arithmetic. Largest remaining item.
- `IndexerDecodeFusedKernel` (6 -> 1 launches per sparse attention layer past 2,048 tokens).
- Step 5, chained/deferred GDN state (`GdnChainWords`/`ApplyGdnChains`, `GdnPending`/`MaterializeGdn`): builds on
  the fused GDN kernel above (its recurrence blocks replay the ring/rollback rows). Needs every state reader in our
  tree (snapshots, prompt checkpoints, continuation captures, batch/wide passes, `CommitGdnStates`/5a's batched
  commit, KVarN-independent) to materialize first; upstream +1.4 % AR / +1.6 % MTP (chain) and +0.85 % MTP
  (pending). Not started; design review needed before code.

## hc-mode of every c03 number

- FN-B EXL3 c03 figures (pp2048 1296, tg 29.1, MTP 41.6 / 139.7, prof `exl3-ours`) all used the default
  `--hc-mode fp16` (no option passed), fp16 KV, `--sessions 1`. Production also runs the default fp16.
- Item 9 / 9b estimates refer to `--hc-mode fp16`.
- Combined pass: every c03 run passes `--hc-mode` explicitly. Added arm (user-approved 2026-11-30):
  production config, fp16 against `q8-calibrated`, A B A B (served C1 short prompts, 116,803-token
  prompt, C4), with fixed-corpus KL/NLL, pi_agent 8/8 and the loop gate. Production stays unchanged.
- `rq_logits_probe` takes `--hc-mode fp16|q8|q8-calibrated` (default fp16, loaded as the engine does; q8-calibrated only on a native EXL3 pack) and records `hc_mode` in its metadata, so the pass can compare fp16 and q8-calibrated KL on c03.

#### 5b, after review (reviewer: no blockers; items applied)

- `GatedDeltaNet(..., bool* fused_route)` reports whether the fused launch ran; `CheckFusedDecode` throws unless
  the fused run took it and the separate run did not.
- `projection_ops_test` `CheckQ8AheadRoutes`: one token, K 2560/5120/6144 x rows {1, 63, 2560} through
  `qfn_mmq_q8_0_dense_vec_preq` (the `<5>`/`<4>`/`<20>` read-ahead routes), byte-equal to the plain
  `mul_mat_vec_q8<1, false>` via a new test reference entry `qfn_mmq_q8_0_vec1_plain_preq`
  (`mul_mat_vec_q8_plain_dispatch`, `mmq/mmvq.*`, `mmq/qfn_mmq.*`).
- The fused alpha/beta projection additionally requires `projection.out == alpha_beta` (asserted).
- RouterFused and the fused GDN are taken only when `stream_ != side_stream_` (one counter block per executor).
- `Executor::ResetFusedCounters()` (`hipMemsetAsync` of both counter blocks on stream_, skipped while capturing)
  runs when a Run body or capture fails (`executor_forward.cpp`).
- The n-gram warmer arms only for gathers with actual reads (`!jobs_.empty()` after cache hits).
- Both fused kernels' comments state the in-order block dispatch assumption.
- Rebuilt `gufo`, `gdn_ops_test`, `projection_ops_test`, `moe_ids_ops_test`; CPU tests and clang-format as above.

### 5c. Fused HC mixer (GGUF decode)

**Port.** Upstream #894 (`eb1d52e6`) `HcMixQ8FusedKernel` / `LaunchHcMixQ8Fused` / `HcMixQ8Fused`, taken from
b53be212's version with #1459's (`524c5bd0`) additions: `HcFusedMix::moe_out` (the decode MoE epilogue folded
into the next layer's attention mixer), `HcFusedMix::next` (idle blocks warm the first 1 MiB of the next
projection after the down tiles), and the four-iteration one-row down tiles (`kPrefetch = kTokens == 1 ? 4 : 2`).
One launch per GGUF decode mixer (1-8 rows) instead of 5 (combine, down, SiLU/Q8_1, up, mix), plus the
MoE epilogue launch of 47 of 48 layers: about 430 launches fewer per token step. Default on, no switch.

- **Kernel** (`kernels/rocm/hc.hip.cpp`, `kernels.hpp` `HcFusedMix`/`HcMixQ8FusedStateBytes`/`HcMixQ8Fused`).
  Work-list phases on one zeroed counter block (`FusedTake` local; 5b's `FusedDone`/`FusedWait`/`FusedClear`
  reused), last exiting block zeroes the counters, so graph replays reuse it; no co-residency needed. Grid
  40 down tiles + 80 mix units of 256 threads.
- **Arithmetic: ours where it differs.** Combine = our `HcCombineKernel` held-row route (our `InjectParts`);
  down = our `qfn_q8_hc_down_kernel` rounding at every width (`fma(dx, dw*dot, sum)`; upstream's 1-token
  branch is the same fma with commuted factors, but ours is spelled as our kernel); SiLU/Q8_1 = our
  `SiluScaleQ8Kernel` + `QuantizeQ8_1Lane`; up = `mul_mat_vec_q8<n>` lane mapping, `warp_reduce_sum` (1 row)
  and `scatter_reduce_sum` (2-8 rows) orders; epilogue = our `HcMixEpilogueKernel<4>` with Q8_1 rows of
  `mixed`; MoE = our `MoeEpilogueKernel` k <= 16 route. Expected byte-identical (the U4-5 bench copy
  measured identical bytes at 1/2/4/8 rows against this tree's kernels).
- **Executor** (`runtime/executor_hc.cpp`, `executor.hpp`, `executor_forward.cpp`, `executor_mtp.cpp`,
  `executor_moe.cpp` one branch, `executor_batch.cpp` `UseScratch`, `executor.cpp` alloc/`ResetFusedCounters`/
  `WeightBytes` no longer file-local, `executor_internal.hpp` `kMixNextBytes`/`kFusedMoeEpilogueSlots`).
  - `Combine(..., next)`: with `FusedMixer(*next, n)` (GGUF, not on `side_stream_`, 1-8 decode rows, 4 x 2560
    streams, rank 320, Q8_0 down 320 x 10240 and up 10240 x 320, unpadded Q8), gamma, no abliteration at the
    site, no EXL3/wide pending state, the combine is stashed in `pending_combine_` (at the point where
    `HcCombineQ8_1` would run; `xn_q8_ready_` set as before). `HcMix` of that same mixer/res/rows, normed,
    runs `FusedHcMix`; any other HcMix, Combine, `UseScratch` or the end of the layer loop launches the stashed
    combine first (`FlushPendingCombine`), so a miss costs nothing but the fusion.
  - MoE epilogue: the forward sets `moe_defer_ok_` around the decode Moe only when the end-of-layer combine
    will get the next mixer; Moe then sets `moe_vec_pending_` instead of launching `MoeEpilogue` (after
    `JoinSide`, so 5a's side-stream shared expert is complete). Combine folds it into the stash or launches it
    first (`PendingMoeEpilogue`).
  - Callers passing `next`: forward FFN combine (`&l.hc_ffn`), forward end-of-layer combine (next layer's
    `hc_attn`, only if `il + 1 < end_layer`, the next layer is not PLE, no activation observer, no detectors,
    no residual projection), MTP draft FFN combine (no trace). Score passes, multi-session batch decode
    (`CombineBatch`/`HcMixBatch`, batch row arithmetic) and EXL3 are unchanged.
  - `mix_next_` (warm target): GDN `ssm_in` else `ssm_qkv`; attention `attn_qkv` else `attn_q`; FFN `router`.
  - State: `hc_fused_state_` (zeroed, ~20 KB), cleared again by `ResetFusedCounters`; `pending_combine_` and
    `moe_vec_pending_` are in `DispatchState` (Run's re-record restore, calibration) and reset at the start of
    `ForwardImpl`'s layer pass and `MtpBody`.
- **EXL3 stays on its path**: its decode epilogue rotates `mixed` into the next projections' input slabs
  (`Exl3InputSlabs`), which this kernel lacks (KNOWHOW U4-5 rejection); `FusedMixer` requires no EXL3.

**Test** (`tests/models/qwen38_flash_next/hc_mix_ops_test.cpp` `CheckFusedDecodeMixer`, GPU, not run):
HcMixQ8Fused against HcCombineQ8_1 + `qfn_mmq_q8_0_dense_vec_preq` down + SiluScaleQ8_1 + up +
HcMixEpilogue(mixed Q8_1) (+ MoeEpilogue), byte for byte on res, xn, xn Q8_1, lo, lo Q8_1 (written blocks),
mixed, mixed Q8_1, inject partials and the MoE block_out; 3 eager launches, an in-place inject launch and 3
graph replays from poisoned outputs; one state shared by all 40 cases (n 1..8, with/without inject, MoE and
warming, input scales 1e-4/1/1e4), counters checked zero after every launch; warmed buffer unchanged;
bad shapes rejected.

**Built / checked (CPU).** fnc-gguf: `gufo`, `qwen38_flash_next_hc_mix_ops_test` (no new warnings). CPU-labelled
`qwen38_flash_next.*`: 15 pass, `activation_collection`/`hc_mode` Not Run (binaries not built, as before).
clang-format 21.1.8: `check-format.py` PASS over the worktree.

**Expected gain** (upstream ROCm 10.1): #894 about +1.5-2 % AR (U4-5 bench: 4.65 us per mixer at 1 row against a
4-launch sequence; GGUF had 5), `moe_out` +0.5 %, warming +0.6 %, down tiles +0.4 %: roughly +3 % AR,
somewhat less on MTP verify (8 rows: the U4-5 bench gave only +1.3 us per mixer there; GGUF has one launch
more to save and no slab rotation to add back).

**GPU checks for the combined pass.**
1. `qwen38_flash_next_hc_mix_ops_test` (new section first). If a case differs only in the up or inject sums,
   check the compiler's contraction of `vec_dot_q8_0_q8_1_impl` against the fused spelling before loosening.
2. Greedy hashes AR = MTP on UD-Q4 (d0/d4K/d32K) unchanged against the 5b build; MTP spec/session/snapshot
   tests; C2/C4 batch decode; K4V4 + 30 GB pool production config; functional `cache`/`long-context`.
3. rocprofv3 decode trace: `HcMixQ8FusedKernel<n>` 96 per token, no `HcCombineKernel`, `qfn_q8_hc_down_kernel`,
   `SiluScaleQ8Kernel`, up `mul_mat_vec_q8` (K 320) or `MoeEpilogueExact4Kernel` in GGUF decode (one
   `MoeEpilogue` per token, last layer). `gufo bench` UD-Q4 AR/MTP A/B against the 5b build; if 8-row verify
   loses, restrict `FusedMixer` to fewer rows (measure, do not guess).
4. Dynamic abliteration / activation collection runs still take the separate kernels (no fusion there).

#### 5c, review fixes (reviewer: one blocker, kernel sound)

- **Blocker, stale pending state.** A cancelled pass could return between an end-of-layer Combine and its
  mixer, leaving `pending_combine_`/`moe_vec_pending_`; `UseScratch` in a later batch or score body would have
  flushed it onto fresh data. Now `DropPendingDispatch()` (clears `pending_combine_`, `moe_vec_pending_`,
  `moe_defer_ok_`; never runs them) is called by the Run wrapper before the pass and in its Join destructor
  (exceptions too), at entry of the three batch bodies (`MtpForwardBatch`, `MtpHeads`, `ForwardBatchImpl`),
  in the score body next to `exl3_res_pending_ = {}`, at the forward/MTP pass starts, and by `UseScratch`
  (which now drops instead of flushing: no pass switches scratch between a combine and its mixer). No
  executor-level cancel test: the ops test has no model/session; the GPU pass should cover it with the
  existing cancellation tests (session_test) followed by a batch pass.
- **Rejected fused launch falls back**: `FusedHcMix(..., bool* handled)`; on rejection nothing was launched,
  the pending combine is restored and flushed (MoE epilogue + `HcCombineQ8_1`) and HcMix continues on the
  separate kernels.
- One slot limit: `kHcMixFusedMoeSlots` (kernels.hpp) backs both the kernel's `kFusedMoeSlots` and the
  executor's `kFusedMoeEpilogueSlots`.
- `moe_defer_ok_` is cleared by a scope guard around the forward's Moe.
- Test: added `inject_parts = 1` cases (n 1/2/5/8, with/without inject/MoE/warming); the reference comment
  records that it is the executor's route (`Dense` -> `qfn_mmq_q8_0_dense_vec_preq` ->
  `qfn_q8_hc_down_kernel<n>` for 320 x 10240, `mul_mat_vec_q8<n>` for 10240 x 320).
- GPU test for the blocker path: `session_test` `CheckCancelledFusedMixer` (runs in the default mode, after
  `CheckFailureRecovery`): A's Evaluate cancelled at checks 3..10, each followed immediately by EvaluateBatch{B,C},
  DecodeBatch{B,C} (MTP when the model has it) and a ScoreBatch on C, exact against uncancelled baselines; A's resync
  equals an uncancelled Sync. Built (CPU), not run.

## User decisions, 2026-11-30
- 9b Change A (fp16 HC up+mix fused) and item 9 (EXL3 fold, `--exl3-folded-bytes`) are dropped: +1.7 % pp2048 against KL +3 % under K4V4. Removed by FN-E.
- Production Flash-Next switches to `--hc-mode q8-calibrated` at the next install. W4: served decode +8 to +21 % and long prompt +3 %; KL difference within CI on fp16 and K4V4; token-level NLL +0.004 nats under K4V4 (block/window CI include 0); pi_agent 8/8. User: "좋아 추천대로".
