# FN-D notes

Brief: `plan/serving/FN-D-BRIEF.md`. All code edits are in `/home/m2on/projects/gufo-fnc-all`. They are unstaged and sit on top of the staged FN-C merge; FN-E's removal of Change A and the EXL3 fold is unstaged there too. Nothing is committed. Build: `build/fnc-all`; final gufo sha 09129844 (built 2026-12-01 ~00:05). GPU evidence: `build/b1/pass-fnd/` (`windowE.log`, `window.log`, `out/`, `func/`, `logs/`).

## Items

### 1. Cold prefill split depends on disk contents (product bug, fixed)
- **Cause.** A `cache_prompt=false` lease (reuse=false) still asked `CaptureRefused`, and that answer used `WithinDiskStep` against stored and queued checkpoints. Run 1 split the prefill at the stable boundary (672 + 5). Run 2 found 672 already stored and ran one 677-row pass. KVarN and the pool have no in-pass checkpoint, so the bits differed.
- **Fix.** Prefill passes of a non-reusing request no longer depend on the cache: it plans them as on an empty disk.
  - `component_text_cache.cpp`: `Lease::Impl::reuse`; `CaptureRefused` returns false for `!reuse` before the disk-step lookup. `CaptureDurable` still applies the disk step, so a redundant capture is dropped (`capture_refused min_step/covered`) and the disk contents do not change.
  - `text_model_runner.cpp`, legacy `ContinuationCache` grid checkpoints (DeepSeek): `HasSnapshotFor` is ignored for reuse=false.
  - `text_generation_scheduler.cpp`: a `cache_prompt=false` resident is never a shared-prefix leader.
- **Why not skip capture-driven splits.** The split shape equals a warm restore at the stable boundary plus the tail. It also keeps the stable checkpoint that the next turn needs when a client drops reasoning.
- **Normal requests.** Unchanged (reuse=true path byte-for-byte). No extra prefill tokens: the only cost is the pass split itself, which run 1 already paid.
- **Other models.** 27B (QwenTextRunner) and Inkling use the component cache, so the fix covers them. 27B has no in-pass checkpoint and always splits. Inkling checkpoints in-pass and its chunkings are bit-identical (KNOWHOW), so it was never affected.
- **Unit test.** `ColdNonReusingPassIgnoresDisk` (fails before the fix: `CaptureRefused(100/150)` true on the second lease).

### 2.1 mtp_audit "prefill segmentation" on c03 (product bug, fixed)
- **Cause.** c03 stores MTP q_proj at 6 bits and k/v at 8 bits (`quantization_config.json`). `Exl3FastGroupSupported` requires equal rate and codebook. So the full MTP route's `Exl3Group({q,k,v})` falls back to a separate `Dense` per weight, while the cache-only route's `Exl3Group({k,v}, basis)` took the grouped fast kernel. That kernel splits K differently, so the predictor K/V bits differ.
- **Why it appeared now.** The audit used to fail earlier, on the attention-state oracle (0.0071). That gap no longer trips, so this check runs and is exposed.
- **Fix.** `Executor::Exl3FastGroup()` mirrors Exl3Group's fast check. `MtpKvProjection` calls `Dense(k)` and `Dense(v)` when the full group is not fast.
- **Test.** Fixture case `MtpExecutorCatchUp(…, q_bits=6)` in `--mtp-kv-executor`, plus a K/V/indexer diagnostic in `mtp_audit.cpp`. The negative control (revbin, fix reverted) runs in the window.
- **UD-Q4 audit.** It stopped at "MTP image oracle requires the vision sidecar": `mmproj-BF16.gguf` was added at 16:51 and the result is rerun in the window.

### 2.2 serve_cli_test (test bug, fixed)
The help and the error correctly list kvarn-k6v6 (added 2026-11-29). The test was updated. Passes.

### 2.3 kernel_resources_test (stale table plus real spills)
- **Table.** Re-based for clang 24. Added: the Q4_K draft-head quantizer, the packed-QKV attention epilogue (base mangling, renamed by FN-E), Q2_K MMQ 348, the DFlash selector, EmbeddingGemma2, BF16 batch-24. Removed four stale rocPRIM names.
- **Not allowed (hot, real spills; FN-E static audit in `FN-E-NOTES.md`):**
  - KvarnDecodePartials rows 7/8 (spills only in the FP16 sink/tail and write-out).
  - SmallBatch Q4_K B6/B7 (outside loops).
  - HalfPrefill mixed Q4_K/IQ4_XS gate-up.
  - WmmaCausalAttention<32,16,false>.
- kMixFromRes left with Change A. The test now fails only on these 9.

### 2.4 cache_disk_faults_test (environment bug, fixed)
- **Cause.** The Nix-built gate library was preloaded into the container's system-glibc Python: `GLIBC_ABI_DT_X86_64_PLT`.
- **Fix.** The gate is now preloaded into `cache_disk_faults_writer`, a C++ child built with the gufo toolchain. Passes.

### 2.5 exl3_quant_tools_test (test/tool bug, done)
The `hc/` capture tools anchored to the frozen B10 9eb3cbdb. They were retargeted to 4105c4b1, with the probe pinned to `HcMode::kQ8`. The main session applied the FN-D patch as **b27bf34c**; 23 tests are OK. Not applied in fnc-all.

### 2.6 Functional tool-choice-cache and cache-edits (product, fixed)
- **tool-choice-cache.** An unchanged retry (350 = 350 tokens) restored an older disk boundary (264/280) and prefilled 86/70 while its own complete prompt was still queued. Fix: `PendingPublication` treats an exact retry (whole prompt, no usable live frontier, gap ≤ 4096) as a short replay and waits for its prompt end (bounded). Test: `ExactRetryWaitsForItsPromptEnd`. This also fixes FN-C's multi-ar disk C2 regression.
- **cache-edits.** A `cache_prompt=false` first request wrote no system-prompt checkpoint, so a last-message edit had no compatible boundary.
  - Fix: `ShareCheckpoint(system_prefix_tokens)` also runs for non-reusing requests that persist.
  - The test also accepts the component cache's miss name `no_compatible_boundary`.

### Also
- Stale "no RAM checkpoint" comments updated after FN-C item 8: `text_model_runner.{hpp,cpp}`, `component_text_cache.{hpp,cpp}`, `tests/functional/README.md`, `cache_startup.py`.

## Reviews
Every item was reviewed by a separate Claude reviewer, and the fixes were re-reviewed. The blockers found and fixed:
- `kWarm` wait (`exact_retry` excludes a usable live frontier).
- The hc fp16 mixer mode (probe pinned to kQ8).

## Results

### Window E (2026-11-30 22:06–22:24): matched-text control, noa vs ours, A B A B
noa and ours produce identical text and counters, and noa is about 1 % faster, so c03's −5 % MTP d0 came from Change A changing the greedy text.

**x3 (model-bench, c03, d0)**

| | single-ar sha | single-ar tg | single-mtp sha | single-mtp drafts | single-mtp tg |
|---|---|---|---|---|---|
| noa | e24514881b62 | 29.34 / 29.41 | e24514881b62 | 119/65 | 41.49 / 41.73 |
| ours | e24514881b62 | 29.16 / 29.16 | e24514881b62 | 119/65 | 41.49 / 41.57 |

**gxm (gufo bench MTP, 2048/128)**

Both arms have the same text and counters:
- d0: sha 75a056e3, 39 cycles, 112/88.
- d32768: sha d856f78e, 10 cycles, 118/118.

| | tg d0 | ms/cycle d0 | tg @32K | ms/cycle @32K | pp2048 d0 | pp2048 @32K |
|---|---|---|---|---|---|---|
| noa | 59.26 / 59.55 | 55.4 / 55.1 | 111.7 / 110.8 | 114.6 / 115.5 | 1371 / 1365 | 1288 / 1282 |
| ours | 58.70 / 58.29 | 55.9 / 56.3 | 110.4 / 110.4 | 116.0 / 115.9 | 1335 / 1333 | 1242 / 1233 |

### Main window, 22:38–23:07 (gufo b4f94d33)

**A. MTP fix**
- exl3_ops `--mtp-kv-executor` passes. The reverted control fails the q_bits=6 case.
- mtp_audit c03 PASS. The reverted control fails with K 50/16896 and V 33/16896 values differing.
- mtp_audit UD-Q4 PASS.

**B. c03 K4V4 + pool, `cache` suite run 3×.** All pass.

**D. session_test.** Passes on UD-Q4 and c03 (`serving_eos scalar_and_batch_exact=1 checkpoint_replay=1`).

### Follow-up fixes (all reviewed and re-reviewed)
1. **Exact-retry wait.**
   - The deadline is capped at 2 s and is not shrunk when a shorter boundary publishes first (`detail::UpdatedWaitLimit`).
   - The awaited prompt-end write does not yield to busy slots: `Impl::hurry`, checked under the mutex, at most 2 s, armed once.
2. **cache-edits.** A cache_prompt=false request computes its system prefix (`prepare_system_prefix`) and shares it when it persists to a disk.
3. **Cold misses (cached 0) count only their own captures** in CaptureRefused. Before, the multi-ar C4 preparation split depended on other requests' queued checkpoints.

### Window C (23:20) and C3 (00:07–00:23), gufo 09129844
- **mard-fnd1 / mard3-fnd (UD-Q4, disk):** passes. The C2 retry restores 2040 with prefill 0.

  | | C1 | C2 | C4 |
  |---|---|---|---|
  | fnd | 30.45 | 41.77 | 83.57 |
  | upstream | 30.96 | 53.73 | 90.28 |

  Per-request decode C2/C4: 20.9/20.9 for fnd against 26.9/22.6 for upstream.
- **tool-choice-cache and cache-edits:** pass on UD-Q4 fp16 and on c03 K4V4+pool.
- **Production config (c03 K4V4 + 30 GB pool, AR multi-ar), per-request decode:**
  - With disk: C2 23.2–23.3, C4 18.4–18.5.
  - Without disk: C2 23.3, C4 18.4–18.5.
  - So disk mode costs no decode here.

### Open
1. **UD-Q4 fp16 (no pool) with disk:** batched decode per request is −20 % against no disk and upstream (21 vs 26.9 at C2).
   - It predates FN-D: W2 mard-cand gave 21.3/21.4.
   - It is absent in the production config.
   - The rocprofv3 traces of the served runs wrote no database, because the server is stopped by SIGTERM before rocprofv3 flushes.
   - Next: a profile that ends the server cleanly, or a standalone reproducer.
2. **c03 production config with disk, multi-ar C4:** "output differs from its isolated AR reference", seen twice, also after the cold-miss change. The no-disk run passes.
   - Suspect: the concurrently prefilled cold preparations. With a disk they split at the stable boundary (2032 + 8). The two 8-row tails can run in one mixed pass, which differs from a lone tail; without a disk there is no split.
   - Not yet confirmed.
