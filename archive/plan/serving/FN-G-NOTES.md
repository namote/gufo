# FN-G notes

Brief: two open items from FN-D (`plan/serving/FN-D-NOTES.md`). Code: `/home/m2on/projects/gufo-fnc-all`, unstaged, on top of FN-C/FN-D/FN-E. Nothing committed. Evidence: `build/b1/pass-fng/`.

## 1. c03 multi-ar C4 with a disk: output differs from the isolated AR reference

### Cause
KVarN Flash-Next prefill gave different bits for different pass splits.
- A prompt chunk (more than 128 rows) read one fixed record range: the groups that ended before the chunk start. It read every later row, including rows of groups the chunk itself completes, as FP16 from staging, and quantized after attention.
- A prompt pass of at most 128 rows took the decode plan and the per-query kernel, reading records by each query's position.
- So the same prompt row got different K/V values depending on where its pass started.

The split depends on peers and on concurrent cache state:
- The scheduler bounds a step to 512 rows (`decode_active_tokens`) while a decoder or a short prefill waits.
- Cache boundaries split a pass (for example 2032 + 8).
- In C4 with a disk, the cold preparations r3/r2 ran beside a live request (r4, max_tokens 1) and each other, so their passes differed from the lone C1 reference.
- Without a disk, each 2040-row prompt is one 2048-budget pass with no split, so it passes.

### Proof (window G1, `out/split-*`)
New engine reproducer `qwen38_flash_next_continuation_adapter_test --interleaved-split-only`: shared-pool KVarN k4v4 slots, 2040-token prompt.
- Equal bit for bit to the lone split with a boundary capture:
  - peers' passes between a request's passes;
  - a capture at the boundary.
- Different on c03 KVarN: one 2040-row pass, a first step of 512 rows, and 512-row chunks.
- With FP16 KV, all shapes are equal, on c03 and on UD-Q4.

### Fix (reviewed by a separate Claude reviewer, fixes re-reviewed)
Prompt rows read KVarN by position, as decode does, whatever pass they run in.
- `KvarnSource` (kernels_internal.hpp): a record for 128 <= j < end comes before staging. `end` is `quant_end`, or the groups that ended at or before the query.
- `KvarnAttention` (executor_attention.cpp):
  - The view's `quant_end` is 0.
  - The chunk's completed groups are quantized from staging before attention.
  - WMMA launches split at `dense_rows` and at the first 128-group start, so every query tile lies in one group.
- WMMA kernel `resolve_rows`: a key tile's source uses the tile's first query position (`start_pos + query_start`).
- `PlanKvarn`: every prefill-phase pass takes the prompt-chunk plan, however short. `KvarnPass::quant_end` is removed.
- Limit: invariance holds for splits on 4-token selection blocks. Every scheduler and cache split is aligned (`prefill_alignment` = 4). A pass starting after an unaligned reused frontier groups its first sparse queries differently, as FP16 already does, and that start does not depend on peers.
- Tests:
  - The reproducer now requires every split shape to be equal: 2032, 1920, 2036, and 2996 of a 3100-token prompt (sparse window). It also requires the split slots' batched decode to equal the unsplit one's.
  - `kvarn_ops_test` read-path oracle follows the new rule, with a short chunk and a group-crossing chunk added.
- Inkling 2 (KVarN k6v6 + DSpark) already reads by position and its cache tool checks 22 chunkings bit for bit (KNOWHOW 2026-11-29). It is re-run in G2.

### Gate (coordinator, before shipping)
The fix changes production prefill bits: prompt rows read quantized K/V for groups completed earlier in the same pass. It ships only if all of these hold:
- c03 K4V4 KL/NLL against the BF16 teacher is not worse beyond noise (paired CI);
- pi_agent passes 8/8;
- c03 production-config prefill (pp2048 at d0/d32k, the 116k served prompt) is not slower.

Results, window G2 (2026-12-01 04:06–05:07; pre gufo 09129844, post df6d5c5a):
- **Correctness passes.**
  - The reproducer is bit for bit on c03 KVarN and on UD-Q4 fp16.
  - shared-kvarn and kvarn_ops k4/k6 pass; Inkling k6v6 + DSpark: ALL PASS.
  - **c03 multi-ar with a disk, 3×: C4 exact in all three.** C4 78.6 tok/s.
- **Quality fails the gate.** KL 0.04405 → 0.04853: +0.00448, paired window CI [+0.0018, +0.0084], about +10 %. Top-1 −0.27 pt, within noise. NLL +0.00002, within noise.
- **Speed is slightly slower**, consistently across A B A B:
  - pp2048 d0: −0.4 %;
  - pp2048 d32k: −0.6 %;
  - 116k served prefill: −0.5 % (ttft +0.5 %).
- **pi_agent: 8/8.**

**Not shipped.** Sent to main for a decision:
- (a) ship as is;
- (b) a "cell" rule instead: records only before the query's absolute 2048-token cell, FP16 within it. That needs a 2048 + 128-row FP16 ring and larger snapshot tails. It stays split-invariant and adds no quantization relative to a 2048-row pass;
- (c) keep the current behaviour.

## 2. UD-Q4 fp16 (no pool) with a disk: batched decode −20 %

- Window G1 (my client, 2385-token prompt): two disk-restored slots decode at 26.6–26.7 tok/s per request (upstream 26.9), and lone live or restored slots at 30.4–30.5. The disk restore itself is not slow.
- The bench's slow shape is one live-continued slot (the slot that ran the C2 preparation, continued by r2 and then r4) batched with one disk-restored slot: 20.9.
- rocprofv3 on a served gufo hangs at exit, even after a graceful stop and with `--kernel-trace` only (G2, 240 s wait).
- G2 multi-ar A B A B against upstream b53be212, per-request decode:

  | | C1 | C2 | C4 |
  |---|---|---|---|
  | ours | 30.4 | 20.8–20.9 | 20.8–20.9 |
  | upstream | 31.0 | 26.9 | 22.6 |

- With a disk, our C2 step equals our C4 step: 48.3 against 48.4 ms (upstream 37.2 / 44.3). The C2-only bench is 42.2 with a disk against 53.3 without.
- Host perf: the decode thread mostly busy-waits on GPU signals (more so with a disk). So the extra cost is GPU work, not host work.
- **Open.** Next step: hipEvent timing around the batched decode stages (attention / indexer / MoE) in a debug build, or rocprofv3 on a standalone harness that reproduces live slot + disk restore. The cause must come from the batch's slot states (a live-continued slot with a disk-restored peer).

## Windows
- G1 2026-12-01 00:48–01:05 (`windowG1.log`). Diagnostics only. It held the build lock throughout, and no other window was active.
- G2 2026-12-01 04:06–05:07 (`windowG2.sh`, `windowG2.log`). Builds ran 03:43–03:58 under the lock (`build-g2.sh`), between FN-F's window and G2.

## 2, continued (windows G3–G4)

**Cause.** A phase offset, not slower kernels.
- With a disk, the second of two identical C2 requests waits about 450 ms (exact-retry publication wait) for the prompt end's disk write.
- The only source sits on the slot its peer is continuing, so the second request starts about 12 tokens behind.
- Each batched step then routes two tokens' experts instead of one shared token's.
- G3 (no disk, two identical prompts):
  - upstream: 26.9 in step, 21.8 when the second starts 0.45 s later;
  - ours out of step: 23.8, faster than upstream out of step.

**Fix, `HeldElsewhere`** (component_text_cache.cpp; reviewed and re-reviewed; unit test `IdenticalPeerRestoresAHeldPromptEndIntoAnotherSlot`). A request whose whole prompt is a busy slot's held prompt end (host pieces) restores it into a cold slot at once.
- **c03 production config, G4:** C4 18.4 → 19.6 tok/s (+6 %), C2 23.5, preparations restored instead of prefilled, C4 exact.
- **UD-Q4: no effect.** An adapter without retained device rows holds no prompt end on a disk: CaptureRewind refuses it and the write lends slot rows.

**Still open: UD-Q4 disk C2/C4 against upstream** (20.8 against 26.9 / 22.6). Options:
- (a) Hold prompt ends for non-retaining adapters on disk (attempt saved in `component_text_cache.cpp.nonretaining-attempt`).
  - Cost: a synchronous whole-state host copy per prompt end (cap it at a quarter of the rewind arenas).
  - It also changes the lent-row write semantics that four unit tests encode, which need rewriting.
- (b) Restore the peer from the queued capture itself: its private pieces are host copies and its row sources the busy slot's immutable rows. No capture-path change, but a new restore path.
- (c) Accept the result as a lockstep artifact of identical prompts. Out of step we beat upstream.

## Window G6 (08:04–08:59): cell rule + fork; see KNOWHOW "FN-G window G6"
- Cell rule results:
  - split bit-identical;
  - KL 0.04324 against pre 0.04405 (better), NLL better;
  - prefill −0.1 / −0.3 / −0.3 % (pp2048 d0, d32K, 116K; the binaries differ in more than the rule);
  - c03 C4 exact ×4;
  - pi 8/8.
- Cell rule costs:
  - +21.7 MB device per session;
  - +44 MB per KVarN snapshot (143 → 187 MB at 172 tokens; fixed 128 + 2048-row tail).
- c03 text-cancel failed: the publication wait hit cost_bound behind 187 MB writes.
- Fork:
  - It never succeeded (no decode frontier) because it raced the source's decode step.
  - Reverted with its test (83 unit cases pass).
  - Next: option (b) proper, restoring from the queued disk write's host payload.
  - UD-Q4 measured multi-ar decode is now within −0.3 to −0.5 % of upstream at C2/C4. The preparation retries still wait about 1.3 s and re-prefill.

## Variable-size KVarN snapshot tail (after G6; CPU-tested, GPU pending in FN-F's combined window)
- The cache core lets a private component name rows: `PrivateStateBytes = state_bytes + (valid_rows % rows_per_chunk) * row_bytes`.
  - The definition is in src/cache/types.hpp.
  - Validation is updated in checkpoint, disk, prefix_index and retention.
  - component_text_cache got two size lines, coordinated with FN-F.
- The Flash-Next K and V tails hold the sink plus 128 + target % 2048 rows, at a layout_version of 2. Payload versions are 23 and 24.
- Tests:
  - new: checkpoint_test WindowedPrivateState; disk_test windowed round trip and rejects;
  - updated: the layout test;
  - continuation_adapter_test now restores the boundary checkpoint into a cold slot in split mode.
- Reviewed by a separate Claude reviewer, with the fixes applied.
- The CPU layout test found that PrivateBytes summed append components; fixed.
- UD-Q4 C2 26.7 in G6: an artifact of the failed fork. Its fallback re-prefill left two live slots, so the measured pair decoded in step. Expect about 20.8 on the reverted binary.
