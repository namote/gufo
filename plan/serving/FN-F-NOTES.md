# FN-F notes

## Item 6 design: chained / deferred GDN state

Static design (2026-11-30), no code, build or GPU. Sources: upstream 524c5bd0 (#1459, EXPERIMENTS sixth and
eighth passes), upstream tree b53be212 (`kernels/rocm/{kernels.hpp,kernels.hip.cpp,executor.cpp,executor.hpp}`,
`continuation_adapter.cpp`, `batch.cpp`), our candidate `/home/m2on/projects/gufo-fnf` (paths below are relative
to `src/models/qwen38_flash_next/` unless stated), FN-C notes 5a/5b/5c. Every reader/writer list below came from
greps of gufo-fnf (`linear_`, `.state`, `.conv_state`, `state_snapshots`, `conv_snapshots`, `spec_tokens_`,
entry points of `runtime/*.cpp`, `continuation_adapter.cpp`, `engine.cpp`).

### 0. Findings that shape the design

1. **Ours has no first-row snapshot and no base-snapshot rollback.** Since E6 (KNOWHOW) and FN-C 5b, a verification
   of n > 1 rows leaves the live state untouched and writes one *update record* per row (`GdnRecord`,
   `recurrent.hip.cpp`; layout `GdnRollbackRecordFloats` = keys[k_heads][d] | decay[v_heads] | beta[v_heads] |
   error[v_heads][d], record n-1 packed behind record 0 in `rows[0]`). The commit (`CommitGdnStates` →
   `RestoreGdnLayers` / `RestoreGdnState`) replays the kept records onto the live state. Upstream's update row
   (`GdnChainWords` ring row) is **the same layout and the same arithmetic** (`RestoreGdnStateElement` ==
   upstream `ApplyGdnChainsKernel` loop body: `__fmaf_rn(beta, __fmul_rn(error, key), __fmul_rn(value, decay))`,
   `GdnLastUpdate` for the last element of each lane slice).
   Consequence: in our tree **a pending rollback and a chain are the same thing.** "Keep k rows of the last
   verification" is "the chain ends k rows after the verification started". Upstream needed `GdnPending`
   (rebuild from a base snapshot plus rollback rows, device table of row addresses, epilogue-stored gates to
   avoid overwrite races) only because its verification wrote a 112 MB base snapshot. **Ours ports the chain only;
   `GdnPending` and its device table are not needed** (section 1c).
2. **The batched commit never runs on the real model.** `GdnRestoreLayers::kMax = 32` (`kernels/rocm/kernels.hpp`),
   upstream has 40. The model has 48 trunk layers with `full_attention_interval` 4, so **36 GDN layers** (confirmed:
   144 `GdnDecodeFusedKernel` dispatches per 4 tokens in `build/b1/pass-fnc/prof/q4-cand`). `CommitGdnStates`
   therefore always falls back to 36 `RestoreGdnState` launches, and `Rollback` to 36 conv `hipMemcpyAsync`
   (`conv_restored` stays false): about 72 launches plus 224 MB per MTP cycle. FN-C 5a's A2c gain never happened.
   One-line fix (step 0 below), independent of the chain; the kernel argument is 3,204 bytes at 40, under 4 KiB.
3. **Fused GDN decode time per token** (existing traces, 1-row AR tg, 4,608 dispatches each): upstream chained
   (`pass-20261130fnb/prof/q4tg-up`) median 36.2 µs, p90 41.2 µs, 1.297 ms per token; ours
   (`pass-fnc/prof/q4tg-cand`) median 36.0 µs, p90 50.1 µs, 1.462 ms per token. The medians match; our tail is
   the 3.1 MB/layer state store. Upstream attributes most of the chain's +1.4 % to the routed-expert kernels that
   no longer evict dirty state lines, not to the GDN kernel itself.
4. **Thread hazard in upstream's design, avoided here.** `session_test` `CheckSnapshotDuringGraphCapture` shows
   that `SaveSnapshot` of a frozen peer runs on another thread while this session records a decode graph on
   `stream_`. Upstream's `MaterializeGdn` launches `ApplyGdnChains` on `stream_` and calls
   `hipStreamSynchronize(stream_)` from `SaveSnapshot` and `ContinuationAdapter::State::CaptureState`. A peer that
   decoded (non-empty chain) would put its kernel into the other thread's capture, or fail the capture. Ours
   materializes for captures on a dedicated stream (section 3).
5. **Upstream `BeginRestore` does not drop the chain.** A continuation restore (`BeginRestore` → `LoadPrivate` →
   `Validate`) overwrites state and history without `Session::Reset`, so a chain left from the slot's previous
   decode would be replayed onto the restored state. Ours drops it (section 3).
6. **Hook order hazard.** Upstream `CaptureState()` materializes. `Rollback` and `Forward` call
   `continuation_hooks_->BeforeWrite`, which can capture append rows through `RowData`/`RowRegion` →
   `CaptureState`. During `Rollback` that would apply the untrimmed chain (rejected rows included). Ours trims
   the chain before `BeforeWrite` and materializes only on private-state captures (section 3).

### 1. Data structures

#### 1a. Constants and words (`kernels/rocm/kernels.hpp`)

```cpp
inline constexpr std::uint32_t kGdnChainSlots = 24;   // ring slots per layer
inline constexpr std::uint32_t kGdnChainRows = 16;    // flush before a pass would exceed this
static_assert(kGdnChainSlots >= kGdnChainRows + 8);   // a pass of <= kVecBatch rows after a full chain
struct GdnChainWords {                                // device, Session::Control::gdn_chain
  std::uint32_t start;  ///< first ring slot of the chain
  std::uint32_t rows;   ///< update rows the state in memory still lacks
  std::uint32_t flush;  ///< nonzero: store the rebuilt state before this pass's rows
  std::uint32_t round;  ///< bit s: FP16 state rounds after the row in slot s (pass/commit boundary)
};
struct GdnChain {                                     // GatedDeltaNet argument; null ring = unchained
  const GdnChainWords* words{nullptr};
  float* ring{nullptr};                               ///< [kGdnChainSlots][GdnRollbackRecordFloats]
};
struct GdnChainLayers {                               // ApplyGdnChains
  static constexpr int kMax = 40;
  void* state[kMax]{};                                ///< GdnStateFormat
  const float* ring[kMax]{};
  int count{0};
};
```

No `conv` word (upstream's `GdnChainWords::conv`): the convolution history of a rolled-back verification is
copied eagerly in `Rollback` (one launch, section 5), so no kernel needs the conv rollback rows' addresses.

#### 1b. Sizes and lifetimes (36 GDN layers, k_heads 16, v_heads 48, d 128)

| Object | Layout | Per layer | Per session | Lifetime |
|---|---|---|---|---|
| Ring | `Session::LinearState::ring`, 24 × `GdnRollbackRecordFloats(16,48,128)` = 24 × 8,288 floats (FP32 always) | 795,648 B | 28.6 MB (27.3 MiB), one allocation `Session::gdn_ring_` | `CreateSession` to `~Session`; not freed by `Reset`/`TrimRollback` (graphs keep its addresses) |
| Chain words | `GdnChainWords` in `Session::Control` (device) and `control_host_` (pinned) | - | 16 B | written every `Forward`; device copy by ForwardBody's control upload (a graph node) |
| Host chain state | `Session::chain_start_`, `chain_rows_`, `chain_round_` (u32 each), `chain_spec_`, `chain_broken_` (bool) | - | 14 B | zeroed by `DropGdnChain` (Reset, restores) |
| Update rows of one pass | n ring slots after the chain | 33.2 KB × n | 1.19 MB × n | until the next flush or materialize passes them |
| Conv rollback rows | existing `conv_snapshots` (EnsureRollback) | 123 KB × (max_spec-1) | unchanged | unchanged |
| State records (`state_snapshots`) | existing | - | unchanged | now written only by unchained verifications (batch path, wide segments) |

`Executor::SessionBytes` and `Session::allocated_bytes_` include the ring for every mode (AR decode chains
too): +28.6 MB per session, +115 MB at production's 4 sessions. The RAM ledger and admission see it through
`SessionBytes`. Checkpoint views (`MakePrefillCheckpoint`) get no ring and a zero chain.

#### 1c. Mapping onto our deferred records

- **Chained passes** (decode-sized `Forward` of a single session, GGUF fused route and the separate/EXL3 route):
  the recurrence writes its update rows into the ring instead of `state_snapshots`. Same layout per row (keys by
  `h < k_heads && j == 0` blocks, decay/beta by `lane == 0 && j == 0`, error by `lane == 0`), so `GdnRecord`'s
  writer code is reused with a different row pointer. No record packing (each row has its own slot).
- **Unchained verifications** keep `state_snapshots` records and the eager commit: `ForwardBatchImpl`
  (multi-session `GatedDeltaNetBatch`, single-item non-wide batch) and `ForwardWide` segments with
  `RollbackWide`. They materialize first (section 3).
- **Replaced:** `CommitGdnStates`/`RestoreGdnLayers` after a chained verification (the per-cycle 224 MB commit),
  and the 36 per-layer conv memcpys of `Rollback`.
- **Not ported:** `GdnPending`, `ApplyGdnPendingKernel`, `Session::gdn_pending_`, `rollback_table_` /
  `UploadRollbackTable` (the per-session device table of row addresses), `GdnFusedState::gates` (the epilogue's
  deferred stores existed only because a pending pass overwrote the rows it replayed; ring slots of a pass never
  overlap the chain it replays). Graphs need no address table: the ring is allocated at session creation, so
  every graph of the session records valid ring pointers, and the chain words reach the device through the
  control upload that graphs already replay. If the lazy conv rollback is wanted later (section 7, optional),
  the table returns as `Session::gdn_conv_table_` (device `RollbackRows[num_layers]`, 2 KB, uploaded by
  `EnsureRollback`/`TrimRollback`, read as `table[il].rows[conv - 1]`).

### 2. Kernel changes (`kernels/rocm/recurrent.hip.cpp`)

#### 2a. Replay arithmetic (one helper, documented bits)

`GdnReplayRow(float (&row)[slice], const float* update, h, kh, j, i0, k_heads, v_heads)` in the anonymous
namespace, the loop body of `RestoreGdnStateElement` for one lane slice:

```
decay = update[k_heads*d + h]; beta = update[k_heads*d + v_heads + h];
error = update[k_heads*d + 2*v_heads + h*d + j];
for i < slice: key = update[kh*d + i0 + i];
  row[i] = i + 1 == slice ? GdnLastUpdate(row[i], decay, error, key, beta)
                          : __fmaf_rn(beta, __fmul_rn(error, key), __fmul_rn(row[i], decay));
```

This is the recurrence's own update (`row *= decay` then `__fmaf_rn(b, correction, row)`; the last element via
`GdnLastUpdate(last, ...)` on the pre-decay value), which is why `RestoreGdnState` is "bit for bit the final
state for keep == n" today. FP32: a chained state is byte-identical to the unchained one.

**FP16 (`--recurrent-state fp16`).** Unchained FP16 rounds once per stored state: after every AR pass and after
every commit of a verification's kept prefix (`GdnStoreState`, saturated `__float2half_rn`). The chain would
skip those roundings. The `round` mask restores them: after replaying the row in slot s, if bit s is set,
`row[i] = __half2float(__float2half_rn(GdnSaturateHalf(row[i])))`. The host sets bit s for the last row of every
pass and, after a rollback, for the last kept row; it clears the bits of the slots it hands to a pass. With the
mask, chained FP16 equals unchained FP16 byte for byte (the flush store and the final materialize store an
already rounded value, which is exact). The `StateT` load (`GdnLoadState4`) and stores are unchanged.

#### 2b. GGUF `GdnDecodeFusedKernel<ab_type, ab_tokens, StateT>`

New trailing parameter `GdnChain chain`. Recurrence blocks:
1. Load `row[]` from `S` as today.
2. If `chain.ring`: `const GdnChainWords w = *chain.words;` (host-written before the launch, ordered by the
   control upload). Replay `t < w.rows` from slot `(w.start + t) % 24`, with the round bit. **Before**
   `FusedWait(&st->done[1])`, so the replay overlaps the convolution and norm phases (upstream's placement).
   If `w.flush`: non-temporal store of `row[]` to `S` (FP32 scalar, FP16 `GdnStateHalf2` pairs, the existing
   store code). `slot0 = w.start + w.rows`.
3. Token loop unchanged; at its end, if `chain.ring`, write the update row of token t into slot
   `(slot0 + t) % 24` (the `deferred` writer code); else the existing `deferred` records.
4. `FusedDone(&st->done[2])`; then `if (chain.ring || deferred) return;` else the existing store.

The conv phase is unchanged (live history after all n rows, `conv_snapshots` rows t < n-1 for speculative passes).
Epilogue unchanged. `GatedDeltaNet` gets `GdnChain chain = {}` as its last parameter (after `fused_route`); the
fused route condition is unchanged. Upstream's numbers for this kernel: 23.4 µs at an empty chain, about
+0.8 µs per chained row (34.9 µs at 15 rows, VALU-bound); chains of 8 and 24 rows measured worse than 16.

Register risk: upstream's FP32 kernel is at 121 VGPRs with the replay. Our FP16 instantiation adds the round
conversion. `tools/ci/kernel-resources.json` has `default_max_scratch: 0`, so any spill fails
`kernel_resources_test`; load the key slice in two halves if needed. New kernels (`ApplyGdnChainsKernel`) go at
the end of the file (upstream's instruction-cache placement note: up to ±0.45 % AR from code moved ahead of the
fused kernels).

#### 2c. Separate route: `GdnKernel<false, StateT>` (EXL3 decode, GGUF fallback)

EXL3 decode runs `SsmConv4Kernel<true, false, true>` (stable conv) + `GdnPrepKernel<false>` +
`GdnKernel<false, StateT>` + `GdnEpilogueKernel<false>` (slab rotation). Only the recurrence touches the state, so
the same change applies to `GdnKernel<false, StateT>` (new `GdnChain chain` parameter; `kBatch` instantiation
ignores it): replay after the state load, flush store, ring rows instead of records, no final store. Lane mapping
is identical (`kGdnLanes` 4, `slice` 32), so the helper is shared. Conv, prep and epilogue kernels are unchanged
(eager conv rollback). The replay cannot overlap other phases here (separate launch), so the cost is serial:
about 0.8 µs per chained row per block, about 6-7 µs per layer at the average chain of 8 rows, against the
3.1 MB store it removes (about 14 µs of write bandwidth per layer, most of it showing up later as dirty
evictions). `GatedDeltaNet` accepts a chain on the separate decode route when `saved_history`, `!prefill_route`,
`!fused_conv`, no checkpoint and `n_tokens <= 8`; any other route with a non-null `chain.ring` returns false
(cannot happen: `Forward` chains only those passes).

So EXL3 is ported, not refused. The quantitative fallback if step 3 slips: EXL3 AR keeps its 112 MB store per
token (about 0.47 ms of write traffic per ~34 ms token, upstream's +1.4 % class), and EXL3 MTP keeps the eager
commit, which after step 0 is one `RestoreGdnLayers` launch per cycle (224 MB, about 1.0 ms; upstream measured
`RestoreGdnLayersKernel` at 1.0 % of MTP time).

#### 2d. `ApplyGdnChains` (materialize)

```cpp
bool ApplyGdnChains(const GdnChainLayers& layers, GdnStateFormat format, std::uint32_t start,
                    std::uint32_t rows, std::uint32_t round, std::uint32_t k_heads,
                    std::uint32_t v_heads, hipStream_t stream);   // false: too many layers
```

`ApplyGdnChainsKernel<StateT>`: grid (state/4 / 256, layers), four consecutive elements per thread
(`GdnLoadState4`/`GdnStoreState4`), the element form of `GdnReplayRow` with the round mask. 112 MB read +
112 MB write + rows × 1.2 MB of ring for 36 layers, about 1 ms. Plus
`CopyGdnHistories(const GdnRestoreLayers&, conv_elems, stream)`: the conv part of `RestoreGdnLayersKernel` alone
(grid over `conv_elems`, layers in y), used by `Rollback`.

### 3. Every reader and writer, and where it materializes

Two host operations (`runtime/executor_gdn.cpp`):
- `bool Executor::MaterializeGdn(const Session&, std::string*, MaterializeOn on) const` — when
  `chain_rows_ != 0`: `ApplyGdnChains` (fallback per layer above 40), `chain_start_ += rows`, rows = round = 0.
  `on == kStream`: enqueue on `stream_`, no wait (callers about to run their own pass on `stream_`).
  `on == kIdle`: enqueue on the new `chain_stream_` (created in `Executor::Create`, non-blocking) and
  synchronize it. Valid because every executor entry point that enqueues a session's work synchronizes `stream_`
  before returning (`Run` synchronizes; `Rollback` synchronizes whenever it enqueues), so an idle session's
  buffers are settled, and `stream_` is never touched (no interference with another thread's graph capture).
  Refuses with an error while `spec_tokens_ != 0 && chain_spec_` (unverified rows in the chain) or `chain_broken_`.
- `void Session::DropGdnChain() noexcept` — rows = round = 0, `chain_spec_ = false`, `chain_broken_ = false`.
  For writers that overwrite the whole state.

| Site (file: function) | Reads/writes | Action |
|---|---|---|
| `runtime/executor_forward.cpp`: `Forward`, decode/verify of ≤ 8 rows, no checkpoint, not prefill, not score | reads+writes via the chain | chained (section 4) |
| same, prefill passes (`PrefillPhase`; narrow, and wide prompt passes above `max_batch` on `wide_s_`), in-pass `GdnCheckpoint` (`MakePrefillCheckpoint` + `Forward(checkpoint)`), score pass (`ForwardScoreRows` → `Forward(kPrefill)`) | reads/writes state, `HistoryPrefix` reads conv | `MaterializeGdn(kStream)` right after `CommitPendingSpeculation`, before `BeforeWrite` |
| `executor_score.cpp`: `ForwardScorePack` | each item's state | `MaterializeGdn(kStream)` per item next to `CommitPendingSpeculation` |
| `executor_batch.cpp`: `ForwardBatchImpl` (multi-session `GatedDeltaNetBatch`/`CombineBatch` passes, single-item batch, `ForwardWide` segments incl. `wide_state_` copy of `live.state`) | items' states, conv, records | `MaterializeGdn(kStream)` per item (cancelled ones too) next to `CommitPendingSpeculation`; `gdn_chain_` is null there, so `LinearAttention` takes unchained routes |
| `executor_gdn.cpp`: `CommitGdnStates`, `RollbackWide` | live state + records | only after unchained passes (already materialized); assert `chain_rows_ == 0` |
| `executor_forward.cpp`: `CommitPendingSpeculation` | commit | if `chain_spec_`: clear `spec_tokens_`/`chain_spec_` only (rows stay in the chain) |
| `executor_forward.cpp`: `Rollback` | conv, PLE, n-gram, chain | section 5 |
| `executor_snapshot.cpp`: `SaveSnapshot` (`WalkSnapshot` "conv state"/"recurrent state", mutable prefix copied D2D or D2H on `SnapshotTransfer`) | reads | `MaterializeGdn(kIdle)` after the `spec_tokens_` refusal, before `WalkSnapshot` |
| `executor_snapshot.cpp`: `RestoreSnapshot` | overwrites | `DropGdnChain` after validation and the `restore drain` synchronize, before the copies; the failure path's `Session::Reset` drops too |
| `executor_snapshot.cpp`: `MakePrefillCheckpoint` (view allocation only) | none (the pass writes the view) | covered by the prefill materialize; view has no ring |
| `continuation_adapter.cpp`: `CapturePrivatePiece` for `kConvolution`/`kRecurrent` of the live session (held/rewind points, disk captures, prompt-end checkpoint; via `PrivateRegion`) | reads on a cache transfer stream | `MaterializeGdn(kIdle)` when `!state.checkpoint`, after the existing `spec_tokens_` refusal. Not in `CaptureState()` (also reached from `RowData`/`RowRegion`/`CopyRowsOut`/`RetainRows` for KV rows, and from hooks during `Forward`/`Rollback`) |
| `continuation_adapter.cpp`: `BeginRestore` → `LoadPrivatePiece` → `Validate` | overwrites | `DropGdnChain` in `BeginRestore` after its `hipStreamSynchronize`, just before `state.restoring = true` (validation throws leave the chain intact) |
| `continuation_adapter.cpp`: `Invalidate` → `ResetImpl` | zero | via `Session::Reset` |
| `runtime/executor.cpp`: `Session::Reset` (zero fills), engine `Session::Reset/ResetForReuse/ResetImpl` | overwrites | `DropGdnChain` first |
| `runtime/executor.cpp`: `Session::TrimRollback` | frees conv rows | none needed (no conv pending); assert `!chain_spec_` |
| `runtime/executor.cpp`: `CreateSession` | allocates | ring allocation, zero chain |
| `~Session` | frees | ring in `allocations_` |
| `executor_mtp.cpp`: `MtpForward`/`MtpBody` (draft, `kv_only` catch-up), `MtpForwardBatch`, `MtpHeads`, `KeepHiddenRow`, `AppendDraftRows` | MTP K/V and hidden only | none (no GDN layer in the draft block) |
| `executor_attention.cpp`, KVarN (`PlanKvarn`, `FinishKvarn`, `KvarnAttention`), paged KV | attention K/V | none (independent) |
| `executor_ple.cpp` PLE history/n-gram | own rollback rows | unchanged |
| Test helpers: `exl3_ops_fixture.hpp` `ExecutorTestAccess::GdnState` (raw read) | reads | rename the raw reader `RawGdnState`; `GdnState` materializes (kIdle) first |

Cancel and failure paths:
- `Run` failure (eager body, capture, or the re-record path that runs the body eagerly before capturing): host
  chain bookkeeping is updated only after every `Run` of the `Forward` succeeded, so a failed non-flush pass
  leaves chain and state consistent (its partial ring rows lie beyond the chain). A failed **flush** pass may have
  stored the rebuilt state in some layers only: `Forward` sets `chain_broken_` (after `ResetFusedCounters`), and
  every later `Forward`/`MaterializeGdn` refuses until `DropGdnChain` (the engine already sets `valid_ = false`
  and the next `Sync` resets or restores). Same for a failed PLE-prefix `Run`.
- `DropPendingDispatch`, `ResetFusedCounters`: unchanged; no chain state lives in `DispatchState()`.
  `gdn_chain_` (executor member, the words pointer for the current Forward) is set by a scope guard around the
  whole `Forward` (both `Run`s) and cleared on every exit, as upstream's `GdnKeepScope`.

Graph capture and replay: graphs record `GdnChain{&session.control_->gdn_chain, s.ring}` (stable for the
session's life) and the control upload node; the host writes `control_host_->gdn_chain` before `Run`, so a
replay sees the current start/rows/flush/round. Flush is a run-time word, not a graph key. Graph key gets
`std::uint64_t{chain} << 39` (bits 37/39/42 are free; 36 is `score_pass_`), so graphs recorded with chaining
off (test hook) are never replayed with it on. Graphs recorded before deeper rollback rows existed are
unaffected (they never read rollback rows for the chain).

Decode overlap side streams (5a): the shared expert (`side_stream_`), EXL3 side alpha/beta and indexer branches,
and the weight prefetch stream never read GDN state or the ring. The fused GDN already requires
`stream_ != side_stream_`. `ApplyGdnChains` on `chain_stream_` only competes for bandwidth.

### 4. Flush policy and host bookkeeping

Owner: the host, per session (`Session::chain_start_/chain_rows_/chain_round_/chain_spec_`), mirrored to the device
once per pass in `Control::gdn_chain`. In `Forward`, after `PreserveSnapshots` and the `BeforeWrite` hook (a
capture triggered inside the hook may have materialized):

```
chain = gdn_chain_enabled_ && !prefill_phase && !checkpoint && n <= kVecBatch && !score_pass_ && !chain_broken_
if (!chain) MaterializeGdn(kStream)              // earlier, see table
flush = chain && chain_rows_ + n > kGdnChainRows
round = chain_round_ & ChainMask(chain_start_, chain_rows_)   // only the chain's slots
control_host_->gdn_chain = {chain_start_, chain ? chain_rows_ : 0, flush, round}
... Run(prefix), Run(body) ...
on success: if (flush) { chain_start_ = (chain_start_ + chain_rows_) % 24; chain_rows_ = 0; chain_round_ = 0; }
            chain_rows_ += n; chain_round_ |= 1u << ((chain_start_ + chain_rows_ - 1) % 24);
            chain_spec_ = speculative;
on failure: if (flush) chain_broken_ = true;
```

At pass start `chain_rows_ ≤ 16` after the flush decision, the pass writes slots `[start+rows, start+rows+n)`
(≤ 24 slots in use), so it never overwrites a slot it replays. Steady AR: 16 chained rows, then one flush pass
(a store) every 16 tokens: state traffic 112 MB per 16 tokens instead of per token. MTP: each verification adds
n rows and drops the rejected ones, a flush every 2-4 cycles. `gdn_chain_enabled_` is true for every Flash-Next
executor (GGUF and EXL3), with no CLI option; `ExecutorTestAccess` can clear it for reference runs.

### 5. Rollback semantics

`Rollback(session, keep, error, logits)` when `chain_spec_`:
1. Trim first (host only): `chain_rows_ -= n - keep` (error if `chain_rows_ < n - keep`: the verification's rows
   are always the chain's last n); `chain_round_` bit for slot `(start + rows - 1) % 24`; `chain_spec_ = false`;
   `spec_tokens_ = 0`. No state write.
2. Then `continuation_hooks_->BeforeWrite(...)` as today (a capture inside it now sees the trimmed chain).
3. `keep < n`: one `CopyGdnHistories` launch (36 conv rows `conv_snapshots.rows[keep-1]` → `conv_state`,
   4.4 MB) instead of 36 memcpys; PLE history and n-gram rollback, position and blocks as today; synchronize.
4. `keep == n`: no GPU work; synchronize only for the logits download. (The old synchronize settled the commit for
   snapshot/continuation captures on other streams; those now materialize and synchronize themselves.)

The verification's first-row snapshot: ours never wrote one (records since E6/FN-C 5b), and a chained
verification writes no records either; its n ring rows (1.19 MB × n) are the only per-row output. The per-cycle
commit (`CommitGdnStates`, 224 MB) disappears for chained cycles.

Unchained verifications (batch, wide) keep `CommitGdnStates`/`RollbackWide` (after step 0: one launch).

### 6. Tests (GPU tests, built during iteration, run in the combined window)

Principle: each reader is exercised while the chain is non-empty (and, for MTP, right after a rejected suffix),
and compared byte for byte with a reference that never chains (`ExecutorTestAccess::SetGdnChain(exec, false)`).
A reader that forgets to materialize reads a stale state and the comparison fails.

- **`gdn_ops_test`**
  - `CheckApplyGdnChains(format)`: 5 layers, own states and rings, rows 0..16 from start 0, 13 and 20 (wrap),
    random round masks; against sequential `RestoreGdnState` per pass with a store (FP16 rounding) at each set
    bit. FP32 and FP16.
  - `CheckChainedPasses(format, route)`, routes {fused GGUF, separate GGUF (`fused_state` null), stable EXL3
    separate}: a pass sequence covering AR rows (1 × 20, crossing the flush at 16), verifications n = 2..8 with
    keep 1..n, a verification that flushes and then rolls back, an 8-row pass at a 16-row chain (24 slots used).
    Reference: the same sequence unchained (records + `RestoreGdnLayers` commit + conv copy). Per pass: `out`,
    Q8_1 rows, conv history, `conv_snapshots` bytes equal. After every pass: copy the chained state, apply
    `ApplyGdnChains` to the copy and compare with the reference state (this covers chain lengths 0..16). Ring
    slots outside `[start, start + rows + n)` keep a sentinel (catches overwrites of replayed rows). Counters zero
    after. FP32 and FP16 (round mask).
  - `--stable-route-equality`: add chained cases (fused stable vs separate stable with the same chain).
  - `RestoreGdnLayers` case with 36 layers (step 0: the batched route must be taken; assert via a returned flag).
- **`session_test`** `CheckChainedReaders` (model): two sessions from the same prompt, A chained, B with
  chaining off (graphs on for both). Before each reader: AR steps (3, then 17 to cross a flush) or an MTP cycle
  with a rejected suffix. Readers, each compared with B: `SaveSnapshot` bytes (also from a concurrent thread
  during A's graph capture, extending `CheckSnapshotDuringGraphCapture` with a peer that has a chain), restore of
  that snapshot into a third session and the next decode logits, `ScoreTokens`, `DecodeBatch` with a peer
  (batch pass after a chained one), `ForwardWide` (repetitive copy), `Sync` extension (prefill), `Reset` then
  decode, `RestoreSnapshot` into a session that has a chain. Logits exact. `CheckCancelledFusedMixer` extended:
  cancellation inside a flush pass (chain at 16) → resync exact.
- **`snapshot_test`**: payload bytes after chained decode/rollback equal the unchained payload; restore into a
  chained session drops the chain.
- **`continuation_adapter_test`**: `CapturePrivate` of conv/recurrent components after chained decode equals the
  reference; `BeginRestore` into a slot with a pending chain, then decode, equals the reference (upstream's
  hazard). `continuation_layout` (CPU): unchanged byte counts (the ring is not serialized).
- **`mtp_kv`, `mtp_kv_group`, `mtp_kv_executor`, `exl3_wide_verification`**: switch `GdnState` reads to the
  materializing helper and add one assert that the raw state differs while a chain is pending (proves the chain
  ran on the EXL3 route).
- **Functional** (combined window): `cache` and `long-context` (rollback/snapshot/continuation contracts), plus
  greedy hashes AR = MTP at d0/d4K/d32K, the seeded sampled hash, and MTP acceptance over several prompts.
  FP16 state: `gdn_ops_test` only (not a production setting).

### 7. Expected gain and risks

Expected (upstream ROCm 10.1 deltas as the guide; ours starts further back on MTP because it lacks `GdnPending`
and its batched commit never runs):

| Metric (W2 gap) | Step 0 (kMax 40) | Chain (GGUF) | Note |
|---|---|---|---|
| AR tg d0 (−1.6 %) | 0 | +1.4 % | upstream 31.38–31.55 → 31.76–31.98 |
| multi-ar C1 (−2 %) | 0 | +1.4 % | serial `DecodeStep` path, chained |
| AR / MTP pp2048 @ d32K (−4 %) | 0 | ≈ 0 (one ~1 ms materialize per prompt) | not a chain item |
| MTP repetitive tg @ d32K (−4 %) | small | ≈ 0 | wide verifications stay unchained (upstream flat too) |
| served short decode (−2…−7 %) | +0.3–0.5 % | +2.5–3.5 % | removes 224 MB + 72 launches per cycle; upstream chain +1.6 % on top of pending +0.85 % |
| served 116k decode (−4 %) | +0.3 % | +1.5–3 % | |
| multi-ar C2/C4 (parity) | 0 | 0 to −0.2 % | one materialize when a session joins a batch |
| EXL3 c03 AR / MTP | +0.3 % MTP | +1 % / +2–3 % | separate-kernel replay is serial (2c) |

Risks:
1. FP16 round mask wrong → FP16 drift (FP32 unaffected); `CheckChainedPasses` FP16 catches it.
2. VGPRs/spills in `GdnDecodeFusedKernel<…, __half>` or `GdnKernel<false, __half>` → occupancy loss;
   kernel_resources_test fails at scratch > 0.
3. Instruction-cache placement shifts of ±0.1–0.45 % AR; new kernels at the end of the file, A/B in the window.
4. A reader forgotten now or added later → stale state; the reference-comparison tests and asserts
   (`chain_rows_ == 0` in `CommitGdnStates`, `RollbackWide`, the unchained `LinearAttention` path) guard it.
5. Partial flush on failure → `chain_broken_` gate.
6. +28.6 MB per session (+115 MB at 4 sessions) of device memory; ledger and admission must include it.
7. Long chains cost replay time: 16 rows at about 0.8 µs each; verification-heavy MTP flushes more often.
8. EXL3 separate-kernel replay may cost more than it saves at short decode; measure EXL3 separately and keep
   EXL3 on the eager store if it loses (one route condition).
9. Threading: `MaterializeGdn(kIdle)` from cache threads relies on "idle session ⇒ its stream work is done";
   assert `session.in_pass_ == false` (new host flag set by `Forward`/`ForwardBatchImpl`/`Rollback`).

Optional follow-ups (measure first): wide verification segment 0 → copy the kept records into the ring instead of
`RollbackWide`'s replay (the d32K repetitive gap); chain in `GdnKernel<true>` for multi-session batches; lazy conv
rollback with `gdn_conv_table_` (saves one ~35 µs launch per rejected cycle).

### 8. Implementation order (each step 1-2 h, tree consistent, CPU build + unit tests only)

0. **`GdnRestoreLayers::kMax` 32 → 40** (+ `RestoreGdnLayers` 36-layer case in `gdn_ops_test`). Live
   immediately; independent of the chain.
1. **Kernel library, unused:** constants, `GdnChainWords`, `GdnChain`, `GdnChainLayers`, `GdnReplayRow`,
   `ApplyGdnChainsKernel<StateT>` + `ApplyGdnChains`, `CopyGdnHistories`; `CheckApplyGdnChains`.
2. **Fused GGUF kernel:** `GdnChain` parameter (default null = today's behaviour) in `GdnDecodeFusedKernel` and
   `GatedDeltaNet`; `CheckChainedPasses` fused route, FP32/FP16.
3. **Separate route:** `GdnKernel<false, StateT>` chain; `GatedDeltaNet` acceptance on the separate/stable decode
   route; `CheckChainedPasses` separate and stable routes; `--stable-route-equality` chained cases.
4. **Executor plumbing, chain disabled:** `Session` fields, ring allocation in `CreateSession`, `SessionBytes`,
   `Control::gdn_chain`, `chain_stream_`, `MaterializeGdn`/`DropGdnChain`, every reader/writer call of section 3,
   `ExecutorTestAccess::SetGdnChain`/`RawGdnState`. With `gdn_chain_enabled_ = false` every call is a no-op.
5. **Enable:** `Forward` bookkeeping, graph key bit 39, `chain_broken_`, `Rollback`/`CommitPendingSpeculation`
   (trim-before-hooks, `CopyGdnHistories`), `LinearAttention` passes `GdnChain{gdn_chain_, s.ring}`;
   `session_test` `CheckChainedReaders` + cancel case.
6. **Captures:** `CapturePrivatePiece` materialize, `BeginRestore` drop, `snapshot_test` and
   `continuation_adapter_test` cases, the EXL3 fixture helper switch.
7. Review → fix → re-review per step (Claude reviewer), clang-format, then the combined FN-F GPU window:
   gdn_ops/session/snapshot/continuation/mtp_kv/exl3 tests, kernel_resources, greedy and seeded hashes,
   W2 A B A B against b53be212 (AR, multi-ar C1, MTP, served short/116k), EXL3 c03 AR/MTP A/B for step 3's route.

### 9. Two short questions

**Sketch greedy draft head (`SketchQ4K`, `mul_mat_vec_sketch2`, `mul_mat_vec_q4k_rescore`) vs our MTP policy.**
- Where ours drafts: `Executor::MtpHead` → `DraftLogits(session, x, logits, error, q4k_prefix = !token)`
  (`runtime/executor_mtp.cpp`). Greedy drafts (`token`) never read a Q4_K prefix. Sampled drafts read the Q4_K
  copy only on **EXL3** (`DeviceModel::SetDraftVocab` builds it only for an EXL3 head; KNOWHOW V2: "only sampled
  drafts read the copy"). On **GGUF**, every draft reads the output head's own prefix rows through `Dense`
  (if the UD-Q4 head is Q8_0, as upstream's code assumes, about 267 MB per draft for the ~98K prefix rows that
  upstream's 141.6 MB Q4_K copy implies, against upstream's 71 MB sketch + 12 µs rescore, 602 → 361 µs per draft). Upstream GGUF builds a Q4_K prefix copy
  (`QuantizeQ8_0ToQ4K`) for all drafts and the sketch for greedy ones. **This is a probable part of the served
  short-decode gap** (several draft steps per cycle at roughly +0.7 ms each); confirm the GGUF head type and the
  draft kernel times in the window's MTP trace before acting.
- Conflict with FN-C item 6 (`mtp_policy.hpp` `MtpConfidenceRule`, `MtpConfidenceRuleApplies`: serial greedy,
  occupancy ≤ 1): none for output. Greedy text is verified by the target, so accepted tokens do not change. The
  sketch changes the draft argmax only if the margin heuristic fails (upstream: 0 of 3,520), and the gate input
  slightly: our `DraftConfidence` is a softmax over the `MtpTopCandidates` logits. With the sketch, rows within
  10 of the max get exact logits and the rest keep sketch logits, which lie at least 10 below it (weight
  < 5e-5 each); upstream saw 0.2 % of gate decisions change. To keep `DraftConfidence` on exact terms, run
  `MtpTopCandidates` over the rescored buffer and take candidates only from rescored rows.
- Constraints from our contracts: sampled drafts must keep the dense/Q4_K-copy head (seeded replay; KNOWHOW V2 r3
  failure). Batched greedy drafting must keep today's head, or the sketch must be used identically in batch and
  serial (a batch member's drafts differ otherwise; text is still equal, but `session_test` cases that compare
  draft statistics would see it). `--han-scale`/`scaled_greedy` (`SelectScaledDraft`) also reads the candidate
  logits: same rescored-candidates rule. So the sketch fits the policy when it is limited to
  `MtpConfidenceRuleApplies` cycles and fed exact candidate logits; on GGUF it first needs the Q4_K copy.

**What porting `IndexerDecodeFusedKernel` would touch.**
- Kernel: new `IndexerDecodeFusedKernel<type, tokens, kYarn>` in `kernels/rocm/attention_select.hip.cpp`
  (beside `StoreRowsKernel`/`PoolBlocksKernel`), with device bodies factored out of `RmsNormKernel`
  (`embed_norm.hip.cpp`), `RopeKernel` (`attention_prep.hip.cpp`, our `DeviceRope`/YaRN), `StoreRowsKernel` and
  `PoolBlocksKernel`, plus `SmallGemmRow` (already in `kernels_internal.hpp` since 5b). Ours differs from upstream
  in `PoolIndexerBlocks`'s `kv_blocks` block table (paged `block_k` under `--kv-pool-bytes`), which the fused pool
  phase must take.
- `kernels/rocm/kernels.hpp`: `IndexerFusedArgs` (+ `kv_blocks`), `IndexerFusedStateBytes`, `IndexerDecodeFused`.
- `runtime/executor_attention.cpp`: the `indexer` lambda, GGUF only: not `side_indexer` (EXL3), not
  `shared_indexer`, `!projections_ready`, `n ≤ 8`, sparse, F32/F16/BF16 `indexer_k`/`indexer_q` of the same type,
  `stream_ != side_stream_`. The MTP draft block's sparse attention gets it too when its indexer weights qualify.
- `runtime/executor.cpp`/`.hpp`: `indexer_fused_state_` allocation and `ResetFusedCounters`.
- `tools/ci/kernel-resources.json` (zero scratch), and `select_ops_test`/`attention_ops_test`: fused vs separate
  byte-exact for 1..8 rows, YaRN on/off, paged and contiguous `block_k`, pool grids 0..n, counters zero.
- Independent of KVarN and of the GDN chain. Upstream: +0.3 % AR at d4096 and d32768, nothing below 2,048 tokens.

### Open questions

1. EXL3 chain (step 3): port it now (expected +1 % AR, +2–3 % MTP on c03) or keep EXL3 on the eager store
   until the GGUF chain is measured?
2. Device memory: accept +28.6 MB per session (ring allocated at creation, +115 MB at 4 sessions), or allocate
   lazily on the first chained pass (adds the graph-key dependence and an allocation inside decode)?
3. Lazy conv rollback (upstream `GdnChainWords::conv` + device table): skip (proposed; ~35 µs per rejected cycle),
   or port for strict parity?
4. GGUF draft head: add the Q4_K prefix copy for GGUF (upstream parity, +135 MiB) and then the greedy sketch,
   as a separate FN-F item? It may explain more of the served short-decode gap than the chain.
5. Should step 0 (kMax 40) ship alone first? It is live immediately and changes no bits.

## Part A: static diagnosis (from W2 and FN-B traces, no new runs)

Method: `/tmp/.../window.py`-style per-pass windows (EmbedKernel-delimited; the measured pp2048 is the 524288-grid embed, decode tokens the 256-grid ones), rocprofv3 DBs `build/b1/pass-fnc/prof/{q4,q4d32k,q4tg}-cand` against `build/b1/pass-20261130fnb/prof/*-up`. Scripts kept in `build/fnf/` (window.py, tokwin.py).

| Gap | Trace evidence (cand vs up, per pass or token) | Cause | Fix |
|---|---|---|---|
| pp2048 d0 and d32K | GdnPrefillKernel<kHalf,float> 78.1 vs 67.7 ms (d0), 77.7 vs 69.4 (d32K); same VGPRs (203/204) | port compiled to fewer VOPD dual issues: token-step segments 96 dual + 158 single VALU vs 127 + 90 (scalars inv_k/q_scale/kq/beta read before the u/p chains stay live across them) | 1 (`GdnPrefillToken` takes a `scalars()` callable invoked after the chains, as upstream's inlined loop) |
| pp2048 d32K | packed-QKV attention epilogue DenseF16GEMMKernel<256,128,1,8,1,4,…attention> 53.5 vs 46.2 ms; 544 B private segment (up 0) | `KvWriteRow(kv_blocks, *position + tok)` inside the 8-store loop: the half stores may alias position and table, so each store reloads both | 2 (row hoisted once per token) |
| pp2048 d32K | sparse WmmaCausalAttentionKernel<4,16,true> 102.2 vs 97.0 ms | FN-C item 1 resolves tile rows with scalar table reads right before load_k; SMEM shares lgkmcnt with LDS, so the step waits on them | 3 (vector table load a sweep step ahead, `ahead` tile, global address space) |
| d32K decode (AR, MTP verify) | IndexerDecodeFusedKernel 0.27 ms/token up vs SmallGemm×2 + StoreRows + RmsNorm + Rope + Pool (6 launches/layer) | not ported (#1459) | 4 (port, our pooled-row table) |
| AR tg, multi-ar C1, served decode | per token: main-chain busy 29.43 vs 30.05 ms (cand less), span 34.67 vs 32.42; PrefetchRanges overlapping main work 5.3 vs 9.1 ms | the decode graph's parallel streams: one main-chain list lands on HW queue 3 with the prefetch list (up: queue 4). clr 10.1 (`hip_graph_internal.cpp` CreateStreams/UpdateStreams, DEBUG_HIP_DYNAMIC_QUEUES=1, DEBUG_HIP_FORCE_GRAPH_QUEUES=4) resolves collisions best-effort; served runs cap GPU_MAX_HW_QUEUES=2 | window experiment (queue knobs, both arms, bench default and served cap 2) |
| AR tg, MTP cycles (served shorts −2…−7 % ms/round, 116K −7 %) | GdnDecodeFusedKernel 1.46 vs 1.35 ms/token (d0), 1.55 vs 1.16 (d32K); same rounds/acceptance, ms/round +3 ms | upstream's fused kernel chains the recurrent state (GdnChainWords: no 112 MB state store per pass, verify writes no snapshot, rollback deferred); ours stores every pass and commits each verify with RestoreGdnLayers | item 6 (chain + deferred rollback, design below) |

EXL3 c03 (exl3-noa trace, 3 tg4 tokens): 1366 launches/token, span 35.8 ms ≈ kernel 35.1 ms (GPU-bound). GDN decode 1.23 ms/token over four separate launches (GdnKernel 0.86). Fix 1 does not change EXL3: GdnPrefillConvKernel already dual-issues well (614 dual / 600 single over the kernel). Fix 2 is GGUF only: EXL3 projects q/k/v with Exl3Group. Fix 3 (attention at depth) is shared. The chain applies through the EXL3 GdnKernel path (design).

### Part A fixes so far (gufo-fnf; CPU build pending, GPU in the combined window)

1. **GDN prefill codegen** (`kernels/rocm/recurrent.hip.cpp`): `GdnPrefillToken(..., Scalars scalars, ...)`; the kernel's callable reads `s_misc` after the u/p chains. Bits unchanged (reviewer: arithmetic and LDS ordering identical). ISA check after build: dual-issue count of `GdnPrefillKernel<kHalf,float>` should come back to upstream's (434 VOPD over the kernel; ours 362).
2. **Attention epilogue row** (`kernels/rocm/dense_gemm.hip.cpp`): `kv_row` hoisted per token, computed only for key and value heads. Bits unchanged. ISA check: private segment 544 → 0.
3. **WMMA prefill table reads** (`kernels/rocm/attention.hip.cpp`, `kernels_internal.hpp`):
   - `issue_rows` (lane i: global-address vector load of block i's table entry) when the tile is gathered;
   - `finish_rows` (readlane) a sweep step later, through a new `ahead` tile;
   - `KvarnSourceTableIndex` / `KvarnSourceFromEntry` split `KvarnSource`.
   - Unused `UniformKvRow` removed.
   - Bits unchanged: the reviewer checked every KVarN plane, FP16 paged/nullptr and the dense/sparse/compact tiles.
   - ISA check: VGPRs ≤ 216 (7 waves), and the table load is `global_load_b32`, not flat.
4. **IndexerDecodeFusedKernel** (`kernels/rocm/attention_select.hip.cpp`, `kernels.hpp`, `runtime/executor_attention.cpp`, `executor.cpp/.hpp`):
   - upstream's kernel with our `PooledRow(kv_blocks, b)`;
   - GGUF only: `model_->output().exl3 == nullptr`. EXL3 projects plain tensors through `SmallGemmStable`; the reviewer blocker, fixed.
   - New GPU test `select_ops_test` `CheckIndexerFused`: fused vs separate launches, byte for byte, n 1..8, BF16/F16, paged/contiguous, YaRN, three launches, counters zero.
5. **Step 0 of item 6** (`kernels/rocm/kernels.hpp`): `GdnRestoreLayers::kMax` 32 → 40, plus a static_assert ≤ 4 KiB.
   - The model has 36 GDN layers, so every MTP commit fell back to 36 `RestoreGdnState` launches plus 36 conv memcpys.
   - Bits unchanged (same per-element arithmetic).
6. **Window experiment for the decode HW-queue placement.** Run rocprof tg128 for cand and fnf with the default queues, `GPU_MAX_HW_QUEUES=2`, and `DEBUG_HIP_DYNAMIC_QUEUES=0`. Run the served shorts with `GPU_MAX_HW_QUEUES` 2 (serve's cap) against 4 (operator override). `bin/gufo-docker.py` takes `FNF_ENV`.

The GGUF draft head is Q8_0 (`output.weight` 2560 × 248320, checked in the GGUF header). Every GGUF draft step reads its prefix through `Dense`, while upstream reads a Q4_K copy and, for greedy drafts, a two-bit sketch. This is item 7 (sub-agent).

### Design review fixes (separate Claude reviewer, 2026-11-30)

Verdict: the approach holds (records = ring rows, no `GdnPending`, slot arithmetic safe, FP32 byte-identical).
Folded in; these override the text above where they differ.

- **Chain arguments only inside a chained Forward.** `LinearAttention` passes `GdnChain{}` unless `gdn_chain_` is
  set, and the kernels chain only when both `words` and `ring` are non-null. Paths that must stay unchained:
  the score pack (`executor_score.cpp` `LinearAttention`), the batch path (`executor_batch.cpp`), and the wide copy
  `auto state = live` (it copies `ring` too; `gdn_chain_` is null there, so it is ignored).
- **Chained verifications** pass `RollbackRows{}` for the state records and keep `conv_snapshots`
  (Rollback copies the kept history from them).
- **RestoreSnapshot:** `DropGdnChain` before `TrimRollback`.
- **Forward order:** `MaterializeGdn(kStream)` for unchained passes sits after the `PinnedInputGuard` and before
  the `BeforeWrite` hook (section 3's placement; section 4's pseudo-code meant the same point).
- **Invariant:** the device chain words are read only by the pass that uploaded them. MTP and batch passes
  upload their own control and overwrite them; the PLE-split body relies on the prefix's upload (same words).
- **Test fixture:** `ExecutorTestAccess::GdnState` (`tests/models/qwen38_flash_next/exl3_ops_fixture.hpp`, takes
  `const Session&`; users `exl3_wide_ops.cpp`, `exl3_prefill_ops.cpp` twice, `exl3_ops_test.cpp`) materializes first.
- **FP16 round mask (blocker):** on success, `chain_round_ &= ~SlotMask(slot0, n)` before setting the last row's
  bit; otherwise stale bits from dropped slots round inside a verification.
- **Concurrent materialize (blocker):** `SaveSnapshot` is const, and `CapturePrivatePiece` is reached from the disk
  queue worker and from the scheduler's `TransferBatch`. A per-session `mutable std::mutex gdn_chain_mutex_`
  covers check → enqueue → synchronize → bookkeeping; the chain fields are `mutable`.
- **Bookkeeping point:** update the host chain right after `Run(body)` succeeds, before `FinishKvarn` and the
  prefill `MtpForward`.
- **`chain_broken_`** on any failed chained pass, not only a flush.
- **`GatedDeltaNet` validates the chain route before any launch** (the alpha/beta `SmallGemm` and the conv launch
  come early).
- **`__launch_bounds__(128)`** on `GdnKernel`; check the `__half` instances' VGPRs by hand.
- **`MaterializeGdn`** is gated only on `chain_rows_ != 0`, never on `gdn_chain_enabled_`.
- Step 0 (`kMax` 40) is already in gufo-fnf.

Decisions (FN-F parent): port the EXL3 chain now, behind one route condition; allocate the ring at session
creation and count it in `SessionBytes`; skip the lazy conv rollback; the GGUF Q4_K copy and greedy sketch are a
separate item owned by another agent.

## Item 7: GGUF Q4_K draft copy and greedy sketch

Sub-agent of FN-F (`build/fnf/SKETCH-BRIEF.md`), worktree `gufo-fnf`. Static work; build and CPU tests pending.

**Upstream (#1459, `524c5bd0`; b53be212 tree).** `SetDraftVocab` quantizes a Q8_0 head's prefix to Q4_K
(`QuantizeQ8_0ToQ4K`, existed before #1459) for every draft, and #1459 adds a two-bit sketch of that copy
(`SketchQ4K`, `mul_mat_vec_sketch2` + `mul_mat_vec_q4k_rescore`, margin 10) used by serial greedy drafts that read
only the argmax (`token && !candidates`); batched heads read the copy through `DenseBatch`, never the sketch.

**Ours before.** UD-Q4's `output.weight` is Q8_0 (2560 × 248,320); the GGUF draft read its 98,304 prefix rows in
place (`Dense`, 267 MB per draft step). The Q4_K copy existed only for EXL3 heads, read only by sampled drafts.

**Per-path decision.**

| Head | Path | Before | After |
|---|---|---|---|
| GGUF Q8_0 | serial greedy, confidence rule, no Han/logit-bias rerank | Q8_0 prefix | sketch of the copy, rows within 10 of the sketch max rescored exactly, others −inf |
| GGUF Q8_0 | serial greedy otherwise (first cycle, length controller, scaled greedy) | Q8_0 prefix | Q4_K copy |
| GGUF Q8_0 | serial sampled | Q8_0 prefix | Q4_K copy |
| GGUF Q8_0 | batched (`MtpHeads`, n > 1), greedy and sampled | `DenseBatch` Q8_0 prefix | one `qfn_mmq_moe_vec` launch over the copy (each row = its one-row launch) |
| GGUF Q8_0 | mixed batch (some rows on the full head) | gathered full-head rows | sampled rows: prefix from the copy per row (as EXL3); greedy rows: gathered full-head rows (a per-row copy read costs 142 MB) |
| EXL3 | sampled, serial and batched | Q4_K copy | unchanged |
| EXL3 | greedy batched / non-rule serial | EXL3 prefix | unchanged (V2: batched greedy C4 −3…−8 % with the copy) |
| EXL3 | serial greedy, confidence rule, no rerank | EXL3 prefix | sketch + exact Q4_K rescore |

- A batch member matches its isolated session: GGUF rows read the same copy kernel alone and batched (per-row
  Q8_1 input, one wave per row pair, no cross-row reduction); `mtp_ops_test` checks batched = one-row bytes.
  The sketch is only on serial `MtpConfidenceRuleApplies` cycles (occupancy ≤ 1, not deferred, not planned), which
  no batch reaches; `MtpHeads` ignores the flag.
- EXL3 sketch: the V2 contract's reason (batched greedy loss, sampled seeded replay) is untouched: batched greedy
  and every sampled path are unchanged. Only serial confidence-rule greedy drafts change their head; greedy text is
  verified by the target. V2 r3 (copy for single-decoder drafts only) measured C4 greedy ±1 %, C1 greedy +1.3 / +2.3 / 0 %
  with the plain copy. Turning it off is one condition (`DeviceModel::BuildDraftSketch` for EXL3, or `exl3` in
  `DraftLogits`'s copy condition).
- Candidates: the rescore writes −inf to every prefix row outside the margin, so `Argmax`, `MtpTopCandidates`
  and `DraftConfidence` see only exact logits (rescored rows plus the exact table rows); tail terms ≥ 10 below the
  max drop out of the confidence sum (< 64 × e⁻¹⁰ ≈ 0.3 %).
- Scaled greedy (`--han-scale`, logit bias) keeps the plain copy: `SelectScaledDraft` reranks with offsets that can
  exceed the margin (han_bias = ln(scale), any logit bias), so the biased best might not be rescored.
- Bits: draft logits change on GGUF for every draft (Q4_K copy instead of Q8_0), so proposals and acceptance can
  change. Greedy accepted text cannot. **Seeded sampled GGUF output changes** (different draft head → different
  acceptance → later draws): needs the parent's KL / acceptance check. EXL3 sampled is unchanged.

**Memory.** GGUF: +141.6 MB copy (+4 KiB tail) + 71.2 MB sketch (7.86 M groups × 9 B + 393 KB row scales + 4 KiB)
≈ 213 MB (203 MiB) device, in `bytes_` (`ResidentBytes`, the admission ledger), and in `DraftHeadCopyBytes`;
`ReleaseOptionalDeviceMemory` frees copy and sketch together (drafts then read the head prefix in place). EXL3:
+71.2 MB for its sketch, released with its copy. Two counter words per executor (`s_.draft_sketch_counters`,
zeroed by `ResetFusedCounters`); `draft_head_ids` grows 1 → 8 entries.

**Expected gain.** Per GGUF draft step the head reads 267 MB → 71 MB (sketch) or 142 MB (copy); at ~230 GB/s about
1.16 → 0.36 ms (upstream: copy 602 µs, sketch 361 µs). With 2–4 drafts per served cycle, about 1.6–3 ms per cycle:
the size of the served short-decode gap (−2…−7 %). Upstream measured the sketch alone at +1.3 % MTP tg and +0.7…+1.6 %
on HTTP prompts.

**Files.** `kernels/rocm/draft_head.hip.cpp` (`QuantizeQ8_0ToQ4K` through the shared `q4k::QuantizeSuperblock`,
`SketchQ4K`), `kernels.hpp` (`DraftSketchGroup`, declarations), `mmq/mmvq.*` (`mul_mat_vec_sketch2`,
`mul_mat_vec_q4k_rescore` mirroring `mul_mat_vec_q_moe<Q4_K, 2>`'s loop and nonfinite rule two rows at a time),
`mmq/qfn_mmq.*` (`qfn_mmq_q4_K_sketch_vec`, quantizing the input exactly as `qfn_mmq_moe_vec`), `runtime/device_model.*`
(copy for Q8_0, `BuildDraftSketch`, ledger/release), `runtime/executor_mtp.cpp` (`DraftLogits`, multi-row
`DraftPrefixQ4K`, graph key bit 47), `executor_batch.cpp` (`MtpHeads` copy rows), `executor.hpp/.cpp` (`MtpOutput::sketch`,
scratch, counter reset), `engine.*` (`sketch = confidence_rule && !scaled_greedy`), `tests/.../mtp_ops_test.cpp`.

**Tests (GPU, built not run).** `mtp_ops_test`: `CheckQ8_0DraftCopy` (device copy = CPU `QuantizeSuperblock` bytes,
97 rows, zero / saturated / positive blocks); `CheckDraftSketch` (4,133 ragged rows × 2,560: 12 inputs, sketch argmax =
dense Q4_K argmax, every finite row = the dense moe-vec logit bytes, others −inf, counters zero after each launch,
some but not all rows rescored; 3-row batched moe-vec = one-row bytes). Load-time `QuantizeQ8_0Kernel` keeps a
256-float array per thread (scratch, like `QuantizeColumnsKernel`'s 1,296 B allowance): needs a
`kernel-resources.json` allowance after the build.

**GPU window must check.** `mtp_ops_test`; `session_test` (batch member = isolated session with GGUF copy rows);
kernel-resources report for the new kernels; MTP acceptance over several prompts GGUF UD-Q4 (greedy and seeded
sampled; sampled hashes change by design → KL/acceptance); served short decode and MTP tg against b53be212; EXL3 c03
C1 greedy (sketch) and C4 greedy (unchanged path) for no regression; load time of the Q8_0 copy + sketch; head
kernel times in a trace (sketch ≈ 0.35 ms expected).

**Review (Claude reviewer, static).** No correctness bug in bit identity of the rescore vs `mul_mat_vec_q_moe<Q4_K,2>`,
batch = isolated rows, sketch scope, graph key, counter protocol or memory accounting. Fixed: mixed-batch greedy rows
no longer do a per-row copy projection; comments (MtpHead, margin/−inf, NaN); test batch 3 → 6 rows (covers the two
4-token planes). Accepted risks: EXL3 serial confidence-rule greedy drafts now read the sketch (deliberate, see above;
+71 MB on EXL3); batched GGUF heads with 5–8 rows read the 142 MB copy as two planes (284 MB vs 267 MB Q8_0 once):
measure C8 batched greedy against main. Gaps left: `ProbeDraftChain` (`--mtp-trace`, `spec_sim`) still models the
dense copy, not the sketch; `src/cli/serve/inference_backend.cpp:3006` comment says "EXL3" only (not this item's file).

**Item 7 build (2026-12-01, `build/fnf/obj`, CPU only).** `gufo` and `qwen38_flash_next_mtp_ops_test` build with no new
warnings. `draft_vocab_test`, `draft_head_q4k_test` and `dynamic_draft_vocab_test` pass. clang-format is clean on item 7's
hunks (the remaining diffs in `executor.cpp`, `executor.hpp` and `executor_batch.cpp` are item 6's). Kernel resources:
the new `QuantizeQ8_0Kernel` uses 2,320 B scratch with 0 spills (private 256-float arrays, load time only, once per model),
so it is now allowed in `tools/ci/kernel-resources.json` (as `QuantizeColumnsKernel` 1,296 B). `mul_mat_vec_sketch2`,
`mul_mat_vec_q4k_rescore` and `SketchQ4KKernel` use no scratch. The 9 kernels still over budget are part B's.

### Item 6 implementation (steps 1-6, gufo-fnf, 2026-12-01)

Built in `build/fnf/obj` (`gufo`, `qwen38_flash_next_{gdn_ops,session,continuation_adapter,exl3_ops}_test`; no new
warnings in the touched files). CPU tests: `ctest -L cpu -R ^qwen38_flash_next\.` 17/17 pass. clang-format 21.1.8
clean on every touched file. Reviews: kernel side, no blockers (two test gaps fixed); executor side, one test
blocker (`exl3_decode_side_branches` read a pending chained verification; the fixture now commits it) and four
should-fix items, all fixed; re-review clean. Not done (nits): `RollbackWide`/`TrimRollback`/`in_pass_` asserts, an
explicit cancel-inside-flush test.

Register use of the built gfx1151 objects (`build/fnf/isa/chain/recurrent.notes`), scratch 0 and no spills
everywhere; pre-chain numbers from `build/fnf/isa/base`:

| Kernel | FP32 state | FP16 state | Pre-chain |
|---|---|---|---|
| `GdnDecodeFusedKernel` 1 row (F16 or F32 projection) | 117 | 117 | 116-117 |
| `GdnDecodeFusedKernel` 8 rows, F16 / F32 projection | 132 / 145 | 132 / 145 | 132 / 145 |
| `GdnDecodeFusedKernel` no projection | 116 | 116 | - |
| `GdnKernel<false>` (EXL3 decode, `__launch_bounds__(128)`) | 117 | 117 | 118 |
| `GdnKernel<true>` (batch) | 116 | 115 | - |
| `ApplyGdnChainsKernel` | 25 | 25 | new |
| `CopyGdnHistoriesKernel` | 4 | - | new |

GPU window: `qwen38_flash_next_gdn_ops_test` (chain cases), `session_test` (`CheckChainedReaders`), `snapshot_test`,
`continuation_adapter_test` (`CheckChainedCapture`), `mtp_kv*`, `exl3_wide_verification`,
`exl3_decode_side_branches`, `gdn_stable_route_equality`, `kernel_resources_test`, greedy and seeded hashes, functional
`cache`/`long-context`; A/B AR and MTP on UD-Q4 and EXL3 c03 (`kGdnChainExl3` in `executor_forward.cpp` switches EXL3).

## Combined window results (2026-12-01 01:13–03:41, `build/b1/pass-fnf/window.log`)

All numbers are recorded in `docs/GFX1151-KNOWHOW.md`, "2026-12-01 FN-F", including the full upstream / cand / FN-F and c03 tables.

**Correctness.**
- All 15 named GPU op tests pass, plus kvarn k6v6.
- session_test passes on UD-Q4 and c03, including `CheckChainedReaders` ("every reader exact"). continuation_adapter passes, including chained_capture.
- Greedy hashes are unchanged, cand against fnf (UD-Q4 and c03, AR and MTP, d0 and d32K).
- Functional `cache` + `long-context`: **text-cancel fails** on UD-Q4 and on c03, though it passed 6/6 on cand. The cancelled MTP request leaves no held prompt-end capture. This is a regression; the item 6 agent is diagnosing it.

**UD-Q4 against upstream.** FN-F is now ahead on:
- AR tg at d0, d32K and d128K;
- pp at d0 and d128K;
- MTP mixed (+4.7 / +9.1 %);
- MTP repetitive d0;
- multi-ar C1;
- served shorts (+0.8 to +3.3 %);
- served 116K decode (+1.5 %) and prefill.

Still behind:

| Metric | FN-F vs upstream | Cause (current understanding) |
|---|---|---|
| AR pp2048 @ d32K | −3.6 % | Traced pass only about +9 ms (GDN prefill, WMMA). The served ttft gap of +53 ms is mostly outside the kernels; needs a debug-log run. |
| MTP pp @ d32K | −3.8 % | Same cause as AR pp @ d32K. |
| MTP repetitive tg @ d32K | −1.8 % | Was −4 % before FN-F. |
| multi-ar C2 / C4 | −0.7 / −0.6 % | Within the 5 % rule, but consistent. |
| Served second turn (57 tokens) | −3.7 % | One extra draft round; per-round cost is at parity. |

**c03.**
- **cand → fnf, gufo bench:** AR tg +0.2 to +1.5 %, MTP tg +1.5 to +5.8 %, pp at parity, for both hc fp16 and q8-calibrated.
- **EXL3 chain decision:** nox → fnf gives AR +1.1 to 1.3 % and MTP +2.9 %, so `kGdnChainExl3` stays true.
- **Production config, q8-calibrated:** shorts +3.5 to +9.4 % and 116K decode +4.2 %. Texts differ by design: the sketch changes drafts, and typical acceptance depends on the drafts.

**Fix 3 rejected and reverted.** The WMMA table entries loaded a step ahead made the sparse WMMA slower (106.5 against 102.5 ms per pass at d32K).

**Part B (spill microbench).**
- Adopt:
  - KVarN partials `pin`;
  - WMMA<32,16,false> `vbase`;
  - HalfPrefill `noiqcache` (with an 8 B allowance);
  - SmallBatch 64-bit `step1`.
- Allow with a cited note: SmallBatch wave64 B6/B7 (every no-spill variant is slower).
- The part B agent is applying these in gufo-fnf-spill and builds after FN-G.

**Open, for a rerun after FN-G's window G2.**
1. text-cancel functional, after the regression fix.
2. Served d32K ttft breakdown (single-ar with `--log-level debug`, up against fnf).
3. The HW-queue rocprof experiment, with prof.sh fixed. It is lower priority now that AR leads upstream.
4. Spill adoptions: the 27B checks (KVarN ops, attention, prefill GEMM op tests).
5. Merge FN-G's KVarN prompt-chunk change. It no longer conflicts with fix 3, which is reverted.
6. GGUF sampled MTP acceptance over several prompts (item 7).

### text-cancel regression after the FN-D sync (2026-12-01)

- **Cause.** FN-D 2.6 (cache-edits) shares the system-prefix checkpoint for non-reusing persisting requests too. The
  interrupted text-cancel turn (`cache_prompt=false`, 180 tokens, system prefix 156) then wrote a learned 156 checkpoint,
  queued ahead of its own 172 checkpoint. The discarded-assistant follow-up's publication wait ends once 156 is
  published (gain 16 < `kMinimumGainTokens`, `release=available`), so it restored 156 and prefilled 30 (limit 16).
  Not the GDN chain: no 156 checkpoint and `release=not_pending` in every passing run; FN-D's own text-cancel passes
  predate its final build.
- **Fix (gufo-fnf `src/cli/serve/text_model_runner.cpp`, both Acquire paths; to be ported to fnc-all).** A
  non-reusing request shares the system prefix only when `system_prefix + kSharedCheckpointSlack (64)` is below its own
  prompt checkpoint (`cache_prefix_tokens`, else the prompt end). cache-edits' cold prompts carry ~700+ tokens after
  the system prompt, so they keep it. Unit test `ColdSystemPrefixWithinSlackIsNotShared` (tails 16/64 not shared,
  65/300 shared) in `tests/cli/component_text_cache_test.cpp`.
- **Known residual (reviewer, not fixed):** the wait-ordering problem remains for prompts 64-4096 tokens past the
  system prefix (system 156, prompt 300: the follow-up would restore 156). Candidate fix: keep `short_replay` for a
  started wait's tracked checkpoint in `ComponentTextCache::PendingPublication`, or write the deeper prompt checkpoint
  first. It changes wait timing, so it needs the combined timing pass. Reusing requests always had it.

## Part B: over-budget kernels

The 9 kernels `check-kernel-resources.py` failed on (FN-D 2.3). Each was measured with a microbench, the production instance against no-spill variants, in the FN-F window. Every arm's output was bit-identical to production. Full table, kept and rejected: `docs/GFX1151-KNOWHOW.md`, "Qwen3.8 27B over-budget spills".

**Bench.**
- Code: `build/fnf-spill/bench/`, run with `build/fnf-spill/bench.sh`; log `build/fnf-spill/bench-20261130T165255Z.log`.
- Each production source is compiled unchanged with its own production flags. The prod arms reproduce the binary's VGPR/spill/scratch counts exactly.
- Variants are text patches (`gen_variants.py`) or template arguments (`sb.hip`).
- Graph replay; inputs rotated past 256 MiB; 9 shuffled rounds; each arm's change is computed per round against prod.
- Reviewed twice by a separate Claude reviewer.

| Kernel | Spill (VGPR / scratch) | Decision | Evidence |
|---|---|---|---|
| KvarnDecodePartials<2/4, 8> | 38 / 156 B | **Fixed**: asm pin of `out[mt][t]` per pass, FP16 path only. | 1K-4K -6.3 to -7.7 %, 16-64K -0.4 to -1.7 % |
| KvarnDecodePartials<2/4, 7> | 7 / 32 B | **Fixed**: same pin, gated `Rows >= 7`. | Neutral (-1.3 to +0.5 %, mostly in noise) |
| WmmaCausalAttention<32,16,false> | 3 / 16 B | **Fixed**: V row base rebuilt from an opaque tid. | -5 % at start 0, -13 to -18 % at depth |
| HalfPrefill Q4_K/IQ4_XS gate-up | 3 / 16 B | **Improved, allowed 8 B**: no cached IQ4_XS header for this pair. | -1.7 to -2.8 %. The no-spill rebuild is +5-8 %. |
| SmallBatch Q4_K B7 wave64 | 3 / 16 B | **Allowed 16 B** | Every no-spill variant +5.6 to +21 % |
| SmallBatch Q4_K B6 wave64 | 3 / 16 B | **Allowed 16 B** | MinWaves ±1 % (noise); token steps +16-18 % |
| SmallBatch Q4_K B7 wave32, 64-bit index | 8 / 36 B | **Fixed**: token step 1. | -17 to -19 %. Never reached at 27B shapes. |

FN-E's static verdict ("costs about nothing") was wrong for KVarN rows 8 and WMMA. Spills outside the hot loop still cost when the kernel is short or the reload sits on the critical path.

**Files changed** (worktree `/home/m2on/projects/gufo-fnf-spill`, against gufo-fnc-all; also listed in `build/fnf-spill/mine.json`):
- `src/models/qwen/hip/kernels/attention_kvarn.hip`: `values` lambda, +9 lines.
- `src/models/qwen/hip/kernels/attention_wmma.hip`: `load_v`; `v_base` removed.
- `src/models/qwen/hip/kernels/prefill_fp16.hip`: `CacheIqHeader`.
- `src/models/qwen/hip/kernels/prefill_quant_gemm.hip`: the 64-bit fallback launch.
- `tools/ci/kernel-resources.json`: 3 allowances, each with a `note`.
- `docs/GFX1151-KNOWHOW.md`: new top section.

The diff is in `build/fnf-spill/mine.diff`. A Claude reviewer checked the production diff and found no blocking issue; its re-review confirmed the fixes (pin gated to rows 7/8; comment wording).

**Resource check on the rebuilt gufo** (`build/fnf-spill/obj/gufo`, worktree tree with the changes, built under the lock): `check-kernel-resources.py obj/gufo --baseline tools/ci/kernel-resources.json` → `5592 kernels checked, 228 use scratch, 0 over budget` (was 9 over budget). KVarN partials rows 7/8, WmmaCausalAttention<32,16,false> and the 64-bit SmallBatch B7 now report no scratch. Only the three allowed instances remain: SmallBatch wave64 B6/B7 at 16 B (3 spills) and the gate-up kernel at 8 B (1 spill). Report: `build/fnf-spill/resources-gufo.txt`.

**Pending:**
- `tools/ci/check-format.py`: deferred, because the host has no clang-format/nix and it needs a container during FN-G's window.
- The op-test binaries for the rerun window: `qwen_attention_kvarn_ops_test`, `qwen27b_kvarn_decode_test`, `qwen27b_kvarn_fake_quant` (for `qwen27b.kvarn-reference`), `qwen_attention_wmma_prefill_ops_test`, `qwen_attention_kv_block_table_ops_test`, `qwen_q4kxl_quant_ops_test`, `qwen_prefill_quant_gemm_ops_test` and `qwen_kquant_gemv_ops_test`. These get built after FN-G's window.
- `qwen27b_kvarn_decode_test` needs `GUFO_QWEN27B_MODEL` (otherwise it skips with exit 77).

## Rerun window (2026-12-01 05:09–05:56, `build/b1/pass-fnf/window2.log`)

- **R1 text-cancel fixed.** The fix is in gufo-fnf `src/cli/serve/text_model_runner.cpp` (2 hunks), with the test `ColdSystemPrefixWithinSlackIsNotShared`; both are ported to fnc-all. The functional `cache`, `long-context` and `cache-edits` suites all pass, on UD-Q4 and on c03 production.
- **R2 d32K pp.** With `--log-progress` in both arms, pp at d32K is at parity: 1616/1613 vs up 1616/1607. Without the flag the gap measured −3.6 %, so it stays inconclusive. A matched rerun without the flag would settle it, together with a host-side timing split.
- **R3 first short (first request after load).** 172 ms vs 142 ms; the following requests are faster than upstream. Open: attribute this first-use cost.
- **R4.** The 27B spill op tests pass, with the model mounted.
- **R5 GGUF sampled MTP.** Acceptance 0.604 → 0.595; decode +4.2 %.

**Still open:**
1. The d32K pp question: needs a matched rerun without `--log-progress` and a host-side split.
2. The first-request prefill cost after load.
3. The GDN prefill dual-issue gap of about 8 ms per pass.
4. MTP repetitive tg at d32K: −1.8 %.
5. multi-ar C2/C4: −0.6 to −0.7 %.
6. The second-turn extra draft round.
7. The HW-queue rocprof experiment, after fixing `prof.sh`.
8. Merging gufo-fnf-spill and gufo-fnf, and running the full `check-format` with the flake's clang-format.
9. Whether FN-G's KvarnSource change goes in is the user's decision; it is not ported.

## Final window (2026-12-01 06:30–07:44, `build/b1/pass-fnf/window3.log`)

Full tables are in KNOWHOW. All correctness checks pass, and greedy hashes are unchanged.

**Added in this window:** a null kernel block table for sessions without a pool (`runtime/executor.cpp` `kernel_table`, plus `FlushKvarnGroups`). Reviewed, no blockers.

**Against upstream, ahead or at parity on:**
- AR tg at all depths;
- pp at d0 and d128K;
- MTP mixed (+4.7 / +9.2 %);
- MTP repetitive at d0;
- MTP pp at d0;
- multi-ar C1;
- served shorts;
- served 116K prompt, prefill and decode.

**Remaining matched losses:**

| Loss | Size | Cause, or what is known |
|---|---|---|
| AR pp @ d32K | −2.6 % | engine −0.8 % (GDN prefill codegen); about 25 ms per request is serving-side (prompt-end capture path suspected) |
| MTP pp @ d32K | −3.0 % | same as AR pp @ d32K |
| MTP repetitive tg @ d32K | −1.7 % | wide copy verification; not yet attributed |
| multi-ar C2 / C4 | −0.7 / −0.6 % | under the 5 % rule but consistent; batch decode path not yet attributed |
| served second turn | −3.6 % | one extra draft round |
| first request after load | 156 vs 195 tok/s | first-use cost after load; not attributed |

## Cache fixes (FN-F)

Worktree gufo-fnc-all, uncommitted. Files: `src/cli/serve/component_text_cache.cpp`, `src/cli/serve/component_text_cache.hpp` (one field), `tests/cli/component_text_cache_test.cpp`. CPU only: `component_text_cache_test` (all cases, each alone and in one process) and `text_model_runner_test` pass. clang-format 21.1.8 applied to changed lines.

**Item 0: restore from a queued disk write's captured bytes (no publication wait).**
- `DurableCapture` records its restorable pieces (`restore_pieces`): host arena copies and lent completed rows (weak refs), from CaptureDurable, the host-snapshot path and PersistRewind. Not restorable: inherited ancestor chunks, retained device rows, held-slot (direct) reads.
- `QueuedPoint` picks the deepest pending capture that is a prefix of the prompt (aligned, or the whole prompt when it decodes). `HoldQueued` locks its pieces under the cache mutex. `RestorePoint` builds a temporary rewind point after the cold reset: arena copies as-is, lent rows under a pin (as the writer reads them) or from their host copies. No live slot state is read.
- Acquire restores it into the cold slot (`rewind_restored point=queued`). PendingPublication does not wait for it when no slot point serves the prompt.
- Fixes the G6 c03 text-cancel case (the 172-token boundary is host-only) and the UD-Q4 identical-prompt preparation waits (lent rows). Captures with inherited chunks or retained rows (long c03 prompts) still wait as before.
- FN-G's note: c03 text-cancel failed in G6 because the retry's publication wait hit cost_bound at 294 ms behind 187 MB snapshot writes. Item 0 addresses it.

**Fix 1: a RAM point at the last-turn boundary without a disk.**
- Cause: without a disk, nothing captured the stable boundary. `rewind_wanted` was false, and `CaptureRefused(stable)` returned true, so the runner moved the target to the prompt end. Only the held prompt end (32,546) was kept, and it is not a prefix of r8. r7's 34,571 held point exceeds the per-point held cap (`host_cap`).
- `StableRewind`: without a disk, the request's aligned stable boundary is its rewind point. It replaces the held prompt end (NearRewind, which also covers a retry served from that point), so each turn still captures once.
- `KeepSuperseded`: when a later turn's point supersedes it, it moves to the slot's empty held slot, with its arena charge moved from the rewind budget to the held budget if it fits.
- `RewindPoint::decodes` gates exact whole-prompt reuse, so a kept stable point is never treated as a prompt end.
- A non-prefix rewind point is dropped when a request rewinds to the held one.
- Idle rewind points are released after `reassignment_snapshot_idle`.
- `HeldElsewhere` also serves a busy slot's stable rewind point to an identical peer.
- With a disk, behaviour is unchanged (`!queue` everywhere).

**Fix 2: warm the first-capture arenas.** `WarmSnapshotArenas` runs at construction and returns the arenas a short capture needs (private states plus one row per component, standard arenas plus one) to the pool. The pool charges them as usual. Controlled by `ComponentCacheResources::warm_snapshot_arenas` (default on; tests set it off where they count arenas).

**Tests added or changed.**
- Added: StableBoundaryRewindServesADivergentTail, StableBoundaryRewindNeedsNoDiskOnly, QueuedWriteRestoresIntoAnotherSlotWhileTheSourceRuns, IdenticalPeerRestoresABusySlotsStableRewind, FirstCaptureReusesWarmedArenas.
- ShortReplayWaitsForPublication is now ShortReplayRestoresTheQueuedWrite: no wait, cached as before, no disk hit. Its timeout and cancel-wait modes were dropped, because there is no wait left to test. ExactRetryWaitsForItsPromptEnd still covers the wait path, through an inherited capture.
- UnbackedDeepRows: no wait for its own prompt.
- The HeldPromptEnd tests use no stable boundary, or no rewind room.

**Risks for the GPU window.**
- UD-Q4 without a disk now copies the whole state to host (~1 GB at 32K) at the stable boundary, before the first token. That is about 32 ms of copy, plus a pinned allocation when the arenas are new. This can lower the measured d32K pp (r7/r9), which was a no-op refusal before.
- A kept 32K point holds about 1 GB pinned until idle release.
- The scratch buffer for hosted lent rows is pageable and outside the ledger (rare path).

**Review.** A separate Claude reviewer found no blockers.
- First pass, fixed:
  - a no-disk identical peer lost the cross-slot restore (now HeldElsewhere serves a busy slot's stable rewind point);
  - a write ending between choice and restore (pieces are now held strongly under the mutex);
  - a scratch buffer allocated per piece;
  - rewind points not released when idle without a disk;
  - host-snapshot restorability;
  - PendingPublication and Acquire agreement;
  - `decodes` taken from the point.
- Re-review, fixed:
  - a Location()/Pin() race that asserts in gpu-test (now a single PinOrCopyHosted under the rows' lock);
  - the idle release now skips `drops_reply` conversations and logs `rewind_released reason=idle_no_disk`.
- Stray `tests/cli/component_text_cache_test.cpp.orig` (06:20, not ours) must not be committed.

**Follow-up (parent's re-review items).**
- RestorePoint now uses the new `BorrowedRows::PinUnlessHosted(offset, size)` in `src/cache/slot.{hpp,cpp}`, a 17-line additive API outside my file.
  - It returns a pin, or nullopt when host copies cover the range, decided under the rows' lock.
  - Only the hosted path allocates scratch and calls `CopyHosted`; coverage only grows.
  - Pinned pieces count as host when the pin is materialized backing, and as device when the rows are in the slot.
- `rewind_released reason=idle_no_disk` is now logged outside the cache mutex.
- New comment: restore_pieces order does not matter.
- NearRewind now keys on `rewound_in_place`: a point served from this slot (FindRewind), not one taken from another slot through HeldElsewhere.
- Warm-up:
  - Oversized private-state pieces are no longer warmed.
  - Documented: the pool's idle trim (`reassignment_snapshot_idle`, 60 s) frees the warmed arenas, so it serves a first request within 60 s of load.
  - It also runs with a disk (c03), where it pins a few 64 MB arenas until then.
- New tests:
  - IdleStableRewindIsReleasedWithoutADisk (plain and drops_reply);
  - RetiredLentRowsFallBackFromAQueuedRestore (rows retired by the cold reset without host room: `queued_restore_refused`, cold prefill).
- The `hurry` writer flag and the `CaptureRefused` reuse/`own_anchor` hunks in `git diff HEAD` are not from this work. They were already in fnc-all when I started (earlier FN-D/FN-E ports), and I did not change them.

**Window4 follow-up (static edits; not yet built or tested; waiting for the window to end).**
- r8 miss: on r7, KeepSuperseded's per-point cap (a quarter of HeldBudget) refused r6's arena-padded point (15 × 64 MiB). The cap is removed (the point was admitted whole to the rewind room).
- The kept point now has its own field, `Entry::previous`, so a held prompt end captured in the same request cannot discard it. It is read by FindRewind (held semantics, never exact) and released by DropRewind, Invalidate, Commit staleness, Acquire staleness, the idle release and held-room eviction (it goes first). It replaces an older previous point, with credit.
- Deferred rows (time to first token): without a disk, a rewind point's completed rows are copied in Commit, before `slot.Commit()` (CompleteRewindRows).
  - The arenas are created there when the boundary staged nothing.
  - A failure refunds the admitted reservation, and the arenas are handed off before any step that can throw.
  - `host_bytes` and `captured_bytes` count the rows once they are copied.
  - The staleness check runs first.
- r6 `ms=131` against `copy_ms=32`: inferred to be pinned-arena allocation in `snapshot_pool->Take` (about 12 new 64 MiB arenas beyond the 3 warmed). `alloc_ms` and `allocated_bytes` are now logged on `rewind_captured` and `rewind_rows_copied` to confirm.
- Warm-up without a disk now pools three short captures.
- Not done: running the deferred copy asynchronously on the snapshot thread. The slot is returned to admission at Commit, so a copy after Commit would race the next request's reset or restore of that slot. Doing it safely needs either the lent-row (Observe) path, which makes a reset host-copy the rows first, or a SlotHold that delays the next request just as much. The synchronous copy at Commit still stalls batch peers for about 32 ms once the arenas are pooled.
- New test DeferredRewindRowsEdgeCases covers: Invalidate with rows pending, a refused deferred copy with its reservation returned, and a held capture in the same request beside a kept point. StableBoundaryRewindServesADivergentTail now also asserts `point=held tokens=184` and runs with a small held room.
- No test without a private state: FakeAdapter (tests/cache) always has one.

**Window4 functional failures (static fixes, not built or tested).**
- **UD-Q4 cache-edits run 2, r14/r15.** The usable queued learned 2504 (39851) was mid-write.
  - The writer drops each host piece's owner as it reads it, so the capture's weak references expired and it became unrestorable mid-write. PendingPublication then also did not wait (its `best` > 0).
  - Fix part 1: a queued capture now holds its restore pieces strongly from Persist until CompletedLocked (`HoldRestorePieces` / `ReleaseRestorePieces`), so it stays restorable until it publishes.
  - Fix part 2: PendingPublication counts a queued point only when Acquire would take it (the shared `Reached(found)`).
  - In run 1 the same r14 restored the 2504 capture (`point=queued`).
- **c03 disk-spacing run 1.** The first turn's 2444 spacing write (50900) was replaced by r75's 6276 capture through the queue's redundancy rule. 2444 extends the still-pending learned 2252, so it is not that conversation's first pending boundary.
  - Window3 published 2444 before r75. Here the queue was about six writes behind (each yielding about 490 ms to model work), because requests restored from queued writes instead of waiting. A waiting exact retry used to set `hurry`, so the writer stopped yielding and the queue drained.
  - Fix: a queued restore of an exact retry now sets `hurry` as the wait did.
  - This is a timing effect of the queue's policy (src/cache/streaming.cpp, not changed). It needs the GPU rerun to confirm.
- No CPU tests for these two: the race needs the writer gated after it reads host pieces but before completion, and the test writer reads lent shared chunks before private host pieces. The backlog case is timing-dependent.
- Build after window4: `component_text_cache_test` passes, both with every case alone and with all cases in one process. `text_model_runner_test` passes, and clang-format is clean.
- The hurry on a queued restore now applies to every queued restore, not only exact retries. The c03 disk-spacing failure reproduced in 2 of 3 runs. In window3 the preceding requests waited 64–144 ms for publication while the model was idle, so the writer did not yield. Now they restore from the queued payload at once and model work continues, so the writer yields about 490 ms per write. Hurrying the restored write (and the writes queued before it) for up to 2 s restores the old drain pace.
- Test fix: the small held room in StableBoundaryRewindServesADivergentTail is 1 MiB. The test's 4-row chunks pad to a page each, so a point takes seven 64 KiB arenas, which is more than a quarter of 1 MiB but within the total.
- Round-3 re-review fixes (built, CPU tests pass):
  - (A) A queued capture now holds only its host-arena owners strongly. Lent rows stay weak, so the writer still drops them once read. A capture whose rows are gone is not restorable (`RestorableNow`) and is waited for.
  - (B) The hurry is set only when none is marked or the mark has expired, never renewed for the same write, and never displacing a waiting retry's.
  - (C) `Reached(found, prompt_tokens, whole)` applies the restore loop's filters, as FindRewind's `floor` does.
  - Nit: a restore from `previous` counts as held (`from_held`), so it does not set `rewind_wanted`.

**Window5 follow-up (static edits; waiting for the window to end before building).**
- **MTP r6 `rewind_refused arena_budget` at commit.** The rows' copy was admitted on its own at commit and packed into separate arenas, which takes about one more 64 MiB arena than one copy of the whole point. MTP points (1,026 MB) sit next to the 1 GiB rewind room.
  - Fix: CaptureRewind admits the point at its boundary as if copied whole (`PackedArenaBytes` of all host pieces) and reserves the rows' share in the same charge (`deferred_reserved`).
  - CompleteRewindRows uses the reservation, returns what it does not need, and takes at most one more arena (packing-order variance) regardless of the budget. Anything beyond that must fit the budget.
  - Pooled free arenas never counted against the rewind room (`rewind_arena_bytes` counts only points). The 9 warmed arenas were not the cause.
- **Private-state arena allocation before the first token (alloc_ms ≈ 17.7).** The kept points hold the arenas the pool had free.
  - Fix: after each commit-time row copy, `PoolShortCaptureArenas` keeps one short capture's arenas free in the pool (pinning only missing ones, after the request's tokens).
  - The warm-up is back to one set (4 arenas instead of 9).
- **StableRewind skips stable boundaries below 64 tokens** (`kUncoveredCaptureTokens`). The first 13-token request captured a rewind point at 4 tokens before its first token (4.5 ms). Such prompts keep their held prompt end after the first token instead.
- **Remaining ~5 ms on r7/r9 after alloc and copy:** consistent with the engine-only d32K pp gap already in KNOWHOW (GDN prefill codegen, about 8 ms per 2048-token pass), not the cache.
- **E2, first request +46 ms:** besides the 4.5 ms capture, the cache path does nothing first-use. Arenas are warmed (alloc_ms 0.005), the index and trimmer start at load, and Acquire's work is the same as later. The other ~40 ms comes before any cache event, so it is engine or runner first use.
- **Tests:**
  - New: an MTP-like budget (rewind room = the whole point's arenas, 384 KiB) admits the rows at commit.
  - The refused case now refuses at the boundary, with nothing left charged.

## Windows 4-6 (2026-12-01): verify-path ports, cache rounds 3-4, wide undo, EXL3 follow-ups

Full tables are in docs/GFX1151-KNOWHOW.md under "FN-F window 4", "FN-F window 5" and "FN-F window 6".

**Window 4.** The synced fnf (cache round 1/2, FN-G cell rule) showed four problems:
- **single-ar d32K pp −2.9 %:** the boundary rewind capture sat before the first token.
- **r8 missed:** the per-point cap in KeepSuperseded.
- **Functional failures:**
  - c03 disk-spacing, 2/3 runs: the queue backlog superseded the first write once cache fix (0) removed the wait/hurry.
  - UD-Q4 cache-edits, 1/3: a queued learned capture became unrestorable mid-write.
- **E3 decode profile:** the batch-path parts of upstream #1321/#1459 were missing:
  - the wave32 MoE split;
  - hc_down routing;
  - HC Q8 fusion and q8t reuse;
  - padding memsets;
  - wide-verification RestoreGdnState rebuilds.

**Window 5.** Fixes for the above: the verify-path ports, GDN wide segments storing their end state with a fused commit, and cache round 3. Results:
- Functional 3/3 on both models.
- Prefill bits identical to cand under the oracle test.
- multi-ar +0.2 / +0.6 / +1.3 % against upstream.
- Remaining: single-ar d32K −2.0 % (allocation in the boundary capture), MTP r8 miss (arena packing at commit), first request +46 ms.

**Window 6.** Every matched metric is at or above upstream except two: MTP mixed d32K at −0.9 % (one draft fewer, a draft-head difference, inconclusive) and the first request after load at +30 ms.
- Wide verification:
  - a full-accept pass commits nothing;
  - a cancelled or failed pass is undone exactly (AR and KVarN), with a test.
- EXL3 c03:
  - batch Q8 reuse;
  - the shared index_qk_proj projection plus the fused tail;
  - c03 hashes identical, served shorts equal or slightly ahead.
- EXL3 IndexerDecodeFused itself is not applicable. EXL3 indexers are trellis projections, not SmallGemmStable, so the variant was replaced by the shared projection.

**Pending (window 7, held for the coordinator's "go"):**
- Model::WarmUp at load (first-request cost);
- WideVerificationCancel test fix rerun;
- session_test default and --draft-vocab-only (CheckWarmUp, CheckWarmUpRelease);
- first-request timing for UD-Q4 and the c03 production config.

**Outside FN-F:** exl3_quant_tools_test fails in fnc-all too. The HC capture tool anchors on old source; the coordinator owns the fix.

**Window 7 (16:19–16:41):**
- Load-time `Model::WarmUp` removes the first-request cost:
  - UD-Q4 first ttft is 95 ms against upstream's 114;
  - c03 production first ttft is 215 ms against 467 before;
  - it adds 250 ms to load.
- WideVerificationCancel passes for AR and KVarN.
- EXL3 expert overlap at 3-row verifies: unique/slots 0.63. A grouped EXL3 routed path is the next candidate, with an upper bound of about 11 % of c03 MTP decode.
