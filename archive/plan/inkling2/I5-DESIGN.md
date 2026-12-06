# I5 design: KVarN for Inkling's global K/V

Brief: [I5-BRIEF.md](I5-BRIEF.md). Notes: [I5-NOTES.md](I5-NOTES.md).
Background: [I2-DESIGN.md](I2-DESIGN.md), [I6A-DESIGN.md](I6A-DESIGN.md),
[I4-AUDIT.md](I4-AUDIT.md), [docs/KV-CACHE.md](../../docs/KV-CACHE.md#inkling-2-mini),
`src/core/hip/kvarn_layout.hpp`, `kvarn_checkpoint.hpp`,
`detail/kvarn_device.hpp`.

Written before the code. Scope: Inkling only. `--kv-cache-type
kvarn-k4v2|kvarn-k4v4|kvarn-k6v6` compresses the 16 global K/V streams of
the 8 global visits. The 80 window rings stay FP16 (1,024 + ubatch rows
each, fixed size). The DSpark drafter's global layer stays FP16 too (§8,
D-I5-2). The default stays `fp16` until I8 measures quality.

## 1. Inkling attention against Qwen KVarN

| | Qwen3.8-27B / Flash-Next KVarN | Inkling global visit |
| --- | --- | --- |
| head_dim, KV heads, query heads | 256, 4 (27B), 24 | 128, 8, 24 (GQA 3) |
| K before the cache | RMS-normed, roped | L2-clipped: `k * min(1, qk_clip / |k|)` per head, no RoPE |
| V before the cache | as projected | RMS-normed per head, no gamma: `v * rsqrt(mean(v^2) + eps)` |
| Q | roped | `q * qscale`, L2-clipped like K, times `tau(p) / sqrt(128)`, FP16 |
| score extras | none | content-conditioned relative bias `r . bt[d]` for distance d < 1,024 (16-dim `r`, clipped, times tau) |
| softmax extras | none | a per-token, per-head sink logit in the normaliser (`decode_reduce`) |
| tau | none | `1 + 0.1 ln(max(1, (p + 1) / 8192))`, global visits only, on q and r |
| output | gate (27B) | sigmoid gate, then `attn_output` |
| visits | one per layer | 48 per token; the 12 core layers run 3 times; each visit has its own K/V slot, so the 8 global visits are 8 independent KVarN layers |

What matters for the format:

- **Record width.** Every KVarN record, the shared quantizer tile
  (`KvarnQuantizeTile`) and the CPU oracle work on 256 channels with the
  256-point Hadamard. Inkling's KV heads are 128 wide. A record holds a **KV
  head pair** (heads 2p and 2p+1, channels 256p..256p+255 of the 1,024-wide
  row): 4 records per group per visit. The pair is rotated by the same
  normalised 256-point Hadamard (`Fwht256 * 1/16`), so encode, records and
  quantizer are byte-for-byte the shared ones, and the CPU oracle
  (`tests/support/kvarn_fake_quant.hpp`, `heads = 4, dim = 256`) is the
  reference. Mixing two heads in one rotation is exact for attention: with
  `x = [q; 0]` (head 2p) or `[0; q]` (head 2p+1), `(Hx/16) . (H[k0;k1]/16) =
  q . k_half`, and `H (sum p v~) / 16` gives `[o0; o1]`, of which the head's
  half is kept. Cost: the quantized dot products and V sums are 256 wide
  for a 128-wide head (2x the FMAs of a per-head record); bytes are the same.
  Per-head 128-point records would need a second quantizer tile and a second
  oracle (not "unchanged"), so they are not taken.
- **Clip and RMS norm** happen before the row is stored, so they are part of
  the FP16 rows KVarN quantizes. V rows have RMS 1 per head and K rows
  norm <= 22.6: the pair statistics are well balanced.
- **Relative bias, sink, tau** do not touch K/V: the bias depends on the
  distance only and is added to every score, quantized or not; the sink
  stays in `decode_reduce`; tau scales q and r before the score.
- **Group and boundary rules** are the shared ones: 128-token groups, group
  0 (the sink, positions 0..127) FP16 forever, the FP16 tail ring of 256
  positions (`KvarnFp16Row`), a query at position p reads
  `KvarnReadGroups(p)` quantized groups (position only), `PlanKvarnPass` /
  `PlanKvarnPrefill` validate rewinds into the ring, and checkpoints hold
  `KvarnRowsAt` / restore `KvarnRestoredTail`.
- **One rule is Flash-Next's, not 27B's:** a group is quantized as soon as
  its last row is written (27B quantizes it lazily at the start of the next
  pass). Records are identical either way; this one leaves no lagging group,
  so a checkpoint at any position holds every complete group
  (`KvarnRowsAt(P, P)`) and decode graphs need no host flush.

## 2. Storage per global visit

| Buffer | Shape | Kind |
| --- | --- | --- |
| FP16 plane | K and V, each `[384][1024]` f16 (`kKvarnFp16Tokens`): sink rows 0..127, tail ring rows 128..383 (`KvarnFp16Row`), unrotated (as the FP16 cache stores them) | fixed, 1.5 MiB |
| record region | groups 1, 2, ...: `[group][pair 4][record]`, record `KvarnRecord(vbits, order, kbits)` | demand-mapped (I6a) |

The FP16 rows of the plane are kept **unrotated**: the existing K/V writers
(`k_kvprep`, the prefill writer) store them unchanged, and the sink and tail
are read in the original frame. Rotation happens only on the way into a
record (round to FP16 first, as the writers already did; rotate; round once
more: the numerics of Qwen's `LaunchKvarnWriteRows`) and out of one (dequant
in float, inverse rotation, one FP16 rounding: Qwen's `KvarnPackHeadsKernel`).

Value order: k4v2 and k4v4 channel-major (27B's), k6v6 token-major (the only
6-bit order the quantizer has).

### 2.1 Records on I6a pages

Regions need a row size dividing 2 MiB. Records do not (107,520 B per group
for k4v2), so the record region is declared in **1 KiB sub-rows**
(`row_bytes = 1024`), and a page holds `gpp = floor(2048 / sub_rows_per_group)`
whole groups, the rest of the page unused. Group g (record row r = g - 1)
starts at sub-row `(r / gpp) * 2048 + (r % gpp) * spg`. Every group lies in one
page, so a cache chunk of one record row is always retainable (`Region::Retain`
inside one page), copy-on-write and restore staging work in sub-rows as for
the FP16 rows, and park addresses are unchanged. The kernels address records
the same way (`RecordOffset`).

| Type | record (B) | group, 4 pairs (B) | sub-rows | groups/page | tokens/page | page waste |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| k4v2 | 26,880 | 107,520 | 105 | 19 | 2,432 | 2.6 % |
| k4v4 | 35,072 | 140,288 | 137 | 14 | 1,792 | 6.3 % |
| k6v6 | 51,456 | 205,824 | 201 | 10 | 1,280 | 1.9 % |

### 2.2 Bytes per token, pages, default context

Per token, all 8 global visits (fp16: 16 streams x 2 KiB):

| Type | records only | with page padding | vs fp16 32,768 B |
| --- | ---: | ---: | ---: |
| fp16 | — | 32,768 | 1.00x |
| k4v2 | 6,720 | 6,899 | 4.75x |
| k4v4 | 8,768 | 9,363 | 3.50x |
| k6v6 | 12,864 | 13,108 | 2.50x |

Fixed per session, added: the 8 planes, 12 MiB. Engine-wide, added: a
quantizer staging buffer (32 MiB: 64 rows x 8 tiles x 64 KiB) and the
prefill workspace (§3.2): FP16 K and V of one visit for the prefix being
prefilled, `4 KiB x depth`, grown on demand, one per engine.

Session at full context (fixed 0.79 GiB of rings and conv, plus planes):

| Context | fp16 | k4v2 | k4v4 | k6v6 |
| --- | ---: | ---: | ---: | ---: |
| 32,768 | 1.79 GiB | 1.01 GiB | 1.09 GiB | 1.21 GiB |
| 262,144 | 8.79 GiB | 2.48 GiB | 3.10 GiB | 4.01 GiB |
| 1,048,576 | 32.79 GiB | 7.54 GiB | 9.94 GiB | 13.61 GiB |

Pages: a row block for admission becomes one page of each of the 8 record
regions (`block_rows` = tokens per page above, 8 pages per block instead of
16 per 1,024 tokens). The ledger cap stays "sessions x full context".

Default context (`PlanDefaultContext`): bytes per token are the padded record
bytes plus the prefill workspace (4 KiB per token, once) plus DSpark's FP16
global layer (4 KiB) when attached. k4v2 needs ~10.9 KiB per token for one
session against fp16's 32 KiB, so native 1M fits where fp16 did and with
more sessions.

### 2.3 Checkpoint components and size

Per global visit, instead of two `kAppendRows` K/V streams of 2 KiB rows:

| Component | Kind | Rows / bytes | Position |
| --- | --- | --- | --- |
| records | `kAppendRows`, `row_bytes` = group bytes, one row per chunk | record row r = group r + 1 | `KvarnReadGroups(P)` |
| plane | `kPrivateState`, 1.5 MiB (K then V plane) | valid rows only: sink `[0, min(P,128))`, tail `[max(128, floor128(P)), P)`; every other row zero | P |

A checkpoint at P: records retained in place (pages, no copy), plus 12 MiB
of planes in the private part (172.4 MB -> 185.0 MB). At 32k tokens: fp16
1.25 GB, k4v2 0.40 GB; at 100k: 3.45 GB against 0.86 GB. Restore:
records by mapping or copy (I6a), the planes copied back, and the tail state
`KvarnRestoredTail(P, KvarnRowsAt(P, P))`.

Identity: the component layout version (2, 3, 4 for k4v2, k4v4, k6v6; fp16
stays 1) and the cache identity carry the KV
type (`kv_dtype=kvarn-k4v2` etc., `state_abi` suffix `+kvarn-k4v2`), and the
descriptor's `kv_cache_type`. Checkpoints of different KV types never mix:
different identity bytes (disk catalog and index keys), different
component descriptors.

## 3. Where quantization happens and what reads compressed rows

### 3.1 Writes

| Path | FP16 row | Quantization |
| --- | --- | --- |
| decode / verify (`KvPrep`, graph-captured) | the plane row `KvarnFp16Row(p)` (SlotEntry flag `plane`) | `KvarnFlushRows`: after the rows are written, every row at position q with `q + 1` a group end (>= 256) quantizes that group from the ring (one 512-thread block per pair and K/V; rotate into staging, then `KvarnQuantizeTile`). Position-only, so it is graph-safe. |
| prefill chunk (`AttnPrefill`) | the chunk's rows into the workspace (the unchanged writer) | after the attention, `KvarnQuantizeGroups` quantizes every group that completes inside the chunk from the workspace; `KvarnStoreChunk` copies the sink rows and the last 256 positions into the plane |

Host bookkeeping (`Session::kvarn_tail_`, the shared `KvarnTail`): before
each pass `Session::BackRows` validates it with `PlanKvarnPass` (decode and
verify, at most 64 rows) or `PlanKvarnPrefill`, refuses a lagging group
(cannot happen under the rule of §1), and sets the tail after the pass:
`flushed_end = max(128, floor128(end))`, `written_end = max(written_end,
end)`. The record rows a pass can write are `[g_lo - 1, floor128(end)/128 - 1)`
with `g_lo = max(1, min(flushed_end, floor128(first)) / 128)`: they are backed
(`Region::Ensure`), made private (`PrepareWrite`, copy-on-write of a retained
page) and guarded (`BeforeOverwrite`) before the pass.

Rejected verification rows: a boundary group quantized from draft rows that
are then rejected stays unread (a query reads only groups ending at or before
it) and is quantized again when the frontier passes its end, after a
copy-on-write if a checkpoint kept it.

### 3.2 Reads

| Path | Kernel |
| --- | --- |
| decode, batched decode, verify | `KvarnAttnDecode` (new, SIMT): one 128-thread block per (KV head, split, row), the existing split partition (`row_chunk`, position only). Tiles of at most 128 positions, each in one region: sink and tail from the FP16 plane (q . k in the original frame), quantized groups from records (`score = kcol_t (sum_c (q~_c kscale_c) code_tc + sum_c q~_c kzero_c)`, V summed in the rotated frame as `vcol_c (sum_t (p_t vscale_t) code_tc + sum_t p_t vzero_t)`), relative bias for d < 1,024, online softmax shared by both frames; the rotated V part is turned back (256-point Hadamard in LDS) and the head's half added. Partials in `attn_decode`'s layout, combined by the existing `decode_reduce` (sink, gate). A verification row runs the same block as a decode at its position, so verification equals decode. |
| prefill chunk | `KvarnPack` fills the workspace rows `[0, start)`: sink and tail copied from the plane, groups dequantized and rotated back (Qwen's pack numerics); the unchanged `AttnPrefill` (writer, prologue, `attn_prefill_db`) runs on the workspace (`cap` = its rows). The chunk reads its own rows in FP16 and the prefix as stored, as 27B's prompt chunks do. |
| DSpark verification | the target's verification path above |

Upstream's Inkling attention kernels (`hip/fast.hip`: `attn_decode`,
`attn_decode_rows`, `attn_decode_fused`, `attn_prefill_db`; `hip/kernels.hip`
has no attention) are unchanged; fp16 sessions take exactly the old code.

### 3.3 Exactness rules kept and lost

- Kept: verification row = decode at its position (same kernel, same block
  structure); restore + continuation = the uninterrupted run with the same
  prefill split (records retained bit-exact, planes copied).
- Lost, as for every KVarN model: prefill results depend on where a prompt is
  split (a later chunk reads the earlier chunk's groups quantized). The I8
  cache test compares a restored continuation with an uninterrupted run that
  splits the prefill at the same boundary.
- In-pass checkpoints inside a ubatch are refused for KVarN sessions in this
  item (`CanCaptureInPass` true only at a ubatch end): the tail plane at an
  interior boundary is not kept. The runner then ends a pass at the boundary
  (D-I5-3).

## 4. Kernel plan

This item (correct first, measured in I8):

1. `KvarnFlushRows` / `KvarnQuantizeGroups`: rotate-to-staging + the shared
   `KvarnQuantizeTile`, three instantiations (k4v2/k4v4 channel-major,
   k6v6 token-major).
2. `KvarnPack`: one wave per position and K/V, four pairs; Qwen pack numerics.
3. `KvarnStoreChunk`: row copies.
4. `KvarnAttnDecode`: the SIMT split kernel above.
5. `AttnReduce`: an exported launcher of the existing `decode_reduce`.
6. `k_kvprep`: plane addressing when the slot says so (one line).

Later (I7/I8, optimize-kernel workflow, only if I8 keeps KVarN):

- WMMA scores for quantized tiles (16 tokens x 16 query slots, B from
  dequantized K, as Qwen's `KvarnDecodePartialsKernel`), one block per pair
  instead of per head (halves record reads).
- A fused KVarN prefill attention reading records directly, removing the
  workspace (4 GiB at 1M depth) and its per-chunk pack.
- Fewer flush launches (one per step instead of per visit).

## 5. Cache adapter

- `StateLayout(config, ring_rows, drafter, kv)`: KVarN replaces each global
  visit's K and V components by `kKvarnRecords` and `kKvarnPlane`;
  `Positions(P)` per component; `SessionBytes`, `RestoreRange` follow.
- `BeforeWrite(first, end)`: record rows of §3.1 are guarded; FP16 parts as
  before.
- `CopyRowsOut/In`, `RetainRows`, `RetainsRows`: record rows through the
  region in sub-rows (`SessionStateAccess::Kvarn*`, host code in
  `session_rows.cpp`, shared by the fake engine).
- Plane capture/restore: `SessionStateAccess::KvarnPlaneOut/In` (HIP copies
  in `state_access.cpp`, host copies in the fake), zeroing invalid rows.
- `Validate`: after the pages are placed, the planes written, the frontier
  set, the tail set from `KvarnRestoredTail`.
- `Invalidate` / reset: tail back to `{128, 0}`.

## 6. Options and server

- `kv_cache_type.cpp`: the `inkling2_loop` row takes fp16, kvarn-k4v2,
  kvarn-k4v4, kvarn-k6v6; default fp16.
- `LoadInkling2` takes the resolved type, `Inkling2RunnerOptions::kv_cache_type`,
  `Engine::Create(..., kv)`, `PlanDefaultContext(..., kv)`. DSpark with
  KVarN is allowed (its own layer stays FP16).
- Descriptor: `kv_cache_type`, `kv_layout_version` (1 fp16, 2 KVarN),
  `state_abi` suffix.

## 7. Tests

CPU (this item):

- `inkling2_kvarn_test` (new): geometry (records, sub-rows, groups per
  page, offsets, page counts, bytes per token, default-context inputs), pass
  planning (written record rows, tails, lag refusal, rewind refusal), the
  plane valid-row mask, the option table rows, and encode/decode against the
  CPU oracle: a host encoder built from the oracle's `QuantizeTileCodes`,
  packed as `KvarnQuantizeTile` packs (the layout `qwen_attention_kvarn_ops_test`
  unpacks), decoded by the same `__host__ __device__` element decoders the
  kernels use, equal to the oracle's `FakeQuantize(heads 4, dim 256)` bit for
  bit, for all three types.
- `kv_cache_type_test`: Inkling accepts the three KVarN types, defaults fp16.
- `inkling2_cache_tree_test`: the fake engine gains KVarN sessions (records
  on demand-mapped memfd regions, planes, the tail rule); the existing cases
  run for kvarn-k4v2 as well, plus identity separation (an fp16 and a KVarN
  server on one disk directory find none of each other's checkpoints).

GPU (written now, run in I8; §9).

## 8. Not covered

- DSpark's global layer (1 of 9 global layers, its own attention kernel in
  `hip/dspark.hip`): stays FP16 (D-I5-2).
- Window rings: FP16 by the brief.
- `inkling2_bench`/`oracle` speed of KVarN: I8.

## 9. GPU checks for I8

1. `inkling2_kvarn_ops_test` (new, no model): flush vs host oracle records
   (bit-exact), pack vs host dequant (bit-exact), `KvarnAttnDecode` vs a
   double-precision reference over sink/records/tail with bias, sink and gate
   (tolerance), verify rows = decode rows (bit-exact), for the three types.
2. `inkling2_cache_test --kv-cache-type kvarn-k4v2` (and k4v4, k6v6): restore
   + tail = uninterrupted run with the same split, rewinds, retained pages,
   drafter state.
3. `inkling2_oracle --kv-cache-type ...` on the long dumps, compared with R-A
   (`tests/oracle/compare_dumps.py`): KLD, top-1, greedy agreement per type.
   Decision on the default from this.
4. Server smoke `--kv-cache-type kvarn-k4v2`: text, reasoning, cache suite.
5. Memory at 32k/262k/1M (§2.2), speed (prefill tok/s, decode tok/s at
   8k/32k/100k) against fp16.

## Decision needed

- **D-I5-1. Default KV type.** Recommendation: keep fp16 until I8 check 3;
  then k4v4 if its KLD against R-A stays within 1.5x of fp16's and greedy
  agreement holds on the long dumps (27B and Flash-Next measured small but
  real fidelity losses: Flash-Next K4V4 KL 0.0415 -> 0.0450, top-1 -0.5 pt);
  k4v2 only if k4v4 passes with margin.
- **D-I5-2. DSpark global layer.** Recommendation: FP16 (proposals only;
  4 KiB per token, 11 % of the fp16 global K/V). Compress later only if
  memory binds.
- **D-I5-3. Interior in-pass checkpoints with KVarN.** Refused in this item
  (ends a pass at the boundary instead: about one extra pass per 4,096
  prompt tokens at the 2,048 disk step). Supporting them needs a per-boundary
  snapshot of the plane's valid rows (8 MiB per boundary). Recommendation:
  implement only if I8 shows the extra passes in prefill speed.
- **D-I5-4. Prefill workspace.** 4 KiB x depth, transient, one per engine
  (4 GiB at 1M). Recommendation: accept for I5; the fused KVarN prefill
  attention (§4) removes it if KVarN is kept.
