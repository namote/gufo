# I5 notes

Running notes for [I5-BRIEF.md](I5-BRIEF.md); the design is
[I5-DESIGN.md](I5-DESIGN.md).

## 2026-11-29

- Read: PLAN §3 I5, I2-DESIGN, I6A-DESIGN/NOTES, I4-AUDIT, docs/KV-CACHE.md
  (Inkling section; it has no KVarN part), GFX1151-KNOWHOW (KVarN, K4V4, K6V6,
  C6 rewind checks, Flash-Next shared pool, c03 K4V4 quality), the shared
  KVarN headers (`kvarn_layout.hpp`, `kvarn_checkpoint.hpp`,
  `detail/kvarn_device.hpp`), Qwen's `attention_kvarn.hip` (write rows, flush,
  pack), `qwen_attention_kvarn_ops_test` (record unpacking), the CPU oracle
  `tests/support/kvarn_fake_quant.hpp`, Flash-Next's continuation layout.
- Findings that shaped the design:
  - Every KVarN record, the quantizer tile and the oracle are 256 channels
    wide; Inkling heads are 128. A record holds a KV-head pair (channels
    256p..), rotated by the same 256-point Hadamard: format, quantizer and
    oracle unchanged. Attention rotates q into the pair frame ([q;0] or
    [0;q]) and takes the head's half of the rotated-back V sum.
  - Group records do not divide 2 MiB, and I6a regions demand-map only rows
    that divide a page. Records are declared in 1 KiB sub-rows and each page
    holds whole groups (19/14/10), so a one-group chunk is always retainable
    and copy-on-write, restore staging and park addresses need no change in
    `src/ext`.
  - FP16 sink and tail rows are kept unrotated in a 384-row plane, so the
    existing K/V writers (`k_kvprep`, the prefill writer) store them
    unchanged (one line: the plane's row mapping in `k_kvprep`).
  - Flash-Next's group-end rule (quantize when the last row is written)
    instead of 27B's lazy flush: no lagging group, so checkpoints at any
    position hold every complete group and decode graphs need no host flush.
  - The DSpark global layer stays FP16 (its own attention kernel; D-I5-2).
  - With KVarN a prefill depends on its split (as on 27B); the GPU cache test
    compares restores with the same split.
- Parallel agent I6b owns `src/cache`, `scratch_arena*`,
  `component_text_cache*`: not touched. Shared files edited:
  `src/cli/kv_cache_type.cpp` (the Inkling row), `inference_backend.{hpp,cpp}`
  (`LoadInkling2` takes the resolved type), docs.

### Files

New: `src/models/inkling2/kvarn_layout.hpp` (geometry, pass planning,
tails, plane rows), `kvarn_record.hpp` (element readers, host and device),
`hip/kvarn.{hpp,hip}` (flush/quantize, pack, store, decode attention),
`tests/kvarn_test.cpp` (CPU), `tests/kvarn_host.hpp` (host encoder),
`tests/kvarn/kvarn_ops_test.cpp` (GPU, I8).

Changed (Inkling): `engine.{hpp,cpp}` (KV type, state declaration, sessions,
KVarN prefill and decode paths, block geometry), `session_rows.cpp`
(`BackRows(first, end, prefill)` plans the pass, backs and makes private the
record rows, moves the tail; record copies/retention), `state_layout.{hpp,cpp}`
(kKvarnRecords/kKvarnPlane components, positions, plane mask),
`state_access.cpp` (plane copies), `cache_adapter.cpp` (record rows, planes,
tail on restore, metadata kv_type), `descriptor.hpp` (ABI, identity line,
descriptor), `runner.{hpp,cpp}` (option, identity, row blocks, default
context), `state_budget.{hpp,cpp}` (block rows), `hip/fast.{hpp,hip}`
(SlotEntry `plane`/`rec`, plane rows in `k_kvprep`, `AttnReduce`),
`CMakeLists.txt`, the fake engine and tests, `cache_test.cpp` and
`oracle.cpp` (`--kv-cache-type`).

Shared: `src/cli/kv_cache_type.cpp`, `tests/cli/kv_cache_type_test.cpp`,
`src/cli/serve/inference_backend.{hpp,cpp}` (Inkling branch only), README,
docs/SERVER.md, docs/KV-CACHE.md.

Flash-Next / 27B: no KVarN header, kernel or Qwen file edited; the shared
KVarN headers are only included.

### Build and CPU tests (b1)

- `build/b1/build.sh gufo inkling2_cache_test inkling2_oracle
  inkling2_kvarn_ops_test inkling2_spec_test inkling2_bench
  inkling2_kvarn_test inkling2_cache_tree_test kv_cache_type_test`: builds,
  no new warnings in this item's files.
- `build/b1/build.sh --run .../inkling2_kvarn_test`: OK. Geometry (6,899 /
  9,363 / 13,108 B per token), passes and tails, plane rows and mask, layout,
  identity, option names; round trip: element decoders bit-exact with the
  oracle's dequantized tiles, kernel-side readers equal, back-rotation within
  one FP16 step of the oracle's FakeQuantize. Relative RMS error on random
  Gaussian rows: k4v2 K 0.098 V 0.543, k4v4 K 0.098 V 0.108, k6v6 K 0.023
  V 0.026.
- `kv_cache_type_test`: passed (Inkling case added).
- `inkling2_state_memory_test`, `inkling2_descriptor_test`: OK.
- `inkling2_cache_tree_test`: OK (about 130 s after review). The fp16 suite unchanged, then
  the same cases with kvarn-k4v2 (in-pass case at an interior boundary
  skipped by D-I5-3), `KvarnTailsAtGroupEnds`, `KvTypesNeverMix`. KVarN
  disk restore of 1,500 tokens: 192,792,640 bytes (private 184,191,040 +
  records 8,601,600; fp16 220,760,128). Rewind point at 30,106 tokens: 104
  pages kept, 0 copied.
- Mutation check: skipping the plane restore in `Validate` → 43 failures.
- Kernel resources (`check-kernel-resources.py /build/obj/gufo --report`):
  no KVarN kernel uses scratch; the two Inkling kernels over budget in b1
  (`attn_prefill_db<8,32>`, `conv_state_k`) are the pre-existing ones.
- `build/b1/checkfmt.sh`: PASS after clang-format of this item's files only.

### GPU checks for I8 (built, not run)

1. `inkling2_kvarn_ops_test` (no model): quantizer vs host encoder byte for
   byte, pack bit-exact, store, attention vs a double reference (2e-3 of the
   largest output), verification rows = decode rows bit for bit; all three
   types (`--type` for one).
2. `inkling2_cache_test --model <gguf> --ids <ids.bin> --kv-cache-type
   kvarn-k4v2` (then k4v4, k6v6; with `--dspark` on UD-Q4_K_XL): KVarN
   restores against the same split, capture/restore, layered prefill,
   retained pages (records in one-group chunks).
3. `inkling2_oracle --model <gguf> --ids <long dump ids> --kv-cache-type
   <type> --out <dump>` and with `--single` (the decode path), each compared
   with R-A by `tests/oracle/compare_dumps.py`: KLD, top-1, greedy; decide
   D-I5-1 from it.
4. `gufo serve llm --model <gguf> --kv-cache-type kvarn-k4v2`: load log
   (`event=inkling2_state_memory ... kv_cache_type=kvarn-k4v2 pages_per_block=8
   block_rows=2432`), text/reasoning smoke, the functional `cache` and
   `long-context` suites.
5. Memory at 32k/262k/1M and speed (prefill, decode at 8k/32k/100k) against
   fp16 (design §2.2 numbers).

### Review 1 (separate Claude reviewer) and fixes

- P0: `Session::PrepareRestore` staged record regions in positions, not
  sub-rows, so `FinishLoad` dropped restored record pages for k4v4/k6v6
  (and kept stale ones for k4v2). Fixed: record regions stage
  `KvarnSubRowsFor(KvarnRecordRows(rows))`, and whole pages when the last
  record fills its page (so it is mapped, not copied). Test gap closed:
  `KvarnTailsAtGroupEnds` up to 3,500 positions and the restore, disk, rewind
  and deep-rewind cases now run for k4v4 and k6v6 too. Reintroducing the bug:
  18 failures.
- P1: `inkling2_cache_test` section 4 used interior in-pass boundaries, which
  KVarN refuses (D-I5-3). Fixed: {U, 2U} for KVarN plus a refusal check.
- P2 kept: the tail moves in `BackRows` before the pass; a failed pass needs a
  reset, as the fp16 conv state already does (confirm in the I8 server smoke).
  Workspace outside the ledger (D-I5-4).
- P3 fixed: design numbers (9,363 / 13,108 B per token, 185.0 MB private),
  layout versions named; `kvarn_ops_test` now crosses a k4v2 page (p0 2,800),
  checks both planes in the store check, no unsigned wrap.
- After the fixes: rebuilt `gufo inkling2_cache_test inkling2_oracle
  inkling2_kvarn_ops_test inkling2_kvarn_test inkling2_cache_tree_test
  inkling2_state_memory_test inkling2_descriptor_test kv_cache_type_test`;
  all CPU tests OK; checkfmt PASS; check-docs PASS.
- Re-review: no P0/P1 left.
