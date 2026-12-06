# I14 notes

Running notes for [I14-BRIEF.md](I14-BRIEF.md). Branch `ai-tools/port-u4f`,
HEAD `b8a0dbb9` plus uncommitted I14 edits in `src/models/inkling2/hip/fast.hip`
and `tools/bench/inkling2_nvfp4_moe_bench.hip` (I13 works in parallel on
`src/cli/serve/` and the cache code; not touched here). Nothing was run on the
GPU.

## Analysis

Throughput is bound by SIMD cycles, not by wave slots. Per 64-k step a full
128-pair item of `k_gu128` costs about 8 x 1,400 SIMD cycles (WMMA 1,024 per
wave). A partial item of at most 16 pairs had two live waves (about 850
each) and six dead waves. In I12 the dead waves still did the 16 B-fragment
LDS reads and the 8 activation gathers per step (outside `live[t]`, gathers
unconditional by design), about 380 cycles each instead of 170 for the
dequantisation alone. That is about 36 % of a full item. Uniform routing has
59 extra items (315 against 256), which gives about +8 %, matching the
measured 10.08-10.33 ms against 9.375 ms (balanced). `g128_unit` (down)
already had a stage-only loop for dead waves.

After that, about half of a small item is the dequantisation of the
expert's whole 128-row weight tile (plus a 3 MB weight re-read per extra
item). Fewer rows per block, as in the 64- or 32-row variants of the brief, do
not cut it: the same 128 rows per channel group must be dequantised whatever
the token count. Only sharing one dequantised tile across more tokens does.

Rejected without building (reasoned, Fable agrees):
- 64/32-row variants, as separate launches or two small units packed into one
  block: slots are not the constraint, and each extra launch costs a drain of
  about one unit duration (120-170 us), the same order as the gain.
- Dequantising B fragments straight into registers for <= 32-row units:
  lanes 16-31 duplicate lanes 0-15, so 2x dequantisation VALU (about 3,100
  against 2,700 SIMD cycles). It only gains (about 1 %) with a
  `v_permlanex16` half swap, which needs the unprobed "WMMA ignores lanes
  16-31" property.
- LPT order (partial items last): at most a shorter tail (< 1 %), and it
  separates an expert's remainder from its siblings, which read the same
  166 KB weight tiles at the same time today.

Fable consultation (one, model "fable", 2026-11-29): the cost model above
(the dead-wave correction is Fable's), ranking "1. per-live-count loops in
`k_gu128`; 2. 12-wave blocks for items of up to 192 pairs, one launch; the
rest gains little". VGPR edges: <= 192 gives 8 waves/SIMD, <= ~216 gives 7.

## What was built

`src/models/inkling2/hip/fast.hip` (Inkling only: UD-Q4 and our layers 0-19):

1. **`k_gu128`: one k loop per live 16-token tile count** (NTC 2 / 1 / -1),
   as `g128_unit` already had. A padding tile now costs no WMMAs, no LDS
   fragment reads and no gathers. A wave with no live tile only stages
   weights. Each loop loads unconditionally (static `vmcnt`), and a
   `sched_barrier(0)` per 16-k sub-step stops the compiler from hoisting
   reloads into a second register set (without it: 238 / 244 VGPRs, occupancy
   6 / 5). In production (TGN 4) and in the bench.
2. **Token-group count TGN in `k_gu128` and `g128_unit`/`k_g128`** (4 = 8 waves,
   as before; 6 = 12 waves for items of up to 192 pairs), plus `k_items192`,
   which rebuilds the item list from MoeRoute's expert offsets (`goff`): an
   expert of c pairs gets items of `16 * ceil(ceil(c / ceil(c / 192)) / 16)`
   pairs and the rest, so only its last item has a partial tile. Uniform
   routing then has about 256 items again. Waves 8-11 compute only. They also
   issue the weight loads (of rows 0-63 again, `wr & 127`) without storing
   them, so every wave has the same load set and static waits. A compile-time
   "stages or not" per loop copy took 256 VGPRs and spilled. A runtime branch
   around the loads too made the compiler wait for the weight loads before
   the first WMMA (`vmcnt(6)`). The `Ps`/`Pw` epilogue staging is sized
   `32 * TGN`. `constexpr int kMoeTgn = 4` selects production, so TGN 6 runs
   only in the bench until the GPU pass decides. With `kMoeTgn = 6`,
   `MoeGuPrefill` and `MoeDownPrefill` (tile 128) call `k_items192` first.
   It is idempotent and cheap (one 128-thread block). The engine re-routes
   every layer, and the BF16/MXFP8 path never sees the rebuilt list.
3. The dense Q8 `GemmDense` path keeps TGN 4. It gets the same `g128_unit`
   change: the prologue's A loads moved into each loop, so dead tiles skip
   them too. Bytes are still compared in the bench.

Why identical bytes: every output element gets the same dequantised values
and the same WMMA sequence in ascending k on its accumulator. Only which rows
share a block and which dead tiles are skipped change. The epilogue writes
only rows `< n`, as before.

Register use (compiler remarks, `build/b1/i14/remarks.txt`, I12 -> I14):

| Kernel | I12 | I14 TGN 4 (production) | TGN 6 (bench) |
| --- | --- | --- | --- |
| `k_gu128` NVFP4 | 206 (occ 7) | 206 (7) | 204 (7) |
| `k_gu128` Q8 | 208 (7) | 208 (7) | 208 (7) |
| `k_g128` down NVFP4 | 192 (8) | 191 (8) | 191 (8) |
| `k_g128` down Q8 | 196 (7) | 191 (8) | 191 (8) |
| `k_g128` dense Q8 K=2304 / 3072 | 197 (7) / 190 (8) | 191 (8) / 189 (8) | - |

No scratch anywhere. A 12-wave block at 7 to 8 waves/SIMD gives 2 blocks per
WGP (24 waves), the same as 3 x 8 today.

ISA (`build/b1/i14/asm-build.sh`, `isa_seq.py`): in `k_gu128` TGN 4 the
wait before the dequantisation is `vmcnt(16-17)` in the 2-tile loop (as I12)
and `vmcnt(8-9)` in the 1-tile loop. The stage-only loop has no gathers. TGN 6
has the same waits in its loops, and `g128_unit` TGN 6 has `vmcnt(16-17)` /
`vmcnt(8-9)`. The waits before the WMMAs of `g128_unit` TGN 4 are the same as
I12's (its loops are unchanged except for the prologue).

`tools/bench/inkling2_nvfp4_moe_bench.hip`, rewritten:
- The I12 kernels are copied verbatim (renamed `*_i12`) as the reference.
  The I9/I10 candidate kernels are removed (results in KNOWHOW); the
  exhaustive `dq_nv16` check stays.
- Per routing it routes once, then runs and times, NVFP4 and Q8_0:
  - I12 gate/up and down;
  - production (`MoeGuPrefill` / `MoeDownPrefill`);
  - the other TGN (6 when production is 4), including `k_items192` in its
    timed launch.
  Each prints "vs I12 bytes IDENTICAL" or "DIFFER". The output buffers are
  pre-filled with 0xFF, so the written positions are compared too, and the
  per-expert scales are not 1.
- Routings:
  - uniform (the I10/I12 case);
  - balanced;
  - skewed (log-normal popularity, a stand-in for a real routing);
  - edges: 1, 16, 17, 31, 33, 64, 127, two empty experts, and sizes around
    16/32/64/128/192/256/384;
  - small (0-40 pairs per expert);
  - an optional recorded routing (`inkling2_nvfp4_moe_bench [reps]
    [ids.bin]`, raw int32 ids). No real routing was recorded: that needs an
    engine dump hook (engine.cpp, outside I14's files).
- Dense Q8 K=2304/3072 with partial items (17, 5, 106): I12 against
  `GemmDense`.

Binary: `build/b1/i14/bin/inkling2_nvfp4_moe_bench` (built by
`build/b1/i14/bench-build.sh`, same flags as I10, build lock).

## Tests and review

- Build (flock, `build/b1`): `gufo`, `inkling2_bench`, `_bf16_test`,
  `_cache_test`, `_spec_test`, `_oracle`, `_plan_test`, `_policy_test`,
  `_weights_test` build; the bench builds.
- CPU: `inkling2_plan_test` and `inkling2_policy_test` pass.
- `build/b1/checkfmt.sh` (check mode) does not check my two `.hip` files (it
  checks only `.cpp`/`.h`/`.hpp` under `src/` and `tests/`). Its findings are
  in other agents' files (`src/cli/serve/`, `src/cache/`, `tests/cli/`,
  `src/models/inkling2/runner.cpp`,
  `src/models/inkling2/tests/weights_test.cpp`).
- Review round 1 (Claude reviewer): no P0/P1/P2.
  - It checked byte identity per loop variant, the barrier counts (2 * NK per
    unit in every variant and wave), `k_items192` (no empty or oversized
    items, exact cover, fits the arrays, idempotent, never seen by the BF16
    path), the bench's item restore and poison, and that the `*_i12` copies
    equal HEAD after renaming.
  - P3s fixed:
    - `e`, `start` and `n` go through `readfirstlane` in both kernels, so the
      branches around barriers are provably scalar. This also cut VGPRs: the
      table shows the values after it.
    - a comment says the second `k_items192` call is deliberate;
    - the bench header names the i14 build script.
  - Kept: bench lines over 80 columns (not checked: `check-format.py` skips
    `.hip` files and `tools/`); TGN 6's repeated weight loads (L2 hits,
    priced by the GPU pass).
- After the fixes: rebuilt the same targets and the CPU tests pass.
- Re-review (round 2): no P0/P1/P2. Its one P3 (this note's check-format
  wording) is fixed.
- Note for the GPU pass: the shared `build/b1` `gufo` binary also contains
  other agents' uncommitted edits (I13: serve/cache, and edits in
  `src/models/inkling2/{engine,runner,dspark,weights}*`). Attribute engine
  results with that in mind.

## GPU check list (coordinator; no builds during a window)

1. Microbench: `build/b1/i14/bin/inkling2_nvfp4_moe_bench 20` (one run).
   - Every "vs I12 bytes" line must be IDENTICAL: NVFP4 and Q8_0, gate/up and
     down, production and TGN 6, uniform/balanced/skewed/edges/small, and
     dense K=2304/3072. `dq_nv16`: 0 halves differ.
   - Timings to record (I12 reference: uniform gate/up 10.08-10.33 ms,
     balanced 9.375 ms, down 4.889 ms):
     - production (TGN 4) against I12 per routing, gate/up and down;
     - TGN 6 against production.
2. Decision (bytes are identical, so this is speed only; > 2 % rule as I10):
   - Keep the per-live-count `k_gu128` if production is not slower than I12
     on uniform and is faster on skewed/small. Otherwise revert `k_gu128` to
     the I12 body and keep only TGN.
   - If TGN 6 beats production by > 2 % on uniform and skewed (gate/up +
     down together), set `kMoeTgn = 6` in `fast.hip`, rebuild `gufo` and
     the tests, and run steps 3-5 on that build. Otherwise delete TGN 6 and
     `k_items192` (rejected, record in KNOWHOW). If only one of gate/up and
     down wins, split `kMoeTgn` in two (separate constants, no switch).
3. Oracle prefill dumps byte-identical to I12 (`build/b1/pass-20261129i12/num/`):
   - MXFP8: capital f32 R-A; capital, code, korean, math, long1k5 and long9k
     R-A;
   - UD-Q4: capital and code.
4. `inkling2_cache_test` (MXFP8 fp16 + D, k6v6 + D, UD-Q4 fp16 + D) and
   `inkling2_bf16_test`.
5. Engine prefill at 4k / 32k / 100k on the MXFP8 GGUF against I12
   (1,810 / 1,611 / 1,331 tok/s), and UD-Q4 4k / 32k (2,570 / 2,195).
   Decode is not affected (prefill-only kernels).
6. Record every result, kept or rejected, in `docs/GFX1151-KNOWHOW.md` (I14
   section) in the same commit.

## Open decisions

- TGN 6 against TGN 4: by measurement (step 2).
- A recorded real routing for the bench needs a small engine dump hook
  (engine.cpp), not in I14's files.
