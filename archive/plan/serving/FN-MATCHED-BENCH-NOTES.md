# FN-B notes: Flash-Next, ours against upstream main, matched conditions

Brief: `plan/serving/FN-MATCHED-BENCH-BRIEF.md`. Evidence: `build/b1/pass-20261130fnb/`.

## Setup (CPU, 2026-11-30)

- **Upstream main b53be212** in its own worktree `/home/m2on/projects/gufo-up-b53be212` (detached),
  build directory `build/fnb-up/obj`. Same pinned ROCm 10.1 closure and configure line as `build/b1`
  (`tools/docker/pinned_rocm101.py configure-args`: RelWithDebInfo, `-O2 -g`, ROCm 10.1 clang, the patched
  ROCr 10.1, same GCC 16.2 / glibc 2.44), through `build/fnb-up/run.sh` + `configure.py` + `env.sh`, built
  under `flock build/b1/.build.lock`. Upstream-only inputs that the closure lacks:
  - Rust 1.88.0 (upstream's `rust-toolchain.toml`) installed with rustup into `build/fnb-up/rust`, crates
    fetched once with network (`cargo fetch --locked`), then built offline.
  - libopus: the closure's `libopus-1.6.1` store path through a hand-written `build/fnb-up/pc/opus.pc`
    (link only; the Rust crate declares the ABI).
  - XRT (NPU) is absent: local build patch `build/fnb-up/xrt-skip.patch` builds without the
    `gufo_npu_xrt` module (loaded only on first NPU use; Flash-Next never uses the NPU).
  - The Loom embedding extension (downloads and builds IREE from GitHub) is left out with
    `-DGUFO_EXTENSIONS=<all but loom>`.
  - `BUILD_TESTING=OFF` (so the Rust components use the shipped `relwithdebinfo` profile, not the
    assertion-checked one); C++/HIP flags identical to `build/b1`.
  - Binary sha256 `223af60c…` (`bin/up/gufo`).
- **Ours**: `runtime-20261130a/gufo` sha256 `d9ed631e…` = `build/b1/obj/gufo` at 4105c4b1 (`bin/ours/gufo`;
  its embedded revision string reads a81c0f93, a stale CMake cache value).
- **Weights**: the UD-Q4_K_XL GGUF directory had been emptied; re-downloaded from
  unsloth/Qwen3.8-Flash-Next-GGUF @38bb39ee (upstream's identity), all five files match `SHA256SUMS`
  (four target shards + `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`). EXL3 `flash-next-exl3-gufo-c03`
  for the ours-only part.
- **Settings**: upstream's `bench.json` (b53be212) cut to the requested rows (`bench-fnb.json`):
  `gufo serve --sessions 1|C llm --context 133760 (single) | 4096 (multi) --think off
  --max-pending-per-client 8`, greedy, seed 1, MTP `--speculative mtp --mtp-model <shared Q8_0>`.
  Driver `tools/bench/model-bench.py` (ours; differs from upstream's only in doc paths and Windows
  handling), each server in the pinned GPU container on the host network through `bin/gufo-docker.py`
  (production's memlock/io_uring flags on both).
  Options only ours has, all at their defaults: `--kv-cache-type fp16`, `--recurrent-state fp32`,
  `--hc-mode fp16`, no abliteration/logit-bias profiles, `--han-scale 1`, `--typical-acceptance off`,
  `--loop-guard off`, `--kv-pool-bytes 0`. Drafting: ours `--draft-tokens 7` adaptive (min 1);
  upstream ignores these options (each model sets its draft length). Upstream's `--cache-ram-bytes`
  is at its default (auto); ours has no such option. Prefill chunking: ours `--prefill-chunk 512`
  (only matters beside active decoders), upstream splits by layers.

## Window

See `window1.sh` / `window1.log`.

Window 1, 2026-11-30 10:15-11:12 KST (`window1.log`; `host_preflight.sh` OK; production stopped and
restored by the EXIT trap, run `3a064b04e046`, ready). Page cache dropped before every server start.
Order up, ours, up, ours per metric. Every number, both alternations, is in
`docs/GFX1151-KNOWHOW.md` "2026-11-30 Flash-Next against upstream main". Per-request rows:
`python3 sum_single.py single-ar sar-up1 sar-ours1 sar-up2 sar-ours2` and `served.jsonl`.

Harness incidents:
- The first served-path run (srv-*) failed on both builds: 127.0.0.1:18741 is held by an unrelated
  long-running `r11_proxy.py`, so gufo could not bind and the client got that proxy's 502. Rerun as
  srv2-* on port 18761.
- multi-ar on ours fails at its first point both without and with `--cache-disk` (see KNOWHOW). This
  is a cache-architecture difference: there is no RAM checkpoint tier, so an exact-repeat prompt is
  re-prefilled.

## Losses (> 5 % and 10 ms, both alternations)

| Metric | Upstream | Ours | Gain |
|---|---:|---:|---:|
| AR tg128 d0 / d32K / d128K (tok/s) | 31.1 / 31.0 / 30.6 | 28.9 / 28.8 / 28.4 | -7.1 / -7.3 / -7.1 % |
| AR pp2048 d32K / d128K (tok/s) | 1674 / 1496 | 1531 / 1403 | -9 / -6 % |
| MTP pp2048 d32K (tok/s) | 1621 | 1463 | -10 % |
| MTP tg repetitive d32K (tok/s) | 157.0 | 146.6 | -6.6 % |
| Served short decode (tok/s) | 45.4 / 75.8 / 39.6 | 42.0 / 67.8 / 37.0 | -7.6 / -10.6 / -6.6 % |
| Served 116,803-token prefill / decode (tok/s) | 1742 / 49.8 | 1590 / 45.4 | -8.7 / -8.8 % |
| Loading, cold (s) | 21 | 66 | -68 % |

Not losses (under 5 %): AR pp2048 at d0 (-3.6 / -4.2 %); MTP mixed tg at d0 and d32K (-4.3 / -4.8 %,
borderline, different draft counts); MTP repetitive at d0 (-1.9 %).

## Causes (profile diff + code check)

- **Decode, -7 % at every depth.** Upstream work we do not have:
  - #1459 (524c5bd0): fused GDN decode, router, indexer, chained/non-temporal GDN state writes,
    the mixer warming the next projection, `mul_mat_vec_q8_ahead`. It builds on #894 (eb1d52e6),
    fused HC Q8 mixer, which we rejected earlier.
  - #1433 (f0733481): MALL weight prefetch on a side stream, plus #1453.
  - #1048 / #1107: decode shared-expert overlap.

  Upstream's own steps add up to about 8 %. Separately, our decode `AttentionKernel` takes twice as
  long (paged-KV `KvRow` and KVarN template branches added by our b75a0051 / b17b5868).
- **Prefill at d0, -4 %.** Missing #895 (fused GDN prefill: 137 vs 293 traced ms) and #890 (routed
  pair/down kernels). Our dense F16 GEMMs take 10 % more traced time, and prefill attention 31 % more.
- **Prefill at depth, -6 to -10 %.** Our `WmmaCausalAttentionKernel` is slower (same suspects: block
  table and KVarN branches; upstream left this kernel untouched in this period). Long prompts also run
  in 4,096-row chunks against upstream's wide passes (#1265, #933): -8.7 % on the 116,803-token prompt.
- **Loading.** Not diagnosed yet (66 s against 21 s, UD-Q4).

## Plan (user, 2026-11-30: at least as fast as upstream on every metric). Not started yet.

Each item: implement, separate Claude reviewer, fix, re-review; CPU builds and unit tests only. Then
one combined GPU window, A B A B against b53be212 on the affected metrics. No production install.

1. Attention: profile `WmmaCausalAttentionKernel` and decode `AttentionKernel` registers and occupancy
   in both builds. Specialise the fp16 / contiguous-KV path (no block-table lookups or KVarN branches
   at compile time) when the pool is off; keep the paged path for production. Targets: depth prefill
   and part of decode.
2. Prefill GDN: re-port #895 fused `GdnPrefillKernel` (the user now accepts non-bit-exact output if
   quality passes; run the quality and cache checks).
3. Prefill routed experts: port #890 `RoutedPairF16` / `RoutedDownF16`; look at the dense F16 tile
   choice and the grouped rasters of #933.
4. Long prefill: wide lone passes (#1265 / #933) on transient scratch.
5. Decode: port #1048 / #1107 overlap, #1433 + #1453 prefetch, then #894 and the #1459 pieces in
   order (router, GDN fused/chained, `q8_ahead`, mixer warming). This is the largest and riskiest
   part: our runtime diverged (EXL3, KVarN, paged KV, HC); the deferred GDN state must keep
   rollback, snapshot and checkpoint behaviour.
6. MTP draft length: upstream's per-model limit (up to 15 accepted on repetitive text) against our
   fixed 7.
7. Loading: find the 45 s.
8. Multi-user: give repeated prompts a RAM prompt-end checkpoint (or let the lookup use the queued
   frontier capture), so the matched multi-ar method can run on ours; then measure C1/C2/C4.
