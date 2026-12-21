# MTP and speculative decoding

Citations name the heading in
[docs/GFX1151-KNOWHOW.md](../../../../docs/GFX1151-KNOWHOW.md) (abbreviated)
and its date.

## What bounds it

- **MTP is host- and driver-latency bound** (many small launches, syncs,
  pinned copies), so it is the first metric hurt by host state: fragmentation
  cost about +35 ms per cycle while PP and AR did not move ("Upstream U6",
  2026-11-09). Preflight before every MTP timing.
- **Split traces per pass**: prompt catch-up, draft passes and verify passes,
  each with time and launches ("Qwen4 trace comparison", 2026-12-05). The Qwen4
  catch-up ran 2787 launches against upstream's 261 because a batch route
  was gated on another model's dims.
- **Audit LDS reservation, not only spills**: dynamic indexing of descriptors
  reserved 40960 B per one-wave block at widths 2/3/4/8; RoutedGemv was 74.34 %
  of the MTP span and the fix took MTP 17.05 -> 46.70 tok/s ("TG/MTP routed and
  HC optimization", 2026-11-02).
- **MTP costs prefill**: PP2048 1460.97 -> 1370.97 with MTP on (about 6-7 %)
  ("c03 혼합 MTP 최종 생성 속도", 2026-11-07). Report it beside the decode gain.

## Policy and cost tables

- **Count computed-then-dropped drafts.** Ours computed 114 drafts per rep for 97
  verified (the confidence rule drops a draft after computing it); upstream
  101 for 100, deciding before drafting. About 0.9 % of decode ("Qwen4 long
  prompts, code-object loads and draft passes", 2026-12-05). Rule variants that
  avoid the drops were slower in this engine (71.51-78.94 against 79.42-80.91
  tok/s: "trace comparison").
- **Confidence gates do not transfer between engines**: a candidate-softmax
  confidence overestimates against a full-vocabulary one ("trace comparison").
- **Re-audit cost tables after a model or pack change** and do not extrapolate
  far beyond measured depths: a new audit was 7-28 % cheaper in every cell; the
  old extrapolation priced C1 w1 at 1.4x and C4 w1 at 1.9x the measured cost
  ("political-sensitivity direction", MTP cycle-cost table entry, 2026-11-11). A
  borrowed table is a TEMPORARY entry ("Qwen4 decode and MTP imports",
  2026-12-05).
- **Qualify controllers on ordinary and perfect-acceptance prompts**, greedy
  and sampled, C1 and concurrent: a greedy gain (8.9-10.4 % C1) did not
  qualify sampled policy; a global sampled retune helped code and hurt thinking
  ("Other: Qwen3.8-Flash-Next", MTP/serving policy). Compare completed-token
  rates; acceptance fractions depend on draft width (previous skill text).
- **Under concurrency a draft policy should draft fewer tokens per round and
  still never lose**: 1.5 tokens per round at C8 against 2.0-2.2 at C1, and C8
  aggregate 114.3-114.9 with speculation against 107.6 without ("Inkling I9
  speed", 2026-11-29).
- **Report neural and lookup acceptance separately**: 111 / 111 deep acceptance
  was 101 lookup and 10 neural ("All 200 HC matrices calibrated from BF16",
  2026-11-08).

## Verification

- **A wide verify that reaches the same tokens in fewer cycles** is a large
  win at depth and neutral at d0: d32K +14 % (10 against 17 cycles, same hash)
  ("Upstream U7", 2026-11-09).
- **Batch the whole draft transformer body**, not only the vocabulary head;
  keep each request's KV, recurrence, acceptance and RNG state independent
  (previous skill text).
- **A mixed cohort must not take a different route than serial**: when the
  kv-only route ran only for a fully kv-only cohort, serial and batched
  snapshots differed in 2-124 B of dead state ("Upstream U5", 2026-11-09).
- **Recurrent state across verification**: chaining GDN state and storing the
  wide-verify end state directly removed `RestoreGdnStateKernel` (468 launches
  / 21.5 ms over a d32768 MTP decode trace); 5 launches / 10.6 ms of wide
  commit remained ("FN-F window 4/5", 2026-12-01). Restore buffers sized below the real
  layer count fell back to per-layer launches silently (`kMax` 32 for 36 GDN
  layers: "FN-F static diagnosis").
- Do not chain drafts on the device when the host must decide stop, lookup and
  EOS each step ("Flash-Next B2", 2026-11-07).
- Verify rewind across a quantization-group boundary is byte-identical to a
  cold AR replay (10 / 10, 14 / 14) ("Upstream C6 KVarN rewind", 2026-11-10).

## Acceptance rules

- **Typical acceptance** helps sampled answer-heavy output (+4.3 to +28.4 % on
  17 / 18 requests: "Upstream U6") and does nothing on thought-heavy output
  ("Inkling 2 Mini combined pass", 2026-11-29). Unguarded it looped (3 / 4);
  keep it exact inside thinking and refuse drafts that complete a repeated
  n-gram ("Flash-Next quality versus Kyojin", 2026-11-10; guards in
  "political-sensitivity direction", V3-2 entry).
- A faster draft copy may break "batch member equals isolated session"; use it
  only where exactness is not promised (sampled drafts) ("political-sensitivity
  direction", V2 entry).
- Greedy MTP output must equal AR byte for byte; check it on every MTP change.
  Other engines failed this (Kyojin AR/MTP equality 0 / 3: "Local Kyojin",
  2026-11-02).

## Draft heads

- Time the serial head projections separately from the draft body. Packing
  all physical rows for proposal scoring cut seven projections from 20.44
  to 11.98 ms at C1. Bound candidate selection by the logical vocabulary
  and check it before verification. At saturation, compare two smaller
  draft passes with two full anchor passes even at perfect acceptance
  (121.72 vs 116.06 ms for 16 tokens, "Flash-Next c03 full MTP projection
  and greedy verification", 2026-12-21).
- Calibrate an MTP head with the runtime's own input alignment ("Correction:
  target Gufo MTP semantics differ from pinned Kyojin", 2026-11-06).
- A drafter head quantized at load with the reference rule can match the
  published pack byte for byte and shorten propose (6.7 -> 4.6 ms) ("Inkling I9
  speed").
- A model's own MTP block may need re-encoding at upload (Q5_K -> Q8_0 for the
  dense draft kernels); gave +1-2 % against a Q8_0 sidecar ("Qwen4 decode and
  MTP imports", 2026-12-05).
