# Attention and KV

Citations name the heading in
[docs/GFX1151-KNOWHOW.md](../../../../docs/GFX1151-KNOWHOW.md) (abbreviated)
and its date.

## Prefill attention

- **WMMA prefill attention is a large prefill share for a new model.** Without
  the 16-head WMMA attention Qwen4 lost 9 % / 15 % (pp2048 / d8192); it also
  enabled `last_only` mask pruning ("Qwen4 upstream prefill kernel import",
  2026-12-05). Check that every head count the model has takes it.
- Useful rate is low (13.7 TF at 8192: "Flash-Next c03 prefill profile before
  B6", 2026-11-08); folding the gate read into packed query rows removed a copy
  pass (AttentionQueryRows 51.4 -> 38.9 ms: "Flash-Next B6", 2026-11-08).
- Next-tile prefetch behind compute reduced one call 3.250 -> 2.500 ms shallow
  and 51.595 -> 46.107 ms deep ("Attention, reductions and precision-safe
  fusion").
- LDS transpose layout can outweigh global coalescing: one V remap helped
  shallow 4 % but lost deep 30 %; removing padding lost to bank conflicts
  ("Tried and rejected"). Qualify both depths.
- Gate optional fast paths (mask pruning) before they produce state; a
  225-row tail case read uninitialized masks ("Flash-Next Nix ROCm 10.1 prefill
  batch", 2026-11-01).
- Long WMMA attention spilled under an unconstrained launch bound (241 VGPRs);
  targeted minimum residency avoided the cliff ("Compilation is part of the
  experiment"). Measured spills cost: rematerializing `vbase` in
  `WmmaCausalAttention` gained 5.1-17.9 % ("Qwen3.8 27B over-budget spills",
  2026-12-01). Static "the spill is outside the hot loop" audits were wrong.

## Decode and verify attention

- Shared-KV partitions speed multi-row verify at long context: 2.95x at 32K,
  3.66x at 64K ("Other: Qwen3.8-27B", attention).
- Pack two 16-lane query heads per wave for verification while keeping both
  original 32-lane partials and their offset-16 addition; scalar AR stayed
  faster at 32 lanes (previous skill text; "Attention, reductions ...").
- Keep scalar table reads off the `lgkmcnt` path LDS uses (+5 ms sparse WMMA
  from sharing it), but do not replace them with vector global loads a step
  ahead (106.5 against 102.5 ms) ("FN-F static diagnosis", "Rejected",
  2026-12-01).
- An identity block table should be a null table so kernels skip table loads
  (AR pp at d32K 1601 -> 1615: "FN-F final window", 2026-12-01).
- Selection: exact partial top-k avoids sorting the context; keep FP32 ranking
  and tie order. Bounded unrolling removed spills from the selector (109.3 ->
  76.3 us) without changing a score ("Attention, reductions ...").

## Quantized KV (KVarN)

- **Quantized KV buys capacity, not speed.** K4V4 in the same pool held 297 ->
  1028 blocks; prefill about flat (1460.97 -> 1456.81); MTP d0 50.70 -> 39.30,
  but the output texts differed, so that drop is not a kernel speed result;
  KL 0.04152218 -> 0.04497509 ("c03 KVarN K4V4 versus retained FP16",
  2026-11-07). At long context quality tracks bit width at equal speed (k4v2
  +0.076 KL, k4v4 +0.022, k6v6 +0.000; 32.7 tok/s all) ("Inkling 2 Mini
  combined pass", 2026-11-29).
- **Read rules must not depend on the pass split**: prefill passes over 128
  rows and at most 128 rows used different readers, so outputs depended on
  batch peers ("FN-G: KVarN prompt split dependence", 2026-12-01). Rule changes
  are judged against a teacher with paired intervals: the position rule (+0.00448
  KL, interval above zero) was rejected, the cell rule (dNLL -0.0047) kept
  ("FN-G window G2", "G6").
- **Compile quantizer writers without fast math**: fast math compiled the
  TwoSum error term to zero; 65 / 96 K4 tiles exact before, 96 / 96 after ("c03
  KVarN quantizer rounding and K8V8", 2026-12-02).
- **Tiny deep appends must not repack the prefix**: one row 1163 -> 139 ms at
  256K ("Other: Qwen3.8-27B", KVarN).
- **A KV precision change propagates** through pool geometry, cache identity
  and snapshot magic; changing only the CLI or quantizer corrupts restores
  ("Flash-Next K6V6 KV", 2026-11-03).
- Size snapshot tails by `target % cell`, not a fixed size (+44 MB per
  checkpoint before) ("FN-G window G6", "variable-size KVarN snapshot tail",
  2026-12-01).
- A zero partner in a WMMA pair can affect the live product; causal tail padding
  needs a qualified pairing ("Numerical hardware and compiler bugs").
