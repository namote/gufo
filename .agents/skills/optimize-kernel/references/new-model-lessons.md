# New-model lessons

What made a new model start slow, and the check that catches each cause.
Citations name the heading in
[docs/GFX1151-KNOWHOW.md](../../../../docs/GFX1151-KNOWHOW.md) (abbreviated)
and its date. Model-specific numbers stay there.

## The Qwen4-35B-A3B port (December 4-5, 2026)

Timeline of one port. First matched window: ours/upstream pp2048 0.62,
tg128 0.92, MTP tg128 0.95 ("on the Flash-Next runtime, accuracy bring-up",
2026-12-04, matched 23:48). After importing upstream's kernels: pp2048 0.83,
tg128 0.96 ("after both imports", 2026-12-05 03:05). After fixing three upload
formats and one routing rule: pp2048 1.036 / 1.017 / 1.029 at d0 / d8192 /
d32768, tg128 0.994-0.996 ("final matched window", 2026-12-05 06:35). The
imported kernels already ran at upstream speed. The last 17 % of prefill came
from routes the model never took, not from slow kernels ("gap to upstream:
cause and fix", 2026-12-05).

| Cause | Evidence | Check that would have caught it |
| --- | --- | --- |
| Fast routes were gated on another model's exact dims (`route::WideBatchChunk` gave 32-row tiles only to K 2560 / the 320 x 10240 HC down) | MTP catch-up ran 2553 eight-row GEMVs: 70.5 ms / 2787 launches against upstream's 36.9 ms / 261. Fixed: 38.6 ms / 241, 7 batch launches. MTP-mode pp2048 3168 -> 3357 ("MTP and decode against upstream: trace comparison", 2026-12-05) | Bring-up step 4: list the routes not taken; convert the gate to a shape rule |
| The bring-up turned the profile's fast paths off "accuracy first, speed later" | Generic routes: pp2048 2124 against upstream 3426 ("accuracy bring-up", 2026-12-04) | TEMPORARY list: every disabled route is an entry until re-measured |
| HC inject rows stayed Q8_0. Every fused inject path runs only for F32 rows | `RmsNormKernel` 82 calls / 59.3 ms against 5 / 3.9 ms; `QuantizeQ8TiledVec4Kernel` 162 / 45.5 ms against 12 / 2.9 ms. Widening to F32 at upload: pp2048 2838 -> 3280 (+15.6 %), tg128 56.3 -> 57.7 ("gap to upstream", 2026-12-05) | Bring-up step 3: upload format against the fused routes' accepted formats |
| DeltaNet alpha/beta stayed a Q8_0 stack, so the fused GDN decode launch (F32/F16/BF16 only) was off | 30 extra GEMVs per token. Fix (F16 stack): pp2048 3280 -> 3311, decode launches equal upstream's (same entry) | Same: per role, upload format against the kernels |
| F32 router kept as an accuracy workaround after the real root causes were fixed | hipBLASLt SGEMM 41.3 ms per pass against 7.8 ms with F16; F16 router pp2048 3311 -> 3540 (+6.9 %), tg128 57.7 -> 58.4, and accuracy not worse (max KL 0.0124, top-1 10/10) (same entry) | TEMPORARY rule: re-measure the workaround removed after each root-cause fix |
| The root causes were a stale tiled-Q8 activation cache (`q8t_src_` not invalidated when `HcMix` rewrote `s_.xn`) and later a stale deferred residual under `HcMix`'s own norm | Cache fix: position-4 KL 0.4317 -> 0.0027. Deferred-residual bug: 10-token KL up to 0.43, NLL 1.920 -> 1.982 ("accuracy bring-up"; "upstream prefill kernel import", 2026-12-04/05) | Fix root causes before changing precision; every rewrite of a cached activation invalidates its identity |
| Lazy code-object loads on the first request | First AR token 18.4 ms of launch stalls against upstream's 0.4 ms ("trace comparison", 2026-12-05). Loading at executor creation: Qwen4 AR `prompt -n 16` 55.87 -> 58.51 tok/s ("long prompts, code-object loads and draft passes", 2026-12-05) | Profile the first request, not only steady state |
| Upstream compared instead of our ceiling | Decode at 27.2 tok/s was about 133 GB/s, 55 % of the 240 GB/s ceiling, where tuned GEMVs reach 89-91 % ("accuracy bring-up", preflighted timing 22:33) | Bring-up step 2: % of ceiling per kernel |

## Lessons that hold for any new model

- Startup profiles are cheap and point at upload or route problems directly:
  a kernel called far more often than the layer count explains (82 norm calls
  against 5) means a fused route is off. Count launches per pass by kernel
  name before reading kernel time ("gap to upstream", 2026-12-05).
- A single precision workaround can change the benchmark text as well as the
  speed. The sidecar MTP "lead" of 80.0 against 75.8 tok/s came from the F32
  router changing the greedy text (59 of 90 drafts accepted), not from speed
  ("after the upload-format fix", 2026-12-05 04:14). Compare speed only on
  equal output hashes and draft counts.
- Upstream's cost tables and confidence gates do not transfer: our
  candidate-softmax confidence overestimates against a full-vocabulary one,
  and upstream's gate cost 71.51-72.69 against 80.70 tok/s here ("trace
  comparison", 2026-12-05). Measure the model's own cost table.
- A profile borrowed from another model is a TEMPORARY entry too: the Qwen4
  MTP cost table differs (C1 width 4: 1.81x against 1.72x) though using it
  measured no difference ("decode and MTP imports", 2026-12-05).
- Check that a new model's shapes fit the scratch the old model sized: a
  borrowed Q8 activation scratch held because `max_q8_cols` was 8192 on this
  file; the margin depends on a Q8_0 matrix with K >= `hc_count * hidden`
  staying in the upload ("long prompts, code-object loads", 2026-12-05).
- Verify the reference chain itself against the model's definition before
  any GPU number is trusted. On this port the F32 CPU reference and llama.cpp
  agreed within 0.1-0.2 nat per logprob ("accuracy bring-up", 2026-12-04); a
  disagreement would have been a question, not a verdict.
- This port imported upstream kernels to close the gap. That is no longer
  allowed (AGENTS.md "Structure first"); the imported files are listed for
  replacement in docs/ARCHITECTURE.md section 11.

## How the gates look now (2026-12-05, `f9695f60`)

`src/models/qwen4exp/route_policy.hpp` decides every fast route by one of three
kinds of rule: shape rules (what the kernel body handles, e.g. HC down rows % 64
and K % 32), instance tables for kernels compiled at fixed dims (each kernel
file `static_assert`s its entry), and measured-choice tables for tile/order
choices that compute the same values. `route_policy_test` pins both models'
decisions and checks a synthetic geometry (hidden 3072, rank 384). A new model
with legal shapes now gets the shape-rule routes by default; instance-table
kernels need an instantiation for its dims (KNOWHOW, "fast-route gates",
2026-12-05). The vendored mmq code still tests its own fixed shapes.
