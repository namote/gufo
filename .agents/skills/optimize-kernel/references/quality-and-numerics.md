# Quality and numerics

Citations name the heading in
[docs/GFX1151-KNOWHOW.md](../../../../docs/GFX1151-KNOWHOW.md) (abbreviated)
and its date. Policy: speed over bit-exactness; a quality pass against an
independent reference decides. Bit identity is a tool for proving a change is
neutral, not a requirement for every change.

## References

- **Independent reference first.** An F32 CPU reference (`reference_probe`)
  built from the model's official config and math, then GPU against it. On
  the Qwen4 bring-up the reference and llama.cpp agreed within 0.1-0.2 nat
  per logprob, same top 5 ("Qwen4 accuracy bring-up", 2026-12-04); such a
  comparison is a cross-check, and a difference is a question to settle
  against the definition. Two Gufo paths agreeing proves nothing.
- Anchor thresholds on the unquantized reference; an emulated-quant reference
  is only an envelope (R-A vs R-B KLD 0.033-0.067, BF16 vs F32 activations
  0.0048) ("Inkling 2 Mini official conversion and CPU reference", 2026-11-29).
- Save reference dumps once and reuse them (three tokens took 604.27 s on the
  CPU) ("Other: Qwen3.8-Flash-Next", bound CPU reference cost).
- Verify converted weights tensor by tensor against the official files
  ("Inkling 2 Mini official conversion").
- Before blaming the engine for a quality bug, reproduce it on a reference
  engine with the same pack (the 27B greedy loop also occurred in
  Kyojin/exllamav3) ("Combined GPU pass and deployment", 2026-11-11).

## Checks used on a model change

- Per-position KL(ref, gpu) and top-1/top-5 on short prompts at batch widths 1,
  5 and 16; long-text NLL at two batch sizes (`gpu_probe --nll`); decode against
  prefill teacher-forced at depth; MTP greedy equal to AR; the other models'
  greedy outputs identical (excluding the `[Model Load]` line) ("Qwen4 ...",
  2026-12-04/05).
- Judge with paired confidence intervals over blocks or windows; an interval
  crossing zero is unresolved ("c03 KVarN K4V4 versus retained FP16",
  2026-11-07; "Flash-Next B1 decode glue", 2026-11-07).
- Mean KL can hide drift; check NLL and loss tails. KL and NLL disagreed for HC
  GPTQ and pure F16 HC ("All 200 HC matrices", "Flash-Next HC original BF16",
  2026-11-08/09). Truncated KL is a lower bound ("Numerical contracts").
- Near-ties flip top-1 legitimately (reference margin 0.13); report the margin
  instead of chasing the flip ("Qwen4 upstream prefill kernel import").
- Long user-turn prose has a KL floor of about 0.1 even between correct
  implementations; measure long-range agreement on raw or model-turn text
  ("Inkling 2 Mini combined pass", 2026-11-29).
- Set tolerances before measuring. When one blocks a candidate that is a net
  gain over production, relax or fix it and record why; do not tighten one
  beyond what the decision needs (AGENTS.md "Structure first").

## Bit identity and device-code identity

- **kerncmp.py** (`tools/prof/kerncmp.py`): per-kernel comparison of every gfx1151 code object (strip
  debug, `.text` and masked `.kd`). Use it to show that a host-only or
  profile-only change leaves other models' device code identical (11,273 of
  11,273 existing symbols identical after the Qwen4 import) and to defer GPU
  runs to the combined pass for host-only imports (7,045 of 7,059
  identical, the 14 changed symbols named) ("Qwen4 upstream prefill kernel import",
  2026-12-05; "Upstream U1-U3 imports", 2026-11-09).
- Byte-exact operator tests against the generic route at real and ragged rows
  (1, 8, 9, 33, 1023, 1024, 1025, 2049), start offsets, eager/in-place/graph
  replay, input scales 1e-4 and 1e4 ("Qwen4 decode and MTP imports").
- A decode-kernel bit change can change the greedy text and with it MTP speed
  (-7 % at d0) without failing unit tests ("Flash-Next B4", 2026-11-08). Compare
  output hashes before timing.
- Runtime determinism does not follow from operator determinism; keep
  process/reload controls ("Numerical contracts").

## Numerical hardware and compiler facts

- WMMA FP16 cancellation leaves residue (-2^-24); bound error by the sum of
  absolute products ("Numerical hardware and compiler bugs").
- FP16 subnormals are not simply flushed (relative error up to 6.7e-5 in
  selected cases); changing instruction spelling is not a repair (same).
- hipcc half-pair bit cast: extract `half2.y` from a dword (same).
- Device FMA contraction (`v_fma_mix_f32`) makes host bit-exactness impossible;
  allow one FP16 step or 2^-20 ("Inkling 2 Mini combined pass").
- Fast math reorders textually identical sums (k.q summed w, y, z, x against x,
  y, z, w) and can delete a TwoSum error term; pin products and FMA order
  explicitly, compile quantizer writers without fast math ("Flash-Next B10",
  2026-11-08; "c03 KVarN quantizer rounding", 2026-12-02).
- A compiler change flipped 2153 int8 codes at exact ties (|v| = amax/2)
  ("Other: Qwen3.8-Flash-Next", HC weight quantization ties).
- Moving code between TUs, inlining or recording an intermediate can change
  contraction; standalone operator equality is not model equality
  ("Numerical contracts and bit-exactness").
- Pins have scheduling cost; hoist independent loads before pinned products
  (139 -> 93 ms/pass after repair) (same).
- In staged audits, replay the observed GPU input at nonlinear stages; never
  inject a downstream output to make a check pass ("Other:
  Qwen3.8-Flash-Next", nonlinear-stage isolation).

## Precision choices

- Precision reductions that buy sub-percent speed at a measurable quality cost
  are rejected (W8A8 HC down: KL +4.135 % for PP2048 1522.02 -> 1528.63)
  ("Remaining standalone HC prefill down", 2026-11-08).
- Precision increases made for accuracy are TEMPORARY until the root cause is
  known (SKILL.md). Qwen4's F32 router stayed after the stale-cache and
  stale-residual fixes; removing it gave pp2048 +6.9 % at no accuracy cost.
  With two upload-format misses (Q8_0 inject rows, Q8_0 alpha/beta) it made up
  the 17 % prefill gap ("Qwen4 gap to upstream", 2026-12-05).
- Split-precision BF16 WMMA trades exactness for speed: 3 / 2 / 1 terms gave
  1,163 / 1,518 / 2,072 tok/s at 4k against 649 on VALU; 2 terms was kept
  ("Inkling I9 speed", 2026-11-29).
