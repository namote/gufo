# Rules removed or changed on 2026-12-06

Old text of the rules that were removed or reworded when "Structure first"
became the top section of AGENTS.md. Kept for reference only: **these are not
instructions and must not be followed.** The current rules are in
[ANTI-SABOTAGE.md](../ANTI-SABOTAGE.md), [AGENTS.md](../AGENTS.md) and
[docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md).

Each entry gives the file, why the text was removed, the old text and what
replaced it.

## 1. `AGENTS.md`

Why: A rejection for byte identity alone no longer closes an idea.

Old text:

````text
- On gfx1151, read and keep [docs/GFX1151-KNOWHOW.md](docs/GFX1151-KNOWHOW.md)
  current: record every measured result, kept or rejected, there in the same
  commit, and do not re-measure what it already records.
````

Replaced by:

````text
- On gfx1151, read and keep [docs/GFX1151-KNOWHOW.md](docs/GFX1151-KNOWHOW.md)
  current: record every measured result, kept or rejected, there in the same
  commit, and do not re-measure what it already records. An idea it records
  as rejected only for byte identity is open again.
````

## 2. `AGENTS.md`

Why: Kept kernels and numerics per model as policy.

Old text:

````text
- Keep model code, tests, tools and numerical contracts with their model.
````

Replaced by:

````text
- Keep a model's config, weight map, layer graph, tests and tools with the
  model. Kernels, executors and helpers live in the shared layers.
````

## 3. `src/models/qwen/AGENTS.md`

Why: Per-model placement of shared framing.

Old text:

````text
- Keep other models' token families in their model directories.
````

Replaced by:

````text
- Keep another lineage's token family in that lineage's family directory.
````

## 4. `src/models/qwen4exp/README.md`

Why: Code-object comparison after a move, used as an acceptance gate.

Old text:

````text
Most device code uses `-O3 -ffast-math -fno-finite-math-only`. The draft head
and KVarN group quantizers require IEEE rounding. Moving a
kernel or a shared helper between translation units can change its code,
because interprocedural optimization sees a different set of callers. After
such a move, compare the per-kernel code objects. See the note at the top of
`kernels/rocm/kernels_internal.hpp`.
````

Replaced by:

````text
Most device code uses `-O3 -ffast-math -fno-finite-math-only`. The draft head
and KVarN group quantizers require IEEE rounding. Moving a kernel or a shared
helper between translation units can change its code; that is allowed, and
is accepted by the quality and speed pass
([docs/ARCHITECTURE.md](../../../docs/ARCHITECTURE.md), numerics policy).
````

## 5. `src/models/qwen4exp/kernels/rocm/README.md`

Why: Byte identity of device code as a gate on moving kernels.

Old text:

````text
Device code must stay byte-identical when code moves between these files; see
the note at the top of `kernels_internal.hpp`.
````

Replaced by:

````text
These kernels move to the shared library by op family
([docs/ARCHITECTURE.md](../../../../../docs/ARCHITECTURE.md), section 4). Moves
may change device code; quality and speed decide.
````

## 6. `src/models/qwen4exp/kernels/rocm/qwen4/README.md`

Why: Policy of a per-profile directory of imported kernels; ban on moving kernels out of their translation unit.

Old text:

````text
HIP kernels written for one non-Flash-Next profile of the `qwen4exp` engine
(today Qwen4-35B-A3B, `Profile::kQwen4_35bA3b` in
[`../../../profiles.hpp`](../../../profiles.hpp)) go here: in practice, the
kernels imported from upstream gufo's `src/models/qwen4_35b_a3b/` package.
Shared and Flash-Next kernels stay in [`..`](../README.md) and
[`../mmq/`](../mmq/VENDOR.md).

Rules for a file here:

- Its header comment names the upstream file it came from as
  `path@commit` (for example
  `src/models/qwen4_35b_a3b/kernels/rocm/mmq/mmvq.hip.cpp@816c2f8a`) and says
  what was changed.
- It is its own translation unit. It must not move an existing kernel, or a
  helper an existing kernel uses, out of its current translation unit: that
  can change the existing kernel's code (see the note at the top of
  [`../kernels_internal.hpp`](../kernels_internal.hpp)).
- A route to it is decided from data: the profile table or a shape
  predicate in [`../../../route_policy.hpp`](../../../route_policy.hpp), never
  a test of the profile at the call site.
````

Replaced by:

````text
This directory is frozen. It holds the kernels that were imported from
upstream gufo's `src/models/qwen4_35b_a3b/` package for the Qwen4-35B-A3B
profile. Add nothing here: no new profile directory and no new imported
kernel. [docs/ARCHITECTURE.md](../../../../../../docs/ARCHITECTURE.md)
(section 11, external-derived code) replaces these files with shape-ruled
instances of the shared kernels. What is here, for whoever replaces it:
````

## 7. `src/models/qwen4exp/kernels/rocm/qwen4/README.md`

Why: Translation-unit stability as a reason not to move a kernel.

Old text:

````text
layouts), and moving it out would change the translation unit of the
Flash-Next mmq kernels beside it. It serves any profile whose output head is
````

Replaced by:

````text
layouts). It serves any profile whose output head is
````

## 8. `src/models/qwen4exp/kernels/rocm/mmq/VENDOR.md`

Why: Procedure for importing further external code.

Old text:

````text
When importing an upstream fix, preserve the Gufo namespace, adapter and
HIP-only dispatch, update the pin, and run the Flash-Next operator tests
under `tests/models/qwen4exp/` plus the AR/MTP session replay.
````

Replaced by:

````text
This tier is frozen: import nothing more into it.
[docs/ARCHITECTURE.md](../../../../../../docs/ARCHITECTURE.md) (section 11)
replaces it with our own GGUF-quant GEMM and GEMV families. Until then a
change here runs the Flash-Next operator tests under `tests/models/qwen4exp/`
plus the AR/MTP session replay.
````

## 9. `src/models/qwen/README.md`

Why: Wording that treated importing kernels as normal practice.

Old text:

````text
Pinned upstream source/license records remain beside imported kernels and under
`reference/`. Do not add alternate runtime routes without measured benefit.
````

Replaced by:

````text
Pinned source/license records remain beside the kernels that were imported
and under `reference/`; import no more. Do not add alternate runtime routes
without measured benefit.
````

## 10. `src/models/qwen4exp/runtime/README.md`

Why: Exact-dimension gating described as the rule.

Old text:

````text
a route is off unless the dimensions equal the ones its kernel was written for, and the generic route named beside each predicate runs instead |
````

Replaced by:

````text
a route is on when its kernel's shape rule accepts the launch, and the generic route named beside each predicate runs otherwise. Predicates that still test exact dimensions are debt to convert to shape rules |
````

## 11. `docs/DEVELOPMENT.md`

Why: Engine and kernels listed as model-owned.

Old text:

````text
| `src/models/<model>` | One model package: config, weights, engine, kernels, CPU reference |
````

Replaced by:

````text
| `src/models/<model>` | One model: config, weight map, layer graph, CPU reference. Engines and kernels still found here are moving to the shared layers ([ARCHITECTURE.md](ARCHITECTURE.md)) |
| `src/kernels` | Shared device code by op family |
| `src/cache` | Shared continuation cache |
````

## 12. `docs/DEVELOPMENT.md`

Why: Kernels and numerical contracts kept per model as policy.

Old text:

````text
Model code, kernels, tests, tools and numerical contracts stay with their model.
A model package
````

Replaced by:

````text
The structure and its rules are in [ARCHITECTURE.md](ARCHITECTURE.md) and the
"Structure first" section of [AGENTS.md](../AGENTS.md): a model keeps its
config, weight map, layer graph, tests and tools; kernels, executors and
helpers are shared. A model package
````

## 13. `docs/DEVELOPMENT.md`

Why: New-model recipe that put kernels in the model directory.

Old text:

````text
**A model.** Create `src/models/<model>` with its own `CMakeLists.txt` exporting
a `gufo_<model>` library, attach it with `add_subdirectory`, keep kernels under
`kernels/` and the CPU reference behind `EXCLUDE_FROM_ALL`. Add tests under
````

Replaced by:

````text
**A model.** Follow the new-model steps of "Structure first" in
[AGENTS.md](../AGENTS.md): map the model onto [ARCHITECTURE.md](ARCHITECTURE.md)
first. Create `src/models/<model>` with its own `CMakeLists.txt` exporting
a `gufo_<model>` library, attach it with `add_subdirectory`, and keep the CPU
reference behind `EXCLUDE_FROM_ALL`. Kernels it needs go into the shared
kernel library, not the model directory. Add tests under
````

## 14. `.agents/skills/optimize-kernel/SKILL.md`

Why: Skill description: "upstream last" as the closing target.

Old text:

````text
new-model bring-up (correctness, then profile against our own measured ceiling, upload formats, routes not taken, upstream last)
````

Replaced by:

````text
new-model bring-up (map onto the shared structure, correctness against the model's own definition, profile against our own measured ceiling, upload formats, routes not taken, external numbers last and only to beat)
````

## 15. `.agents/skills/optimize-kernel/SKILL.md`

Why: Named external implementations as the bar.

Old text:

````text
- A model is slower than our ceiling, than upstream Gufo or than llama.cpp.
````

Replaced by:

````text
- A model is slower than our ceiling, or than the best external number.
````

## 16. `.agents/skills/optimize-kernel/SKILL.md`

Why: llama.cpp as the check of our reference; "lost to upstream" framing.

Old text:

````text
A new model starts on whatever routes its shapes happen to hit. Our past
ports lost 40 % prefill to upstream because fast routes were gated on another
model's exact dimensions, fast paths were switched off "for accuracy" and
never switched back, and upload formats silently kept fused routes off
(`references/new-model-lessons.md`). Do every step; write the result of each
into the model's EXPERIMENTS.md or KNOWHOW entry.

1. **Correctness against an independent reference.** F32 CPU reference
   checked against llama.cpp (or the official implementation); per-position
   KL, top-1/top-5, long-text NLL; batch widths 1, 5, 16 and decode versus
   prefill.
````

Replaced by:

````text
A new model is built from its definition onto the shared structure
(AGENTS.md "Structure first", docs/ARCHITECTURE.md); it is never ported from
another implementation. Our past ports started 40 % slow in prefill because
fast routes were gated on another model's exact dimensions, fast paths were
switched off "for accuracy" and never switched back, and upload formats
silently kept fused routes off (`references/new-model-lessons.md`). Do every
step; write the result of each into the model's EXPERIMENTS.md or KNOWHOW
entry.

0. **Map the model onto the structure.** From the official config and math:
   which shared families, plan ops and kernels already cover it, and what is
   truly new. Build only the new parts, in the shared layer.
1. **Correctness against the model's own definition.** F32 CPU reference
   built from the official config and math; per-position KL, top-1/top-5,
   long-text NLL; batch widths 1, 5, 16 and decode versus prefill. A
   difference from an external implementation is a question to check against
   the definition, not proof that we are wrong.
````

## 17. `.agents/skills/optimize-kernel/SKILL.md`

Why: "Every matched metric must at least tie" with upstream, and upstream's trace as the guide.

Old text:

````text
5. **Only last: matched comparison against upstream Gufo and llama.cpp.** Same
   file, preflighted host, alternated processes, a deployed-model control
   that reproduces its recorded numbers. Use upstream's per-kernel trace to
   find what is left, not as the target: every matched metric must at least
   tie, and we aim for our ceiling.
````

Replaced by:

````text
5. **Only last: measure the best external numbers, to beat them.** Same
   file, preflighted host, alternated processes, a deployed-model control
   that reproduces its recorded numbers. The target is our ceiling. A metric
   where an external implementation is faster or better is a bug: find the
   cause in our own profile and fix it by our own design, not by importing
   or imitating their code.
````

## 18. `.agents/skills/optimize-kernel/SKILL.md`

Why: Per-model copy allowed as the non-preferred option.

Old text:

````text
- When a kernel body really hard-codes a dimension, the rule names that
  dimension as the kernel's constraint and a `static_assert` keeps the policy
  and the kernel equal. Generalizing the kernel is preferred to adding a
  per-model copy.
````

Replaced by:

````text
- When a kernel body really hard-codes a dimension, the rule names that
  dimension as the kernel's constraint and a `static_assert` keeps the policy
  and the kernel equal. Generalize the kernel; never add a per-model copy.
````

## 19. `.agents/skills/optimize-kernel/SKILL.md`

Why: Byte identity and device-code identity as acceptance checks.

Old text:

````text
   ragged shapes against an independent oracle; byte-identity where the
   contract allows it, otherwise a bound fixed before measuring. Device-code
   identity of untouched kernels: per-kernel code-object comparison
   (`tools/prof/kerncmp.py`: strip-debug `.text` and masked `.kd`).
````

Replaced by:

````text
   ragged shapes against an independent oracle, with a bound fixed before
   measuring. `tools/prof/kerncmp.py` (per-kernel code-object comparison) may
   show that untouched kernels are unchanged, to skip their GPU run; a
   difference means "measure quality and speed", not "reject".
````

## 20. `.agents/skills/optimize-kernel/references/quality-and-numerics.md`

Why: llama.cpp as the authority that validates our reference.

Old text:

````text
- **Independent reference first.** An F32 CPU reference (`reference_probe`),
  itself checked against llama.cpp (within 0.1-0.2 nat per logprob, same top 5),
  then GPU against both ("Qwen4 accuracy bring-up", 2026-12-04). Two Gufo paths
  agreeing does not prove parity.
````

Replaced by:

````text
- **Independent reference first.** An F32 CPU reference (`reference_probe`)
  built from the model's official config and math, then GPU against it. On
  the Qwen4 bring-up the reference and llama.cpp agreed within 0.1-0.2 nat
  per logprob, same top 5 ("Qwen4 accuracy bring-up", 2026-12-04); such a
  comparison is a cross-check, and a difference is a question to settle
  against the definition. Two Gufo paths agreeing proves nothing.
````

## 21. `.agents/skills/optimize-kernel/references/hc-ssm-fusion.md`

Why: Byte-identity rejection recorded as a closed lesson.

Old text:

````text
  dependence ("Upstream U4 imports", 2026-11-09); a fused GDN prefill that was
  not byte-identical to the separate launches was reverted ("Upstream U4",
  "U5").
````

Replaced by:

````text
  dependence ("Upstream U4 imports", 2026-11-09); a fused GDN prefill that was
  not byte-identical to the separate launches was reverted ("Upstream U4",
  "U5"). That rejection is open again: byte identity no longer rejects
  (AGENTS.md "Structure first").
````

## 22. `.agents/skills/optimize-kernel/references/new-model-lessons.md`

Why: llama.cpp agreement as the validation of the reference; kernel import presented as the method.

Old text:

````text
- Verify the reference chain itself: the F32 CPU reference agreed with
  llama.cpp within 0.1-0.2 nat per logprob before any GPU number was trusted
  ("accuracy bring-up", 2026-12-04).
````

Replaced by:

````text
- Verify the reference chain itself against the model's definition before
  any GPU number is trusted. On this port the F32 CPU reference and llama.cpp
  agreed within 0.1-0.2 nat per logprob ("accuracy bring-up", 2026-12-04); a
  disagreement would have been a question, not a verdict.
- This port imported upstream kernels to close the gap. That is no longer
  allowed (AGENTS.md "Structure first"); the imported files are listed for
  replacement in docs/ARCHITECTURE.md section 11.
````

## 23. `AGENTS.md`

Why: Strict gates that discard net gains: strict expected work, mandatory 5%/10 ms timing gate, fix every confirmed regression before publishing, never widen margins.

Old text:

````text
Correctness and expected prefill/cache work are strict; timings are
mandatory per request/phase at 5% and 10 ms, never averaged across requests.
Run once, investigate flags, then alternate main/PR only for affected histories;
use unchanged-main controls when needed and retain every result. Fix confirmed
regressions before publishing. Noisy evidence stays visibly inconclusive and
unqualified; do not widen margins or stop at reporting failures. Devlab keeps
inconclusive timing advisory on both ordinary and release PRs. Use the code
````

Replaced by:

````text
Judge the result by net gain over production (Structure first): wrong
answers against the model's definition, crashes and cross-session or cache
leaks are defects and must be fixed; everything else is a trade-off stated
with its numbers. The harness flags a request/phase that differs by more than
5% and 10 ms; a flag is a lead to investigate, not a verdict. Run once,
investigate flags, then alternate main/PR only for affected histories and
retain every result. A slower phase is accepted when the candidate is a net
gain and the loss is small and stated; otherwise fix it. Report noisy
evidence as noisy. When a criterion blocks a net gain, change the criterion
and record why. Use the code
````

## 24. `.agents/skills/optimize-kernel/SKILL.md`

Why: Per request/phase 5 %/10 ms judgment as the adoption gate.

Old text:

````text
   against the independent reference in the same pass. Judge per request and
   phase at 5 % and 10 ms; keep inconclusive results visibly inconclusive
   (`references/measurement-and-preflight.md`).
7. **Adopt or delete.** The winner becomes the default without a switch.
````

Replaced by:

````text
   against the independent reference in the same pass. Look at each request
   and phase (the harness flags 5 % and 10 ms differences); report noisy
   results as noisy (`references/measurement-and-preflight.md`).
7. **Adopt or delete, by net gain over production** (AGENTS.md "Structure
   first"): better on speed or quality, the other losing only a small,
   stated amount. A missed criterion does not reject a net gain; change the
   criterion and record why. Correctness bugs are never traded.
   The winner becomes the default without a switch.
````

## 25. `.agents/skills/optimize-kernel/references/quality-and-numerics.md`

Why: Tolerances never widened.

Old text:

````text
- Tolerances are set before measuring and never widened to pass a change; a new
  explicit screen may be added beside a failing one with its reason ("MTP 입력
  보정과 shifted Lt 소형 검사", 2026-11-06).
````

Replaced by:

````text
- Set tolerances before measuring. When one blocks a candidate that is a net
  gain over production, relax or fix it and record why; do not tighten one
  beyond what the decision needs (AGENTS.md "Structure first").
````

## 26. `.agents/skills/optimize-kernel/references/measurement-and-preflight.md`

Why: Per-phase 5 %/10 ms gate; total gain is not a pass.

Old text:

````text
- **Per request and phase, 5 % and 10 ms**, never averaged (AGENTS.md). A gain
  in total request time is not a phase pass ("Exact live-row routed
  verification", 2026-11-02).
````

Replaced by:

````text
- **Look per request and phase** (the harness flags 5 % and 10 ms); do not
  hide a slow phase in an average. A slower phase is acceptable inside a net
  gain when it is small and stated (AGENTS.md "Structure first") ("Exact
  live-row routed verification", 2026-11-02).
````

## 27. `.agents/skills/optimize-kernel/references/measurement-and-preflight.md`

Why: Fixed adoption threshold; sub-threshold gains rejected.

Old text:

````text
- State the adoption threshold before measuring and keep it; a sub-threshold
  gain is rejected (`s_setprio` "not adopted (rule: > 2 %)": "Inkling
  I10-I12", 2026-11-29). Record inconclusive results as inconclusive.
````

Replaced by:

````text
- A gain smaller than the noise is not a gain (`s_setprio` under 2 %:
  "Inkling I10-I12", 2026-11-29). Record noisy results as noisy.
````

## 28. `tests/functional/README.md`

Why: Faster requests never offset slower ones; fix all regressions; never widen margins.

Old text:

````text
stall investigation. Faster requests never offset slower ones. Fix regressions;
inconclusive timings remain unqualified. Never widen margins to pass.
````

Replaced by:

````text
stall investigation. The verdicts are leads, not the adoption decision: that
is net gain over production ([AGENTS.md](../../AGENTS.md), Structure first). A
small, stated loss in one phase is acceptable inside a net gain; wrong
output, crashes and cache or cross-session leaks are defects to fix.
````

## 29. `docs/TESTING.md`

Why: Exact boundaries for refactors; tolerances never loosened.

Old text:

````text
Unchanged-arithmetic refactors retain exact boundaries. Reassociated kernels
need declared numerical limits and model-level checks. Quantization is
evaluated against a full-quality teacher with distribution, perplexity, and
capability gates. Do not loosen tolerances or silently replace goldens to
admit a change.
````

Replaced by:

````text
Refactors may change output bits; reassociated kernels need model-level
quality checks. Quantization is evaluated against a full-quality teacher with
distribution, perplexity, and capability measures. Adoption is by net gain
over production ([AGENTS.md](../AGENTS.md), Structure first): a tolerance or
golden that blocks a net gain is changed openly, with the reason recorded,
never silently. A wrong answer against the model's definition is a defect.
````

## 30. `docs/TESTING.md`

Why: "Upstream correctness" as the standard.

Old text:

````text
official runtime. A promoted Gufo build is a regression reference; agreement
with it alone does not establish upstream correctness.
````

Replaced by:

````text
official runtime. A promoted Gufo build is a regression reference; agreement
with it alone does not establish correctness against the model's definition.
````

## 31. `AGENTS.md`

Why: "Must retain quality" as an absolute gate.

Old text:

````text
`tools/prof/isa_mix.py` for instruction analysis. Production paths must retain
quality; successful optimizations become the default, without extra switches.
````

Replaced by:

````text
`tools/prof/isa_mix.py` for instruction analysis. Adoption is by net gain
(Structure first); the adopted path becomes the default, without extra
switches.
````

## Removed with the plan tree

`plan/README.md` said of archived plans: "측정 근거로 계속 인용되므로 지우지
않는다. 고치지도 않는다(당시 기록)." and listed active plans as documents to
read first. The plan tree is now `archive/plan/`; no plan file is an
instruction, and no new plan file is committed.
