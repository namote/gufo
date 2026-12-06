---
name: optimize-kernel
description: Procedure for making a Gufo model fast on Strix Halo gfx1151 - new-model bring-up (map onto the shared structure, correctness against the model's own definition, profile against our own measured ceiling, upload formats, routes not taken, external numbers last and only to beat), fast paths by shape rule, temporary-workaround tracking, and the kernel experiment loop with independent quality checks and matched end-to-end measurements.
metadata:
  origin: gufo
---

# Optimize Gufo on gfx1151

This skill is the procedure. The lessons behind it are in `references/`, each
with its evidence and a citation into
[docs/GFX1151-KNOWHOW.md](../../../docs/GFX1151-KNOWHOW.md), which stays the
chronological measurement log. Record every measured result, kept or rejected,
in KNOWHOW in the same commit (AGENTS.md requires it). When a result teaches
something that holds beyond one model, also add or correct the lesson in the
matching reference file.

## When to use

- A new model, size profile or quantization format is being brought up.
- A model is slower than our ceiling, or than the best external number.
- Any kernel, route, dispatch, upload-format or precision change on gfx1151.
- Reviewing such a change.

## Before starting

1. Read the reference files for the area you touch. Do not re-measure what
   they or KNOWHOW already record unless the code path, compiler, allocation
   or workload changed; name that change.
2. Read the model's `docs/models/<model>/{BENCHMARKS,QUALITY,EXPERIMENTS}.md`,
   its profile table (`profiles.hpp` or equivalent), its route policy
   (`route_policy.hpp` or equivalent) and the TEMPORARY list (below).
3. Follow AGENTS.md for builds, GPU access and the iteration workflow: build
   and CPU/unit checks per item, one combined correctness plus performance
   pass at the end. Never build while a timing window runs.

## New-model bring-up checklist (mandatory, in this order)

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
   the definition, not proof that we are wrong. Fix root causes (stale caches, stale deferred state, wrong
   normalization source) before touching precision. Any precision or route
   change made only to pass accuracy is a TEMPORARY workaround (rule below).
2. **Profile immediately against our own ceiling**, not against upstream.
   Preflight the host (`tools/bench/host_preflight.sh`), then:
   - `tools/prof/prof.py` for wall span, GPU busy and idle gaps of the timed
     pass;
   - a rocprofv3 kernel trace split per forward pass (at `Embed*` or the
     LM-head launch), giving per kernel: time, launch count, bytes moved and
     % of the measured 240 GB/s read ceiling (GEMV/decode) or of the
     measured WMMA rate (prefill GEMM);
   - launches per decode token and per prefill pass, by layer type.
   Tuned GEMVs reach 89-91 % of 240 GB/s; a decode at 55 % of it, or a norm
   kernel launched 82 times per pass where 5 suffice, is a lead
   (`references/bandwidth-and-gemv.md`, `references/measurement-and-preflight.md`).
3. **Check every upload format feeds the fused routes.** For each tensor
   role, list the stored format, the uploaded format and which kernels accept
   it. A fused route that runs only for F32/F16 rows is silently off when the
   file stores Q8_0 or BF16. Widen or re-encode at upload when the fused route
   needs it (`references/memory-and-upload.md`).
4. **List the routes the model is NOT taking, and why.** Dump the stored
   route policy for the model's real tensors (route test or startup log) and
   compare with the profile from step 2. Every generic fallback needs a reason:
   unqualified kernel, missing format, TEMPORARY workaround, or a measured
   loss. Fix each one under "Fast paths by general rule".
5. **Only last: measure the best external numbers, to beat them.** Same
   file, preflighted host, alternated processes, a deployed-model control
   that reproduces its recorded numbers. The target is our ceiling. A metric
   where an external implementation is faster or better is a bug: find the
   cause in our own profile and fix it by our own design, not by importing
   or imitating their code.

## Fast paths by general rule (mandatory)

- A route is enabled by a **shape rule**: alignment, K and N ranges, row
  count, rank, head count or format the kernel supports, stated as the
  kernel's actual constraint (for example "every matrix of at least 256 rows",
  "K a multiple of 32"). Never by one model's exact dimensions (`K == 2560`,
  `rank == 320`) and never by a negated identity check (`profile != X`,
  `!IsFlashNext`).
- A shape rule is qualified by operator tests at the real shapes of every
  supported model and at ragged ones: 1, 8, 9, 33, 1023, 1024, 1025 rows,
  K/N tails, start offsets, graph replay, against the generic route or an
  independent formula (byte-exact or an explicit bound).
- The decision is made once, per Config, in the route policy table
  (`route_policy.hpp`, `profiles.hpp` for the qwen4exp engine), with an
  exhaustive `switch` so a new profile does not compile until every route is
  decided. Call sites read the stored decision; the predicates stay pure and
  CPU-tested.
- When a kernel body really hard-codes a dimension, the rule names that
  dimension as the kernel's constraint and a `static_assert` keeps the policy
  and the kernel equal. Generalize the kernel; never add a per-model copy.
- Existing exact-dimension gates are debt: when a model hits a generic route
  because of one, convert that gate to a shape rule with operator tests
  rather than adding the new model's dims beside the old ones.

## Temporary workaround rule (mandatory)

- Any precision or route change made to fix accuracy (F32 instead of F16,
  Q8_0 instead of the fused format, a fast path turned off, a different
  rounding point) is TEMPORARY until its root cause is known and fixed.
- Mark it in code with a `// TEMPORARY(accuracy):` comment naming the
  suspected cause and the KNOWHOW entry (heading and date), and add it to the
  model's TEMPORARY list in `docs/models/<model>/EXPERIMENTS.md` (or the
  bring-up KNOWHOW entry while the model has no docs page): what, why, the
  speed it costs if known, the accuracy it bought.
- When a root cause is fixed, re-measure each open workaround removed, speed
  and accuracy together, against the same reference. Keep whichever wins
  (accuracy within the model's gate first, then speed); delete the loser and
  its list entry. Record both measurements in KNOWHOW.
- Bring-up is not finished while the list has entries without a re-measure
  after the last root-cause fix.

## The experiment loop

1. **Scope.** One mechanism, one affected shape and one control. Define the
   timed scope (prefill pass, decode token, verify cycle) and the arithmetic
   contract (stored dtypes, rounding points, reduction order, tie order)
   before changing dispatch (`references/quality-and-numerics.md`).
2. **Ceiling first.** Work out what the kernel should cost: bytes / 240 GB/s,
   FLOPs / measured WMMA rate, launch count x launch cost. Stop optimizing a
   kernel that is within a few % of its ceiling; look for a removable pass
   or launch instead.
3. **Check the rejected list** (`references/rejected-ideas.md`). Repeat a
   rejected idea only with a materially changed path and an explicit reason.
4. **Implement and verify the operator.** Build only the affected target.
   Standalone HIP experiments use `tools/bench/build.sh <name>` with
   production-matched allocation and cache state. Operator test at real and
   ragged shapes against an independent oracle, with a bound fixed before
   measuring. `tools/prof/kerncmp.py` (per-kernel code-object comparison) may
   show that untouched kernels are unchanged, to skip their GPU run; a
   difference means "measure quality and speed", not "reject".
5. **Review** by a second agent, fix, re-review (AGENTS.md iteration loop).
6. **Combined pass, once per batch of items.** Preflighted host, production
   binaries (not assertion builds), unprofiled baseline and candidate
   alternated in the same window, deployed-model control first. Accuracy
   against the independent reference in the same pass. Look at each request
   and phase (the harness flags 5 % and 10 ms differences); report noisy
   results as noisy (`references/measurement-and-preflight.md`).
7. **Adopt or delete, by net gain over production** (AGENTS.md "Structure
   first"): better on speed or quality, the other losing only a small,
   stated amount. A missed criterion does not reject a net gain; change the
   criterion and record why. Correctness bugs are never traded.
   The winner becomes the default without a switch.
   Delete the losing route; do not keep environment switches for rejected
   experiments. Record the result in KNOWHOW, current speeds in
   BENCHMARKS.md, quality evidence in QUALITY.md, a retained/rejected row in
   EXPERIMENTS.md, and any general lesson in `references/`.

## Reporting

- Report tok/s and per-kernel time with the controls: deployed-model
  control numbers, host preflight result, revision, toolchain, file hashes.
- Report % of ceiling for the kernels that matter, not only the ratio to
  upstream.
- Quick unpreflighted A/Bs are direction only; say so.
- Measure C1 plus the affected C2/C4/C6/C8 cohorts for serving changes;
  serving tables sum individual request decode rates.

## References

| File | Contents |
| --- | --- |
| `references/new-model-lessons.md` | What went wrong on past ports and the checks that catch it |
| `references/measurement-and-preflight.md` | Host preflight, controls, noise, matched windows, tracing, what invalidated results |
| `references/bandwidth-and-gemv.md` | Ceilings, decode GEMV, launch and fusion of the decode token |
| `references/prefill-gemm-and-wmma.md` | WMMA rates, LDS, tiles, dense and routed prefill GEMM |
| `references/attention.md` | Prefill and decode attention, KV formats, selection |
| `references/moe-and-routing.md` | Routers, expert grouping, routed GEMV/GEMM, skew |
| `references/mtp-and-speculative.md` | Draft policy, verification, cost tables, acceptance |
| `references/hc-ssm-fusion.md` | Hyper-connection mixers, DeltaNet/GDN, deferred residuals, fusion boundaries |
| `references/memory-and-upload.md` | Upload formats, re-encode, placement, page cache, startup, code objects, KV memory |
| `references/quality-and-numerics.md` | References, KL, NLL, bit identity, kerncmp, numerical hardware quirks |
| `references/rejected-ideas.md` | Measured losses, so nobody repeats them |
| `references/other-workloads.md` | Audio, image, video and vision lessons |
