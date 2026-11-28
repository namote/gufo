# I7b brief: our serving optimizations for Inkling

Read these first:
- `plan/inkling2/PLAN.md` §3 I7 (Korean)
- `plan/inkling2/I7A-DESIGN.md`: the BF16 fast paths and DSpark
- `plan/inkling2/I2-DESIGN.md`
- `AGENTS.md`
- `docs/GFX1151-KNOWHOW.md`: search for typical acceptance, prompt lookup, pins/pinning, the time-slice scheduler, V2 per-item A/B, and the prompt-lookup agreement stop that was reverted at 98b5c07a

Branch `ai-tools/port-u4f`, HEAD 27577a63.

## Goal

Bring the serving optimizations we found for Flash-Next and 27B to Inkling, where they apply. For each candidate, first check whether Inkling already gets it through the shared server, scheduler or runner.

1. **Typical acceptance.**
   - Find our typical acceptance (`src/core/typical_guard.hpp`, `src/core/sampling.*`, `src/models/qwen38_flash_next/mtp_sampling.hpp`, and the server options) and how Flash-Next's MTP verification uses it.
   - Apply it to Inkling's DSpark verification for sampled requests (temperature > 0). It must keep the same distribution guarantees and the same option and log names. Greedy and seeded-greedy stay exact.
   - Upstream DSpark already has exact p/q rejection sampling and its own acceptance calibration. Compare that with ours and choose one: replace, combine, or keep upstream's. Write down the reason.
2. **Prompt-lookup (n-gram) drafts** (`src/core/speculative/prompt_lookup.hpp`, used by 27B/DFlash).
   - Decide how it relates to DSpark: use both (for example, prompt lookup when the drafter's acceptance is low, or for long copied spans), or one of them.
   - Follow KNOWHOW's evidence: the agreement stop was reverted for having no gain.
   - Implement only what the evidence supports. Otherwise record it as an I8 experiment with a clear A/B.
   - Flash-Next's `exl3_ngram` is a model-specific n-gram embedding table, not prompt lookup. It does not apply.
3. **Device memory pins.**
   - Flash-Next pins hot weights; production logs `pins 388571484` with 0 fallback.
   - Find the mechanism. Check whether Inkling's weights (22.9 GB official, or 17.6 GB UD-Q4) can use it, and what upstream Inkling does with the MALL and prefetch.
   - Implement it if it applies.
4. **The time-slice scheduler and concurrency.** Check that Inkling runs under our scheduler's time slicing and admission like Flash-Next: batched decode now that `batch_capable()` is true, and row-block admission. Fix gaps.
5. Any other of our serving features Inkling misses (logging, metrics, cancellation): list them, and implement the cheap ones.

## Rules

- No GPU, model or server runs. No production changes.
- Build only with `build/b1/build.sh`. Run CPU tests through `build/b1/build.sh --run ...`; all existing CPU tests must pass. Check formatting with `build/b1/checkfmt.sh`.
- Never run `~/projects/_ai.tools` code or `ai-tools/*` images. Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Do not touch `tools/exl3_quant/hc/`, `plan/exl3/HC-Q8-CALIBRATION.md`, or the untracked `plan/research/*.md`.
- Flash-Next and 27B behaviour must not change. Shared changes need tests proving that.
- Do not commit. Keep notes in `plan/inkling2/I7B-NOTES.md`, and write a design or decision table in `plan/inkling2/I7B-DESIGN.md` first.
- Get a separate Claude reviewer subagent to review your diff, fix what it finds, and have it re-review before you report.
- Add every GPU/A-B measurement you need to `plan/inkling2/I8-CHECKLIST.md` §4.

## Report (English, concise)

A per-item decision table, files, tests and their results (with commands), the I8 A/B items, the reviewer's findings and their fixes, and open decisions.
