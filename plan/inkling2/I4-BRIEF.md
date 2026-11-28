# I4 brief: Inkling on our cache tree (checkpoints, branch points, rewind points, idle release, disk)

Read first:
- `plan/inkling2/PLAN.md` §3 I4 (Korean);
- `plan/inkling2/I2-DESIGN.md`: the cache seam §3, and D2;
- `plan/inkling2/I2-NOTES.md`;
- `docs/KV-CACHE.md` (all of it);
- `AGENTS.md`.

Branch `ai-tools/port-u4f`, repo `/home/m2on/projects/gufo`. The I2/I3 port is committed (629594df). `Inkling2CacheAdapter` is a `cache::Adapter` on our `ComponentTextCache`. The 16 global K/V streams are `kAppendRows`; the 80+4 window rings are private-state components (decision D2: keep it that way in I4).

## Goal

Every cache behaviour Flash-Next gets from our `ComponentTextCache` and `TextModelRunner` must also work for Inkling, and must be shown by CPU tests:
- live-frontier reuse;
- prompt checkpoints, including in-pass capture;
- learned branch points shared by several conversations;
- rewind points, so a conversation whose earlier turn was edited keeps its reusable boundary;
- idle write-back to disk and idle rewind release;
- disk checkpoints, publication, restore and eviction;
- the persistence queue's full-queue supersede (7f5d13bb);
- `live_agreed` logging.

## Steps

1. Audit: for each feature above, find what our cache or runner requires of the adapter and runner (capabilities, component kinds, `RewindArenas`, `ArenaCharge`, retain rows, snapshot arenas, held-slot disk path …). Then check whether the Inkling adapter and runner provide it. Write the result as a table in a new `plan/inkling2/I4-AUDIT.md`.
2. Fix the gaps in Inkling's adapter and runner. Change shared cache code only when unavoidable. If you do, explain why in the audit, and Flash-Next/27B behaviour must not change.
3. CPU tests: a fake Inkling-shaped adapter or session state. Follow the existing `component_text_cache_test` / `text_model_runner_test` fakes, and reuse `inkling2_descriptor_test` if that helps. Cover:
   - (a) A checkpoint at a boundary restores window rings and global rows. Restore + tail equals one-shot computation, using fake deterministic state.
   - (b) Window rings before row 1,024 are zero-padded correctly. A boundary not on a 1,024 multiple restores the right rows.
   - (c) Branch point: two prompts sharing a prefix reuse the learned boundary.
   - (d) Rewind point: an edited earlier turn's boundary is reused.
   - (e) Idle write-back and rewind release.
   - (f) A disk round trip of a checkpoint (private components plus append rows), including identity separation from Flash-Next entries.
   - (g) Refused or failed restore paths do not leave staged state (P3b).
4. Measure on the CPU and write the numbers into I4-AUDIT: the per-checkpoint byte size (window part vs global part per 1k tokens), and how it fits the default RAM and disk budgets. Recommend the default checkpoint spacing for Inkling.
5. `docs/KV-CACHE.md`: add an "Inkling 2 Mini" section with the state shape, what a checkpoint holds, D2, the window-ring cost and the defaults. Update the log table if new events exist.

## Rules

- No GPU runs, no model or server runs, no production changes. Do not touch `~/.local/share/gufo`, `llm`, or docker beyond the `build/b1` container.
- Build only with `build/b1/build.sh <targets>`. Run CPU tests via `build/b1/build.sh --run ...`. Use `build/b1/fmt.sh -i` and `build/b1/checkfmt.sh`.
- Never run `~/projects/_ai.tools` code or `ai-tools/*` images. No `pgrep -f`/`pkill -f`.
- Do not touch `tools/exl3_quant/hc/`, `plan/exl3/HC-Q8-CALIBRATION.md`, or untracked `plan/research/*.md`.
- Do not touch the paths of the two other running agents:
  - I0/I1: `tools/inkling2/`, `plan/inkling2/{FORMAT,I0-*,I1-*}.md`.
  - I3b (tool format): `src/core/json_constraint*`, `src/cli/serve/openai_chat*`, `src/models/inkling2/framing.hpp`, `src/models/inkling2/text/tool_dialect*`.
- In `src/models/inkling2/runner.cpp` the I3b agent may edit only the constraint-vocabulary and `ToolFormat` functions. Edit only cache-related regions, and re-read before editing.
- Do not commit. Leave the diff in the working tree. Keep notes in `plan/inkling2/I4-NOTES.md`.

## Report (English, concise)

The audit table (feature → status), what you changed, tests added and their results (exact commands), the checkpoint size numbers and recommended spacing, the GPU checks to add to I8, and open issues.
