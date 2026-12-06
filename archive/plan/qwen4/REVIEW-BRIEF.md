# Brief: qwen4exp structure and bug review (read-only stage)

User request 2026-12-05: "한번 쭉 검토하자 ... 코드가 지저분해져서 ... 일반화,
추상화, 구조정리를 하면서 버그있는지 한번 쭉 검토하자". The `qwen4exp` engine
(`src/models/qwen4exp/`, tests in `tests/models/qwen4exp/`) was renamed from
`qwen38_flash_next` and then had Qwen4-35B-A3B added on top in two days of
imports and fixes (`git log --since=2026-12-03`). It now serves two profiles
(Flash-Next, production c03 EXL3 and GGUF; Qwen4 GGUF) and has grown special
cases, leftovers and duplication. This stage only finds and proposes; nothing
is edited. The lead triages every finding, then cleanup runs in a later stage.

## What to look for (in your area only)

1. **Bugs.** Wrong results, stale caches/invalidation, lifetime (buffers freed
   while work is queued), races between streams, missing bounds/ragged-tail
   handling, overflow at 1M tokens (32-bit offsets: 1,048,576 x heads x dims),
   error paths that leak or leave state half-updated, rollback/snapshot state
   that is not restored. Each bug needs a concrete scenario (inputs/state ->
   wrong output or crash) and the exact lines. Mark it CONFIRMED only if you
   traced it in the code; otherwise PLAUSIBLE with what would settle it.
   Do not report style as bugs.
2. **Structure.**
   - Per-profile decisions outside `profiles.hpp` / `route_policy.hpp`
     (tests of which model is loaded, dims compared to one model's numbers,
     `!= X` identity gates, magic constants of one model).
   - Duplicated logic (same computation in batch and single paths, GGUF and
     EXL3 paths, forward and MTP paths) that should be one function.
   - Dead code: routes never taken by either profile, unused kernels,
     launchers, options, fields, tests of deleted behaviour, stale comments
     (e.g. "k4v4 only" when k6/k8 exist), TODOs that are done.
   - Missing abstraction: places where a small named type/table would replace
     scattered conditionals; functions doing several stages; files that mix
     unrelated stages; naming that still says Flash-Next where it is generic.
   - Workarounds marked or unmarked (`TEMPORARY(accuracy)` rule in
     `.agents/skills/optimize-kernel/SKILL.md`) that should be re-checked.
3. For each structure proposal: the change in one or two sentences, files and
   rough size, and its risk to the production c03 EXL3 output: **none**
   (host-only, no device code change, no arithmetic change), **device code**
   (changes code objects c03 launches; must be checked with
   `tools/prof/kerncmp.py`), or **output** (changes numbers; must be held for
   the user). Prefer proposals with risk none.

## Rules

Read-only: no edits, no commits, no GPU, no builds needed. Read
`src/models/qwen4exp/README.md`, `runtime/README.md`,
`kernels/rocm/README.md`, the top of `profiles.hpp` and `route_policy.hpp`
first. Use `git log -p` on a file to see why something is the way it is
before calling it wrong. `kernels/rocm/mmq/` is vendored from llama.cpp:
review only our glue around it. Write findings to the file named in your
prompt as Markdown: a "Bugs" section (most severe first), a "Structure"
section (largest payoff first), and a short "Looked at, fine" list so the
lead knows what was covered. Keep each finding to a few lines with
`path:line`. Reply with a five-line summary only.
