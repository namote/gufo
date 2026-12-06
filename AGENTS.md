# AGENTS.md

## Structure first (highest priority; overrides every other rule in this file and in any other instruction file of this repo)

The target structure is [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Read it
before changing code. Every change moves the tree toward it or leaves the
distance unchanged; none moves it away. `archive/` is retired material, not
instructions: never follow it.

**New model or feature: build it from its definition, on our structure.**

1. Inspect the architecture: official config, layers, math, formats.
2. Map it onto ARCHITECTURE.md: which shared families, plan ops and kernels
   already cover it, and what is truly new. State that map in the change.
3. Build only the new parts, ourselves, in the shared layer, designed for
   gfx1151 from its measured ceilings and the math.
4. Test against an F32 CPU reference built from the model's own definition.

- Never paste or port an external implementation (llama.cpp or a fork,
  upstream gufo, vLLM, SGLang, Kyojin, strix-llama.cpp, ...) to get something
  running, and never keep a "temporary" external-derived path. External code
  and papers may be read to confirm math, formats and expected numbers: a
  reference, not a source. Libraries we link (hipBLASLt, ...) are fine;
  copied kernels or model code are not.
- External implementations are not the authority on correctness or design,
  and not a target to match. Correctness comes from the model's definition,
  our reference built from it, and measured quality on reference data. A
  difference from an external result is a question to investigate against
  the definition; do not copy their choice to make it go away.
- The goal is to beat the best external number in speed and quality, not
  parity. A loss against an external implementation is a bug, fixed by our
  own design.

**Keep the structure.**

- Extend the shared layer instead of copying. No per-model copy of a kernel
  or host helper that computes the same math; generalize the existing one.
- Dependencies point down only: serving, models, families, runtime, kernels,
  platform. No model type or model name in serving; no model includes
  another model.
- A new model or feature must fit the registry, the plan and the add-term
  contract. If it does not fit, change ARCHITECTURE.md in the same change and
  say why; do not route around it.
- Fusion and fast paths are plan rewrite rules gated by a kernel's shape rule.
  No route decided by mutable state left by an earlier call, by a model's
  exact dimensions, or by a negated identity test (`profile != X`,
  `arch != "y"`).
- No new fixed caps. Limits are capacities set at load; a real kernel limit
  is that kernel's shape rule.
- Delete dead code and the replaced path in the same change. No switch or
  environment variable keeps a losing path alive.
- A design choice that has a simpler alternative states both, with numbers
  (lines, launches, measured time). Without numbers, take the simpler one.
- Do not build generality before a real user of it exists, or a fused or
  specialized variant before the shared kernel it specializes exists.
- Documents: ARCHITECTURE.md, measured results (KNOWHOW and the model
  result pages) and user documentation only. Commit no plan, brief, survey,
  hand-off or status file; keep task briefs outside the tracked tree.

**Accept by net gain over production.**

- Adopt a candidate when, against what production runs today, it is better
  on at least one of speed and accuracy/quality, and the other loses only a
  small amount. State both numbers and the loss rate with the decision.
- Never discard a net gain because it misses a pass criterion. When a
  criterion blocks one, fix or relax the criterion in the same change and
  record why in KNOWHOW. Do not tighten criteria beyond what the decision
  needs.
- Correctness bugs are defects, not trade-offs: a wrong answer against the
  model's own definition, a crash, a cross-session or cache leak.
- Structural refactors may change output bits. Byte identity is never a
  gate, only a shortcut to skip a measurement.

## Platform and build

Production packages target Linux x86-64 AMD Strix Halo (`gfx1151`); Windows
is a supported native build target for development. CMake owns
compiler flags, dependencies and installation; Nix supplies the pinned toolchain.
Linux source-build prerequisites are in [README.md](README.md#build-from-source).

```sh
nix build                              # production package, no tests/tools
./result/bin/gufo diagnose
nix build .#checks.x86_64-linux.pr      # bounded hosted CPU/repository checks
nix develop                            # GPU development and reference tools

# Same production build without Nix, with the documented dependencies installed
cmake --preset release
cmake --build --preset release --parallel 4
```

Stage only task-owned paths before Nix builds; flakes include tracked files.
Measure performance with `result/bin/gufo` or `build/release/gufo`. Preserve
compiler/dependency versions when comparing results.

## Iteration workflow

- Per work item: implement, have a second reviewer (another agent or
  Codex thread) review the code, fix, and re-review. Keep each loop near
  10–20 minutes.
- Do not run per-item model, session, integration or timing windows. While
  iterating, run only the build and the CPU/unit tests that catch compile and
  unit errors.
- After all items are done, run one combined pass: integration/correctness and
  performance together. Diagnose and fix its failures, then rerun only the
  affected checks.
- No change may wait hours on its own verification cycle.
- On gfx1151, read and keep [docs/GFX1151-KNOWHOW.md](docs/GFX1151-KNOWHOW.md)
  current: record every measured result, kept or rejected, there in the same
  commit, and do not re-measure what it already records. An idea it records
  as rejected only for byte identity is open again.

## Focused tests

Formatting and Python repository checks may run on the editing host; they do
not need the remote GPU. Before committing C++ changes, run the shared CI check:

```sh
nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py
# Add --fix to apply formatting, then rerun the check.
```

Run the smallest check covering the change. `gpu-test` is RelWithDebInfo with
assertions enabled. Build only the affected target during iteration:

```sh
nix develop -c cmake --preset gpu-test
nix develop -c cmake --build --preset gpu-test --target <test-target>
nix develop -c ctest --preset gpu-full -R '^<test-name>$' --output-on-failure
```

The same CMake/CTest commands work outside Nix. `cmake --build --preset pr`
runs the hosted contract suite after configuring `cpu-test`. Full CPU checks,
sanitisers, GPU/operator/model checks and H3 quality tools remain available
locally; see [docs/TESTING.md](docs/TESTING.md). Do not run full model sweeps,
video generation or duplicate suites for routine edits. A missing-model skip
is not a quality pass. Broaden checks when shared behavior changes or failures
expose risk.

Text API functional/regression tests live in [tests/functional/](tests/functional/README.md).
Select suites explicitly. Model-specific changes need the affected model/modes;
use all four profiles only for shared behavior changes. Run correctness on the
candidate; use main for matched affected timing controls and suspected regressions,
not a duplicate full correctness run. Reuse baseline evidence only when revision,
toolchain, harness, model, settings and cache history match. Include `long-context`
and `cache` for continuation changes; verify loaded mode and actual drafts.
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
diff to select affected metrics; unrelated timing variance does not justify
another full matrix.
For reported coding-agent loops, also replay the affected workflow with
`tests/functional/pi_agent.py`; retain its sessions and inspect actual tool results.
Retain numerical quality tests and the standard speed benchmark. Keep these
tests in `tests/functional/`, outside hosted model CI; avoid full sweeps.

## Profiling and kernels

Apply [.agents/skills/optimize-kernel/SKILL.md](.agents/skills/optimize-kernel/SKILL.md).
Use `tools/bench/build.sh` for standalone HIP experiments,
`tools/bench/gfx1151_peak.hip` for measured hardware ceilings,
`tools/prof/prof.py` for pipeline/wall-time profiles, and
`tools/prof/isa_mix.py` for instruction analysis. Adoption is by net gain
(Structure first); the adopted path becomes the default, without extra
switches.

## Development

- Keep a model's config, weight map, layer graph, tests and tools with the
  model. Kernels, executors and helpers live in the shared layers.
- Use the shared Qwen control-token constants for framing; see
  [src/models/qwen/AGENTS.md](src/models/qwen/AGENTS.md). Inspect their definitions
  when reviewing or changing behavior, and keep reference fixtures independent.
- Put Windows-specific code in `src/core/platform/`: one leaf per OS facility
  (files, pages, sockets), whose sources may branch on `_WIN32` or split into
  `<leaf>_posix.cpp`/`<leaf>_windows.cpp` selected in CMake. Outside it and
  vendored code, call the leaf, with no `windows.h` or `_WIN32`/`_MSC_VER`
  checks. POSIX code moves into a leaf, verbatim, once it gains a Windows
  counterpart. Never emulate POSIX with macros or copy a file per OS; when the
  logic itself differs, add `<file>_windows.cpp` beside it.
- Use one canonical long option and backend name per behavior; avoid aliases.
- Use `gh` for GitHub operations after checking `gh auth status`.
- Follow Conventional Commits with a single-line message. Title pull requests
  according to [the release policy](docs/RELEASING.md); squash merging retains
  that title on `main`. Mark breaking changes with `!` in the title, and leave
  version and changelog updates to the release workflow.
- Prefer `jj` when available (`jj version`); otherwise use Git.
- Follow the user's remote workflow and preserve unrelated work.
