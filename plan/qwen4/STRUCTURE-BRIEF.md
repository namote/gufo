# Brief: one `qwen4exp` engine with a single profile table

Decided 2026-12-04 by the user ("구조는 더 깔끔하게", option "all"). Start after
the Qwen4 UD-Q4_K_XL upload work is merged into the tree and before any upstream
Qwen4 kernel is imported; imported kernels then land directly in the new
layout.

## Why

The engine in `src/models/qwen38_flash_next` now runs two size profiles of the
GGUF architecture `qwen4exp` (Qwen3.8-Flash-Next and Qwen4-35B-A3B), and more
will follow. Its profile knowledge is scattered:

| Fact | Where it lives today |
| --- | --- |
| Profile dimensions | `config.cpp` `kProfiles` / `MatchGeometry` |
| Precision choices | `route_policy.hpp` `PrecisionPolicyFor` |
| Kernels qualified | `config.hpp` `GeometryHasKernels` |
| Upload re-encoding of formats the kernels do not decode | being added by the UD-Q4_K_XL work |
| MTP draft cost table | `mtp_costs.hpp` (Flash-Next values only) |

Shape routes are decided by predicates re-evaluated at every call site, so it
is hard to see which kernels one model actually runs, and there is no place for
profile-specific kernels.

## Target

1. **Package and namespace.** `src/models/qwen38_flash_next` becomes
   `src/models/qwen4exp`, namespace `gufo::models::qwen4exp`. Tests
   (`tests/models/qwen38_flash_next`), tools (`tools/qwen38_flash_next`) and
   CMake targets follow (`gufo_qwen4exp`, `qwen4exp_<name>_test`, CTest names
   `qwen4exp.<name>`; update `cmake/Checks.cmake`). Model documentation pages
   (`docs/models/qwen3.8-flash-next/`) stay: they describe a model, not the
   package. Update links.
2. **One profile table.** `profiles.hpp`: a `ProfileTraits` struct per
   `Profile` (rename `Geometry` to `Profile`) holding the dimensions, the
   precision policy, the upload format rules, whether the kernels are
   qualified, and the MTP cost table. Defined once, with an exhaustive
   `switch` or a `constexpr` table indexed by the enum, so a new profile does
   not compile until every field is decided. `config.cpp`, `route_policy.hpp`,
   `device_model.cpp`, `mtp_costs.hpp` read it; the scattered definitions go.
3. **Routes decided once.** The executor builds its `RoutePolicy` from the
   config at load and keeps it; call sites read the stored decision instead of
   calling the predicates again. The predicates stay pure and tested.
4. **Kernel layout.** Shared and Flash-Next kernels stay where they are.
   Profile-specific kernels imported from upstream go under
   `kernels/rocm/qwen4/`, each with the provenance of the upstream file it came
   from (path and upstream commit) in its header comment.

## Must not change

- Device code of the existing Flash-Next kernels: do not move a kernel or a
  helper it uses between translation units (`kernels/rocm/kernels_internal.hpp`
  explains why). The namespace rename changes mangled symbol names only.
- Anything persisted or user-facing: continuation cache keys and persistence
  identity strings (`model_kind`, template ids), CLI flags and their spellings,
  served model names, log event names that scripts read, file formats,
  `--hc-mode` sidecar names. Grep the serving tools (`tools/serving/`) and the
  installed copy's expectations before renaming anything they parse.
- Behaviour: Flash-Next and Qwen4 must produce the same tokens and logits as
  before the refactor.

## Verification

- CPU: the full hosted list (`cmake --build --preset pr` equivalent in the
  pinned container) plus every renamed test.
- HIP: full `gufo` build and `-fsyntax-only` of every changed HIP file.
- Format: `tools/ci/check-format.py` (clang-format 21 is in the pinned
  container's Nix store).
- GPU (lead runs it in the next timing window): Flash-Next c03 greedy outputs
  byte-identical to the deployed binary on the short, mid and long prompts of
  `build/q4perf`-era checks, and Qwen4 logits on the 5- and 10-token prompts
  identical to the pre-refactor build.
- One commit per step (rename, profile table, routes-once, kernel layout) so
  each is reviewable, each building on its own.
