# I7b notes

Running log of [I7B-BRIEF.md](I7B-BRIEF.md); design and decision table in
[I7B-DESIGN.md](I7B-DESIGN.md). No GPU, model or server run in this stage.

## 2026-11-29

- Read PLAN §3 I7, I7A-DESIGN, I2-DESIGN, AGENTS, KNOWHOW (typical
  acceptance V3-2/U4-4/11-10, pinning #1249 V1/V2, time-shared scheduler
  11-11, V2-9 agreement stop reverted), upstream Inkling docs
  (`docs/internal/models/inkling-2-mini/{README,EXPERIMENTS}.md` at
  `upstream/main` 71440da3).
- Findings that differ from the brief's premises:
  - Upstream DSpark has no p/q rejection sampling: verification is coupled
    and exact (equal to AR draw for draw); rejection sampling is listed as
    "not exact, not taken". Its calibration only sizes the width.
  - "Pins" are long-term pinned GPU-visible host buffers, not hot weights.
  - Prompt lookup and the decode MALL prefetch are already in Inkling
    (upstream port).
  - Inkling never gets a sampler reasoning budget (its output starts
    `kAuto`), so the runner's block state must guard thinking.
- Design written (I7B-DESIGN.md).

### Implemented

| File | What |
| --- | --- |
| `src/core/typical_acceptance.hpp` (new) | `kTypicalEpsilon`, `kTypicalDelta`, `TypicalProposal` moved verbatim from Flash-Next |
| `src/models/qwen38_flash_next/mtp_sampling.hpp` | using-declarations of the moved names (same code) |
| `src/models/inkling2/typical.hpp` (new, host) | `TypicalBlock` (kText, kToolBody), `KeepTypicalDraft` |
| `src/models/inkling2/runner.cpp` | `Resolve(..., relax, ...)`: a rejected drafter row may be kept by typical acceptance; row logits from host rows or `ReadVerifyRows` for device-sampled rows; `relax` = 0 for copies; `cal_typical_` + `TypicalOpen`; `DeviceProbe` with `PollDevice`/`DeviceUsable` |
| `src/models/inkling2/engine.cpp`, `dspark.cpp` | readback and staging buffers through `hip::HostAllocations` |
| `src/cli/serve/inference_backend.cpp` | `supports_typical_acceptance = use_dspark` (Inkling branch) |
| `src/cli/sampling_options.hpp`, `src/cli/serve/openai_chat.cpp`, `src/core/sampling.hpp`, `src/cli/serve/text_generation_backend.hpp`, `docs/SERVER.md` | wording for Inkling DSpark |
| `src/models/inkling2/tests/typical_test.cpp` (new, CTest `inkling2.typical`) | blocks, rule, guards, exact when off/greedy/seeded greedy (draw state untouched), repetition guard and published exact window |
| `plan/inkling2/I8-CHECKLIST.md` §4, §5 | I7b measurements |

### Build and tests (CPU, b1)

- `build/b1/build.sh inkling2_typical_test qwen38_flash_next_mtp_sampling_test openai_chat_test inkling2_policy_test inkling2_plan_test inkling2_framing_test inkling2_descriptor_test`: OK.
- `build/b1/build.sh --run sh -c 'cd /build/obj && ctest -R "^(inkling2\.(typical|policy|plan|framing|descriptor|probe|text|weights|cache_tree|state_memory|kvarn)|qwen38_flash_next\.mtp_sampling)$" --output-on-failure'`: 12/12 passed.
- `build/b1/build.sh gufo inkling2_spec_test inkling2_bench inkling2_cache_test inkling2_typical_test`: rc 0, no new warnings in touched files (log `build/b1/tmp/i7b-build.log`).
- `build/b1/checkfmt.sh`: touched files clean (clang-format applied only to them).

### Review (separate Claude reviewer, round 1): no P0/P1

| # | Finding | Fix |
| --- | --- | --- |
| 1 P2 | Typical keeps could land in the exact calibrations (non-coupled sampled requests in `cal_`, shared with greedy; a cycle entering text mid-way in `cal_coupled_`) | Relaxing decided once per cycle (`relax = 0` unless `TypicalOpen` at the start); `TypicalOpen` no longer requires coupling; second table `cal_typical_plain_` |
| 2 P2 | `/props` could say on when the runner cannot run DSpark | `supports_typical_acceptance = use_dspark && multi_token_decode` |
| 3 P2 | No CPU test of `Resolve`'s use of the rule (relax, RNG publication per path, readback row, logprobs) | Not refactored (Resolve is HIP-side runner code); covered by the I8 items: `inkling2_spec_test` typical-off equality, plus a seeded typical-on DecodeStep vs DecodeBatch-lane check added to I8-CHECKLIST §4 |
| 4 P2 | Pinned buffers released without draining copies | engine `~Impl` synchronizes `ds`/`ps`/`dps` before destroying them; drafter `~Impl` `hipDeviceSynchronize()` before `Reset()` |
| 5 nit | Probe errors without `hipGetErrorString` | added |
| 6 nit | SERVER.md wrap; raw-completion wording for Inkling | reflowed; sentence states Inkling's block-state rule for raw prompts |
| 7 nit | test links all of `gufo_inkling2` | kept (as the other CPU tests) |

### Re-review (round 2): all findings resolved, no new P0/P1

- Applied its optional nits: `cal_typical_greedy_` renamed `cal_typical_plain_` (uncoupled proposals of top-k/top-p/constrained sampled requests); design table states that every random-sampling request may relax, each kind with its own calibration.
- Known gap (accepted by the reviewer): `Resolve`'s `relax` and RNG bookkeeping after a typical keep are covered only by the I8 GPU checks, not by a CPU test.
- After the fixes: `build/b1/build.sh gufo inkling2_spec_test inkling2_bench inkling2_cache_test inkling2_typical_test qwen38_flash_next_mtp_sampling_test` rc 0; CTest `inkling2.{typical,policy,plan,framing,descriptor,probe,text,weights,cache_tree,state_memory,kvarn}`, `qwen38_flash_next.mtp_sampling`, `openai_chat_test`: 13/13 passed; final `build/b1/build.sh gufo` after the rename rc 0; `build/b1/checkfmt.sh` clean for the touched files.
