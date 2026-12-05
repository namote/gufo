# Brief: qwen4exp cleanup and bug fixes (from the 2026-12-05 review)

Source: the five read-only reviews in the session scratchpad
`/tmp/claude-1000/-home-m2on-projects-gufo/df54bf79-1910-4869-a684-e8450cbe6ae4/scratchpad/review/`
(`A-policy-upload.md`, `B-executor-stages.md`, `C-batch-mtp-state.md`,
`D-kernels.md`, `D2-kernel-bodies.md`). Read the ones your track names; item
IDs below refer to them (A:, B:, C:, D:, D2:). Re-check each finding in the
code before acting on it; drop it with a one-line reason if it does not hold.

## Goal

Fewer special cases, one place per rule, no copies, bugs fixed with tests.
The production pack (Flash-Next c03 EXL3) must stay byte-identical: every
commit keeps c03 device code identical per `tools/prof/kerncmp.py` for the
kernels c03 launches, unless the track says "device code" and kerncmp shows
only the intended symbols changed with identical bodies. Nothing may change
numbers on any profile except where listed under "Held" (do not do those).

## Tracks (one agent each; disjoint files)

### P: policy, config, upload (src/models/qwen4exp/{profiles,route_policy,config,weights,exl3_*,native_metadata,ngram,host_reencode,mtp_*}.*, runtime/device_model.*, runtime/blaslt.*)
1. A: binder format lists derived from `UploadEncodingFor` by role (fixes BF16
   alpha/beta and F16 inject drift); CPU test for every role x format.
2. A: `--hc-mode q8` on GGUF: reject or record the effective mode (identity
   must not split); calibrated HC sidecar optional MTP mixers.
3. A: EXL3 path generic: pack name and `row_dim != 160` checks from the
   profile table; ngram `OpenExl3` geometry set before workers start.
4. A: dead code: `mtp_costs_measured`, the `router_f32` upload branch (keep
   the policy field only if a test needs it; else remove), duplicate
   `HcDownDeepF16`/`HcDownSiluQ8` (if host-side enum), RoutePolicy fields only
   tests read (move to the test or delete), `dynamic_draft_vocab.hpp` + test if
   nothing wires it (check git log for intent first).
5. A: Flash-Next numbers in generic code: `BlasLt` hidden default,
   `MtpCycleCosts` 262144 cap, `FlashNextKvName` -> generic name, `OwnBf16`
   indexer row sizes, display/model name into `ProfileTraits` (C: item 9).
   Duplicate half/row-size helpers -> one. Split the device_model uploader's
   four stages into named functions if it stays a verbatim move.

### X: executor host runtime (src/models/qwen4exp/runtime/executor*.{hpp,cpp}, engine.*, continuation_*, kvarn_plane.hpp, abliteration.*)
Commit in this order, each commit building and passing CPU tests:
1. Bugs: C:B1 (map trunk KV rows for every cohort item before any MTP work;
   drop only the failing session) with a GPU session test that exhausts the
   pool inside an MTP cohort; C:B4 (settle; restore the controller if
   `Choose` mutates); C:B5; B: n-gram advance on failed read; B: stale
   `q8t_src_` on the MTP input (fixed by item 2's reset at pass entry); C:B3
   guard; C:B2 (KVarN snapshot mutable-spare sizing: treat records as row
   regions or exclude them from the mutable prefix; count spares in the
   reserve) with a KVarN k4/k6/k8 snapshot save/restore test.
2. B: Structure 1: `StagingCache` and `PassHandoff` (and C:10's pending
   epilogue flags) with `Reset()`, reset at every pass entry; `DispatchState`
   covers both.
3. B: Structure 2: `FormatPolicy` decided once in Create replacing the ~20
   `output().exl3 != nullptr` tests, verbatim behaviour; drop
   `kGdnChainExl3`, `exl3_prefill_chunk_rows`, the constant ternaries, the
   unreachable `fresh.size()` check.
4. B: Structure 3/4: HC four-lane combine and vec4 epilogue legality and the
   `DenseF16Route` thresholds into `route_policy.hpp` with CPU tests; mark the
   Qwen4 shapes that take the F16 route by an unmeasured threshold as
   `TEMPORARY(unmeasured)` in the list in SKILL.md's sense. Host side only.
5. Dedup: C:1 `ProjectLayerInputs` + abliteration sites shared by single and
   batch paths; C:2 one MTP cache-store; C:3 `PooledBlocks` helper; C:4 KVarN
   frontier helpers in `kvarn_plane.hpp`; C:5 named constants (batch 8, draft
   7); C:6 snapshot magic table; C:7 small duplicates; B:5/6/7 (score-pack
   body, recurrent commit loop, `Config::LinearLayerCount`, stored indexer
   capacity); B:8 derive the wide-arena row bytes.
6. Text: stale k4v4 / Flash-Next / layout comments and messages (B:10, C:8).
Keep the launch sequence of every pass identical (a dedup that reorders
launches is a separate, measured change: do not do it here).

### K: device code and launchers (src/models/qwen4exp/kernels/rocm/**, tests of kernels)
1. Launcher checks: D: silent returns in `Attention`, `SelectBlocks`,
   `RotateKvRows` become exceptions before any launch; `PrefillExperts`
   `used > 32` before the bucket build; D2: inject stride check in the
   `HcCombineF16`/`HcCombineMoeF16` launchers, `GatedDeltaNet` `d == 128`,
   `RouterTopK`/`RoutedCompact` capacities, `MoeEpilogueVec4F16` dim/alignment,
   `HcMixEpilogue` streams, `QuantizeQ8Tiled` k % 32. Host code only: kerncmp
   must show every device symbol identical.
2. Remove the Flash-Next default arguments on shared launchers in
   `kernels.hpp` (update tests); mmq glue decisions (`K == 640 || 512`,
   `M == 320 && K == 10240`) passed in from the route policy (coordinate
   by reading P's route_policy changes; you own the launcher side);
   route-keyed `CodeObjectUse` so c03 does not load Qwen4-only objects.
3. Device dedup (risk device code): merge `qwen4/wmma_attention`,
   `qwen4/dense_gemm`, `qwen4/routed_down`, `qwen4/hc_mix_fused` into the
   generic kernels as template parameters where the bodies differ only by
   constants (`InjectParts` byte-identical); one tiled-Q8 quantizer helper
   (D2: 8 copies); `MoeEpilogueExact4Kernel` vs `Vec4<float>`; delete
   `Exl3Gather` and the test-only non-raw EXL3 prefill path if nothing
   reaches it; dead router/MoE/HC instances no profile reaches. Rule: c03's
   launched kernels must stay byte-identical per kerncmp; Qwen4's merged
   kernels must be byte-identical to the current Qwen4 copies, or, if the
   compiler changes them, list the symbols and keep the change only if the
   op tests pass bit-exact; otherwise keep the copy and note why.
4. Op tests for the 13 untested launchers, `PleGate`/`PleInject` first.
5. Stale comments (D: list).

## Held (measure later or ask the user; do not do in this pass)
- `bf16_matrices_as_f16` narrowing (A; changes Qwen4 output).
- Unifying the attention dense prefix across formats (B:2; output).
- DeltaNet prefill vs decode q/k normalisation mismatch (D2; output; record
  in KNOWHOW, the `recurrent.hip.cpp:883` comment must be corrected to say
  which splits are bit-equal).
- Speed: `RmsNormRows` fast path for Qwen4 widths, `select_chunk` 20 at 1M,
  skipping the K/V zero-fill, F16-route thresholds re-measured on Qwen4. These
  go to the Flash-Next/Qwen4 performance stage after this cleanup.

## Rules
No GPU during this stage except building (the lead runs one combined GPU pass
after all tracks merge: c03 greedy identical, Qwen4 accuracy set, the new GPU
tests, matched timing). CPU tests `ctest -R qwen4exp` and `check-format` pass
per commit. Single-line Conventional Commits with the attribution lines, never
push, second-reviewer review per track (a Claude subagent reviewing the diff;
verify each finding before acting). Record any measured result in
`docs/GFX1151-KNOWHOW.md` in the same commit. In the hand-back: commits,
items done, items dropped with reason, kerncmp summary per commit.
