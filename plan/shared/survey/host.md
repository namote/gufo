# Survey: host code duplicated across engines (brief items 2, 3, 4)

Read-only survey of the main checkout at `af636b38d` (branch
`ai-tools/port-u4f`). Scope: host code in `src/models/*` (runtime,
policies, abliteration/steering, KV and session plumbing, MTP, snapshots,
upload), `src/core`, `src/cache`, `src/ext`, and the model runners in
`src/cli/serve/inference_backend.cpp`. LoRA loader read from
`origin/feat/ds41-experimental` @ `b8973ccb0` (`git show`). Device kernels
belong to the kernel survey; they appear here only when a host decision
picks them (the route rule) or when the session layer needs new ones.

Engines with real host runtimes: `qwen` (Qwen3.8-27B, `hip/`), `qwen4exp`
(Flash-Next, Qwen4-35B-A3B), `deepseek_v4_flash` (DS4, C-style
`runtime/rocm_graph.cpp`), `inkling2`. `minimax_h3`, `qwen3_tts`,
`qwen3_asr`, `embedding_gemma2`, `qwen_image_21` share none of the text
plumbing below (no KV pool, cache adapter, speculation or abliteration) and
are left out except for upload helpers.

Risk labels as in the brief: **identical-expected** (pure host move;
kerncmp holds because no device TU changes), **device code** (a kernel TU
changes: kerncmp + quality/speed), **output** (tokens or cache bytes may
change: held until quality/speed pass). A host move can still change
behaviour (timing, memory) without changing device code; that is noted as
"behaviour" in the risk column.

## Summary table

| # | Concept | Models | Difference | Proposed home | Risk | Payoff |
|---|---|---|---|---|---|---|
| H1 | Abliteration / steering host model (profile, settings, identity, device words, plan, table, dynamic trigger) | qwen (27B), qwen4exp | Types already shared (`qwen/abliteration.*` is the core, qwen4exp wraps it). 27B: one profile, no `add`, no combination, no trigger, no upload. Flash-Next: all of it, plus `PlanAbliteration`, `AbliterationTable` with leases, `DynamicAbliteration`. `cli/serve` depends on `models::qwen::` types. | `src/core/adapt/` (session additive layer, §3.2) | identical-expected (host move); feature parity for 27B is output-neutral when OFF | High: one implementation for every model, prerequisite for LoRA |
| H2 | Per-session additive hook sites + route exclusions | qwen, qwen4exp; ds41 branch (direction adapter + LoRA, engine-wide) | Same sites (writer output before residual/HC, post-layer residual) hand-coded per engine; fusions excluded ad hoc (`!ablation.on()` x3 in `executor_hc.cpp`; 27B drops the whole FP16 prefill) | `core/adapt` hook API + per-model `AdaptationSchema`; route rule in each model's route table (§3.2.5) | identical-expected while OFF; device code for new LoRA kernels; output when ON | High |
| H3 | KV-block retention for the component cache (`RetainedBlock`, `retained_` weak map, `OnlyRetained`) | qwen, qwen4exp | Near-verbatim. 27B drains the **shared executor stream** before retaining; Flash-Next waits only for the session's own writes (comment: draining made capture wait for a peer's prefill) | `src/core/hip/kv_block_retention.hpp` | identical-expected for qwen4exp; behaviour (stall fix) for 27B | Medium |
| H4 | `cache::Adapter` implementations (slot state, row regions/pieces, private-piece capture/load, `Validate`) | qwen (1422 lines), qwen4exp (1289), inkling2 (777) | Same skeleton; component inventories differ (27B: frontier, KVarN sink/tail, DFlash draft; FN: pooled/raw keys, PLE, MTP planes; inkling2: window streams over `mem::Region`) | `src/cache/row_adapter.hpp` (base over a model component table) | identical-expected for device; cache bytes must stay identical (continuation tests) | Medium, late |
| H5 | Continuation layout / metadata (`ContinuationPart`, `ContinuationMetadata` with abliteration record, overflow product) | qwen, qwen4exp | Same file shape (180 lines each), different parts; abliteration record shared only through `qwen::` | Keep per model; move `RecordImage/ImageMatches` + overflow helper to `core/adapt` and `cache/` | identical-expected | Low |
| H6 | KV pool creation and row-block admission in runners | qwen, qwen4exp (KvBlockPool); inkling2 (`mem::Region` pages); DS4 (own) | 27B sizes the pool by default (all sessions at full context), FN only with `--kv-pool-bytes`; 27B lacks `row_guard_rows`, `checkpoint_blocks_retained`, `progressive_row_admission`; different error/log text | `cli/serve` helper `KvPoolRows` used by both Qwen runners; `core/hip` `SizeKvPool` | identical-expected (host); behaviour if 27B gains progressive admission | Medium |
| H7 | Virtual-memory page backends | qwen4exp (`core/hip/scratch_arena_vmm.cpp`), inkling2 (`src/ext/session_state_hip.cpp`) | Two HIP VMM backends with the same calls and two translation-flush methods; 27B arena: 31 plain `hipMalloc` sites, DS4 own allocator | `src/core/hip/vmm_pages.{hpp,cpp}` under both `ScratchArena` and `mem::Region` | identical-expected (host) / behaviour (flush) | Medium (27B could adopt transient scratch) |
| H8 | Speculative width policies (draft length per cycle) | qwen4exp `MtpLengthController` + `mtp_costs.hpp`; qwen `DFlashLengthController`; inkling2 `DsparkCalibration/Costs/Backoff`; DS4 `ds4_dspark_*` | All maximise E[emitted(W)] / cost(W, depth, occupancy) with censored full acceptance; differ in acceptance model (per-depth EMA, geometric mean, calibrated draft probability), cost source (static table vs running EMA) and back-off | `src/core/speculative/width_policy.hpp` (acceptance model, cost model, back-off as parts) | output for seeded sampled requests (width changes RNG draws); greedy output unchanged | Medium (confidence rule and back-off reach all models) |
| H9 | Prompt lookup / n-gram drafts, typical acceptance | qwen, qwen4exp, inkling2 | `core/speculative/prompt_lookup.hpp`, `core/typical_acceptance.hpp` already shared; qwen4exp keeps its own `ngram.cpp` (547) + `exl3_ngram.cpp` | finish moving into `core/speculative/` | identical-expected | Low |
| H10 | Per-lane batch failure handling | qwen4exp (`BatchOutcome` per lane), inkling2 (per-lane `current_exception`), qwen 27B + DS4 (one throw fails the batch) | Two models isolate a failing lane, two do not | `TextModelRunner` helper (`RunLanes`) in `cli/serve/text_model_runner.*` | identical-expected; behaviour for 27B/DS4 | Medium (robustness) |
| H11 | Route / profile tables | qwen4exp `profiles.hpp` + `route_policy.hpp`; qwen `gemm_route.hpp` + `hip/execution_policy.hpp`; inkling2 `hip/fast_plan.hpp`, `dense_precision.hpp`; DS4 inline (`dense_f16(...)` in `rocm_graph.cpp`) | Only qwen4exp states rules as legality / instance / measured tables with a compile-time exhaustive profile table; others are ad hoc | `src/core/route/` vocabulary (MatrixShape, roles, `Exposure`); each model keeps its instance tables | identical-expected (constexpr host) | Enabler for H2 |
| H12 | Host re-encode and float/half helpers | qwen `weights.cpp` (`FloatToHalf`, `FloatToBf16`, q8_0 ref), qwen4exp `host_reencode.*`, inkling2 `dspark_layout` (`QuantizeBf16ToQ8_0`), `core/quant/ggml_gemm.cpp` (`Bf16ToFloat`), ds41 `lora_adapter.cpp` (`HalfToFloat`) | Same conversions written 4-5 times; Q8_0 rules differ (FN: F16-rounded scale for Q6_K; inkling2: llama.cpp rule byte for byte) | `src/core/quant/host_convert.hpp` + `core/quant/reencode.*` (named rule per encoder) | output if a rule changes; identical-expected when each caller keeps its rule (hash uploaded bytes) | Medium |
| H13 | Upload encoding by role | qwen4exp `route::UploadEncodingFor(role, type)`; inkling2 `DensePrecision`; qwen type acceptance lists in `weights.cpp`; DS4 `tensor_expect_layout` | Only FN has a role -> encoding function | `core/upload/encoding_policy.hpp` (role + stored format -> device format) with per-model tables | identical-expected | Medium |
| H14 | Snapshot paths | DS4 uses `TextRunnerSnapshot` (`Snapshot/RestoreOrFork/Persistent*`); qwen, qwen4exp, inkling2 use the component cache | Two snapshot APIs in `TextModelRunner` | Move DS4 to `cache::Adapter` when it is next touched; then drop the legacy virtuals | behaviour (cache) | Medium |
| H15 | Runner boilerplate in `inference_backend.cpp` | Qwen, DS4, Flash-Next runners (inkling2 runner in `models/inkling2/runner.cpp`) | `Require*State` dynamic_cast pairs x4, Descriptor/ResourceClaim/Tokenize/RowBlocks repeated; Qwen prompt/abliteration contexts already shared in the file | `TypedRunnerState<T>` + `Require<T>` template; move Qwen prompt contexts to `cli/serve/qwen_prompt.*` | identical-expected | Low |

## 2. Host concepts duplicated across engines (details)

### 2.1 Abliteration / steering (H1, H2)

Files: `src/models/qwen/abliteration.{hpp,cpp}` (421 + 801 lines; schema v1/v2,
D18 rank-k subspaces, projected kind, norm preservation, additive `mode:add`,
trigger, settings identity, device words, combination, Gram-Schmidt,
continuation record), `src/models/qwen4exp/abliteration.{hpp,cpp}` (table
with leases, `PlanAbliteration` block planning, union bases, triggers),
`qwen4exp/dynamic_abliteration.*` (R2 detectors), device ops
`qwen/hip/ops/abliteration.hpp` + `qwen/hip/kernels/abliteration.hip` and
`qwen4exp/kernels/rocm/abliteration.hip.cpp` (both include the shared row
body `qwen/hip/kernels/abliteration_row.hpp`).

What is already shared: the profile/settings types and the row body. What is
not:

- **Feature split.** 27B loads one profile (`QwenGpuModel::CreateFromGguf(...,
  abliteration_profile)`), refuses `mode: add` (`qwen/hip/model_loader.cpp:505`),
  has no combination, trigger, union rows or runtime upload. Flash-Next
  has all of it in `qwen4exp/runtime/executor.hpp:477-521, 971-1080`
  (`ReserveAbliteration`, `PrepareAbliteration`, `PublishAbliteration`,
  `CombineAbliterationBlocks`, `AbliterationPool`, union rows). The
  planning code (`PlanAbliteration`, `AbliterationTable`,
  `DynamicAbliteration`) is pure host and model-agnostic apart from
  `hidden`/`layers`; it lives in `qwen4exp` only by history.
- **Hook sites, hand-coded per engine.**
  - 27B decode: `qwen/hip/decode_step.cpp:308-385` (attention/GDN writer,
    MLP writer, residual). Prefill: `qwen/hip/prefill_chunk.cpp:126-137, 805`.
    Batched decode: `qwen/hip/batched_decode.cpp:373-397, 739-750`
    (per-session spans, `kMaxDecodeBatch = 8 <= kQwenAbliterationMaxSpans`).
  - Flash-Next serial: `executor_hc.cpp:Combine` (`ProjectAbliteration(s_.block_out, ...)`,
    writer before HC inject), residual after the FFN combine in
    `executor_forward.cpp:640-725`; scoring `executor_score.cpp:155-226`;
    batched `executor_batch.cpp:1045-1080 (AddBatchSites), 1680-1735`.
- **Route exclusions, ad hoc.** Flash-Next `Combine` refuses three fusions
  when `ablation.on()` (`executor_hc.cpp:61, 79, 128`: fused next mixer,
  EXL3 MoE combine, `HcCombineMoeF16`), and a nonzero residual strength
  removes the next-mixer norm fusion (`executor_forward.cpp:643-656`). 27B
  turns off the **whole FP16 prefill** when ON
  (`prefill_chunk.cpp:136: half_prefill = abliteration == nullptr && ...`),
  because the FP16 GEMMs fuse the residual add. That is the coarsest
  possible exclusion: the FP16 GEMM could run with its residual-add epilogue
  split off.
- **Serving.** `cli/serve/inference_backend.cpp:102-260` holds
  `AbliterationPromptContext`, `DynamicAbliterationContext`,
  `SelectAbliteration`, `AbliterationContext` (salting), shared by the two
  Qwen runners. `ChatRequest` (`text_generation_backend.hpp:240-249`) stores
  `models::qwen::AbliterationOverrides`, so serving depends on a model
  namespace. `SetPromptContext` differs: 27B invalidates the slot on a
  settings change (`inference_backend.cpp:1505-1524`); Flash-Next swaps
  settings and relies on `AbliterationForState` + salted identities
  (`:3216-3232`).
- **Graphs.** Settings are device words read at launch time, so captured
  graphs survive strength changes; ON/OFF and residual ON/OFF change the
  launched kernel set. Flash-Next re-records a session's graphs on a
  detector-generation change (`executor_forward.cpp:65-75`); 27B folds route
  facts into `ExtendQwenGraphWorkloadIdentity` (`hip/decode.cpp:65-74`).
- **ds41 branch** (not on main): `core/direction_adapter.hpp` (GGUF
  `adapter.type = direction`, `project`/`add` per `blk.{L}.{site}`) and
  `core/lora_adapter.hpp`; both **engine-wide at load** (`--adapter`), with
  `Adapter::Identity()` in the cache identity. Two on-disk formats now
  describe the same direction edit (JSON v2 profile, GGUF direction adapter).

### 2.2 KV pool, row admission, retention (H3, H6, H7)

- `core/hip/kv_block_pool.*`, `kv_block_layout.hpp`, `kv_block_table.hpp`
  are shared by qwen and qwen4exp. inkling2 uses a different system
  (`src/ext/session_state*` `mem::Region` demand-mapped pages,
  `inkling2/state_budget.*`). DS4 keeps sessions inside `rocm_graph.cpp`.
- Runner side: `QwenTextRunner::MakeKvPool` (`inference_backend.cpp:1789-1830`)
  and the Flash-Next constructor (`:2790-2810`) size the pool differently
  and expose different `RowBlockPool` flags (`:1356` vs `:2926`): 27B lacks
  `row_guard_rows`, `checkpoint_blocks_retained`, `progressive_row_admission`.
- Retention: `qwen/continuation_adapter.cpp:1058-1132` and
  `qwen4exp/continuation_adapter.cpp:970-1077` share the `RetainedBlock`
  struct, the `retained_` weak-pointer vector under a mutex and the plane
  walk of `OnlyRetained` almost verbatim. The 27B version calls
  `hipStreamSynchronize(arena.stream)` under the lock; Flash-Next moved the
  wait outside the lock and narrowed it to the session's own writes after
  measuring the cross-session stall. The 27B copy still has the stall.
- VMM: `core/hip/scratch_arena_vmm.cpp` and `src/ext/session_state_hip.cpp`
  both drive `hipMemAddressReserve/hipMemCreate/hipMemMap` and both flush
  device translations (the second via a 4 MiB alloc/free, upstream #1308).

### 2.3 Continuation / snapshot adapters (H4, H5, H14)

Three `cache::Adapter` implementations with the same method set
(`Positions`, `PlanPrefill`, `BeginRestore`, `Transfer`,
`CapturePrivate[Piece]`, `LoadPrivate[Piece]`, `CopyRowsOut/In`,
`BorrowRowsView`, `RetainRows`, `Validate`, `Invalidate`). Flash-Next and
inkling2 also implement `PrefillCheckpointPositions`/`PrefillThrough`;
27B does not (it has `BeginPrefill/FinishPrefill/RollbackPrefill`).
`ContinuationLayout` in qwen and qwen4exp have the same structure and size
with model-specific `ContinuationPart` enums; the abliteration record
(`RecordAbliterationContinuation`, metadata word `abliteration`) is the only
shared member. DS4 bypasses the component cache entirely with
`DeepSeekTextRunnerSnapshot` and the persistent-snapshot virtuals
(`inference_backend.cpp:2465-2570`).

### 2.4 MTP / speculative policies (H8, H9)

| Engine | Proposer | Width controller | Cost source |
|---|---|---|---|
| qwen4exp | MTP head (+ prompt lookup, n-gram) | `MtpLengthController` (per-depth EMA successes/failures, censored tail, probe depth, AR retry) + `MtpConfidenceRule` (Kyojin tiers) | `mtp_costs.hpp` static ms tables per profile x depth x occupancy |
| qwen 27B | DFlash block drafter / MTP | `DFlashLengthController` (mean acceptance -> geometric survival) | relative-cost tables per greedy cohort size, Q8 variant |
| inkling2 | DSpark drafter (+ copy drafts) | `ChooseDsparkWidth`, `ChooseDsparkBatchWidths` with `DsparkCalibration` | `DsparkCosts` running EMA of measured times; `DsparkBackoff`, `CopyBackoff` |
| DS4 | DSpark | `ds4_dspark_serial_backoff`, `ds4_dspark_confidence_policy` | `ds4_dspark_cycle_cost` interpolated table (hundredths of a step) |

All four compute argmax over W of E[emitted(W)] / (draft cost + verify(W)).
`core/speculative/` already holds the verifier (used by 27B only), the
draft-backend interface (27B only), prompt lookup (three models) and
typical acceptance (qwen4exp, inkling2). The batched width allocation
(inkling2 `ChooseDsparkBatchWidths`, greedy marginal allocation) and the
confidence rule (qwen4exp) are each in one model only.

### 2.5 Route / profile tables, upload (H11, H12, H13)

qwen4exp is the model to copy: `route_policy.hpp` separates legality rules,
instance tables and measured choices, and `profiles.hpp` makes every
per-profile fact an exhaustive constexpr table (matches the memory rule
"named policy table, no negated identity gates"). 27B's `gemm_route.hpp` is
a route enum + rejection reasons; `execution_policy.hpp` resolves layer
routes and graph identity. inkling2's `fast_plan.hpp` maps tensor types to a
tier per layer. DS4 tests shapes inline. Upload: only Flash-Next has
`UploadEncodingFor(role, type)`; the conversion helpers are duplicated as
listed in H12.

### 2.6 Per-lane batch failures, runner boilerplate (H10, H15)

Flash-Next: `QwenFlashNextSession::EvaluateBatch/DecodeBatch` fill one
`BatchOutcome` per lane and the runner reports `steps[i].failure`
(`inference_backend.cpp:3545-3635`). inkling2 catches per lane
(`runner.cpp:1160, 1800-2168`). 27B `AdvanceBatch` and DS4 `DecodeBatch`
throw for the whole batch (`:1722-1760`, `:2307-2420`).

## 3. Proposed shared layer

### 3.1 Homes

| Home | Holds |
|---|---|
| `src/core/adapt/` | Session additive layer (§3.2): direction profiles (moved from `qwen/abliteration.*`), plan/table/leases and dynamic triggers (moved from `qwen4exp/abliteration.*`, `dynamic_abliteration.*`), LoRA (`lora_adapter.*` from the ds41 branch), GGUF direction adapter parser, session identity |
| `src/core/route/` | Vocabulary only: `MatrixShape`, `MatrixRole`, `Exposure` (what a route materialises), `RowTilesDivide`; per-model instance tables stay with the model |
| `src/core/speculative/width_policy.hpp` | `AcceptanceModel` (per-depth EMA, geometric, calibrated), `CostModel` (static table with occupancy/depth interpolation, running EMA), `Backoff`, `ChooseWidth`, `ChooseBatchWidths` |
| `src/core/hip/kv_block_retention.hpp` | `RetainedBlock`, retention map, `OnlyRetained` |
| `src/core/hip/vmm_pages.*` | One HIP VMM backend + translation flush under `ScratchArena` and `mem::Region` |
| `src/core/quant/host_convert.hpp`, `reencode.*` | half/bf16 conversions; Q8_0 encoders with the rule named (`kLlamaCpp`, `kF16RoundedScale`) |
| `src/core/upload/encoding_policy.hpp` | role + stored format -> device format, tables per model |
| `src/cache/row_adapter.hpp` | Optional base for `cache::Adapter` implementations (late) |
| `src/cli/serve/` | `RunLanes`, `TypedRunnerState<T>`, `KvPoolRows`, request member `adapters` |

Interface rule, as the brief asks: shape + format in, route decided once.
For host pieces that means the model builds a pure-data plan (route
plan, adaptation plan, width choice) from constexpr tables and the
session's settings before capture; launch sites read the plan.

### 3.2 Per-session additive layer (abliteration + steering + multi-LoRA)

Goal: `y += f_session(x)` after chosen matrices or at writer sites, chosen
per request, mixed freely in one batch, never touching weights, with OFF
bit-identical and launch-identical to today.

#### 3.2.1 Sources (immutable, identity = SHA-256 of file bytes)

```cpp
namespace gufo::adapt {
// Model-declared geometry; replaces the `placement` string check.
enum class SitePoint : uint8_t { kAttentionWriter, kMlpWriter, kResidual };
enum class MatrixRole : uint8_t { kAttnOut, kSsmOut, kFfnDown, kSharedDown,
                                  kExpertDown, kQ, kK, kV, kGate, kUp, /*...*/ };
enum class ExpertGate : uint8_t { kNone, kWeightBeforeDown, kWeightAfterDown,
                                  kSharedScalarGate };
struct MatrixDesc {
  std::string_view gguf_pattern;   // "blk.%u.attn_output.weight"
  MatrixRole role; uint32_t in, out, experts;
  ExpertGate gate;                 // how the model weights expert outputs
  InputBasis basis;                // kPlain, kHadamardSuh (EXL3), ...
  WriterSite writes;               // which writer site its output feeds
};
struct AdaptationSchema {          // one constexpr table per model profile
  std::string_view architecture, placement;
  uint32_t hidden, layers;
  std::span<const MatrixDesc> matrices;  // per layer, by role
};

struct DirectionProfile;  // today's qwen::AbliterationProfile, placement -> schema
struct LoraAdapter;       // core::LoraAdapter (ds41 b8973ccb0) + resolved MatrixId per target
}
```

- `DirectionProfile` keeps the JSON v2 schema and gains the GGUF direction
  adapter as a second parser (ds41 `core/direction_adapter.hpp`): one
  in-memory form, two file formats.
- `LoraAdapter` reuses the ds41 loader unchanged (F32/F16/BF16 halves,
  `alpha/rank`, expert-stacked `[experts][rank][in]`), then
  `Resolve(schema)` maps each `tensor` to a `MatrixId{layer, role}` and
  refuses targets the schema does not mark adaptable. Its `HalfToFloat`
  moves to `core/quant/host_convert.hpp` (H12).

#### 3.2.2 Session settings and identity

```cpp
struct SessionAdaptation {          // immutable, shared_ptr, null = OFF
  std::shared_ptr<const AbliterationSettings> directions; // projections + adds (today's type)
  struct Lora { std::shared_ptr<const LoraAdapter> adapter; float scale; };
  std::vector<Lora> loras;          // load order, at most kMaxSessionLoras (4)
  std::optional<uint32_t> dynamic_from;   // R2, as today
  std::string identity;             // 64 hex
  std::bitset<kMaxMatrixIds> matrices;    // matrices this session adapts
  std::bitset<kMaxSites> sites;           // writer/residual sites it touches
};
```

Identity: `directions`-only settings keep **exactly** today's
`AbliterationSettings::identity` (existing RAM/disk cache entries stay
valid); any LoRA part switches to domain `gufo-session-adapt-v1` =
SHA-256 over (directions identity or empty, each LoRA's gguf-sha256 and
the float bits of its scale, in order). `adapt::InputIdentity(input,
identity)` is today's `AbliterationInputIdentity` renamed; OFF keeps the raw
bytes.

#### 3.2.3 Device residency

- `AdaptationPool` per model, generalising Flash-Next's `AbliterationPool`
  (direction rows + union rows + leases): adds **LoRA slots** (A and B per
  (adapter, matrix), F16 by default, F32 for rank <= 16 if measured
  faster), allocated at upload, leased by every table/session that uses
  them, freed when the last lease drops. Capacity from
  `--adapter-pool-bytes`; a request that does not fit is a 400 at
  preparation, as "no free direction rows" is today
  (`Model::CheckAbliterationCombination`).
- Per-session device words: today's `DeviceWords` block(s) plus a
  `uint32_t lora_slot[kMaxMatrixIds][kMaxSessionLoras]` table (0xFFFFFFFF =
  none) and scales. Kernels read them at launch time, so a captured graph
  survives changes of strengths, scales and adapter choice; only a change
  of the session's `matrices/sites` bitsets changes the launched kernel set
  and re-records (as `detector_generation_` does now).
- Table versions: `AdaptationTable` (today's `AbliterationTable`) snapshots
  profiles + adapters at request preparation; updates never change a
  running request.

#### 3.2.4 Per-model hooks (where they go)

One call shape, two hook kinds:

```cpp
// After a matrix (LoRA): x is the matrix input as the chosen route left it.
adapt::AfterMatrix(const PassAdaptation&, MatrixId, ActivationView x,
                   float* y, const ExpertRows* experts, hipStream_t);
// At a writer or residual site (projection, then adds): unchanged math.
adapt::AtSite(const PassAdaptation&, WriterSite, float* rows, hipStream_t);
```

`PassAdaptation` = the pass's row spans (one per session, `end_row` +
device-word pointer, as `QwenAbliterationSpan`/`AbliterationSpan`) and the
union bitsets. Order at a writer: LoRA deltas of the matrices feeding it,
then projection, then adds (a projection after LoRA removes the direction
from the adapted output, which is what "abliterate this fine-tune" means).

| Model | Writer sites (exist) | LoRA matrices and hook point |
|---|---|---|
| qwen 27B | `decode_step.cpp:308, 370, 379`; `prefill_chunk.cpp` `project` lambda, `:805`; `batched_decode.cpp:373-397, 739-750` | `attn_output`/`ssm_out` (attention_scratch.output), `ffn_down` (ffn_scratch.out); q/k/v/gate/up only on routes that expose them |
| qwen4exp | `executor_hc.cpp Combine` (block_out), `executor_forward.cpp` residual, `executor_batch.cpp AddBatchSites` and spans, `executor_score.cpp` | `attn_out`/`ssm_out`: after `Dense/DenseBatch` into `block_out`; experts: `ExpertGate::kWeightAfterDown` (weights applied in `MoeEpilogueVec4F16` with `s_.weights`): the expand kernel multiplies each slot's delta by its routing weight; shared expert: `kSharedScalarGate` (`s_.router + num_experts` column) |
| DS4 / ds41 | ds41 branch `v41_decode.cpp` (attention, shared_moe, moe) | `attn_output_b`, `ffn_down_shexp`, `ffn_down_exps`; ds41 folds `route_w` into the SwiGLU before down, so its ungated delta is correct there (`kWeightBeforeDown`); main DS4 routes must declare the same per route |
| inkling2 | none yet | `out`, `down` in `engine.cpp` generic kernels and `hip/fast*.hpp` tiers |
| MTP / draft heads | not adapted today in any model | Draft heads run base weights unless the adapter names the MTP block's tensors; verification stays exact, acceptance may drop (measure) |

Matrix input basis: EXL3 linears consume Hadamard-rotated input inside the
kernel. When the route materialises only the rotated input, the loader
folds the rotation into A once at upload (A' with A' x_rot = A x) per
`MatrixDesc::basis`; no per-pass cost. Quantized-only inputs (tiled Q8 of
`xn_q8t`) are acceptable to the shrink kernel through a dequant read (small
error, allowed by the speed-over-bit-exactness rule, decided by the quality
pass), else the route must also expose an F16/F32 input.

#### 3.2.5 Route rule: an adapted matrix takes a route that exposes its output

Each fused route already documents its fallback (route_policy.hpp
"Fallback: ..."). Make the exclusion data instead of `!ablation.on()`
branches:

- Each fused route declares what it **materialises**: matrix outputs (and
  inputs, for LoRA) and writer/residual rows. Examples: Flash-Next fused
  next mixer (no `block_out` of the MoE writer, no post-combine residual);
  `HcCombineMoeF16` (no per-token MoE writer row); EXL3 prefill MoE combine;
  fused QKV epilogue with norm + RoPE (no raw q/k/v); `HcDownSiluQ8` (no F32
  down output); 27B FP16 prefill with residual-add epilogue (no writer row
  before the add).
- Legality: `adapted(pass) ⊆ materialised(route)`, where `adapted(pass)` is
  the union of the sessions' bitsets in that pass. A route failing it takes
  its fallback. Host predicates gain one argument (`Exposure need`); with an
  empty mask every predicate returns today's answer, so OFF launches the
  same kernels (identical-expected; kerncmp unaffected because no device
  TU changes).
- 27B: replace `half_prefill = abliteration == nullptr && ...` with "keep
  the FP16 GEMMs, split off the residual-add epilogue for adapted writers"
  (a measured route; record it in GFX1151-KNOWHOW.md).
- Cost: a mixed batch pays the exposed route for every session. If
  measurement shows OFF peers losing a large fused route, the scheduler may
  split the batch by `adapted` mask; start without splitting.
- Graph key: the pass's `adapted` mask joins the graph workload identity
  (27B `ExtendQwenGraphWorkloadIdentity`, FN per-session graph map).

#### 3.2.6 Batch grouping by adapter

- Keep one pass for mixed sessions; group **rows**, not batches. Rows are
  already contiguous per session (`offsets[i]`, `end_row` spans, at most 8
  sessions: `kBatchSessions`, `kMaxDecodeBatch`). The LoRA shrink/expand
  kernels take the span table and look up each span's slot (segmented
  gather, SGMV/punica style): one launch per adapted matrix per pass,
  whatever the number of distinct adapters; rank is a per-span loop bound,
  padded to 16.
- Experts: the shrink takes `(row, slot) -> expert id` like the ds41
  `ids`/`group` arguments; the expand applies `ExpertGate`.
- Today's additive profiles launch once per additive slot any session uses
  (`AddBatchSites`, up to 8 launches per site); fold that into one masked
  launch per site.
- Scheduler: no change needed for correctness. Optional later: prefer
  co-admitting sessions with equal `adapted` masks.

#### 3.2.7 Cache keys

- Prompt identities: salt `cache_identity` and every image-prefix identity
  with `SessionAdaptation::identity` (today's `AbliterationContext` in
  `inference_backend.cpp:349-368`, renamed). Draft/MTP rows live in the
  same slot and are keyed with it (they are computed from adapted hidden
  states even when the draft head is base).
- Continuation metadata: keep the `abliteration` mode word and salted image
  identity (`ContinuationMetadata::RecordImage`); mode 1 now means "any
  session adaptation". OFF entries keep their bytes.
- Dynamic switch: `dynamic_from` salting and `AdaptationForState` as today.
- Disk cache: the compatibility identity stays model-only (unlike the ds41
  branch's engine-wide adapter identity); entries are salted per session.
  An adapter re-upload under the same name has new bytes, hence a new
  identity; old entries age out.
- 27B's "invalidate slot on settings change" path becomes unnecessary once
  its cache keys are salted the same way (Flash-Next model).

#### 3.2.8 Serving surface

`ChatRequest` gains `adapters: [{name, scale}]` next to `abliteration`;
both resolve through `adapt::Resolve(table, request)` in a model-agnostic
`cli/serve/adaptation.*`, so serving stops including
`models/qwen/abliteration.hpp`. Upload endpoints mirror
`/v1/abliteration/profiles/{name}` as `/v1/adapters/{name}` under
`--allow-profile-updates`. `/props` lists both.

### 3.3 Extraction order (smallest risk first)

1. H12 host conversions; H9 n-gram into `core/speculative`; H15 runner
   templates. Pure host moves.
2. H3 retention helper (27B gains the Flash-Next stream fix; behaviour
   change, measured in the final pass); H10 `RunLanes`.
3. H1 move: `qwen/abliteration.*` + `qwen4exp/abliteration.*` +
   `dynamic_abliteration.*` -> `core/adapt/` verbatim with `using` aliases
   left in the model namespaces; leave both kernel TUs where they are (c03
   code object unchanged).
4. H11 `core/route` vocabulary + `Exposure` parameter on the predicates that
   currently test `ablation.on()`; OFF path unchanged.
5. H2 hooks: Flash-Next first (it already has spans, table, leases), then
   27B (parity: combination, add, trigger, upload; FP16 prefill split
   epilogue).
6. LoRA: loader + `AdaptationPool` slots + new shrink/expand kernels in a
   new TU (`src/kernels/rocm/adapt/` per the kernel survey); Flash-Next,
   then 27B, then DS4 (port the ds41 hook points), then inkling2.
7. H8 width policy, H6/H7 memory, H13 upload policy, H4/H14 adapters last
   (largest, cache-format risk).

## 4. Risk per item and checks

| Item | Label | What can change | Checks after the move |
|---|---|---|---|
| H1 move to `core/adapt` | identical-expected | nothing (host types, same TU for kernels) | `tests/models/qwen4exp/{abliteration,dynamic_abliteration,abliteration_ops}_test`, `tests/models/qwen27b/abliteration_test`, `tests/cli/{openai_chat,http_server,text_generation_scheduler,collection_jobs}_test`; kerncmp on c03 |
| H2 hook API + route `Exposure` arg (OFF) | identical-expected | nothing with an empty mask | `route_policy_test`, kerncmp, OFF token equality on `rq_quality_test.py` short set |
| H2 27B FP16 prefill with split epilogue (ON) | device code / output | ON prefill path changes | `tests/models/qwen27b/abliteration_ops_test.hip`, 27B rq tests, ON-vs-ON KL against current FP32 ON path |
| LoRA kernels + hooks | device code (new TU) / output (ON only) | ON outputs | new `tests/core/lora_adapter_test` (from branch), op tests vs CPU reference per `ExpertGate`, an HF/PEFT reference adapter on one model, OFF launch-identical check |
| H3 retention | identical-expected (qwen4exp), behaviour (27B) | 27B capture timing | `tests/models/qwen27b/continuation_adapter_test`, `tests/models/qwen4exp/continuation_adapter_test`, functional `cache_concurrency.py` |
| H4 adapter base | identical-expected (device); cache bytes must match | continuation bytes | continuation adapter/layout tests per model, inkling2 `tests/cache`, functional `continuation.py`, `cache_persist.py` |
| H5 layout helpers | identical-expected | none | `continuation_layout_test` (both) |
| H6 KV pool helper | identical-expected; behaviour if 27B gains progressive admission | admission | scheduler tests, functional `long-context`, `cache` suites |
| H7 VMM backend | identical-expected (device); behaviour | mapping/flush | `tests/core/scratch_arena_test`, `scratch_arena_gpu_test.hip`, inkling2 cache tests |
| H8 width policy | output (seeded sampled), timing | draft widths | `mtp_sampling_test`, `verification_sampling_test`, 27B `dflash_test`, inkling2 dspark tests, DS4 `serving_test`; seeded sampled replay per model; decode timing per model |
| H9 n-gram | identical-expected | none | `ngram_test`, `prompt_lookup_test` |
| H10 RunLanes | behaviour (27B, DS4) | failure isolation | `text_model_runner_test`, functional `device_loss.py` |
| H11 route vocabulary | identical-expected | none | `route_policy_test`, kerncmp |
| H12 conversions / re-encode | identical-expected if each caller keeps its rule; output if a rule is unified | uploaded bytes | `host_reencode_test`, inkling2 `weights_test`, `tests/core/ggml_*` ; hash uploaded tensors before/after |
| H13 upload policy | identical-expected | none | `weights_test` (qwen4exp), loader tests |
| H14 DS4 to component cache | behaviour (cache) | DS4 cache | DS4 `serving_test`, functional `cache_*` with DS4 |
| H15 runner templates | identical-expected | none | `tests/cli/*` |

Quality references available for re-checks: qwen4exp `rq_quality_test.py`,
`reference_probe`, `exl3_reference_test`; 27B rq/accept tests and
`mtp_reference_test`; DS4 `quality_test.cpp`, `official_reference.cpp`,
`token_goldens.cpp`; inkling2 `tests/oracle`; functional
`score_assistant.py` (abliteration). No reference exists for LoRA output
yet: add one (PEFT-merged weights vs runtime delta) before adopting.

## Findings worth acting on regardless of the refactor

1. 27B `RetainRows` drains the shared executor stream inside the retention
   path (`qwen/continuation_adapter.cpp:1097-1098`); Flash-Next fixed the
   same pattern after measuring a cross-session stall.
2. 27B abliteration ON disables the entire FP16 prefill
   (`prefill_chunk.cpp:136-137`); only the residual-add epilogue needs to go.
3. 27B and DS4 batched advance/decode fail the whole batch on one lane's
   error; Flash-Next and inkling2 isolate lanes.
4. Additive steering in a batch launches once per additive slot per site
   (`executor_batch.cpp AddBatchSites`), up to 8 launches; one masked launch
   suffices.
5. The ds41 LoRA delta on routed experts is correct only because ds41 folds
   routing weights before the down projection; Flash-Next applies them after
   (`MoeEpilogueVec4F16`), so a port must weight each expert's delta.
6. Serving (`ChatRequest`, `inference_backend.cpp`) depends on
   `models::qwen` abliteration types; any non-Qwen model would have to
   include a Qwen header to offer the feature.
