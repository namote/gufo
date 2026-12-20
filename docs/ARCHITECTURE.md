# Architecture

This is the target structure of gufo and the order in which the code moves to
it. It is the only design document in the repository. The rules that keep it
true are [ANTI-SABOTAGE.md](../ANTI-SABOTAGE.md) and the "Structure first"
section of [AGENTS.md](../AGENTS.md).

Status, 2026-12-06: the code does not have this shape yet. Each part below
ends with **Replaces**: the existing code that goes away. A change that lands
a part deletes that code and that Replaces entry in the same commit. When a
part turns out wrong, change this file in the commit that changes the code;
do not write a second design document.

Why: the structural audit of 2026-12-06 found three per-model executors
with hand-wired fused kernels over a shared layer of about 3 % of the device
code, and one feature (LoRA, abliteration) touching 79 files. Numbers quoted
here were rechecked in the code on that date; they describe the starting
point and leave with their Replaces entry.

The package boundaries apply to all models. The decoder plan and migration
below cover the text models (Qwen3.8 27B, Flash-Next/Qwen4).

## 1. Layers

```
serving   src/cli/serve, src/cli      HTTP, scheduler, streaming transport, CLI
models    src/models/<model>          config, weight map, layer graph, model executor
families  src/families/<family>       graph blocks, operators and framing shared by a lineage
runtime   src/core, src/cache         plan, executor, capacities, speculative, adapt, sampling, runner pool, component cache, registry
kernels   src/kernels/rocm/<op>       device code by op family
platform  src/core/platform           OS leaves
```

- A layer includes only layers below it. No exceptions list.
- Models never include or call another model. What two models share moves down to
  the family when it is lineage-specific (Qwen chat template, tokenizer,
  DeltaNet block), otherwise to runtime or kernels.
- Serving never names a model type or a model architecture string. It sees
  the registry (section 8) and the runner interface, which lives in runtime.
- Kernels include no model header and no serving header. Device helpers
  they need (dequantization, EXL3 device code, HIP utilities) belong to the
  kernel layer.
- A family directory exists only while two or more models use it.

Directories are not renamed for their own sake. `src/core` stays the runtime
layer and `src/cli/serve` stays serving; code moves only when its stage
(section 11) rewrites it anyway.

**Replaces:** model headers included from serving (`inference_backend.hpp`,
`openai_chat.cpp`, `http_server.cpp`, `collection_jobs.cpp` include
`src/models/qwen/...`, `qwen4exp`); serving headers included from
below (`src/core/quant/exl3/coverage.cpp`). The remaining
reusable Qwen blocks belong in `src/families/qwen`.

The Qwen family owns its pre-tokenizers, GGUF vocabulary binding, DFlash
drafting and vision input. Model code binds target tensors and session hooks.
Shared GPU launchers live with their operator implementations, and models
use the abliteration types in `src/core/adapt` directly.

The decoder family lowers rounded BF16 dense layers with grouped QKV and
gate/up projections. A fused residual also prepares the norm of its consumer.
Packages bind the existing projection and attention routes, KV state and
observers.

The audio family owns windowed spectra and mel projection. Models set the
window and filter geometry, spectral transform, accumulation precision and
log scaling. Runtime media code decodes RIFF/WAV with input-specific PCM and
duration policies.

The diffusion family generates shifted sigma tracks on a common time grid.
Packages choose the grid, shift and arithmetic and apply terminal stretching
when required by their schedule.

The runtime text layer owns ranked BPE and the byte alphabet. Vocabulary
binding supplies the initial symbols, merge rules and special-token policy.
ByteLevel vocabularies can resolve IDs after merging when intermediate
symbols have no published ID. SentencePiece-style BPE supplies Unicode symbols
with byte fallback to the same merge engine. Tiktoken-form vocabularies
(tekken.json) rank byte strings and merge by the rank of the concatenation
on the same engine, after a file-supplied pre-tokenizer regex.

The runtime chat layer owns the tool dialects (`ToolDialect::Of`: the call
opener, scan, echoed closers and reasoning boundary of each `ToolFormat` —
the JSON envelope, tagged parameters, named JSON) and shared tool schema
serialization. A runner supplies its `ToolFormat`; serving and the
constraint grammar read every spelling from its dialect. Qwen template hashes select a format, with the prompt size allowances and JSON
formatting differences expressed as data.

Upstream gufo reorganized along a similar layer direction after the fork
point. That is noted, not followed: nothing is ported from it, and its
directory renames, Rust crates, extension ABI and CI layer tables are not
adopted.

## 2. What a model is

A model package contains its definition and the code that binds it:

1. **Config**: architecture parameters read from the file, validated by
   shape rules (ranges, alignments), not by matching a list of known sizes.
   Shared field names, wire aliases and numeric domains live in
   `src/core/config_fields.hpp`. JSON and GGUF readers bind those fields to
   model defaults, check required values and reject unknown architecture keys.
   The model declares its extensions and layer topology constraints.
2. **Weight map**: logical fields, tensor names, dimensions and kernel roles.
   The GGUF and safetensors readers own the storage. Shared binders validate
   names, axes and encoded extents, and check that a weight map claims
   every tensor of an indexed checkpoint. `core/weights` selects the resident
   format by role. `core/hip` places rows, packed EXL3 descriptors and mapped
   regions and accounts for their allocation in bytes. Target and draft
   models supply their maps and any checkpoint-specific transformations.
3. **Layer graph**: a pure function from config to the op list of one pass
   (section 3), built from family and runtime blocks.
4. **Numerics, only where the math differs**: an op with one consumer lives with the
   model until a second model needs it, then moves down.

A model may have one executor, one registration (section 8) and its own
tests. Shared speculative decoding, cache identity, scheduling and kernels
belong below the model layer. A model executor can bind its graph to shared
plans and kernels while keeping model-specific state and topology local.

The four package gates are:

1. **State isolation.** Each session owns its mutable execution state.
   Concurrent sessions and loaded models cannot read or publish another
   session's state. Shared receipts validate requests and slots before
   frontier publication. Speculative partial commits retain only the
   accepted prefix for their own session.
2. **One implementation across configurations.** The same model executor
   handles its supported sizes and quantizations. Shared kernel shape rules
   choose the format-specific launch. Model parameters and weight formats
   enter the plan as data.
3. **Zero model-to-model dependencies.** Includes, calls and links go
   through a lower layer. Shared code moves down when the boundary requires
   it.
4. **One directory per package.** Removing a package directory leaves the
   remaining models buildable. A package directory contributes its targets
   through its CMakeLists.txt and its factory through one registration in
   model.cmake. CMake discovers those manifests and configures the registries
   from the linked packages. Package tests register with the package.

Reason: independent packages can preserve the model's own execution needs
while reusing shared mechanisms.

A size variant of an architecture is a config, not a profile enum value.
Per-size decisions that are measured (cost tables, upload precision) are data
keyed by shape, with a default computed from the shape.

For qwen4exp, the GGUF template selects prompt formatting and the artifact
supplies the display name. The optional boolean
`qwen4exp.weight_precision.narrow_to_half` controls matrix narrowing. The
reader derives the legacy default from tokenizer metadata. MTP bootstraps
from the family’s measured default and updates its estimates from cycles.

The shared checkpoint binder owns plain and compressed weight views,
supplementary tensor validation, and mapped n-gram layouts. The package
specifies the tensor names, row permutations, and required metadata.

The dense Qwen package binds attention, recurrent and feed-forward matrices to
the decoder plans. The common GEMM tables qualify packed pairs and half
prefill. Native weights supply the tensor names and recurrent head
permutations to the compressed storage and upload helpers. The checkpoint's
template supplies the framing protocol, and its vision projector matches
the decoder by output width.


## 3. Plan and execute

A model executor runs the shared planning and execution contract. A forward
pass has two steps.

**Plan (pure, host only).** `BuildPlan(graph, pass)` returns a flat list of
launches. Inputs: the model's layer graph, the pass kind (prefill, decode,
verify), the row count, weight formats, which roles carry add-terms
(section 5) and the capacities (section 9). Each launch names an op, its
shape and the slots it reads and writes. A slot is a named buffer with a
format, owned by the plan; nothing remembers raw pointers between calls.
Plans are cached by their structural inputs. A session indexes its replay slots by graph variant and row shape. Adapter choice and scales
are run-time data read by the launches, not plan inputs, so changing them
does not rebuild plans or captured graphs.

**Fusion is a rewrite rule on the plan.** A rule is a pattern over adjacent
launches plus the fused kernel's shape rule: `Gemm, Norm, Rope` becomes
`GemmNormRope` when that kernel accepts the shape and no other launch reads
the intermediate slots. Rules live in one table per op family, next to the
kernel they select; table order decides, first match wins. A feature that a fused kernel
does not support makes its rule not match; the unfused launches are then the
plan. Nobody writes a fallback by hand.

**Execute.** Planning binds each surviving kernel name to its family's launch
function. The executor calls that function directly. A launch names its main
or side lane. The first side launch forks after preceding main work, and a
marked main launch joins before using the side results. The planner rejects
conflicting slot accesses across an open fork. The executor holds no flags
describing what an earlier launch left behind. Graph capture and replay key
on the plan, not on buffer addresses.

Sequential target, packed decode, and packed scoring share admission in
`src/core/text/decoder_submission.hpp`. Each lane binds its expected
frontier, epoch, input extent and selected tail. Admission validates output
capacity and requested checkpoints. The lane frame resolves pending
prefixes before a pass reuses their records. For sequential target and
packed scoring the executor cuts visits at the first input consumer. Eager
execution keeps live operands across the wait, and captured segments wait
outside recording and replay. Their receipt validates the entire submission
before advancing positions and pooled-row counters. Packed decode and wide
verification still resolve an append receipt per lane.

Vision transformers share patch-budget scaling and the pre-normalized block
schedule. Video input reuses the image path: core media decodes the sampled
frames (linked libav, video stream only), the Qwen vision family samples and
resizes them per the checkpoint's video processor and turns each temporal
frame pair into one encoder input with its own grid, position layout and
cache identity, framed by timestamp text. The patch transform reads the
pair's two frames; an image repeats its one frame. Attention consumes Q/K/V from all chunks before their workspace is
reused for the row-local residual projection and feed-forward block.

Mistral 5 binds the checkpoint's embedded vision tower on its first admitted
image. It uses the shared pre-normalized block, patch transforms, dense
bidirectional attention, RMSNorm, BLAS projections and gated activation.
The model defines its two-axis rotary layout, channel-major merge order and
adapter. Its Tekken renderer binds a digest of normalized RGB, geometry and
position to the prefix after each image starts. A live checkpoint uses only
the identities through its actual position, including after cancellation.
An explicit plan step inserts the projected rows into all residual streams
after embedding. The MTP step uses the same rows shifted by one token.

Block bindings declare slot codecs for snapshot regions and grouped state
operations. Wide verification uses the codec plan to take and restore the
recurrent and PLE bases. Its segment geometry fixes which GDN, convolution and
PLE records a retained prefix reads and keeps attention's packed row offsets
stable across visits. The recurrent slot prepares chain words or drains
deferred updates, and rollback backing sizes the first device segment and
the full host n-gram record independently. The KVarN slot uses the cell
write plan to prepare its FP16 tail and can reopen a group on a wide abort.
The input join stages new PLE n-gram history until the lane publishes.
Batched draft writes acquire a lane epoch at their first cache write
and publish through an append receipt after queue completion.

The decoder also supports a direct KVarN ring for token-selected attention.
Mistral 5 binds the same rotation, group quantizer, WMMA and per-query
readers for prefill and verification. Each query reads complete 128-token
groups before its own group. The first 128 tokens stay in FP16. The ring
holds the leading partial group and a full prompt pass, so a 2,048-row
pass needs no staging copies. A rewind exposes only complete groups of the
accepted prefix. The next write recomputes any group that the discarded
suffix had completed. Snapshots share the packed append rows and save
the sink and current window separately. The token index and MTP use their
own FP16 planes.

**CPU-testable.** Plans are data. Tests build the plan for every model
config, pass kind, ragged row count and add-term combination without a GPU
and check invariants: every slot is written before it is read, in the format
its reader takes; no registered model shape falls to a generic route without
a stated reason; launches per pass stay under a bound. A few golden launch
lists pin the main passes; they are not kept per combination.

Kept simple on purpose: the plan is a flat list, not a graph IR; there is no
scheduler, cost model or autotuner in it. A rule either matches or does not.

The host fragments in `src/families/decoder/` assemble projections and
their add-terms, Q/K normalization and RoPE, KV attention tiles, recurrent
state updates, dense and expert MLPs, and residual or HC combines. Execution
binds rows using separate query, KV, gate and expert-assignment strides.
The decoder definition is a per-layer kind list built from the loaded
config: each layer names its mixer (recurrent or attention) and its
feed-forward block (none, dense or experts), and the definition names one
residual kind (add, hyper-connection or wide streams) as run-time data. The
attention and recurrent plane indices are counts over that list. Qwen
configs build it with the interval rule (layer i is attention iff
i % interval == interval - 1); an irregular pattern such as Mistral 5's 32:8
GDP:MQA blocks, eight of them without a feed-forward block, is not an
interval, so the list and not a rule is the definition. Each visit lowers its
mixer and, when present, its feed-forward block in order. A wide residual's
expert block reads the streams from before its mixer, so that mixer
publishes the shortcut row to it. The normalized sublayer binds normalization, the block operation
and its residual combine in sequence. A pass can bind fused kernels at
those boundaries. The indexer selects attention blocks of a run-time ratio
(Qwen4 pools four tokens; ratio 1 selects single tokens) with optional
per-head weights; the caller's norm family normalizes keys at store time.
The attention program takes a gate, Q/K norms and rotary as layout
properties: a model without them has no unpack, gate, norm or rope launch.
A single workspace cursor sizes and binds row operands, including overlaid
stages and separately placed allocations. Snapshot slots use declaration
order for stable component IDs and retain each encoding's row geometry.

qwen4exp prepares attention, GDN, dense, MoE and MoE/HC combine plans at
executor creation. Each call
looks up a bound launch list by layer, pass and shape class and supplies
the current buffers and row extents to `ExecutePlan`. Checkpoint positions
and cache offsets are operands of those launches. A producer passes its Q8 or
half rows directly to its consumers. The shared expert and routed experts
join before the MoE epilogue. HC combines publish their norm, deferred
residual weights and inject row layout to the consuming mixer. A decode
rewrite can execute the combine and the adjacent mixer in one launch. The 27B
executor runs bound plans for prompt, decode and verification, sharing programs between sessions with
the same execution policy and device capabilities.

**Replaces:** remaining route negotiation in `qwen4exp/runtime/executor.hpp`,
including the `!ablation.on()` checks. The unmerged `lora-fused` branch
is not merged.
## 4. Kernel library

One library, `src/kernels/rocm/`, one directory per op family. A directory
is created when its first kernel moves in:

| Directory | Contents |
| --- | --- |
| `gemm/` | F16/BF16 row dots and tiled WMMA projections, strided and fused stores, and load-prepared hipBLASLt projections. GGUF quant and EXL3 prefill share tile geometry. |
| `src/core/quant/exl3/` | EXL3 trellis and codebooks, H128 rotations, dense projections and prepared workspaces. The WMMA projection shares its contraction with `gemm/`. |
| `w8a8/` | Q8_0 and Q8_K projections, tiled/packed activation quantization, wave32/64 WMMA, split-K and direct block dots. The plan selects by input format and tile geometry. |
| `gemv/` | Decode GEMV per weight format, output head |
| `attention/` | Masked, windowed and bidirectional attention for text and vision. Per-query, tiled WMMA and paged split-K implementations share GQA and KV reads. Sparse indexing and gated output are plan operations. |
| `norm/` | Row RMSNorm, centered affine normalization, group statistics and pooled L2, with residual, conversion, signed rotation and tiled Q8 epilogues; a row source functor computes the normalized row's input (e.g. a stream mix) |
| `convolution/` | Time-domain direct/transposed and depthwise convolution, spatial windows, resampling and packed projections |
| `vision/` | Patch layout transforms |
| `attention/` (rotary preparation) | Shared half-split pair transform, mRoPE axis selection and YaRN phase in standalone and fused Q/K preparation |
| `embedding/` | Strided lookup from floating-point or GGML tables, with optional stream broadcast |
| `activation/`, `elementwise/` | SiLU and sigmoid gates, SwiGLU, clamped squared ReLU (ungated MLPs), row addition, conversion, gather and transpose |
| `residual/` | Gated residual streams, HC projection, combine, normalization and injection; wide streams read through the shared row norm and written with run-time decay and gain tables |
| `moe/` | Softmax or sigmoid top-k with an optional score-space selection bias, renormalization and routed scale (`RouterRule`, data of the config), expert buckets, row-mapped projections and weighted combine at any row width. Gated (SwiGLU) and ungated (clamped squared ReLU) experts; MXFP4 experts (row-relative scales, the row scale applied to the F32 sums) run the expert-tile GEMV and the F16 WMMA tiles. The latent shortcut MoE is plan ops around the routed block (latent down, norm after the weighted sum, up plus shared). EXL3 restores its tiles through the same combine as GGML, Q8 and floating-point experts. |
| `recurrent/` | Gated DeltaNet / DeltaProduct state update (n delta steps per token, run-time value width) and replay, causal depthwise convolution, prefix history and gated head output |
| `kv/` | Paged and ring FP16 stores, checkpoint transfers and KVarN record layout, rotation, quantization and reads. A wave owns a head tile. Attention uses the same record definition. |
| `epilogue/` | The add-term (section 5) |
| `sampling/` | Argmax, penalties, candidate ranking, categorical and speculative sampling |

Tiled WMMA projections (the F16 `TiledGemm` and the W8A8 blocked GEMM)
share one launch raster (`gemm/raster.hpp`): token tiles in bands sized by
cache bytes, and in a band groups of weight rows that fit L2. It maps logical
row and token tiles before each tile's reads and epilogue. Projection plan
entries and add-term handling are independent of the raster.

FP16 prefill activations have a named slot format, `kF16Fragments`
(`gemm/half_fragments.hpp`): 16-row by K16 WMMA operands stored
contiguously. Their producers (norm, conversion, the recurrent gated-head
epilogue, SwiGLU and the FP16 GEMM epilogues) write it, and every FP16 GGUF
prefill projection reads it, through LDS or held in registers by the shape
rule `HalfRegisterTokens`. Why: row-major token rows cost 2-16 % in each
projection's loads, and a separate permute pass cost more than the
register-held operand saved. A plan list whose add-terms read these rows
keeps `kF16`, because the adapter kernels index rows directly.

- **One kernel per piece of math.** Head count, hidden size, rank and channel
  count are run-time arguments by default. A compile-time instance is one
  line in a shape-keyed table of the family, added only with a measured gain
  over the run-time form. No file, kernel or launcher is named after a model.
- **Shape-rule dispatch.** Each kernel publishes its constraint as a pure
  predicate ("K a multiple of 32", "at least 256 rows", "heads <= 32").
  Dispatch and fusion rules call the predicate. A `static_assert` ties a
  compile-time instance to its predicate.
- **Format is the axis of variation**, not the model: a GEMM exists per
  (weight format, activation format), and a model picks by its weight map.
- **Kernel registrations.** Common entries bind an operation, storage format
  and shape predicate to a launcher. A model may resolve against its own
  table of additional registrations and explicit overrides with one-line
  reasons. Identical keys in a table are errors. Resolution preserves the
  common table order and only an override replaces a matching common entry.
  The MoE plan binds routed half products, the fused router and resident
  shared-expert recipes. Compressed projections bind whole or sliced decode
  launchers from the descriptor and the lane's rotation workspace.
  Dense projections bind a recipe from resident storage, then bind its
  conversion and projection launches through the decoder plan. Activation
  producers consult the consumer's registered dense recipe when binding
  packed rows or tiled outputs. The same
  recipes cover the shared expert, attention and indexer projections and
  the native output head. Embedding broadcast, fused indexer projections
  and packed dense and shared expert launches have typed registry entries.
  Hyper-connection mix plans bind the combine rewrite and projection
  launchers from the down/up pair and optional resident down copy. The
  package declares the calibrated sidecar tensor map and the shared reader
  verifies its packed layout and checkpoint identity.
  Load-time draft-prefix encoders are package extensions backed by the
  shared row encoders. The resident head binds the decoder's arithmetic
  policy while each layer binds the formats its own kernels consume. The placement
  rules record the resident encoding before a tensor is sized and uploaded.

- **Our own kernels.** Libraries we link (hipBLASLt, hipBLAS) are fine.
  Kernels copied or ported from another project are not; the ones in the
  tree are listed in section 11 as code to replace.
- **Operator tests** run each kernel at the real shapes of every registered
  model and at ragged ones, against the generic route or an independent
  formula, with a bound stated before measuring.

## 5. One add-term contract

LoRA, steering and abliteration all change a row `y` through a few
coefficients. One contract, two steps:

```
t = V^T s        s is the projection input x, the row y itself, or absent (t constant)
y += U t         then, optionally, rescale y to its norm before the step
```

| Feature | Where | t | U |
| --- | --- | --- | --- |
| LoRA | projection output | `A x` (rank r), per session row, per expert | `B * scale` |
| Abliteration | residual stream row, per site | `d_j . y` per direction | `-w d_j`, optional norm-preserving rescale |
| Steering | residual stream row | constant `alpha` | `v` |

- One `AddTerm` type in runtime (`src/core/adapt`) and one device
  implementation in `kernels/rocm/epilogue/`. A session carries its terms
  per role and per residual site; the plan attaches them to launches.
- **Only the `s = x` expand (`y += U t`) may enter a GEMM epilogue.** Terms
  with `s = y`, the rescale and detector readouts need a whole-row reduction;
  they are one standalone row op that runs on any slot.
- A kernel supports the epilogue through that one implementation or not at
  all. If not, its fusion rule does not match and the plan uses the plain
  GEMM plus the standalone add-term launch. There is no per-kernel LoRA
  variant.
- Order on one row is fixed: LoRA, projection removal, steering add, rescale.
- Fast paths are added per op family after consolidation (section 4): output
  head, attention and dense projections. Routed experts stay on the
  standalone launch until a real adapter is measured slow there. Only one
  real adapter exists today (head only, rank 24).

The text executors bind projection terms with the shared rule in
`src/core/adapt/add_term_plan.hpp`. A launch reads the session's device
word table and uses workspace reserved with its adapter bank.

**Replaces:** the remaining per-model abliteration launchers
(`qwen4exp/kernels/rocm/abliteration.hip.cpp`,
`qwen/hip/{ops/abliteration.hpp,kernels/abliteration.hip}`). Shared implementation:
`src/core/adapt` (schema, registry, PEFT and GGUF loaders, steering as
`kAbliterationAddBit`), `src/kernels/rocm/adapt/lora.hpp` and
`src/kernels/rocm/session/abliteration_row.hpp`.

## 6. Speculative decoding

Two contracts live in `src/core/speculative`.

- `DraftProvider` proposes from an anchor and checkpoints the request state it can restore. DFlash selects a block and MTP advances a chain. Each binds its draft pass at load. A provider can also supply exact proposals from prompt lookup.
- `VerificationLoop` runs target verification, accepts a prefix, retains target rows, then commits the draft state and publishes the result. A failed lane never contributes rows to a batch commit. An untouched lane can recover its private state and retry independently.

The shared `WidthPolicy` implements fixed and adaptive draft lengths. It prices feasible rows using the provider's measurements and acceptance history. Models own measured costs and calibration data. Kernel shape rules bound feasible rows.

## 7. Cache identity

One generator in `src/cache/identity`. Every persisted or shared state key is
built by it from named fields:

- registry model id (required; no default), artifact fingerprint, template id;
- state layout version and K/V format, supplied by the model as fields;
- the hash of the kernel objects this model's plans launch, derived from the
  plans, not a hand-kept list and not the whole binary;
- the session's add-term identity (adapter names, scales, profile hashes);
- draft provider id and artifact when one is loaded.

A missing field is a compile or load error, never a silent default.

The component cache uses `SlotAdapterBase` for restore admission and
publication. Persisted component IDs, versions, and payload layouts are stable.

**Replaces:** `src/cli/serve/persistence_identity.cpp` (`kQwen4 ?
"qwen4-35b-a3b" : "qwen38-flash-next"`, `adapters=none`, whole-binary
`device_code`). Existing disk caches are invalidated once when
this lands.

## 8. Serving and the registry

- `ModelEntry` in runtime: the architecture strings it accepts, a validator
  for its own options and a factory returning a runner. Each model registers
  one entry in its manifest. CMake generates the text and media entry lists
  with direct references to the factories to retain them when linking static
  archives. Shared callers use the registry, including for a model-supplied
  tool dialect or video manifest.
- A checkpoint directory is opened by the one entry whose `NativeArtifact`
  recognises it: the entry names a manifest file (config.json, params.json)
  and a shape rule over its content. The runtime parses each manifest once
  and never compares architecture strings itself.
- Serving loads through `Load(ModelSpec)`: a path, the common options and a
  map of model options, which the CLI forwards without interpreting. The
  registry finds the entry; the entry validates its own options.
- The runtime text runner pool owns request admission, session leases,
  component checkpoints, prefill boundaries, and token publication. The
  shared runner drives autoregressive steps and dispatches verification at
  the width supported by the loaded provider. Models bind the slot and run
  the passes that produce logits, update state, and verify draft tokens.
  Serving schedules ready requests and delivers their output streams.
- Serving keeps registry-opened runners in a table keyed by model ID.
  The request's `model` field selects the runner. A single model occupies
  one entry and may be selected by omitting the field. The number of
  models is a load-time capacity: one model per process was a fixed cap.
- The loaded text runner reports chat capabilities from its prepared
  constraint vocabulary and the prompt template's native reasoning levels.
  Serving publishes these for every alias. Discovery opens no session
  and runs no inference plan or kernel.

**Replaces:** `InferenceBackend::load` with 17 parameters including
`models::qwen4exp::HcMode`; the
option-validation string chain in `inference_backend.cpp`;
`src/cli/hc_mode_option.hpp`.
Deleted as dead (every runner has `UsesComponentCache() == true`):
`continuation_cache.*`, `continuation_disk_store.*` (3404 lines), their
tests, the `UsesComponentCache` virtual and the old snapshot virtuals.
## 9. Limits are capacities

- One `Capacities` value in runtime, fixed at load from the CLI, the model
  config and the memory budget: decode batch sessions, draft width, context.
- Host arrays and device tables are sized from it at load. Kernels take
  counts as arguments.
- A real kernel limit (threads per block, tile size, and the adapters per
  row, rank and row spans that size the add-term kernel's shared arrays) is
  that kernel's shape rule, defined once beside the kernel. It makes a route
  not match; it caps the product only where no wider kernel exists, and then
  the limit is stated in the user documentation.
- Raising a capacity is a configuration change plus a measurement, not a
  code change.
- Thresholds are measured or computed from the shape. An unmeasured
  threshold is marked `TEMPORARY(unmeasured)` and listed in the model's
  EXPERIMENTS.md until measured.

**Replaces:** `kBatchSessions` (`qwen4exp/runtime/executor.hpp`, 40
references) and the small-matrix dispatch threshold `kDFlashMaxSharedBatch`.

## 10. Numerics policy

- [cmake/Numerics.cmake](../cmake/Numerics.cmake) sets the HIP default for
  libraries, tests and standalone tools. It lists the kernel families that
  require separately rounded products. The default preserves finite checks
  and ordered sums. Its speed and quality against production await the
  matched gfx1151 run.
- **Acceptance is net gain over production.** A change is adopted when it is
  better on speed or on quality (KL, top-1/top-5, long-text NLL against the
  reference built from the model's definition) and the other loses only a
  small, stated amount. Output bits may change. Wrong answers against the
  definition, crashes and cross-session or cache leaks are defects, not
  trade-offs.
- **Byte identity is a tool, not a gate.** Use `kerncmp` or output hashes to
  skip a GPU run when a change is meant to be code-neutral. A difference
  means "run the quality pass", never "reject" and never "copy instead of
  edit".
- A criterion that blocks a net gain is changed, with the reason recorded.

Reopened by this policy: a fused GDN prefill of
our own design. The earlier attempt was reverted only for byte identity; our
split path costs 293 ms at pp2048 where a fused one was traced at 137 ms.

## 11. Migration order

The audit's order is kept. Reason: each stage removes what makes the next
one expensive. Deleting first shrinks every later diff. The serving split
and the numerics policy are short and unblock everything. The plan comes
before kernel consolidation because once launches are plan ops, swapping two
per-model kernels for one shared kernel is a one-line launcher change checked
by CPU plan tests; done the other way round, each merged kernel is re-wired
by hand into each executor. The add-term fast paths come last because they
go into each consolidated kernel once instead of into about ten kernels per
model.

Plan types live in runtime. Stage 4 builds the Flash-Next and 27B
plans on the CPU so the shared vocabulary covers both. Stage 5 moves
common launches and route decisions into the kernel library.

| Stage | Work | Effort | Check | Status |
| --- | --- | --- | --- | --- |
| 0 | Do not merge `lora-fused`. LoRA fast path scope: head, attention, dense | decision | none | 완료 |
| 1 | Delete dead code: old continuation cache and tests, old snapshot virtuals, leftover agent branches. Add one CI check whose counts may only fall: model includes under `src/cli`, `__global__` kernels under `src/models`, `mutable` in executors, `kMax*`/`kBatch*` constants, architecture string comparisons | 1-2 days | build, CPU tests | 일부 |
| 2 | Serving split: runner interface and registry in runtime, runners to models, option declarations, one cache identity | 2-4 days | CPU tests, one cache functional pass | 일부 |
| 3 | Numerics policy: one flag policy, net-gain acceptance in tests and tools | 1 day + one GPU pass | quality and speed, all models | HIP flags centralized; GPU qualification pending |
| 4 | Plan/execute: plan types in runtime with CPU tests; CPU-only plans for 27B; then move the qwen4exp executor one op family per step from flags to rules; capacities replace batch constants | 2-3 weeks | CPU plan tests per step, one combined GPU pass per batch of steps | 일부 |
| 5 | Kernel consolidation by op family (W8A8, dense F16, WMMA attention, KVarN read, rest); 27B bind shared plans; shape rules replace exact-dimension tables; add-term epilogue once; re-measure fused GDN prefill | 2-4 weeks | operator tests, GPU pass per family | 일부 |
| 6 | Speculative module: provider, verifier, one width policy | 1 week | greedy draft equals AR, speed per model | 일부 |
| 7 | Cache adapters on one skeleton | 1 week | cache functional suites | 일부 |

### External-derived code to replace

The list has no remaining entries.

Stages 1 to 3 need no design work and can start at once. Efforts are the
audit's estimates; none of the proposals has a performance measurement yet,
so each stage is judged in its GPU pass by net gain over production.

## 12. Choices and their simpler alternatives

| Choice | Simpler alternative | Why not the simpler one |
| --- | --- | --- |
| Flat launch plan plus rewrite rules | Keep executor flags, add tests | 103 `mutable`, about 16 handoff flags, 14 LoRA route kinds; LoRA and abliteration touched 79 files; a pointer-keyed cache already raced |
| One kernel library by op family | Per-model kernels, share by copying | 20 shared of about 630 kernels; fixes land on one model only (grouped raster only qwen4exp, spill fix only 27B) |
| One add-term epilogue | A LoRA variant per fused kernel | `lora-fused`: +4146/-573 lines in 43 files for one model, unmeasured |
| Registry, entry validates its options | Keep `load()` parameters | 17 parameters, two model types in the API, a 75-line string chain, 9-10 files to add a model |
| Capacities at load | Constants | "8 sessions" defined five times |
| Selection as a bitmap, compacted once per row to an index list for the key sweep | The selector writes the index list itself | Per query at 1M positions (ratio 1): scores 4 MiB written and read at least twice, bitmap 128 KiB, list 8 KiB; at 128K: 512 KiB, 16 KiB, 8 KiB. The bitmap costs at most 1/32 of the score traffic it is ranked from; one selector output serves the masked WMMA union and the per-query lists without a second format |
| No directory renames | Rename `core` to `runtime`, `cli/serve` to `serving` | Renames add churn with no measured gain; the layer rule does not need them |

Rejected as over-design for now: a graph IR, a plan cost model or autotuner,
generated kernel instance lists, option-declaration CLI generation, costs
measured at load, a plugin ABI.

## 13. Documents

- This file: structure. One file, changed with the code.
- Measured results: [GFX1151-KNOWHOW.md](GFX1151-KNOWHOW.md) and each
  model's `BENCHMARKS.md`, `QUALITY.md`, `EXPERIMENTS.md`.
- User documentation: README, CLI, SERVER, KV-CACHE and the other files in
  `docs/`.
- No plan, brief, survey, hand-off or status file is committed. Task briefs
  live outside the tracked tree (for example `build/`).
- [archive/](../archive/README.md) holds retired plans and removed rules for
  reference only. Nothing there is an instruction.
