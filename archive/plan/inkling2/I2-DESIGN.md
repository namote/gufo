# I2/I3 design: the extension layer Inkling 2 needs, and the engine import

Status: design for stages I2 and I3 of [PLAN.md](PLAN.md). Written before the
code; the "Decision needed" section lists what this stage does not settle.
Running notes are in [I2-NOTES.md](I2-NOTES.md).

Upstream: `gufo-org/gufo` `upstream/main` (`71440da3`). Our fork split at
`c92b19c5` (#850). Upstream's Inkling code is `src/models/inkling2/` (76
files), written against upstream's extension API (`include/gufo/ext/`, 197
files; `src/ext/` 18; `src/mem/` 13; `src/sched/` 5).

## 1. The finding that shapes everything

The upstream `gufo/ext/*.hpp` headers are one-line forwarding headers into
upstream's core (`#include "src/cache/adapter.hpp"`, `"src/core/gguf_reader.hpp"`,
...). The "extension API" is therefore not a separate layer to copy: it is
upstream's core as of #1471, 374 commits past our fork. Copying the closure of
those headers means copying upstream's core (cache, memory, scheduler, server
contracts), which is exactly the whole-merge PLAN §1 rejects.

Most of what Inkling actually touches already exists in our core with the same
names and nearly the same signatures, because both trees descend from #850:

| Inkling needs | Ours | Difference |
| --- | --- | --- |
| `cache::Adapter`, `Slot`, `MutationGuard`, `Completion` | `src/cache/` | ours lacks `BackingPlan`, `Cost`, `BeginSharedRestore` (all optional), and `ComponentKind::kWindowRows` |
| `TextModelRunner` and its types | `src/cli/serve/text_model_runner.hpp` | the ancestor of upstream `src/ext/text.hpp`; see §4 |
| `core::GgufReader` | `src/core/gguf_reader.*` | ours rejects unsized tensors (NVFP4, ggml type 40) |
| `hip::WeightUpload` | `src/core/hip/weight_upload.*` | ours lacks `CopyMapped` |
| `platform::ReleaseMappedPages` | `src/core/platform/prefault.hpp` | missing |
| `hip::CopySnapshotToHost/Device` | `src/core/hip/snapshot_copy.*` | same stream overloads |
| `crypto::Sha256*`, `core::GgufIdentityHex`, `speculative::PromptLookup`, `core::Image`, `json::Value` | same paths | same API |
| `mem::StateDeclaration`, `mem::SessionState` (demand-mapped state) | none | new |
| `ext::Registry`, `TextProvider`, `ToolDialect` | none | our server picks models by GGUF architecture |

So the boundary is: a thin `include/gufo/ext/` that forwards to **our**
equivalents, three additive core functions, one new extension-only state
allocator, and an Inkling runner adapted to **our** runner contract.

## 2. Closure and classification

Categories: (a) copy as is; (b) copy and adapt; (c) thin shim over our
equivalent; (d) not needed.

### 2.1 `include/gufo/ext/` (197 upstream files)

Inkling includes 20 of them directly. 14 are provided, as forwarding headers
into our tree (c); the other 183 (change notes, NPU, Qwen family exports,
`registry`, `options`, `version`, and the six below that only upstream's
runner and registration used) are (d).

| Header | Category | Forwards to |
| --- | --- | --- |
| `adapter.hpp` | c | `src/cache/adapter.hpp` |
| `experimental/state_memory.hpp` | c | `src/ext/session_state.hpp` (§3.3) |
| `state.hpp` | c | `src/ext/state_declaration.hpp` |
| `experimental/weight_upload.hpp` | c | `src/core/hip/weight_upload.hpp` |
| `gguf_reader.hpp`, `gguf_identity.hpp`, `json.hpp`, `prompt_lookup.hpp`, `sampling.hpp`, `snapshot_copy.hpp`, `sha256.hpp`, `platform/prefault.hpp`, `image.hpp` | c | the same-named files under `src/core/` |
| `text.hpp` | c | `src/ext/text.hpp`: aliases of our server/tokenization chat types plus the two structs Inkling's text layer fills (`ScannedToolCall`, `ScannedToolArgument`) |
| `component_cache_resources.hpp`, `host_budget.hpp`, `transfer_pool.hpp`, `experimental/admission_query.hpp` | d | the ported runner uses the server's own (injected `CreateHipComponentCacheResources`, `HostSnapshot*Bytes`, `hipMemGetInfo`) |
| `registry.hpp`, `generated/inkling2_constants.hpp` | d | no registry; the server dispatches on `general.architecture` |

### 2.2 `src/ext/` (18), `src/mem/` (13), `src/sched/` (5)

| Upstream | Category | Note |
| --- | --- | --- |
| `src/mem/state_declaration.{hpp,cpp}` | a | pure host arithmetic; copied to `src/ext/state_declaration.*` with `RegionShape` inlined |
| `src/mem/account.hpp` (`RegionShape`) | a (one struct) | the rest of the account, ledger, lendable, remap barrier, shared rows: d |
| `src/core/hip/session_state`, `state_region`, `state_shared_page`, `scratch_arena`, `state_memory` | c | replaced by a plain allocator (§3.3) |
| `src/ext/text.{hpp,cpp}` | c | aliases (§2.1); the runner contract is ours (§3.4) |
| everything else in `src/ext/` (module loader, runtime, options, registry, NPU) | d | |
| `src/sched/*` | d | our `TextGenerationScheduler` drives the runner |

### 2.3 `src/models/inkling2/` (76 files)

| Files | Category | Note |
| --- | --- | --- |
| `LICENSE.inkling2`, `THIRD_PARTY.md` | a | kept |
| `config.*`, `tensor_ref.hpp`, `probe.*`, `weights.*` | a | `weights.cpp` already binds BF16 matrices and NVFP4 experts with their F32 scale |
| `text/*` (17 files incl. generators) | a | except `text/gufo_adapter.hpp` (b: our `ChatMessage` has no ordered `parts`) |
| `hip/kernels.*`, `hip/fast.*`, `hip/dspark.*`, `vision/*` | a | |
| `engine.*`, `dspark.*`, `dspark_policy.hpp`, `image_cache.hpp`, `tensor_ref.hpp` | a | engine/dspark compile against the shims unchanged |
| `state_layout.*`, `cache_adapter.*` | b | window rings as private state (§3.2); no `BackingPlan` override |
| `runner.*` | b | ported to our `server::TextModelRunner` (§4) |
| `stream_dialect.hpp` | d | upstream's tool-dialect registration (no registry here; D1) |
| `extension.cmake` | b | becomes `CMakeLists.txt` |
| `provider.cpp`, `extension.cpp`, `extension.json`, `library.json`, `models.lock.json`, `functional/*.json` | d | upstream registry and harness metadata |
| `tests/probe_test.cpp`, `tests/weights_test.cpp`, `tests/gguf_builder.hpp`, `tests/text/*`, `tests/spec/policy_test.cpp` | a | CPU tests |
| `tests/cache/cache_test.cpp`, `tests/spec/spec_test.cpp`, `tests/oracle/*`, `tests/bench/*` | a/b | GPU tools; built, not run (cache_test adapted to §3.2) |

### 2.4 Counts

| Category | Files |
| --- | --- |
| a: copied as is | 60: 58 of `src/models/inkling2/` (engine, kernels, DSpark, vision, text front-end, config/probe/weights, tests, goldens, licence material), `src/ext/state_declaration.{hpp,cpp}` |
| b: copied and adapted | 10 of `src/models/inkling2/`: `runner.{hpp,cpp}`, `cache_adapter.{hpp,cpp}`, `state_layout.{hpp,cpp}`, `text/gufo_adapter.hpp`, `probe.hpp` (one include), `THIRD_PARTY.md` (provenance line), `CMakeLists.txt` (from `extension.cmake`) |
| c: shims over ours | 17: 14 forwarding headers in `include/gufo/ext/`, `src/ext/text.hpp`, `src/ext/session_state.{hpp,cpp}` |
| d: not needed | 8 of `src/models/inkling2/` (`provider.cpp`, `extension.cpp`, `extension.json`, `library.json`, `models.lock.json`, `functional/*.json` x2, `stream_dialect.hpp`), 183 of `include/gufo/ext/`, 15 of `src/ext/`, 11 of `src/mem/`, 5 of `src/sched/`, and the upstream core behind the headers |

Plus additive edits to 10 existing files (§5). The boundary is 87 new files
and 10 edited ones, under the 120-file limit, and no Flash-Next or 27B code
path changes.

## 3. Core decisions

### 3.1 Server registration

Our server has no extension registry. `InferenceBackend::load` already
dispatches on `general.architecture` (`deepseek4`, `qwen4exp`, `qwen35`). A
new branch handles `inkling2_loop`:

1. `cli::OpenModelArtifact` opens the GGUF as today. Only when that fails, the
   file is reopened with `GgufOpenOptions{.allow_unsized_tensors = true}`, and
   accepted only if its architecture is `inkling2_loop` and
   `models::inkling2::ProbeInkling2Gguf` binds it. Every other model opens
   exactly as before.
2. The branch rejects options Inkling does not take (`--abliteration-*`,
   `--hc-mode`, `--enable-yarn`, `--kv-cache-type`, `--kv-pool-bytes`, any
   speculative backend but `dspark`) before loading weights.
3. `models::inkling2::CreateInkling2TextRunner` builds the runner; the
   existing generic tail (`TextRunnerPool`, `TextGenerationScheduler`) serves
   it like every other runner. One canonical spelling: `--model`,
   `--dspark-model`, `--mmproj`, `--sessions`, `--context`, `--cache-disk`.

`gufo diagnose`, `gufo prompt`/`bench` for Inkling are out of scope (the upstream
bench and oracle tools are built as separate targets instead).

### 3.2 Cache seam: `cache::Adapter` into our `ComponentTextCache`

Inkling's `Inkling2CacheAdapter` is a `cache::Adapter`, the same interface our
Flash-Next and 27B adapters implement, so it plugs into our
`ComponentTextCache` directly. That gives Inkling our live frontiers, disk
checkpoints, learned divergence and system-prompt boundaries, rewind points,
idle-slot release (`live_frontier_captured`) and the persistence queue
(7f5d13bb) with no Inkling-specific cache code. I4 tunes and tests it; I3 only
connects it.

Two differences from upstream's cache:

- **Window rows.** Upstream added `ComponentKind::kWindowRows` (a component a
  continuation reads only the last `window_rows` of) to its cache, disk
  format and Rust manifest. Ours does not have it, and adding it touches the
  shared cache code Flash-Next runs on. This stage instead describes each of
  the 80 window K/V rings (and the drafter's 4) as a **private-state
  component** of `1024 x 2 KiB` holding the last 1,024 rows at the boundary
  (zero-padded before row 1,024), copied out of and into the ring by
  `SessionStateAccess`. A checkpoint is the same bytes a continuation reads,
  as with upstream's window rows (upstream keeps up to 1,279 rows per ring
  because it rounds to 256-row chunks); what it loses is chunk sharing of
  window rows between neighbouring checkpoints. The 16 global K/V streams
  stay `kAppendRows` and are borrowed in place (`BorrowRowsView`), charged to
  the ledger as Flash-Next's rows are. Whether I4 ports `kWindowRows` is
  decision D2.
- **Backing plan.** Upstream's `BackingPlan()` sizes a pinned pool for upstream
  `CreateHipComponentCacheResources`. Ours sizes snapshot arenas itself, so the
  override is dropped.

The runner builds its `ComponentCacheResources` through a factory the server
injects (`Inkling2RunnerOptions::make_cache_resources`), which is our existing
`CreateHipComponentCacheResources<Adapter>` template from
`inference_backend.cpp`. No cache code moves.

### 3.3 Session state next to our arenas and ledger

Upstream `mem::SessionState` maps the global K/V regions in 2 MiB pages as
rows are written, lends pages to checkpoints and charges a shared account
(#1251, #1258, #1333). Our arenas and ledger do not know it, and mixing the
two is PLAN §4's main risk.

This stage provides `gufo::mem::SessionState` as a **plain allocator used only
by extensions** (`src/ext/session_state.*`): every buffer of the declaration
is one zeroed `hipMalloc` (kContext and kWhole regions at full context, kFixed
as declared), `Region::Ensure/PrepareWrite/Restore/SettleRemaps` are no-ops,
`DemandMapped()` is false and `account()` is null. This is upstream's own
behaviour when demand mapping is off, so the engine and its claims
(`session_bytes()`, `demand_mapped_bytes() == 0`) are unchanged code. Nothing
of Flash-Next or 27B allocates through it. The cost is full-context K/V per
session: 16 global streams x 2 KiB = 32 KiB per token per session (8 GiB at
262,144 tokens) plus 40 x 2 window rings of `1024 + ubatch` rows. Demand
mapping (and lending pages to the RAM cache) is I6's #1251/#1258/#1333 item.

Because of that, `LoadInkling2` defaults the context to 262,144 tokens when
`--context` is not given (logged as `event=inkling2_default_context`), not
the native 1,048,576 (which would allocate and clear about 32 GiB per session,
36 GiB with DSpark, next to Flash-Next). An explicit `--context` is honoured
up to the native context and refused above it. I6 (demand mapping) can lift
the default.

### 3.4 Runner contract

Our `server::TextModelRunner` is the ancestor of upstream's
`ext::TextModelRunner`; the runner is ported member by member:

| Upstream member | Ours |
| --- | --- |
| `Descriptor()` with `sampling_defaults`, `scheduling` profile | our descriptor has neither: the sampling defaults are a server preset, `TextModelPreset::kInkling2` (temperature 1, top_k 0, top_p 1, min_p 0, the official `generation_config.json`; only values the command line or request supply override it); the runner keeps unsplit passes. The descriptor itself is the host-only `descriptor.hpp` (`snapshot`, `fork`, `partial_prefill_retention` set, as Flash-Next: captures go through the component lease; `inkling2_descriptor_test` checks the pool accepts it with persistence) |
| `ResourceClaim()` with `demand_mapped_state_bytes`, `expert_cache` | dropped; `state_capacity_bytes` from `hipMemGetInfo` as the Flash-Next runner does |
| `CreateComponentCacheResources(ledger, ram)` / `...ForSessions` | `CreateComponentCacheResources(ledger)` via the injected factory; `UsesComponentCache()` true |
| `TextRunnerState::state_account()`, `SetPrefillYield`, `SetPrefillPromptEnd` | not in ours: no demand-mapped account; prefill is unsplit (yield groups 1), cancellation polling kept |
| `HeldText()` | not in ours; see §4.2 |
| `ToolDialectId()`, `ReasoningDelimiters()`, `ReasoningGrammarMarkers()`, `ToolGrammarSyntax()` | not in ours; see §4.2 |
| `Descriptor().persistence` | ours requires it for disk checkpoints: identity bytes from `BuildIdentity`, payload version 1 |
| everything else (Prefill, PrefillThrough, SelectNext, Advance, DecodeStep/DecodeBatch with DSpark and copy drafts, AdvanceBatch, Idle) | same shape, kept |

### 3.5 Build system

- `src/models/inkling2/CMakeLists.txt` (from `extension.cmake`): host library
  `gufo_inkling2` (config, weights, probe, text front-end), HIP library
  `gufo_inkling2_hip` (engine, state layout, cache adapter, DSpark, vision,
  kernels, the session-state shim), `gufo_inkling2_runner` (runner, needs the
  server headers; linked into `gufo` only). CPU tests `inkling2_probe_test`,
  `inkling2_text_test`, `inkling2_weights_test`, `inkling2_policy_test`
  registered with CTest label `inkling2`; GPU tools
  `inkling2_cache_test`, `inkling2_spec_test`, `inkling2_oracle`,
  `inkling2_bench`, `inkling2_vision_bench` built when HIP is on and not
  registered as CTest tests (they need the GGUF and a GPU).
- `src/ext/CMakeLists.txt`: `gufo_ext_hip` (session-state shim,
  state declaration); `include/` is added to the include path of the Inkling
  targets only.
- `tools/ci/kernel-resources.json`: Inkling kernels that use scratch get
  allowances from `check-kernel-resources.py --report` of the built binary.
- `build/b1/build.sh` targets: `gufo`, the four CPU tests, the GPU tools.

## 4. Output text and our HTTP layer

### 4.1 What the model writes

A turn is a list of blocks, each closed by `<|end_message|>`:
`<|message_model|><|content_thinking|>R<|end_message|>`,
`<|message_model|><|content_text|>A<|end_message|>`, and calls
`<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>`.

Upstream registers a tool dialect and reasoning delimiters with its HTTP layer
so the server parses that spelling, constrains it with a grammar, and holds
back header text (`HeldText`). Our HTTP layer knows `<think>`/`</think>` and
three built-in tool formats (JSON, Qwen XML, DeepSeek DSML), hard-coded in
`openai_chat.cpp` and `JsonConstraint`.

### 4.2 This stage

The runner's `Piece()` already decides, from committed tokens only, what each
token contributes to the streamed text. It is changed to stream a spelling our
HTTP layer parses, without touching shared code:

- thought: `<think>` for the header + `<|content_thinking|>`, `</think>` for
  its `<|end_message|>` (our reasoning splitter, `ReasoningBudgetTags()` stays
  on the native control tokens, so budgets still count and force natively);
- answer: the text, framing dropped (as upstream);
- a later thought (the model may think again after an answer block): nothing.
  Upstream joins it to the reasoning (`repeats=true`); our splitter knows one
  reasoning span, so streaming it would put it in the content. The framing
  is the host-only `framing.hpp`, tested by `inkling2_framing_test`;
- anything else (a call block the model writes without declared tools): its
  literal bytes, as upstream streams them.

Our `ConstrainChatRequest` builds a grammar for every request with `tools`
(unless `tool_choice` is `none`) or `response_format`, and the built-in
grammars describe `<tool_call>` text the model never writes. So
`BuildConstraintVocabulary()` returns null and those requests are refused with
our existing "model does not support structured output". Text, reasoning and
images serve; tool use waits for D1. Without declared tools no header text is
held back, so upstream's `HeldText` hook is not needed for what serves now.

## 5. Flash-Next and 27B paths

Unchanged code paths. Shared-file edits are additive:

- `src/core/gguf_reader.*`: `GgufOpenOptions{allow_unsized_tensors}` (default
  false), `GgufTensorInfo::sized` (default true), `FirstUnsizedTensor()`. The
  default open takes the same path as before.
- `src/core/hip/weight_upload.*`: `CopyMapped()`; the shard records its mapping
  address. Existing `Copy()` unchanged.
- `src/core/platform/prefault.hpp`: `ReleaseMappedPages()`, new function.
- `src/cli/serve/inference_backend.{hpp,cpp}`: the `inkling2_loop` branch
  (`LoadInkling2`) and the fallback open (§3.1); nothing new runs for other
  architectures, whose open succeeds first.
- `src/cli/kv_cache_type.cpp`: an `inkling2_loop` row (explicit `fp16` only).
- `CMakeLists.txt`: `add_subdirectory` and the `gufo` link.
- `THIRD_PARTY_NOTICES.md`: the inkling2-gufo row and licence links (as
  upstream).

## 6. BF16 matrices

The engine has two kernel tiers. `hip/fast.hip` (batched decode, MMA GEMV,
grouped MoE, DSpark verification) is Q8_0/NVFP4 only. `hip/kernels.hip` is the
generic tier: `Gemm`, `MoeGemm`, `EmbedRows` for every supported type, BF16
included, F32 weights after an exact dequantisation and F32 accumulation, F32
activations (no activation quantisation). The engine selects the fast tier per
layer (`LayerFast::proj/oproj/tiny/moe`, `head_fast`) and otherwise falls back
to the generic tier, in decode and in prefill.

Our target GGUF (BF16 attention/projection matrices, BF16 embedding and LM
head, NVFP4 experts with F32 scale in layers 0–19, BF16 experts in 20–23)
therefore runs:

| Part | Path | Exact |
| --- | --- | --- |
| attention/projection, LM head, embedding (BF16) | generic `Gemm`/`EmbedRows` | yes: BF16 to F32, F32 accumulation |
| experts 20–23 (BF16) | generic `MoeGemm` | yes |
| experts 0–19 (NVFP4 + scale) | fast NVFP4 MoE (activations quantised to int8, as upstream) if gate/up and down are both NVFP4, else generic | fast: as upstream; generic: exact |
| decode with several sessions | one session at a time (`batch_capable()` needs Q8_0 everywhere) | yes |
| DSpark | refused at load (needs a Q8_0 LM head and a Q8_0 drafter) | — |

So the brief's "decode GEMV, prefill GEMM and grouped MoE for BF16" exist as
the generic kernels: correct first, speed unmeasured (no GPU runs in this
stage). Fast BF16 kernels (and with them batched decode, verification and
DSpark on the official weights) are decision D3.

`UD-Q4_K_XL` (upstream's target) keeps its fast paths unchanged.

## 7. GPU tests for the combined pass (I8)

Built here, not run:

| Target | What | Needs |
| --- | --- | --- |
| `inkling2_cache_test` | capture/restore bit identity, in-pass checkpoints, window state, drafter state | GGUF (`INKLING2_GGUF`) |
| `inkling2_spec_test` | DSpark and copy-draft verification equals plain decode; decode inside a yield | GGUF + DSpark GGUF (UD-Q4_K_XL only until D3) |
| `inkling2_oracle` | per-token logits dump for R-A/R-B comparison (`tests/oracle/compare_dumps.py`) | GGUF |
| `inkling2_bench` | prefill/decode speed | GGUF |
| `inkling2_vision_bench` | image encoder speed | mmproj |

Command shape (I8, GPU host, one combined window, both our GGUF and
`UD-Q4_K_XL`): the b1 objects with the model directory mounted and the GPU
devices passed, e.g. `tools/docker/pinned_rocm101.py run --build-dir build/b1
--mount <models>:/models:ro -- /build/obj/src/models/inkling2/inkling2_cache_test
/models/inkling-2-mini-official.gguf` (the b1 wrapper itself is CPU-only), or
the same targets from a `gpu-test` preset build. Also in I8: `gufo serve llm
--model <gguf>` text/reasoning/image smoke, and the kernel-resources
allowances on the release binary (two Inkling kernels use scratch in b1).

## Decision needed

- **D1. Native tool calls and grammars.** Decided (coordinator,
  2026-11-29): a built-in `kInkling2` format beside `kDeepSeek`, matching
  upstream's dialect and grammar semantics exactly. Not implemented in this
  pass; it is its own work item, because upstream's semantics rest on three
  upstream features our tree lacks, each a shared-code port:
  1. `JsonConstraint::ToolSyntax`/`ValueSyntax` (#1013, #1303 and fixes
     #1343, #1388): open/name_prefix/name_suffix/close literals, compact JSON
     with **sorted keys** (`values.sorted_keys`, `whitespace=false`) and
     `reasoning_header`. Our compiler has the three hard-coded formats and
     schema-order objects; sorted keys and compact values need compiler work.
     Upstream's diff for this is about 730 lines in `json_constraint.cpp`
     plus 350 lines of tests.
  2. Reasoning grammar markers: under a grammar the thought opens with
     `<|content_thinking|>` and closes with
     `<|end_message|><|message_model|><|content_text|>` (token bytes), not
     `<think>`/`</think>`, so `WithReasoning` needs runner-given markers
     (upstream `ReasoningGrammarMarkers`).
  3. The HTTP side: markers `<|content_invoke_tool_json|>`, closer
     `<|end_message|>`, the scanner of `text/tool_dialect.cpp` (upstream
     `stream_dialect.hpp` Scan) in `openai_chat.cpp`'s buffered and streamed
     parsers, and `HeldText` in the scheduler (a held header at a final stop),
     each behind `ToolFormat::kInkling2` so Qwen and DeepSeek are unchanged.
  The runner side is ready: `framing.hpp` already streams upstream's call
  spelling, and the call masks (`call_required`, `call_names`,
  `header_names`) are ported. Plan: (1) `ToolFormat::kInkling2` and its
  grammar in `json_constraint.{hpp,cpp}` with upstream's
  `json_constraint_test` cases for it; (2) reasoning markers; (3)
  `openai_chat.cpp` markers/closers/scanner with upstream's Inkling dialect
  tests (`tests/text` dialect goldens already pass); (4) runner returns its
  constraint vocabulary and `ToolFormat() == kInkling2`.
- **D2. Window rows in the cache.** Keep private-state rings (this stage) or
  port `kWindowRows` (cache, disk format, Rust manifest). Recommendation: keep
  private rings through I4 and measure checkpoint size and capture time in I8;
  port only if disk traffic is the bottleneck.
- **D3. Fast BF16 kernels.** Batched decode, verification and DSpark on the
  official weights need BF16 variants of `ProjMulti`/`GemvMma`/the grouped
  MoE and a BF16 DSpark head. Recommendation: measure the generic tier in I8
  first; write BF16 fast kernels in I6/I7 with the optimize-kernel workflow.
- **D4. DSpark at official precision.** The official drafter is BF16; the
  drafter kernels are Q8_0. Options: BF16 drafter kernels (with D3), or
  converting the drafter to Q8_0 at load (proposals only; verification stays
  exact). Recommendation: decide with D3.
