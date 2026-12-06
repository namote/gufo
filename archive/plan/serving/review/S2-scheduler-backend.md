# S2: scheduler and model backend review

Scope: `src/cli/serve/{text_generation_scheduler.*, inference_backend.*,
text_model_runner.*, text_generation_backend.hpp, request_memory_budget.hpp,
generation_metrics.hpp}`, `src/core/speculative/`, and their tests. Read-only,
done at 8d68d88b6. Production path: Flash-Next with MTP, batched
`QwenFlashNextTextRunner::DecodeBatch`.

## Bugs (most severe first)

### B1: a malformed lane fails every peer in a batched decode (CONFIRMED, low)
`TextRunnerPool::DecodeBatch` (text_model_runner.cpp:2598-2627) checks each
lane's step after the runner returns. A bad lane (`invalid execution width`,
`invalid batched decode step` with empty selections and no stop, `embedded stop
selection`) **throws for the whole call**. By then, earlier lanes have already
run `sampler.Accept` and `generated.push_back`. The scheduler catches the throw
(text_generation_scheduler.cpp:2585-2593) and calls `CompleteFailure` on every
peer with that lane's exception. This is the same class as the engine KV bug:
one session's error ends its peers' requests. On Flash-Next MTP these checks are
the only path left: the runner itself reports per-lane `BatchOutcome`s
(inference_backend.cpp:3600-3611), and test
text_generation_scheduler_test.cpp:1904 covers that. Other runners still throw
for the whole batch:
- Qwen-27B DFlash `DecodeBatch`: inference_backend.cpp:1699-1717
- Qwen `AdvanceBatch`: 1722-1767
- DeepSeek DSpark: 2397 and 2401. The 2401 throw comes after some lanes have
  already advanced.
- DeepSeek `AdvanceBatch`: 2452
- Flash-Next `AdvanceBatch` token-range check: 3551-3554

Proposal: in the pool, set `step.failure` for the offending lane and skip its
commit instead of throwing. Give runners a shared helper that turns an outcome
into a per-lane failure (see S5). About 40 lines. Risk: **behaviour** (only on
error paths). Cache keys are untouched.

### B2: every cancelled lane in a batch triggers a blocking device probe (CONFIRMED, low)
A cancelled Flash-Next lane comes back as a plain `runtime_error("Flash-Next MTP
failed: generation cancelled")` (inference_backend.cpp:3607-3611). The scheduler
classifies every lane failure first (text_generation_scheduler.cpp:2595-2603).
Only after that does it check `CompleteIfStopped` (2607). So each client
disconnect during batched decode runs `ClassifyFailure` → `DeviceUsable()`
(inference_backend.cpp:1142-1157): a memset plus a poll loop that can block up to
5 s, with the whole scheduler stalled. The same thing happens N times when a
whole-batch throw is completed with `classified=false` (2588-2591, 2482-2486):
one probe per peer.

Proposal: before classifying a lane, check `CompleteIfStopped`, or check
`CancellationRequested`. Also classify a whole-batch failure once. Under 20
lines. Risk: **none** (the responses are the same).

### B3: image-memory admission can refuse instead of waiting (PLAUSIBLE)
`RequestMemoryReady` returns kFits from `Check` (text_generation_scheduler.cpp:1570).
`TextRunnerPool::Acquire` then calls `ReserveRequestMemory` (text_model_runner.cpp:2657),
which ends in `RequestMemoryBudget::Acquire` (request_memory_budget.hpp:144-158).
`Acquire` re-reads live headroom (hipMemGetInfo, MemAvailable) and **throws at
once** when the claim no longer fits. It skips the kWait / 30 s retry, even when
the cause is releasable, for example host memory pinned by a disk-cache write
that started between the two calls. The scheduler then fails the request with
"image needs more memory" (1539-1545).

What would settle it: an image request admitted while the disk writer is
staging. Proposal: have `Check` return a token that `Acquire` honours, or map an
`Acquire` refusal back to a `slot_deferred` park. Risk: **behaviour** (the
image path only).

### B4: admission's row check can pass while `ReserveRows` then refuses (PLAUSIBLE)
`AdmissionReady` (text_model_runner.cpp:2263-2290) counts blocks with
`AdmissionRowBlocks`. The `TryGrowRows` comment (2401-2404) says a runner "may
still need blocks `extra` does not count (copies of shared blocks)", and
`QwenGpuArena::ReserveKvRows` adds `shared_frontier` (models/qwen/hip/arena.cpp:1565-1572).
At admission, `request->runner_request.ReserveRows(row_limit)`
(text_generation_scheduler.cpp:1467) throws `length_error`. The request fails
with a raw "pool" error even though waiting for residents would have worked.
In growth, the same throw is treated as "wait" (text_model_runner.cpp:2405-2409).

What would settle it: a full shared pool where the new request's restore
frontier lands inside a shared block. Proposal: treat a `length_error` from
admission `ReserveRows` like `!AdmissionReady`: release the lease and
`waiting.push_front`. Risk: **behaviour**.

### B5: after a stall, a lost device leaves waiting clients blocked forever (CONFIRMED, by design?)
`MonitorStalls` → `MarkDeviceLost` (text_generation_scheduler.cpp:953-983) only
sets the flag. Admitted and queued requests are completed only by the scheduler
thread, which is the thread that is stuck. `Request::Wait` (3378-3402) waits on
`output_condition` with no device-lost wake-up, and deadlines are also checked
only by the stuck thread. HTTP handlers then hang until the supervisor restarts
the process. `/health` does report the loss (http_server.cpp:2532).

Proposal, if a reply is wanted before restart: `MarkDeviceLost` from the monitor
completes queued requests, and `Wait` uses a timed wait that checks
`device_lost`. Risk: **behaviour**. Hold this for the user. It may be intended.

## Structure (largest payoff first)

### S1: inference_backend.cpp is 5,965 lines and holds three model runners
It contains `QwenTextRunner` (27B, 1234-1870), `DeepSeekTextRunner`
(1962-2700), `QwenFlashNextTextRunner` (2768-3760),
`FlashNextCollectionRunner` (5300+), the Qwen chat/scoring helpers, and the
loader dispatch. AGENTS asks that model code stay with its model. Proposal: move
each runner and state into `src/models/<model>/serve_runner.cpp` behind a
`CreateTextRunner(reader, options)` factory, and keep `InferenceBackend` as the
facade. About 4k lines moved. Risk: **none**. Persistence descriptors and
identities are untouched; they only move with their code.

### S2: loader option checks are architecture string comparisons
inference_backend.cpp:4000-4082 holds repeated `architecture != "qwen4exp"`,
`== "qwen35"`, `!= "deepseek4"` and `== "inkling2_loop"` checks: abliteration
profile count, `--hc-mode`, `--enable-yarn`, `--inkling-dense-precision`, disk
staging, and the native-context key. These are negated identity gates, which
the memory rule forbids. Proposal: a per-architecture traits table (exhaustive
switch) with `max_abliteration_profiles`, `hc_mode`, `yarn`, `dense_precision`,
`disk_staging` and `context_key`, checked in one loop. About 120 lines. Risk:
**none** (the error text can stay the same).

### S3: src/core/speculative is Qwen-27B code living in core
`speculative_verifier.hpp:15-20` includes `models/qwen/{dflash_policy,
generator, tokenizer, hip/executor}.hpp`. Its constructors take
`hip::QwenGpuExecutor` (hpp:282-286), and `VerifyBatch` `dynamic_cast`s to
`QwenGpuSpeculativeTarget` (cpp:162). `draft_backend.hpp:14` includes the Qwen
tokenizer. The only generic file there is `prompt_lookup.hpp`, which qwen4exp
and inkling2 use. Its comment at line 165 still names "Flash-Next". Proposal:
move the verifier and draft backend to `src/models/qwen/speculative/` and keep
`prompt_lookup.hpp` in core. Small (a file move plus includes). Risk: **none**.

### S4: Qwen and Flash-Next details in the shared backend interface
- text_generation_backend.hpp:24-26 includes Qwen abliteration, chat-template
  and tokenizer headers.
- `ChatRequest` carries `models::qwen::AbliterationOverrides` (217, 221).
- `hc_mode()` is a Flash-Next-only virtual (525-527).
- `InferenceBackend::Impl::State` keeps a `models::qwen4exp::Model` pointer for
  profile updates (inference_backend.cpp:3780-3786).

Proposal: move the override struct to a neutral `serve/abliteration_options.hpp`.
Report model options through one `model_properties()` map for `/props`. Give
runners a `ProfileUpdater` interface instead of the typed pointer. Medium size.
Risk: **none** (`/props` output stays the same).

### S5: the per-lane batch failure contract is re-implemented in each runner
Every batched runner converts its own outcomes into `failure` pointers
differently: Flash-Next with `BatchOutcome`, DeepSeek with interrupted→serial
fallback, Qwen not at all. Proposal: a base helper that runs a batch functor
and maps (completed, error) per lane, plus the pool-side fix from B1. Then
"one lane never fails its peers" holds structurally. About 80 lines. Risk:
**behaviour** (error paths only).

### S6: text_generation_scheduler.cpp is 3,797 lines in one `Impl`
It holds admission (memory, publication and shared-prefix waits), the prefill
budget policy, decode batching, scoring units, progressive KV rows (the
guarantor), abliteration readmission, and idle maintenance. Proposal: split it
into `scheduler_admission.cpp`, `scheduler_rows.cpp` and `scheduler_decode.cpp`
over a shared `SchedulerState`. Large. Risk: **none**.

### S7: dead code and stale comments
- Dead branch: `StepDecodeBatch` sends scoring requests to `StepScoreBatch`
  (text_generation_scheduler.cpp:2398-2405). Its only caller (3160) builds the
  batch with `PopGenerator`, which returns only generators (2697-2708).
- text_generation_backend.hpp:536-538: a comment about "the loaded tokenizer's
  control tokens ... trie" sits above `initial_output_state`. The accessor it
  described is gone since d910b92f9.
- text_model_runner.cpp:2247-2250 (`AdmissionRowBlocks`) and
  text_model_runner.hpp:88 and 620 explain shared rules by model name. They
  should state the rule (complete blocks behind writable frontiers).
- request_memory_budget.hpp:68-69: a generic budget class carries the
  client-facing message "image needs more memory ...". That is fine while only
  image claims exist; name the claim kind if another one is added.

Risk for all of S7: **none**.

## Looked at, fine
- Flash-Next MTP `DecodeBatch`, `AdvanceBatch` and `ScoreBatch` isolate
  per-lane failures and cancellations, and the engine drops a cancelled row
  without changing its peers. A peer's KV exhaustion fails only its own lane.
  Covered by text_generation_scheduler_test.cpp:1904.
- Device-lost handling: batches fail all lanes only after a probe confirms the
  loss, and leases are retained (`device_lost_requests`). New submissions are
  refused.
- Cancellation:
  - `Request::Cancel` and its destructor set a flag.
  - Queued cancellations are handled by `ProcessQueuedCancellations`.
  - Parked queues (`waiting`, `kv_waiting`, `capturing`) are swept on shutdown.
  - `CompleteFailure` and `CompleteCancelled` release output-budget bytes and
    the `/slots` session under `output_mutex`.
- Output backpressure accounting (`PublishPiece`, `Wait`, `~ScheduledRequest`)
  balances its reserve and release calls.
- Submit queue and per-client limits are checked under `queue_mutex`. The
  prompt is moved only after the enqueue snapshot.
- Shared scheduler and pool code has no model-identity branches. Models differ
  only through `TextRunnerCapabilities` and `RowBlockPool`; only comments name
  models.
- 32-bit limits at 1M tokens:
  - `ReserveRowBlocks` casts rows to uint32, bounded by `max_context`, which
    the loader keeps within uint32.
  - `PromptLookup` stores uint32 positions.
  - Its 21-bit key packing covers Flash-Next's 248,320-token vocabulary.
- `RequestMemoryBudget` sums claims with overflow checks. Scratch is counted as
  the maximum over claims, which is correct because image prefill is serialized
  on the scheduler thread.
- `generation_metrics.hpp`: relaxed atomics, with CAS loops for the double
  totals. Failed requests are deliberately excluded.
