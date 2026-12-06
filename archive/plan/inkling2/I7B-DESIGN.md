# I7b design: our serving optimizations on Inkling

Status: written before the code, for [I7B-BRIEF.md](I7B-BRIEF.md). Running
notes: [I7B-NOTES.md](I7B-NOTES.md). Branch `ai-tools/port-u4f`, base
`27577a63`. No GPU, model or server run backs anything here; every
measurement this needs is in [I8-CHECKLIST.md](I8-CHECKLIST.md) §4.

## 1. Decision table

| # | Candidate | What Inkling has today (and where) | Decision | Reason |
| --- | --- | --- | --- | --- |
| 1 | Typical acceptance (`--typical-acceptance`, request `typical_acceptance`) | Nothing: `supports_typical_acceptance` is set only for Flash-Next MTP (`inference_backend.cpp`), so the option is reported off and warned as unsupported. DSpark verification is **coupled and exact** (§2) | **Implement, combined with upstream's coupled verification**: a draft the row's own selection rejects may still be kept by the Flash-Next rule and guards. Applies to every random-sampling request (coupled proposals, and the argmax proposals of top-k/top-p/constrained requests, each with its own width calibration). Same option, request field, `/props` field and log names | Same relaxation, same guarantee class as Flash-Next (off = exact; on = Medusa rule; greedy never). Flash-Next measured +8…+25 % sampled decode with it |
| 1a | Upstream "exact p/q rejection sampling" | Upstream has **no** p/q rejection sampling. Its DSpark (ported unchanged, `runner.cpp` `Resolve`/`ModeOf`) draws each proposal with the uniform the target's own draw will use and keeps it while the target's draw equals it; its `EXPERIMENTS.md` lists "Rejection sampling of sampled proposals" under "Not exact, not taken". The acceptance calibration (`dspark_policy.hpp`) only sizes the verification width | **Keep upstream's coupled verification** as the base, combine typical acceptance on top; p/q rejection stays out (I8 experiment only, §5) | Coupled verification equals AR draw for draw (seeded replay, cache restore, batch membership all keep the same tokens); p/q only preserves the distribution and needs the drafter's q over its 65,536-row head on the host |
| 2 | Prompt lookup (`speculative::PromptLookup`) | Present (upstream port, our core class through `gufo/ext/prompt_lookup.hpp`): sampled requests copy first (24-token match, own calibration, `CopyBackoff`), greedy requests append a copy after the drafter's proposals, a fully kept copy widens to 64 rows; batched lanes copy first | **No change.** Copied rows stay exact under typical acceptance (Flash-Next guard). The agreement stop is not ported | KNOWHOW V3 wrap-up: the franzmoca agreement stop was never faster (−2.8…+1.0 %), reverted at 98b5c07a. Upstream measured greedy copies at ±2 %. The relation (copy when it matches, drafter otherwise, both for greedy) is already the evidence-backed one. Counters go to I8 |
| 3 | "Pins" | `host_pin_totals` counts **GPU-visible host buffers** with a long-term pin (`hip::HostAllocations`, #1249: pinned anonymous pages are never migrated, so compaction cannot evict the GPU queues), not device weights. Inkling already gets it for the shared snapshot arenas and staging (`CreateHipComponentCacheResources`) and weight upload (`hip::WeightUpload`). Its engine's six readback buffers (`h_rows` 64 × 200,058 × 4 B = 51.2 MB, argmax, linear-sampler in/out) and the drafter's two staging buffers are bare `hipHostMalloc` | **Implement**: those eight buffers become `hip::HostAllocations` (pinned, else the same `hipHostMalloc` fallback) | Same mechanism and fallback as Flash-Next; ≈ 51.3 MB more pinned. Used only through `hipMemcpyAsync`, so the host pointer stays valid on Windows too |
| 3a | Device weights, MALL and prefetch | Weights and scratch are `hipMalloc` only (no managed fallback); the decode MALL prefetch (`TouchList`, `CalibrateDecodePrefetch`, skipped on global visits from `bucket_ctx` 8192, upstream's accepted Nov 27 change) is ported | **No change** | Already upstream's measured state; the 22.9 GB official and 17.6 GB UD-Q4 weights do not fit the 32 MB MALL, and upstream measured predictive expert prefetch at −0.5 % |
| 4 | Time-slice scheduler, admission, batched decode | All shared: `TextGenerationScheduler` time-share credit (`decode_time_share_min` 10 ms, cap 1 s), bounded chunks (`Prefill` honours `max_input_tokens`, ≤ 4,096), batched plans 2–8 (`SupportedPlans` when `batch_capable()`), batched multi-token decode (`DecodeBatch`, width ≤ 8), progressive row admission (`RowBlocks`, I6a), cancellation between visits | **No change** (no gap found) | Inkling's descriptor and plans feed the same code paths as Flash-Next; I8 runs the concurrency matrix |
| 5a | Device-loss probe (`PollDevice`/`DeviceUsable`) | Missing: Inkling's runner derives from `TextModelRunner`, whose defaults report the device usable, so a GPU reset never marks the server lost | **Implement** (cheap): a private 4-byte buffer and stream, the same probe as `HipTextModelRunner` | The scheduler's idle probe and post-failure check then work for Inkling |
| 5b | Scoring API, `continue_final_message`, idle vision-workspace release, Han scale, logit-bias profiles, abliteration | Missing | **Not now** (listed) | Not cheap (scoring, continuation need runner work and their own tests), no hook (idle), or Qwen-specific (Han, logit bias, abliteration) |

## 2. How DSpark verification works (upstream, unchanged)

Per cycle, `Resolve` walks the verified rows j = 0 … W. Row j's token is
selected exactly as `SelectNext` would select it after the tokens before it
(masks, the request's sampler on a working copy, one uniform per row for
sampled requests). Proposal j is kept while it equals that selection; the
first selection that differs is the next anchor (`pending`). Coupled
proposals (temperature-only sampling) are drawn from the drafter's
distribution with the same uniform, so they agree wherever the two
distributions agree around it. Rows are selected by the device (greedy
argmax, or `gpu_linear` sampling with the uniforms known in advance) or on
the host.

## 3. Typical acceptance on that verification

At row j < `relax` (the drafter's rows; copied rows are never relaxed), when
the selection s_j differs from the draft d_j and the cycle budget allows
another kept token:

1. **Guards before any work:** the block the committed tokens left is
   `Block::kText` or `Block::kToolBody` (never inside a thought, nor after a
   header where the block or a call name is being chosen); d_j is neither a
   special (framing) token nor a stop; `SamplerState::TypicalAcceptanceOpen()`
   (request on, random sampling, no exact window).
2. **Target distribution:** the row's raw logits (host rows; a device-sampled
   row is read back once with `Engine::ReadVerifyRows`), the runner's masks
   (`ApplyRunnerMasks`), then `SamplerState::Distribution` on the working
   sampler before row j's token is accepted: the filters, penalties,
   grammar and temperature its own selection used.
3. **Rule:** `sampling::TypicalProposal` (Flash-Next's function, moved to
   `src/core/typical_acceptance.hpp`; Flash-Next keeps its names through
   using-declarations): p > 0 and p ≥ min(0.09, 0.3 · e^−H).
4. **Repetition guard:** `SamplerState::AllowsTypicalAcceptance(d_j)`
   (`TypicalGuard`: a 12-gram seen twice in the last 2,048 generated tokens
   is refused and opens an exact window of 512, doubling to 16,384), called
   only when the rule passes, as in `VerifyMtpTarget`.
5. **Kept:** d_j is emitted instead of s_j (its piece, and logprobs from the
   raw row when requested) and the walk continues at row j + 1. Its uniform
   was consumed either way (row j's draw), so later rows keep their
   precomputed draws; `CopyDrawStateFrom` publishes the RNG and the exact
   window exactly as Flash-Next does.

Unchanged by construction: greedy and seeded-greedy requests
(`uses_random_sampling()` is false), every request with typical acceptance
off (the new branch is behind `TypicalAcceptanceOpen()`), and copied rows.

The sampler's own reasoning phase (`InReasoning`) is off for Inkling: the
server attaches a reasoning budget only for runners whose output starts in
reasoning, and Inkling's starts `kAuto` (the model chooses the block). The
runner's block state is therefore the reasoning guard; it is also right for
a turn that thinks twice.

Cycle gate and width policy: whether a cycle may relax is decided once at
its start (`TypicalOpen`: a relaxing block and `TypicalAcceptanceOpen()`);
a cycle that starts elsewhere (e.g. right after a header) stays exact even
if it reaches text. Relaxing cycles learn their own calibrations
(`cal_typical_` for coupled proposals, `cal_typical_plain_` for the greedy
proposals of top-k/top-p or constrained sampled requests; default prior), so
typical keeps never reach the exact tables shared with greedy requests.

`supports_typical_acceptance` is set only when DSpark is loaded and the
runner reports multi-token decode (batched verification), so `/props` never
reports it on for a runner that cannot relax.

Cost: nothing for rows that agree. A rejected row of a request with typical
on costs one FP64 distribution over the vocabulary on the host (≈ 0.4 ms;
upstream's per-row host sampling cost) and, for a device-sampled row, a
0.8 MB read-back. At most one rejection ends a cycle; each typical keep
costs the same once more.

## 4. Changes

| File | Change |
| --- | --- |
| `src/core/typical_acceptance.hpp` (new) | `kTypicalEpsilon`, `kTypicalDelta`, `TypicalProposal` (moved verbatim) |
| `src/models/qwen38_flash_next/mtp_sampling.hpp` | uses the moved definitions (using-declarations; no behaviour change) |
| `src/models/inkling2/typical.hpp` (new, host) | `TypicalBlock`, `KeepTypicalDraft` (guards 1, 3, 4 on a given distribution source) |
| `src/models/inkling2/runner.cpp` | `Resolve` relaxation; `relax` rows from `DecodeStep`/`DecodeBatch`; `cal_typical_`; device probe |
| `src/models/inkling2/engine.cpp`, `dspark.cpp` | readback/staging buffers through `hip::HostAllocations` |
| `src/cli/serve/inference_backend.cpp` | `supports_typical_acceptance = use_dspark` for Inkling (Inkling branch only) |
| `src/cli/sampling_options.hpp`, `openai_chat.cpp`, `sampling.hpp`, `text_generation_backend.hpp`, `docs/SERVER.md` | wording: "Flash-Next MTP and Inkling DSpark" |
| `src/models/inkling2/tests/typical_test.cpp` (new, CTest `inkling2.typical`) | the rule and guards on Inkling's blocks, exactness when off/greedy, the published exact window |

## 5. I8 measurements (added to I8-CHECKLIST §4)

- Typical on/off, sampled (temperature 1, the official default), C1 and C4,
  alternated twice, per-request decode tok/s and accepted drafts; greedy
  unchanged by construction (one control). Gate as Flash-Next V3-2: a
  looping-prone prompt (seeds 1–4) shows no repeated lines with typical on,
  `tests/functional` `tools`/`structured` pass with it on.
- `inkling2_spec_test` with typical off: DSpark output equals AR (the
  existing exactness check), so the off path is proven unchanged on GPU.
- Prompt lookup counters (`lookup_tokens`/`lookup_accepted_tokens`) on
  `prompt_lookup_workflows.py`-style archives; A/B of greedy copies only if
  their acceptance is below half.
- Pins: startup `host_pin_totals` with the two docker flags (pinned grows by
  ≈ 51.3 MB, `fallback_bytes=0`), C1 greedy/sampled decode within noise of
  the hipHostMalloc build.
- Device probe: idle probe silent on a healthy server (no
  `device_probe_timeout`).
- Optional (not implemented): p/q rejection sampling of sampled proposals
  against the coupled rule, acceptance only (needs the drafter's q).

## Decision needed

- **D7b-1.** Production default for Inkling `--typical-acceptance`: off
  until I8 measures it (Flash-Next runs it on).
