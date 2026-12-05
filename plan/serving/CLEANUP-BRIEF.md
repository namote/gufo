# Brief: shared serving path fixes and cleanup (from the 2026-12-05 review)

Findings: `plan/serving/review/S1-http-api.md`, `S2-scheduler-backend.md`,
`S3-caches.md`, `S4-core.md` (IDs below: S1:B1 etc.). Re-check each finding in
the code before acting; drop it with a one-line reason if it does not hold.
User approved on 2026-12-05 the behaviour-changing fixes listed here ("ㅇㅇ
진행하자"). Everything under "Held" stays as it is.

## Track SA: scheduler and HTTP/API (src/cli/serve/{text_generation_scheduler,http_server,openai_chat,serve,text_model_runner,sampling_request,...}, not inference_backend.cpp)
1. Peer isolation as one rule: a session's failure never fails its batch
   peers. Put it in the shared runner/pool base (S2:S5) and fix S2:B1 on top
   of it; per-session results, peers keep their tokens. Test with a fake
   runner that fails one lane.
2. S1:B1 output backpressure: a full total budget must not fail a request
   whose own client keeps up. Make the slow request wait (stop producing for
   that lane) or account the total so only the lagging streams are charged;
   choose the simplest correct design, explain it in the commit. Test with
   fake slow and fast consumers. S1:B4 incremental tool-call parsing (no
   whole-output reparse per token), behaviour identical, with a test.
3. S1:B2 header reader: scan only new bytes, cap header size at a sane limit
   (document it), before auth. S1:B3 disconnect detection for non-streaming
   requests (extra bytes after the body; half-close is not a disconnect).
4. S1:B5 a cancelled non-streaming request answers as cancelled, not 200
   with `null`/"stop". S1:B6 the same engine error maps to the same status in
   streaming and non-streaming paths (context overflow from the engine is a
   400 `context_length_exceeded` only if it truly is the client's prompt;
   otherwise 500), with tests.
5. S2:B2 a cancelled request is recognised before error classification (no
   GPU health probe on disconnect). S2:B3/B4: settle with a test; fix if real.
   S2:B5: leave the behaviour, but answer queued requests with an error when
   the GPU is declared lost if that is a small change; otherwise list it.
6. Structure (no behaviour change): S1 per-dialect tool table chosen by an
   exhaustive switch (replaces marker-list guessing and the hard-coded `kQwen`
   in `ValidateContinuation`), Chat Completions through the shared response
   code if it is a verbatim move, duplicated helpers/option readers once,
   no whole-request copies in streaming closures, S2:S7 dead branch and stale
   comments, split `openai_chat.cpp` / `http_server.cpp` /
   `text_generation_scheduler.cpp` by stage if it is a move only.

## Track SB: caches and core (src/cache/, src/cli/serve/{component_text_cache,continuation_*,snapshot_pool}, src/core/, src/cli/{kv_cache_type,model_artifact,...})
1. S3 bugs: reclaim a failed publication's bytes at once (or count them out
   of the budget) and let recovery run in the live process instead of only at
   startup, so one I/O error does not stop all writes/evictions; tests with
   injected failures (the `DISK_STEP` hooks). S3 plausible: settle the
   cold-admission busy slot and the `noexcept WriteBackIdle` allocation abort;
   fix if real. The publication scan under the lookup lock: replace by a
   per-file index if it is a contained change, else list it with numbers.
2. S4 bugs: split-GGUF overflow error text, `--kv-cache-type` message,
   `CloneMappedWeightsToAnonymousPages` leak on thread start failure, log and
   bound the transfer-slot retirement (keep the policy, add a log line and a
   counter), `ReadFileAt` EINTR, list parser trailing comma.
3. Structure (no behaviour change): split `component_text_cache.cpp` by
   stage; Qwen-only code out of core into `models/qwen/` (`ModelConfig`,
   `IsValidQwen`, `ExtractModelConfig`, MTP/vision name checks, telemetry in
   `core/hip/detail`, `core/speculative` except `prompt_lookup.hpp`);
   `TextPreset` chosen by a model-declared preset instead of matching
   dimensions; `ResolveRecurrentState` through `kTextModels`; drop the dead
   `gemma4` row only if nothing loads it; one positional-read API; `getenv`
   through the env leaf; `kv_cache_type.hpp` without the Qwen policy include.
   Persisted cache keys and identities must stay byte-identical: add or keep a
   test that pins them.

## Held (do not change; the user decides later)
- Disk checkpoints when the device-code hash is empty (S4).
- Flash-Next cache key including session count/prefill capacity (S3).
- Retiring the legacy `ContinuationCache`/`ContinuationDiskStore` path (S3).
- Requiring GGUF keys instead of Qwen3.5-4B defaults; JPEGs with warnings;
  dropping the `gufo-server` alias (S4).
- Moving the model runners out of `inference_backend.cpp` (S2:S1, S2) waits
  until the qwen4exp cleanup has merged (it touches the Flash-Next runner).

## Rules
Builds only through `/tmp/claude-1000/s/783930464610/scratchpad/build_run.sh`
(one build at a time, `--parallel 8` at most; the host froze from parallel
builds once today). No GPU, no requests to production. CPU tests for the
touched areas and `check-format` pass per commit; GPU/functional tests you
add are built and listed for the lead's combined pass. Single-line
Conventional Commits with the attribution lines, never push, a second
Claude-subagent reviewer per track with each finding verified. Hand back:
commits, items done/dropped with reasons, behaviour changes, tests to run.
