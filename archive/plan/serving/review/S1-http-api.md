# S1: text request path, HTTP to scheduler

Scope: `src/cli/serve/{http_server.*, openai_chat.cpp, serve.cpp, sampling_request.hpp,
stop_sequences.hpp, logprobs.hpp, loop_detector.*, quote_tracker.hpp, websocket.cpp,
logging.cpp, trace.cpp}`, `src/core/{json_constraint.cpp, json_schema_regex.hpp,
reasoning.hpp, logit_bias.hpp}`. Read-only review at `8d68d88b6`; `src/cli/serve/`
has no README. Nothing was built or run.

## Bugs (most severe first)

### B1. A lagging stream can make a healthy peer's request fail (CONFIRMED path)
- `text_generation_scheduler.hpp:42-45`: 64 KiB buffered output per request, but only
  256 KiB in total, which all requests share (`OutputBudget`, `scheduler.cpp:615`, `:3661`).
- `PublishPiece` (`text_generation_scheduler.cpp:355-363`) refuses a piece once the
  *total* is full. The request that publishes next is then failed with
  `output_backpressure` (`:1993-1999`, `:1073-1078`). That may be a different request
  from the one whose consumer is lagging. Decoding never pauses for a full buffer.
- Scenario: production runs 8 sessions, and 8 × 64 KiB is more than 256 KiB. Four SSE
  consumers fall behind and each stays under its own 64 KiB: a slow WAN client, a
  client blocked in `SendAll` (SO_SNDTIMEO is 120 s, `http_server.cpp:2765`), or a
  handler doing the per-token reparse in B4. Together they fill the total, and the
  next token of a fifth, healthy stream fails its request. Logprobs make this much
  easier to hit: `QueuedPieceCost` charges `DecodedLogprobs::StorageBytes`, about 1 KiB
  per token at `top_logprobs=20`, so the 256 KiB total holds only about 250 tokens
  across all streams.
- This is the same class of bug as the shared-KV-block case. The scheduler owns this
  code (cross-check with S2); the HTTP consumers are what drive it.
- Fix options:
  - when the total budget refuses a piece, pause that request's decode instead of
    failing it, or
  - fail only the request with the largest backlog, or
  - size the total to at least sessions × per-request limit.
- Risk: **behaviour**.

### B2. An unauthenticated client can force a quadratic header scan (CONFIRMED)
- `http_server.cpp:91-104` `ReadUntil` runs `out.find("\r\n\r\n")` over the whole
  buffer after every 4 KiB read, and allows up to 16 MiB of headers.
- A client that streams 16 MiB of header bytes without a blank line forces about
  4096 scans of up to 16 MiB each, tens of GB of memchr, before any auth check. With 16
  connections (`max_connections`) the CPU is pinned and up to 256 MiB of RAM is held.
- Fix: search from `max(old_size, 3) - 3` and cap headers at 64 KiB (answer 431).
- Risk: **behaviour** only for requests with more than 64 KiB of headers, which no
  real client sends.

### B3. Non-streaming disconnect detection misses unread bytes and kills half-close (PLAUSIBLE)
- Non-streaming generation is cancelled only by `req.is_cancelled`, which calls
  `IsPeerDisconnected(fd)` (`http_server.cpp:600-602`, `platform/net.cpp:153-164`).
- **Missed disconnect.** Suppose the client sends any byte beyond Content-Length: a
  trailing CRLF after the body, which some clients send, or a pipelined request.
  `recv(MSG_PEEK)` then returns 1 forever, even after the client's FIN. Linux sets no
  POLLHUP on FIN, and POLLRDHUP is not requested. The request decodes to `max_tokens`
  and holds one of the 8 sessions.
- **Wrong cancel.** A client that half-closes (`shutdown(SHUT_WR)`) after sending its
  body is treated as gone, and its request is cancelled.
- Fix: request POLLRDHUP on Linux, or drain and discard the readable bytes (Connection:
  close means nothing else will be read). Optionally accept half-close.
- To settle: a test that sends body+`\r\n` and then closes.
- Risk: **behaviour**. The code is in `src/core/platform/` (S4), but only the HTTP
  path uses it.

### B4. Streamed tool calls reparse the whole output on every token (CONFIRMED, cost PLAUSIBLE)
- While `filter.in_tools()`, every token calls `StreamingGeneration` on `filter.raw()`
  (`openai_chat.cpp:3734-3739`, `:4780-4784`).
- That call runs `ParseGenerationOnce`, which calls `quotes.Reset(raw)`. Reset copies
  and rescans the full text, and `tool_marker` resets it again (`:2143`, `:2154-2158`).
  The full text includes the whole reasoning, because thinking is on.
- So the cost is O(total output) per token: O(n²) for a long call such as a
  `write_file` with tens of KB of content after a long thought.
- This CPU runs on the handler thread; when it falls behind, it feeds B1's backlog.
- Fix: parse incrementally from the tool marker's offset and keep the quote state
  across tokens.
- To settle: profile one streamed 20k-token tool call.
- Risk: **none** if the output bytes stay identical (`openai_chat_test` already pins
  them).

### B5. Inconsistent results when a non-streaming request is cancelled (CONFIRMED, low impact)
- With `result.cancelled`:
  - Responses and Messages answer 200 with body `null` (`openai_chat.cpp:4787-4788`
    returns `json::Value()`, which `:4857` dumps).
  - Chat answers 200 with partial text and `finish_reason:"stop"`
    (`NonStreamingResponse` `:3505`, `FinishReason` `:2535-2550`).
  - `/v1/completions` does the same (`http_server.cpp:1129-1146`).
- Today a cancelled result reaches only clients that are already gone. Shutdown closes
  sockets first (`HttpServer::stop`), and text requests carry no deadline. Any future
  server-side cancel, such as a deadline, a profile swap or a scheduler restart, would
  answer 200 "success".
- Fix: map `cancelled` to 499/503 in one place.
- Risk: **behaviour**, but invisible today.

### B6. `std::length_error` from the engine is reported as a client 400 (PLAUSIBLE)
- Every non-streaming handler catches `std::length_error` around `Wait()` and answers
  400 `context_length_exceeded` (`http_server.cpp:1163-1166`, `:1234-1237`,
  `:1411-1414`, `:1562-1565`, and `openai_chat.cpp:5048-5051`).
- The scheduler already checks the client's prompt length synchronously in `Submit`
  (`text_generation_scheduler.cpp:3591-3604`). So a `length_error` that comes out of
  `Wait()` is an internal one, for example `KV block count overflows`
  (`kv_block_layout.hpp:104`) or `Qwen verification exceeds a session context`
  (`batched_decode.cpp:634`).
- Such an internal error is then blamed on the client as 400. The streaming path
  reports the same error as 500 / `generation_failed`.
- Fix: catch `length_error` only around `start_*`, and let `Wait()` errors fall through
  to 500.
- Risk: **behaviour** (status code only).

## Structure (largest payoff first)

### S1. Replace marker-identity tests with one tool-dialect table
- Shared code decides which dialect is in use by inspecting the marker list:
  - `IsInkling2Markers` compares span contents (`openai_chat.cpp:226`, used at `:248`,
    `:268`, `:2262`, `:2450`).
  - `ReasoningToolMarkers` checks the list's size and last element (`:256-280`).
  - `markers.size() <= 2` / `> 2` stands for "native grammar, not the JSON fallback"
    (`:3212`, `:3734`, `:4780`).
  - `ValidateContinuation` hard-codes `ToolFormat::kQwen` (`:4972`). That is a latent
    bug: it becomes wrong as soon as a DeepSeek or Inkling 2 runner returns true from
    `SupportsContinueFinalMessage`.
- Proposal: a `ToolDialect` struct per `optional<ToolFormat>`, built by an exhaustive
  switch. It holds the call markers, closers, reasoning delimiters, reasoning-call
  markers, `streams_partial_calls` and the parser function. Pass the dialect through
  instead of `markers`/`closers`. Expose `backend.tool_format()` so continuation is
  validated in the model's own dialect.
- Size: ~250 lines moved, ~40 call sites touched. Risk: **none** with identical tables.

### S2. Split `openai_chat.cpp` (5129 lines) and `http_server.cpp` (3051 lines)
- `openai_chat.cpp` mixes:
  - Chat request parsing
  - three dialect tool parsers (Qwen `:1831`, DeepSeek/DSML `:1981-2085`, Inkling 2
    `:2085`)
  - the streaming text filter (`:2680-3130`)
  - Responses output (`:3226`) and Anthropic output (`:4459`)
  - Responses/Anthropic request helpers
  - scoring
- `http_server.cpp` holds the socket server plus the Completions, Responses, Messages,
  llama `/completion`, `/props`, `/slots`, `/metrics` and profile-update endpoints
  (`:437-1970`).
- Proposal:
  - `tool_dialects.cpp` (with S1)
  - `generation_parser.cpp`
  - `responses_output.cpp`
  - `anthropic_output.cpp`
  - `chat_request.cpp`
  - `text_endpoints.cpp` and `llama_endpoints.cpp`
  - `http_server.cpp` keeps only transport and routing.
- Size: large mechanical move. Risk: **none**.

### S3. Make Chat Completions a third `Output` of `CreateCompatibilityResponse`
- Responses and Messages share one generation driver (`openai_chat.cpp:4689-4862`).
  Chat has its own non-stream path (`:3501-3620`) and stream path (`:3622-3829`), with
  its own copy of: begin/progress, the filter, tool streaming, the error tail,
  Server-Timing and the cancelled handling.
- Raw `/v1/completions` streaming (`http_server.cpp:1000-1137`) repeats the error tail
  a third time.
- One driver would remove about 300 lines and the B5 inconsistency.
- Risk: **behaviour**, low, guarded by the existing goldens.

### S4. One copy of the small helpers and option readers
- Two of each helper: `Err` (`http_server.cpp:413`) and `Error` (`openai_chat.cpp:345`),
  plus `Now`, `RandomId` and `StatusReason`.
- The Server-Timing string is built 3 times (`http_server.cpp:404`,
  `openai_chat.cpp:3608`, `:4793`).
- `cache_prompt`, `cache_persist`, `return_progress`, `stream_options` and `max_tokens`
  are parsed separately in `OpenAiCompletions` (`http_server.cpp:948-975`),
  `LlamaCompletion` (`:1527-1540`) and `ParseRequest` (`openai_chat.cpp:1038-1053`,
  `:1222-1246`). The error codes differ by endpoint (`invalid_stream` against
  `invalid_request`).
- Proposal: shared readers that take the error-code spelling as a parameter, so the
  current codes stay unchanged.
- Risk: **none**.

### S5. Stop copying the whole request into stream closures
- `StreamingResponse` captures `ParsedChatRequest request` by value
  (`openai_chat.cpp:3644`).
- `CreateCompatibilityResponse` captures `chat` by value in `run` (`:4709`), copies
  `run` again into the streaming lambda (`:4851`), and `Output` takes `chat` as well.
- At 262k-token context, or with images, that means 2–3 extra copies of the message
  history per request.
- Proposal: `shared_ptr<const ChatRequest>`.
- Risk: **none**.

### S6. Small dead or odd code
- `/ready` falls back to `"minimax-h3"` (`http_server.cpp:341`), which is unreachable
  because `ready` requires a service.
- `LoopDetection`/`GenerationLoopMonitor` resets only on the first reasoning end, so a
  dialect with `ReasoningSpelling::repeats` (Inkling 2) never re-enters reasoning for
  the line rule. That is a note, not a bug.
- `ParseStopSequences` limits OpenAI to 4 sequences while the filter allows 64; this
  is intended.

## Looked at, fine
- HTTP framing:
  - Content-Length/Transfer-Encoding conflicts are rejected.
  - Duplicate Content-Length values must match.
  - Header token validation; 100-continue only on HTTP/1.1.
  - The body is truncated to Content-Length; over-read bytes are carried forward.
  - The body limit is raised only for authorized uploads.
- Auth uses a digest compare, and duplicate Authorization headers are rejected.
  OPTIONS before auth is CORS only.
- Connection limit and rejection workers: bounded drain, reap, and `stop()` join order.
  The fd is closed under `workers_mutex_`.
- Streaming writer:
  - the heartbeat thread and `send_body` share `write_mutex`;
  - `jthread` stop+join also runs on exceptions;
  - the chunk terminator is withheld after an unsent error event;
  - deferred headers turn a pre-start failure into a real 5xx (TextGenerationError is
    rethrown when `!started`).
- After the handler returns, the scheduler request is cancelled by
  `Request::~Request` (`scheduler.cpp:3342`) before the fd is closed. The
  cancellation flag is checked before `external_cancellation`, so a reused fd number
  is never polled on behalf of a dead request.
- `client_id` is the peer host without the port. It is used only for queue fairness,
  not for cache identity.
- `sampling_request.hpp`:
  - range checks use the JSON double, not the narrowed float;
  - neutral llama sampler values are accepted;
  - logit_bias keys are strict decimal ids, at most 1024 per request;
  - `repeat_last_n`/`min_keep` are bounded by real history sizes in `sampling.cpp`.
- `stop_sequences.hpp`: the prior-suffix exclusion and the match order are correct,
  and the size limits apply.
- `logprobs.hpp`: ordering follows vLLM and the byte-fallback correction is bounded to
  4 pieces.
- `loop_detector.*`:
  - tables are fixed (~2.6 MiB), and positions are int32, safe at 262k context;
  - the Bloom filter scales with the prompt;
  - the line rule is bounded.
- `json_constraint.cpp` / `json_schema_regex`:
  - schema bytes, depth, rules, states and work are all capped;
  - mask work over the limit throws a per-request error;
  - the batched decode keeps per-index failures (`text_model_runner.cpp:2487-2548`),
    so peers are not failed.
- `websocket.cpp` (TTS/ASR only): frame validation, size and queue caps, close
  handshake.
- `logging.cpp`: lines are escaped by SafeLine, and `/proc` is read only when the line
  is emitted.
- `trace.cpp`: one locked write per record and torn-record truncation. Opt-in.
- `reasoning.hpp` and `logit_bias.hpp`: plain types; the catalog cache is
  mutex-guarded.
