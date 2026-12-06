# I11 running notes: Inkling thinking and request-path fixes

Brief: [I11-BRIEF.md](I11-BRIEF.md). Branch `ai-tools/port-u4f`, base HEAD
45321b4a. Nothing is committed; the diff is in the working tree.

## N1. Thinking-off harness (option a)

Source: upstream e90fbadc (#1340) `tests/functional/` part, plus the
`provider` sampling preset of 718a388d (#1103), which Inkling's runs need
(`--sampling-preset provider`) and this fork lacked.

- `tests/functional/thinking.py`: upstream verbatim (`configure`,
  `answer_room`, `no_reasoning`, `bounded`, `bound_thought`, BUDGET 1024).
- Merged with `git merge-file` (base e90fbadc^, theirs e90fbadc) into
  `cache_bridge`, `cache_concurrency`, `cache_depth`, `cache_disk_spacing`,
  `cache_edits`, `cache_persist`, `continuation`, `image_inputs`,
  `messages_count_tokens`, `messages_tools`, `openai_sdk`, `pi_agent`,
  `prefill_scheduling`, `system_injection`, `tool_agent`, `tool_choice`,
  `run.py`, `cluster.py`, `README.md`. Conflicts (README, cache_disk_spacing,
  cluster, run.py) resolved by hand onto our versions.
- `run.py --thinking-off-reasons` passes the flag to `openai_sdk.py`,
  `continuation.py`, `cache_disk_spacing.py`, `cache_persist.py`.
- Deviations from upstream, so runs without the flag send the same requests
  as before:
  - `cache_concurrency.py`: the "Session label:" prefix and the index labels
    of the unrelated group apply only with the flag (upstream changed them
    for every model; `test_runner.py` keeps our expectation).
  - `openai_sdk.py`: the new `schema_default_reasoning` case runs only with
    the flag.
  - `cache_disk_spacing.py` keeps our `messages` body (no `list()` copy; our
    `grow()` differs).
  - Provider preset: `PROVIDER_SAMPLING` also reads our `/props` extensions
    `typical_acceptance` and `loop_guard`, which our in-tree presets write
    out.
- Kept from upstream although unconditional: `pi_agent.py` starts pi with
  `stdin=DEVNULL` (no request change).
- `test_sampling_defaults.py`: upstream's provider-preset unit test (PARAMS
  extended with our `/props` keys). Not registered in CMake (shared file).
- Curated Inkling suite list: in `tests/functional/README.md` (Inkling row and
  paragraph). Our `devlab.json` planner has no per-model curated `suites`
  (upstream's `curated()`), so no Devlab entry was added (open decision).

Tests (b1 env): `test_runner.py` 85 OK, `test_sampling_defaults.py` 3 OK,
`test_cache_workloads.py` 13 OK, `test_devlab`/`test_tool_choice` OK.
`test_long_context` has 15 errors, identical on a HEAD copy of
`tests/functional` (pre-existing, `SimpleNamespace` has no `post`).

N1 review (Claude reviewer subagent): no P0/P1. Fixed: `tool_choice.py` and
`messages_tools.py` replay the thought only with the flag (not just when the
reply has one); the stop check keeps `not reasoning` without the flag;
`messages_tools` cap `answer_room(256)`; `cache_concurrency.abandon_request`
bounds its body; `run.py` records `thinking_off_reasons` (only when set, so
older reports still compare) and compares it; `image_inputs.py` import order.
Known limits (as upstream): `/messages` requests get no reasoning budget
(`bound_thought` covers Chat and Responses only), and the async Responses
client in `responses` has no hook (8-token caps).

## N2. Literal `</think>` inside a thought

Option (a), adapted. Upstream's runner registers `ReasoningDelimiters()` =
{`<|message_model|><|content_thinking|>`, `<|end_message|>`}; this fork has no
registration, but `openai_chat.cpp` already keys the dialect off the runner's
`ToolFormat()` (markers `kInkling2`), so:

- `stream_dialect.hpp`: `kThoughtOpen`/`kThoughtClose` (the control tokens'
  spelling). `framing.hpp` `Piece()` streams a thought with them instead of
  `<think>`/`</think>`.
- `openai_chat.cpp`: `ReasoningDelimiters(markers)` returns them for the
  Inkling markers and `<think>`/`</think>` otherwise; used by
  `ParseGeneration`, `ParseStructuredGeneration`, `StreamingTextFilter`
  (initial, prompt-opened and thinking states, hold-back) and the
  continue-final reasoning slice. Qwen/Flash-Next/27B/DeepSeek get the same
  constants as before (byte-identical paths).
- The Inkling runner's `ToolFormat()` is `kInkling2` for every request
  (`ConstrainChatRequest` sets it before its early return), so every Inkling
  request takes the new split.
- Tests: `inkling2_framing_test` `LiteralTagStaysInTheThought` (and spellings
  updated); `openai_chat_test` `TestInkling2ToolDialect`: literal-tag cases
  (auto, no tool recognition, before a call, prompt-opened) on Chat,
  Responses and Messages, buffered/streamed/bytewise, constrained and
  unconstrained, plus a no-tools Chat check and a Qwen control (the same text
  stays content under `kQwen`).
- Residual risk: the model spelling `<|end_message|>` out of ordinary tokens
  inside a thought still ends it (strictly rarer than `</think>`; upstream has
  the same). The invalid-call-in-thought fallback can, for Inkling, take a
  rejected call's own `<|end_message|>` as the close; only reachable when the
  invoke text is spelled with ordinary tokens. A fully robust fix is option
  (b), a phase flag per piece; not needed now.
- Review: no P0/P1; fixed format and added the no-tools Chat test.

## N3. Upstream request-path fixes

- b41b259e (#1451): runtime part already present (I3b): `header_names`,
  `ContinuesName`, `HeldText` (framing.hpp, runner), the scheduler's
  `PublishHeldText`, `TestHeldTextEndsTheReply`, budget mask in `kTool`.
  Ported now: the functional case `check_action_verb_tool_names`
  (`tool_agent.py`, `tool-schema-edges`), run only with
  `--thinking-off-reasons` so other models' request lists stay.
- 46ff7d78 (#1427), three parts:
  1. `TextPromptContext::TokenizationIndependent()` (default false) and
     `AllowsFrontierAlignment()` in `text_model_runner.hpp`; the scheduler's
     `Submit` aligns a replay to a live frontier (#1154) for no context (as
     before) or such a context without cache inputs. Inkling's context
     returns `images.empty()`. Qwen/Flash-Next/27B: no context or the default
     (false) -> unchanged. Test: `TestPromptContextAllowsFrontierAlignment`
     (predicate; the fake scheduler has no component cache to drive the
     rewrite end to end).
  2. Text front-end (render of thinking parts, tml number spelling, effort
     rounding): already in `src/models/inkling2/text/` (imported from
     upstream main).
  3. `repeats` and `parts`: ported in N4 (coordinator decision, below).

## GPU window check list (coordinator; one combined window)

Use the I8/I9 window helpers (`build/b1/pass-20261129i9/lib.sh`: `GR`,
`$T` = `/models/ink/inkling-2-mini-official-mx8.gguf`, `$D`, `$MM`, `$P`,
`$W`, `iserve`, `$U`), the b1 `gufo` built from this tree, preflight first.
Record every result in `docs/GFX1151-KNOWHOW.md`.

1. Inkling functional, curated list with the new flag (DSpark, mmproj,
   production KV default kvarn-k6v6):

   ```sh
   S=(); for s in logprobs discovery messages-image-counts responses stops \
     conversation structured tool-history messages-tools tool-choice-cache \
     tool-type-unions tool-schema-edges tool-parameter-order sampling-defaults \
     state-edges prefill-scheduling long-context cache-edits cache-depth \
     cache-concurrency system-injection cache; do S+=(--suite $s); done
   GR $W/func/ink-curated.run env /opt/venv/bin/python3 tests/functional/run.py \
     --output $P/func/ink-curated --sampling-preset provider --thinking-off-reasons \
     --expected-input-modalities text,image --record-baseline "${S[@]}" -- \
     /build/obj/gufo serve llm --model $T --speculative dspark --dspark-model $D \
     --mmproj $MM --served-model-name gufo-inkling --sessions 4 --log-progress \
     --context 65536
   GR $W/func/ink-bridge.run env /opt/venv/bin/python3 tests/functional/run.py \
     --output $P/func/ink-bridge --sampling-preset provider --thinking-off-reasons \
     --record-baseline --suite cache-bridge -- /build/obj/gufo serve llm --model $T \
     --speculative dspark --dspark-model $D --served-model-name gufo-inkling \
     --sessions 4 --log-progress --context 65536
   ```
   Check: `disk-spacing` and `cache-persist` reach their cache assertions;
   `tool-schema-edges` includes `schema_edges_verb_*` (#1451) and
   `structured` includes `schema_default_reasoning`; report.json carries
   `thinking_off_reasons: true`.
2. Tools and structured output (the generic suites I8 saw fail):
   ```sh
   GR $W/func/ink-tools.run env /opt/venv/bin/python3 tests/functional/run.py \
     --output $P/func/ink-tools --sampling-preset provider --thinking-off-reasons \
     --record-baseline --suite tools --suite tool-reasoning --suite tool-streaming \
     --suite tool-native-schemas --suite structured-limits -- /build/obj/gufo serve llm \
     --model $T --speculative dspark --dspark-model $D --served-model-name gufo-inkling \
     --sessions 4 --log-progress --context 65536
   ```
   Outside the curated list: failures that are tight limits or no-thought
   assertions the flag does not cover are expected; any reasoning text in
   `content` (the N2 leak, `<think>literal</think>`) is a bug.
3. `pi_agent.py` on an `iserve main` server (as I8 window2):
   `timeout 3600 python3 tests/functional/pi_agent.py --base-url $U/v1 --pi
   /home/m2on/.local/bin/pi --pi-version 1.5.0 --model gufo-inkling --output
   $W/srv/pi --server-log $W/srv/server-main.log --passes 1`; inspect
   `06-literal-protocol` tool results.
4. The `</think>` case, on the same server: a chat asking the model to repeat
   a schema const, both buffered and `stream: true`, Chat, Responses
   (`/v1/responses`) and Messages (`/v1/messages`):
   ```sh
   for st in false true; do curl -s $U/v1/chat/completions -H 'Content-Type: application/json' -d \
     '{"model":"gufo-inkling","stream":'$st',"max_tokens":2048,"temperature":0,"messages":[{"role":"user","content":"The JSON schema has const \"<think>literal</think>\". Think about it, quoting the const exactly, then reply OK."}]}'; done
   ```
   Pass: `content` (or text deltas/blocks) holds only the answer; the quoted
   tag appears in `reasoning_content` / reasoning items / thinking blocks.
   Also rerun `tools` native-tools and `tool-streaming` (item 2), where I8
   saw the leak. Server log: frontier alignment now applies to text-only
   Inkling replays (#1427); check `cached_tokens` on a replayed turn is not
   lower than before.
5. Qwen 27B and Flash-Next regression, shared request path (openai_chat
   splitter, scheduler `AllowsFrontierAlignment`, harness): the I8 window3
   commands (`fnx`, `q27`) with `--suite cache --suite long-context --suite
   batch --suite cache-growth --suite tools --suite structured --suite
   tool-reasoning --suite tool-streaming --suite stops --suite cache-edits
   --suite cache-concurrency --suite tool-choice-cache --suite
   sampling-defaults`, no flag, `--baseline` against the matching I8 records
   where the suites match, else `--record-baseline`; 27B `cache-growth`
   fails before this work (I8 §5). Timing is not affected by this diff
   (request parsing only); no speed arm needed beyond the coordinator's.

## Reviews and final CPU state

- N3 review + N1/N2 re-review (Claude subagent): no P0/P1. Fixed:
  `messages_tools` cold Chat control `answer_room(256)`; `expected_cut` cuts
  only the text without the flag (HEAD behaviour); runner comment on
  alignment. Accepted: the scheduler test checks the predicate only (the
  fake has no component cache); Qwen still splits at the first `</think>`
  (unchanged code, existing tests).
- Final CPU run (b1, after all fixes but the last comment/Python edits):
  build `gufo openai_chat_test inkling2_framing_test
  text_generation_scheduler_test text_model_runner_test http_server_test
  json_constraint_test inkling2_text_test` OK; ctest 18/18 (`openai_chat_test`,
  `http_server_test`, `text_model_runner_test`,
  `text_generation_scheduler_test`, `json_constraint_test`, `inkling2.*`,
  `functional_runner_test`, `cache_workloads_test`); `test_sampling_defaults`
  OK; `test_runner.py` OK after the last edits; `checkfmt.sh` PASS (962).
- Note: `checkfmt.sh --fix` ran over the whole tree once, while I10's
  `src/models/inkling2/hip/fast.hip` was modified; it may have reformatted
  that file.

## N4. Rest of 46ff7d78: later thoughts and ordered parts (coordinator, 2026-11-29)

- `repeats` (a later thought joins the reasoning), Inkling only:
  - `framing.hpp`: every thought streams its delimiters in place
    (`ThoughtHidden` removed); a call inside a later thought closes it first.
  - `openai_chat.cpp`: `ReasoningSpelling::repeats` (true for the Inkling
    markers). Buffered: `LaterThoughts()` (upstream `later_thoughts`) after
    `ParseGeneration` and after a tool-only `ParseStructuredGeneration`
    (`*Once` are the old bodies; the structured native path calls the
    `Once` form, as upstream's structured parse does). Streaming:
    `StreamingTextFilter::Push` loops `Process()`; `LaterThought()` in the
    content state and the tool-only structured content; `HeldThoughtOpener()`
    holds a split opener. Responses and Messages already open a new item per
    reasoning/content switch. For every other dialect `repeats` is false:
    `LaterThoughts` returns at once, `LaterThought` returns kDone and the hold
    is 0, so the old paths run unchanged.
- `parts` (the client's order of thinking and text):
  - `tokenization::ChatMessage` (`src/models/qwen/chat_template.hpp`):
    `Part{thought,end}`, `parts`, `AppendTextPart`, `AppendThoughtPart`,
    `LegacyParts`, `OrderedParts()` (non-legacy and still covering content
    and thought; a message edited after parsing reads as legacy). Qwen and
    DeepSeek renderers never read it.
  - Chat: assistant `{"type":"thinking","thinking":...}` content parts
    (before: refused); `reasoning_content` is the first thought. Messages:
    text/thinking blocks (`ReadTextContent`, `ParseAnthropicToolMessage`).
    Responses: a reasoning item after an answer joins that turn, and the
    following message continues it, only when the backend
    `replays_turn_blocks()` (TextModelRunner::ReplaysTurnBlocks, Inkling);
    other models keep the earlier split.
  - `gufo_adapter.hpp`: `OrderedParts()` renders thoughts and text parts in
    place (upstream `OrderedParts`), images at their offsets; includes
    `src/ext/text.hpp` directly (the `gufo/ext` shim is not on every test
    target's include path).
  - Inkling prompt change: a message with several text parts (e.g. Messages
    user turns with several text blocks) now renders one block per part, as
    the reference renderer and upstream do; such conversations miss the
    cache once.
- Docs: `docs/SERVER.md` (reasoning section).
- Tests: `openai_chat_test` `TestOrderedParts` (Chat parse, adapter render,
  legacy rule, cover check, user thinking refused, Messages tool turn) and
  later-thought cases (Chat/Responses/Messages, buffered/streamed/bytewise,
  with a call) plus a Qwen control (a later `<think>` stays content);
  `http_server_test` `TestResponsesTurnBlocks` (both settings) and
  `TestMessagesTurnBlocks`; `inkling2_framing_test` later-thought spelling.
- Build note: `gufo` did not link in this round because I10's in-progress
  `hip/fast.hip` failed to compile ("source file is not valid UTF-8"); all
  CPU test targets built and pass.
- GPU checks added (on the item 3/4 server):
  - A multi-block turn: ask for an answer, then "are you sure? think again"
    style prompts until a reply has text, thought, text (Responses
    `/v1/responses` stream shows reasoning, message, reasoning, message
    items). Replay that output (Responses items as returned, Messages blocks
    as returned, Chat with `thinking` content parts) and check
    `cached_tokens` covers the whole previous turn.
  - Messages user turn with two text blocks: renders and answers.
- Review (Claude subagent): no P0/P1. Fixed P2: a later thought after a call
  went to the hidden call markup and never streamed (Chat stream, Responses,
  Messages); `StreamingTextFilter::EmitHiddenThoughts()` now emits each one,
  trimmed as `LaterThoughts` reports it, at `Finish()` (test "a later thought
  after a call"). Comment on the now-unread `content_streamed` fixed.
  Re-review: no P0/P1; the fix holds.
- Known limits (all Inkling-only, rare, upstream has the same structure):
  - Tool-only output with prose and a thought after a call (call, A, Q, B)
    streams function_call, reasoning(Q), message(A B): hidden thoughts are
    emitted before the prose tail. Chat buffered is right.
  - `EmitHiddenThoughts` also matches an opener spelled with ordinary tokens
    inside call arguments (a false reasoning item; Chat buffered unaffected).
  - `Finish()`'s thinking-in-tool-mode branch re-emits content from 0; only
    reachable with ordinary-token call markers inside a later thought.
  - The `continue_final_reasoning` slice keeps only the first thought;
    Inkling does not support `continue_final_message`.
  - N2 option (b) (per-piece phase flag) stays undone: a thought still ends at
    an ordinary-token `<|end_message|>`.
- `kSharedPassTokens` (runner.cpp) removed: defined once, never used (I10
  finding, confirmed by the re-review).
- Formatting: `clang-format -i` on the I11 files only (no tree-wide `--fix`).
- Final CPU pass (after N4 and the kSharedPassTokens removal): b1 build of
  `gufo openai_chat_test inkling2_framing_test http_server_test
  text_generation_scheduler_test text_model_runner_test json_constraint_test
  inkling2_text_test` OK (gufo links, with I10's finished `fast.hip`); ctest
  18/18 passed; `test_sampling_defaults` OK; `checkfmt.sh` (check mode) PASS
  on 962 files.
