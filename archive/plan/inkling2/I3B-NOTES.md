# I3b running notes: Inkling native tool calls and structured output (D1)

Brief: [I3B-BRIEF.md](I3B-BRIEF.md). Design: [I2-DESIGN.md](I2-DESIGN.md) D1.
Update as work lands so another agent can resume. Nothing is committed; the
diff is in the working tree.

## Upstream reference

- Grammar: upstream `src/core/json_constraint.{hpp,cpp}` at `upstream/main`
  (`71440da3`): #1013 (`ToolSyntax`/`ValueSyntax`, provider `WithReasoning`
  markers, reasoning lexeme close), #1302 (bounded gap before a required
  provider call), #1303 (block/separator/repeat/keyword syntax), #1343
  (required alternatives in tagged schemas), #1388 (bounded value-kind checks
  and conjunctions, grammar `Describe`).
- Inkling dialect: upstream `src/models/inkling2/stream_dialect.hpp` and
  `runner.cpp` (`ToolGrammarSyntax`, `ReasoningGrammarMarkers`, `HeldText`,
  #1451).
- HTTP parsing: upstream moved it to Rust (#1381) before Inkling landed
  (#1340); the C++ reference is `openai_chat.cpp` at `5c02fcb6^`
  (`ToolMarkup`, `ParseScannedCalls`), whose tests use an invented "ledger"
  dialect (`TestProviderToolDialect`).

## Done (2026-11-29)

1. Grammar (`src/core/json_constraint.{hpp,cpp}`, `json_schema_lexeme.*`):
   - `ToolFormat::kInkling2` (appended; enum values of the others unchanged),
     `ValueSyntax{whitespace, sorted_keys}`, `ToolSyntax{open, name_prefix,
     name_suffix, close, name_delimiters, values, reasoning_header}`,
     `Syntax(kInkling2)` = upstream `MakeStreamToolDialect()`'s syntax.
   - Compiler: `values_` (no whitespace -> `ws_` empty; sorted members in
     `Object` and `ValueLiteral`), `bound_conjunctions_` (#1388
     `kMaxConjunctions`, only on the Inkling route).
   - `ValidateToolSchema` factored out of `ToolParameters` (upstream #1013
     shape); `SyntaxToolParameters`/`OpenSyntaxToolParameters` = upstream's
     untagged route. `ToolParameters/OpenToolParameters(kInkling2)` use it.
   - `WithTools(kInkling2)`: upstream `BuildTools` for an untagged, unblocked
     syntax (#1013 + #1302 SPACE_RULE before a required call; the Qwen
     SPACE_RULE code became the shared `space_rule` lambda, same rule order).
   - `WithReasoning(answer, close = "</think>", open = {})` (#1013); the
     reasoning lexeme takes `close` with KMP failure links.
   - `DescribeJsonConstraint` (`src/core/json_constraint_describe.hpp`, #1388).
2. Runner contract (`text_model_runner.{hpp,cpp}`):
   `ReasoningGrammarMarkers(request)` (default null: old path, `<think>` only
   for kReasoning); `HeldText(state, unadvanced)` + `Request::HeldText()`.
   Scheduler `PublishHeldText` at kStop/kLength in `CompleteSuccess` (#1451;
   failures go through `CompleteFailure` instead of a throw; no `piece_ends`
   in this fork).
3. HTTP (`openai_chat.cpp`): kInkling2 markers `{<|content_invoke_tool_json|>}`,
   closers `{<|end_message|>}`, reasoning header
   `<|content_invoke_tool_json|>{"name":"`, scanner
   `src/models/inkling2/stream_dialect.hpp` (upstream Scan, writes
   `dialect::Call`), `ParseInkling2Calls` through the shared
   `AcceptScannedCalls` (DeepSeek's post-scan loop, templated). Inkling text
   never takes the Qwen-call route in `ParseStructuredGeneration` (upstream
   `markup.qwen_calls`). `gufo_http` and `openai_chat_test` link
   `gufo_inkling2` (host-only) for `text/tool_dialect.cpp`.
4. Runner (`runner.cpp`, only these functions): `BuildConstraintVocabulary`
   (token bytes + IsStop, as upstream), `ToolFormat() == kInkling2`,
   `ReasoningGrammarMarkers` = {`<|content_thinking|>`,
   `<|end_message|><|message_model|><|content_text|>`}, `HeldText` (logic in
   `framing.hpp HeldText`). The "model does not support structured output"
   refusal no longer applies (it is the null-vocabulary path).
5. Docs: `docs/SERVER.md` tool-call section.

## Tests

- `json_constraint_test`: `TestGrammarDigests` (fixture
  `tests/fixtures/json_constraint_grammars.json`: upstream's 750 schemas, 26
  grammars each = 19,500 digests: Compile x4, ToolParameters x2 strict x3
  formats, WithTools auto / required+parallel / with a response format and
  WithReasoning of auto and required per format, WithReasoning of an open
  response format). Digests were written by the pre-change code (only
  Describe added) and pass unchanged after every change. A deliberate
  perturbation (SPACE_RULE 20 -> 19) fails 3,750 digests.
  `TestInklingToolSyntax` (upstream TestProviderToolSyntax with Inkling's
  syntax, reasoning markers, token masks).
- `openai_chat_test`: `TestInkling2ToolDialect` (upstream
  TestProviderToolDialect: 14 cases x 3 APIs x stream/bytewise/unconstrained,
  truncated partial call, unmet required, other formats see no call).
- `text_model_runner_test`: `TestInkling2ConstrainedRequests`.
- `text_generation_scheduler_test`: `TestHeldTextEndsTheReply` (#1451).
- `inkling2_framing_test`: `HeldHeaderEndsTheReply`.

Commands (all pass, 2026-11-29):

```sh
build/b1/build.sh gufo json_constraint_test openai_chat_test \
  text_model_runner_test text_generation_scheduler_test http_server_test \
  inkling2_framing_test inkling2_descriptor_test inkling2_text_test \
  inkling2_probe_test inkling2_policy_test
build/b1/build.sh --run sh -c 'cd /build/obj && ctest -R \
  "^(json_constraint_test|openai_chat_test|text_model_runner_test|text_generation_scheduler_test|http_server_test|inkling2\..*)$"'
build/b1/checkfmt.sh   # PASS 936 files
```

## Not ported (and why)

- #1343 (required alternatives) and #1388's `ValueTypes` memo: tagged
  (Qwen/DeepSeek) argument routes only; porting changes their grammars.
  Inkling's JSON-shaped route compiles `anyOf` through the JSON compiler.
- #1303 `keyword_root`, `repeat_*`, `call_separator`, `block_close` for
  untagged syntaxes, string delimiters/bare keys of #1013's ValueSyntax:
  Inkling's syntax uses none of them.
- #1387 (bounded allOf schema checks in the Rust parser): HTTP-side check of
  recovered calls; ours keeps `SchemaAccepts`.
- #1210 `kContentAfterReasoning`, upstream `ReasoningDelimiters()`
  registration: this fork re-spells Inkling's thought as `<think>` in
  `Piece()` (I2 §4.2), so the HTTP side keeps `<think>`/`</think>`.

## Open

- I8 (GPU/model): see the report's list.
- `continue_final_message` is unsupported for Inkling (runner default), so
  the prefix-seeded grammar path never meets the opener alternative.

## Review 1 fixes (2026-11-29)

- P2: framing.hpp: an invoke token inside a thought (declared tools) closes
  the thought (`</think>` unless hidden) and streams the call
  (kThinking -> kToolBody, `thought_closed`). framing_test
  `CallInsideAThought`; openai_chat case "call inside it" (required).
- P3a: new host-only `gufo_inkling2_dialect` (text/json.cpp,
  text/tool_dialect.cpp; `include/` shims private); `gufo_http` and
  `openai_chat_test` link it; `gufo_inkling2` links it instead of compiling
  the two files.
- P3b (not done, conflict): response formats are compiled in
  `ParseResponseFormat` at HTTP parse time, before the model's format is
  known, and shared by every model. A bounded recompile in
  `ConstrainChatRequest` for kInkling2 would run after the unbounded one and
  protect nothing. Options: (1) apply `kMaxConjunctions` to every compile
  (digests unchanged: it only turns pathological >2M-conjunction schemas into
  an error, for all models); (2) keep the schema in the request and compile
  response formats per model in `ConstrainChatRequest` (shared request-path
  change); (3) leave Inkling's response formats unbounded as today.
  Recommendation: (1), as upstream does, if Qwen/DeepSeek may gain that error.

## Decisions

- New behaviour only behind `kInkling2`; `ReasoningGrammarMarkers` null for
  every other runner, so `ConstrainChatRequest` takes the old path.
