# I3b brief: Inkling native tool calls and structured output (D1)

Read first:
- `plan/inkling2/PLAN.md`;
- `plan/inkling2/I2-DESIGN.md`: D1 under "Decision needed" has the full step plan;
- `plan/inkling2/I2-NOTES.md`;
- `AGENTS.md`.

Branch `ai-tools/port-u4f`, repo `/home/m2on/projects/gufo`. The I2/I3 port is committed (629594df).

## Goal

Make `tools`, `tool_choice` (auto / required / named / none) and `response_format` (json_object / json_schema) work for Inkling 2 Mini. They must behave exactly as upstream gufo's Inkling dialect does. Qwen and DeepSeek behaviour must not change at all.

## Steps (as planned in D1)

1. Add `ToolFormat::kInkling2` and its grammar in `src/core/json_constraint.{hpp,cpp}`.
   - Port the upstream pieces it needs: `ToolSyntax`/`ValueSyntax` from #1013 and #1303, plus the fixes #1343 and #1388.
   - Grammars need compact JSON with sorted keys and a `reasoning_header`.
   - Add these as new behaviour selected only by the new format, so the three existing formats produce byte-identical grammars.
   - Port upstream's `json_constraint_test` cases for Inkling.
   - Add a regression test that the existing formats' compiled grammars are unchanged. Compare against grammars from the pre-change code for a fixed set of schemas.
2. Reasoning grammar markers. Under a grammar, Inkling's thought opens with `<|content_thinking|>` and closes with `<|end_message|><|message_model|><|content_text|>`. Let the runner supply these markers to `WithReasoning`, as upstream's `ReasoningGrammarMarkers` does. Defaults stay `<think>`/`</think>`.
3. `src/cli/serve/openai_chat.cpp`: Inkling call markers (`<|content_invoke_tool_json|>`, closer `<|end_message|>`) and the dialect scanner (from upstream's `stream_dialect.hpp` Scan and our `src/models/inkling2/text/tool_dialect.cpp`).
   - Wire them into both the buffered and the streamed parser, behind `kInkling2` only.
   - Add the scheduler `HeldText` hook for a held header at a final stop if it is needed.
   - Port upstream's Inkling dialect and HTTP tests.
4. Runner: return Inkling's constraint vocabulary and `ToolFormat() == kInkling2`. Then remove the "model does not support structured output" refusal for Inkling.
5. Docs: note the tool-format support where other models' formats are documented.

## Rules

- No GPU runs, no model or server runs, no production changes.
- Build only with `build/b1/build.sh`. Run CPU tests via `build/b1/build.sh --run ...`. Use `build/b1/fmt.sh -i` and `build/b1/checkfmt.sh`.
- All existing CPU tests for json_constraint, openai_chat, http_server, scheduler and runner must still pass.
- Never run `~/projects/_ai.tools` code or `ai-tools/*` images. No `pgrep -f`/`pkill -f`.
- Do not touch `tools/exl3_quant/hc/`, `plan/exl3/HC-Q8-CALIBRATION.md`, or untracked `plan/research/*.md`.
- Paths of the other running agents:
  - I0/I1 owns `tools/inkling2/` and `plan/inkling2/{FORMAT,I0-*,I1-*}.md`. Don't touch them.
  - I4 (cache) owns `src/models/inkling2/cache_adapter*` and the cache-related parts of `runner.cpp`. In `runner.cpp` edit only the constraint-vocabulary, `ToolFormat` and reasoning-marker functions, and re-read before editing. Do not touch `docs/KV-CACHE.md`.
- If upstream's semantics conflict with our shared parser in a way that would change Qwen or DeepSeek, stop that part. Write the conflict down with options in `plan/inkling2/I3B-NOTES.md` and continue with the rest.
- Do not commit. Leave the diff in the working tree. Keep notes in `plan/inkling2/I3B-NOTES.md`.

## Report (English, concise)

What was ported (upstream commits and files), the files changed, the tests added and their results (exact commands), proof that the Qwen and DeepSeek grammars and parsers are unchanged, GPU or real-model checks to add to I8, and open issues.
