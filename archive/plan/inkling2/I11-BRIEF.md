# I11 brief: Inkling thinking and request-path fixes

The user approved all open items ("오케이 전부 진행"), 2026-11-29.

Read these first:
- `plan/inkling2/I8-RESULTS.md` "Decision needed" N1 and N2
- `plan/inkling2/I2-DESIGN.md` §4.2 (how Piece() re-spells the thought), `I3B-NOTES.md`
- `docs/GFX1151-KNOWHOW.md`: the functional-suite note in the Inkling sections
- `AGENTS.md`, `src/models/qwen/AGENTS.md` (shared control-token constants), `tests/functional/README.md`

Branch `ai-tools/port-u4f`, HEAD 45321b4a.

## Items

### N1. Thinking-off harness (option a)

- Port upstream's `thinking_off_reasons` harness flag and Inkling's curated suite list:
  - `git show upstream/main:src/models/inkling2/functional/devlab.json`;
  - `tests/functional/README.md` near line 744 upstream;
  - `cache_disk_spacing.py`, `cache_persist.py` and the other suites that call `configure_thinking`;
  - `docs/internal/models/inkling-2-mini/README.md` near line 216 upstream.
- Inkling always thinks. With the flag set, the suites must bound the thought and still reach their cache-mechanics assertions.
- Qwen, Flash-Next and 27B runs without the flag must behave exactly as today.

### N2. A literal `</think>` inside a thought leaks the rest of the thought into `content`

- Cause (I8): Piece() re-spells Inkling's thought as `<think>`…`</think>`, and the HTTP splitter (`openai_chat.cpp` near line 2635) ends reasoning at the first `</think>`.
- Fix it the upstream way (#1210 `kContentAfterReasoning`): the splitter learns the real close from Inkling's control tokens and never relies on a re-spelled tag. Option (b), a piece flag from the runner, is acceptable if (a) does not fit our tree; say why.
- Qwen shares the splitter. Its behaviour must not change: same reasoning/content split on all existing tests.
- Add a unit test: a thought that quotes `"<think>literal</think>"` stays in reasoning, streaming and buffered, on Chat, Responses and Messages.

### N3. Upstream request-path fixes for Inkling

| Commit | Title |
| --- | --- |
| b41b259e (#1451) | keep a call a call when the model heads it with another verb |
| 46ff7d78 (#1427) | replay turns with the tokens and blocks the model sampled |

- Check by content whether they are already present, then port or adapt them.
- Both touch shared files (`src/cli/serve/text_generation_scheduler.cpp`, `text_model_runner.*`, `src/ext/text.hpp`, `src/core/generation_parse/`). Keep the other models' behaviour unchanged, and port the unit tests that come with them.

## File ownership

An I10 agent works in parallel on Inkling kernels and the engine. **Do not edit**:
- `src/models/inkling2/hip/`
- `src/models/inkling2/engine.*`
- `src/models/inkling2/dspark*`
- `src/models/inkling2/weights.*`
- `tools/bench/`

You own:
- `src/models/inkling2/runner.cpp`
- `src/models/inkling2/text/`
- `src/cli/serve/`
- `src/ext/`
- `src/core/generation_parse/`
- `tests/functional/`
- `tests/cli/`

## Workflow

- The other agent builds the same `build/b1` tree. Run every build and test through the lock so the two never overlap: `flock /home/m2on/projects/gufo/build/b1/.build.lock build/b1/build.sh ...`.
- Per item:
  - implement;
  - build with `build/b1/build.sh`, and run CPU tests through `build/b1/build.sh --run ...`, including the Qwen and shared serve tests the change touches, and the Rust tests if `generation_parse` changes;
  - check formatting with `build/b1/checkfmt.sh`;
  - a separate Claude reviewer subagent reviews the diff;
  - fix what it finds, then get a re-review.
- **No GPU jobs and no production changes.** The coordinator runs one combined GPU window afterwards.
- Write the window's check list into `I11-NOTES.md`, with exact commands:
  - the Inkling functional suites with the new flag;
  - tools and structured output;
  - `pi_agent.py`;
  - the `</think>` case;
  - Qwen 27B and Flash-Next regression suites for the shared request path.

## Rules

- Never run `~/projects/_ai.tools` code. `ai-tools/*` docker images are fine.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Do not touch:
  - `tools/exl3_quant/hc/`;
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`.
- Do not commit. Keep notes in `plan/inkling2/I11-NOTES.md`.

## Report (English, concise)

- Per item: what changed, the files, the tests and the review.
- The shared-path impact on Qwen, Flash-Next and 27B.
- The GPU check list.
- Open decisions.
