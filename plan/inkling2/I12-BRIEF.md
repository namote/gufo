# I12 brief: the combined GPU pass for I10/I11, then the production switch to Inkling

The user approved all open items ("오케이 전부 진행", 2026-11-29):
- switch production to Inkling;
- typical acceptance on;
- the I10 speed work and the I11 thinking fixes.

Production changes are **user-approved for this brief only**, as listed in part 2.

Read these first:
- `plan/inkling2/I10-NOTES.md`, `I11-NOTES.md`: the GPU check lists
- `plan/inkling2/I8-RESULTS.md`: §6 memory, D7b-1 typical acceptance, D-I5-1
- `plan/inkling2/I9-NOTES.md`: the window pattern
- `build/b1/pass-20261129i9/` (`lib.sh`, `window*.sh`, `safe-build.sh`, `bench-build.sh`)
- `tools/serving/qwen27b/gufo-server.py`: the model to copy for the supervisor
- `tools/serving/flash_next/README.md`, `install.py`
- `docs/GFX1151-KNOWHOW.md`: the preflight and timing rules

## Part 1. Combined GPU window (new `build/b1/pass-20261129i12/`)

- Build everything first. Build nothing during a window.
- Use the I9 pattern:
  - wait for production to be ready and idle for 300 s;
  - `llm stop`;
  - an EXIT trap that always restores production and waits for ready.
- Run the preflight.
- **Correctness first**, from both notes' check lists:
  - kernel tests, oracle numerics (short prompts against f32 and bf16 R-A), `inkling2_bf16_test`, `inkling2_spec_test`, `inkling2_cache_test`;
  - the Inkling functional suites with the new thinking-off flag, tools, structured output, `pi_agent.py` and the `</think>` case;
  - Flash-Next and 27B regression on the shared request path and any shared kernel.
- **Then speed:**
  - `inkling2_bench` prefill at 4k/32k/100k, decode at 64/32k, DSpark at 4k/32k, verify at R = 2/4/8;
  - the NVFP4 microbench old against new;
  - server TTFT at 8k/33k, and C1/C4/C8 per-request decode.
  - Compare against I9 (prefill 1,709 / 1,539 / 1,282; TTFT 33k 22.8 s; C1 46–56, C4 23–31, C8 15–21).
- Diagnose failures, fix them with a Claude reviewer's review, and re-run only the affected checks.
- Record every number in KNOWHOW under a new "2026-11-29 Inkling I10–I12" section.

## Part 2. Production switch (only after part 1 passes)

1. **Release binary.** Build the Nix release package (`nix build`) of the final tree. Stage only task-owned paths first, because flakes include tracked files. Then:
   - run `check-kernel-resources.py` on it and set the Inkling allowances (the I8 open item);
   - install it as a new `~/.local/share/gufo/runtime-20261129a/`.
   Do not modify any existing `runtime-*` directory.
2. **Supervisor.** Add `tools/serving/inkling2/gufo-server.py`, modelled on `tools/serving/qwen27b/gufo-server.py`:
   - the official MXFP8 GGUF and our DSpark drafter (Q8_0 at load), and the mmproj;
   - KV `kvarn-k6v6`, `--typical-acceptance on`, thinking on, the official Inkling sampling preset;
   - its own cache directory `cache-inkling`;
   - the same port 18740 and the same served model name `gufo-flash-next`, so clients do not change;
   - sessions and context chosen from the I8 memory measurements: aim for 4 sessions like 27B, if memory allows; say what you chose and why.
   - Add a hosted CPU test like the others, if one exists for qwen27b.
3. **Install.**
   - Copy the supervisor to `~/.local/share/gufo/gufo-server-inkling.py`, the way 27B's `gufo-server-27b.py` is installed.
   - Add a launcher `~/.local/bin/llmi`, like `llm27`.
   - Keep `llm` (Flash-Next) and `llm27` unchanged, so switching back is `llmi stop && llm start`.
4. **Backup.** Recreate `~/projects/_backup/` with a `README.md`. Back up anything you overwrite (`server-state.json`, `README.txt`), and write the rollback steps there.
5. **Switch.**
   - `llm stop`, then `llmi start`, and wait for ready.
   - Smoke test: a chat with a tool call, an image and a cached second turn.
   - Check the startup log for k6v6, DSpark, `typical_acceptance=1` and the sessions/context.
   - Leave Inkling running.
6. **Docs.** Update `~/.local/share/gufo/README.txt` (Korean, short): which model runs now, and how to switch (`llmi` / `llm` / `llm27`).

## Rules

- Never run `~/projects/_ai.tools` code. `ai-tools/*` docker images are fine, for example the image the supervisors pin.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`. Wait on a PID or an rc file.
- Do not touch:
  - `tools/exl3_quant/hc/`;
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`.
- Never leave production down. If part 1 fails in a way you cannot fix, stop before part 2, restore Flash-Next and report.
- If the Inkling server fails its smoke test, roll back to Flash-Next (`llm start`) and report.
- Do not commit. Keep notes in `plan/inkling2/I12-NOTES.md`.

## Report (English, concise)

- Correctness pass/fail, with the key numbers.
- The before/after speed table against I9.
- Fixes made, and their review.
- The production state: what runs, the run id and ready, sessions and context, the log checks, and the backup path.
- Open decisions.
