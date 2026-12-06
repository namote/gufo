# I17 brief: the combined GPU pass for I13–I16, and the 1M × 4 production update

Branch `ai-tools/port-u4f`, HEAD 83ece68d:
- ea714095 is I14;
- 8b7450a1 is I13;
- 83ece68d is I16.

Read these first:
- `plan/inkling2/I13-NOTES.md`, `I14-NOTES.md`, `I16-NOTES.md`: each one's GPU check list; I16's scripts are in `build/b1/pass-20261129i16/`
- `plan/inkling2/I15-CONTEXT-1M.md`
- `plan/inkling2/I12-BRIEF.md`, `I12-NOTES.md`: the window pattern, the supervisor and the production install
- `docs/GFX1151-KNOWHOW.md`: the preflight and timing rules
- `AGENTS.md`

## Part 0. CPU work before any window: I15's pool bound

- Do steps 1–3 of `I15-CONTEXT-1M.md`:
  - find how `capacity_pages` is set;
  - bound Inkling's demand-mapped page pool at **50 GB**. Prefer letting Inkling honour the existing `--kv-pool-bytes`, so there is one canonical option;
  - prepare the supervisor change: `CONTEXT = 1048576` and the pool bound.
- When the pool is full, a request must wait or be refused with a clear message. It must never crash or run the host out of memory.
- Unit test, then a separate Claude reviewer review, fixes, and a re-review.
- Then build everything for all windows. Build through `flock /home/m2on/projects/gufo/build/b1/.build.lock build/b1/build.sh ...`. Nothing may be built during a window.

## Part 1. GPU windows (new `build/b1/pass-20261129i17/`)

Use the I12 pattern:
- wait for production to be ready and idle for 300 s;
- stop production **with `llmi stop`**. Production now runs Inkling: `llm`/`llm27` also stop it cleanly, but use `llmi`;
- an EXIT trap restores production with `llmi start` and waits for ready;
- the preflight;
- at most about 4 h per window, with production restored between windows.

Correctness first, then speed.

1. **I14:**
   - Run the microbench. All "vs I12 bytes" lines must say IDENTICAL.
   - Decide the TGN per the I14 notes: TGN 6 only if it wins by more than 2 %. If TGN 6 wins, rebuild **between** windows and rerun I14's checks 3–5 on that build. Otherwise remove TGN 6 and `k_items192` in a reviewed follow-up.
   - Check the oracle dumps against I12, `inkling2_cache_test`, and engine prefill against I12 (1,810 / 1,611 / 1,331).
2. **I13:**
   - Run the suites and log greps from I13's check list on Inkling (production config), Flash-Next and 27B, with `runtime-20261129a` as the control.
   - Record the expected passes and the expected failures (cache-edits, Inkling cache-persist).
   - Take the matched timing pair (capture time, first-to-second token, TTFT, disk bytes).
3. **I16:**
   - Run `window1.sh` and `window2.sh` from `build/b1/pass-20261129i16/` as written, or merged into your windows. That covers exactness on `q8_0`, the numerics against R-A, engine speed stored against `q8_0`, the server sampling arms a/b/c/d, and the quality set, loop gate and `pi_agent.py`.
   - If time is short, follow I16's cut order.
4. **I15:**
   - Run the supervisor's command with 4 × 1,048,576 and the 50 GB bound, and record MemAvailable at ready.
   - One request near 900k tokens: its TTFT and decode.
   - Two concurrent long requests whose sum exceeds the pool: the second waits or is refused clearly, nothing crashes, and memory stays above the 8 GiB warning.
   - Run the cache suites on this config.

Diagnose failures, fix them with a reviewer's review, and re-run only the affected checks. Record every number in KNOWHOW under "2026-11-29 Inkling I13–I17".

## Part 2. Production update (only after part 1 passes)

The user has approved:
- the new binary, with I13's and I14's improvements;
- 4 × 1,048,576 context with the 50 GB pool.

**Not approved yet: keep these as they are:**
- dense precision: `stored`;
- sampling: the official preset.

The user decides both from your A/B table.

1. Install a new `~/.local/share/gufo/runtime-<date>a/` (never modify an existing one).
2. Update `tools/serving/inkling2/gufo-server.py` (`RUNTIME`, `GUFO_SHA256`, `CONTEXT`, the pool bound, comments), and install it as `gufo-server-inkling.py`.
3. Back up the old supervisor in `~/projects/_backup/` with a README entry and rollback steps.
4. `llmi stop && llmi start`, wait for ready, then:
   - check the startup log: context 1048576, sessions 4, the pool bound, k6v6, DSpark, `typical_acceptance=1`;
   - run the smoke test (a tool call, an image, a cached second turn).
5. If anything fails, roll back to the previous supervisor and runtime, and report.

## Rules

- Never run `~/projects/_ai.tools` code. `ai-tools/*` docker images are fine.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`. Wait on a PID or an rc file.
- Do not touch:
  - `tools/exl3_quant/hc/`;
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`.
- Never leave production down.
- Do not commit. Keep notes in `plan/inkling2/I17-NOTES.md`.

## Report (English, concise)

- Correctness pass/fail per item, with key numbers.
- The speed tables:
  - I14 against I12;
  - I13's timing pair;
  - stored against `q8_0`;
  - per sampling arm: per-request decode tok/s and drafts accepted per round, at C1/C4, short and 36k;
  - the quality results per arm and precision.
- I15's memory and wait behaviour.
- The production state: run id, ready, the log checks, the backup path.
- Recommendations for the user's decisions: dense precision, sampling, and I13's open items.
