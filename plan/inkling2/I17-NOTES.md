# I17 notes: combined GPU pass for I13-I16, and the 1M x 4 production update

Brief: [I17-BRIEF.md](I17-BRIEF.md). Branch `ai-tools/port-u4f`, HEAD `83ece68d`. Nothing committed.
Evidence: `build/b1/pass-20261129i17/` (`window*.sh`, `window*.log`, `out/`, `num/`, `func/`, `srv/`).

## Part 0: Inkling honours `--kv-pool-bytes` (I15 steps 1-3)

- How `capacity_pages` is set: `CreateInkling2TextRunner` (`runner.cpp`) calls
  `StatePages::SetCapacityPages(CapacityPages(sessions, pages_per_block, context, kKvMarginRows,
  block_rows))`: every session at its full context, in 2 MiB pages. With k6v6 + DSpark a row block is
  1,280 positions in 12 pages (8 record pages, the drafter's 2 FP16 regions at 2 pages). Production's
  19,680 = 4 x 410 blocks x 12 at 524,288 (41.3 GB of ledger). At 1M one session is 9,840 pages
  (20.6 GB); 4 x 1M would be 39,360 pages (82.5 GB). The ledger is admission accounting; the host floor
  (MemTotal/16, 8 GiB) still bounds physical pages beneath it (`AvailableLocked` = min of both).
- Change: `--kv-pool-bytes N` caps the ledger at N / 2 MiB pages (at most sessions x full context; a
  larger N is clamped). It must hold one full-context session (`PoolCapacityPages`, `state_budget.cpp`),
  else the load fails with `--kv-pool-bytes N holds P state pages ...; one full-context session needs S`.
  The `LoadInkling2` refusal is gone; a non-demand-mapped device refuses the option. Startup logs
  `event=inkling2_state_memory ... capacity_pages= capacity_bytes= full_context_pages= kv_pool_bytes=`.
- Behaviour at the bound (existing scheduler logic, `progressive_row_admission`): the first request is
  the guarantor and reserves its full context; others reserve prompt + decode window; a request that
  does not fit waits at the head of the queue (`AdmissionReady` false), a decoder that cannot grow
  parks (`event=kv_wait`/`kv_resume`). Only with nothing busy and the host floor short does
  `ReserveRows` throw: HTTP 400 with the state-memory message, no crash.
- 50e9 B = 23,841 pages: one guaranteed 1M request (9,840) plus 14,001 pages (~29.4 GB) for the others.
- Files: `src/models/inkling2/{state_budget.*,runner.*}`, `src/cli/serve/{inference_backend.cpp,serve.cpp}`
  (help), `src/models/inkling2/tests/cache/state_memory_test.cpp`, `docs/{KV-CACHE,SERVER}.md`,
  `tools/serving/inkling2/gufo-server.py` (`CONTEXT = 1048576`, `KV_POOL_BYTES = 50 * 10**9`, passes
  `--kv-pool-bytes`; `RUNTIME`/`GUFO_SHA256` change at install).
- CPU: b1 build (`gufo` + Inkling tools/tests); ctest `-L cpu -R inkling2` 11/11; state memory test OK;
  `checkfmt.sh` clean on the changed files. `gufo` sha256 `cb296b48...` (`rt-cand/gufo`).
- Review (Claude reviewer subagent): no P0-P2. P3 fixed: supervisor comment numbers (it found ppb = 12,
  not my ~24 GB/session estimate), docs wording (clamp, check after the weights load), two more test
  cases. Re-review: fixes correct, two nits fixed. P3 accepted as open items:
  - a too-small pool is refused after the weights load, not before;
  - a transient state-memory refusal reaches the client as 400 `context_length_exceeded` (shared
    Qwen/Inkling mapping in `openai_chat.cpp`/`http_server.cpp`);
  - the guarantor's reservation is not topped up after copy-on-write pages consume it, so within the
    last block of a 1M context it could need unreserved pages (predates this change).

## Scope cut (user via coordinator, "4시간으로가자")

About 4 h of GPU time in total, two windows: quality set only q8_0 + arm a, q8_0 + arm d, stored + arm
d, seed 1 (loop gate and `pi_agent.py` for those three); arm c dropped; arm b speed only; server A/B
one pass stored -> q8_0 -> stored. Cuts of mine to fit: I16 engine bench without the batch/spec runs
and the second stored repetition; q8 `-vst` dumps for capital and code only; I13 timing loops 6 turns;
the Inkling functional control (`ink-base`) runs last in window 1.

## Windows

- Window 1 (`window1.sh`, correctness): kernel tests, I14 microbench, oracle dumps (stored = I12 bytes,
  q4, q8), S/C tools, I13 suites on the production config (4 x 1M + 50 GB pool; also I15's cache
  suites), Flash-Next, 27B, then the Inkling control on `runtime-20261129a`.
- Window 2 (`window2.sh`, starts after `r1.rc`): I15 (the supervisor's command, ~900k request, the
  wait at a 24e9 pool with 200k + 250k, the refusal at 10e9), I13 timing pair, I16 server A/B + quality,
  engine speed.

## Window 1 (22:05-22:25, production restored 22:25:42, run ea3712f6d04d)

All correctness tools pass (KNOWHOW "2026-11-29 Inkling I13–I17"): I14 bytes 34/34 IDENTICAL, stored
dumps = I12 byte for byte (8 dumps), UD-Q4 = I12, Q8_0 S/C ALL PASS, cache tool ALL PASS on 5 configs.
The functional part was short: `run.py` refused `--suite cache-persist`/`image-cancel` (they are cases
of the `cache` suite, I13's check list named them as suites), so `ink-cand`/`ink-base` exited at once;
they moved to window 2 with the `cache` suite covering both cases.

## I14 decision

Per-live-count `k_gu128` kept (faster than I12 on every routing: uniform -3.0 %, skewed -3.8 %, small
-13.5 %). TGN 6 rejected (never > 2 % faster; slower on balanced, skewed, small). Removed TGN 6,
`k_items192`, `kMoeTgn`, `MoeItems` from `fast.hip` and the bench (implementer and a separate reviewer
subagent; review: no P0-P2, P2 dash in the KNOWHOW heading fixed). Device-code check (CPU, outside any
window; `build/b1/i17asm/`, the CMake compile flags, `--offload-device-only -S`): first try differed in
operand order/scheduling in 6 kernels because `wr = (tid >> 1) & 127` had become `tid >> 1`; with the
mask restored all 178 kernels are instruction-identical to HEAD (labels normalised), only `k_items192`
is gone. So a build from this source carries the measured kernels.

## Flash-Next / 27B functional (window 1)

FN and 27B fail tool-choice-cache, cache-edits, long-context, cache-growth (all at
`cache_growth.py check_unchanged_retry`). long-context and cache-growth passed in I12. Diagnosis: with
I13 the first request writes its prompt end instead of refusing it (`min_step`), so the window the
check reads holds no refusal; the unchanged retry arrives before that prompt end publishes and restores
the older boundary (FN long-context: 23 tokens prefilled, the same as I12; cache-growth 450 against
I12's 714). Server behaviour correct (the scheduler's publication wait releases when the remaining gain
is small; prefilling 23 tokens costs 140 ms). Harness fix in `tests/functional/cache_growth.py`
(`prompt_end_pending`): also accept a prompt-end checkpoint of exactly the prompt that publishes after
the retry's acquire, with the retry's own `capture_refused reason=covered|min_step` in between, and the
existing suffix bound. Review (Claude reviewer, three rounds): v1 (accept `reason=covered` in the
window) was P1 ineffective (the retry logs it after the window) -> reverted; v2 P2 (the retry's own copy
would pass) -> the own-refusal requirement; v3 correct. `test_runner` 86 OK. tool-choice-cache (86 / 70
tokens prefilled) can still exceed the 16-token bound: pre-existing (I12 failed it too).

## Window 2 (from 22:57; production waited for 300 s idle, the user's agent was active 22:26-22:52)

I13 suites, candidate (4 x 1M + 50 GB pool) against `runtime-20261129a` (same flags, no pool):

| Suite | Inkling cand | Inkling base | Flash-Next | 27B |
| --- | --- | --- | --- | --- |
| system-injection | **pass** | fail | - | - |
| tool-choice-cache | fail | fail | fail (86 tokens > 16) | fail (70 > 16) |
| cache-edits | fail (no_compatible_boundary) | fail | fail (same, pre-existing) | fail (same) |
| cache-depth | fail | fail | - | - |
| cache-persist, image-cancel (178/32 vs 177/33), thinking-tool-cancel, image-thinking-cancel | fail | fail | pass (cancel cases) | pass |
| long-context | timeout (the suite scales its prompt to the context: 393k tokens at 1M, past its 120 s request timeout; harness artefact) | - | pass (after the evidence fix) | pass (after the fix) |
| cache-growth | fail (asserts no reasoning; Inkling always thinks, class (a)) | - | fail in `fnx-cand2` on the evidence-order flake, fixed after (reviewed); 450 tokens prefilled, I12 714 | pass (after the fix) |
| tool-native-schemas | fail (drop-reasoning follow-up, as I12) | - | - | - |
| disk-spacing(-disk), text/legacy cancel | pass | pass | pass | pass |

So I13 adds one Inkling pass (system-injection) and changes nothing else against the control; the
expected passes tool-choice-cache, cache-depth and image-cancel on Inkling did not happen (the retry or
follow-up still lands before the prompt end publishes, or misses the 16-token suffix bound by 16-17
tokens). cache-edits and Inkling cache-persist fail as expected.

Window 2 then ran I15 (all pass, KNOWHOW), the I13 timing pair, the I16 server A/B + quality (cut
scope) and the engine bench; production restored 00:58:35 (run cf3752bf563c). Window 3 (01:05-01:23,
user request relayed 2026-11-30 "새판써야지"): Flash-Next matched check A B A B, every request within
1 % (KNOWHOW). Total GPU time ~3 h 10 min (W1 20 min, W2 2 h 01 min, W3 18 min).

## Part 2 as changed by the user (2026-11-30)

- First instruction (production back to Flash-Next, old runtime): my switch script was refused by the
  auto-mode permission check and never ran (deleted).
- Second instruction ("새판써야지": Flash-Next on the new binary): window 3 passed, then
  `install-fnx.sh`: new `~/.local/share/gufo/runtime-20261130a/` (gufo d9ed631e..., the final build
  after the TGN 6 removal, + the abliteration profiles of runtime-20261127a); only `RUNTIME` and
  `GUFO_SHA256` changed in `~/.local/share/gufo/gufo-server.py` and `tools/serving/flash_next/gufo-server.py`;
  backup `~/projects/_backup/gufo-server-20261130-flash-next-new-runtime/` (+ README entry, rollback);
  `llmi stop`, `llm start`: ready, run a770d5dc6300, container mounts runtime-20261130a; startup log
  kv pool 30 GB, MTP, typical acceptance 1, 4 sessions, 1M; smoke passes; only the Flash-Next container
  runs. `~/.local/share/gufo/README.txt` updated (backup in the same folder).
- Inkling: installed supervisor unchanged. Prepared, not installed: `tools/serving/inkling2/gufo-server.py`
  (RUNTIME runtime-20261130a, sha d9ed631e..., CONTEXT 1048576, KV_POOL_BYTES 50e9). To switch later:
  copy it to `~/.local/share/gufo/gufo-server-inkling.py` (back up first), `llm stop && llmi start`.
  `install.sh` in this folder (the original Inkling install) was not run.
- Final build CPU checks: ctest `-L cpu -R inkling2` 11/11, `test_runner` 86 OK.
