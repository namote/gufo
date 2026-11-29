# I8 results: the combined GPU pass for Inkling 2 Mini

Date: 2026-11-29 (06:30–). Branch `ai-tools/port-u4f`, HEAD `75ebc995`, plus
the I8 fixes below (not committed). Build `build/b1` (RelWithDebInfo, pinned
ROCm 10.1 closure). Evidence: `build/b1/pass-20261129ink/` (`window*.log`,
`out/`, `num/`, `func/`, `srv/`, `reg/`). All measurements are also in
`docs/GFX1151-KNOWHOW.md` ("2026-11-29 Inkling 2 Mini combined pass").

"Ours" = `~/projects/models/llm/inkling-2-mini-gufo/inkling-2-mini-official.gguf`.
"Q4" = unsloth `Inkling-2-Mini-UD-Q4_K_XL.gguf`. D = our BF16 DSpark drafter,
DU = unsloth `dspark-Inkling-2-Mini-Q8_0.gguf`.

## Windows and production restore

Each window was one background script (`window1.sh`–`window3.sh` over
`lib.sh`). It waited for 300 s of idle production, ran `llm stop`, and ran
the host preflight. Its EXIT trap ran `llm start` and waited for ready.

| Window | Production down | Content | Restore |
| --- | --- | --- | --- |
| w1 | 06:37:39–07:11:19 | kernels, numerics (short), spec tool, engine bench (drafter mode), FN session test | `"ready": true`, run `06fa3a20b477` |
| w2 | 07:20:13–09:33:05 | leftover kernels, full-length long numerics, cache tool (failed, test bug), engine bench, functional, server checks, typical/pin A/B, memory | `"ready": true`, run `f2c8d63ff007`, MemAvailable 18.8 GB after |
| w3 | 09:38:30–11:13:02 | cache tool rerun, Flash-Next and 27B functional, matched speed controls | `"ready": true`, run `d5ba810749fa` |
| w4 | 11:18:13–12:01:45 | Flash-Next C4 recheck (base / HEAD / 27577a63), 27B cache-growth control, answer-heavy typical A/B | `"ready": true`, run `17e1b1d766fe`, MemAvailable 18.8 GB after |

## Pass/fail by checklist section

### 0. Preflight: PASS

`host_preflight.sh` passed before every window: compaction 20, no GPU
containers, disk ≥ 674 GiB free, caches dropped and memory compacted. There
were no builds during the windows. The builds ran between windows: the
27577a63 control binary and the two fixed tests.

### 1. Numerics: PASS (short); long prose characterized, see "Decision needed"

| Dump (vs R-A) | mean KL | p99 KL | top-1 | generated top-1 |
| --- | --- | --- | --- | --- |
| ours, 4 short prompts, prefill | 0.0028–0.0047 | 0.025–0.038 | 95.5–98.2 % | 17/17 each |
| ours, 4 short, `--single` decode | same to 4 digits | | same | 17/17 |
| Q4, 4 short | 0.0026–0.0048 | 0.029–0.045 | 95.5–98.2 % | 17/17 |
| ours vs R-B, 4 short | 0.029–0.052 | | 93.2–98.1 % | 17/17 |
| (R-A vs R-B envelope, I0) | 0.033–0.067 | | 91–100 % | 16/16 |
| ours, long 1,476, prefill / decode | 0.137 / 0.146 | 2.26 / 2.60 | 87.9 / 88.1 % | – |
| Q4, long 1,476 | 0.162 / 0.151 | | 88.4 / 89.3 % | – |
| ours, long 9,176, prefill / decode | 0.109 / 0.110 | 2.01 / 2.25 | 87.8 / 87.5 % | – |
| Q4, long 9,176 | 0.113 / 0.111 | | 87.8 / 88.1 % | – |

- "greedy" (leading teacher-forced positions whose top-1 matches) is 5 for
  every dump, R-B included. Position 5 is inside the chat template. Every
  generated row's top-1 matches R-A.
- Long dumps: KL does not grow past the 1,536 window, 4,096 or 8,192 (per range
  0.05–0.22). The window, relative-bias cutoff and τ show no long-range
  error. The text is sensitive: our own prefill vs decode paths differ by KL
  0.04–0.09, and ours vs Q4 by 0.06–0.20, on the same prose.
- Engine tokenization against HF: for all 6 reference prompts the server's
  `/tokenize` of the user content is a contiguous run of the HF ids.
  `prompt_tokens` = HF + 1, because the server's prompt includes the assistant
  header token, which R-A counts as generated. `inkling2_text_test --model`:
  8,367 checks passed.

### 1b. Kernel unit tests: PASS after one test fix

- `inkling2_bf16_test` OK. `scratch_arena_gpu_test`: 0 of 300 remap rounds
  stale. `cache_backing_test` PASS (its long-term pin case skips without
  io_uring/memlock, as designed). `qwen38_flash_next_gdn_ops_test` stable.
  `qwen38_flash_next_session_test` passes (replay exact, 25 strategies with and
  without MTP).
- `inkling2_kvarn_ops_test`: failed in w1 on the pack check only; after the
  test fix (below) it passes for all three types. Attention error is ≤ 6.4e-6
  against the double reference.

### 2. Cache: mechanics PASS on the server; tool rerun in w3

- `inkling2_cache_test` failed in w2 for every config at its first REQUIRE,
  "no capture ran inside a guard callback", because the test expectation is
  out of date (fix below).
- After the fix (w3) it passes in all seven configs: ours fp16, ours fp16 +
  D, ours k4v2/k4v4/k6v6 + D, Q4 fp16 + DU, and Q4 k4v4 + DU. Everything
  matches bit for bit (max |dlogit| 0, noise 0):
  - capture/restore, 48-token continuation;
  - restore into a used slot, which now also checks the in-callback capture of
    overwritten rows;
  - layered prefill with yields;
  - 22 chunkings;
  - in-pass checkpoints: 6 boundaries for fp16, 2 for KVarN (D-I5-3).
- Pages (1b), ours fp16: rewind kept 128 pages and copied 16; mapped restore
  placed 144; 44 barriers (12.2 ms). k6v6 + D: 72/2/74, 21 barriers (6.0 ms).
  Copy-on-write was 0 in every config, so the tool never wrote over a
  borrowed page and COW stays covered only by the CPU state-memory test.
- Server, ours, fp16:
  - Disk restore of the next turn: 84 ms (985 tokens), 165 ms (8,187), 484 ms
    (33,316), 1,434 ms (101,107).
  - Cold prefill: 617 / 631 / 609 / 566 tok/s, so TTFT goes from 178.6 s to
    1.65 s at 101k.
  - Checkpoint = 182 MB fixed + 37.7 KB/token (fp16). Filesystem time 92 / 137 /
    330 / 796 ms.
  - k4v4 restores 268 / 264 / 600 ms at 8k / 33k / 101k.
- Rewind past the old 27.5k cap: a 64,505-token conversation with an edited
  answer resumed from the 64,504-token prompt checkpoint (disk, 685 ms).
- Idle write-back during another session's prefill: the 33k prefill ran at
  603 tok/s, against 607 alone. The capture waited 2.2 s on the shared engine
  stream (`stream_wait_ms`), which is harmless.
- Demand mapping (I6a checks 1 and 5):
  - 2 sessions × 1,048,576 cost −29.8 GB MemAvailable at ready, the same as
    2 × 262,144, not 32 GiB per session.
  - A 42k request maps 756 pages (1.8 GB) in fp16 or 276 pages (0.9 GB) in
    k4v4.
  - `event=usage state_cows=0 state_kept=0 state_swaps=0`.
- Image, cached second turn: 161 of 174 tokens restored from disk in 80 ms
  (186.7 MB). Both turns spent their budget thinking (256 and 128 tokens).
- Not run:
  - The I6a stale-translation stress (cache_test 1b with a decoding second
    session for 200 rounds): the tool has no loop option.
  - The I6a pressure check (20 GB allocator beside the server): not run with
    the user away, to avoid OOM risk.

### 3. Tools and structured output: PASS on our checks; generic suites see "Decision needed"

- Our checks (`srv/client.jsonl`, phase tools), all with no markup in content:
  - Required and auto, effort high and none: 4 parallel calls, each after a
    thought (reasoning 273–384 chars), finish `tool_calls`, arguments correct.
  - A call cut at 6, 12 or 20 tokens: finish `length`, no markup, no partial
    call.
  - json_schema with a thought: valid JSON.
- `pi_agent.py` replay: 8/8 pass, including `06-literal-protocol`.
- `event=structured_output_prepared` 24.1 ms (200,058 tokens).
- Generic `run.py` suites (tools, structured, tool-reasoning, tool-streaming,
  batch, long-context, cache-growth, image-inputs, the cache cases): almost
  all fail. The model reasons although the test turns thinking off, and the
  tests then hit their 16–128-token limits or assert no reasoning. The
  thinking cancel cases pass. Details and one real bug: "Decision needed" N1
  and N2.

### 4. Speculative decoding and speed: PASS (exactness); numbers recorded

- `inkling2_spec_test`: ALL PASS for ours (no drafter, D, DU) and Q4 + DU.
  Verify rows, batched rows and DecodeBatch equal lone decodes byte for byte,
  and DSpark output equals plain greedy.
- Typical acceptance on: the same seeded request alone and as one lane of a
  batch of four gives identical output. This holds for GPU-sampled rows and
  host (logprobs) rows, with typical on and off. These outputs were all
  thought, where typical never relaxes, so this does not exercise a relaxed
  keep.
- Loop gate, typical on, seeds 1–4: no repeated lines and no `loop_detected`.
  Seeds 1 and 2 ran to 6,000 tokens of thought, seed 3 stopped at 4,229.
- Engine bench, ours and Q4:

  | | ours | Q4 |
  | --- | --- | --- |
  | Prefill tok/s at 4k / 32k / 100k | 649 / 610 / 564 | 2007 at 32k, 1615 at 100k |
  | Decode tok/s at 64 / 32k / 100k | 34.4 / 29.0 / 22.4 | 43.1 / 39.0 / 28.0 |
  | DSpark greedy tok/s at 64 / 4k / 16k / 32k | 39.2 / 48.5 / 50.1 / 56.5 (D); AR 34.1 / 32.8 / 31.0 / 28.9 | 54.6 / 59.6 / 60.7 / 72.4 (DU) |
  | Verify step R = 2 / 4 / 8 at 4k (decode 30.3 ms) | 36.1 / 48.0 / 67.4 ms | – |

- Server C1 (512 tokens, per request): greedy 38–50 tok/s, sampled 37–56;
  C4: 19–29 per request. TTFT for short prompts: 0.11–0.19 s.
- `check-kernel-resources --report inkling2` (b1 binary): 234 of 5,462
  kernels use scratch. The only Inkling ones are the known
  `attn_prefill_db<8,32>` (20 B, 12 spills) and `conv_state_k` (16 B). The
  allowance has to be decided on the Nix release binary, which this pass did
  not build.
- Pins: +51.2 MB pinned over 27577a63, `fallback_bytes=0`. Decode is within
  noise (greedy C1 identical).

### 5. Regression of Flash-Next and 27B: PASS (no regression)

- Flash-Next functional on the candidate (production model flags, k4v4, MTP,
  typical on, 64k): `cache` (all cases with and without disk),
  `long-context`, `batch`, `cache-growth`, `tools` and `structured` all pass.
  The session test passes too (§1b).
- 27B functional on the candidate: everything passes except `cache-growth`.
  It fails at `check_messages_growth` line 240: the retry's reasoning text
  differs. The production binary `runtime-20261127a` fails identically on the
  same suite (w4), and so does a second candidate run. The failure was there
  before this work, so it is not a regression.
- Matched speed control against `runtime-20261127a`, production config, the
  same image, per request (`analyze_reg.py`):
  - Flash-Next C1 greedy: identical (39.4 / 62.0–62.5 / 35.9–36.0 tok/s on
    both binaries, across 4 runs each).
  - Flash-Next C1 sampled: within noise.
  - 100k long prompt: prefill 1,128–1,130 tok/s on both binaries, TTFT 108.5–108.7 s.
  - Flash-Next C4 greedy: w3 showed the candidate about 5 % lower in both
    runs (e.g. 19.1 vs 20.1–20.4). The w4 recheck alternated base, candidate
    and 27577a63 and found them equal (base 22.8 / 20.3–20.4 / 19.8–19.9 /
    19.3–19.5; candidate 22.8–23.1 / 20.2 / 19.7–19.9 / 19.4–19.5). Not
    reproduced; recorded as noise.
  - 27B C1 and C4 decode: identical (12.0–12.1 and 10.9–11.0 tok/s). C4 TTFT
    was 0–10 % higher on the candidate's second run only (390 vs 348 ms).
    Inconclusive, within run-to-run spread.

### 6. Memory coexistence: measured, NO

- Inkling server, DSpark: 1 × 32k costs −29.0 GB at ready (−30.4 GB after a
  31k request). 2 × 1M costs −29.8 GB at ready (−31.7 GB after a 42k
  request). 4 × 131k costs −32.4 GB.
- Production Flash-Next leaves 18.5–18.8 GB MemAvailable (GTT 104.3 GB).
- Inkling therefore cannot run beside production Flash-Next. It would need
  about 11 GB more than what is free, plus the Inkling host floor (8.15 GB,
  `state_floor_bytes`). Recommendation: switch between the two, as with 27B.
  Coexisting would need Flash-Next's `--kv-pool-bytes` reduced by about 20 GB,
  which is a user decision.

## Decisions taken (with reasons)

- **D-I5-1, default KV type: kvarn-k6v6 recommended. The default is not
  changed here; production config needs user confirmation.**
  - On the 9,176-token dump, k6v6 adds +0.000 KL on the decode path and
    +0.004 on prefill.
  - k4v4 adds +0.022 / +0.007 and −1.3 pt top-1; k4v2 adds +0.076 / +0.042
    and −4.5 pt.
  - Speed is the same: oracle decode 32.7 tok/s for all four types, and
    server prefill within 1 %.
  - k6v6 stores 13,108 B/token against fp16's ~37.7 KB/token in checkpoints,
    so restores and pages shrink about 2–3×.
  - k4v4 is the choice if memory matters more (9,363 B/token; 0.9 vs 1.8 GB at
    42k).
  - The change is one row: the Inkling default in `src/cli/kv_cache_type.cpp`
    (plus docs). It also changes checkpoint identity, so existing disk caches
    miss once.
- **Checkpoint spacing: keep 2,048.**
  - A checkpoint write is asynchronous and costs 92–330 ms of filesystem time
    (fixed 182 MB plus rows).
  - Re-prefilling a 2,048-token step at ~610 tok/s costs 3.4 s on the
    critical path of a resumed request; 4,096 doubles that to 6.7 s.
  - Disk is not the constraint: 20 GB holds about 100 fixed parts.
- **D7a-1, drafter precision: keep BF16 for now; a Q8_0-at-load conversion is
  worth +4 %.**
  - On ours, the unsloth Q8_0 drafter gave the same acceptance (40/69 at 4k,
    33/90 at 64) and 50.6 vs 48.5 tok/s (propose 4.5 vs 6.7 ms).
  - Converting at load would gain about 4 % decode at no acceptance cost on
    these prompts. Implementing it is a new work item.
- **D7a-2, proposal head:** not measured. The 65,536-row subset stays, since
  acceptance already matches the Q8_0 drafter.
- **D7a-3, BF16 WMMA prefill: do it next.** Ours prefills at 610 tok/s against
  Q4's 2,007 at 32k (3.3×). The BF16 matrices of layers 20–23 and the head
  dominate prefill. Prefill is the top priority.
- **D7b-1, typical acceptance: recommend on for production, as on
  Flash-Next. The code default stays off; production config is a user
  decision.**
  - On a thought-heavy workload (w2, effort default) there was no gain, as
    designed, since Inkling never relaxes in a thought.
  - Answer-heavy (w4, `reasoning_effort: none`, 3 off/on alternations, the
    same server): sampled C1 went from 37.9 / 38.3 / 37.4 to 40.5 / 40.9 /
    41.2 tok/s (+7–10 %) and from 47.1 / 48.2 / 47.6 to 53.4 / 50.6 / 60.5
    (+5–27 %). The third prompt was ±3 %.
  - C4 sampled: equal or up to +14 %. Greedy: unchanged by construction
    (38.3–39.0, 51.2–52.2, 38.9–39.3).
  - Guards: no repeated lines with typical on (seeds 1–4). Tools and
    structured output with typical on hit the same N1 harness limit as with
    it off; our own tool checks and `pi_agent.py` ran with it off.
- **D-I6a-1 (reservation strength) and D-I6a-2 (page pool): keep as built.**
  No stalls were seen in any timing: max inter-token 64–139 ms, no `kv_wait`.
  The pressure test was not run (see §2), so both stay revisitable.
  `/proc/vmstat` was not snapshotted before the windows (compact_stall 55,566
  is cumulative since boot), so stalls cannot be attributed.

## Fixes made (each reviewed by a separate Claude reviewer subagent)

1. **CMake: three serving test targets failed to compile**
   (`qwen38_flash_next_session_test`, `qwen_serving_test_support`,
   `ds4_serving_test`: `gufo/ext/gguf_reader.hpp` not found).
   - Since I2, `inference_backend.cpp` includes Inkling headers and calls
     `LoadInkling2`. The fix links `gufo_inkling2_runner` into these three
     targets, as `gufo` does, and updates the comment in
     `src/models/inkling2/CMakeLists.txt`.
   - Review: no P0–P2, links verified. `inference_backend_gpu_test` still fails
     to build for a reason unrelated to I8: `serving_test.cpp` calls a removed
     `load()` overload.
2. **`inkling2_kvarn_ops_test` pack check**
   (`src/models/inkling2/tests/kvarn/kvarn_ops_test.cpp`).
   - Copied sink and tail rows stay bit for bit. Dequantized record rows may
     now differ from the host decoder by one FP16 step, or by at most 2^-20
     near zero. The test reports counts and worst cases.
   - Cause: the device contracts `code*scale+zero` and the column product into
     the first butterfly (`v_fma_mix_f32`, scheduling-dependent).
   - The first attempt, a fused host reference, was rejected in review because
     a second contraction remains. The re-review found no P0–P2. Passes on GPU
     (w2).
3. **`inkling2_cache_test` guard check**
   (`src/models/inkling2/tests/cache/cache_test.cpp`).
   - The upstream expectation ("a capture runs inside the guard while plain
     prefill overwrites valid rows") cannot hold in our I2 layout: window rings
     are private state, so prefill only appends rows.
   - The guard now captures the last valid row below the write.
   - The overwrite branch is exercised where it really happens, the restore
     into a used slot (`GuardAll`), with a REQUIRE that it fired.
   - Two review rounds, no P0–P2. GPU result in w3.

Format: `build/b1/checkfmt.sh` PASS (959 files).

## Decision needed

- **N1. Inkling has no thinking-off.**
  - The runner starts in `kAuto`, and effort 0 still reasons, per the model
    card and upstream. So every generic functional suite that sets
    `enable_thinking: false` with a tight token limit fails.
  - Upstream ran a curated Inkling suite list with a `thinking_off_reasons`
    harness flag (`git show upstream/main:src/models/inkling2/functional/devlab.json`).
  - Options:
    - (a) Port that harness flag and suite list to `tests/functional`.
    - (b) Make `enable_thinking: false` / `reasoning_effort: none` mask the
      thought opener at the first block, a forced no-thought mode upstream
      does not offer.
    - (c) Accept the limitation and keep Inkling's coverage to our checks plus
      `pi_agent.py`.
  - Recommendation: (a). Without it, the cache-mechanics assertions in those
    suites (disk-spacing, cache-persist) are never reached.
- **N2. Reasoning leaks into `content` when a thought contains the literal text
  `</think>`** (seen in `tools` native-tools and `tool-streaming`: the model
  quotes a schema const `"<think>literal</think>"`).
  - Cause: Piece() re-spells Inkling's thought as `<think>`…`</think>` (I2
    §4.2), and the HTTP splitter (`openai_chat.cpp` ~2635) ends reasoning at
    the first `</think>` without quote tracking.
  - Qwen shares the splitter, but its tests rarely think while quoting
    markers.
  - Options:
    - (a) Upstream's route: register Inkling's real control-token delimiters,
      so the splitter never sees a re-spelled tag (#1210 kContentAfterReasoning).
    - (b) Have the runner mark the real close out of band (piece flag).
    - (c) Escape a literal `</think>` inside an Inkling thought in Piece().
  - Recommendation: (a) or (b). It is a shared request-path change and needs
    its own item.
- **N3. Long-prose KL envelope.** Ours vs R-A is 0.11–0.15 on the long dumps,
  against 0.003–0.005 on chat prompts. It is the same order as our own
  prefill-vs-decode difference and as Q4. An R-B or f32 long dump would tell
  whether 0.11 is the floor; that is a CPU job of about 1 h per 1.5k tokens.
- **N4. Production.** Coexistence is not possible (§6). Switching
  Flash-Next ↔ Inkling, the KV type (D-I5-1), DSpark and typical acceptance
  (D7b-1) all need user confirmation.
  - Production was restored after every window, w4 included (run
    `17e1b1d766fe`, ready). The coordinator asked mid-pass to leave
    production stopped at the end. Running a window that leaves it down was
    refused by this session's permission check, because a coordinator message
    is not the user's consent, so the standing rule (restore on exit) was
    kept. The coordinator can stop it with `llm stop` if the user wants it
    down.
- **N5. Kernel-resource allowances** need the Nix release binary (not built
  in this pass).
