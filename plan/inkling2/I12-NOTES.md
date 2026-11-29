# I12 notes: combined GPU pass for I10/I11, then the production switch

Brief: [I12-BRIEF.md](I12-BRIEF.md). Branch `ai-tools/port-u4f`, HEAD `7f08a850`
(I10 = `a59d7f25`, I11 = `7f08a850`). Nothing committed. Evidence:
`build/b1/pass-20261129i12/` (`window*.sh`, `window*.log`, `out/`, `num/`, `func/`,
`srv/`, `reg/`).

## Setup (before the window)

- Built in `build/b1` (pinned ROCm 10.1 closure, RelWithDebInfo `-O2 -DNDEBUG`):
  `gufo`, `inkling2_bench`, `_bf16_test`, `_cache_test`, `_spec_test`, `_oracle`,
  `_kvarn_ops_test`, `_vision_bench`, the I11 CPU test targets; the I10
  microbenchmark `build/b1/i10/bin/inkling2_nvfp4_moe_bench` rebuilt from HEAD.
  `gufo` sha256 `79596331d57bd1ddc449c5117df66893e6c5b5cf23e82079a8f4075768d40311`.
- CPU tests (b1 ctest, `inkling2|openai_chat|http_server|text_generation_scheduler|
  text_model_runner|functional_runner|cache_workloads|json_constraint`): 19/19 pass.
- Window pattern: `lib.sh` is `pass-20261129i9/lib.sh` with the new folder
  (`window.lock` while running, EXIT trap: `llm start` and wait for ready).
  `window1.sh` holds correctness first (kernel tests, numerics, spec, cache,
  functional, the production supervisor's command, Flash-Next/27B regression),
  then speed (engine bench, I9-config server, Flash-Next matched control).

## Release binary: why not `nix build`

- The host has no `nix`; Nix runs in `nixos/nix` containers over the
  `gufo-nix-store` volume. A dry run of `.#default` at HEAD needs 75 derivations
  built (LLVM/clang 24 ROCm, rocm-toolchain, clr, rocBLAS, hipBLASLt, rocSOLVER,
  rocSPARSE, ...) plus 1.1 GiB downloads. 33 of the 94 outputs, among them the
  toolchain `bwy9kwzw...-rocm-toolchain`, are also absent from `gufo-nix` (the
  production runtime store). That is hours of compiler/BLAS builds and a
  different compiler than every I8-I12 measurement (pinned toolchain
  `92bpbb2r...-rocm-toolchain`), against "preserve compiler/dependency versions".
- Every production runtime so far (`runtime-20261121a`, `-20261127a`) is the
  pinned-closure b1 build (RUNPATH `...-gufo-0-unstable-dirty-env/lib`, run with
  the `gufo-nix` volume). I12 does the same: `runtime-20261129a/gufo` is the
  b1 `gufo` that this pass measured, byte for byte.
- Kernel resources on that binary (`check-kernel-resources.py --report
  inkling`): the only Inkling kernels with scratch are `attn_prefill_db<8,32>`
  (20 B, 12 spills) and `conv_state_k` (16 B), as in I8; the I10 kernels
  (`k_gu128`, `k_g128`) have none. Both added as allowances to
  `tools/ci/kernel-resources.json`. The file's other entries come from a ROCm
  7.2.3 Nix build; on this ROCm 10.1 build 16 non-Inkling kernels exceed them
  (pre-existing compiler difference, not touched here).

## Review of the supervisor and window tools (Claude reviewer subagent)

- P1 `i12_checks.py` blocks phase: a cut-off Responses stream ends with
  `response.incomplete`, so `output` was `None` (crash) or the cached check passed
  vacuously. Fixed: read `completed/incomplete/failed`, keep only completed
  seeds, require a nonzero first turn; `max_output_tokens` 6000.
- P3 fixed: `post()` also catches `URLError`/`OSError`; the think check no longer
  fails an answer that quotes the const itself (only `<|` or a stray `</think>`
  fail).
- P2 supervisor: `supervise()` now checks `sha256(RUNTIME/gufo) == GUFO_SHA256`
  before launch; the memory comment states the per-token arithmetic (13,108 B
  k6v6 records + 4,096 B DSpark global K/V = 17.2 KB/token) and points to the
  measured at-ready cost.
- P1 accepted, not changed: the installed Flash-Next and 27B supervisors'
  `supervisor_alive()` lists do not name `gufo-server-inkling.py`, so stopping
  Inkling through `llm`/`llm27` (instead of `llmi stop`) kills the container
  without its supervisor's cleanup and records `failed`. The brief keeps `llm`
  and `llm27` unchanged; the README says to switch with `llmi stop && llm start`.
  Open decision (one-line change in both, plus reinstall).
- P3 accepted: `window1.sh` was already running (bash reads it as it goes, so it
  was not edited); its ready loops fall through after 400 x 3 s.

## Window 1 (18:33-20:01, production restored 20:01:22, run d185bd752583)

Correctness, all PASS: kernel tests (bf16, kvarn ops); I10 microbenchmark bytes
IDENTICAL on every case, `dq_nv16` 0 of 2^32; oracle prefill dumps (6 prompts,
f32 capital) and capital decode = I9 r6 byte for byte; UD-Q4 capital/code = I8
(long9k: our 1,024 rows equal I8's first 1,024 of 9,176, I8 dumped the whole
prompt); spec test ALL PASS (MXFP8 + D, UD-Q4 + DU); cache tool ALL PASS (MXFP8
fp16 + D, k6v6 + D, UD-Q4 fp16 + D); `ink-bridge` passes; production-config
dry run: smoke (tool call + result, image, cached 2nd turn), tools phase,
`pi_agent.py` 8/8 (06-literal-protocol: the written file and the bash
assertions are right), `</think>` case 6/6, blocks checks pass (rerun by hand on
the same server after fixing my own `i12_checks.py` TypeError: Responses
objects carry `"error": null`). Speed: see KNOWHOW "2026-11-29 Inkling I10-I12".

I10 decision rule: both production kernels are faster than their I9 copies
(gate/up -6 to -9 %, down -24 %), the prefetch carries the gain (dequant-only
copies -1 %), `s_setprio` within 2 % -> production unchanged.

## Functional failures: classification (window 1, attribution in window 2)

Controls (window 2, 20:06-20:35): Flash-Next and 27B on the production binary
`runtime-20261127a` (before I9-I11) against the candidate, the suites that failed;
Inkling on the I8 binary (`pass-20261129ink/rt-cand`, before I9-I11) against HEAD,
both BF16 GGUF + BF16 drafter + fp16 KV; HEAD with the #1427 alignment disabled
(`rt-noalign`); HEAD on UD-Q4 + unsloth drafter (upstream's curated config).

| Suite (case) | Where it fails | Class | Evidence |
| --- | --- | --- | --- |
| tool-reasoning | Flash-Next, 27B, Inkling | pre-existing, not I11 | Same assertion (`tool_reasoning.py:843` signature != reference) on `runtime-20261127a` for Flash-Next and 27B. Inkling: (a) as well, its thought differs per run. |
| tool-streaming | Flash-Next; Inkling | pre-existing (FN); (a) (Inkling) | FN base fails identically (`tool_streaming.py:167`, the Qwen splitter ends a thought at a literal `</think>`, known, unchanged by I11). Inkling: `:172` asserts no reasoning with thinking off; the literal stays in the reasoning and content is clean. |
| cache-edits | Flash-Next, 27B, Inkling, all baselines | pre-existing, fork-wide | `cache_edits.py:115` miss reason `no_compatible_boundary` (expected `prefix_changed`) on every binary and model; the edited tool result sits within one disk step of the prompt end. |
| tool-choice-cache | Flash-Next, 27B, Inkling, all baselines | pre-existing, fork-wide | Unchanged retry: the prompt-end capture is refused (`capture_refused reason=min_step`, the fork's 2,048-token disk step, every capture goes to disk since the RAM tier was removed), so the retry restores an older boundary and prefills more than the mutable suffix. Same on `runtime-20261127a` and the I8 binary. |
| cache-growth | 27B | pre-existing (I8 §5) | Same failure on `runtime-20261127a`. |
| cache-depth, system-injection, cache-persist, tool-native-schemas | Inkling (I8 binary and HEAD identical) | (a) thinking-on, pre-existing | Each follow-up replays the previous answer without its thought (the client drops it, or `cache_persist=false` keeps it off disk). Inkling always thinks, so the live frontier (prompt + thought + answer) diverges at the previous prompt end; reuse then needs a prompt-end checkpoint, which the disk step refused (`live_agreed` = previous prompt, `reuse=none`/older boundary). With a model that does not think the frontier would match. I8 binary fails the same five cases with the same numbers. |
| tool-parameter-order | Inkling MXFP8 and UD-Q4 | (a) model choice | The calls parse correctly (`{"action":"get","id":1}`); the thinking model checks the task first instead of completing it in one call. |
| cache-concurrency | Inkling MXFP8 (passes on UD-Q4) | (a) | Empty answer after a long thought within the suite's cap (the official weights think longer than UD-Q4 here). |
| sampling-defaults | Inkling | **(b) real, fixed** | `reasoning_tokens` was 0 for every Inkling reply: the host counted only up to the template's `</think>` when the prompt opened reasoning. Fix below; passes on UD-Q4 in window 2 with the fix. |
| disk-spacing-disk | Inkling (window 1) | **(b) harness bug, fixed** | `cache_disk_spacing.py` stored `messages` by reference, so `restore()` replayed the final list including the last reply (6,529 vs 6,524 prompt tokens) and the greedy sha differed. Upstream copies (`list(messages)`); I11 had kept the alias. Passes on every arm in window 2 after the fix. |
| thinking-tool-cancel, image-thinking-cancel, image-cancel | Inkling MXFP8 + k6v6 + mmproj (window 1); thinking-tool-cancel also UD-Q4 + k6v6 (window 2, a different assertion) | see window 3 | Pass on BF16 + fp16 KV (HEAD, I8 binary, no-alignment build). image-cancel: the discarded answer's prompt-end capture is refused by the disk step (33 tokens prefilled, limit 16): (a). |
| tools, tool-native-schemas native cases, structured-limits | Inkling | (a) | Token caps of 96-256 reached inside the thought (`finish=length`), or "no reasoning" asserted. No reasoning in `content` in any of them. |

The I11 #1427 alignment is not involved: the no-alignment build fails exactly
the same Inkling cases as HEAD.

Window 3 (20:41-20:46, the fixed candidate on the production configuration:
MXFP8 + D + mmproj, k6v6): sampling-defaults passes; `cache` group twice and
once with fp16 KV: thinking-tool-cancel and image-thinking-cancel pass every
time (window 1's two failures, a seeded third turn and an interrupted-stream
replay, did not repeat), disk-spacing(-disk) pass; image-cancel (33 prefilled
against 16, all three runs: the discarded answer's prompt-end capture is refused
by the disk step; image prompts are never aligned, so I11 does not touch it)
and cache-persist (a) remain. No (b) failure remains.

## Fixes (each reviewed by a Claude reviewer subagent)

1. `reasoning_tokens` for Inkling (pre-existing since I2, found by
   sampling-defaults). `TextModelRunner::CountReasoningTokens` (default
   nullopt; other models keep the `</think>` count), Inkling's override uses
   `framing.hpp ThoughtTokens()`: the first thought block's tokens, opened by
   `<|content_thinking|>` as the first token or after a header, ended by
   `<|end_message|>`, a header or the invoke token, delimiters excluded
   (upstream counts the first reasoning span; the budget closes that thought).
   `framing_test` cases added. Review round 1: P2 a call inside a thought was
   counted as reasoning, P3 span/includes, first-only vs budget; round 2: P2 the
   `tool_format_` flag does not mean "tools declared" -> took the reviewer's
   alternative (always stop at the invoke token, no flag). P3 accepted: an
   opener after a held name prefix, a leading `<|content_thinking|>` after a
   reasoning-off prompt (not produced by the renderer).
2. `tests/functional/cache_disk_spacing.py`: `list(messages)` as upstream
   (review: correct, nothing else relied on the alias).
3. My `i12_checks.py`: Responses `"error": null`, incomplete streams, URL
   errors, a vacuous Messages replay pass (two review rounds).
- CPU after the fixes: b1 build of `gufo` and the affected tests; ctest
  framing/openai_chat/http_server/text_model_runner/text_generation_scheduler
  6/6; `checkfmt.sh` PASS (962). `gufo` sha256 `f1b4a28f00d8e3de...`.

## Part 2: production switch (20:52)

- Release binary: the b1 build above (see "why not nix build"), installed as
  `~/.local/share/gufo/runtime-20261129a/gufo` (new directory; no existing
  runtime touched). Kernel allowances for the two Inkling scratch kernels added
  to `tools/ci/kernel-resources.json`.
- Supervisor `tools/serving/inkling2/gufo-server.py` -> installed as
  `~/.local/share/gufo/gufo-server-inkling.py`; launcher `~/.local/bin/llmi`.
  `llm`, `llm27` and their supervisors unchanged. No hosted CPU test: qwen27b has
  none to copy.
- Sessions and context: 4 x 524,288. kvarn-k6v6 records 13,108 B/token + DSpark
  global K/V 4,096 B/token = 17.2 KB/token, demand-mapped; four full sessions
  add ~36 GB to the ~31 GB the server holds at ready (MemAvailable 92.9 GB at
  ready in the dry run, 90.4 GB at the production load). 524,288 covers the
  200k+ agent conversations seen in production with margin; 1,048,576 would
  allow ~72 GB of worst-case growth against ~90 GB free, too close.
- Backup `~/projects/_backup/gufo-server-20261129-inkling-switch/`
  (server-state.json, README.txt, both other supervisors and launchers) and
  `~/projects/_backup/README.md` with the rollback (`llmi stop && llm start`).
- Switch (`switch.sh`): Flash-Next idle 300 s, `llm stop`, `llmi start`, ready in
  14 s, run `753e6d280d05`. Startup log: `kv_cache_type=kvarn-k6v6`, DSpark
  (`speculative=dspark draft_limit=7`), `typical_acceptance=1`, `sessions=4
  context_tokens=524288`, pins 639.6 MB, fallback 0. Smoke on production
  passes (tool call and result, image, cached second turn 161/162).
- `~/.local/share/gufo/README.txt` rewritten in Korean (what runs, `llmi`/`llm`/`llm27`).

## Open decisions

- `llm`/`llm27`'s supervisors do not recognise the Inkling supervisor: stop
  Inkling only with `llmi stop` (README says so); a one-line change to both
  lists would make `llm stop` safe too.
- Fork-wide cache gaps vs upstream's suites (unchanged retry and edits within
  the 2,048-token disk step since the RAM tier was removed; drop-reasoning
  follow-ups on an always-thinking model): a prompt-end capture exempt from the
  disk step would close most of them, at more disk writes.
- `nix build` release package: needs a store with HEAD's toolchain (hours of
  LLVM/BLAS builds) or a flake pinned to the measured toolchain.
- Han-ideograph scaling (`--han-scale`) and a default reasoning effort are not
  set for Inkling (Flash-Next/27B use 0.1 answer scope and effort low).
- 1M context per session if the user wants it (memory above).
