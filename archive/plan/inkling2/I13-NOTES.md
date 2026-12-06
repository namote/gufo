# I13 notes: prompt-end checkpoints exempt from the disk step

Brief: [I13-BRIEF.md](I13-BRIEF.md). Design: [I13-DESIGN.md](I13-DESIGN.md).
Branch `ai-tools/port-u4f`, HEAD `b8a0dbb9`. Nothing committed. No GPU job run.
Files owned by I13 (other uncommitted changes in the tree belong to I14 and
others): `src/cache/{checkpoint.hpp,disk.cpp,disk_catalog.{hpp,cpp},streaming.cpp}`,
`src/cli/serve/component_text_cache.cpp`, `tests/cache/streaming_test.cpp`,
`tests/cli/component_text_cache_test.cpp`, `tests/functional/cache_disk_spacing.py`,
`tests/functional/test_runner.py`, `docs/KV-CACHE.md`, this file and the design.

## Change

- `CheckpointPurpose::kPromptEnd` (log `purpose=prompt_end`, persisted; `Validate`
  accepts it). `CaptureDurable`: a capture of the request's whole prompt
  (`CompletePrompt`) within the disk step is written as an off-step prompt end
  (`step_exempt`) unless a published/queued checkpoint holds exactly it
  (`capture_refused reason=covered`) or the request keeps a rewind point within
  64 tokens before it (`reason=min_step`). Other boundaries are refused as before.
- Not a spacing anchor (`SpacingAnchor`): the ordinary grid is unchanged.
- `SupersedePromptEnds` (writer, after publication): retires tracked prompt ends
  that strictly prefix the new one with the same inputs (`disk_evicted
  reason=superseded`), keeps one a busy/live slot inherits from, then the LRU
  beyond 2 per session (`reason=prompt_end_cap`; also at startup). New
  `DiskCatalog::Retire(id)` and `LastUsed(id)`. `CompletedLocked` drops the
  publication's ancestor pin first (else the predecessor is always pinned).
- Queue (`streaming.cpp`): replacement ranked prompt_end < ordinary < learned;
  only a prompt job extending a pending prompt end makes it redundant.
- `FindRewind`: a rewind point beats a prompt end up to 64 tokens deeper.
- `Lease::CaptureRefused(prompt.size())` mirrors the exemption.
- `Persist` logs `persistence_skipped reason=disk_step|pending_full|queue_refused`.
- `cache_disk_spacing.py`: prompt ends exempt from gaps; a turn whose only
  capture is a prompt end counts as a skipped turn; a prompt end never stands in
  for the learned branch point. `test_runner.py` case added.

## CPU tests

b1 build through the lock (`gufo` and test targets), `build/b1/build.sh --run`:
`component_text_cache_test` (73 cases), `text_model_runner_test`,
`text_generation_scheduler_test`, `continuation_cache_test`,
`continuation_disk_store_test`, all 14 CPU `cache_*` tests,
`inkling2.cache_tree`, `inkling2.descriptor`, `qwen_vision_cache_test`,
`qwen27b_continuation_layout_test`, `openai_chat_test`, `http_server_test`: all
pass. `tests/functional` `python3 -m unittest test_runner`: 86 pass.
`checkfmt.sh` (check mode): no violation in I13 files (others' files have some).

Test changes: `PublishedCheckpointKeepsDiskStep` rewritten (refused 44, written
48 prompt end, retry `covered`, 52 supersedes 48, non-anchor 58 written, restart
keeps purpose and supersedes, siblings and cap). `ShortReplayWaitsForPublication`:
the unchanged replay now parks on the queued prompt end (192), the gate fails
every write in kFailedWrite, and the replay still restores 184 (the scheduler
releases once the remaining gain is 8 tokens). `DroppedReplyRewinds...`: waits
for the first prompt end too (its queued job reads rows of slot 1, which made
cold admission pick the rewind slot). `streaming_test`
`NewestPendingFrontierSurvives`: prompt-end replacement modes.

## Design review (Claude reviewer subagent) and what changed

- P1 acceptance overclaimed: cache-edits and cache-persist will still fail
  (design corrected; separate items, see open decisions).
- P1 ancestor pin blocked supersession: fixed (pin dropped at publication;
  found by the new unit test too).
- P2 forks lose chunk lineage when a shared prompt end is retired: a prompt end
  that a busy/live slot's `entry->durable` points to is kept.
- P2 retirement under the cache mutex once per short turn: kept (same pattern as
  `FitDiskMetadata`); measure in the GPU pass.
- P2 capture joined before the first decode step (adds to token 2): stated;
  measure.
- P2 costs: cold turns write the private part twice; Flash-Next/27B benefit is
  retries/regenerate/cancel; rewind-near prompt ends skipped (implemented).
- P2 cap by creation order, not at startup: now LRU and also at startup.
- P3 write-back replacing a pending prompt end: only prompt jobs may.
- P3 spacing checker: updated as suggested (branch point must not be a prompt end).

## Code re-review (separate Claude reviewer subagent, two rounds)

Round 1: no P1. P2 two flaky tests (`PublishedCheckpointKeepsDiskStep` settled
on a manifest count reached before the turn's write; `ShortReplay...` could see
the 192 prompt end publish first): the first now waits until each prompt reuses
exactly the expected tokens (publication and retirement visible), the second
accepts 184 or 192. P3 fixed: startup cap waits for orphan reclamation (else
`TryRetire` is busy); `prompt_ends` holds ids (deduped), not descriptions;
`CaptureRefused` shares `NearRewind` with `CaptureDurable`; a comment. P3 kept:
`Retire` without `Reconcile`, its own log line, the checker not matching a
prompt end's tokens to the turn total, two concurrent identical prompts can
both write (the cap cleans up). Round 2: all fixes correct, no P1/P2.
After the fixes: `component_text_cache_test` 3 runs pass, `ctest -L cache -LE
gpu` 23/23, runner/scheduler/streaming pass, `test_runner` 86 OK, checkfmt clean
on I13 files.

## Upstream commits after 71440da3 (coordinator request)

Upstream still has the RAM checkpoint tier this fork removed (c597eed1), so
these commits do not apply as patches; each was read for what touches I13.

| Commit | Status | Why |
| --- | --- | --- |
| 090a0575 #1474 disk eviction ranking, token trie | not ported | Refactor of upstream's catalog/prefix index (eviction ranking pinned by tests, trie extracted). Our catalog is LRU plus the metadata allowance; no prompt-end interaction. Candidate for a separate cache-sync item. |
| ec5a63b1 #1476 disk tokens only in tries | not ported | Metadata memory (manifest tokens kept once, in tries). Ours keeps tokens per manifest under the metadata allowance; prompt ends add at most 2 per session. Separate item. |
| 9f3f71a3 #1478 report why each capture is refused | partly ported | The RAM-tier vocabulary (`over_budget`, `ram_off`, retention events, `ram_budget_below_context`) has no counterpart here. Ported the part that applies: `Persist` logs `persistence_skipped reason=disk_step|pending_full|queue_refused` (with `purpose`); `capture_refused` gains `reason=covered`. |
| ecf20f98 #1479 evict to admit disk captures of an over-budget conversation | not applicable | It evicts RAM checkpoints so a disk-only capture's staging fits the RAM ledger. This fork has no RAM checkpoints; staging is the snapshot arenas (`capture_staging_refused`). |
| 00fd89c5 #1480 next turn waits for a deeper pending disk write | not ported, open | Upstream makes a cold acquire wait (cost-model bounded, <= 5 s, backoff) for pending writes that read its slot in place, else they fail. Here a cold reset first gives those jobs host copies (`HostObservedRows`), so the write survives without waiting; the remaining gap is a follow-up that arrives before its prompt end publishes: `PendingPublication` waits only for gains > 4,096 tokens or a short replay, so it restores the older anchor (up to one step re-prefilled). Porting needs `Adapter::Cost()`/`cost.hpp` (absent here). Check in the GPU pass how often a follow-up lands before its prompt end publishes (`acquire` vs `published` order); port if frequent. |

## GPU check list (for the coordinator's combined window; none run here)

Build: `flock build/b1/.build.lock build/b1/build.sh gufo` at the I13 tree
(already built in b1 by I13; rebuild if I14 changed shared files). Use the I12
window pattern (`build/b1/pass-20261129i12/lib.sh`: `GR`, `T`, `D`, `MM`,
model mounts, host preflight first, no builds during timing). Candidate
`/build/obj/gufo`, control the production binary
`~/.local/share/gufo/runtime-20261129a/gufo` (Inkling) and `runtime-20261127a`
(Flash-Next, 27B) mounted as `/base`.

```sh
F() { GR $W/func/$1.run env /opt/venv/bin/python3 tests/functional/run.py --output $P/func/$1 "${@:2}"; }
ACC=(--suite tool-choice-cache --suite cache-edits --suite cache-depth --suite system-injection \
     --suite cache-persist --suite image-cancel)
REG=(--suite cache --suite long-context --suite cache-growth)
# 1. Inkling, production config (MXFP8 + DSpark + mmproj, kvarn-k6v6 default)
INK=(serve llm --model $T --speculative dspark --dspark-model $D --mmproj $MM \
     --served-model-name gufo-inkling --sessions 4 --log-progress --context 65536)
H=(--sampling-preset provider --thinking-off-reasons --expected-input-modalities text,image --record-baseline)
F ink-cand "${H[@]}" "${ACC[@]}" "${REG[@]}" --suite tool-native-schemas -- /build/obj/gufo "${INK[@]}"
F ink-base "${H[@]}" "${ACC[@]}" -- /base-ink/gufo "${INK[@]}"      # control, failing suites only
# 2. Flash-Next
FA=(serve llm --model /models/fnx/ --served-model-name gufo-flash-next --speculative mtp --mtp-model /models/fnx/ \
    --draft-tokens 7 --kv-cache-type kvarn-k4v4 --sessions 4 --log-progress --context 65536 --typical-acceptance on)
F fnx-cand --sampling-preset qwen38 --record-baseline --suite tool-choice-cache --suite cache-edits "${REG[@]}" -- /build/obj/gufo "${FA[@]}"
# 3. 27B
QA=(serve llm --model /models/q27/Qwen3.8-27B-UD-Q4_K_XL.gguf --served-model-name gufo-q27 --sessions 4 --log-progress --context 65536)
F q27-cand --sampling-preset qwen38 --record-baseline --suite tool-choice-cache --suite cache-edits "${REG[@]}" -- /build/obj/gufo "${QA[@]}"
```

Expected: tool-choice-cache, cache-depth, system-injection, image-cancel pass
on Inkling; tool-choice-cache passes on Flash-Next and 27B; cache, long-context,
cache-growth (27B: its known failure only), disk-spacing pass everywhere;
cache-edits and Inkling cache-persist still fail (open decisions). Same greedy
output on Flash-Next/27B as the control (`--record-baseline` signatures).

Disk bytes and capture time per turn, before and after (same server logs):

```sh
# per run: publications by purpose, bytes and filesystem time; retirements; refusals
grep -h 'event=published' $W/func/<run>.run/*.log | grep -o 'purpose=[a-z_]*' | sort | uniq -c
grep -h 'event=published' $W/func/<run>.run/*.log | awk '{for(i=1;i<=NF;i++){split($i,a,"=");v[a[1]]=a[2]} print v["purpose"], v["tokens"], v["payload_bytes"], v["filesystem_ms"]}'
grep -hc 'disk_evicted reason=superseded\|reason=prompt_end_cap' $W/func/<run>.run/*.log
grep -h 'capture_refused\|persistence_skipped' $W/func/<run>.run/*.log | grep -o 'reason=[a-z_]*' | sort | uniq -c
```

Plus one matched timing pair (candidate vs control, alternated, preflight first):
a 10-turn Inkling agent loop at 8k / 32k / 100k context (`tests/functional/pi_agent.py`
or the I12 `i12_checks.py` blocks phase) recording per request `cache_snapshot_ms`
(capture), first-token-to-second-token time, TTFT and `prefill_tokens`, and the
`du -sb` of the cache directory after each run. The candidate should show one
`prompt_end` publication per short turn (~190 MB Inkling, ~132 MB Flash-Next),
equal decode tok/s, and fewer prefilled tokens on retries and drop-thought
follow-ups. Record every measured result in `docs/GFX1151-KNOWHOW.md`.

## Expected disk cost

Per turn whose prompt end is within the step of the last anchor (most short
turns): one private part plus the partial chunk written (Inkling k6v6 + DSpark
~185-190 MB + <= 8 MB, Flash-Next ~132 MB + tail, 27B its GDN/conv state +
tail); completed chunks are shared with the next checkpoint, not extra.
Retained: one per conversation chain, at most 2 per session (Inkling 4
sessions: <= 8 x ~0.2 GB = 1.6 GB of the 100 GiB budget). Clients that rewrite
replies on Qwen (rewind points) pay nothing extra after their first turn.

## Open decisions

- cache-edits needs a checkpoint before the last message (component caches keep
  no grid): e.g. a step-aligned capture below the stable boundary on cold
  prefills longer than the step.
- Inkling cache-persist (`cache_persist=false`): needs a RAM prompt copy, e.g.
  rewind points from the first turn for runners that always think.
- Port of #1480 (cost-bounded wait for a pending deeper write) if the GPU pass
  shows follow-ups racing their prompt end.
- Whether Flash-Next/27B should keep the exemption (benefit: retries,
  regenerate, cancel; cost ~132 MB per short turn).
