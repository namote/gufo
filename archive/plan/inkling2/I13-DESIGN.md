# I13 design: prompt-end checkpoints exempt from the disk step

Brief: [I13-BRIEF.md](I13-BRIEF.md). Branch `ai-tools/port-u4f`, HEAD `b8a0dbb9`.

## Where it happens today

All three production models (Flash-Next, 27B, Inkling) use `ComponentTextCache`
(`src/cli/serve/component_text_cache.cpp`); the legacy `ContinuationDiskStore`
path is not involved. A request captures up to three boundaries in order: the
reused frontier (warm turns), the stable boundary (before the assistant
opening), and the complete prompt (`TextRunnerPool::Request::Impl::
AdvancePromptTarget`, captured after prefill reaches the prompt end). Every
capture goes through `Lease::Impl::CaptureDurable`, which refuses one within
`disk_step` (2,048) tokens of the deepest published or queued *spacing anchor*
that is a prefix of it (`WithinDiskStep`, log `capture_refused
reason=min_step`). On a short turn all three are refused, so nothing of the
turn reaches disk; only idle write-back (step-exempt, after the idle delay)
and reassignment write the live frontier (prompt + answer).

## What to exempt

Only the complete prompt: a capture whose tokens are the request's whole
prompt, purpose `kContinuation`/`kRetry`, not a write-back, live-frontier,
branch-point or rewind capture. That is the state an unchanged retry,
regenerate, discarded/cancelled answer (`image-cancel`) or an
Inkling follow-up whose client dropped the thought continues; the latter
diverge exactly at the previous prompt end (I12: `live_agreed` = previous
prompt).

Not exempted:
- the stable boundary and the reused frontier: they stay on the grid (the
  stable boundary of a drop-reasoning Qwen client is already served by rewind
  points);
- the end of a generated answer: a follow-up that extends it continues the
  live frontier in place, and idle write-back / reassignment already write it
  without the step. Exempting it would add a second off-grid write per turn.

## Mechanism

1. New `cache::CheckpointPurpose::kPromptEnd` (log `purpose=prompt_end`),
   appended after `kLearned`; `disk.cpp Validate` accepts it. Set by
   `CaptureDurable` when the capture is the complete prompt and
   `WithinDiskStep` is true; such a capture is `step_exempt`, so `CanQueue`
   and `Persist` do not refuse it either. A complete prompt beyond the step is
   an ordinary `kPrompt` anchor, as today.
2. `kPromptEnd` is **not a spacing anchor** (`SpacingAnchor` returns false, as
   for learned). The ordinary grid is therefore exactly today's; the
   exemption only adds checkpoints, it never moves or removes an ordinary one.
   (If it anchored, every later ordinary capture would sit within the step of
   the latest prompt end and the grid would collapse to one supersedable
   checkpoint.)
3. Duplicates: before copying, an off-step prompt end is skipped when a
   published or queued checkpoint holds exactly those tokens and input
   (an unchanged retry that restored it, a regenerate). Logged
   `capture_refused reason=covered`.
4. Bound (at most one per conversation): when a `kPromptEnd` checkpoint
   publishes (queue worker, `Completed` -> `Track`, outside the store lock as
   `FitDiskMetadata` is), every other tracked `kPromptEnd` whose tokens and
   input identity are a strict prefix of it is retired (`DiskCatalog::Retire`,
   new: one record, same steps as `EvictOne`; pinned or busy ones stay and are
   retried at the next publication, which they also prefix). Log
   `disk_evicted reason=superseded`. The publication first drops its own
   ancestor pin (its manifest references the inherited chunks), or the
   direct predecessor would always be pinned (review P1). A prompt end that is
   the durable ancestor of a slot still in use (busy or holding a live
   frontier) is kept, so a fork in another slot keeps sharing its chunk files
   (review P2). Siblings (an edited last message) are not prefixes and are
   kept.
5. Global cap: at most `2 x sessions` `kPromptEnd` checkpoints are retained;
   beyond that the least recently used (catalog LRU clock) is retired
   (`reason=prompt_end_cap`), also once at startup after metadata fitting.
   The list is rebuilt at startup from the recovered manifests (purpose is
   persisted), so the bound and the non-anchor rule survive a restart.
5a. Rewind points (Qwen clients that rewrite replies): a prompt end within 64
   tokens of the rewind point the request keeps is not written (logged
   `capture_refused reason=min_step`), and in `Acquire` a rewind point beats a
   prompt end at most 64 tokens deeper (an in-place restore plus a few
   prefilled tokens instead of a disk read).
6. Queue replacement (`PersistenceQueue`, `streaming.cpp`): a job may replace a
   pending one only if its purpose ranks at least as high (`kPromptEnd` <
   ordinary < `kLearned`, generalising today's learned rule), so an off-step
   prompt end never displaces a pending anchor. Only a prompt job (`kPrompt`
   or `kPromptEnd`) that extends a pending prompt end makes it redundant: a
   live-frontier write-back holds the reply a thought-dropping client never
   continues (review P3).
7. Restore needs nothing new: a `kPromptEnd` restores like `kPrompt` (exact
   prompt length, or any aligned length; Flash-Next's alignment 4 means an
   unaligned prompt end serves only retries there, Inkling and 27B have
   alignment 1 and serve longer prompts too). Disk budget LRU
   (`ReclaimDisk`), metadata fitting and idle write-back are unchanged and
   see these as ordinary checkpoints. `HasCheckpoint` coverage (write-back,
   reassignment) may count a prompt end within 64 tokens of a live frontier,
   as it counts any checkpoint; coverage is re-evaluated after a retirement.
8. Rollback: an older binary rejects a `kPromptEnd` manifest at startup and
   its orphan recovery removes it (shared chunks stay referenced by the other
   checkpoints). Only the off-step prompt ends are lost.

Shared path: the change is in `component_text_cache.cpp`, `src/cache/`
(`checkpoint.hpp`, `disk.cpp`, `disk_catalog.*`, `streaming.cpp`); no model
code. Bit-exactness is that of every existing complete-prompt checkpoint
(captured at the same point, restored by the same code); private state
(Inkling window rings, conv state, DSpark bounds; Flash-Next MTP; 27B GDN)
is captured whole as for any checkpoint.

## Cost

Only turns whose prompt end is within the step of the last anchor pay
(most short chat and tool turns); others capture exactly as today.

- Written per such turn: the private part plus the partial tail chunk, plus
  the completed chunks since the ancestor. Those chunks are shared through
  the lineage (`entry->durable` becomes the prompt end, the next anchor
  inherits its chunk files), so they are written earlier, not extra.
  Extra bytes per turn: Inkling k6v6 + DSpark ~185-190 MB (+ <= 8 MB tail),
  Flash-Next ~132 MB + tail, 27B its GDN/conv state (+ tail; measured in the
  GPU pass). Independent of depth (8k/32k/100k): the new rows are at most one
  step (2,048 x 13.1 KB k6v6 + 4 KB DSpark = 35 MB on Inkling).
- Retained: one per conversation chain, at most `2 x sessions` in all
  (Inkling production: 8 x ~0.2 GB = 1.6 GB of the 100 GiB disk).
- Time: the capture is the same capture any non-refused prompt end already
  takes (KNOWHOW: 7-10 ms alone on Flash-Next; Inkling copies its ~190 MB
  private part to the host arenas). It is joined before the first decode
  step mutates state (`CapturePromptSnapshot()` with wait in `Advance` /
  `DecodeStep`), so it adds its time to the second token of each such turn
  (review P2): to be measured per request in the combined pass.
- A cold turn writes its private part twice (stable boundary as anchor, then
  the prompt end a few tokens later). On Flash-Next and 27B the prompt end
  serves retries, regenerates and cancels; follow-ups use the live frontier
  or rewind points.
- Each superseding publication retires one checkpoint under the cache mutex
  (unlinks and directory syncs, as `FitDiskMetadata`); `Acquire` can wait
  behind it. To be measured in the GPU pass (review P2, kept as is). The single writer then spends ~90-140 ms filesystem
  time (I8: 92 ms at 985 tokens, 137 ms at 8k for whole checkpoints; the
  off-step one writes about the same new bytes at any depth) in the
  background, plus one retirement (a manifest and its private files). The
  next request does not wait, except the existing bounded publication wait
  (`PendingPublication`, only for gains >= its minimum or a short replay).

## Acceptance expectation (after review)

Should pass: tool-choice-cache, cache-depth, system-injection, image-cancel,
cache-growth's unchanged retries, disk-spacing (harness updated). Will still
fail: cache-edits (the edit lies before the stable boundary and no component
cache keeps a checkpoint before the last message; a separate item, e.g. a
step-aligned capture below the stable boundary on cold prefills), cache-persist
on Inkling (`cache_persist=false` keeps the prompt end off disk and the first
follow-up has no rewind point yet; a separate item, e.g. rewind points from the
first turn for runners that always think), tool-native-schemas/tools (thought
token caps), cache-growth on 27B (pre-existing).

## Tests (CPU)

`component_text_cache_test`: off-step prompt end is written with purpose
`kPromptEnd` while a within-step stable boundary is still refused; it is
not an anchor (the next ordinary capture past the anchor's step is written);
a later extending prompt end retires the earlier; siblings are kept; the cap
retires the oldest; an exact duplicate is not captured again; a restart keeps
the purpose and restores the prompt end. `streaming_test` (if built):
replacement rank. Existing tests that asserted a refused complete prompt are
updated. `cache_disk_spacing.py` and its `test_runner.py` cases: prompt-end
publications are exempt from the spacing gaps, and a short turn whose only
capture is an off-step prompt end counts as a skipped turn.
