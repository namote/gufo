# KV Cache

## What "KV cache" means here

Two different things share the name. Keeping them apart avoids most of the
confusion.

**Within one request.** The standard transformer mechanism. Prefill computes
key and value tensors for every prompt token once; decode then appends one K/V
pair per generated token and attends over the stored set. Without it, each new
token would re-run attention across the whole sequence. This is intrinsic to
inference and is not configurable.

**Across requests.** Keeping that state alive after a response finishes, so
the next turn of the same conversation does not recompute the prefix it shares
with the previous one. This is what the rest of this document is about: the
component cache, and the optional on-disk tier behind `--cache-disk`.

The second is where the important subtlety lives. What Gufo retains is **not**
literally K/V tensors. It is an opaque snapshot owned by the model runner. For
Qwen3.8-27B that payload happens to be attention KV. For Qwen3.8-Flash-Next it
also contains GDN recurrent state, the indexer, position and sampling state.
The cache cannot inspect or interpret those bytes.

That choice buys one retention, admission, eviction and persistence mechanism
that is correct for every model, including hybrid-recurrent ones. It costs the
ability to trim a checkpoint: a saved snapshot can only be reused **whole**,
and only when its tokens are an exact prefix of the new prompt.

Qwen3.8-27B (AR and DFlash2), Qwen3.8-Flash-Next and Mistral 5 Nano
use the component cache (`src/cache`). A session can continue its live
frontier or restore a retained rewind or retry point. With `--cache-disk`
it can also load a checkpoint from an earlier session or server run.
See [component-cache budgets](#component-cache-budgets).
Checkpoint contents vary by runner. They can include target KV,
convolution and recurrent state, image identity and the information
needed to resume decoding. DFlash2 adds private ring KV with its own
injected frontier, pending target features and draft controller state.
For disk captures, runners can lend completed KV rows to the writer or
retain them on the device. Private states, partial tails and any rows the
runner cannot supply this way are copied into bounded pinned host arenas.
Disk transfers use fixed 1 MiB staging regardless of checkpoint size.

On [Mistral 5 Nano](../README.md#mistral-5-nano-preview), the choice of
`--kv-cache-type` applies to both live attention and saved checkpoints.
The first 128 tokens and the incomplete group stay in FP16. Older
complete groups use the selected format. The indexer and MTP keep
their own FP16 rows. Changing the KV format, enabling or disabling
MTP, or changing the maximum draft length starts a separate cache
history, even in the same disk directory. Image identity is checked only
up to the restored position. Mistral 5 saves the position and any
available final logits. With MTP it also saves the hidden rows and token
IDs needed to bring the draft cache up to date. The writer can reuse
complete chunks from an earlier disk checkpoint and read newly completed
KV, indexer and MTP chunks directly from the session. Rewinding or
resetting the session protects any rows still being read. Private state,
including the FP16 sink and tail, is copied separately.

The RAM snapshot cache described in the sections below (grid checkpoints, RAM
retention priorities, the 128-record pool, automatic RAM budget) belonged to the retired
`ContinuationCache`. All references below to legacy runners and their limits
describe that implementation. Earlier Qwen examples and
measurements describe that former implementation; they are historical
evidence, rather than qualification of the component path.

## Why it exists

Prefill cost scales with prompt length. Decode cost scales with tokens
generated. Agent conversations have a large prompt and a small output, and
turn *N*'s prompt is nearly all of turn *N−1*'s prompt. Without cross-request
reuse, every turn pays for the whole conversation again and total cost grows
quadratically with conversation length.

What reuse is worth, same conversation, second turn against a cold start
**(measured)**:

| Model | Prompt | Cold | Reused |
| --- | ---: | ---: | ---: |
| Qwen3.8-27B | 101,545 | 280.4 s | 2.4 s |
| Qwen3.8-Flash-Next | 203,047 | 184.4 s | 0.7 s |

A recorded 28-turn `pi` coding session reused 95.9% of its prompt tokens. The
same session replayed with reuse broken reprocessed 9.3x the tokens and took
2.5x the wall time, at only 15k tokens **(measured)**.

## The shape of the system

```mermaid
flowchart LR
  REQ[Request] --> MEM{In-memory cache}
  MEM -->|exact prefix hit| USE[Reuse live state<br/>or restore a snapshot]
  MEM -->|miss| DISK{Disk store<br/>optional}
  DISK -->|hit| USE
  DISK -->|miss| COLD[No reuse]
  USE --> SUF[Prefill only the new suffix]
  COLD --> ALL[Prefill the whole prompt]
```

Live frontiers and retained session points last only while the server
holds them. The disk tier is opt-in, adds restart safety, and can *learn*
boundaries between conversations that merely share a prefix.

## Finding reuse

A request arrives with a token sequence. The cache looks for the longest
retained prefix of it, in two different forms.

```mermaid
flowchart TD
  A[New prompt] --> B{Is a live frontier<br/>a prefix of it?}
  B -->|yes| C[Reuse that session in place<br/>no restore, no copy]
  B -->|no| D{Is a retained snapshot<br/>a prefix of it?}
  D -->|yes| E[Restore the snapshot<br/>into a free session]
  D -->|no| F[Miss<br/>report reason and common prefix]
  C --> G[Prefill the suffix only]
  E --> G
  F --> H[Prefill everything]
```

A **live frontier** is where a session's state actually ended up after its last
request, including the tokens it generated. It is preferred even when a
snapshot matches the same length, because the state is already sitting there:
no restore and no device copy. This is why continuing the previous turn of a
conversation is nearly free, and why reuse can cover generated tokens and not
just prompt tokens. A request that continues no live frontier takes the least
recently used idle session (Flash-Next prefers one without a frontier), so
it does not replace the frontier of a conversation that has just replied.

A **snapshot** is an immutable retained checkpoint. Reusing one means restoring
it into a session, which costs a copy.

Both require an **exact prefix match**. The cache still computes the longest
common prefix on a miss and reports it, which is why a miss can say "we agreed
on 7,094 of your 7,103 tokens" and still re-prefill everything: it had no
checkpoint at that position to resume from.

A client sends a previous answer back as text, and tokenizing that text again
can split it differently from the tokens the model sampled. A text-only prompt
that repeats the whole text of an idle live frontier therefore takes that
frontier's tokens for it (with a chat template, whitespace the template trims
at the edges of a reply is allowed). When no frontier is repeated whole, a
prompt whose whole text is a frontier's leading text (an identical repeat or
retry of the request that left the frontier, whose answer follows in it) takes
that frontier prefix's tokens, so it gets the tokens that request ran and
restores that request's prompt end rather than a point before the answer. A
prompt that is already a token prefix of an idle frontier is left as it is.
Only an idle live frontier offers its tokens: while its session is busy, or
once it was reset, a repeat keeps its own tokenization and may restore an
earlier point.

### Worked example

A conversation with a 5,000-token system prompt, thinking off, client replaying
the assistant turn verbatim:

| Turn | Prompt | Reused | Prefilled | Why |
| --- | ---: | ---: | ---: | --- |
| 1 | 5,020 | 0 | 5,020 | nothing retained yet |
| 2 | 5,320 | 5,020 | 300 | live frontier from turn 1 |
| 3 | 5,620 | 5,320 | 300 | live frontier from turn 2 |

Now change one thing: edit the *last user message* of turn 3 and resend. The
first 5,320 tokens are byte-identical. The longest usable retained checkpoint
wins, which can be the previous turn's frontier. If the longest usable
checkpoint is instead the intermediate position at 4,096 tokens, that prefix
can be restored and only the suffix is prefilled. If earlier checkpoints have
been evicted or refused by the byte budget,
and all remaining checkpoints fall after the edit, reuse is impossible:

| Turn | Prompt | Reused | Prefilled | Common prefix |
| --- | ---: | ---: | ---: | ---: |
| 3', intermediate checkpoint retained | 5,620 | 4,096 | 1,524 | 5,599 |
| 3', no usable earlier checkpoint | 5,620 | 0 | 5,620 | 5,599 |

That gap between "common prefix" and "reused" is the signature of the
exact-prefix limitation. See #331.

## Concurrent requests sharing a prefix

Checkpoints help a request only once they exist. When several requests that
share a prefix arrive together, such as subagents started from one system
prompt or a retry sent before the first attempt returns, none of them finds a
checkpoint, and each would prefill the shared tokens again. Prefill runs one
request at a time, so the copies cost the sum of all prefills, and all
requests finish together at the end.

A cold request can wait for another request already prefilling a shared
prefix. This requires disk caching, a runner that can copy the shared
rows, and a leader that allows its checkpoints to be persisted.

```mermaid
sequenceDiagram
  participant L as Leader (resident)
  participant S as Scheduler
  participant F as Follower (arrives later)
  F->>S: arrives, shares N tokens with L
  S->>L: publish a checkpoint at N
  Note over F: parked, holds no session
  L->>L: prefill to N, capture
  S->>F: admit
  F->>F: restore N, prefill its own tail
```

1. On admission, the scheduler compares the new prompt with every resident
   request still prefilling and takes the longest exact token prefix with
   matching input identity.
2. It waits only when the shared prefix is at least 512 tokens longer than
   what the request could already restore, the resident request has not yet
   prefilled past that point, and the runner supports snapshots. A
   conversation continuing from its own retained turn therefore never waits
   for a newcomer that shares only its system prompt.
3. The resident request stops its prefill at the shared position and
   publishes a checkpoint there. A checkpoint already planned within 64
   tokens can serve the same purpose. Identical prompts share up to the
   leader's last prompt token or its stable boundary.
4. The waiting request holds no session. Once the checkpoint is retained, or
   the leader passes the position, finishes or is cancelled, it is admitted
   ahead of newer requests and acquires its cache as usual.

Because requests are waiting for it, that checkpoint is retained with the
priority of a conversation's stable boundary: on a full cache it replaces the
least recently used checkpoint rather than being refused as an optional copy.
Waiting is still advisory, like admission: if the checkpoint does not fit at
all or the leader is cancelled, the request prefills by itself. A request
waits at most once, and at most `--sessions - 1` requests wait at a time. With
`--sessions 1` nothing waits, because a second request is never admitted
while the first prefills.

A short retry can arrive before its checkpoint reaches disk, including while
its source still decodes or settles cancellation. If a prompt of at most 4,096
tokens has no usable prefix and a compatible publication is already queued,
admission waits for that checkpoint. The wait is bounded by the smaller of two
seconds and the estimated saved prefill time, using two seconds when no timing
sample exists. For gains below 256 tokens, the estimate uses the nearest recent
first prefill step of a cold short prompt when available; warm suffixes and later
checkpoint tails do not calibrate it. This accounts for short-prefill overhead
that large-chunk throughput underestimates. Its deadline can shorten but never
extend. Publication failure,
cancellation or expiry releases the request; expiry is checked between scheduler
work units. Parked retries reserve admission capacity within that bound. Ordinary
warm requests keep the existing cost-bounded wait policy. This does not change
disk checkpoint spacing or restore a RAM checkpoint tier.

With at most 4,096 tokens to recover, an unchanged retry can wait up to
two seconds for its exact prompt end. Larger gaps use the cost estimate.
The same limit applies when a follow-up extends a queued off-step prompt
end and only a shorter disk prefix is available. This keeps the last
tokens of the previous prompt in their original prefill pass even if a
client drops the previous reasoning. If an in-place rewind point would
still win after publication, the request takes it immediately. This includes
an off-step prompt end longer than 64 tokens with an in-place point at
most 64 tokens behind. Other requests that cannot take that slot can
still wait for the disk write.

Measured on Flash-Next with `--sessions 4` and a 3.8k-token shared system
prompt, four concurrent requests took 13.4 s with each prefilling 3.9k tokens.
Prefilling the shared prefix once and restoring it took 4.6 s, each request
then prefilling 115 tokens **(measured)**. With a 242-token shared prefix the
gain was about 1 s of 9 s, which is why short prefixes do not wait.

## What gets retained

The unit of retention is a **checkpoint**, not a conversation. A single request
can retain up to four intermediate checkpoints in addition to its branching
fallback and complete prompt. Prefill stops at those positions and captures the
whole model state before advancing. Positions lie on a 2,048-token grid spread
across the prompt; the final grid point is within 2,048 tokens of its end.
Warm continuations skip grid positions less than 2,048 tokens beyond the reused
frontier, and every request skips grid positions within 128 tokens of its end:
such a point would split the final prefill pass for a checkpoint next to the
complete prompt. Capture runs asynchronously while that session is frozen, so other
requests can continue; a single execution slot skips the extra worker. A
request whose first token is already published decodes as soon as its capture
finishes, before the next bounded prefill chunk of a peer.
Where checkpoints keep KV as pool blocks a capture is cheap, so a warm
continuation does not stop at a stable boundary within 64 tokens of its reused
frontier: a second pass over the whole context would cost more than the few
tokens such a boundary saves, and the complete prompt is captured instead.
A cold assignment, or a pool reclaim, that would reset an idle slot first
writes its live frontier to disk when no checkpoint comes within 64 tokens of
it, so that conversation's next turn does not prefill its last reply again
(Qwen27B and Flash-Next, with `--cache-disk`). The state is copied into host
arenas while no other model work runs, so the slot is released at once; when
the arenas have no room the slot is held until the writer has read it. Logs:
`event=live_frontier_captured`, `event=live_frontier_capture_refused`; without
a disk cache the frontier is dropped, logged as `event=live_frontier_dropped`.
Coincident RAM and disk boundaries share one copy. Admission
remains subject to the existing byte budget, and intermediate copies preserve
the original branching fallback. Only legacy runners retain this grid in RAM.
The component cache on disk retains prompt, learned shared-prefix and live
frontier boundaries.

A long document and the question at its end may belong to the same user
message. The next question can then diverge just before the first prompt's
stable boundary. With reuse and persistence enabled, a chat request may
keep one learned checkpoint at the preceding disk step, aligned for prefill.
This takes one shared-prefix slot. It must be more than 64 tokens before
the stable boundary and advance at least one disk step and 512 tokens
past all known boundaries (the reused, system and common prefixes).
For example, when two prompts agree for 6,446 tokens and the first stable
boundary is 6,468, the second request can reuse 6,144 tokens. The stable
boundary and the complete prompt still serve continuations and retries.

### Learned divergence points

Grid checkpoints sit at fixed positions, not where conversations actually
diverge. Agents start many conversations with the same system prompt and tool
definitions, then a different task:

```text
Conversation 1:  [ shared 4,500 tokens ][ task A, 10,000 tokens ]
grid checkpoints:       ^2,048    ^6,144    ^10,240    ^14,336
```

Only the 2,048 checkpoint lies inside the shared part, so a second
conversation would restore 2,048 tokens and prefill the other 2,450 shared
tokens again. The longer the tasks, the further the grid spreads.

The point that matters, token 4,500, is unknown until a second prompt shows
where the two differ. When a request arrives, the cache compares it with the
tokens of every retained checkpoint and live frontier of the same input
identity. A common prefix that advances at least 192 tokens beyond the
reused state can add a checkpoint. With disk persistence it can also
serve a later request after the current one has finished. Other conversations depend on it, so it is retained like a
stable boundary, not as an optional copy, and the branch-point rule below keeps
it while it is shared. From the third conversation on, every new one restores
the whole shared prefix and prefills only its own task. The component cache requires disk persistence for branch points.
It can also learn a divergence within the last 64 tokens when the shared
prefix meets the configured minimum. It skips a copy if a retained
checkpoint or independent queued write already covers the same position.
A different input identity, including different images, cannot supply it.

The runner can identify a stable prefix before a second conversation
arrives. At the default minimum of 128 tokens, that prefix is eligible
for the same disk retention as a learned divergence point. Mistral 5
reports the end of the leading system and developer instructions and
tool definitions, before the reasoning settings. Changing the effort
or the first question can therefore reuse that prefix.

Execution and retention have separate limits. `--sessions N` allocates N
mutable execution states and controls active request concurrency. A separate
pool holds **128 immutable checkpoint records**, regardless of session count.
These records allocate no extra execution states: with `--sessions 1`, several
inactive conversations can still be remembered.

This is a checkpoint limit, not a guaranteed conversation count. One history
can occupy several records, and the byte budget may bind before all 128 are
used. The server identifies related checkpoints by exact token prefixes and
matching input identities, not a client-supplied conversation ID.

When space is needed, RAM retention prefers removing:

1. A full-prompt retry copy with a stable fallback still retained.
2. An intermediate copy with a related stable continuation retained.
3. An older stable boundary covered by a newer one. A checkpoint that two
   retained conversations extend and then diverge after is the prefix they
   share, not an older turn, and never counts as covered.
4. Remaining checkpoints, oldest-used first within each priority.

Under entry pressure, an edited branch can first replace its incompatible
tail, preserving earlier shared checkpoints. Optional history/retry copies
are skipped rather than removing another prefix family's last useful copy.
Retry copies cannot displace earlier history or stable boundaries either.
An unchanged retry then restores the stable boundary and prefills only the
assistant opening, such as `<|im_start|>assistant\n<think>\n`, again. If
the prompt ends with a text-only user turn after a tool result or another user
turn, Qwen templates place the stable boundary before that turn, so the retry
prefills it too. The server logs `event=snapshot action=skipped` with that
prompt's length.
A new stable boundary can replace its own older boundary when that avoids
removing another family's last copy. Sources are rechecked before replacement
because another request may have changed the record.

The original resume point stays protected during intermediate/retry admission.
Earlier checkpoints remain best-effort: under pressure, edits and rewind may
need more prefill. Rotation beyond the actual memory or record capacity can
still lose reuse; this is not unlimited retention.

The actual selected limits are reported at startup:

```text
event=snapshot_cache_configured sessions=1 snapshot_entries=128 capacity_bytes=8589934592 automatic_bytes=8589934592 max_bytes=13958643712
```

## Invariants

These constraints are why several design choices are not preferences. Change
them deliberately or not at all.

**A checkpoint must contain the state at its exact token boundary.** Most
runners stop prefill at that boundary before capturing it. Flash-Next can
capture a text prompt's stable boundary within the final prefill pass: its
recurrent kernels retain the boundary state, convolution and PLE retain their
history, and a one-row head computes the boundary logits. Attention queries
on either side keep the grouping of separate passes. The final batch can
include up to 128 tokens beyond the normal 2,048-token chunk, so a prompt that
ends just past a chunk needs no separate tail pass; the stable boundary must be
within eleven tokens of that batch's end (an eight-token assistant suffix plus
the up to three tokens a four-token-aligned boundary falls back).
The cache reserves the full payload before enabling this capture. Disk,
image, intermediate and learned-prefix checkpoints still stop prefill at
their boundary.

**The reused frontier must be frozen before prefill.** Prefill mutates the
leased state in place, so a frontier another request might branch from has to
be captured first.

Flash-Next copies its mutable recurrent, convolution and PLE state into
private device storage at capture; the small indexer-ring, draft-residual and
kept-row regions go directly into the host payload. Committed K/V and pooled
rows remain in the live session while it appends, without a K/V copy.
A same-session rewind allocates backing blocks for only the rows it would
overwrite and copies them once for checkpoints sharing those rows. Appending
allocates no K/V backing blocks. Restore keeps the still-live prefix without
a K/V upload.
Reset leaves append-only rows intact; the first write that would overwrite
them preserves pending checkpoints. Session destruction preserves remaining
rows before releasing device buffers. Byte readers assemble a complete
payload before export. Forks copy the live prefix directly between device
buffers, including detached rows in the shared backing blocks. When both
sessions branch from a shared checkpoint, restore retains their proven shared
rows and copies only the different suffix. Equal token histories alone do not
prove identical K/V, since prefill shapes can change rounding.
A private HIP pool shared by the executor's sessions allocates and releases
snapshot storage without synchronizing peer inference streams. Each fresh
allocation commits device pages, about 4.5 ms per 111 MB on gfx1151, so a
restore into a slot whose rows other checkpoints still borrow pays that cost
for the rows it protects. A retained
Flash-Next snapshot prefers its source execution slot when
that slot is available, avoiding a full-prefix copy for a rewritten turn.
A busy source never blocks a branch into another slot; other choices use LRU.
RAM admission charges the complete payload size, except KV chunks a Qwen27B
checkpoint keeps as references to paged KV blocks (`--kv-pool-bytes`): those
stay in the device pool, and only private state, partial tails and copied
chunks are charged as RAM. The disk byte format is unchanged. Captures intended for disk complete all device
copies before prefill resumes, so disk serialization does not introduce a
background K/V transfer during inference.

**Admission is advisory, never fatal.** A refused reservation or a failed
capture is a skipped optimisation. The request must still complete.

**Eviction cannot skip a victim.** If removing an entry fails, the eviction
loop stops rather than trying the next candidate, in both tiers **(source)**.

## Limits

Independent limits can each bind first. For legacy runners, payload memory is
allocated only when captured; RAM-retained snapshots and their captures in
progress share the RAM budget. Current runners use the separate
[component-cache budgets](#component-cache-budgets).

| Limit | Default | Set by |
| --- | --- | --- |
| Retained snapshot bytes, RAM (legacy runners only) | smaller of 32 GiB and half the available host RAM | automatic, no option |
| RAM checkpoint records (legacy runners only) | 128, independent of `--sessions` | internal safety limit |
| Disk capture host arenas (component cache) | 4 GiB of pinned host memory, freed after 60 s unused | internal |
| Cache metadata (component cache) | 256 MiB plus 1/64 of the disk budget, plus what the sessions pinned | internal |
| Disk bytes | 8 GiB | `--cache-disk-bytes` |
| Paged KV pool bytes, device (Qwen27B, FP16 attention KV) | every session's full context | `--kv-pool-bytes` |

Qwen27B sessions with FP16 attention KV share one device pool of 256-token
KV blocks instead of a full-context KV allocation each; this is always on
for that policy. The pool holds every session's full context (sessions ×
context, the memory full-context sessions would hold) unless
`--kv-pool-bytes N` sizes it, smaller to
overcommit or larger to retain more checkpoint blocks. A session maps blocks
as it writes; a request is admitted once the pool holds its prompt plus
`max_tokens`, counting the blocks a continued session already maps. While the
pool is short, idle sessions the prompt does not continue return their
blocks: empty slots first, then live frontiers, oldest first (an uncovered
one is written to disk first when there is a disk cache). Otherwise admission
waits for running requests. The pool must hold one full-context session.
Flash-Next also accepts a nonzero pool size and checks that it covers a
full context. Mistral 5 uses per-session storage and requires zero.

The legacy RAM budget below applies only to legacy runners; it has no option. With a DFlash2 draft, the Qwen3.8-27B sessions pin
one prompt capture of about 400 MiB at startup, shared by every session,
reported as `slot_pinned_bytes`; the component-cache ledger keeps it charged.

Both are sampled after weights and execution states are allocated, then fixed
for the server run. Flash-Next and Qwen3.8-27B use half the available
host RAM, respecting container/cgroup limits. Inactive page cache, such as
recently read model files, counts as available because the kernel reclaims it
before failing an allocation. Dirty and writeback pages do not. 27B also clamps this to HIP's free
device memory. CPU and GPU allocations compete for the same physical RAM on
Strix Halo, so HIP's free-memory estimate alone is not enough.
For example, 44 GiB available at load gives a 22 GiB automatic RAM cache and
allows an explicit limit of up to 40 GiB, even when HIP reports more free
memory. Free CMA pages never count as available, but they do hold the 4 GiB
reserve an explicit limit leaves the host: the ceiling subtracts the larger
of `CmaFree` and 4 GiB, not both. Inside a cgroup limit the full 4 GiB
reserve still applies below that limit.
Memory that another process claims after startup is not subtracted; starting
other GPU servers first only accounts for what they hold at that moment.
The RAM payload budget excludes weights, execution states, token metadata,
disk staging and Qwen's separate CPU image-preprocessing cache (up to 128 MiB
of retained encoded/RGB vectors plus bounded metadata). It also excludes temporary
host buffers used to save checkpoints to disk; this is not a limit on total
server memory.

The 32 GiB automatic cap limits default growth on a lightly loaded machine.
It leaves room for several 27B histories: two 3.7 GB checkpoints per history
would consume about 30 GB for four conversations, before optional copies.
The 128-record safety limit bounds metadata and lookup work without requiring
more execution sessions. Neither guarantees a conversation count: roughly,
divide the byte budget by the retained checkpoint bytes per conversation.
For example, 8 GiB holds at most eight sets of two 512 MiB checkpoints, or
two sets of two 2 GiB checkpoints, before extra copies and in-flight captures.

Increasing context or sessions reduces the memory left after loading, and
with it both budgets, exactly when snapshots grow. On Flash-Next with
`--sessions 2` at 262144 context, 14.8 GB remained after loading: a 7.76 GB
automatic budget against 5.70 GB snapshots at 200k tokens, so only one deep
conversation stays retained **(measured)**. A newer conversation's stable
boundary then replaces the older one's checkpoint; only optional intermediate
and retry copies are refused. This is a hardware ratio, not a cache policy:
weights, execution states and the OS leave no more memory. To keep more deep
conversations:

- Run fewer `--sessions`: each Flash-Next session at 262144 context holds about
  6.3 GB of state that the cache can use instead.
- Add `--cache-disk` so checkpoints that leave RAM can still be restored from
  disk. Qwen27B and Flash-Next stream any size through their internal buffer.

See #343.

Snapshot size scales with retained tokens and differs sharply between models:
roughly 0.5 GB at 5k tokens on Flash-Next, and 3.7 GB at 24k tokens on
Qwen3.8-27B **(measured)**. Automatic disk staging therefore has no fixed cap:
it follows available RAM and the disk budget, so `--cache-disk` keeps 27B
checkpoints at moderate depth without an explicit limit. See #259.

RAM eviction follows the checkpoint priorities above. Disk eviction remains
global least-recently-used, without conversation or rebuild-cost awareness.

### Component-cache budgets

The component cache bounds retained points on each session. There is no
`--cache-ram-bytes` or `--cache-tail-checkpoints` option. The `reuse`
field reports which source supplied the prefix.

- `live` continues the session in place.
- `rewind` restores a retained point, including a held prompt end.
- `disk` restores a disk checkpoint through the 1 MiB staging buffer.
- `none` prefills the entire prompt.

Persistent captures of prompt ends, stable and learned shared boundaries,
idle write-back, reassignment and pool reclaim use a single disk writer.
If the runner supports lending or retaining rows, completed KV rows stay
available to the writer on the device. Private states (about 132 MB for a
Flash-Next checkpoint), partial tails and rows the runner cannot lend are
copied first into pinned host arenas of 64 MiB (a larger piece takes its own),
at most 4 GiB in all, returned when written and freed after 60 s unused. A
capture that finds no arena room is held on its session until the writer reads
it (idle write-back, reassignment) or is skipped (`event=capture_staging_refused`).
A boundary within the disk step of an earlier checkpoint is not copied at all
(`event=capture_refused reason=min_step tokens=...`), except the complete
prompt: it is written as an off-step **prompt end**
(`purpose=prompt_end`), so an unchanged retry, a discarded or cancelled answer,
or a follow-up whose client drops the generated thought can reuse the whole
prompt. A request that needs the final prompt row must resume earlier on
an exact retry. A prompt end leaves ordinary checkpoint spacing at 2,048
tokens. It is skipped when a checkpoint already holds exactly that prompt
(`capture_refused reason=covered` during capture or
`persistence_skipped reason=covered` if a peer submitted it first)
or when the request keeps a rewind point
within 64 tokens before it (`reason=min_step`), and is retired once the
conversation's next prompt end, which it prefixes, publishes
(`disk_evicted reason=superseded`), unless a slot in use still inherits chunks
from it. For a short branch the closest aligned parent longer than 64
tokens and at most 64 tokens behind the new end is kept ahead of older
leaves. This lets another branch resume there even if it arrives after
the first write finishes. Both ends count toward the same two-per-session
limit. Other ends are evicted least recently used first
(`reason=prompt_end_cap`). Each costs one private part plus the partial chunk
per short turn (about 132 MB on Flash-Next); its completed
chunks are shared with the next checkpoint. An older binary rejects these
manifests at startup and its orphan recovery removes them. The functional
checkers exempt prompt ends from the spacing gaps, as learned boundaries.

When the device can retain rows, a session can keep one retry point
in memory. It keeps the complete prompt if the request can decode
from it. A request that must run the last row can keep an aligned
stable prefix it is already writing. The retry then processes the
remaining tokens. This adds no prefill split. A held prefix within
64 tokens of the end also covers the off-step prompt write.

The writer uses the same host arenas and retained rows. Holding a
prefix leaves room for a rewind of the same size while the writer
owns those arenas. It can reclaim published copies. If space is
still tight the prefix takes the ordinary disk path.
Publication leaves the point in the existing rewind budget, even if the
write finishes before the answer. It expires on replacement, slot reset
or snapshot idle timeout. When space runs short, the least recently used
published copies yield to new captures before any queued write is
displaced. Only idle slots and the capturing slot can yield space
(`event=held_evicted`). Points whose writes failed or were
superseded can still serve retries until evicted for another rewind point
or held prompt end.

After a rewind only the restored prefix can supply retained device rows
to a later capture. The token sequence and input identity must both
match. An image replacement can preserve every placeholder token while
changing the rows after that prefix.

Cancellation after interrupted execution preserves queued captures before the
component lease resets the slot. Their observed prefix rows are read through
pinned views, which remain valid even if the execution state cannot be resumed;
no new live-state snapshot is taken. Preservation remains bounded by the existing
host snapshot arenas, and a capacity refusal can still leave the capture uncached.

The cache's host bookkeeping (index, histories, disk store and catalog,
publication scratch) is charged to a ledger that holds metadata only: 256 MiB
plus 1/64 of `--cache-disk-bytes`, plus what the sessions pinned at startup.
No cached payload competes for it. Disk staging (1 MiB plus up to 48 MiB of
device read-ahead) has its own limit.

A cache failure on the request path never fails a request: it leaves that
state uncached. Logs: `event=commit_failed` (release),
`event=capture_staging_refused`, `event=capture_refused`,
`event=persistence_refused`, `event=publication_untracked` (a written
checkpoint the index could not take; a restart finds it),
`event=live_frontier_unindexed` (the next turn restores from disk instead of
continuing in place).

Disk transfers use an internal 1 MiB pinned buffer; checkpoints of any size
stream through it. Its size did not change restore or write speed (#562), and a
larger buffer only took pinned RAM and device heap, so there is no option for
it. During writes the cache packs adjacent immutable device chunks into each
read-ahead buffer, with one completion per buffer. Lent rows keep their own
pins and transfers. Before copying, the store reports the files it needs
in write order. Verified files already on disk take no read-ahead space.
If a file disappears after verification, a supplied source can still be
read directly.

| Option | Meaning |
| --- | --- |
| `--cache-disk-bytes` | Counts referenced, temporary and orphaned files. A lower budget at startup removes temporaries and orphans, then the oldest checkpoints by creation order: use history does not survive a restart. |
| `--cache-disk DIR` | One component-cache server owns the directory at a time. A second server fails at startup with an ownership error naming the directory. Use a dedicated directory. Startup removes recognized legacy `*.kvc` and temporary `.tmp-*` files. |

The startup line `schema=component-cache-v1 event=configured` reports
`metadata_limit_bytes`, `staging_capacity_bytes`, `snapshot_capacity_bytes`
(the arena bound), `disk_capacity_bytes`, `disk_metadata_allowance_bytes`,
`disk_read_ahead_bytes` and `slot_pinned_bytes`.

## The disk tier

`--cache-disk DIR` adds a second tier that survives restarts. A checkpoint
written before a restart restored a 24,866-token prompt in 1.8 s against about
50 s for a cold prefill **(measured)**.

A Flash-Next checkpoint is thousands of files: 157K tokens are 4.45 GB in
18,672 files, mostly 256 KiB. Helper threads warm the files ahead of the
restore, which still reads, checks and copies them in order. With four helpers
hinting the files, that restore took 1.3–1.4 s with the files on disk and
0.85 s from the page cache, against 8.7–9.9 s when one thread hinted each file
in turn **(measured, NVMe under dm-crypt)**. A hint still left the reader
waiting on almost every cold 512 KiB chunk file (0.65 GB/s); eight helpers
that read each file through a small buffer, up to 64 MiB ahead of the reader,
leave it in the page cache (4.1 GB/s) **(measured, host replay of a 16K
Qwen27B checkpoint)**.

It also **learns shared-prefix boundaries** that survive restarts. A
divergence point is learned from the second conversation (see above); in one
run of the former RAM-and-disk design the disk boundary became usable from the
fifth **(measured)**. See #267.

**Disk checkpoints are spaced at least 2048 tokens apart.** A conversation
advances a few hundred tokens per turn, so writing every turn serialises, fsyncs
and retains a nearly identical snapshot. A checkpoint less than 2048 tokens past
the longest stored entry that is still a prefix of it is skipped and logged as
`min_step`; legacy runners still retain it in RAM. Otherwise (and always on
Qwen27B and Flash-Next) the device state is not copied at all, so a skipped
checkpoint costs no capture time on the request path. Learned shared-prefix boundaries are
exempt, because they sit close to a deeper entry by construction. On a
Qwen3.8-27B functional run this cut disk writes from 31 to 5 and written bytes
from 6.97 GiB to 1.37 GiB **(measured)**.

The trade-off is what a disk-only restore resumes from. After a restart, or
once RAM evicted the conversation, a request restores the nearest stored entry
and re-prefills up to 2048 tokens plus its own turn, instead of resuming
exactly at the previous frontier. Greedy output is unchanged. Sampled output can
differ from the pre-restart response, because the re-prefilled gap follows
different chunk shapes, as with any partial hit. Continuation of a live
frontier is unaffected; idle write-back (below) keeps the last turn on disk.

**Idle and stopping sessions are written back.** With the component cache
(Qwen27B, Flash-Next), a session idle for the write-back delay whose live
frontier is 64 or more tokens past every disk checkpoint of its conversation
is written to disk while other sessions run, sharing the chunk files of
checkpoints its own execution already wrote. A slot reassigned to another
conversation, and the server at shutdown, write uncovered frontiers the same
way, so a restart resumes from the last turn rather than its prompt. A write
the queue refused is retried at shutdown; a failed one keeps the frontier
live in its slot. Logs: `event=live_frontier_written_back`,
`event=live_frontier_write_back_failed`.

One accepted write covers slots with identical tokens and input identity
if it holds its slot, a host snapshot or independent copies of all rows.
At reassignment a queued regular or learned boundary can cover the last
turn within the same 64-token window as a published checkpoint. It must
match the prefix and its input identity, satisfy prefill alignment and
own all its pieces. The queue protects a write from replacement once a
slot relies on it. A failed write stops covering its peers. Idle and
shutdown write-back also skip an exact generated checkpoint already
on disk. Each execution inherits chunks only from its own branch.

**Rewind points keep a rewritten reply's turn reusable.** When a
client drops reasoning, the next prompt can diverge inside the reply.
The recurrent state cannot rewind. The previous turn's stable boundary
usually falls within the minimum disk step of an earlier checkpoint.
Without a rewind point, restoring that checkpoint can mean processing
the same tokens again on every turn.

A request asks to keep a rewind point when it restores one or when its
prompt matches an idle frontier through the stable boundary but omits
or changes part of the reply. Committing a live slot marks it even if
the point did not fit.

A continuation inherits that decision from any idle live slot tied
at the selected length with the same tokens and input identity. The
selected slot continues with its own state. Without a disk, a request
can also keep its stable boundary without a prior rewrite.

To keep the point, prefill stops at the request's aligned stable
boundary. The adapter retains complete KV rows on device in the slot's
own blocks. The snapshot arenas store host copies of private states,
partial tails and rows the adapter cannot retain.

Points and their queued writes share a quarter of the snapshot arenas.
Reserve whole arenas including page padding before copying. A replacement
gets credit only for arenas the older point can return. A disk reader
can keep those arenas in use. The older point stays until the new one is
admitted and copied. If replacement fails, the cache still attempts an
ordinary disk capture when persistence and spacing allow it.

When a rewind point copies all its rows to host memory, pending disk
writes that already read the same slot can share those copies. Each
observed range must be covered in full. This takes no extra arenas,
and each reader keeps the point's charge until it releases its copy.
Any unshared rows still follow the ordinary preservation path before
a reset or rewind.

A later prompt that diverges past the point can restore it into the
same slot. It remaps retained rows and copies back host pieces without
a disk read. The point holds the same state as a disk checkpoint at that
boundary and lends no mutable slot storage.
A rewind wins over an equally deep disk checkpoint and loses to a deeper live
frontier. The slot then starts a new execution branch, so queued writes of
the abandoned frontier never become its lineage. Clients that replay replies
verbatim never take a point and pay nothing. A stable boundary within 64
tokens of the reused one is still not a stop (`kNearbyStableTokens`), and
the first rewritten turn of a conversation, which reveals the client, still
restores from disk.

The point goes to disk (not limited by the disk step, shared ancestor chunks
reused, and like a reassignment snapshot never replaced under queue pressure)
before its slot is reset: reassignment, row reclaim, a failed or
cancelled request, a disk restore into the slot. Idle write-back and
reassignment write a marked conversation's rewind point instead of its live
frontier, which no later prompt continues. A boundary the disk step allows
goes to disk at capture as well. A write that fails, is superseded, or is
published and later evicted leaves the point to be written again: only a
pending job or a checkpoint covering it counts.

After five minutes idle (and never before the idle write-back delay), a point
is released once its exact boundary has a published disk checkpoint. A nearby
checkpoint or queued write does not suffice: an uncovered boundary is queued
for publication first, bypassing disk spacing if necessary. Idle write-back
and release maintenance share one submitted write per point per committed turn.
Refusals before submission leave that allowance available. Submitted writes
that fail, become untracked or are immediately evicted consume the allowance;
the point stays until a later turn enables another attempt. Shutdown bypasses
this idle limit and retries an uncovered point. Release observes
no active or queued requests under the submit lock, then does maintenance
without that lock; newly arriving requests are admitted afterwards. It waits
for writers to drop the point's arenas. Points with `persist=false` or on
slots whose rows were reclaimed are not released by this sweep; their memory
remains bounded by the rewind budget.
Continuous traffic can therefore postpone release beyond five minutes;
maintenance retries at the existing idle probe cadence (normally five seconds).
Its host arenas return to the pool for the existing idle trim; the slot keeps
its ordinary KV rows and live frontier. Releasing a current point marks its
reply frontier as dead for persistence, so idle, reassignment and shutdown do
not write that reply instead. A later turn can still continue the live frontier
or restore from disk; committing a new turn clears the dead-frontier mark. Logs: `event=rewind_captured`,
`event=rewind_refused` (`reason=host_cap`, `arena_budget` or a snapshot-arena
refusal),
`event=rewind_restored`, `event=restore_failed source=rewind`,
`event=rewind_persisted`, `event=rewind_persist_deferred` (the persistence
queue refused the write; an idle write is not retried for 30 seconds),
`event=rewind_persist_failed`, and `event=acquire reuse=rewind`.
`event=acquire` also reports `prompt_tokens`, `live_agreed`, the longest
agreement of the prompt with any slot's live frontier, and `whole_prompt`
(0 when the request may not reuse a state of its whole prompt, such as a
dynamic abliteration request whose last prompt token must run). It measures only that
agreement: a reuse below it can come from a changed client history, a missing
checkpoint, a different input identity or an unavailable slot.

The persistence queue has room for two batches of writes per session
(prompt boundary, prompt end and generated frontier), with a minimum of
eight jobs including the active write. This allows slots to be reused
while the previous batch drains. When combining pending writes along a
prefix, a learned prefix or off-step prompt end cannot take the place of
the first ordinary spacing checkpoint. Persistence remains best effort.

A full persistence queue admits a new checkpoint by superseding the oldest
replaceable pending one. Active and kept jobs stay in place. While a request
waits for a checkpoint, neither queue pressure nor a longer prompt can
replace it. Cancelling, timing out or releasing the last waiter ends this
protection. Component-cache sources pin no ledger bytes, so admission depends
on finding a replaceable job. Awaited writes get the same bounded priority
as learned boundaries. A write holding an exclusive slot can go first
when the slot has no outstanding row loans. After such a jump, the oldest
job runs next. Host snapshots and retained rows keep their priority. A
write can yield to a busy model for up to 500 ms from admission.
Time spent behind earlier writes counts toward that interval because
the queued checkpoint already holds its sources.

A request can restore a queued checkpoint directly while its pieces are
available (`event=rewind_restored point=queued`). A restore takes ownership
of immutable device rows before using them in another slot. Without a
restore, the writer can release those rows as soon as it finishes reading
them. A checkpoint that inherits rows from disk or reads a held slot still
needs publication.

Snapshot arenas can fill up before the queue does. A new disk capture can
displace the oldest eligible write whose arenas alone cover the shortfall.
A deeper write on the same branch must cover its tokens. Replacing a regular
prompt boundary also requires another regular boundary on that branch.
An off-step prompt end alone can leave a retry without the stable prefix
it needs after a restart. Each displacement logs `event=disk_displaced`.
When both a regular boundary and a learned shared prefix cover a slot on
reset, the cache protects the regular boundary first. A newer group can
then use the older shared prefix's space if the displacement rules allow.
Concurrent captures of the same learned boundary share a write when the
tokens and input identity match and the pending copy can restore peers
independently of the source slot.

Successive captures from the same uninterrupted execution reuse file IDs
for complete chunks of a queued prefix. Restoring from a memory checkpoint
starts a new execution. It may also reuse complete chunks through that
exact checkpoint while its write is pending or after publication. Two
executions restored from the same point use separate files past it, even
for identical prompt tokens. Each job keeps its own sources. The writer
verifies existing files or writes its own bytes if a file is absent.
Private state and partial tails always get separate files.

The writer requests read-ahead for inherited files that need a checksum.
It uses the existing publication limits on open files and bytes, before
any writes. It still checks each file in order, using one staging piece,
and drops clean pages after the read. A file larger than the window is
checked on its own. The OS may decline any read-ahead request.

In `event=published`, `payload_bytes`
includes shared files and `source_bytes` counts bytes consumed from this
job's sources. The writer synchronizes all new payloads before the
first rename. Each participant opens one file at a time, up to 128
open payloads including the writer. The writer alone changes the
directory entries and registers the manifest. `fsync_ms` measures wall
time in the sync phases, including the helpers, reopening files, dropping
their clean pages and closing them. `filesystem_ms` counts the other
timed file operations. Neither includes waits for a device transfer.

**Disk metadata allowance.** The v2 manifest fits the token list, component
headers, 32-byte payload references and checksum in 16 MiB per checkpoint.
The available space determines how many references fit.
Every disk checkpoint keeps its whole token list
and chunk references in host memory, so one long conversation's checkpoints
grow quadratically with its length. Their share of the metadata ledger is
bounded by `max(--cache-disk-bytes / 64, 16 MiB)` (1.56 GiB for 100 GiB),
leaving the 256 MiB base for the index, histories and queued writes. Once a
publication takes the tracked disk metadata over that allowance, the
persistence writer retires least recently used disk checkpoints, one per hold
of the cache lock and at most 16 per publication, until it is an eighth below
the allowance. The lock covers only taking the victim out of the catalog,
index and store lookup; its unlinks and directory syncs run after the lock is
released (under the store's I/O lock), so a running decode's capture checks
never wait for retirement I/O. Startup
does the same to recovered checkpoints after orphan reclamation. Retirement
is advisory: a failure is logged and nothing else changes. Without it a full
ledger refused every later publication and commit (upstream #1471, adapted
to the LRU catalog).

Disk entries are evicted by global LRU on last access, so one active run whose
checkpoints are all recent will displace every other conversation in age order
**(measured)**. See #275.

## What invalidates reuse

Anything that changes the token prefix. In practice:

- **Tool definitions** — adding, removing or reordering changes the prompt head
  and invalidates everything after it.
- **System prompt** — including anything volatile inside it, such as a
  timestamp or a working directory.
- **Response schema** — `response_format` is rendered into the prompt.
- **Images** — changing, removing or moving an earlier image invalidates
  checkpoints after it. Appending a new one does not.
- **Reasoning the client cannot replay** — thinking is on by default for Qwen
  and `reasoning_content` is not part of the OpenAI schema, so an ordinary
  client omits it when sending the conversation back. Gufo retains each turn's
  boundary before the assistant opening, so the next turn can reuse the prior
  history and process the rewritten assistant plus new input. That boundary
  must be saved on warm hits too; retaining only the old resume point caused
  cache reuse to stop advancing for the rest of the session. See #335. On
  Qwen27B and Flash-Next that boundary is a rewind point on the slot (see
  [the disk tier](#the-disk-tier)), so it is kept even within the disk step.

These do **not** invalidate reuse **(measured)**: changing `temperature`,
`top_p`, `seed`, `max_tokens`, penalties or `stop` between turns; streaming
versus not, which reuse identically and interoperate within one conversation.

`cache_prompt: false` on `/v1/chat/completions`, `/v1/responses`,
`/v1/completions` or `/completion` bypasses lookup for a single request. The
result can still populate the cache. `null` keeps the default, `true`.

`cache_persist: false` on the same endpoints keeps one request's checkpoints
in RAM only: nothing it captures is written or staged for the disk tier, so
they are lost on eviction or restart. It still reads disk checkpoints, and it
does not stop a later request without the flag from persisting the same
prefix. `null` keeps the default, `true`. Responses echo the applied value as
a top-level `cache_persist`; see [the server guide](SERVER.md).

## Observing it

| Log line | Meaning |
| --- | --- |
| `event=snapshot_cache_configured` | legacy runners: retained RAM capacity at startup, with the automatic budget |
| `schema=component-cache-v1 event=configured` | Metadata limit, staging, capture-arena and disk budgets at startup |
| `schema=component-cache-v1 event=capture_staging_refused` | Staging ran out of room or the copy failed. With `held_write=true`, a capacity failure can fall back to holding the session for the writer. A copy failure still aborts the capture. |
| `event=commit_failed` | a cache failure at request release; the request succeeds and its state is not cached |
| `schema=component-cache-v1 event=publication_untracked` | a checkpoint was written but the index could not take it; it is found again at restart |
| `schema=component-cache-v1 event=live_frontier_unindexed` | a finished request's live frontier could not be indexed; its next turn restores from disk |
| `schema=component-cache-v1 event=disk_evicted reason=budget` | Flash-Next: startup removed the oldest checkpoints (creation order) to fit a lowered `--cache-disk-bytes` |
| `schema=component-cache-v1 event=disk_evicted reason=lru` | A publication evicted the least recently used checkpoint to stay within `--cache-disk-bytes`. The log records its `checkpoint_id`, `tokens`, `payload_bytes`, the store's `managed_bytes` afterwards against `capacity_bytes`, and the incoming checkpoint's `for_tokens` |
| `schema=component-cache-v1 event=disk_evicted reason=superseded` | An off-step prompt end was retired because the conversation's next prompt end, which it prefixes (`for_tokens`), published; `checkpoint_id`, `tokens`, `payload_bytes`. `reason=prompt_end_cap` enforces two per session, preferring the closest usable parent of a short branch over older leaves |
| `schema=component-cache-v1 event=persistence_skipped` | A capture was not queued for disk: `reason` `disk_step` (another checkpoint landed within its step first), `pending_full` (every pending-write slot taken) or `queue_refused` (the persistence queue declined it); with `tokens` and `purpose` |
| `schema=component-cache-v1 event=disk_evicted reason=metadata` | The cache retired a disk checkpoint to stay within the metadata allowance. The log records its `checkpoint_id`, `tokens`, `payload_bytes`, and the catalog's `metadata_bytes` against `allowance_bytes`. At startup one summary line reports `entries` retired |
| `schema=component-cache-v1 event=disk_metadata_fit_failed` | Retiring checkpoints for the metadata allowance failed (`reason`); they stay, and serving continues |
| `schema=component-cache-v1 event=disk_over_metadata_allowance` | Warning at startup: recovered disk metadata still exceeds the allowance (for example, pinned or busy entries); later publications retire more |
| `schema=component-cache-v1 event=disk_over_budget` | Flash-Next: the directory still exceeds `--cache-disk-bytes` after startup reclamation and eviction; publication is refused until it fits |
| `schema=component-cache-v1 event=published` | A checkpoint finished disk publication; `checkpoint_id` identifies the capture, `tokens` its boundary, and `purpose` is `prompt`, `generated`, `grid`, `learned` or `prompt_end`. Learned shared-prefix checkpoints and off-step prompt ends bypass ordinary disk spacing and do not anchor it. Older logs without `purpose` are treated as non-learned by the spacing checker. |
| `schema=component-cache-v1 event=capture_refused reason=min_step` | A planned capture was skipped before copying because a compatible published or queued checkpoint anchors the disk spacing; `tokens` identifies the requested boundary. Learned captures and the complete prompt (written as a prompt end) are exempt. `reason=covered`: the complete prompt was not captured because a published or queued checkpoint holds exactly it |
| `schema=component-cache-v1 event=rewind_captured` / `rewind_restored` / `rewind_persisted` | A request kept its stable boundary on its slot (`host_bytes`, `device_bytes`, `shared_pieces` reused from the slot's previous point), a rewritten reply's next turn restored it in place, or it was queued for disk before a reset (`reason`) |
| `schema=component-cache-v1 event=rewind_released reason=idle` | an idle point has exact published disk coverage and no writer holding its arenas; `host_bytes` is its released host payload and `idle_s` the conversation's idle age. The arenas become eligible for the existing idle trim. |
| `schema=component-cache-v1 event=rewind_refused` | the rewind point did not fit the rewind share of the snapshot arenas (`reason=host_cap` for its payload, `arena_budget` for the arenas all points and their queued writes occupy) or the arenas refused it; the boundary takes the ordinary disk capture |
| `schema=component-cache-v1 event=persistence_refused reason=min_step` | A captured checkpoint is too close to an existing publication; includes `checkpoint_id` and `tokens` |
| `event=snapshot action=removed reason=entry_capacity` | a retained prefix was evicted because every entry was taken |
| `event=snapshot action=skipped reason=entry_capacity` | no checkpoint record could be replaced safely for this capture |
| `event=snapshot action=skipped reason=byte_capacity` | legacy runners: a checkpoint did not fit the RAM budget |
| `event=disk_cache action=removed reason=lru` | legacy runners: a disk entry was evicted to stay inside `--cache-disk-bytes` |
| `event=disk_cache action=skipped reason=staging_capacity` | legacy runners: a checkpoint exceeded the disk staging budget and was never written |
| `event=disk_cache action=skipped reason=min_step` | a checkpoint was less than 2048 tokens past a stored prefix; RAM still retains it |

Per-request outcomes appear in the completion log and in `usage.gufo`:
`cache_hit`, `cache_miss_reason`, `cache_common_prefix_tokens`,
`cache_checkpoint_tokens`, `cache_restore_bytes`, `cache_restore_ms`,
`shared_prefix_wait_ms` (time spent waiting for a concurrent request, part of
`queue_ms`), plus
`prompt_n` (newly processed) and `cache_n` (reused) in the llama.cpp-compatible
`timings` object. Miss reasons are `no_checkpoint`, `prefix_changed`,
`input_changed` and `disabled`. Flash-Next reports `no_checkpoint` when no
stored prompt shares a token with the request and `no_compatible_boundary`
when one does but no restorable boundary covers it;
`cache_common_prefix_tokens` is then the longest agreement and
`cache_checkpoint_tokens` the deepest compatible boundary.

Flash-Next also reports `usage.gufo.component_cache.captured_checkpoint_ids`.
Match these request-local IDs to `checkpoint_id` in publication/refusal logs:
an earlier request's asynchronous write may finish after the current response.
IDs belong to one server lifetime; correlate each restart separately.

Reading them:

- `cache_n` growing turn over turn while `prompt_n` stays flat is healthy
  reuse.
- Concurrent requests with a shared prefix: one has `shared_prefix_wait_ms`
  zero and prefills the prefix; the others wait, then report the prefix in
  `cache_n` and only their own tail in `prompt_n`. With `--log-level debug`,
  `event=shared_prefix_wait` and `event=shared_prefix_ready` name the leader
  and position.
- `cache_n` **pinned** at the same value while `prompt_n` grows every turn is a
  checkpoint that stopped advancing. See #335.
- A large `cache_common_prefix_tokens` on a miss means a long prefix agreed and
  could not be resumed from: a mid-history edit, or an evicted checkpoint.

## Verifying changes

- `tests/functional/` covers rotation through independent conversations, a long
  history interrupted by tiny side requests, edits/rewind, advancing boundaries,
  cancellation and disk restart. Uncached controls check the answers; CPU tests
  exercise byte and record pressure without loading models.
- `tests/functional/continuation.py` covers cancellation, reasoning replay,
  images and restart persistence against a live server. After a restart,
  greedy and exact restores must reproduce their output; sampled restores may
  re-prefill less than one disk step.
- `tests/functional/cache_disk_spacing.py`, part of the `cache` suite, checks
  disk checkpoint spacing for a growing conversation, the restore after
  restart, and that a learned branch boundary is still written.
- `tests/functional/cache_concurrency.py` (`cache-concurrency`) sends
  identical prompts, shared-system fan-out with short and long tasks, short or
  no shared prefixes, a retained conversation beside a newcomer and a
  cancelled leader at once, checking waits, prefill work and uncached answers.
  `tests/cli/text_generation_scheduler_test.cpp` covers the same cases, plus
  runners without snapshots, without loading a model.
- `tests/cli/component_text_cache_test.cpp` and
  `tests/cli/text_model_runner_test.cpp` cover slot reuse, snapshot admission
  and disk restoration without loading a model.

## Known gaps

Tracked under #336, with the upstream reports #331, #335, #259, #267, #275,
#300 and #318.
