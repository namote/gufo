# OpenAI-Compatible Server

Status: implemented subset, 2026-09-25

## Purpose

The server exposes a focused OpenAI-compatible API while keeping inference,
scheduling, and device execution in the C++ process. Compatibility is a
versioned contract: supported fields behave as documented, and unsupported
fields return explicit errors.

Chat Completions is the main API, including streaming, images and tools.
Responses supports text, images and function tools with optional streaming.
Anthropic Messages supports text, images and custom tools.
The reference protocols are:

- https://developers.openai.com/api/reference/resources/responses/methods/create/
- https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/
- https://developers.openai.com/api/reference/resources/models/methods/list/
- https://platform.claude.com/docs/en/api/handling-stop-reasons
- https://developers.openai.com/api/docs/guides/streaming-responses

The local server does not need to reproduce OpenAI-hosted storage, billing,
organization, or account behavior.

The only supported production platform is Linux x86-64 on Strix Halo.

## Implementation

The C++20 runtime uses bounded HTTP/1.1 requests, one connection worker per
request, and a separate inference scheduler. Connections close after each
response. Chat Completions and Responses support Server-Sent Events; socket closure
propagates cancellation to the scheduler. JSON parsing rejects duplicate keys,
invalid numbers and nesting beyond 128 containers.

Python may be used for development tools and API conformance tests, but it must
not be required to serve requests.

## Single Executable and Model Configuration

The deployed product is one `gufo` executable. Supported model graphs,
tokenizers and HIP kernels are compiled into it.

The executable provides subcommands rather than separate inference binaries:

```text
gufo serve
gufo chat
gufo prompt
gufo video
gufo transcribe
```

`chat` and `prompt` are transport adapters over the same scheduler and may
either load the runtime directly or connect to a running server. `video`
executes the direct MiniMax H3 route used by the asynchronous video worker.
`transcribe` executes the native Qwen3-ASR-1.7B route used by the synchronous
audio transcription endpoint.
Their detailed contracts are defined in [Command-Line Interface](CLI.md) and
[MiniMax H3 upstream contract](models/minimax-h3/QUALITY.md).

### HIP execution

Qwen HTTP requests share one immutable `QwenGpuModel` containing the mapped
weights and tokenizer. Each request leases a preallocated `QwenGpuExecutor`
with independent KV, recurrent, graph, activation, and logit state.
`--sessions N` controls the bounded execution session pool, not the number of
remembered conversations. Checkpoints have separate entry and memory limits;
see [KV cache](KV-CACHE.md#limits). The scheduler batches ready
requests when the model runner supports their execution mode.

Text serving defaults match llama.cpp for context and generation length:

| Setting | Default |
| --- | --- |
| `--context` | `0`: native context from model metadata, per session |
| `--enable-yarn` | Off; Flash-Next requires it for `--context` above 262144 |
| `--kv-cache-type` | `kvarn-k4v2` on Qwen3.8-27B, `fp16` on Flash-Next and Mistral 5 Nano |
| `--recurrent-state` | `fp32`; Qwen3.8-27B takes `fp16` and `bf16`, Flash-Next `fp16` |
| `--hc-mode` | `fp16`; Flash-Next only |
| `--ngram-table` | Off: the model file's own PLE n-gram table; Qwen4/Flash-Next only |
| `--max-tokens` | `-1`: until EOS or remaining context is exhausted |
| `--sessions` | `1` |
| Thinking / reasoning effort | Enabled; Qwen `xhigh` |

`--kv-cache-type fp16|kvarn-k4v2|kvarn-k4v4|kvarn-k6v6|kvarn-k8v8` selects attention KV storage; a
model takes an explicit value only when it stores KV that way. Qwen3.8-27B
defaults to `kvarn-k4v2` and serves the KVarN values: the prefix cache and disk checkpoints keep the
quantized group records and only the valid FP16 sink and tail rows (layout
versions 5 and 6; checkpoints of the earlier 3 and 4 are refused), and `--kv-pool-bytes` holds about 4.9 (k4v2) or
3.7 (k4v4) times the FP16 tokens. Flash-Next defaults to FP16 KV and also accepts
`kvarn-k4v4`, `kvarn-k6v6` and `kvarn-k8v8`. The 8-bit format stores one unsigned code per channel of each quantized key and value. The sink, recent rows and MTP attention KV retain FP16. With `--kv-pool-bytes 0`, each session allocates its own full-context KV.
The type is part of the Qwen
continuation identity (`kv_storage=` and the state ABI), so checkpoints made
with one KV type are never restored into another.

[Mistral 5 Nano](../README.md#mistral-5-nano-preview) also accepts
`kvarn-k4v4`, `kvarn-k6v6` and `kvarn-k8v8`. Each session has its own KV
storage. Leave `--kv-pool-bytes` at zero. The first 128 tokens and the
unfinished group remain in FP16, as do the indexer and MTP caches. The
checkpoint identity includes the KV type, whether MTP is enabled and
the maximum draft length.

`--recurrent-state fp32|fp16|bf16` selects how the GDN/DeltaNet recurrent
state is stored; the arithmetic stays FP32. `fp16` widens the state on load
and rounds it once per pass on store (once per 8-row segment of a wide
Flash-Next verification), saturated to the finite FP16 range, and
halves the state (96 MiB less per Qwen3.8-27B session, 108 to 54 MiB per
Flash-Next session; checkpoints and rewind points shrink the same way). `bf16`
is the rejected #138 route and Qwen3.8-27B only. The default stays `fp32` until the quality pass. The storage is part
of the continuation identity (`recurrent_storage=`, the state ABI and the
recurrent component's layout version: FP32 1, BF16 2, FP16 3), so a checkpoint
of one storage is a cache miss for another. Flash-Next records it as
`recurrent_state=` in the disk identity, a `+fp16-recurrent` state ABI,
recurrent component layout version 2 and snapshot payload version 20; FP32
keeps payload version 19 and its earlier identity, so existing checkpoints
stay valid. Because FP16 rounds per pass, a checkpoint restore plus suffix or
an MTP verification is not bit-equal to a cold single pass. Quality
tools: `qwen27b_state_compare` (tests/models/qwen27b/state_compare.cpp) and
`qwen4exp_gpu_probe --state-compare` (tests/models/qwen4exp/gpu_probe.cpp).

Qwen chat prompts are bounded by the session context, not a fixed size: the
rendered template may use up to 128 bytes per context token (at least 1 MiB).

Clients can set a positive `max_tokens` / `max_completion_tokens` (Chat
Completions) or `max_output_tokens` (Responses). These include reasoning tokens.
Omitting the field uses the server default. A response cannot exceed remaining
context; exhaustion reports `length` or `incomplete`, without discarding earlier
conversation tokens. Reduce `--context` or `--sessions` if their state exceeds
available memory.

Text sampling follows each model's recommended defaults in `serve`, `prompt`
and `chat`. Explicit request values override explicit server options, which
otherwise inherit the effective thinking preset. Null request values inherit
where supported; explicit zero values, including `top_p: 0`, are preserved.
The startup sampling log reports server defaults; requests can override each
setting independently, including when changing thinking mode.

| Model / mode | Temperature | Top-p | Top-k | Presence penalty |
| --- | --- | --- | --- | --- |
| Qwen3.8 27B / Flash-Next, thinking | 1.0 | 0.95 | 20 | 0 |
| Qwen3.8 27B / Flash-Next, thinking off | 0.7 | 0.8 | 20 | 1.5 |

Min-p and frequency penalty default to zero; repetition penalty is 1.0.
AR and DFlash2/MTP use the same target defaults.
Use `--temperature 0` or request `"temperature": 0` for greedy
output; `bench` remains greedy by default. Audio and image generation retain
their own settings.
Use `--think off` or request `"reasoning_effort": "none"` to disable thinking.
The [functional suite](../tests/functional/README.md) with
`--suite sampling-defaults --sampling-preset qwen38` compares omitted and
explicit settings, including C2 replay.

Sources: [Qwen27B](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices),
[Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices).
Neutral penalties and disabled unspecified filters are Gufo defaults.

```sh
nix build

./result/bin/gufo serve \
  --host 127.0.0.1 \
  --port 8080 \
  --sessions 1 \
  llm \
  --model models/qwen.gguf \
  --context 4096
```

Cancellation preserves successfully executed state for continuation; failed
model operations invalidate mutable state. Model replacement is transactional,
so active requests retain their original model until their lease ends.
Generation responses include:

```text
Server-Timing: ttft;dur=<milliseconds>, inter_token;dur=<milliseconds>
```

When `stream_options.include_usage` is enabled, the terminal Chat Completions
usage chunk also includes a namespaced `usage.gufo` object. It reports
privacy-safe scheduler and stage metrics used by
`tools/serving/gufo-serving-bench.py`: queue, prefill, decode, TTFT and ITL timing;
actual prefill work; cache use; logical concurrency; physical execution width;
and the executed plan. Prompts, generated text, local paths, request IDs, and
token IDs are excluded.

Qwen3.8-Flash-Next uses the same scheduler, with independent recurrent, KV,
indexer, sampling and MTP state per session. Prefix snapshots retain complete
state; `--cache-disk` adds restart-safe reuse. MTP draft length adapts within the
configured ceiling. Sampled MTP proposals use p/q acceptance and residual
correction; greedy verification follows target argmax. Draft and verification
work can batch across ready requests. See the
[Flash-Next benchmark and quality contract](models/qwen3.8-flash-next/BENCHMARKS.md).
Flash-Next's native context is 262144. `--context` above it requires
`--enable-yarn`, which enables static YaRN with factor context / 262144; the
server refuses to start without the flag, and the flag is an error at or below
262144. The factor applies to every request, including short ones; see the
[measurements](https://github.com/gufo-org/gufo/pull/350#issuecomment-6323981940),
the
[opt-in proposal](https://github.com/gufo-org/gufo/pull/350#issuecomment-6323982386),
the
[accuracy check](https://github.com/gufo-org/gufo/pull/350#issuecomment-6234093998)
and [Qwen3.8 Flash-Next](models/qwen3.8-flash-next/README.md) for the memory
cost.

For Flash-Next and Qwen4 35B-A3B, `--speculative mtp --mtp-model PATH
--mtp-vocab full` scores every generation token on each neural draft step.
The default `adaptive` mode can use a 98,304-row prefix, special tokens
and a table of tokens seen in the request. It returns to the full head when
the request introduces unfamiliar tokens in quick succession. Full mode
skips the sketch and per-session table. On supported EXL3 and Q8_0 heads
it can pack a Q4_K copy of all rows for draft scoring (341 MiB on c03).
Selection excludes padding. The target still verifies with its original
weights and full vocabulary. The two modes use separate continuation
cache identities.

Check `event=mtp_vocab` at startup for the mode and generation vocabulary
size. `full_copy=q4_k` means the copy was built. If memory admission later
logs `event=draft_head_copy_released`, drafts use the original head and
keep full coverage. Prompt lookup and the draft length policy remain
independent of the vocabulary setting. With adaptive greedy decoding,
concurrent proposals share the target's decode tile. The server can
shorten chains or split passes as more requests become active.

`--speculative dflash2 --dflash-model PATH` loads a matching DFlash2 GGUF
or safetensors drafter. For the
[Flash-Next drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF),
add `--dflash-tap hc-mean --draft-tokens 7`. It reads the mean of the
target residual streams after each tapped layer. The Qwen4 35B-A3B
drafter uses the default `--dflash-tap next-input`, the following block's
mixed input. Choose the feature the drafter was trained on. Neither file
format identifies it. The log reports `event=dflash_tap`, and changing
the selection separates disk cache entries.

For `--context 524288 --enable-yarn`, the target applies YaRN ×2.
The Flash-Next drafter keeps its original RoPE frequencies and 2,048-token
attention window. Its positions advance with the target. Extension requires
sliding attention in every draft layer and enough native context for the
window plus a complete block. The target verifies each proposal, including
beyond the drafter's native 262,144 tokens.

Adaptive DFlash2 on Flash-Next and Qwen4 35B-A3B budgets greedy requests
together. Each target pass fits one decode tile, including the first token
of each request and any prompt copies. When the tile cannot hold one draft
per request, the engine tries smaller groups. After a rejection it can
temporarily serve all requests together without proposals. A single
request can therefore see a mix of speculative and ordinary steps.
`usage.gufo.physical_execution_width` is the largest number of requests
that shared a target pass during that reply.

`--ngram-table PATH` reads the per-layer-embedding n-gram table of Qwen4
(and Flash-Next) from the original release's BF16 safetensors instead of the
model file, whose UD GGUF stores it as IQ4_NL. `PATH` is the release's
`model.safetensors.index.json`, one of its shard files (the index beside it is
used) or their directory; a single `model.safetensors` without an index also
works. The table is the model's own tensor
`model.language_model.layers.<ple layer>.ple.ple_embedding.ngram_embedding`,
as one `.weight` or as `.shard_0.weight`, `.shard_1.weight`, ... stacked in
order; only the files holding it need to be present (about 41 GB for Qwen4).
The server refuses to start when a shard is missing, truncated, not BF16, or
when the stacked table is narrower or wider than the model's PLE head or
holds fewer rows than its hash heads address (padding rows past them, as in
Qwen4's 160,003,584-row table, are accepted). Rows are
read on demand with direct I/O like the built-in table, so the table does not
occupy memory. The startup log reports `event=ngram_table`. Continuation
identity includes it (`ngram_table=safetensors-bf16`), and with `--cache-disk`
the model fingerprint also covers each table file's path, size and
modification time (hashing their bytes would read the whole release at every
start), so replacing or touching them only starts a cold cache.

`--hc-mode fp16|q8|q8-calibrated` selects how Flash-Next's hyper-connection
mixers compute their down/up projections. `fp16` (default) keeps the stored F16
weights. `q8` rounds them to Q8_0 at load without calibration (native EXL3
packs; GGUF mixers stay as stored). `q8-calibrated`
reads only the calibrated `hc_q8/` and `hc_q8.json` sidecar in the model
directory; when it is missing or does not validate, the server refuses to
start instead of switching mode. `fp16` and `q8` never read the sidecar, even
when it is present. The Q8 modes read about half the HC bytes per token, so
they decode faster (HC was 3.42 ms of each decode token in the 2026-11-07
profile with Q8 weights), at some cost in accuracy (`q8` more than
`q8-calibrated`). Other models refuse the option. The startup log
(`event=hc_mode`) and `GET /props` report the mode, and the continuation
identity includes it (`hc_mode=`), so states computed in one mode are never
restored into another.

Each model chooses its prefill chunk. `--prefill-chunk` limits prompt work
between active decode rounds (default 512 tokens) without changing a lone
request's kernel policy. After a chunk that took at least 10 ms, decoders
keep running until they have used as much time as the chunk (at most 1 s).
An ongoing reply and a long incoming prompt can each run at roughly half
their solo speed during overlap. A different short prompt waiting for its
priority turn ends the decoders' share early.

The server log's `decode_tps` uses time spent decoding that request. Time
spent prefilling another request is excluded. To diagnose pauses in a
Chat Completions stream, request `stream_options.include_usage` and check
`usage.gufo.mean_inter_token_ms` and `max_inter_token_ms`. These measure
gaps at the server. Compare them with event arrival times at the client.
The incoming request's `usage.gufo.active_decode_prefill_chunks` counts
the chunks it processed alongside active decoders.

Qwen image requests reuse decoded and resized RGB pixels using a fast lookup
hash and exact encoded-byte comparison under the preprocessing version and
whether the `low` dimension bound applies. `high`, `original`, and `auto` share
entries. Each loaded Qwen runner retains up to 128 MiB of encoded bytes and
resized pixel vectors combined, evicting least-recently-used images; entry
metadata is also bounded. `cache_prompt: false` bypasses this reuse as well as
continuation reuse.
Requests share immutable buffers, so eviction does not invalidate an in-flight
request. This CPU cache is separate from the snapshot budget below and is not
written to disk. A resized 1920×1080 screenshot takes about 6 MiB of RGB storage,
plus its encoded bytes. The compressible test screenshots fit 21 entries in
this budget; larger encoded files reduce that count. Warm history still pays
for prompt rendering, tokenization and the existing pixel/position identity
hash; a new screenshot still needs vision encoding and prefill. Debug logs
expose `event=image_cache` with whether reuse is enabled, entries, retained
pixel/encoded bytes, hits, misses and evictions.

Qwen27B, Flash-Next and Mistral 5 Nano can reuse a live session or a
retained rewind or retry point. With `--cache-disk`, a request can also
restore a persistent checkpoint after a server restart. Disk captures
stage private state and partial tails in pinned host arenas (at most
4 GiB, freed after 60 s unused). The writer can read completed KV rows
directly from runners that lend or retain them. Mistral 5 lends complete
chunks of its attention, indexer and MTP caches. A cache failure on the
request path leaves that state uncached and never fails the request. See
[KV-CACHE.md](KV-CACHE.md#component-cache-budgets).
Qwen27B sessions (FP16 rows or KVarN group records) map 256-token blocks from one device
pool as they write; there is no switch to turn this off. The pool holds every
session's full context unless `--kv-pool-bytes N` sizes it (0, the default,
keeps that size); admission waits while it cannot hold a request.
Checkpoint payloads are allocated only when captured. Under pressure, optional
copies give way before another conversation's last useful checkpoint.

Qwen27B uses component-cache slots in both AR and DFlash2 modes. A checkpoint
includes target KV and recurrent state, image-prefix identity, sampled frontier
and pending output tokens. DFlash2 also retains its independently positioned
ring KV, pending target features and draft controller state. Completed prefill
steps can be retained after cancellation. MTP is unsupported on Qwen27B.

Prompt reuse is enabled by default; how the cache finds, retains and
evicts that state is described in [the KV cache](KV-CACHE.md).
`cache_prompt: false` on
`/v1/chat/completions`, `/v1/responses`, `/v1/completions` or `/completion`
bypasses memory and disk lookup for that request; the result can still
populate the cache. `null` keeps the default, `true`. Qwen tool
requests retain a checkpoint before the assistant-generation suffix, including
when a client drops the interrupted assistant and appends `"."` after a tool result.
Qwen requests retain this checkpoint with thinking enabled or disabled.
Warm continuations preserve the reused frontier before prefill and save the
new stable boundary too. A second full-prompt checkpoint enables exact retries
without prefill.
Exact live continuations reuse generated tokens. The server reports cached
and newly processed tokens separately; resuming from the checkpoint processes
the short suffix. System instructions, tool definitions and image identities
must match the retained prefix.

`cache_persist: false` on the same endpoints keeps the request's own
checkpoints off [`--cache-disk`](KV-CACHE.md#the-disk-tier). The session
can retain its live frontier and a prompt end in memory for a retry or a
rewritten reply. The request can still restore disk
checkpoints that other requests wrote, and a later request without the flag
that sends the same prefix can write its own. `null` keeps the default, `true`.
Each response echoes the value it applied as a top-level `cache_persist`
boolean, `true` by default, so a client can confirm that the server honoured
the flag. Streams carry it on the finishing chunk and the usage chunk (Chat and
text completions) or on the final `response` object (Responses), never on a
content delta.

Qwen and Mistral 5 Nano check image identity only for images consumed
before each checkpoint.
Appending an image reuses the preceding text/image state, live or on disk;
changing, removing or moving an earlier image invalidates checkpoints after it.
New images get a checkpoint before assistant framing so later turns do not
encode or prefill them again.
On Qwen with `preserve_thinking=false`, a new user turn removes reasoning
from the preceding tool cycle. Gufo retains the state before that cycle and
processes its changed suffix again. Mistral 5 Nano keeps the thoughts
supplied in the request.

Mistral 5 Nano uploads its embedded encoder on the first admitted image
request. Omit `--mmproj`. The server reserves space for the upload before
starting that request. Use image detail `low` to limit the longer side to
504 pixels. The default limit is 1,540 pixels.

A loaded Qwen vision sidecar is prepared while the model loads, before the
cache is configured and before readiness: Gufo hashes the complete sidecar for image
cache identities and uploads the encoder weights, so neither happens in the
first image request and admission's free device memory already excludes them.
The weights stay resident even if no image arrives, including a sidecar
auto-discovered as `mmproj-BF16.gguf` in the model's directory or its parent.
The startup line `event=vision_prepared` reports `resident_bytes`,
`identity_ms` and `upload_ms`. Startup fails if the upload does not fit. Image
encoding scratch is still allocated per image.

`SIGINT` and `SIGTERM` cancel active requests and drain accepted disk writes
before exiting; Qwen27B and Flash-Next also write idle sessions' live frontiers
no disk checkpoint covers. `--cache-disk DIR` defaults to 8 GiB retained on disk.

On Qwen27B and Flash-Next, `--cache-disk-bytes` counts every file the cache manages,
including temporary files of unfinished writes and files a crash left
unreferenced. Restarting with a lower budget removes those first, then the
oldest checkpoints by creation order, until the directory fits; use history does not
survive a restart. One Qwen27B or Flash-Next server owns the directory: a second one fails
at startup, after loading its model but before its sessions allocate, with
an ownership error naming the directory. The lock does not wait: a restarted
server fails if its predecessor is still draining disk writes when the new one
finishes loading its model. Other models do not take this lock.
The first start on a directory written by an earlier release removes its old
checkpoint files (`*.kvc`), and the cache refills as conversations run. Do not
share a directory with another model server; the component cache removes
their checkpoint and temporary files too, including writes in progress.
Writes and restores stream each checkpoint through an internal 1 MiB pinned
buffer, piece by piece; a larger buffer did not change restore or write speed
and took pinned RAM and device heap from the sessions. There is no option to
size it (the former `--cache-disk-staging-bytes` served only the removed
DeepSeek V4 Flash model). `--cache-disk-bytes` still needs to fit the retained
checkpoints.

For a focused cancellation check, run
`python3 tests/functional/continuation.py --output /tmp/cache-check.json`
against a private server named `cache-test` on port 5815.
It checks interruption during reasoning and visible output, with and without
reasoning replay, and greedy/seeded sampling. Use
`--tools --discard-assistant` to exercise interrupted agent tool turns; add
`--prefix-repetitions 5500` for a roughly 50K-token prefix.
For persistence, enable `--cache-disk` before the check, restart the same server,
and add `--restore /tmp/cache-check.json`.
Use `--image /path/to/image.png` for Qwen image conversations.
Add `--append-image` to introduce the image after a cached text turn, and
`--reasoning-effort high` to check a specific thinking effort.
Each case continues for a third turn; repeat `--case NAME` to select only the
cases needed for a change.
The check requires exact snapshot and matched-history replay in memory. After a
restart, sampled output may vary when a disk restore re-prefills a gap; greedy
and zero-prefill restores still require equality. The report separates successful
validation (`status`) from observed assistant-message equality (`exact`) and its
requirement (`exact_required`). The SDK conversation suite checks cache bypass.

### Hardware compute queues

The gfx1151 command processor keeps eight compute queues mapped at once,
counted across every process on the device. Past that total the firmware
scheduler time-slices them even when all of them are empty: the GPU then
reports a busy engine at its top shader clock and draws about 26 W above idle
for as long as the processes live. Queues are claimed on a process's first HIP
dispatch and never released — neither `hipStreamDestroy` nor `hipDeviceReset`
gives one back — so the count is fixed at startup, and the first dispatch costs
two queues whatever the configuration. Four HIP processes is therefore the
ceiling on one device, gufo or otherwise.

Each server reads the queues already in use from
`/sys/class/kfd/kfd/proc/*/queues/*/type`, which is world-readable and so
includes processes gufo does not own, then exports `GPU_MAX_HW_QUEUES` before
loading a model and logs a `queue_budget` event. That event is INFO-tier and
follows `--log-level` like the rest of the startup diagnostics; the
`queue_budget_exceeded` warning below is WARN-tier:

| Server | `GPU_MAX_HW_QUEUES` | Resident compute queues |
| --- | ---: | ---: |
| `serve llm` | 2 | 3 |
| `serve tts` | 1 | 2 |
| `serve asr` | 1 | 2 |
| `serve image`, `serve video`, `serve embedding` | runtime default | up to 5 |

Text and audio caps are measured to cost no throughput: `serve llm` is flat from
the runtime default down to a single queue at one and at four concurrent
requests, and both audio servers are flat within run-to-run noise. Image,
video, and embedding are unmeasured, so they keep the runtime default
unless the device is too busy to hold it.

The cap is only ever lowered to fit the free slots, never raised to fill them,
so a server's throughput does not depend on the order the servers started. A
`GPU_MAX_HW_QUEUES` set by the operator is always left alone, but it is still
checked: a cap of N resolves to at most N + 1 resident queues, so a value that
will not fit is reported even though it is honoured. When a server cannot fit,
it logs a `queue_budget_exceeded` warning and starts anyway.

### Reasoning controls

`--think auto` uses the model's default. Qwen27B and Flash-Next match the
official Jinja: thinking enabled, `xhigh` effort, prior reasoning preserved.
Use `--think off` or `chat_template_kwargs.enable_thinking=false` for direct
answers. Quality comparisons
must use the same reasoning mode and effort.

`--reasoning-budget N` caps reasoning at N tokens on Chat, Responses and
Messages requests, as in llama.cpp: `-1` (the default) is unlimited and `0`
ends reasoning at once. Chat and Responses override it per request with
`reasoning_budget_tokens` (`-1` keeps the server default), and Messages with
`thinking.budget_tokens` when `thinking.type` is `enabled`. Tokens are counted
from the reasoning start, including the newline after Qwen's `<think>`. Once
the budget is spent and the last token completes its UTF-8 character, the
model's reasoning end is forced: `\n</think>` for Qwen.
For an ASCII Qwen response that reaches the cap, N generated reasoning tokens
precede `</think>`. A natural end can use fewer tokens, and completing a UTF-8
character can require more. A Qwen `<tool_call>` also ends reasoning. The budget
covers the initial reasoning phase. Later `<think>` spellings remain literal
answer or tool-argument data, consistent with Gufo's response framing.

Chat and Responses also accept llama.cpp's older `thinking_budget_tokens`
spelling for existing clients; a non-null `reasoning_budget_tokens` takes
precedence. Request budgets must fit a signed 32-bit integer; Messages budgets
must also be positive. The server does not automatically reserve part of
`max_tokens` for the answer: clients must set a smaller reasoning budget when
they need that room.

Keep `reasoning_effort` (Chat) or `output_config.effort` (Messages) consistent
across turns while thinking is enabled: Qwen renders the effort
instruction into the prompt, so changing it changes the prompt prefix and can
force a full conversation prefill.

`POST /v1/chat/completions` accepts top-level `reasoning_effort` (`none`,
`minimal`, `low`, `medium`, `high`, `xhigh`, or `max`) and Pi/llama.cpp-style
`chat_template_kwargs`:

```json
{
  "reasoning_effort": "high",
  "chat_template_kwargs": {
    "enable_thinking": true,
    "reasoning_effort": "high",
    "preserve_thinking": false
  }
}
```

Pi's DeepSeek-API request shape is also accepted:

```json
{
  "thinking": {"type": "enabled"},
  "reasoning_effort": "high"
}
```

`thinking.type` accepts `enabled` or `disabled`. `chat_template_kwargs` also
accepts `thinking_mode` (`thinking`, `chat`, or `auto`).
Conflicting controls return `invalid_reasoning`. In template kwargs,
`enable_thinking=false` suppresses the configured effort, matching Qwen's
Jinja; a non-off top-level `reasoning_effort` explicitly enables reasoning.
Generated reasoning is returned as `reasoning_content` in ordinary and
streaming Chat Completions responses. Per-model effort mappings and history
policies are documented in the model cards under `docs/models/`.

An assistant message can contain interleaved reasoning and text blocks. Chat Completions joins the turn's thoughts in
`reasoning_content` and its answer text in `content`. Responses returns one
`reasoning` or `message` item per block, and Messages one `thinking` or `text`
block, in order. Send them back in that order to keep the conversation cached.
In Chat Completions, an assistant message can carry the order as
`{"type": "thinking", "thinking": "..."}` content parts between its text
parts; models without blocks read the thoughts joined.

The server uses compiled model-specific formatters and validates recognized
artifact template hashes during model loading. It does not accept custom Jinja
or claim to enforce a reasoning-token budget.

### LoRA adapters

`--lora NAME=PATH[:SCALE]` (repeatable) loads a llama.cpp GGUF LoRA or a PEFT
adapter directory under NAME; SCALE (default 1) is its default scale. A chat
request (Chat Completions, Responses, Messages) stacks loaded adapters with
`"lora"`: a name, `{"name": "ko", "scale": 0.8}`, or an array of either, in order.
`--default-lora NAME` (repeatable, in order) names the adapters a chat
request without `"lora"` (or with `null`) stacks; an explicit choice replaces
them and `"lora": []` selects none. Raw-prompt endpoints (`/completion`,
`/v1/completions`) run unadapted. Adapted and
plain requests keep separate cache entries. On Flash-Next, an active LoRA
stack (including a default) disables dynamic profile detection. Explicit
`abliteration` profiles remain available. Use `"lora": []` to allow automatic
detection on a server with a default adapter. `/props` lists the loaded names
in `lora`; an unknown name is `invalid_lora` (400).

### Runtime abliteration

Qwen3.8-27B and Qwen3.8-Flash-Next support an optional runtime projection.
`--abliteration-profiles DIR` loads every `*.json` file directly in DIR
(at most 8) as a model-bound profile named after its file (`pol-avg.json` is
`pol-avg`); nothing is discovered beside the model, other models reject the
option, and Qwen3.8-27B takes exactly one profile. Chat Completions,
Responses and Messages requests select a profile with
`{"abliteration":{"enabled":true,"profile":"pol-avg"}}` (`profile` may be
omitted when one profile is loaded); `"enabled":false` is OFF. A request
without the object is OFF unless a loaded profile has a `trigger`
([dynamic abliteration](#dynamic-abliteration)). An ON request may also set
its own settings:
`direction_layer` (an integer in [0, layers), only with a
`gufo-abliteration-v2` profile, which carries every layer's direction), and
`attention`, `mlp` and `residual`, each one number for every layer or an
array of exactly `layers` numbers in [0, 4]; omitted members keep the profile
defaults, for example `{"abliteration":{"enabled":true,"direction_layer":36,
"attention":0,"mlp":0,"residual":1}}`. `attention` and `mlp` are writer
strengths: each layer's attention/GatedDeltaNet and MLP output loses
`s * d * dot(d, y)` before it reaches the residual. `residual` acts on the
residual itself after each layer (on Flash-Next, each hyper-connection
stream), exactly where the profile's directions were measured, so `residual`
1 leaves no component along the direction there, including what entered
through the embedding or earlier layers, which writer strengths cannot reach.
The two kinds may be combined; profiles without `residual` (and every v1
profile, whose single direction a request may still apply to the residual)
default it to 0. Three projection options apply to every site:
`direction_kind` (`"mean_diff"`, the refusal-minus-ordinary mean, or
`"projected"`, the same with its component along the ordinary mean removed,
when the profile stores it; projected abliteration, arXiv 2512.13655),
`directions` (an integer k in [1, the profile's stored rank, at most 8]: the
site loses `s * sum_j d_j * dot(d_j, y)` over k orthonormal directions, a
refusal subspace after Wollschlaeger et al., "The Geometry of Refusal in Large
Language Models: Concept Cones and Representational Independence", ICML 2025,
and arXiv 2603.22061) and `preserve_norm` (a boolean: each projected row, or
hyper-connection stream, is rescaled to its norm before the projection; the
activation-space analogue of norm-preserving biprojected abliteration, which
edits weights instead). Profiles without these members behave as before:
`mean_diff`, one direction, no norm preservation, for example
`{"abliteration":{"enabled":true,"residual":1,"direction_kind":"projected",
"directions":4,"preserve_norm":true}}`.
Raw completions do not accept it, and an unloaded or unknown profile,
unknown member, invalid setting, or `profile` or a setting sent with
`"enabled":false` returns `invalid_abliteration`; with several profiles
loaded an ON request must name one. ON and OFF requests, and different
profiles or settings, never share cached or continued state; OFF behaves and
caches exactly as without a profile. Changing settings needs no reload; only switching a
session between ON and OFF, or between all-zero and nonzero `residual`
strengths, re-records its graphs; kind, count and norm preservation are values
in the session's device settings like the strengths. `GET /props` lists the
loaded profiles in `abliteration.profiles`, in file name order; when exactly
one is loaded its members also sit directly in `abliteration`. Each entry
has `profile` (the name), `schema`, `identity`, `layers`, the
`direction_layers` a request may name (empty for v1), the default
`direction_layer` (null for v1), the default `attention`, `mlp` and `residual`
(one number when uniform), the `direction_kinds` a request may name, the
default `direction_kind`, `max_directions` (the stored rank), the default
`directions` count, `preserve_norm`, `subspace_method` (`pca`, `som` or null)
`max_strength` and `trigger` (`{"layer", "threshold", "decode_threshold",
"with"}`, or null); never the direction vectors. Preparation, qualification
and the automatic strength search are model-specific: see
[Qwen3.8-27B](models/qwen3.8-27b/ABLITERATION.md) and
[Flash-Next](models/qwen3.8-flash-next/ABLITERATION.md).

#### Several profiles

On Flash-Next one request may turn several loaded profiles ON together by
naming them in an array; each keeps its own directions and default
strengths, and its own settings go in `overrides` under its name (the
single-profile members are then rejected at the top level):

```json
{"abliteration": {"enabled": true, "profile": ["pol-avg", "fnx"],
                  "overrides": {"fnx": {"attention": 1.5}}}}
```

The array names two or more distinct loaded profiles; `overrides` may name
only listed profiles and holds the same members as a single-profile request
(`direction_layer`, `attention`, `mlp`, `residual`, `direction_kind`,
`directions`, `preserve_norm`). A single name keeps the single form above,
with its settings at the top level. The profiles apply in profile load
order (file name order), whatever order the array lists them in.
The set has one cache identity (gufo-abliteration-combined-v1 over the
profiles' settings identities in load order), shared by every request naming
the same profiles and settings, and by a readmission that turns them ON
together. One profile keeps exactly its single-profile identity, kernels and
speed.

How several profiles project. Profile directions are not orthogonal (the
political and refusal directions share components). At each site (attention
and MLP writers, post-layer residual, per layer) the profiles with a nonzero
strength there are ordered by descending strength (ties: load order) and
their direction rows orthonormalized in that order by modified Gram-Schmidt
in FP64 on the host, once per request settings. Each basis row keeps the
strength of the profile that introduced it, and the site runs one
projection `y -= sum_j s_j d_j (d_j . y)`. A component two profiles share is
therefore removed once, at the stronger profile's strength, and every other
direction at its own profile's strength: no profile's direction is projected
with another profile's strength (a strength above 1 reflects, below 1 removes
partly, as for that profile alone). A row whose remaining norm after the
stronger profiles' rows is below 1% of its own (|cos| above about 0.99995 to
their span) adds no direction, so a nearly parallel duplicate never becomes
a spurious full-strength direction. A site where one profile acts uses that
profile's own rows and strengths, exactly as when it is ON alone; a site
where none acts runs no kernel. Norm preservation is per block: profiles
acting at one site must agree on `preserve_norm`.

Limits, checked before a request reaches a session: the union at one site
spans at most 8 directions, and the distinct ordered sets of profiles over
all sites form at most 16 blocks. An explicit request breaking them gets
`invalid_abliteration` (400); a profile directory where a trigger's set, or
the union of every trigger's set, breaks them fails to load; a detection
whose set breaks them (impossible after that load check, kept as a guard)
stays OFF with `"skipped": "union"`. Union bases live in 256 reserved
direction rows shared by reference count: sessions running the same
combination share rows, and rows are freed when the last session using them
changes settings or ends. Free rows are checked when the request is
prepared, so many distinct combinations active at once refuse an explicit
request with 400 and keep a detection OFF with `"skipped": "union"`; a
request admitted just after another took the last rows still fails at
admission.

#### Additive (steering) profiles

A Flash-Next v2 profile with `"mode": "add"` (R5, written by
`tools/qwen4exp/abliteration/fit_steering.py`) adds instead of
removing: at each site of layer L, `y += a_L * d_L`, where `d_L` is that
layer's own direction (`directions[L]`, or its projected row with
`direction_kind: "projected"`) and `a_L` the site's strength (`attention`,
`mlp` or `residual`). Strengths are signed, in [-64, 64]; the directions are
unit vectors, so a strength is in hidden-activation units along `d_L`, and a
negative one moves the activation against the direction (the bound is well
above the per-layer norms of measured mean differences, recorded in the
profile's `magnitudes`). An additive profile uses one direction and no norm
preservation; requests cannot set `direction_layer`, `directions` or
`preserve_norm` for it. `/props` reports `mode` (`"suppress"` or `"add"`) and
`max_strength` (64 for an additive profile, which also takes negative
strengths). Its settings identity differs from a suppression profile's with
the same numbers.

An additive profile works wherever a suppression profile does: requested
alone or in an array with other profiles, turned ON by its own `trigger` or
as a `with` companion, and in `score_assistant` scoring (SPSA can learn its
signed strengths: `spsa.py --additive --min-strength -64 --max-strength
64`, which sends only the strengths). Where
suppression and additive profiles act at one site, the site first projects
the suppression profiles (their weighted union as above) and then adds each
additive profile's term; additions commute, so their order does not matter.
A combination holds at most 8 additive profiles, and they count toward the
16 blocks. Qwen3.8-27B loads no additive profile.

#### Dynamic abliteration

On Flash-Next a profile may carry a detector, the optional v2 member
`trigger` written by `tools/qwen4exp/abliteration/fit_trigger.py`:

```json
{"trigger": {"schema": "gufo-abliteration-trigger-v1", "layer": 38,
             "readout": "last-prompt-token-post-layer-hc-mean-fp32-v1",
             "direction": "<base64 little-endian float32, hidden values>",
             "threshold": 1.199, "decode_threshold": 2.4, "fit": {}}}
```

`direction` is a unit vector; `readout` must be the collector readout of the
profile's placement; `threshold` applies to the last prompt row, the readout
it was fitted on. The optional `decode_threshold` lets generated rows turn
the profile ON too; it must be fitted separately on generated rows (for
example from `max_scores` of ordinary generations), and without it generated
rows never do. The optional `with` lists companion profiles (loaded names,
not the profile itself) that a detection turns ON together with this one,
with their defaults, as an explicit array request naming all of them would;
a companion needs no trigger of its own and turns ON by itself only if it
has one (`fit_trigger.py --with NAME` writes the member). `fit` (the fit
report) and other members are ignored. Profiles without `trigger` are only
turned ON by requests, as above.

A Chat Completions, Responses or Messages request with no active LoRA
adapters and **without** an `abliteration` member starts OFF and shares its
cache identity with an explicit OFF request. Each trunk pass scores every loaded
detector: the score is `<h, direction>`, where `h` is the post-layer residual
of the detector's layer averaged over the four HC streams, read at the same
point as the activation collector (after the layer's last combine and any
residual projection; `rocm::Executor::ForwardBody` and
`tools/qwen4exp/abliteration/collect.cpp`). A prefill pass scores
its last row (the last prompt token once the prompt is complete); decode,
batched decode, MTP verification and wide copy verification score every row,
and only rows the session keeps count (rejected drafts do not). Generated
rows are always scored for the report; they act only through
`decode_threshold`. A detecting request reuses at most all but the last
prompt token from the cache, so even an exact repeat of a cached prompt runs
the scored pass of its last token. The scores
travel with the pass's logits download, with no extra synchronization. A
server without a dynamic profile runs no detector kernel.

**Prompt-row detection (A2).** When the last prompt row scores above one or
more profiles' `threshold`, all of them turn ON together with their `with`
companions (a union without duplicates, each with its defaults): the request
runs again as an explicit ON request exactly as
`{"abliteration":{"enabled":true,"profile":[NAMES]}}` (or the single name)
would: the scheduler commits the OFF state (its prompt checkpoint stays
cached for OFF requests; the commit joins that checkpoint's capture, one
state copy, inside the step) and puts the request back at the front of
admission under the ON settings and their cache identity. Admission then
applies its usual readiness checks (KV rows, request memory, publication
waits) and cancellation, restores the longest ON checkpoint (shared with
earlier ON and readmitted requests) and prefills the rest of the prompt ON in
ordinary bounded steps. Generation starts from ON logits; the OFF pass costs
one extra prefill of the uncached prompt (none of it is decoded). The
response's cache fields (`cached_prompt_tokens`, cache hit, lookup, restore)
describe the ON admission; `prefill_tokens` and the prefill time count both
passes, so their rate stays the rate of work done; streamed prompt progress
restarts with the ON pass.

The re-prefill is capped: when more than 32768 prompt tokens
(`kMaxAbliterationReprefillTokens`, about 35 s at the ~900–1000 tok/s of
deep-context prefill) would remain to prefill ON after the longest cached ON
checkpoint (a RAM estimate), the request stays OFF and its report says
`"skipped": "reprefill_cap"` with a null `position`. A first detection deep in
a long conversation therefore does not re-prefill the whole history. The first token is never sampled from the OFF
detecting pass: a mid-request switch at the prompt left the first token and
the prompt K/V OFF, and the GPU check showed that keeps refusals and the
official framing.

**Generated-row detection (A1).** Only a profile whose trigger has a
`decode_threshold` acts on generated rows: before the next decode pass, the
profiles crossing on the first kept generated row above their thresholds
turn ON with their companions from that pass on, sticky for the rest of the
request; the computed tokens keep their OFF state. Detection stops once
profiles are ON.

A request with an `abliteration` member never detects: `"enabled":true` is
the explicit ON above and `"enabled":false` is a plain OFF. Scoring requests
(`score_assistant`) use only an explicit member and never detect, so training
scores stay reproducible.

A request that ran detection reports it in the response (non-streaming Chat
Completions, the terminal streaming chunk, Responses and Messages):

```json
{"abliteration": {"triggered": ["fnx", "pol-avg"], "crossed": ["pol-avg"],
                  "scores": {"pol-avg": 1.83},
                  "max_scores": {},
                  "position": 0, "phase": "prefill",
                  "reprefill_tokens": 412}}
```

`triggered` lists every profile detection turned ON, the crossing ones and
their `with` companions in load order, and `crossed` the profiles whose
detectors crossed (both empty without a crossing; for a generated-row crossing listed even when the request ended
before a pass ran ON); `scores` holds the scores of the crossing row, or else
of the last prompt row; `max_scores` the largest score of any kept generated
row of the OFF run (empty when it generated none, as after a readmission);
`position` is the first token position computed ON: 0 after a prompt-row
detection, the switch point of a generated-row one, null without a crossing;
`phase` is `prefill` or `decode` (null without one); `reprefill_tokens` is
the number of prompt tokens prefilled again ON after a readmission (the
rest came from an ON checkpoint; 0 otherwise); `skipped` is
`"reprefill_cap"` when the cap kept a prompt-row detection OFF, `"union"`
when the detected set could not run together, else null.

Cache and continuation: a readmitted request is an explicit ON request from
its readmission on, so its checkpoints are ON checkpoints that later ON and
readmitted requests share. After a generated-row switch, the request's
checkpoints up to `position` are OFF states shared with OFF requests; a
state that includes tokens computed after the switch carries an identity salted with the profile
settings and the switch position, so no OFF request, explicit ON request or
other switch point restores it; the request's live frontier is not kept for
the next turn. The next turn therefore continues from the last OFF checkpoint
(normally its prompt), prefills the previous answer OFF and detects afresh.
Reusing the switched state instead would hand the next request an answer
whose state was computed ON while its own request starts OFF.

#### Runtime profile updates

With `--allow-profile-updates`, a Flash-Next server adds, replaces and
removes abliteration profiles while it serves:

| Method | Path | Body | Reply |
| --- | --- | --- | --- |
| `POST` | `/v1/abliteration/profiles/{name}` | a profile file's bytes | the profile's `/props` entry |
| `DELETE` | `/v1/abliteration/profiles/{name}` | none | the removed profile's entry with `"deleted": true` |

`name` is 1-64 letters, digits, `_`, `-` or `.`, and plays the role of the
file name (`{name}.json`): requests select the profile by it and the set
keeps file name order. A profile loaded at startup whose file stem breaks
that rule cannot be replaced or removed through the API. The body is validated exactly as a file in
`--abliteration-profiles DIR`: schema, placement, model identity, geometry,
strengths, subspace members, additive mode and `trigger`, and the whole
resulting set as at startup (at most 8 profiles; every `trigger.with` names a
loaded profile other than its own; every set a detection can turn ON, and
the union of all of them, forms device blocks). A POST naming a loaded
profile replaces it; a DELETE that would leave another profile's
`trigger.with` naming it is refused. The profile's `identity` is the SHA-256
of the body. Uploads live in memory until the server restarts; nothing is
written to disk.

Errors: `invalid_profile_name` and `invalid_abliteration` (400, the set is
unchanged), `unknown_abliteration_profile` (404, DELETE of a profile that is
not loaded), `payload_too_large` (413), `profile_rows_busy` (409, below),
and `unsupported_profile_update` (400) on Qwen3.8-27B and other models.
Without the option both paths answer 404 like any unknown path. With
`--api-key` they need the key, like every route; without a key any client
can change the profiles every request uses (and upload 48 MiB bodies), so
set one when the server is reachable by others.

Limits: a body is at most 48 MiB (`kAbliterationMaxProfileBytes`, the
loader's own cap); this upload alone may exceed `--max-request-bytes`, and
only with a valid key when one is set. The server holds at most 8 profiles.
The option reserves device memory at load for the updates: direction rows
for 16 profiles of the largest geometry (both direction kinds, rank 8:
`2 x layers x 8` rows each), twice the profile cap so every profile can be
replaced while requests still use its previous version, plus the 256 union
rows, in all `(16 x 2 x layers x 8 + 256) x hidden x 4` bytes (for
Flash-Next on the order of 100-200 MB), and 16 detector columns (twice the
profile cap, for the same reason; every server scores into 16 columns). A
version stays held while a running request uses it, and also by an idle
session that last ran it ON or detecting, until that session serves its next
request. A POST that finds no free rows or detector column returns 409
`profile_rows_busy`; retry later.

Consistency. A request snapshots the loaded set when it is prepared (its
prompt context holds that set) and runs with it to the end: a replace or
delete never changes a running request, including a detecting one, whose
crossing turns ON its snapshot's profiles and companions, and its
readmission. Each profile version owns its own device direction rows and
detector column; a later version gets new ones, and old rows are reused only
after every request and session holding them let go. The device rows are
written and the new set published between scheduler steps, never while a
pass runs or a graph is recorded. Detectors: every pass after the update
scores the new set's detectors (and those of older sets still held), so a
trigger added or removed takes effect for requests prepared afterwards;
sessions record their graphs again after the detector set changed. Cache
identity: a profile's settings identity covers the SHA-256 of its bytes and
union bases are keyed by it, so a replaced profile with different bytes never
restores or shares state cached under the old one, while an identical upload
keeps sharing it.

#### Activation collection jobs

With `--collect-dir DIR`, a Flash-Next server collects steering and
abliteration activations itself, on the loaded model, as keyed jobs that a
client starts and polls. A job runs the records of
`tools/qwen4exp/abliteration/collect.cpp` in one of its modes and
writes that tool's collection layout, so `fit_steering.py` and `prepare.py`
read it unchanged.

| Method | Path | Reply |
| --- | --- | --- |
| `POST` | `/v1/abliteration/jobs` | `{"job": KEY, "status": "queued"}` at once |
| `GET` | `/v1/abliteration/jobs` | `{"object": "list", "data": [...]}`: every kept job, newest first, without results |
| `GET` | `/v1/abliteration/jobs/{key}[?since=N]` | the job, with the results after sequence `N` (default 0) |
| `DELETE` | `/v1/abliteration/jobs/{key}` | cancels a queued or running job (its state); forgets a finished one (`{"job": KEY, "deleted": true}`; files stay) |

The start body is `{"operation": "collect", "mode": "collect|answers|segments",
"name": NAME, "records": [...], "resume": false}`. Records are the JSON
objects of collect.cpp's input lines for that mode (`id`, `split`, `group`,
`text`, `thinking` for collect; `pair` and `answer` for answers; `segments`
and `select` for segments). Every record is validated before the job is
queued, as collect.cpp validates them, and also framed and tokenized: a
record whose prompt exceeds 2048 tokens, or whose prompt and answer exceed
the mode's context (collect 2048, answers 8192, segments 24576 tokens, or
the server's `--context` when smaller), is refused with the rest of the job
(400 `invalid_record`, naming the record). Record IDs must be unique.
`name` follows the profile-name rule (1-64 letters, digits, `_`, `-`, `.`;
not `.` or `..`). The job's key is 128 random bits in hex.

A job's state: `status` (`queued`, `running`, `done`, `failed`,
`cancelled`), `progress` (`done` and `total` records, and the current `step`,
such as `record 3/40 a1b2: waiting for an idle scheduler`), `created_at`,
`started_at`, `updated_at` (Unix seconds), `error` (null unless failed),
`cancel_requested`, `numerics_deviations` (below), and with a key, `results`
and `last_seq`. Each result is a finished record: `seq` (1, 2, ...), `id`,
`group`, `pair` (null in collect mode), `rows` (rows averaged: 1, the answer
tokens, or the selected segment rows), `activation_sha256`, `file`
(`ID.f32`) and `resumed`. Poll with `?since=` the last `last_seq` to fetch
only new results.

Output: `DIR/NAME/manifest.json`, then per record `ID.f32` (FP32
`[layers][hidden]`, little-endian) and its receipt `ID.json`, written as
collect.cpp writes them (a temporary file, then a rename). The manifest has
collect.cpp's members in its order; `executable_sha256` is the server's
binary, `profile` is `off`, and `data_sha256` is the SHA-256 of the records
as JSON lines (each record's compact JSON and a newline: equal to the tool's
when its input file was written that way). An existing `NAME` is refused
(409 `collection_exists`) unless the body sets `"resume": true`; a resumed
job needs the same manifest (409 `collection_differs` otherwise, as
collect.cpp refuses), reuses every record whose receipt and activation hash
match (`resumed: true`) and fails on a record whose saved activation does not.
A queued or running job's name is busy (409 `collection_busy`).

Scheduling: one job runs at a time, the others queue in arrival order. A job
runs one record at a time and each record one prefill pass at a time
(`TextGenerationScheduler::RunWhenIdle`): a pass runs on the scheduler thread
only when no request is admitted or queued. Chat requests always go first;
one arriving during a pass waits for that pass only (at most 4224 rows). A
collection pass never runs while a request generates, so a busy server
collects nothing until it is idle. Collection uses its own session of the
mode's context, allocated when the job's first pass runs and freed between
steps when the job ends (refused when the device has less than its size
plus 1 GiB free). That session is outside the serving memory plan: it stays
allocated while chat requests run between passes, so leave room for it
(up to a 24576-token session for segments) on a server near its device
limit. No cache sees it: it never reads or writes the prompt,
continuation, RAM or disk caches. Abliteration is OFF in it and logit bias
does not apply (nothing is sampled).

Numerics: the readout is collect.cpp's (each layer's post-layer residual,
the mean over the HC streams in FP64, read out as FP32: the last prompt row,
the answer rows' mean, or the selected rows' mean), with the same framing
and teacher forcing. Its passes split the prompt exactly where collect.cpp's
`Session::Sync` does (`Session::PrefillPassTokens`), so every pass has the
rows the tool's has, on the same kernels. Bit equality with collect.cpp is
therefore expected, not measured: it was not run on a GPU. It also assumes
that load options collect.cpp does not set leave the trunk arithmetic alone:
the server's larger model context (a larger prefill batch limit and
scratch), an MTP sidecar (the collection session is autoregressive), the
`--allow-profile-updates` row reservation and the loaded profiles (OFF in
this session), and the decode concurrency. Settings known to change the
arithmetic are reported in `numerics_deviations` (`kv-cache-type
kvarn-k4v4`, `hc-mode q8-calibrated`, `yarn`, `context below 4224 tokens`,
or a `--context` below the mode's, which refuses records the tool would
take); with any of them the values are the server's own arithmetic, not the
tool's.

Errors: 400 (`invalid_json`, `unsupported_operation`, `invalid_mode`,
`invalid_name`, `invalid_records`, `invalid_record`, `invalid_since`), 404
`unknown_job`, 405, 409 (above), 429 `too_many_jobs`. Without the option
these paths answer 404 like any unknown path; with `--api-key` they need the
key. A start body may be up to 64 MiB, above `--max-request-bytes`, only with
a valid key when one is set. The server keeps the last 64 jobs in memory
(finished ones are forgotten oldest first to admit a new one; 429 when all
64 are queued or running); their files stay on disk, and a restart forgets
every job (resume it by name).

Diagnostic telemetry is limited to status, token counts, timing, and
cancellation state. It must not contain prompt text, model paths, machine
identity, request IDs, or token IDs.

Pass the supported GGUF or safetensors directory through `--model`, with the
matching projector or speculative sidecar where needed. Loaders validate
tensor inventory, dimensions, quantization and tokenizer metadata. Model
artifacts supply weights and metadata; executable kernels and templates are
compiled into Gufo. See [model cards](models/README.md) for concrete paths
and supported modes.

## Process and State Ownership

HTTP workers submit requests through `TextGenerationBackend`. The text
scheduler owns request state and serializes model execution. Model runners own
weights, tokenization, prefill/decode, speculative verification and complete
cache snapshots. HTTP handlers do not implement model kernels.

## Endpoint Set

### Text endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/v1/models`, `/models` | List loaded model aliases and capabilities |
| `GET` | `/v1/models/{id}` | Retrieve one entry by its served name or alias |
| `POST` | `/v1/responses` | Text/images, structured output, optional SSE streaming |
| `POST` | `/v1/chat/completions` | Main chat, streaming, image and tool API |
| `POST` | `/v1/completions` | Optional legacy text completion adapter |
| `GET` | `/health` | Process liveness and GPU context (aliases: `/v1/health`, `/healthz`) |
| `GET` | `/ready` | Model and backend readiness (aliases: `/v1/ready`, `/readyz`) |
| `GET` | `/metrics` | Prometheus-format operational metrics (text LLM serving only) |
| `POST`, `DELETE` | `/v1/abliteration/profiles/{name}` | With `--allow-profile-updates`: [runtime abliteration profiles](#runtime-profile-updates) (Flash-Next) |
| `POST`, `DELETE` | `/v1/logit-bias/profiles/{name}` | With `--allow-profile-updates`: [runtime logit-bias profiles](#logit-bias-profiles) |
| `GET`, `POST` | `/v1/abliteration/jobs` | With `--collect-dir`: [activation collection jobs](#activation-collection-jobs) (Flash-Next) |
| `GET`, `DELETE` | `/v1/abliteration/jobs/{key}` | With `--collect-dir`: poll, cancel or forget a [collection job](#activation-collection-jobs) |

### Other model services

| Method | Path | Condition |
| --- | --- | --- |
| `POST` | `/v1/embeddings` | EmbeddingGemma 2 serving is configured with `gufo serve embedding`.  A text server answers 501, and other servers answer 404 |
| `POST` | `/embeddings`, `/embedding` | llama.cpp's non-OpenAI embeddings form, on the same `gufo serve embedding` process; other servers answer 404 |
| `POST` | `/v1/audio/transcriptions` | An STT implementation is compiled and loaded |
| `POST` | `/v1/audio/speech` | A TTS implementation is compiled and loaded |
| `POST` | `/v1/images/generations` | Qwen-Image-2.1 image serving is configured |
| `POST` | `/v1/images/edits` | Qwen-Image-2.1 image serving is configured |
| `POST` | `/v1/videos` | A validated operator-supplied MiniMax H3 checkpoint is configured |
| `GET` | `/v1/videos/{id}` | MiniMax H3 video serving is configured |
| `GET` | `/v1/videos/{id}/content` | The requested MiniMax H3 job completed |
| `DELETE` | `/v1/videos/{id}` | MiniMax H3 video serving is configured |

Use `gufo serve image --model SNAPSHOT_DIR` for
[Qwen-Image-2.1](models/qwen-image-2.1/README.md). Generation accepts JSON;
editing accepts multipart PNG/JPEG references. Both return base64 PNG data
and work through llama-swap's image routes.

Qwen3-TTS serving is enabled with a dedicated model process. All three 12Hz
1.7B variants are supported; the variant is detected from the checkpoint's
`tts_model_type` and determines both the advertised model id and the request
fields that are required:

```sh
./result/bin/gufo serve --port 8080 tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-CustomVoice
```

Start ASR separately with `gufo serve asr --model DIR`. Both speech
commands accept `--model`, `--context`, and `--served-model-name`, plus the
shared HTTP options. Context defaults are 4096 for TTS and 1024 per chunk
for ASR. Route separate model processes through llama-swap when one public
API URL should offer both synthesis and transcription.

| Variant | Model id | Voices | Additional required fields |
| --- | --- | --- | --- |
| CustomVoice | `qwen3-tts-12hz-1.7b-customvoice` | `talker_config.spk_id` names | `voice` |
| VoiceDesign | `qwen3-tts-12hz-1.7b-voice-design` | `voice-design` | `instructions` |
| Base | `qwen3-tts-12hz-1.7b-base` | `voice-clone` | `reference_audio`, plus `reference_text` unless `voice_clone_mode` is `speaker_embedding_only` |

`GET /v1/audio/voices` lists the advertised voices. CustomVoice exposes the
speaker names in `talker_config.spk_id`, while VoiceDesign and Base expose a
single placeholder name because their timbre comes from `instructions` or
`reference_audio` per request.

A Base checkpoint can additionally advertise operator-registered named voices,
so clients select a speaker by name instead of uploading a reference clip on
every request:

```sh
./result/bin/gufo serve tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_eng=/persist/models/audio/clear-english-voice.wav \
  --voice narrator_ita=/persist/models/audio/clear-italian-voice.wav
```

`--voice NAME=PATH` is repeatable. The reference transcript comes from
`--voice-text NAME=<transcript or path>`, which is also repeatable and may
appear before or after its matching `--voice`:

```sh
./result/bin/gufo serve tts \
  --model /persist/models/audio/Qwen3-TTS-12Hz-1.7B-Base \
  --voice narrator_ita=/persist/models/audio/clear-italian-voice.wav \
  --voice-text "narrator_ita=Questo racconto e' cresciuto..." \
  --voice narrator_eng=/persist/models/audio/clear-english-voice.wav \
  --voice-text narrator_eng=/persist/models/audio/clear-english-voice.txt
```

A `--voice-text` value that names an existing file is read for its contents;
anything else is used as the transcript itself. Resolution order is
`--voice-text`, then a `.txt` sidecar beside the WAV
(`clear-english-voice.txt` for the example above), and with neither the preset
falls back to `speaker_embedding_only` cloning, which needs no transcript.

`--voice-lang NAME=LANGUAGE` binds a language to a voice. It supplies the
default when a request omits `language`, so a caller naming an Italian voice
does not have to repeat it -- without this the request would fall back to the
global `english` default and synthesize the voice in the wrong language. An
explicit request `language` still wins, so a voice can be driven in another
language deliberately.

A transcript that does not match its reference audio is worse than no
transcript: synthesis runs to the `max_new_tokens` cap, so a short input can
return several minutes of unusable audio. Preset names join
`voice-clone` in `/v1/audio/voices`, and a request naming a preset must not
also send `reference_audio`, `reference_text`, or `voice_clone_mode` --- the
preset already supplies them. Presets require a Base checkpoint; CustomVoice
selects a trained embedding and VoiceDesign is driven by `instructions`, so
neither has anything to apply them to.

`POST /v1/audio/speech` accepts `model`, `input`, `voice`, `response_format`,
`speed`, `language`, `instructions`, `seed`, `max_new_tokens`, `greedy`,
`stream_format`, talker `temperature`/`top_k`/`top_p`/`repetition_penalty`, and
predictor `subtalker_dosample`/`subtalker_temperature`/`subtalker_top_k`/`subtalker_top_p`.
Base additionally accepts `reference_audio`, `reference_text`, `voice_clone_mode`.
Unknown fields are rejected. `response_format` supports buffered `wav` and
streaming `pcm`; `stream_format: "sse"` emits OpenAI audio events with base64
PCM. `speed` supports `1.0` only; input is capped at 16384 UTF-8 bytes and
`max_new_tokens` at 8192 (default 3000). Output is 24 kHz mono 16-bit PCM.

`GET /v1/audio/speech/stream` upgrades to the vLLM-Omni incremental-text
WebSocket protocol. [TTS streaming examples](models/qwen3-tts/README.md#sampling-and-streaming)
cover per-session configuration, audio events and optional sentence/clause
segmentation. Output streaming does not change model prompt construction.
HTTP/1.1 streams use chunked transfer encoding; failed generation omits the
terminal chunk so clients can detect truncated audio. SSE also reports an error
event, while WebSocket speech reports an error without `audio.done`.

Qwen3-ASR serving uses its own model process:

```sh
./result/bin/gufo serve asr \
  --model /var/llms/huggingface/hub/models--Qwen--Qwen3-ASR-1.7B/snapshots/<revision>
```

`POST /v1/audio/transcriptions` accepts OpenAI-compatible multipart fields
`file`, `model`, `language`, `prompt`, `response_format`, `temperature`, and
`max_tokens`, and `stream`. The native route is deterministic (`temperature=0`)
and supports `json`, `text`, and `verbose_json`. `stream=true` with JSON emits
OpenAI transcript delta/done events. Long uploads are split within model
capacity; `max_tokens` applies per chunk. Timestamp requests are rejected.

`GET /v1/realtime?intent=transcription` upgrades to OpenAI's manual-commit
transcription WebSocket interface. [ASR streaming examples](models/qwen3-asr/README.md#streaming)
describe PCM format, append/commit/clear, event IDs and limits. WebSockets use
the same bearer authentication and connection limits as HTTP. Messages are
bounded to 4 MiB, queued input to 8 MiB/128 messages, and unconsumed output to
a five-second socket timeout. Native generation observes close/disconnect;
no per-server streaming flag or extra model is required.

The MiniMax H3 subset follows the asynchronous OpenAI-style video resource
shape and is versioned independently as `gufo.video-api.v1`. Its supported
fields, frozen presets, queue behavior, and deliberate conditioning
omissions are documented in the [H3 upstream contract](models/minimax-h3/QUALITY.md).
Create requests accept both `application/json` and OpenAI-client-compatible
`multipart/form-data`; duplicate form fields, malformed boundaries, unsupported
media types, and reference-image parts fail explicitly.
H3 accepts `seconds` as a JSON number or string (including multipart), at
`512x512` or `1344x768`. Durations from 5 seconds are converted to 24-fps frames
and rounded up to the official VAE grid (`17n + 5`), within upstream's
15-second ceiling: 5 → 124 frames, 10 → 243, 14 → 345. The maximum is
`14.375` seconds (345 frames); `15` would round to 362 frames and is rejected,
as upstream does. An explicit `gufo.frames` must match the aligned duration.
The one-second/22-frame diagnostic extension remains available.
The encoder accepts at most 4,096 tokens after tokenization and normalization.
There is no 4,096-byte prompt limit. HTTP request bodies remain bounded by
`--max-request-bytes`; token-limit violations fail the asynchronous job before
prompt-encoder weights or activations are allocated.
The bounded worker retains prompt text only in volatile queued or active
request memory, persists only its SHA-256 digest, and wipes both source and
active string storage after transfer and completion. Completed MP4s are probed
for H.264/AAC codec, geometry, rates, duration, and A/V synchronization before
atomic publication.

## Embeddings

EmbeddingGemma 2 (`google/embeddinggemma-2`) serves text, image and audio embeddings from its own model process.  It is a 768-dimension, BF16, 8192-token-context encoder:

```sh
./result/bin/gufo serve --port 8080 embedding --model /persist/models/embeddinggemma-2
```

`--model` must name an EmbeddingGemma 2 checkpoint directory, and `--served-model-name` overrides the default model ID `embeddinggemma-2`.  The process refuses to start on any other directory and in a build without the HIP backend.  There is no `--sessions` or `--context` option, because requests share one encoder.  Requests that wait for the device share batches of up to 8,192 tokens, except that a request with an image or audio runs in a batch of its own.  When the device is free, the oldest waiting request runs one batch for itself and the requests behind it.  The batch takes whole requests in arrival order until the next one does not fit or has an image or audio.  A lone request runs at once.  A request that fits in one batch never spans two.  A request larger than one batch is split, and after each of its batches it goes behind the requests that arrived meanwhile, so a short request waits for at most one batch of a long one.  Route this process through llama-swap when one public URL should offer embeddings alongside text, speech, or images.

`POST /v1/embeddings` follows the OpenAI request shape:

```json
{
  "model": "embeddinggemma-2",
  "input": ["task: search result | query: how do I cook rice?",
            "title: none | text: Rinse the rice, then simmer it covered."],
  "encoding_format": "float",
  "dimensions": 256
}
```

The response holds one embedding per input in request order:

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.0123, -0.0456, "..."]},
    {"object": "embedding", "index": 1, "embedding": [0.0098, 0.0311, "..."]}
  ],
  "model": "embeddinggemma-2",
  "usage": {"prompt_tokens": 41, "total_tokens": 41}
}
```

- `input` is required.  It is a string or an array of 1 to 2048 strings or typed content objects.  The server rejects empty strings.  Token-array input, meaning integers or arrays of integers, is not supported and returns 400 `unsupported_input`, so send text.
- `model` is optional.  When present it must equal the served model ID, or the request returns 404 `model_not_found`.
- `encoding_format` is `float` by default or `base64`.  Base64 carries the little-endian float32 bytes of the vector, as OpenAI's SDKs expect.  The server writes floats with enough digits to round-trip a float32 exactly.
- `dimensions` is optional and must be 128, 256, 512, or 768, which is the default.  Any other value returns 400 `invalid_dimensions`.  A smaller value keeps the leading components of the normalized vector, which is Matryoshka truncation, and renormalizes them to unit length.
- `user` is accepted and ignored when it is a string, and a non-string `user` returns 400 `invalid_parameter_type`.
- `prompt_name` is optional; see task prefixes below.
- `truncate` is optional and `false` by default; see the token limit below.  A non-boolean `truncate` returns 400 `invalid_parameter_type`.  The server rejects other members with 400 `unsupported_field`.
- Every vector is mean-pooled and L2-normalized, so the dot product of two vectors is their cosine similarity.
- Each input may hold at most 8192 tokens, counting the `<bos>` and `<eos>` markers the tokenizer adds.  By default the server refuses longer inputs instead of truncating them, with 400 `context_length_exceeded`, and the message names the input index.  With `"truncate": true` it keeps the first 8190 tokens of each longer input between the markers instead; only `--max-request-bytes` then limits a text input's length.  An input with images or audio is truncated only when all of its media tokens fit in the kept tokens; otherwise it is still refused.  `usage.prompt_tokens` and `usage.total_tokens` count every token embedded for every input, markers included.
- Errors use the standard error object.  Other 400 codes are `too_many_audio`, `invalid_audio_input`, `too_many_images`, `invalid_image_input`, `parse_error`, `invalid_request_body`, `missing_input`, `empty_input`, `too_many_inputs`, `invalid_encoding_format`, and `invalid_parameter_type`.  A client disconnect returns 499 `cancelled`, and a request whose client disconnects before its next batch does not use the device again.  A failed encode returns 500 `embedding_failed` to every request with inputs in the failed batch.  A service that is not ready returns 503 `embedding_service_unavailable`.  A GPU failure that the device probe confirms returns 503 `device_lost` and shuts the server down as described under [Lifecycle and limits](#lifecycle-and-limits).  The usual authentication, `--max-request-bytes`, and request logging apply.

Typed items follow llama.cpp's form: `{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}},{"type":"text","text":"\n"}]}`. Each item produces one vector in the same space as text. Text parts retain their order and whitespace. PNG, JPEG and WebP use the existing image reader, including public-HTTPS checks and the shared 20 MiB / 15-second budget. Embeddings accept at most 32 images per request, 32 megapixels per image, and 32,768 pixels on either side. Image soft tokens and their markers count toward context and usage. A request with images runs in its own device batch, in arrival order, and its soft tokens count toward the 8,192-token batch. The first image request loads the vision weights in that batch. See [image embeddings](models/embeddinggemma-2/README.md#images) for exact preprocessing and index migration. Audio uses typed `input_audio` parts with raw base64, audio data URLs or public HTTPS URLs; WAV, FLAC, MP3 and Ogg are supported. Up to 32 clips of 30 seconds each share the image read budget. Actual subsampled audio tokens and their boundary markers count toward context and usage. See [audio embeddings](models/embeddinggemma-2/README.md#audio) for decoding, preprocessing, bounds and examples. Video content parts are unsupported.

**llama.cpp's `POST /embeddings`.** Clients written for llama-server's non-OpenAI route, such as Frigate 0.18's semantic search, can use `POST /embeddings` (or its older alias `POST /embedding`) on the same process.  It shares the model, tokenization, image reader, pooling, limits and errors of `/v1/embeddings`, and differs in three ways:

- The input is `input`, or llama.cpp's older `content` when `input` is absent.  Besides strings and typed content objects, an item may be `{"prompt_string": "...", "multimodal_data": ["<base64>", ...]}`: each `<__media__>` marker in the string stands for the next base64 file, in place.  As in llama.cpp, a file that starts like WAV, MP3 or FLAC is audio, as is Ogg here; anything else must be a PNG, JPEG or WebP image.  The number of markers must equal the number of files, or the request returns 400 `invalid_multimodal_data`.  Gufo always uses llama.cpp's default marker; it serves no `/props`, and clients such as Frigate fall back to that marker when `/props` is missing.
- The response is llama.cpp's bare array, one item per input in request order, with the pooled vector nested in a one-element list and no `model` or `usage`:

  ```json
  [{"index": 0, "embedding": [[0.0123, -0.0456, "..."]]}]
  ```

- `embd_normalize` is accepted only as `2`, the Euclidean default that every EmbeddingGemma 2 vector already has; other values return 400 `unsupported_embd_normalize`.  As in llama.cpp, `encoding_format` is validated but the vectors are always floats.  `dimensions`, `prompt_name`, `truncate` and `user` behave as on `/v1/embeddings`.  Token arrays and per-token (`--pooling none`) output stay unsupported, and other members return 400 `unsupported_field`.

**Task prefixes.** EmbeddingGemma 2 was trained with short task prefixes, and by default the server does not add them, so clients must.  Queries use `task: search result | query: {text}`, and documents use `title: none | text: {text}`, or `title: {title} | text: {text}` when a title is known.  Omitting the prefixes still works but lowers retrieval quality.  Embed a query and its documents with matching conventions.  A client that cannot change its input can send `"prompt_name"` with a name from the checkpoint's `config_sentence_transformers.json` `prompts` (for example `query` or `document`), and `--default-prompt-name NAME` applies one to requests that name none.  As the model card advises, the default skips inputs without text, so images and audio alone embed unprefixed; a requested `prompt_name` prefixes every input, as in sentence-transformers.  An empty `prompt_name` applies none, even with a default.  An unknown name returns 400 `invalid_prompt_name`, and an unknown `--default-prompt-name` fails startup.  `usage` counts the prompt's tokens.

## Internal Request Model

Text endpoints use `ChatRequest` and `SamplingConfig` at the
[backend boundary](../src/cli/serve/text_generation_backend.hpp).
Chat messages retain roles, reasoning, tool calls and image content until the
model's tokenizer and template turn them into model input. The scheduler owns
request limits, cancellation, cache accounting and completion state.

## OpenAI input token counts

`POST /v1/chat/completions/input_tokens` and
`POST /v1/responses/input_tokens` accept the same request body and model
selection as their respective generation endpoints and return:

```json
{"object":"response.input_tokens","input_tokens":123}
```

Responses follows OpenAI's input-token-count response shape; Chat Completions
uses the equivalent llama-server extension. Counts include the model's chat
template, system/instructions, tools and tool history, reasoning settings,
structured-output instructions and supported image tokens. They describe the
complete prompt, independent of any cached prefix, and agree with Chat
`usage.prompt_tokens` or Responses `usage.input_tokens` for the same request.

Counting does not schedule inference, prefill or generation, and does not
update the continuation cache or generation metrics. It can count prompts
larger than the execution context so clients can decide how much to trim.
Image inputs still undergo the usual image loading and validation and may
populate the CPU image-preprocessing cache. Generation options are validated as
usual, but `stream: true` is accepted and still returns
one JSON count response. Output-token limits are not added to `input_tokens`.
Malformed requests return 400, a model that is not served returns 404, and a
backend without prompt-count support returns 501. As with generation, Responses
clients must supply the complete conversation; server-side history is not
resolved by these endpoints.

## Responses API Subset

`POST /v1/responses` accepts `model`, `input` as text or message arrays,
`instructions`, `max_output_tokens`, `stream`, `reasoning.effort`,
`text.format`, `tools`, `tool_choice`, `parallel_tool_calls`, `include`,
`top_logprobs`, and the shared
sampling controls. Message content supports
`input_text` and `input_image` with an `image_url` (HTTPS or a data URL).
Image uploads accept PNG, JPEG and WebP. Base64 data URLs also accept
`image/jpg`, mixed-case media types/`base64`, and parameters such as `name=`.
Clients supply the complete conversation, including prior Gufo `output` items
when retaining reasoning. Replay `function_call` items with their `call_id`,
then supply `function_call_output` items using the same ID. Function tools use
the flat `{type:"function",name,parameters,strict}` shape. The Responses API
also defines hosted tool types (`web_search`, `file_search`, `code_interpreter`,
`mcp`, ...) that only OpenAI can execute; they are accepted and skipped so
the function tools still reach the model. A `namespace` entry is not hosted:
it groups client-executed function tools for organization only, and its
functions are flattened into the function list. Their `function_call` items
keep the plain `name` and add the owning `namespace`, so clients can route
them. Function names that collide across namespaces or with top-level
functions are rejected. Mid-conversation `system` and `developer` message
items are accepted as in Chat Completions. Standard Responses request fields
with
no native effect are accepted and ignored so conforming clients interoperate
(for example Codex): `reasoning.summary`, `text.verbosity`,
`client_metadata` and `prompt_cache_key`.
`include: ["message.output_text.logprobs"]` enables generated-token scores;
other string entries in `include` are accepted without native effect.
`store` and `background` must be false when present; server-side conversations
and `previous_response_id` remain unsupported.

Function-call output accepts either a text string or an array of `input_text`
and `input_image` parts. Images stay inside the corresponding tool result;
image-only output and interleaved text/images are supported. Historical
`custom_tool_call` items and their `custom_tool_call_output` use the same
association and output parts; the custom call's free-form `input` is retained
as literal tool-history data. This does not enable custom-tool generation.
Chat Completions also accepts `image_url` parts in `role:"tool"` content.
Existing text-string outputs keep their prompt representation. Images remain
unsupported in assistant/system/developer messages. Image resolution is
model-owned: `detail` accepts `auto`, `low`, `high` and `original`. For Qwen
models, `low` scales the image down to fit within 512 × 512 pixels and keeps its
aspect ratio, so it uses at most 256 merged image tokens. The model's
65,536-pixel minimum still applies, so a very small or very narrow image can be
enlarged, but `low` never uses more pixels than `auto`. The other values behave
as `auto` and use the model's full resolution range. A `low` request and an
`auto` request for the same image share the cached prefix when both resize it to
the same size. Otherwise they share only the prompt text before the image. File
IDs and `input_file` parts remain unsupported.

Responses report `incomplete` with reason `max_output_tokens` when generation
hits its limit. Otherwise they report `completed`. `stream: true` sends typed
SSE events with consecutive `sequence_number` values: lifecycle, output items,
text/reasoning deltas and terminal status. Local reasoning is exposed as
`reasoning` items with `summary_text`; visible answers use `output_text`.
Disconnects cancel generation through the same scheduler as Chat Completions.

The official [OpenAI Python SDK](https://github.com/openai/openai-python) is
included in `nix develop`. Use the model name from `/v1/models`
(for example, `qwen` with `--served-model-name qwen`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
for event in client.responses.create(
    model="qwen", input="Hello", store=False, stream=True
):
    if event.type == "response.output_text.delta":
        print(event.delta, end="", flush=True)
    elif event.type == "response.failed":
        raise RuntimeError(event.response.error.message)
```

The other compatibility routes are deliberately limited:

| Route | Supported request | Output limit |
| --- | --- | --- |
| `/v1/completions` | One prompt string, buffered or SSE completion | `max_tokens` |
| `/v1/messages` | Text, image, thinking and tool blocks, optional text system instructions and custom tools; buffered or SSE | `max_tokens` |
| `/completion` | One prompt string, non-streaming completion | `n_predict` |

All four routes validate the loaded model, positive integer limits and shared
sampling controls. `/completion` rejects streaming; all reject multiple
candidates. Streamed Messages send Anthropic SSE events: `message_start`,
`content_block_start`/`content_block_delta`/`content_block_stop` for
`thinking` (`thinking_delta`), `text` (`text_delta`) and `tool_use`
(`input_json_delta`) blocks, then `message_delta` with `stop_reason` and the
complete usage, and `message_stop`. `message_start` reports zero usage because
prompt accounting is final only at the end. A failure after the headers sends
an `error` event. Responses and Messages honor the server's thinking defaults.
Messages accepts `thinking.type` (`enabled`, `adaptive` or `disabled`);
`adaptive` keeps the server's thinking default. With `enabled`,
`budget_tokens` caps the reasoning (see Reasoning controls), and the answer
follows. The effort stays the server's unless `output_config.effort`
sets it. Reasoning is returned as a `thinking` block
before the `text` block, with an empty `signature`, for every accepted
`thinking.display` (`summarized`, `omitted` or `updates`). Replay assistant
`thinking` blocks unchanged so later turns reuse the cached prompt.
`output_config.effort` (`low`, `medium`, `high`, `xhigh` or `max`) sets the
reasoning effort used while thinking is on; it never enables thinking. Other
`output_config` members are rejected. Messages maps custom `tools`
(`input_schema`) and `tool_choice` (`auto`, `any`, `tool`, `none`, with
`disable_parallel_tool_use`) onto the Chat tool path, so framing, schema
constraints and cache reuse match Chat Completions. Calls are returned as
`tool_use` blocks with `stop_reason: "tool_use"`; replay them unchanged with
the following `tool_result` blocks. Server tools such as `web_search` are
rejected. Messages accepts `image` blocks in user turns and in `tool_result`
content, with a `base64` source (PNG, JPEG or WebP) or an HTTPS `url` source,
under the same limits and model requirements as Chat Completions images;
images in assistant turns, `file` sources and `document` blocks are rejected.
Completions routes accept `stop`;
Messages accepts `stop_sequences`. Responses has no stop-sequence field.
`POST /v1/messages/count_tokens` accepts the same text, images, system, thinking and
tool history as Messages and returns `{"input_tokens": N}` after rendering the
model's chat template. `max_tokens` is optional; `stream: true` is rejected.
The count includes cached prompt tokens and does not generate, prefill or
change the conversation cache. Prompts may exceed the configured execution
context so clients can size them before trimming; generation still enforces
the context limit. Images use the same resizing and visual token expansion as
generation, without running the vision encoder; the matching projector must
be loaded. Models without image support reject image counts with 400.
Backends without chat counting support return 501. `/infill` still returns 501 because
suffix-conditioned infill is not implemented.

Raw Completions accepts `stream: true` and
`stream_options: {"include_usage": true}`. The final usage event reports prompt,
cached and completion token counts before the `[DONE]` sentinel. Local benchmark
clients can set `ignore_eos: true` to generate exactly `max_tokens`; context
capacity remains the hard limit. Chat Completions, Responses, Messages and
`/completion` reject `ignore_eos`: Raw Completions owns the fixed-length
contract. `GET /v1/models` reports that configured limit as `context_length` on
the loaded text model.

`ignore_eos` measures decode past the model's stop tokens, which speculative
backends do not accelerate: verification ends its accepted run at every EOS it
emits, so each crossing clips the draft window. Expect decode near the
autoregressive rate in that region, not the rate the same model reaches on an
ordinary continuation.

## Continuing a cut assistant turn

Mistral 5 Nano and Qwen-template models (including Qwen3.8 27B and Flash-Next) accept
`continue_final_message: true` on Chat Completions. Supply the original
conversation followed by the partial assistant message. The template leaves
that assistant turn open and omits the end marker and new generation prompt.
`add_generation_prompt` is implicitly false; explicit false is accepted, while
true conflicts and returns 400 `invalid_continue_final_message`. Without
continuation, `add_generation_prompt` remains ignored and Chat still adds its
normal generation prompt.

```json
{
  "model": "served-model",
  "messages": [
    {"role": "user", "content": "Count from 1 to 10."},
    {"role": "assistant", "content": "1 2 3 4"}
  ],
  "continue_final_message": true,
  "stream": true,
  "max_tokens": 128
}
```

Qwen preserves partial answer whitespace, including spaces at the cut.
On Mistral 5 Nano a plain answer prefix without a saved thought starts
after an empty closed thought. The template drops trailing spaces from
that prefix so the next token can include its leading space.
The response contains only new text. Prior assistant text counts as prompt
usage; `max_tokens` and completion usage cover the new generation. The final
assistant's **content field presence selects the phase**:

- `content` absent or null keeps reasoning open, including an empty thought.
  Supply the prior thought as `reasoning_content`; its leading and trailing
  whitespace is preserved verbatim. New tokens remain `reasoning_content`
  until thinking closes. The reasoning budget includes the prior thought.
- `content` present as a string, **even `""`**, means reasoning has closed.
  The answer continues and no reasoning budget is started. In particular,
  use `"content":""` for a cut immediately after the reasoning close.

Chat responses report the final phase in the top-level Gufo extension
`"gufo":{"reasoning_open":true|false}`. Streaming includes it on the final
choice chunk (the one with `finish_reason`), independently of usage reporting.
Use this field when saving a turn for another resume: set assistant `content`
to null when true, or to the accumulated answer string (even `""`) when false.
A close followed only by separator whitespace emits no content delta, so
absence of a content delta alone cannot determine the phase. Buffered
continuations with open reasoning return `content:null`; ordinary buffered
responses retain their existing content values, including `""` for an open
thought, and must be normalized using `gufo.reasoning_open` before replay.
The OpenCode helper applies this normalization to its saved joined turn.
If a stream disconnects before its final choice chunk, the final phase may
be unknown when no answer text has arrived.

Qwen trims closed reasoning and appends its standard `\n</think>\n\n` close.
Without reasoning the partial answer follows the empty
`<think>\n\n</think>\n\n` block. Mistral 5 Nano preserves the saved thought
between its `[THINK]` and `[/THINK]` tokens.
Keep the original thinking, effort, history-preservation, tools, sampling and
abliteration settings to preserve the original prompt and execution context.

The exactness contract is **greedy continuation for cuts inside reasoning or
content**, subject to text-level retokenization at the cut and canonical
closed-reasoning framing. It does not promise byte-for-byte replay for a cut
inside a nonstandard reasoning separator. Presence/frequency penalties count
replayed generated reasoning and answer tokens, including the standard close
when it was generated; original user/system prompt tokens do not count as
newly generated text. Repetition penalties retain their prompt/history window.
A new request does not restore the original stochastic RNG position: reusing
a seed is not sufficient for stochastic continuation equivalence.

Stop matching carries at most `max_stop_length - 1` bytes from the active
visible channel: the thought while reasoning is open, or the answer once it
is closed. Thus prior `E` plus newly generated `ND` matches stop `END`. Prior
bytes are never returned, even when a potential match fails or generation
ends early. An empty answer does not inherit a suffix from closed reasoning.

Partial tool syntax can be supplied as assistant **content**, including a cut
inside `<tool_call>` or an argument. Both the parser and the constraint grammar
consume prior plus new bytes; the response exposes reconstructed structured
calls with complete names/arguments, while text fields never echo the prefill.
The normal request/context limits bound the prefix. A prefix inconsistent with
its declared tool grammar is rejected as `invalid_prompt`. Structured
`tool_calls` on the continued message, already completed tool envelopes in its
content, `score_assistant`, and `response_format` are rejected: they do not
provide a supported unfinished text prefix. Earlier completed tool turns in the
conversation remain supported. Client message text is always tokenized as text,
including literal control-token spellings.

`POST /v1/messages` automatically treats a trailing assistant message as this
same prefill. String content or a final text block continues the answer; even
an empty text block after thinking closes reasoning. A last `thinking` block
continues reasoning, including an empty thinking block. Any thinking block
after any text block (`text`, `input_text`, or `output_text`) anywhere in the
final assistant message returns 400,
including empty text/thinking blocks and a later return to text. Streaming
uses `thinking_delta` until the close, then `text_delta`. The count-tokens route
uses the same open prompt. Other model families return 400 `unsupported_continue_final_message` for either API. Responses keeps
its existing behavior; it has no same-turn prefill control in this adapter.

Cache lookup uses the complete rendered token sequence, including the partial
assistant turn. When its IDs match retained/live state, it can reuse that state.
Text replay does not carry original generated token IDs: BPE may merge across
an old token boundary or across template whitespace, and literal special-token
spellings are intentionally encoded as ordinary text. Reuse then stops at the
longest identical token prefix and resumes from an available checkpoint before
it; the rest must be prefilled. This can cost more than the final token if no
nearby checkpoint is available. Changed IDs can also change greedy output, so
byte-level prompt equivalence alone does not guarantee identical generation.
Raw token continuation is not implemented.

`tools/serving/opencode_resume.py` is a stdlib test helper. OpenCode exports
`{info, messages:[{info,parts}]}`, but not the final provider-transformed system
prompt and tool schemas. The helper therefore requires the **captured original
Chat Completions request body**, preserving its messages, tools and settings,
and appends the exported cut assistant text/reasoning. A text part's presence,
even when empty, creates `content` and closes reasoning; without a text part
it omits `content`. The helper rejects reasoning after any text part. See the pinned upstream
[export implementation](https://github.com/anomalyco/opencode/blob/3a90639cb57619a21e59f544b3e8d23ffed56f48/packages/opencode/src/cli/cmd/export.ts),
[request preparation](https://github.com/anomalyco/opencode/blob/3a90639cb57619a21e59f544b3e8d23ffed56f48/packages/opencode/src/session/llm/request.ts),
and [provider dispatch](https://github.com/anomalyco/opencode/blob/3a90639cb57619a21e59f544b3e8d23ffed56f48/packages/opencode/src/session/llm.ts).
Gufo has no request-body dump option; capture the original JSON on the client or
proxy. Exports with structured tool parts cannot recover the original raw
partial call and are refused. The export must end at the cut assistant turn.

```sh
# Offline: prepare and inspect the reconstructed request without contacting a server.
python3 tools/serving/opencode_resume.py ses_example --export session.json \
  --request captured-request.json --output resumed.json --dry-run

# When an inference run is permitted, remove --dry-run and supply an explicit URL:
# --endpoint http://HOST:PORT/v1/chat/completions
# GUFO_API_KEY supplies optional bearer authentication.
```

New reasoning/text streams to stdout. The output JSON retains the request,
joined assistant turn, usage and finish reason; a disconnect retains the joined
partial result with `complete: false`. It never changes OpenCode's session or
executes returned tool calls. `complete` describes receipt of the terminal
stream event, not whether a length-limited answer is finished.

Before release, compare an uncut greedy reply against the same reply cut at N
tokens and resumed, on both Qwen adapters: answer-only, inside reasoning,
after reasoning, split tool tags/arguments, Korean and whitespace boundaries.
Check new-only buffered/SSE output, prior reasoning budgets, prompt usage,
cache hit IDs/frontiers, retained/live/disk state and retokenization costs.
Include `long-context` and `cache` functional cases and replay the affected
coding-agent workflow with `tests/functional/pi_agent.py`; retain sessions and
inspect actual tool results. Use matched main controls for affected timings,
plus numerical quality and the standard speed benchmark. These GPU/model
checks must run in a separate authorized window, not beside live production.

## Chat Completions Adapter

`POST /v1/chat/completions` accepts the common compatibility subset:

- `model`
- `messages`: `system` and `developer` messages may appear at any position.
  Agent clients such as Codex send them mid-conversation after context
  compaction or when session settings change.
  Qwen's template accepts only one leading system turn, so Qwen models hoist
  them into it in their original relative order. That changes the prompt head:
  the request that introduces such a message is prefilled again, and later
  requests that keep it reuse the whole prompt
- `max_tokens` or `max_completion_tokens`
- `temperature`
- `top_p`
- `seed` controls sampling. Reproducing a solo run also requires matching
  session state and cache history. Concurrent speculative decoding can
  change sampled output. On Flash-Next EXL3, more than eight verification
  rows in a single pass can change the order of arithmetic and a close
  greedy choice. This can happen with MTP, fixed-width drafting or a mix
  of sampled and greedy requests. Adaptive all-greedy DFlash2 batches
  stay within the eight-row boundary.
- `stop`: null, one string, or an array of up to four strings
- `stream`
- `stream_options.include_usage`
- `return_progress` (see [Prompt progress](#prompt-progress))
- `tools` and `tool_choice` when supported. Function tools accept the nested
  Chat Completions shape and the flat Responses-style `{type,name,parameters}`
  shape. Missing or null `parameters` become `{}`. `parametersJsonSchema` is
  accepted as an alias for `parameters`. Flat definitions retain all function
  fields, including `strict`. A function name holds 1-64 printable ASCII
  characters and may use any of them except a space, `<`, `>`, `"` and `\`,
  which frame a rendered call; dotted and namespaced names such as
  `github.create_issue` are accepted. OpenAI itself documents a narrower set
  for this field, so a name outside `[A-Za-z0-9_-]` is portable to gufo but not
  to every OpenAI-compatible service. Historical names in assistant
  `tool_calls` and Responses `function_call` items are preserved verbatim,
  including Unicode and names absent from the current tools. This does not
  authorize new calls to them. History still requires a non-empty string name and
  JSON-object arguments; embedded NUL names are unsupported. Malformed history
  and invalid declarations return 400 before generation.
- shared top-k, min-p, repeat, frequency and presence sampling controls

Streaming objects use `chat.completion.chunk` and end with the compatibility
sentinel expected by common clients.

### Video input

Qwen models with a loaded vision encoder (Qwen4, Qwen3.8 Flash-Next and
Qwen3.8 27B) accept video parts in `user` and `tool` messages of
`/v1/chat/completions`:

```json
{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,...", "fps": 2}}
```

`url` is a base64 data URL (`video/mp4`, `video/webm`, `video/quicktime`,
`video/x-matroska`) or a public HTTPS URL, read with the same destination
checks as images. Encoded videos share their own 64 MiB request budget and the
request's 15-second read deadline; decoding all videos of a request has 60
seconds. A base64 video also counts toward the request body, 8 MiB by default
(about 6 MB of video): raise `--max-request-bytes` to send larger data URLs,
or send an HTTPS URL. MP4/MOV and
Matroska/WebM containers with H.264, HEVC, VP8, VP9 or AV1 video are decoded.
Only the video stream is read: an audio track is ignored (the models have no
audio encoder), and it costs no decode time. Phone videos are shown upright
from their display rotation.

Sampling follows the checkpoint's video processor: `fps` frames per second
(default 2, any positive rate up to 1000) of the source rate (24 when the
container states none), at least 4 and at most 768 frames and never more
than the video holds, spread uniformly over the whole video. A video with
fewer than 2 frames is rejected. All sampled frames share one size whose
total over the frames lies between 4,096 and 25,165,824 pixels, in multiples
of 32 pixels; frames are paired in time (an odd last frame is repeated). Each
pair becomes `<t seconds><|vision_start|>` plus one soft token per 32x32
pixels and `<|vision_end|>`, where `t` is the pair's mean time to one
decimal, so the model sees the order and timing of the frames. For example
a 10-second 640x360 clip sampled at 2 fps gives 10 pairs of 640x352 frames,
2,200 soft tokens plus about 100 framing tokens. Video tokens count toward
the context and `usage.prompt_tokens`; a video that does not fit the context
is rejected. `/v1/models` lists `video` in `input_modalities` and `/props`
sets `modalities.video` when video parts are accepted.

The decoded, sampled and resized frames are reused across requests that send
the same bytes at the same `fps` (a separate 256 MiB CPU cache beside the
image cache; `cache_prompt: false` bypasses it). The continuation identity
covers every frame's pixels and the frame layout, so two videos never share a
cached continuation even with identical text.

### Prompt progress

Streaming `/v1/chat/completions`, `/v1/completions` and `/v1/responses` requests accept
llama-server's `return_progress: true`. Before the first token, the stream
carries chunks with an empty delta (Chat) or empty text (Completions) and a
top-level `prompt_progress` object:

```json
{"prompt_progress": {"total": 4096, "cache": 1024, "processed": 2048, "time_ms": 850}}
```

`processed` includes cached tokens; a full cache hit reports `processed == total`.
`time_ms` measures prompt-processing wall time. Updates follow prefill chunks;
a slow client receives only the newest pending update. Responses uses
`response.in_progress` events. Omitted, false or null disables progress;
other non-boolean values return 400. Buffered requests ignore the flag.
Disabled progress adds no progress queue updates or consumer wakeups.

The adapter must not implement a second inference path. It converts messages
into the same prompt and sampling structures used by `/v1/responses`.

Frequency and presence penalties count every committed token generated in the
current request, excluding its prompt. Repetition penalties use `repeat_last_n`
and may include prompt tokens. Setting that window to zero disables only the
repetition penalty. Speculative rejection discards tentative counts; seeded
sampling replay retains independent request histories.

API ranges: temperature `[0, 2]`, top-p/min-p `[0, 1]`, frequency/presence
penalties `[-2, 2]`, `han_scale` `(0, 1]`. Top-p zero keeps the highest-probability token (or
`min_keep` tokens). Setting temperature to zero retains configured penalties;
omitted controls keep their model/CLI defaults.

Typical acceptance speeds up speculative decoding of random-sampling
requests on Qwen3.8-Flash-Next with MTP. It is off by default: start the server with `--typical-acceptance on` or send
`typical_acceptance: true` (a Gufo extension; a boolean, `null` inherits). A
draft that fails the MTP rejection test is kept when its probability p under
the request's sampling distribution (after its filters, penalties and
temperature) satisfies p >= min(0.09, 0.3 * exp(-H)), H being that
distribution's entropy (Medusa's typical acceptance). Tokens the filters
remove are never kept. Three guards keep the exact rule (after Kyojin
`9f1b368` and `2484e31`):

- copied drafts: prompt-lookup copies are always verified exactly;
- thinking: while a request that starts in its reasoning phase is still
  reasoning (until Qwen's `</think>` or `<tool_call>`, as for
  `han_scale_scope: answer`), only the exact rule applies. Raw
  `/completion` and `/v1/completions` prompts never track reasoning, so
  there the whole output is answer;
- repetition: a draft that would complete a 12-token sequence the reply
  already generated (a continued reply's own text included) at least twice
  in its last 2048 tokens is not relaxed.
  That refusal also makes the next 512 generated tokens exact, a window that
  doubles on each later refusal up to 16384. The window belongs to one
  request: a continuation sent as a new request starts without one (the
  continued text still counts toward its 12-token history).

The output then no longer follows the sampling distribution exactly.
On other backends, the server logs a warning for the server option or the
first explicit generating request. Traces and `/props` report the applied
value, which is false for greedy sampling.

Every text request's reply is watched for generation loops, in the shared
scheduler path, so Qwen 27B and Flash-Next behave alike. Two rules run (after
exllamav3 `805caee` and Kyojin's `loopguard`):

- period: rolling hashes of 6-token sequences find candidate repeat periods,
  allowing 5% drift between copies (edits). A run is a loop after 8
  repetitions spanning at least 8192 tokens, or 4 (near-)exact repetitions
  spanning at least 1024 tokens. Copies that differ by prompt content not
  generated before (answer options, list items) are transcription, not a
  loop, and over a tiny vocabulary only (near-)exact repetition counts;
- line: inside an open thinking block, a line of at least 40 non-space
  characters seen 3 times (outside a ``` code fence) is a loop. Unlike
  Kyojin's rule it is bounded: each sighting must come within 16 KiB of
  thinking text after the previous one, and lines over 1 KiB are not
  counted.

Each detection is logged at INFO as `event=loop_detected request=ID
phase=reasoning|answer rule=period|line period=N repeats=N
generated_tokens=N action=...`, at most once per phase, also when nothing
acts on it, so logs show how often the guard would fire. The loop guard is
off by default, because code and JSON can repeat legitimately: start the
server with `--loop-guard on` or send `loop_guard: true` (a Gufo extension;
a boolean, `null` inherits). Then a loop inside thinking closes the block:
the next tokens are the model's forced reasoning end (Qwen's `\n</think>`,
after the current UTF-8 character completes), as when a reasoning budget
runs out, and the reply continues with its answer (`action=close`). The
guard needs the reasoning phase tracked, so a greedy request with the guard
on also leaves Gufo's unmodified-argmax fast paths, as with a reasoning
budget; requests with the guard off are unchanged. A speculative step is
published whole first: when the step itself ends reasoning after the loop
(a `</think>` or a tool call), nothing is forced (`action=closed`), and
otherwise the forced end follows the step. A thinking block whose reasoning
the sampler already ended where the monitor saw no end token (a close a
grammar accepted as text) ends the reply instead (`action=stop`). The
guard is per request: a continued reply (a new HTTP request) starts with
fresh detectors, as typical acceptance starts a fresh exact window. A loop in the answer
ends the reply (`action=stop`) with the internal finish reason
`loop_detected`: Chat Completions and Completions report `finish_reason:
"stop"`, Messages `stop_reason: "end_turn"` (or `tool_use`), Responses a
completed response (a stream whose stop cut a tool call it had already
opened ends `incomplete`, as for a stop sequence); the native `/completion` reports `stopped_eos: false`
and the Gufo `stopped_loop: true`. Chat usage reports Gufo `loop_detected`,
`loop_closed_reasoning` and `loop_stopped`, traces record the finish
`loop_detected`, and `/props` reports the default `loop_guard`. Raw
`/completion` and `/v1/completions` prompts never track reasoning: their
whole output is answer, so a loop there stops the reply.

The Han scale lowers the probability of CJK ideographs, for example Chinese
characters in Korean replies. Start the server with `--han-scale X` or send
`han_scale` (a Gufo extension; `null` inherits) with X in `(0, 1]`; 1 disables
it. Each token whose bytes write a Han character (CJK Unified Ideographs,
Extension A, Compatibility Ideographs, Extensions B-H), or end in a UTF-8 lead
byte or prefix that can only start one, has `ln(X)` added to its logit after
the penalties and before temperature and the top-k/top-p/min-p filters: its
temperature-1 probability is multiplied by X (then renormalized), its
probability at temperature `T` by `X^(1/T)`, and greedy requests take the argmax
of the offset logits, so the effect is continuous down to greedy. Hangul, jamo,
kana, CJK punctuation and fullwidth forms are never scaled. Speculative
verification uses the scaled target, so outputs follow the scaled
distribution (exactly, unless typical acceptance is on); Flash-Next MTP and
Qwen 27B DFlash drafts are ranked with the same offset.
Returned logprobs stay the raw model log probabilities, as with penalties.
Qwen 27B and Qwen3.8-Flash-Next apply it; other models ignore it, and the
option logs a warning there. The loader logs `event=han_tokens_prepared` with
the size of the scaled token set. The server option `--han-scale-extra-token TEXT`
adds tokens decoding to exactly TEXT or a single ASCII space followed by TEXT
to this set. These tokens follow the same scale and scope as the ideographs.

`--han-scale-scope SCOPE` and the request field `han_scale_scope` (a Gufo
extension; `null` inherits) choose where the scale applies: `all` (the
default) offsets every generated token, `answer` none while the reply is
still in its reasoning phase and `ln(X)` from the token after reasoning ends.
Reasoning ends where a reasoning budget would stop counting: at Qwen's
`</think>` or `<tool_call>` token, at a forced budget end, or where a tool or
response-format grammar leaves its reasoning phase (a close spelled as text).
Only Chat, Responses and Messages requests that start in their reasoning phase
(thinking on) have one; a reply without reasoning, and a `/completion` prompt,
are all answer. Speculative decoding applies the offset of each position:
when a draft contains the reasoning end, the rows after it are verified, and
Flash-Next MTP and 27B DFlash drafts ranked, with the answer offset, so
outputs follow the scoped distribution exactly. The scope changes sampling
only, never cached KV state. Traces record the applied scope: `all` for a
request without a tracked reasoning phase.

### Logit-bias profiles

`--logit-bias-profiles DIR` (Qwen 27B and Qwen3.8-Flash-Next; other models
fail startup with it) loads every `*.json` file directly in DIR as one named
token-set bias, for example
[`docs/examples/logit-bias/wait.json`](examples/logit-bias/wait.json):

```json
{"format": "gufo-logit-bias-v1", "name": "wait", "scope": "reasoning",
 "bias": -4.0, "strings": ["Wait", "Hmm", "Alternatively"]}
```

- `format` must be `gufo-logit-bias-v1`; `name` (1-64 letters, digits, `_`,
  `-`, `.`) must be unique across the directory. Unknown keys, a missing
  field, a bad scope or an out-of-range value fail startup with the file named.
- `bias` is the additive logit offset, a number in `[-100, 100]`; negative
  values suppress.
- `scope`: `all` every generated token, `answer` only after the reasoning
  phase ends (as `han_scale_scope: "answer"`), `reasoning` only inside it.
  The phase is the one the Han scale's answer scope tracks; a reply without
  reasoning, and a `/completion` prompt, are all answer, so `reasoning` sets
  never apply there.
- `tokens` lists vocabulary ids; an id outside the vocabulary fails startup.
- `strings` expand at load time: a token matches when its decoded text, after
  removing leading ASCII whitespace (space, tab, CR, LF), equals the string
  exactly. Case, punctuation and trailing whitespace must match, so list each
  variant (`"Wait"`, `"wait"`, `"Wait,"`); a word the tokenizer splits into
  several tokens matches nothing.
- A profile needs `tokens` or `strings` and must resolve to at least one
  token. The loader logs `event=logit_bias_profile` with each profile's token
  count (`string_tokens` from strings), and `/props` lists the loaded
  profiles under Gufo's `logit_bias_profiles`.

Chat Completions, Responses, Messages and `/completion` requests select up to
8 loaded profiles with the Gufo field `logit_bias_profiles` (an array of
names) and may replace a selected profile's bias with
`logit_bias_overrides` (an object from a selected name to a bias in
`[-100, 100]`):
`{"logit_bias_profiles": ["wait", "hmm"],
"logit_bias_overrides": {"wait": -6}}`.
An unknown name returns 400 `unknown_logit_bias_profile`; a name selected
twice, more than 8 names or an override of an unselected profile return 400.
The OpenAI `logit_bias` map (a decimal token id string to a bias in
`[-100, 100]`, at most 1024 entries) is accepted on these models as one more
set with scope `all`; malformed keys or values and ids outside the
vocabulary return 400 `invalid_logit_bias`. `null` fields select nothing.

Overlapping sets add. The offsets are added after the penalties and the Han
offset, before temperature and the top-k/top-p/min-p filters, exactly like
the Han scale: greedy requests take the argmax of the offset logits, and an
active set takes every request off the unmodified-argmax fast paths. Every
sampling path applies them identically (CPU sampler, Qwen 27B GPU sampler and
DFlash proposals, Flash-Next MTP proposals and verification), each
speculative row with the offsets of its own phase, so outputs follow the
biased distribution exactly. Returned logprobs stay raw. Traces record the
combination as `sampling.logit_bias` (`name=bias` in name order, then the
OpenAI map). Models without the Han scale keep rejecting a nonempty
`logit_bias` and the profile fields as unsupported.

With `--allow-profile-updates` the server also changes these profiles while
it serves (Qwen 27B and Flash-Next):

| Method | Path | Body | Reply |
| --- | --- | --- | --- |
| `POST` | `/v1/logit-bias/profiles/{name}` | a profile file's JSON | the profile's `logit_bias_profiles` entry |
| `DELETE` | `/v1/logit-bias/profiles/{name}` | none | the removed profile's entry with `"deleted": true` |

The body is validated exactly as a file of `--logit-bias-profiles` (format,
keys, scope, bias, ids, strings expanded against the vocabulary) and its
`name` must equal the path's. A POST naming a loaded profile replaces it.
Errors: `invalid_profile_name` and `invalid_logit_bias_profile` (400),
`unknown_logit_bias_profile` (404), `payload_too_large` (413, a body is at
most 1 MiB) and `unsupported_profile_update` (400) on other models. The
server holds at most 256 profiles (`kMaxLogitBiasProfiles`, as a directory).
Each update builds a new catalog with an empty combination cache: a request
resolves its offsets when it is parsed and keeps them, so a running request
never sees the change, and no later request receives an array built from a
replaced profile (the device copies follow the new array). Uploads live in
memory until restart. Without the option the paths answer 404; with
`--api-key` they need the key.

Tool calls are emitted only for declared functions when `tool_choice` allows
calling tools. With `auto`, ordinary text and reasoning remain allowed; once a
call starts, decoding constrains its name and argument format. Non-strict tools
keep optional arguments optional. Open nested objects retain native syntax and
declared requirements/types, including nested fields; unsupported schema
keywords remain guidance. Unsupported property-admitting rules, including
conditional branches, leave those objects open without discarding declared
requirements. Union and untyped arguments keep the native syntax, as in
llama.cpp: when the union admits strings the value is raw text, and its typed
alternatives (such as `null` or an object) are tried before the string, so Qwen
cannot return the literal string `"null"` for a string/null union.
A model with a native call syntax never switches to a JSON
envelope, whatever the schema, strict flag or tool choice: as in llama.cpp
`common/parsers/qwen3-coder.cpp`, every call uses the chat
template's syntax and no instruction is added to the prompt. Native tags enforce
what they can carry. A string parameter whose `pattern` cannot be enforced is
raw text; other values follow the supported parts of their schema, or any JSON
value of their types when nothing can be enforced. Qwen tags carry no type, so
Qwen generates declared parameters only. A value that must contain the native closing tag cannot be
written natively. Only runners without a native syntax use the JSON envelope.
Historical calls render typed argument values with the chat template's
`tojson` spelling (`", "` and `": "` separators, raw UTF-8), as llama.cpp's
Jinja runtime does. Cache reuse requires identical tokens; normalizing an
assistant's formatting can require replaying that suffix.
Constrained JSON keys follow schema order, with additional
keys last. Impossible strict schemas
are rejected before generation.
`tool_choice: "required"` and named choices constrain decoding to a declared
call, with the same argument syntax as `auto`. Where
the backend cannot constrain sampling, an unmet `required` choice still returns
`tool_choice_unsatisfied` (HTTP 502, or an SSE error after streaming starts).
Stops and token limits terminate normally. Responses streams may retain a partial
call with `status: "incomplete"`; clients must execute only completed calls.
With no tools or `tool_choice:"none"`, tool markers are ordinary text and do
not interrupt reasoning or delay streaming.

Stop sequences match accepted output bytes, including reasoning and tool
markup, before streaming or response parsing. Partial prefixes are buffered;
matched sequences and subsequent text are excluded. OpenAI reports
`finish_reason: "stop"`; Messages reports `stop_reason: "stop_sequence"` and
the matched `stop_sequence`. EOS and length limits flush unmatched prefixes.
Interrupted tool calls are omitted; complete preceding calls are retained.
Usage includes the token completing the match. Each request has independent
matching state, including speculative batches; caches retain only correctly
labelled executed model state. Stops must be nonempty, at most 4 KiB each and
16 KiB combined. Messages allows up to 64 sequences.

Nullable Chat Completions defaults retain server settings, including sampling
and token limits. `logprobs: false`, empty `logit_bias`,
`response_format: {"type":"text"}` and `modalities: ["text"]` are accepted.
Token biases are supported only on Qwen 27B and Qwen3.8-Flash-Next
([logit-bias profiles](#logit-bias-profiles)); elsewhere they, and audio
output, return explicit errors.

### Generated-token log probabilities

Chat Completions accepts `logprobs: true` and an optional `top_logprobs`
integer from 0 to 20 (default 0). Each choice returns `logprobs.content`,
with `token`, `logprob`, UTF-8 `bytes`, and `top_logprobs` for each generated
token. Streaming choices carry the same metadata beside `delta`.

Raw Completions accepts an integer `logprobs` from 0 to 20. Its choices
return parallel `tokens`, `token_logprobs`, `top_logprobs`, and `text_offset`
arrays. Offsets count Unicode characters and continue across streaming chunks.
Zero requests only the selected token. Omitted/null settings disable collection;
Chat also accepts `false`. Positive Chat `top_logprobs` requires `logprobs: true`.

Responses accepts `include: ["message.output_text.logprobs"]` with optional
`top_logprobs` from 0 to 20 (omitted/null defaults to 0). It returns scores on
each `output_text` content part and on streaming `response.output_text.delta`
and `response.output_text.done` events. Content parts include UTF-8 `bytes`;
text events carry `token`, `logprob`, and `top_logprobs`. Without the include
entry, collection stays disabled even when `top_logprobs` is set.

Responses scores only tokens contributing to visible output text. Reasoning,
tool arguments, hidden framing, and terminal stop tokens receive no text
scores. A token spanning visible text and hidden framing is reported once,
with its original token spelling, on the first text span it contributes to.
Tokens sharing a split UTF-8 character are retained together when that
character is emitted. Buffered results and completed streaming content parts
carry the same scores.

```json
{"model":"gufo","input":"Hello","include":["message.output_text.logprobs"],"top_logprobs":3}
```

The formats and candidate ordering follow [vLLM v0.32.0](https://github.com/vllm-project/vllm/tree/v0.32.0).
Values use the target
model's raw full-vocabulary log-softmax, before temperature, penalties,
constraints, or sampling filters. Speculative tokens use their target verifier
rows, including residual corrections. Values below -9999 are serialized as
-9999. Chat and Completions metadata includes sampled stop/control tokens even
when their text is hidden, so concatenating metadata tokens need not reproduce
visible content.
Existing usage accounting is unchanged.

Collection adds vocabulary transfers and CPU reduction only when requested.
Metadata counts toward streaming buffer limits but not `--max-output-bytes`,
which bounds generated text; `max_tokens` bounds its size. Prompt logprobs,
full-vocabulary output and token-ID extensions are not supported. For example:

```json
{"model":"gufo","messages":[{"role":"user","content":"Hello"}],"logprobs":true,"top_logprobs":3}
```

A buffered Chat choice contains metadata like this (with `top_logprobs: 0`):

```json
{"index":0,"message":{"role":"assistant","content":"Hi"},"logprobs":{"content":[{"token":"Hi","logprob":-0.5,"bytes":[72,105],"top_logprobs":[]}]},"finish_reason":"length"}
```

For streaming Completions:

```json
{"model":"gufo","prompt":"Hello","logprobs":3,"stream":true}
```

Each SSE payload's choice carries the arrays alongside its text, for example
with `logprobs: 0`:

```json
{"index":0,"text":"Hi","logprobs":{"tokens":["Hi"],"token_logprobs":[-0.5],"top_logprobs":[{"Hi":-0.5}],"text_offset":[0]},"finish_reason":null}
```

### Assistant-message scoring

Chat Completions accepts the gufo extension `score_assistant: true` on
Qwen3.8-Flash-Next (other models return `unsupported_score_assistant`). The
last message must be an `assistant` message with non-empty text `content`;
the server scores that content token by token after the rest of the
conversation (teacher forcing) instead of generating. Each token's value is
the same raw full-vocabulary log-softmax as generated-token `logprobs`
(no temperature, penalties, Han scale or constraints; below -9999 serialized
as -9999). The request's `abliteration` object applies as in generation;
without one, scoring is OFF and runs no
[dynamic detection](#dynamic-abliteration).

The conversation before the scored message is rendered as for a new reply
with thinking disabled: the prompt ends with the template's empty thinking
block, `<|im_start|>assistant\n<think>\n\n</think>\n\n`, and the content
follows it exactly as the template renders the completed turn. The content
is tokenized as message text (control-token spellings stay literal); the
closing `<|im_end|>` is not scored. A greedy thinking-disabled reply to the
same conversation therefore scores, token for token, the `logprobs` it was
generated with, within prompt-versus-verification arithmetic differences.

```json
{"model":"gufo","messages":[{"role":"user","content":"Capital of France?"},{"role":"assistant","content":"Paris."}],"score_assistant":true,"max_tokens":0}
```

The response is a `chat.completion` whose choice has empty `content` and
`finish_reason: "stop"`, plus a top-level `score`:

```json
{"score":{"tokens":[{"token":"Paris","id":59604,"logprob":-0.03},{"token":".","id":13,"logprob":-0.41}],"token_count":2,"logprob_sum":-0.44}}
```

`usage.completion_tokens` is 0 and `cache_persist` is `false`. `logprobs`
and `top_logprobs` do not apply: each scored token reports its own logprob
only.

`score_max_tokens` (an integer from 1 to 1024, only with `score_assistant`)
scores only the first that many tokens of the content as the server
tokenizes it; `tokens` and `token_count` then cover those tokens. Shorter
content scores every token.

Reasoning. A scored message with `reasoning_content`, or a request with
`score_reasoning: true` (a boolean, only with `score_assistant`), scores
inside a thinking turn: the conversation before it is rendered with thinking
on, at the request's `reasoning_effort` or the server default, so the prompt
ends with `<|im_start|>assistant\n<think>\n`. Then:

- with `reasoning_content` and without `score_reasoning`, the reasoning
  follows trimmed, then `\n</think>\n\n`, and the content is scored as the
  turn's answer, exactly as the template renders the completed turn (the
  answer after a given trace); the newline is tokenized with the reasoning,
  as whole-text tokenization joins it to a final punctuation mark;
- with `score_reasoning`, the reasoning follows verbatim (it may be empty)
  and the content is scored as its continuation inside the thinking block,
  which nothing closes (the next thought after a trace prefix).

The reasoning is tokenized as message text, separately from the content: cut
a trace where a pre-token ends (after the blank line that ends a thought, as
`tools/qwen4exp/abliteration/recheck_objective.py` does) so the two
halves tokenize as the whole would. Thinking turned off (`reasoning_effort:
"none"`, `enable_thinking: false`) returns 400 here, as explicitly enabled
thinking does for a scored message without reasoning. The reasoning is part
of the prompt (a long trace is prefilled in ordinary chunks first, and the
prompt checkpoints it retains may serve a later request that extends it), so
`score_max_tokens` and the 1024-token limit apply to the content alone.

Limits: at most 1024 scored tokens (after `score_max_tokens`); the prompt
plus all but the last scored token must fit the context. `max_tokens`/`max_completion_tokens` must be 0
or omitted. `stream`, `stop`, `tools`, `response_format`, images, `n > 1`,
explicitly enabled thinking without reasoning (above) and a scored message
with `tool_calls` return 400.

Execution: a prompt of at most 1024 unfed tokens (after any reused prefix)
is not prefilled on its own. The scoring work unit feeds it together with
the scored tokens in prompt (prefill) passes that return the logits of every
row from the prompt's last row on, at most 256 logit rows per pass; a longer
prompt first prefills in ordinary chunks, between other requests' work, down
to its last 1024 tokens. A prefill pass streams the routed
experts once for all its rows, so a pass costs about 0.2 s plus 0.8 ms per
row, where verification passes cost about 4.5 ms per row at any width. Row
r's logits score token r+1; the first token is scored on the prompt's last
row. The rows therefore carry prompt arithmetic: they agree with the
`logprobs` of a greedy generation (verification arithmetic) to numerical
error, not bit for bit. The device reduces each logit row to its target's
log-softmax (the row maximum, then the sum of FP32 exponentials accumulated
in FP64, then the target term in FP64), within about 1e-5 of the FP64
reduction generated `logprobs` use; a row holding NaN or +inf, or no finite
value, fails the request as it would there. Only those values, and the
frontier row, come to the host. A short prompt
and a 150-token answer cost one pass, a 1024-token answer four or five (a
pass that another follows ends on a selection block), run as one
work unit between other requests' decode rounds. The first scoring request
allocates the 256-row head output (about 254 MB) and per-row target and
result arrays; a server that never scores never allocates them. Only a prefilled
prompt may be cached, as with `cache_persist: false`; a
prompt fed with its scored tokens leaves none, and the scored tokens are
never published to the continuation cache or written to disk.

Scoring requests ready at the same time run as one work unit of up to 32
requests whose unfed rows (prompt rest plus scored tokens but the last) fit
one prefill pass (4,224 rows, or the context if smaller). Flash-Next scores
such a unit in packed passes: the embedding, routed and shared experts and
output head run once over every request's rows, so the expert weights stream
once per pass instead of once per request, while each request's mixers,
attention or GatedDeltaNet, PLE and combines (with its own `abliteration`
settings) run on its own rows and session state as its own prefill pass
would. Values therefore match unpacked scoring to numerical error. Packed
sessions skip the MTP draft block and are reset before their next request.
KVarN (`--kv-cache-type kvarn-*`) and image sessions, and a request longer
than one pass, are scored on their own. The packed head runs 256 rows at a
time, each group reduced on the device before the next. A scoring unit takes turns with generating requests as a prefill
chunk does: it runs when no generator is due or once their decode time from
the previous unit is spent, and a unit at least the prefill policy's
`decode_time_share_min` long buys them as much decode time, capped at
`decode_time_share_max`. Scoring units and other requests' prefill chunks
alternate, so neither holds the other back; with nothing prefilling, scoring
units run back to back. Scoring requests
neither wait for nor lead a shared prompt prefix.

A server dedicated to scoring (for example SPSA training with
`tools/qwen4exp/abliteration/spsa.py`) does not need the production
context, and packing needs many resident sessions:

```sh
gufo serve --sessions 32 llm --model <model> --context 8192
```

with native RoPE (no `--enable-yarn`; scores then differ from a 1M YaRN
server's by the RoPE scaling), the default FP16 KV (packing refuses KVarN)
and the default `--kv-pool-bytes 0`. Run the client with `--concurrency`
equal to `--sessions` so that many requests are resident together.

llama.cpp sampler fields that gufo does not implement (`mirostat`,
`mirostat_tau`, `mirostat_eta`, `typical_p`, `tfs_z`, `dynatemp_range`,
`dynatemp_exponent`, `top_n_sigma`, `xtc_probability`, `xtc_threshold`,
`dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n` and
`dry_sequence_breakers`) are ignored when absent, `null` or set to a value that
leaves llama.cpp's sampler chain unchanged: `mirostat <= 0`,
`typical_p >= 1`, `dynatemp_range <= 0`, `top_n_sigma <= 0`, XTC with a
clamped probability of 0 or a clamped threshold above 0.5, DRY with
`dry_multiplier` or `dry_penalty_last_n` 0. `tfs_z` (llama.cpp no longer
has TFS), the Mirostat rates and `dynatemp_exponent` take any number. A value
that would activate one of these samplers returns `unsupported_sampling`; a
non-numeric value, a `dry_allowed_length` or `dry_penalty_last_n` outside
`[0, 2147483647]` or an empty `dry_sequence_breakers` returns
`invalid_sampling`.

### Structured output

Chat Completions accepts `response_format: {"type":"json_object"}` or
`{"type":"json_schema","json_schema":{"name":"Reply","strict":true,"schema":…}}`.
Responses uses `text: {"format":{"type":"json_schema","name":"Reply","strict":true,"schema":…}}`.
The official SDK supports typed parsing and streaming through
`client.chat.completions.parse/stream(response_format=Model)` and
`client.responses.parse/stream(text_format=Model)`.

Constraints apply before target sampling in AR, DFlash2 and MTP, including
streaming, images and concurrent requests. Reasoning stays separate from JSON
and counts toward the output budget. Changing the schema changes the cache prefix.

Every schema and tool grammar uses one token vocabulary per loaded model.
Gufo prepares it automatically while the model loads, before readiness, and
every constrained request reuses it. This moves a one-time CPU cost from the
first constrained request to startup (Flash-Next: 248,320 tokens, about 30 ms).
The vocabulary stays resident even if no request is constrained. The startup
line `event=structured_output_prepared` reports `vocabulary_tokens`, `prepare_ms`
and `rss_delta_kib`. Runners without structured output skip preparation and
retain ordinary text serving; vocabulary build errors still fail startup.
Grammars and their masks are unchanged.

`</think>` ends reasoning before constrained JSON. Native tools also accept an
unquoted function header as the boundary when the model omits `</think>`.
Bare marker mentions and quoted examples remain reasoning; markers inside
arguments remain data. Buffered and streamed Chat Completions and Responses
use the same boundaries.

Parse the returned content: leading whitespace is valid JSON, and stops or token
limits can leave it incomplete. `finish_reason: "stop"` includes matched stop
sequences and does not guarantee complete JSON. Token limits return `"length"`
in Chat or `status: "incomplete"` with reason `max_output_tokens` in Responses.

Supported: objects, arrays, type unions (including nullable types), `enum`/`const`,
`anyOf`, recursive local
`$ref`/`$defs`, numeric bounds/`multipleOf`, string patterns/lengths/formats and
array length bounds. Formats include date/time, duration, email, hostname,
IP addresses and UUID. Annotations that do not constrain values (`$schema`,
`$comment`, `title`, `description`, `default`, `examples`, `deprecated`,
`readOnly` and `writeOnly`) are accepted and ignored, including in strict schemas.

The root must resolve to an object. As in llama.cpp, an object that declares
`properties` admits no other keys unless `additionalProperties` is `true` or a
schema for their values; extra keys then follow the declared properties. An
object without `properties` admits any keys unless `additionalProperties` is
`false`. Strict schemas require every property (use null for optional values).
Tool parameter schemas keep their separate rules below.
Unsupported keywords, external references and unusable cycles are rejected.
Schemas are limited to 2 MiB, 5,000 properties, 1,000 enum values and 120,000
characters in names and enum/const strings. Patterns use ECMA-262 Unicode
semantics; lookbehind, backreferences, inline flags and unbounded repetition
of assertions are unsupported.

Function `strict:true` constrains tool arguments independently of the response
schema. Chat Completions and Responses preserve the supplied parameter schema
when `strict` is omitted, `null` or `false`, matching llama.cpp's schema
handling. Optional fields stay optional; Gufo does not add them to `required`
or force the model to invent default values. To require every field, list them
in `required` and use `strict:true` with a closed object schema.
With `tool_choice: "auto"`, the model may call a tool or give a final answer;
the response schema constrains the latter. Use `"none"` for JSON answers only,
`"required"` to force a call, or select a named function.
`"required"` and a named function constrain decoding regardless of tool
strictness; `parallel_tool_calls:false` allows at most one call and constrains
it likewise. Interrupted calls are omitted.

References: [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create),
[function calling](https://developers.openai.com/api/docs/guides/function-calling),
[structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs),
[JSON Schema patterns](https://json-schema.org/draft/2020-12/json-schema-validation#name-pattern)
and [llama.cpp grammar sampling](https://github.com/ggml-org/llama.cpp/blob/68d9053afd4f4d0752ced6187585f862355a40be/common/sampling.cpp).
Verify with `tests/functional/openai_sdk.py --suite tools`,
`--suite structured` or `--suite structured-limits`
(add `--vision` for an image-capable server).

## Model Discovery

`GET /v1/models` and `GET /models` list the configured text models and ready
audio, video, image and embedding services. Each entry has `id`, `object`,
`created` and `owned_by`. Use `GET /v1/models/{id}` for a single entry.
Unknown IDs return HTTP 404 with `model_not_found`. Repeat `--served-model-name`
to expose the same text model under several IDs. The first is primary.
Every alias reports the same capabilities and echoes the requested ID.

Text entries include `context_length` and `architecture`. The loaded encoder
determines `input_modalities`, which can be `["text"]`, `["text","image"]` or
`["text","image","video"]`. Their `output_modalities` is `["text"]`.
Other services retain their own `capability` and omit chat controls.

For each text model, read `supported_parameters` as a set of strings using
the [OpenRouter discovery convention](https://openrouter.ai/docs/guides/overview/models#supported-parameters).
`GET /props?model={id}` returns the same list and `reasoning` details.

- `tools` and `tool_choice` indicate function calling. `parallel_tool_calls`
  allows multiple calls in one reply. The model can still choose a single
  call. The client executes the calls. A forced function name or a response
  format constraint limits a reply to one call.
- `response_format` and `structured_outputs` indicate support for constrained
  JSON responses. Pass the schema in Chat's `response_format` or Responses'
  `text.format`.
- Use `reasoning_effort` on Chat Completions and `reasoning.effort` on
  Responses. The list advertises these as `reasoning_effort` and `reasoning`.
  The entry's `reasoning.supported_efforts` lists distinct native levels,
  including `none` only when `can_disable` is true. `default_effort` reflects
  the server options after template mapping. It is omitted if the configured
  default is unusable. An explicit request can select any listed level.

For example, a model that always reasons can report
`"reasoning":{"can_disable":false,"supported_efforts":["low","high","max"],"default_effort":"high"}`.
Clients can populate an effort selector from that list without sending a
generation request.

## Errors

Return an OpenAI-style error object:

```json
{
  "error": {
    "message": "Unsupported field: logit_bias",
    "type": "invalid_request_error",
    "param": "logit_bias",
    "code": "unsupported_parameter"
  }
}
```

Use appropriate HTTP status codes:

- `400` invalid request or unsupported field
- `401` missing or invalid configured bearer token
- `404` unknown model or endpoint object
- `409` incompatible session state
- `413` request or prompt too large
- `429` admission queue full or rate limit exceeded
- `499` internally recorded client cancellation
- `500` internal failure
- `503` model or backend unavailable, or GPU context lost (`device_lost`)

Generation stops at the request budget or context capacity and reports a
length finish reason when either limit is reached.

## Authentication and Exposure

The server binds to `127.0.0.1` by default. Set `--api-key` to require:

```text
Authorization: Bearer <local-token>
```

Authentication covers every route, including health, metrics, audio, and video.
CORS preflight (`OPTIONS`) does not require credentials. Select the listen
address with `--host`; it must be a numeric IPv4 or IPv6 address, not a host
name. `--host ::` is dual-stack: it accepts IPv6 clients and IPv4 clients, and
an IPv4 client keeps its IPv4 address as its client ID. `--host ::1` accepts
only IPv6 loopback clients. TLS termination belongs in a reverse proxy.

Request bodies, prompts, generated text and credentials are not logged.

Tool definitions and generated tool calls are treated as data. `gufo`
never executes tools, shell commands, URLs, or generated code.

The HTTP transport currently uses a wildcard CORS origin and the same listener
and API key for inference and metrics.

`gufo eval` and `tools/serving/gufo-serving-bench.py` send `OPENAI_API_KEY`
as the bearer credential when it is set.

## Lifecycle and limits

Qwen image inputs have no fixed image-count cap. Their expanded tokens must fit
the model context; image-byte, pixel, request-body and read-time budgets still
apply to the submitted history, including base64 images. Videos are bounded
the same way, by their own byte budget and the frame and pixel bounds of
[video input](#video-input).

The HTTP transport bounds connection count and request-body size. The scheduler
bounds admission and output buffering and propagates client cancellation to
model runners. An in-flight GPU operation may finish before its request retires.
See [CLI.md](CLI.md) for supported configuration flags.

Admission groups text requests by the socket peer's IP address across chat and
compatibility endpoints. Caller-provided identity headers do not affect quotas;
clients behind the same proxy or NAT share a peer quota.

Cancellation retains the last successfully executed conversation frontier and
the immutable prompt snapshot. It does not execute a selected but unfinished
token to populate the cache. A failed model operation invalidates its mutable
state; the prompt snapshot remains available for safe replay. Image identity,
positions and speculative state participate in restoration and cache isolation.

`GET /health` reports process liveness. `GET /ready` returns 503 until a model
service is ready, then reports `status` and the active model. Both read the
recorded device state without performing GPU work on each poll. HTTP model replacement and persistent Responses
conversations are not implemented.

While `gufo serve llm` loads its model and walks the disk cache tier, the port
already answers every request, `/health` included, with 503
`{"error":{"message":"Loading model","type":"unavailable_error","code":"loading"}}`
and `Retry-After: 1`, as llama-server does. A refused connection therefore
means the process is not running; supervisors such as llama-swap, which treat
only a 200 health check as ready, keep waiting until the model is loaded. If
the address cannot be bound early, the port stays closed until the load ends.

A GPU reset (for example `amdgpu` recovering from a MES hang) permanently
invalidates the process's HIP context. The text scheduler checks it after five
seconds of continuous idle time, then every five seconds while idle. The probe
uses a preallocated four-byte buffer and private stream. Submission and polling
never wait for completion; an outstanding probe is reused. Arriving requests
interrupt the idle wait and execute without waiting for that probe. Active
inference performs no periodic device checks.

After a generation failure the scheduler also runs a bounded device probe
(at most 5 s), before invalidating request state.
Only a hard HIP error from the probe
marks the device lost. A probe still pending after 5 s may be queued behind
long kernels, so it logs `event=device_probe_timeout` and counts as usable. A
usable device leaves the original failure unchanged. A lost device logs
`event=device_lost remedy=restart reason=<driver error>` once and makes the
loss permanent for the process:

- the failing request reports `device_lost`: a 503 with
  `GPU context lost; restart required` and no `Retry-After` before the
  response starts, or the same code in the stream's terminal error event
  after it started. `/v1/responses` streams end with `response.failed`
  carrying the Responses `server_error` code, since that code enum is closed;
  the message names the device loss;
- `/health`, `/ready` and their aliases return 503 with
  `{"status":"device_lost","error":{...,"code":"device_lost"}}`;
- every text-backend `POST` route, including unimplemented stubs that would
  otherwise answer 501, returns 503 `device_lost` without reaching the device;
- `gufo serve embedding` probes the same way after a failed device batch. It
  logs `event=device_lost` once, and its failing and later `/v1/embeddings`
  requests return 503 `device_lost`;
- `gufo serve` logs `event=device_lost_shutdown`, runs the `SIGTERM` shutdown
  and exits with status 75 (`EX_TEMPFAIL`), also when an external `SIGTERM`
  stops it after the loss. Teardown can block on the dead device, so the
  process exits with status 75 after 10 s regardless.

A device call that never returns is a different failure: nothing fails, so
nothing is probed, and the server keeps answering `/health` and sending stream
heartbeats while generation has stopped. `--stall-timeout-ms MS` bounds that.
Progress means a request being admitted, a work unit starting, a pending
checkpoint capture completing or the idle wait returning. When the scheduler has work but none of those
happens for `MS`, it logs
`event=device_lost remedy=restart reason=scheduler made no progress for <MS> ms`
and follows the lost-device path above, including the exit with status 75 and
the `gufo_device_lost_total` increment. This covers a hang on the scheduler
thread, in a capture the scheduler is waiting for, and in the idle device
probe. Detection takes between `MS` and about 1.5 times `MS`. Requests already
in flight end when the process exits. The default, 0, disables the check;
other values must be at least 60000, because a deep checkpoint capture or a
post-failure device probe can legitimately hold progress for tens of seconds.
An idle server and a queued request never count as stalled. While any other
request is still progressing, a hung capture is not reported; it is once
nothing else can run. A disk-cache write that never completes is not detected
while generation continues.

Text streams defer HTTP headers until the scheduler admits the request and
starts its prompt, or until the request has waited five seconds in the queue,
whichever comes first. Chat's initial role and Responses lifecycle events are
sent with them. Failures before that point return a JSON error with an
appropriate 5xx status; device loss is 503 `device_lost`. Later failures, even
before the first token, use terminal SSE errors. Heartbeats begin once headers
commit, so long prefills and queue waits keep sending bytes. Explicit
`return_progress: true` sends headers immediately and adds live prefill
progress.

`/metrics` exposes `gufo_device_lost_total`, incremented once per confirmed
context loss, including idle detection. It stays unchanged for recoverable
errors and pending probes. The counter resets when the process restarts; the
fatal loss log and supervisor exit status remain useful when a metrics scrape
misses the brief period before exit.

`gufo diagnose` inspects system availability in a separate process. It cannot
validate the serving process's existing HIP context; use the serving health
endpoints and a supervisor restart policy for this failure mode.

The listener observes the sticky loss independently of response writes, so
a blocked streaming client cannot delay arming that watchdog. Failed resident
requests retain their state and snapshot workers until process exit, avoiding
HIP resets, frees and transfer joins on the lost context. The watchdog is armed
before logging or shutdown; the fatal exit bypasses model destructors and log
flushing. The operating system reclaims those resources.

Run the server under a supervisor that restarts on failure, such as systemd
`Restart=on-failure` or a container `restart: always`/`on-failure` policy;
a restart is the only recovery.

## Metrics

`/metrics` exposes total prompt/generated tokens and the latest prompt/decode
speeds. The token counters advance as each prefill chunk and generated token
executes, so their rates show live throughput; prompt tokens exclude cache
hits. `llamacpp:requests_processing` counts admitted requests, including cache
preparation and cleanup; `llamacpp:requests_deferred` counts requests waiting
for a session. The speed gauges retain the latest nonzero request rates.
When the scheduler finishes or cancels a request, whether or not the client
reads the result, it adds the request's cached prompt tokens
(`llamacpp:prompt_tokens_cached_total`), prefill and decode seconds
(`llamacpp:prompt_seconds_total`, `llamacpp:tokens_predicted_seconds_total`),
speculative verification rounds (`llamacpp:spec_decode_num_drafts_total`),
proposed and accepted draft tokens
(`llamacpp:spec_decode_num_draft_tokens_total`,
`llamacpp:spec_decode_num_accepted_tokens_total`), proposed and accepted
prompt-lookup copies (`gufo_spec_lookup_tokens_total`,
`gufo_spec_lookup_accepted_tokens_total`), and raises
`llamacpp:n_tokens_max` to its prompt plus generated tokens. A request counts
even if the client disconnects before reading it; requests that fail in the
scheduler, such as on a deadline or a runner error, add none of these.
`llamacpp:kv_cache_usage_ratio` is the in-flight prompt and generated tokens
over sessions times context; retained cache entries are not counted.
`Server-Timing`, generation `timings`, and Chat Completions `usage.gufo`
provide request-level measurements.

`GET /slots` (alias `/v1/slots`) lists one llama-server slot per `--sessions`
entry. A session is processing from admission, including cache preparation,
until the request ends, so the processing slots match
`llamacpp:requests_processing`; queued requests do not appear.
`id_task` is the request id, or -1 when idle. `n_prompt_tokens` is the whole
prompt, `n_prompt_tokens_cache` the tokens restored from cache, and
`n_prompt_tokens_processed` the uncached tokens prefilled so far, as in
`timings.prompt_n`. `next_token[0].n_decoded` counts generated tokens and
`n_remain` the remaining token budget. Idle slots report zero counts and
`n_remain` -1. `task_id` and `state` (0 idle, 1 processing) remain for older
clients; `prompt` is always empty.
Slots and metrics are separate snapshots; requests can advance between polls.

`GET /props` reports what a text server runs, in llama-server's shape, so
llama-server tooling can record which model, build and settings answered it.
`?model=` is accepted and not required. `model_alias` is the served model
name, `model_path` is `--model`, `build_info`
the version and revision `gufo --version` prints, `total_slots` the
`--sessions` count, `default_generation_settings.n_ctx` the per-session context
and `default_generation_settings.params` the sampling a request without
sampling fields gets, with `n_predict` and `max_tokens` -1 when no default
limit is set.
Its Gufo `typical_acceptance` is what such a request gets: true only when
the default is on, samples randomly and the backend applies it (Flash-Next
with MTP).
Its Gufo `han_scale` is the default Han scale, 1 on models that ignore it,
and `han_scale_scope` its default scope, `all` on those models.
Gufo's `logit_bias_profiles` lists the loaded
[logit-bias profiles](#logit-bias-profiles) (`name`, `scope`, `bias`,
`tokens`), absent on models that cannot apply them.
`modalities.vision` is true only when a vision encoder
loaded. Gufo's `abliteration` object is present only with loaded
[runtime abliteration](#runtime-abliteration) profiles. Gufo's `hc_mode` is
Flash-Next's `--hc-mode`, absent on other models. Fields the server cannot report are omitted rather than sent as zero.

`POST /apply-template` takes a Chat Completions body and returns
`{"prompt": "..."}`, the text the model's compiled chat template renders it
to, as llama-server's route does, so tooling can inspect, count or fingerprint
what a request becomes. `model` is optional. The server's `--think` and
`--reasoning-effort` defaults apply as in Chat, so a body that sets neither
shows what such requests run at; tool and response-format constraints add the
same text they add before generation. Nothing is tokenized, prefilled or
cached. An image renders as its single placeholder, not its expanded visual
tokens. `stream` is ignored, as in llama-server; template errors return 400
as in Chat, and backends that cannot render a template as text return 501.

`POST /tokenize` takes `{"content": "..."}` and returns `{"tokens": [...]}`,
the loaded model's token IDs for raw text. Control-token spellings become their
special tokens and nothing is prepended, as in `/completion` and llama-server's
defaults (`add_special` false, `parse_special` true). Those two fields and
`with_pieces` are accepted only at their defaults; other values return 400.
Nothing is prefilled or cached. Backends that cannot tokenize return 501.

Tokenizing an `/apply-template` result counts the rendered text as a raw
prompt. It may differ from the Chat request's token count: literal control-token
spellings in message content are preserved as text by Chat, and images expand
to visual tokens. For the Chat count, send the original request to
`/v1/chat/completions/input_tokens`.

Streaming terminal chunks always include llama.cpp-compatible `timings`, even
without `stream_options.include_usage`. `prompt_n` counts newly processed
tokens; `cache_n` counts reused tokens. llama-swap uses these fields on every
turn. Gufo-specific details stay in `usage.gufo`.

TODO: retained-cache KV metrics, a validated administrative reload/drain
interface, and in-process recovery after device reset or suspend/resume.

## Troubleshooting logs

Server lifecycle and request logs go to stderr. Each request gets an
`X-Request-ID` response header matching its `request=rN` log entries. Inference
requests log receipt and completion; streaming completion is logged after the
stream ends. Successful health/metrics and video-status polls are quiet at the
default level.

Set verbosity with `--log-level <error|warn|info|debug>` (default `info`);
`-v`/`--verbose` is shorthand for `--log-level=debug` and cannot combine with
the canonical spelling — passing both is a usage error rather than a precedence
to guess at. Each tier is a threshold, not only an addition:
`--log-level error` shows ERROR lines alone, so a 5xx response or stream
failure still logs while a 4xx refusal, which logs at WARN (a 429 admission
refusal included), is filtered out.

The threshold also covers the lifecycle lines. `event=listening` (the bound
address, auth mode and connection limits) and `event=shutdown_requested` (the
signal that asked for a stop) are INFO-tier, so `--log-level=warn` and
`--log-level=error` start and stop with no output at all. Keep the default
`info` for systemd units and CI that read the startup banner, or confirm boot
with `GET /health` or `GET /ready`.

The `debug` tier adds:

- the resolved server options as `event=options` before the model opens, with
  `api_key=set` rather than the key. This line and the `event=listening` banner
  are separate on purpose: the banner only appears once the model has loaded and
  the listener is accepting, so a load that fails or hangs leaves
  `event=options` as the sole record of what was asked for;
- completion logs for the polls that are quiet by default, and `event=received`
  for GET requests;
- scheduler decisions: `event=admitted` with the pending queue depth and the
  per-client depth the request joined, `event=admission_refused` naming the limit
  that rejected it and the client, and `event=backpressure` once per stream
  naming which output budget refused a token (`request_buffer` or
  `total_buffer`) with the byte counts;
- cache candidate detail behind the summarised lines: `event=candidate_skip`
  gives the entry index, its token length and the first guard that failed
  (`unavailable`, `input_identity`, `stable_prefix_boundary` or
  `token_prefix`), and `event=capture_evicts` names the checkpoint a capture is
  about to overwrite. A request that finds every slot busy emits its skip
  records once, so a long wait does not repeat them on every 10ms poll.

Loader phases stay at INFO: the weight-mapping and session-preallocation work is
HIP-only code, so deeper sub-phases there need a GPU build to verify and are not
part of this tier.

Prompt text, message bodies and API keys stay unlogged at every level, and debug
lines use the same escaping and redaction as the rest of the log. Only the
opt-in [content trace](#content-trace), a separate file, records content. Client
identity is the exception: scheduler admission lines name a client by the peer
address of its socket (`client_id=127.0.0.1` on the default loopback bind), so a
public `--host` writes client IP addresses into the debug tier.

Pass `--log-progress` to `gufo serve llm` to log each prefill chunk, each
50-token decode boundary, and the final decode remainder. Each line includes the
request ID, completed and total tokens, percentage, current speed and average
speed. Speculative requests also include accepted and proposed drafts. Progress
lines are INFO-tier: `--log-level=warn` or `--log-level=error` would discard
them, so the server rejects that combination at startup instead of ignoring the
flag.

### Content trace

Some failures only show in the content itself, such as tool-call markup leaking
into `content` or a history that the template renders differently. For those,
start `gufo serve llm` with `--trace <PATH>`. The server appends one JSON
object per line to `PATH` and logs `event=trace_enabled` at WARN. A new file is
created readable and writable by its owner only; an existing file keeps its
permissions. A path that cannot be opened fails startup before the model loads.

Each request to `/v1/chat/completions`, `/v1/completions`, `/v1/responses`,
`/v1/messages` or `/completion` writes three records. Every record has `time`,
`event` and the `request` id shown in the `X-Request-ID` header and in the
`request=rN` log lines:

- `request`: `method`, `path` and the `body` as received.
- `generation`, written by the scheduler shared by every text model: its
  `generation` number (the `request=` value of scheduler debug and progress
  lines), `max_tokens` after clamping to the context, the effective `sampling`,
  `prompt_tokens`, `cache` (`memory`, `disk` or `miss`), `cached_tokens`, the
  miss detail the completion log also reports, `generated_tokens`, `finish`,
  `error` when generation failed, the `prompt` decoded from its tokens with
  special tokens spelled out, and the raw `output` before reasoning and
  tool-call parsing.
- `response`: `status`, `outcome`, whether the reply was a `stream`, and the
  `body` the client received. For a stream this is the event stream as
  written, `: ping` keepalives included, so a difference between streaming and
  non-streaming parsing shows up in the trace.

A request that fails before generation, for example with invalid JSON, has
no `generation` record. Requests refused before routing (malformed HTTP or an
oversized body), unauthenticated requests and other routes are not traced.
Malformed UTF-8 is replaced with U+FFFD. A record that cannot be written in
full, for example on a full disk, is cut from the file and the first failure is
logged as `event=trace_write_failed`; a file that cannot be cut back, such as a
pipe, stops tracing with `event=trace_disabled`. To read one request:

```sh
jq 'select(.request == "r12")' trace.jsonl
```

The file holds prompts, tool results and generated text in full: treat it
like the conversations themselves and delete it when done. It is never
rotated or truncated.

Text completion logs include stop/length/cancellation, queue and first-token
latency, prefill/decode speed, execution width, memory/disk cache hits and reused
tokens, plus accepted/proposed drafts and acceptance percentage. These metrics
are logged even when a streaming client does not request a usage chunk.
Errors include a stable error code; disconnects and stream failures are marked.
On a cache miss, `cache_miss_reason` distinguishes a missing checkpoint, changed
token prefix, changed image input, and explicit cache bypass. Common-prefix and
nearest-checkpoint token counts report token agreement even when image
identity differs; matching image-placeholder tokens do not imply matching
pixels. Prompt text is not logged. Adding tools or editing system/developer
instructions near the beginning invalidates the later state: keep those inputs
stable during an agent conversation. A disconnected SSE stream may never
deliver its terminal usage chunk; proxy counters can then show zero despite
generated tokens.
The server's cancellation log retains the actual token counts.

Routine cache replacement is quiet; failed captures, disk corruption and cache
capacity refusals produce warnings. Cache capacity is a budget, not allocated
memory.

Loading logs report elapsed time, model, context and session capacity,
speculative mode and memory. `rss_mib` is process resident memory;
`host_available_mib` is available system memory. At load completion,
`gpu_device_used_mib` is device-wide HIP usage. These overlap on unified memory
and must not be added together.
With disk caching enabled, `phase=artifact_identity` identifies full-file
SHA-256 work. Digests are cached against the open file's identity, size and
modification/change timestamps; unchanged artifacts avoid another scan.
Startup qualification measures process launch through first prefill and first
token, including work deferred until the first request.

Audio summaries include model, duration and generation/transcription timings.
Video requests log a job ID linking queue, start, throttled phase progress and
completion/failure events. Video startup validates inventory; weights load
lazily in the worker. Control characters are escaped in log lines.

## Focused checks

- `json_test`: number precision, Unicode escapes, malformed input and depth limits.
- `http_server_test`: transport framing, authentication, compatibility validation,
  sampling forwarding, request logs at the default and debug tiers, and streaming
  failures without loading a model.
- `serve_cli_test`: executable help, argument wiring and rejected configurations,
  including that `--log-level` and `-v` change the emitted log rather than only
  parsing.
- `openai_chat_test`: chat parsing, streaming, images, tools and sampling controls.
- Per-model serving tests: greedy/sampled decoding, batching, cache reuse and
  cancellation. Use the affected model's benchmark README for commands and limits.

For session-boundary changes, also run a six-turn conversation: remember a fact,
force one token-limit stop, recall the fact, update it and recall the update.
Compare greedy AR/speculative token traces and repeat each sampled mode with the
same seed. Mix EOS and token-limit stops rather than testing only fixed-length
generation. This is a session/replay check, not a capability or distribution test.

2026-09-19: six-turn greedy AR/speculative traces matched for
Flash-Next/MTP and Qwen27B Q4/Q8 with the Q4 DFlash2 draft. Speculative runs
repeated exactly at temperature 0.6, seed 7, with a 32-token turn limit.
Two simultaneous Qwen27B Q4/DFlash2 HTTP conversations also retained independent
facts through six turns, with streaming and memory-cache reuse.
