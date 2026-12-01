# Qwen3.8 Flash-Next

Hybrid recurrent/QSA mixture-of-experts text/image model on gfx1151.
Text/MTP accepts native Flash-Next EXL3 directories, including the pack's own
n-gram embedding. The existing `unsloth/Qwen3.8-Flash-Next-GGUF` **UD-Q4_K_XL**
loader and optional BF16 vision projector remain available.
Original unquantized-model and GGUF-conversion parity remain unqualified.

**Start with this page** (running the model), then [Benchmarks](BENCHMARKS.md).

| Document | Contents |
| --- | --- |
| [BENCHMARKS.md](BENCHMARKS.md) | Retained speed numbers against the reference implementations |
| [QUALITY.md](QUALITY.md) | Qualification and focused quality checks |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Tried, kept and rejected experiments with their evidence |
| [ROCM.md](ROCM.md) | ROCm 10.1 toolchain status |
| [CONTINUATION-ADAPTER.md](CONTINUATION-ADAPTER.md) | The continuation adapter that owns the serving Session and attaches it to the component cache |
| [PROMPT-CHECKPOINTS.md](PROMPT-CHECKPOINTS.md) | Qualification of the prompt-checkpoint path (2026-10-06) |
| `artifacts/` | Recorded JSON evidence and `charts/` that the documents above cite (history; not edited) |

Code: [src/models/qwen38_flash_next/](../../../src/models/qwen38_flash_next/README.md);
tests: [tests/models/qwen38_flash_next/](../../../tests/models/qwen38_flash_next/README.md);
tools: [tools/qwen38_flash_next/](../../../tools/qwen38_flash_next/README.md).

## Native EXL3 text/MTP/vision

Pass the pack directory directly to `--model` and, when enabled, `--mtp-model`:

```sh
MODEL=/path/to/flash-next-exl3-pack
./result/bin/gufo chat --model "$MODEL"
./result/bin/gufo serve llm --model "$MODEL" --speculative mtp \
  --mtp-model "$MODEL" --sessions 2 --context 32768
```

The directory supplies `config.json`, `tokenizer.json`, `tokenizer_config.json`,
`chat_template.jinja`, `model.safetensors.index.json`, its indexed shards, and
`ngram_embedding.safetensors` (or its `ngram_embedding-NNNNN-of-MMMMM`
parts). Projections may use K3-K8, and routed experts also K3.5 (for example
`Vemloir/Qwen3.8-Flash-Next-sc-exl3`). No GGUF PLE table is needed, and the
former GGUF metadata sidecars (`gufo.exl3.checkpoint` files) are rejected. Native mul1 n-gram rings support K1–K8 and single or split tensors;
compressed rows remain on disk behind the bounded cache. Keep the n-gram file
on fast local storage. Missing or incompatible files fail explicitly.

MTP uses the same pack. If its index omits the MTP hyper-connection mixer,
include the matching `mtp_hyper_connection_mixer_patch.safetensors` in that
directory. A different pack cannot silently supply MTP. A native pack with a
supported `vision_config` automatically supplies its embedded `model.visual.*`
weights. An explicit `--mmproj` overrides that selection; malformed embedded
vision fails instead of silently selecting a different encoder.
See [native text qualification](../../../plan/exl3/archive/F3-NATIVE-PACK.md) and
[native vision qualification](../../../plan/exl3/archive/F3-VISION-NATIVE.md).

### HyperConnection mode

`--hc-mode` (on `serve llm`, `prompt`, `chat` and `bench`) selects the
weights of the hyper-connection mixers' down/up projections, in the trunk,
the head and the MTP block alike:

| Mode | Weights | Sidecar |
| --- | --- | --- |
| `fp16` (default) | The pack's F16 weights, unconverted | Not read |
| `q8` | Q8_0, rounded from F16 at load without calibration | Not read |
| `q8-calibrated` | The calibrated Q8_0 sidecar | `hc_q8/` and `hc_q8.json` in the model directory; required |

`q8-calibrated` fails the load when the sidecar is absent, does not match this
pack or holds invalid Q8 values; it never falls back to another mode. A GGUF
model keeps its stored mixer weights under `fp16` and `q8` and, having no
sidecar, refuses `q8-calibrated`. The trade-off is speed
against accuracy: F16 reads twice the HC bytes per token. In the 2026-11-07
decode profile the Q8 HC projections took 3.42 ms of each token (about 11 %),
so `fp16` decodes more slowly than either Q8 mode. `q8` rounds without
calibration and drifts most. The modes give different numbers, so the cache
identity carries the mode and states are never shared between them.

## GGUF load and run

```sh
nix develop -c hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --revision 38bb39ee97821de2c9009abb7e93950eec396e66 \
  --include "UD-Q4_K_XL/*" "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf" "mmproj-BF16.gguf" \
  --local-dir models/qwen3.8-flash-next
nix build
MODEL=/path/to/first-target-shard.gguf
MTP=/path/to/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
./result/bin/gufo chat --model "$MODEL"
./result/bin/gufo serve llm --model "$MODEL" --speculative mtp \
  --mtp-model "$MTP" --sessions 2 --context 32768
```

The loader discovers the remaining shards. Omit the speculative options for AR;
AR sessions allocate no predictor state even if a shared model has MTP loaded.
Adaptive MTP is default, with `--draft-tokens` capping 1–7 proposals. Eligible
requests draft over the first 98,304 token IDs plus a 1,024-row table containing
special tokens and other tokens already used by the request. The full head
remains the fallback when the anchor or two of the last 32 committed tokens
fall outside this vocabulary.

Single-session sampling, including the default thinking-on and thinking-off
presets, can use this smaller head with the existing acceptance/length
controller and AR backoff. Greedy requests, including penalties and
constraints, can use it in C1, when decoding alone and in jointly planned
batches; drafts ignore both, and verification applies them over the full
vocabulary. Greedy requests in unplanned multi-request batches retain the full
head.

The existing length controller and AR backoff apply to every request. A greedy
request decoding serially (on any `--sessions` count) drafts its first cycle at the
controller's width and then ends each chain by draft confidence: the product of
the drafts' head probabilities must be at least 0.6 to draft a second or third
token and at least 0.9 to draft a fourth or later one; a draft is dropped when
the product falls below 0.3 (0.4 from the fourth draft on), and the first draft
is always kept. `--draft-tokens` caps these model drafts (1–7); copies from
the context (below) may verify more rows. The
target always verifies with its full vocabulary, including
exact sampled acceptance and residual correction (opt-in typical acceptance
also keeps typical rejected MTP drafts; see [server](../../SERVER.md)). Sampled text can differ
across builds when proposals change. All-greedy C>1 batches retain their shared
planner and may use measured cycle costs. Each request keeps private caches,
rollback and RNG; snapshots preserve the learned acceptance history.
See [MTP qualification](QUALITY.md).

MTP decoding also proposes copies from the context, with one to eight sessions.
The context (committed tokens plus the chain so far) is matched against the
session's own earlier tokens by its last three tokens; when the best of the 16
most recent occurrences matches at least 12 tokens back for greedy requests
or 24 for sampled requests, the tokens that followed it fill the rest of the
chain and drafting stops. Greedy requests can
bypass the neural head when a match supplies at least three copies. Sampled
requests first make a neural proposal, then look for a copy extending it;
a repeated prefix alone can poorly predict new code or field values.
Their copy sources end at the request's starting context. Earlier parts of
the same new answer are not indexed for sampled copying; they become eligible
context on the next request. Greedy requests can also copy their current answer.
The request's first speculative step skips lookup to avoid delaying its first
token and records the start of generated text. Later matches cannot extend
back into the prompt's chat wrapper; a common tool header alone must not
qualify as a long matching answer. Copies
are verified like any draft: greedy text is byte-identical, and sampled
requests treat each copied token as a point-mass proposal under the same
rejection sampling (typical acceptance never relaxes a copy), so without
typical acceptance outputs keep the target distribution (a seeded
sampled stream differs from one without copies, because random draws are
consumed at different points). Shorter matches
propose nothing; at temperature 1 an ungated 3-token rule displaced accepted
MTP drafts and was slower on every workload measured. A recently accepted
passage can resume after an edit with a five-token match; fewer than half of
the copied tokens being accepted disables that shorter gate, including after
a full match. Copies stop at EOS when the request enables it.
The index is private to the session and rebuilt after reset or snapshot
restore. Snapshots retain the request boundary and copy-resume cursor.
Lookup cycles and their following catch-up are excluded from the
batch planner's neural cost measurements. The planner measures short neural
chains before probing longer ones after copying. In all-greedy batches mixing
copies with new text, copied suffixes are bounded to half the verifier or the
planner's chosen width, whichever is larger, to limit pauses for other requests.
All-copy batches retain full width; sampled proposal streams are unchanged.
Timings report
`lookup_n` / `lookup_n_accepted`.

A request decoding alone can verify a copy wider than the MTP chain (upstream
#961, #993): greedy requests, and sampled ones without a seed whose rows verify
compactly. Copy-only cycles start at the ordinary eight rows; two whole copies
in a row at the current width double it, up to 64 rows, and any rejected copy
returns it to eight. The wide pass (`Executor::ForwardWide`) runs the
projections, routed experts and head once over every row on the decode batch
route, and the recurrent state, attention and PLE as consecutive segments of
at most eight rows, so each row's logits equal those of consecutive ordinary
verifications (`qwen38_flash_next.exl3_wide_verification` checks logits,
hidden rows, state and continuation after cutting back to any kept prefix).
Later segments keep their deferred GDN update records and convolution/PLE
prefix rows in executor-owned buffers and start their recurrence from one
executor-owned state per linear layer; a rollback replays the committed
segments' records into the live state. That is 45.7 MiB per segment past the
first plus 108 MiB, 428 MiB at 64 rows, allocated on first use and reserved
with the other lazy scratch. When the configured sessions leave less device
memory, the load narrows the widest pass to what fits instead of refusing the
session count. When more than eight rows are kept, the draft block catches up
on all but the last of them at once (K/V only, as for prompt rows), so
snapshots and batched cycles still hold at most eight hidden rows. Seeded
sampled requests and batched cycles keep the ordinary width, so their
proposals and random draws do not depend on scheduling.

The official template defaults to thinking on, `xhigh` effort and preserving
prior reasoning. Use the [reasoning controls](../../SERVER.md#reasoning-controls)
for explicit effort/thinking overrides. Native context is 262144. A larger
context needs static YaRN and `--enable-yarn`: `gufo serve llm` refuses to
start with `--context` above 262144 without it, and `gufo bench` refuses a
workload whose depth plus prompt or generation tokens exceeds 262144. With
the flag, the factor is context / 262144 (`--context 409600` gives 1.5625).
The flag is an error at or below 262144, where it would have no effect.
Static YaRN applies to every request on that server, including short ones,
and changes the output distribution more as the factor grows; in the first
measurements, multiple-choice accuracy moved within noise at factors 1.5625
to 3.875. See the
[measurements](https://github.com/gufo-org/gufo/pull/350#issuecomment-6323981940),
the
[opt-in proposal](https://github.com/gufo-org/gufo/pull/350#issuecomment-6323982386)
and the
[accuracy check](https://github.com/gufo-org/gufo/pull/350#issuecomment-6234093998).
No GGUF key enables YaRN.
Prefill chunks whose visible context exceeds 262144 tokens use the per-token
attention kernel rather than the fused WMMA kernel. Memory grows with used
context and selected rollback depth (about 27.5 KiB per context token with
MTP, measured on gfx1151); admission reserves the configured capacity before
creating sessions.

## Images

Native EXL3 packs use their embedded vision encoder without another model file.
Its projections remain EXL3 on the GPU; native FP16 activations and FP32 residuals
are separate from the existing BF16 GGUF arithmetic. K1–K7 mul1 projections use
the shared packed GEMM; other supported EXL3 formats use a bounded per-image
decoded-inner scratch slab. The pack's selected vision weights and numerical
contract are included in image-cache identity.

GGUF targets use the matching `mmproj-BF16.gguf`, discovered beside the target
or selected with `--mmproj`. PNG/JPEG/WebP CLI and HTTP requests use the
[same image interface](../qwen3.8-27b/README.md#images). Image state participates
in prefill, decoding, verification, multi-turn reuse and disk cache identity.
The predictor embeds shifted text IDs; visual information comes from target
hidden states and mRoPE. Image snapshots require matching prompt attachment.

## Tools and artifacts

Model tests are in `tests/models/qwen38_flash_next`, focused microbenchmarks and
model tools in [`tools/qwen38_flash_next`](../../../tools/qwen38_flash_next/README.md). [Quality](QUALITY.md) summarizes qualification and focused checks.
Build a microbenchmark with
`nix develop -c tools/bench/build.sh tools/qwen38_flash_next/bench/experiments/projection_plans_bench.hip`;
`dense_blaslt_sweep.hip` times hipBLASLt on the dense prefill shapes.
No historical logit dump is required. New retained result summaries belong in
`artifacts/`; generated traces stay in the ignored top-level `artifacts/` tree.

Optional runtime intervention: [abliteration architecture and preparation](ABLITERATION.md) (GPU qualification pending).
