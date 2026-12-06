# S4 review: src/core (minus json_constraint, json_schema_regex, reasoning, logit_bias, speculative) and src/cli/{main, kv_cache_type, model_artifact, arg_parser, *_option}

Read-only review, 2026-12-05, branch `ai-tools/port-u4f` at 8d68d88b6. Nothing
was built or run. Paths are relative to `src/`.

Overall: the GGUF parser, the mapped-file leaf, the KV block pool and the
image reader are careful, with bounds checks done before every allocation. I
found no CONFIRMED defect on the production path (Flash-Next c03 serve). The
bugs below are error-path leaks, misleading messages and a few preset and
identity gaps. The bigger payoff is structural: Qwen-specific types and
policy still live in core.

## Bugs (most severe first)

1. **PLAUSIBLE: an unreadable device-code hash gives no build identity.**
   `core/device_code_identity.cpp:71-86` returns `""` when the executable
   cannot be mapped, has no `.hip_fatbin`, or is not a 64-bit LE ELF. On
   Windows (PE) it is always empty. The consumer
   (`cli/serve/inference_backend.cpp:2818-2824`) only logs a warning and
   keeps disk checkpoints, so checkpoints from a different kernel build can
   then match. Core makes the empty value look like a hash. Proposal: return
   `std::optional`, and have serve refuse (or disable) the disk cache when it
   is empty. Risk: **behaviour** (disables the disk cache where the hash is
   unknown; Linux production keeps it). Persisted key values stay unchanged.

2. **PLAUSIBLE: weight-sized leak when a copy thread cannot start.**
   `core/platform/pages_posix.cpp:107-150` (`CloneMappedWeightsToAnonymousPages`,
   called by `models/qwen/hip/model_loader.cpp:46`). `workers.emplace_back`
   at :142 can throw `std::system_error`. The `jthread` vector joins the
   threads already started, but `host_copy` (the whole weight size) is never
   `munmap`ed. The exception leaves the function with tens of GiB still
   mapped. Fix: catch around thread creation, fall back to fewer workers (as
   `Populate` does at :73-79), or use an RAII unmap guard. Size: ~10 lines.
   Risk: **none**. The same function's error text "cannot read mapped Qwen
   weights" (:148) is model-specific text inside a platform leaf.

3. **PLAUSIBLE: one query error permanently retires a transfer slot.**
   `core/hip/transfer_pool.cpp:76-81, 59-67, 176-184`. Any
   `hipEventQuery` status other than success/not-ready sets `failed`. The
   lease destructor copies it into `Slot().failed`, and `TryAcquire` skips
   failed slots forever. After `capacity - keep_free` such events, every
   capture/restore is declined for the rest of the process, with no log. A
   stream sync that succeeds afterwards (`Drain`) does not clear the flag. To
   settle: decide whether a slot whose drain succeeded may return to service.
   At minimum, log when a slot retires. Risk: **behaviour** (cache
   availability).

4. **CONFIRMED (minor): the split-GGUF overflow path returns no error text.**
   `core/gguf_reader.cpp:263-268`. Shard counts/sizes that overflow return
   `nullptr` without setting `*error_msg`. `OpenFile`'s callers then print an
   empty reason. `:427-428` (bad value type) and most `return false` inside
   the value switch (:436-656) also leave the message empty. `OpenSingleFile`
   then fills in the generic "Malformed or truncated GGUF", which is
   acceptable. The split path has no such fill-in. Fix: set a message. Risk:
   **none**.

5. **PLAUSIBLE: a model config quietly gets Qwen3.5-4B defaults.**
   `core/gguf_reader.cpp:951-1059` with `core/model_config.hpp:13-35`. Missing
   keys keep the struct defaults: `vocab_size` 248320 (also when
   `token_embd` is absent or not divisible, :1040-1047), `context_length`
   32768, `num_key_value_heads` 4, `ssm_*` 4/128/16/32/4096,
   `full_attention_interval` 4. These defaults then pass `IsValidQwen()`, so
   a non-Qwen or partial GGUF can "validate" as Qwen3.5. A missing
   `general.architecture` becomes `"qwen"` (:956). To settle: open a
   non-Qwen GGUF (for example Inkling) and check whether `ExtractModelConfig`
   succeeds. `cli/prompt/prompt.cpp:306` relies on its failure to mean "no
   preset". Fix: start the fields at zero and require the keys. Risk:
   **behaviour** (load refusals for partial artifacts).

6. **CONFIRMED (cosmetic): wrong "accepts" list in `--kv-cache-type` errors.**
   `cli/kv_cache_type.cpp:137-159`. For a model that accepts only fp16 plus
   k6v6/k8v8 (no k4v2/k4v4), the message says "accepts only fp16". For
   Flash-Next it reads "fp16 and kvarn-k4v4 and kvarn-k6v6 and kvarn-k8v8",
   and for Inkling "fp16, kvarn-k4v2 and kvarn-k4v4 and kvarn-k6v6". Fix:
   build the list from the table flags with one joiner. Risk: **none**.

7. **CONFIRMED (minor): the list parser accepts a trailing comma.**
   `cli/arg_parser.hpp:424-455`. `"4096,8192,"` parses as `{4096,8192}`, and
   an empty value parses as an empty list. The loop stops when
   `start == size`, so a final empty token is never checked. The float
   parsers (:377-419) accept `nan`/`inf` through `stof`/`stod`. Risk:
   **none** (CLI-only, rejects input that is wrong anyway).

8. **PLAUSIBLE (low): JPEG warnings refuse common phone images.**
   `core/image.cpp:97-98` rejects any JPEG with `num_warnings != 0`. libjpeg
   warns on benign "extraneous bytes before marker", which many real-world
   images trigger and which Pillow (the stated reference) decodes. To
   settle: decode a small corpus of camera JPEGs. Risk: **behaviour**
   (accepts more images).

9. **PLAUSIBLE (low): `ReadFileAt` treats EINTR as failure.**
   `core/platform/mapped_file.cpp:438-440` returns 0 on EINTR, the same value
   as EOF and real errors. `platform::ReadAt` (`fs_posix.cpp:421-431`)
   reports EINTR through `ec` and callers retry. The shutdown handler installs
   `SA_RESETHAND` without `SA_RESTART` (`shutdown_signal.cpp:168`), so a
   signal during a read on a network or FUSE filesystem fails the read
   (MiniMax loader, `models/minimax_h3/runtime.cpp:106`). See Structure 5.
   Risk: **none**.

## Structure (largest payoff first)

1. **Qwen3.5 config and validation live in core.** `core/model_config.hpp`
   (defaults are Qwen3.5-4B, `IsValidQwen`, SSM helpers) and
   `GgufReader::ExtractModelConfig` (`core/gguf_reader.cpp:951-1060`,
   "MTP layer count exceeds qwen block count", "Qwen structural
   validation", vision-tensor rejection) are Qwen loader code. They are used
   by `models/qwen/*`, `cli/prompt` and `text_sampling_defaults.hpp`. Move
   them to `models/qwen/` (a free function over `GgufReader`) and leave the
   reader generic. `HasMtpTensors` and `HasVisionTensors` (:936-949) are
   naming conventions of particular families and should go with it. Size:
   ~300 lines moved, include changes in ~10 files. Risk: **none**.

2. **The sampling preset is chosen by architecture and geometry inside
   core.** `core/text_sampling_defaults.hpp:38-48`. `TextPreset` checks
   `architecture == "deepseek4" / "inkling2_loop" / "qwen4exp"`, then the
   geometry gate `num_layers == 64 && hidden_size == 5120 && vocab_size ==
   248320` (Qwen3.8-27B). That is the `geometry == X` identity gate the
   project rules forbid. Its only caller (`cli/serve/inference_backend.cpp:4508`)
   is the qwen35 path, so the deepseek4/inkling2/qwen4exp branches are dead:
   serve sets those presets directly (:4609, :4694, :4886), and so does
   prompt (`cli/prompt/prompt.cpp:298-311`, which repeats the same chain).
   Proposal: each runtime/model declares its preset (a trait on the loaded
   model or a column in one per-architecture table), and core keeps only
   `ResolveTextSampling`. Size: ~60 lines. Risk: **none** if every
   architecture keeps its current preset. Other qwen35 sizes (4B and so on)
   would stay `kUnspecified` only if that is made explicit.

3. **Per-model CLI policy is split between a table and identity checks.**
   `cli/kv_cache_type.cpp`. `kTextModels` (:29-45) is the right shape, but
   `ResolveRecurrentState` (:224-252) gates on `architecture == "qwen35"` /
   `"qwen4exp"` outside the table, and its error text repeats that logic.
   Add `recurrent_fp16/bf16` columns and derive both the acceptance and the
   message from the table. The `gemma4` row (:36-37) has no runtime in this
   tree (`src/models/` has no gemma text model), so it is dead or a
   placeholder; remove it or comment why it is kept. The header pulls
   `models/qwen/hip/execution_policy.hpp` into every CLI user only to name
   fp16/k4v2/k4v4 (`KvCacheTypeName` via `QwenKvCacheStorageFor`, :74-80).
   Give `KvCacheType` its own name table and keep the Qwen mapping in one
   adapter. Size: ~80 lines. Risk: **none**.

4. **Qwen telemetry emitters in core.** `core/hip/detail/dispatch_telemetry.hpp:107-140`
   (`EmitQwenExecutionPolicy`, `EmitQwenRouteResolution`,
   `EmitQwenGraphEligibility`). Keep the generic `EmitDispatchTelemetry` in
   core and move the Qwen events to `models/qwen/hip/`. Risk: **none**.

5. **Two positional-read APIs in the platform layer.**
   `platform::ReadFileAt` (`mapped_file.cpp:408-442`, no error code, EINTR
   counts as failure) duplicates `platform::ReadAt` (`fs_posix.cpp:421`,
   `fs_windows.cpp`, with `std::error_code`). Likewise `OpenReadFile`/
   `DuplicateFile`/`ReopenUnbuffered` sit in `mapped_file.cpp`, which is
   really the file leaf's job. Merge them into `fs.hpp` and keep
   `mapped_file` for mappings only. `mapped_file.cpp` and `os_info.cpp` also
   branch on `_WIN32` inside one source; that is allowed by the leaf rule,
   but they are now large enough (512 lines) to split into
   `_posix`/`_windows` like `fs` and `pages`. Size: medium. Risk: **none**.

6. **`std::getenv` outside the env leaf.** `core/hip/detail/dispatch_telemetry.hpp:16`
   and `core/diagnostics/gpu_queues.cpp:145` read the environment directly
   while `gpu_queues.cpp:146` writes through `platform::SetEnv`. Add
   `platform::GetEnv` and use it in both places. Risk: **none**.

7. **GgufReader keeps a misleading `GetData()` for split sets.** A split set
   has `data_ == nullptr` but `size_ =` sum of shards
   (`gguf_reader.cpp:258-271`). Only `GetSize()` is used (bench,
   inkling2 test). Remove `GetData()` and rename `GetSize()` to
   `MappedBytes()` so no caller treats it as one contiguous span. Risk:
   **none**.

8. **Small leftovers.** `core/hip/staging.cpp:28-29` memsets pages that
   `CommitZeroedPages` already populated as zero. That is needed only on the
   `hipHostMalloc` fallback; skip it on the pinned path (saves one write
   pass per staging buffer). Risk: **none**. `cli/main.cpp:162-166`: the
   legacy `gufo-server` name routing is reached only after every command
   failed to match, and `options` there includes the unknown first argument.
   Check whether the alias is still shipped; if not, drop it (the "one
   canonical name" rule). Risk: **behaviour** (CLI alias).

## Looked at, fine

- `core/gguf_reader.cpp` parsing: every count is bounded by remaining file
  bytes and a 128 MiB descriptor budget before `reserve`. Strings, arrays
  (nested arrays refused), alignment (power of two, ≤ 2^32), duplicate
  keys/tensors, element-count overflow (`ElementCount` returns 0), block
  divisibility, tensor extent/alignment and the unsized-tensor sizing are all
  checked. Split sets check shard index/count/version/architecture,
  duplicates across shards and the total tensor count. Shards stay alive in
  `shards_` behind the string_views. Moves keep the mappings (and the
  `deque`-owned metadata strings) at stable addresses.
- `core/platform/mapped_file.cpp` open/close error paths close every handle
  on each failure. Zero-length files are refused. `OpenRange` does not check
  against the file size, but its only checks happen in callers (POSIX mmap
  past EOF would SIGBUS on touch; no caller found doing so).
- `core/hip/kv_block_layout.hpp` / `kv_block_pool.cpp`: overflow-checked
  geometry. The allocator keeps the `reserved_ <= free_` invariant across
  Allocate/TryReserve/TryResize/Release(reservation). Out-of-pool and double
  release are ignored by design. A failed allocation takes nothing. (The
  batched-peer failure the brief mentions is in the engine, not here.)
- `core/hip/committed_backing.cpp`: segment growth under a mutex with
  release/acquire publication. Pages are freed before charges on every
  failure path. The grow-ahead `jthread` is joined before `state_` is
  released (member order, header :118-121).
- `core/hip/weight_upload.cpp`: O_DIRECT reads stay within
  `kChunkBytes + kAlignment`. Fallback to buffered reads; failure is sticky
  and drains the queue; the destructor joins the workers before buffers are
  freed; ranges are checked against the shard.
- `core/hip/scratch_arena*.cpp`, `host_allocations.cpp` (totals are
  documented as cumulative), `pages_posix.cpp` population/prefault.
- `core/gguf_identity.cpp`: digest cache keyed by dev:inode:size:mtime:ctime,
  owner-only directory, atomic temp+rename, stamp re-checked after hashing.
  The direct-I/O reader stays in bounds, and futures are joined before their
  buffers are freed on exceptions.
- `core/device_code_identity.cpp` ELF section parsing is bounds-checked.
- `core/image.cpp`: dimension limit before pixel allocation (JPEG/PNG/WebP).
  libjpeg/libpng longjmp state is on the heap. EXIF orientation parsing is
  bounded. Base64 is strict/canonical with a size check before decode. HTTPS
  only, proxy off, redirects limited, and every connect address checked
  through `OPENSOCKETFUNCTION` (blocks private, mapped, NAT64, Teredo and 6to4
  ranges). Byte budget is enforced in the write callback.
- `core/quant/ggml_dequant.cpp` size helpers are overflow-checked.
  `core/quant/rotation.cpp` architecture list mirrors llama.cpp on purpose.
- Platform-leaf rule: no `windows.h`, `_WIN32` or `_MSC_VER` outside
  `core/platform/` except vendored `ggml-common.h`, a test
  (`models/inkling2/tests/cache/memfd_pages.cpp`) and the permitted
  `models/minimax_h3/media_posix.cpp`. No raw mmap/madvise/open in
  `core/hip/`.
- `cli/main.cpp` dispatch, `cli/model_artifact.cpp` (rejects EXL3 sidecars,
  dispatches on `text_config.model_type`), `cli/hc_mode_option.hpp`,
  `cli/inkling_dense_precision_option.hpp`.
