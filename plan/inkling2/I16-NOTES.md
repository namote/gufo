# I16 notes: Q8_0 dense, attention and head at load, and the sampling A/B

Branch `ai-tools/port-u4f`, base b8a0dbb9. CPU work only; nothing committed.
Brief: `I16-BRIEF.md`.

## Item 2. `--inkling-dense-precision stored|q8_0`

### What it does

- `q8_0` quantizes the BF16 matrices that UD-Q4_K_XL stores as Q8_0:
  - `attn_q`, `attn_k`, `attn_v`, `attn_gate`, `attn_rel` and `attn_output` of all 24 layers;
  - the LM head `output.weight`;
  - 145 matrices in all.
- It uses llama.cpp's rule (`QuantizeBf16ToQ8_0`, the drafter's rule), at load.
- The matrices then run on the integer kernels UD-Q4 already uses: `proj`, `oproj` and `head_fast` in `fast_plan.hpp`. The plan picks them from the types, so `hip/` is unchanged.
- These stay as stored, as in UD-Q4:
  - the sink and conv-tap projections (BF16 in UD-Q4 too; they take the `tiny` path);
  - the token embedding (one row per token, so no bandwidth gain; see the open decisions);
  - the loop controllers and router (F32 or F16 copies already; another path);
  - the experts: NVFP4 on layers 0–19, native MXFP8 on layers 20–23 (`bmoe`/`bmx`).
- A file already in Q8_0 (UD-Q4) is unchanged: no matrix is BF16.
- The default is `stored`, which keeps the HEAD behaviour. The user picks the default after the GPU pass.
- Name: there is one canonical long option; `--hc-mode` and `--kv-cache-type` are the precedent.
  - The value is `stored`, not `bf16`, because `stored` on UD-Q4 means Q8_0 (the file's types). This mirrors `DraftPrecision::kAsStored`.
  - Other models refuse an explicit value: `--inkling-dense-precision applies only to Inkling 2 Mini`.
- New layer combination: Q8_0 projections beside MXFP8 experts. UD-Q4 has Q8_0 experts there, and the official file has BF16 projections there. The plan flags are per layer and independent, and the BF16 WMMA expert planes (`p_bpl`, `p_apl`) are allocated whenever a layer has `bmoe`. So nothing new is dispatched, but no GPU test has run this combination yet. The GPU check list (S, C) covers it.

### How

- `weights.hpp/.cpp`:
  - `ForEachDenseMatrix` names the set;
  - `RetypeDenseToQ8_0` sets `type = Q8_0`, `size_bytes` and a new `TensorRef::q8_from_bf16`.
  - `data` stays the file's BF16 bytes: it is only the key of the device copy. Nothing on the host reads these matrices; this was checked in `engine.cpp`, the runner and the cache adapter.
- `engine.cpp`, `DeviceWeights::Upload`:
  - Each retyped matrix is quantized from the mapping in 34 MiB slices on 16 threads (`QuantizeBf16ToQ8_0Parallel`), with a `hipMemcpy` per slice into its own Q8_0 device buffer.
  - The streamed upload skips those file bytes, so the BF16 copies never reach the device.
  - Host memory: one 34 MiB staging buffer. The 2.2 GB of mapping pages that the read faults in are dropped with the rest at the end of `Engine::Create` (`ReleaseMappedPages`, as before).
  - stderr reports `inkling2: 145 dense matrices quantized from BF16 to Q8_0 at load; weights X GiB, upload Y s`.
- `Engine::Create(..., KvType, DensePrecision = kAsStored)` and `Engine::dense_q8_tensors()`.
- `runner.*`: `Inkling2RunnerOptions::dense_precision`.
  - The cache identity gains `dense_weights=q8_0-at-load:145` only when it applies, so the stored identity, and production's disk checkpoints, do not change. Checkpoints of the two precisions never mix.
- `dspark_layout.*`: `QuantizeBf16ToQ8_0Parallel`, which the drafter's load-time Q8_0 now also uses. Same bytes; it replaces the drafter's own thread loop.
- Serve plumbing (minimal, in I13's `src/cli/serve/`):
  - `serve.cpp`: the option is registered in both parsers (help and `serve llm`) and passed to `load()`.
  - `inference_backend.hpp/.cpp`: one trailing defaulted `load()` parameter, a refusal check for other models, one `LoadInkling2` parameter and the runner option.
  - New `src/cli/inkling_dense_precision_option.hpp`, like `hc_mode_option.hpp`.
- Tools: `inkling2_spec_test`, `_cache_test`, `_oracle` and `_bench` take `--inkling-dense-precision`.
- `docs/SERVER.md`: a row in the defaults table and a paragraph.

### Byte check against unsloth (CPU, done)

`inkling2_weights_test --dense-q8 inkling-2-mini-official-mx8.gguf Inkling-2-Mini-UD-Q4_K_XL.gguf`:

```
dense q8: 145 matrices, 34601472 blocks, 0 differ (0 scales), max code diff 0
  BF16 2.062 GiB -> Q8_0 1.096 GiB, quantized in 0.82 s (2.7 GB/s of BF16, page faults included)
inkling2 weights test: OK
```

All 145 of UD-Q4's Q8_0 dense and head tensors match byte for byte. The run was in the pinned closure, with the model directory mounted read-only.

### Load time and memory

- Quantize: 0.82 s for 2.21 GB of BF16 (page cache warm; this file is production's), 16 threads, page faults included.
  - From a cold page cache, add the disk read of 2.2 GB, about 1–2 s.
  - The 1.18 GB of `hipMemcpy` adds well under 1 s (not measured; the GPU pass reads it from the log line).
  - About 2 s more load in all, so no converter GGUF is needed.
- Device weights: 2.214 GB of BF16 become 1.176 GB of Q8_0, **−1.04 GB**.
  - With DSpark the drafter then gathers a 160 MB Q8_0 copy of its 65,536 proposal-head rows, as on UD-Q4, so the net is **−0.88 GB**.
  - The proposal head then reads half the bytes per propose.
- Per-token decode bytes (I7A §3 counts):
  - dense, 48 visits: 2.582 → 1.372 GB;
  - head: 0.922 → 0.490 GB;
  - layers 20–23 experts stay MXFP8: 4 visits × 8 × 7.96 M × (1 + 1/32) B = 0.263 GB, against UD-Q4's Q8_0 0.271 GB;
  - total: production's MXFP8 file goes from 5.49 GB to **3.84 GB per token**, the same as UD-Q4's 3.85. (I7A's 5.73 GB counted BF16 experts on layers 20–23.)
  - At I7A's 183 GB/s, that is about 21 ms per token, about 47 tok/s at 64 tokens. Measured so far: stored 35.5 tok/s, UD-Q4 46.8 tok/s.
- `PlanDefaultContext` still counts the file's mapped bytes as weights, so the default context is computed as before: about 1 GB conservative with `q8_0`.

### Exactness contracts on the Q8_0 path

These are the contracts UD-Q4 meets on the same kernels, and the GPU tools that check them (window 1, S and C):

| Contract | Check |
| --- | --- |
| verify = one-token decode, bit for bit | `inkling2_spec_test` part 1 (steps of 2–64 rows, corrupted proposals, CommitVerify) |
| batched rows = lone decode | `inkling2_spec_test` part 3 (DecodeBatch, VerifyBatch, mixed widths and buckets) |
| layered prefill = unsplit, decode in yields | `inkling2_spec_test` part 4, `inkling2_cache_test` step 2 |
| cache restores bit-exact; prefill independent of the split (restored prefix + tail = one pass) | `inkling2_cache_test` step 1 (fp16, and k6v6 at the same split) |
| DSpark greedy = plain greedy | `inkling2_spec_test` part 2 |

Host side, done: `inkling2_plan_test` `TestDenseQ8Retype` (on the official MXFP8 layout):
- the 145 matrices and only those are retyped; sizes are Q8_0;
- sink, conv taps, embedding and experts are untouched;
- the plan takes `proj`, `oproj` and `tiny` on every layer, NVFP4 on 0–19 and MXFP8 `bmoe`/`bmx` on 20–23, `head_fast`, and is batch capable;
- a second retype, and a Q8_0 file, change nothing.

`TestQ8Parallel` checks that the threaded quantizer gives the serial bytes for 0–5,000 blocks.

### CPU checks run

- Builds:
  - b1 `inkling2_plan_test`, `inkling2_weights_test` and `inkling2_cache_tree_test`;
  - `gufo`, `inkling2_spec_test`, `inkling2_cache_test`, `inkling2_oracle` and `inkling2_bench` (compile and link only).
- Runs: `inkling2_plan_test` OK, `inkling2_cache_tree_test` OK (the fake engine's `Create` signature), the `weights_test --dense-q8` byte check OK.
- The option appears in `gufo serve llm --help`.
- clang-format check mode on the changed files: the violations were fixed by applying the formatter's diff to those lines only.

## Item 1. Sampling A/B (GPU window; prepared, not run)

Note before running: in `runner.cpp` `ModeOf`, a request with `top_k != 0` or `top_p != 1` is neither *coupled* nor *GPU-linear*.
- The drafter's proposals are no longer drawn with the sampler's uniforms.
- The rows are sampled on the host after a device-to-host logits copy.

So arms (b) and (c) change the path as well as the distribution. The optional arm (d), temperature 0.75 only, keeps the coupled GPU path and separates the two effects.

### Arms

- (a) official: `temperature 1, top_p 1, top_k 0, min_p 0`
- (b) Flash-Next-like: `temperature 0.75, top_k 20, top_p 0.95, min_p 0`
- (c) `temperature 0.6, top_k 20` (`top_p 1, min_p 0`)
- (d) optional: `temperature 0.75` only

Arms are per-request fields. The server keeps production's flags:
- DSpark, `--typical-acceptance on`, `--think on`, kvarn-k6v6, 4 sessions, 524,288 context, mmproj;
- a test cache, port 18740.

Precisions are two servers, `stored` and `--inkling-dense-precision q8_0`.

### Window scripts (ready; the coordinator runs them)

`build/b1/pass-20261129i16/`:
- `lib.sh`: a copy of I12's, with `W`/`P` pointed here.
- `window1.sh`, about 3–4 h:
  - S/C exactness tools on q8_0;
  - N numerics: st/q8/q4 dumps, a `q8 -vst` dump against the stored dump (the BF16 path), and a check that the stored dumps equal I12's byte for byte;
  - B engine speed: plain decode 64/32k, DSpark, batch/spec, alternated st → q8 → st, plus UD-Q4 and the q8 prefill;
  - A server A/B: stored → q8 → q8 → stored, each with `i16_client.py speed` for arms a,b,c,d (short C1 ×3 and C4 ×4, ~36k coding-agent prompts C1 ×2 and C4 ×4, 512 tokens).
- `window2.sh`, about 3 h; starts after `r1.rc`:
  - per precision: `i16_client.py quality` (8 math + 4 code, seeds 1–2, 4 at once; code is run against asserts) and `loop` (seeds 1–4, I8's loop prompt);
  - `pi_agent.py --sampling ARM` (8 cases) for each arm, skipping stored (a), which is production's own record.
- `i16_table.py client.jsonl server-*.log`: per-request rows, never averaged. Each row has the server's `decode_tps`, the drafts accepted / proposed / `draft_rounds` (joined from the server log by prompt and generated tokens and the end time), accepted drafts per round, and generated tokens per round. Then the quality and loop scores.
- `i16_num.py build/b1/pass-20261129i9/ref`: KL, p99 and top-1 per dump.

Exact commands, after the build outside a window:

```sh
flock /home/m2on/projects/gufo/build/b1/.build.lock build/b1/build.sh gufo inkling2_spec_test \
  inkling2_cache_test inkling2_oracle inkling2_bench inkling2_plan_test inkling2_weights_test
nohup build/b1/pass-20261129i16/window1.sh > build/b1/pass-20261129i16/window1.log 2>&1 &
nohup build/b1/pass-20261129i16/window2.sh > build/b1/pass-20261129i16/window2.log 2>&1 &   # waits for r1.rc
```

Single jobs, if they go into another window, with lib.sh's `GR`/`job`, `$T`, `$D`, `$Q4`, `$P9`:

```sh
job s-q8-ds $B/inkling2_spec_test --model $T --dspark $D --inkling-dense-precision q8_0
job c-q8-k6v6-ds $B/inkling2_cache_test --model $T --ids $P9/tmp/ids12k.bin --dspark $D \
  --kv-cache-type kvarn-k6v6 --inkling-dense-precision q8_0
job n-q8-capital-pf $B/inkling2_oracle --model $T --inkling-dense-precision q8_0 \
  --ids $P9/ref/capital.ra.ids.bin --ref $P9/ref/capital.ra.ref.bin --out $P/num/q8-capital-pf.bin
job b-dec-q8 $B/inkling2_bench --model $T --inkling-dense-precision q8_0 --text $TXT --ctx 65536 \
  --ctxs 64,32000 --decode 64
# server: production flags plus --inkling-dense-precision q8_0; then
U=http://127.0.0.1:18740 python3 -I build/b1/pass-20261129i16/i16_client.py speed srv/client.jsonl q81 a,b,c,d
```

Pass criteria:
- S and C exit 0.
- The stored dumps are identical to I12's (this diff does not touch the stored path).
- The startup log shows the `145 dense matrices` line, and `inkling2_state_memory` shows the expected bytes.
- Q8_0 against the BF16 path: KL and top-1 near UD-Q4's distance on the same prompts (I8/I12 q4 dumps).
- For each arm: `pi_agent.py` 8/8, loop gate with no repeated lines on seeds 1–4, and quality no worse than arm (a) on stored.
- Timing per request and phase: 5 % and 10 ms; alternate before calling a flag.

Record every number in `docs/GFX1151-KNOWHOW.md` (Inkling section).

## Review

- Review (Claude subagent, read-only): no P0/P1. It traced host reads, the Upload keys/slices/exception safety, the plan for Q8_0 projections beside MXFP8 experts, DSpark with a Q8_0 head and BF16 embedding, the identity and the serve plumbing. P2 items fixed:
  - the Upload comment now says the mapping pages stay faulted until `Create` releases them;
  - the `QuantizeBf16ToQ8_0Parallel` whole-blocks precondition is documented;
  - the plan test's fake keys point into a 512-byte array (no out-of-range pointers);
  - the weights-test comment wording;
  - the window: the long prompt text is snapshotted once into `$W/long_repo.txt`, and `window1.sh` records `git diff --stat`, because the build carries other agents' uncommitted work (I14's `hip/fast.hip`). A stored-dump DIFFERS is attributed to that diff first.
- Kept as is: `TypesOf` in the plan test copies the private `Engine::Impl::PlanOf`.
- After the fixes: plan test OK, the 11 `inkling2.*` CPU tests pass, `gufo` builds, and the changed files pass the clang-format check.
- Re-review (a fresh Claude subagent, read-only): all five fixes are correct and add no bug; the final pass over the diff is OK.

## Open decisions (user)

1. The default precision after the GPU pass: `stored` or `q8_0`.
2. The value names `stored|q8_0` (brief example: `bf16|q8_0`).
3. Whether to quantize the token embedding as well. It saves 0.43 GB of memory but no bandwidth (one row per token), and UD-Q4 does quantize it. It is left out now.
4. The sampling default per the A/B, including whether arm (d) (temperature only, coupled GPU path) beats (b) and (c), which leave that path.
