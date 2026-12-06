# I2/I3 running notes

Design: [I2-DESIGN.md](I2-DESIGN.md). Update this file as work lands so another
agent can resume.

## Done

- 2026-11-29: closure analysis; I2-DESIGN.md written.
- Additive core: `GgufOpenOptions{allow_unsized_tensors}` + `GgufTensorInfo::sized`
  + `FirstUnsizedTensor()` (src/core/gguf_reader.*), `WeightUpload::CopyMapped`
  (src/core/hip/weight_upload.*), `platform::ReleaseMappedPages`
  (src/core/platform/prefault.hpp).
- `include/gufo/ext/` (14 forwarding headers), `src/ext/` (text aliases,
  state declaration copied from upstream, plain session-state allocator).
- `src/models/inkling2/` imported (`git checkout upstream/main --`, then
  unstaged); dropped provider.cpp, extension.cpp, extension.json,
  library.json, models.lock.json, functional/, stream_dialect.hpp;
  extension.cmake -> CMakeLists.txt.
- state_layout/cache_adapter: window rings as private-state components
  (kWindowStateBytes = 1024 rows x 2 KiB), staged restore, no BackingPlan.
- runner.cpp ported to `server::TextModelRunner` (runner.hpp has
  `Inkling2RunnerOptions` with an injected `make_cache_resources`).
  `<think>`/`</think>` re-spelling in Piece(); constraint vocabulary null;
  IsControlToken = tokenizer specials; text-only prompts carry no context.
- inference_backend: unsized-tensor fallback open (inkling2_loop only),
  `LoadInkling2`; kv_cache_type table row for `inkling2_loop`.
- CPU tests built and passing: inkling2_probe_test, inkling2_policy_test,
  inkling2_text_test (no --model: 267 checks), inkling2_weights_test (skips
  without files).

- `gufo`, `gufo_inkling2_hip`, `gufo_inkling2_runner` and the GPU tools
  (inkling2_cache_test, inkling2_spec_test, inkling2_oracle, inkling2_bench,
  inkling2_vision_bench) build in build/b1.
- Format: build/b1/fmt.sh -i on touched C++; build/b1/checkfmt.sh PASS (926).
  Upstream .hip files are left byte-identical (check-format covers .cpp/.hpp).
- CPU tests (ctest in build/b1): the 4 inkling2 tests, component_text_cache,
  text_model_runner, text_generation_scheduler, continuation_cache,
  continuation_disk_store, persistence_identity, row_block_admission,
  gguf_reader, gguf_identity, kv_cache_type, platform_prefault, openai_chat,
  all 14 cache_* CPU tests: pass.
  Not caused by this work: cache_disk_faults_test (LD_PRELOAD shim exits 1 in
  the build container), serve_cli_test (expects the pre-k6v6 kv-cache-type
  help text), cache_backing*_test (GPU).
- With the I1 GGUF (`~/projects/models/llm/inkling-2-mini-gufo/`, mounted
  read-only into the b1 container via tools/docker/pinned_rocm101.py
  --mount): inkling2_weights_test binds it (L0-19 NVFP4/NVFP4 with scales,
  L20-23 BF16/BF16, 186 BF16 + 554 F32 + 40 NVFP4 tensors) and
  inkling2_text_test --model passes 8367 checks.
- kernel scratch (check-kernel-resources.py --report on the b1 binary): two
  Inkling kernels use scratch with this compiler (fast attn_prefill_db<8,32>
  20 B / 12 spills, conv_state_k 16 B). The baseline is for the Nix release
  binary (16 other kernels also exceed it here), so allowances are decided on
  the release binary in I8; the json is unchanged.

- Second review (2026-11-29) fixes:
  - P1: `descriptor.hpp` (host-only) sets snapshot, fork,
    partial_prefill_retention; `inkling2_descriptor_test` builds a
    TextRunnerPool with that descriptor + persistence + a disk cache over the
    component-cache fake and runs a request.
  - P2a: `LoadInkling2` defaults the context to 262,144 when --context is
    absent (`event=inkling2_default_context`); explicit --context is refused
    above the native `inkling2_loop.context_length`.
  - P2b: `TextModelPreset::kInkling2` (temperature 1, top_k 0, top_p 1,
    min_p 0); LoadInkling2 sets it; CLI-supplied values still override
    (set_sampling_defaults keeps `supplied`).
  - P3a: framing moved to `framing.hpp`; a later thought streams nothing
    (never content); `inkling2_framing_test`.
  - P3a follow-up: a thought that opens after answer text (content_streamed,
    set when a text block opens) also streams nothing; framing test case.
  - P3b: Validate's refusal clears staged window states.
  - P3c: the DSpark artifact is fingerprinted from a reader opened with
    unsized tensors allowed.
  - D1 (built-in kInkling2 tool format): decided, not implemented; plan in
    I2-DESIGN.md "Decision needed" D1.

## In progress

- D1 is the next work item (see I2-DESIGN.md D1 plan).

## Next (I4 and later)

- I4: cache seam is live (Inkling2CacheAdapter in ComponentTextCache); add
  Inkling CPU cache tests, decide D2, docs/KV-CACHE.md Inkling section.
- D1 native tool dialect; D3/D4 fast BF16 kernels and DSpark on official
  weights (the official drafter is BF16 and the LM head BF16, so
  `--speculative dspark` is refused at load with our GGUF).

## Decisions

- See I2-DESIGN.md §3 and "Decision needed" (D1–D4).

## Upstream scratch copy

`git archive upstream/main src/models/inkling2 include/gufo/ext src/ext src/mem src/sched src/core src/cache src/cli | tar x`
into a scratch directory was used for reading.
