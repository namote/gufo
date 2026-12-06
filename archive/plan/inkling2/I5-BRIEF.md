# I5 brief: KVarN compression for Inkling's global K/V

Read these first:
- `plan/inkling2/PLAN.md` §3 I5 (Korean)
- `plan/inkling2/I2-DESIGN.md`
- `plan/inkling2/I6A-DESIGN.md`: demand-mapped pages, park/session addresses, lending, copy-on-write
- `plan/inkling2/I4-AUDIT.md`
- `docs/KV-CACHE.md`: the KVarN parts and the Inkling section
- `AGENTS.md`
- `docs/GFX1151-KNOWHOW.md`: search for KVarN, k4v2, k4v4, k6v6. Its quality and speed findings for 27B and Flash-Next apply here.

Branch `ai-tools/port-u4f`, HEAD 72aee10a.

Our KVarN lives in:
- `src/core/hip/kvarn_layout.hpp`, `kvarn_checkpoint.hpp`, `detail/kvarn_device.hpp`
- `src/models/qwen/hip/kernels/attention_kvarn.hip`, `ops/kvarn.hpp`, `kvarn_layout.hpp`
- Flash-Next: `src/models/qwen38_flash_next/`
- options: `src/cli/kv_cache_type.cpp`

## Goal

Inkling accepts `--kv-cache-type kvarn-k4v2|kvarn-k4v4|kvarn-k6v6` for its 16 global K/V streams, plus the DSpark global layer if that applies. The window rings stay FP16: they are bounded at 1,024 rows, so compressing them gains little.

Rules:
- Reuse our KVarN formats and quantizers unchanged: the same encode/decode and the same group and boundary rules. Then Inkling's compressed K/V is defined by the same numerics we already qualified.
- The default stays fp16 until I8 measures quality against R-A on the long dumps. Record a recommendation.
- Make compression work with I6a's demand-mapped pages. Page size in rows, park addresses, copy-on-write, lending and restore by mapping must all hold for compressed rows.
- Make it work with the cache adapter, with the checkpoint component kinds and identity carrying the KV type. Inkling checkpoints of different KV types must never mix.
- Flash-Next and 27B KVarN behaviour must not change. Share code by including the existing headers, not by editing them. If you must edit a shared header, prove with existing tests that Qwen is unchanged.

## Steps

1. Design note `plan/inkling2/I5-DESIGN.md`. Cover:
   - Inkling attention specifics against Qwen KVarN: head_dim 128, 8 KV heads; Q/K L2 clip; V RMS norm without gamma; the relative bias; the sink; log scaling τ; 3 visits per looped layer.
   - Where quantization happens (at K/V write), and the decode, prefill and verify kernels that read compressed rows. Upstream Inkling attention kernels are in `hip/kernels.hip` and `hip/fast.hip`.
   - Bytes per token for each KV type, the effect on page counts, checkpoint size and default context.
   - The kernel plan.
2. Implement it, with CPU tests for:
   - layout and page math
   - adapter identity separation by KV type
   - encode/decode round trip against the existing KVarN CPU oracle, if one exists (`qwen_attention_kvarn_ops_test` has `TestRewindRequantize`)
   - the kv_cache_type option table

   Write the GPU tests now so they can run in I8: an oracle comparison with KVarN on the long dumps, and `inkling2_cache_test` with KVarN. List them in `I5-NOTES.md`.

## Rules

- No GPU, model or server runs. No production changes.
- Build only with `build/b1/build.sh`. Run CPU tests through `build/b1/build.sh --run ...` and check formatting with `build/b1/checkfmt.sh`.
- Never run `~/projects/_ai.tools` code or `ai-tools/*` images. Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Do not touch `tools/exl3_quant/hc/`, `plan/exl3/HC-Q8-CALIBRATION.md`, or the untracked `plan/research/*.md`.
- A parallel agent (I6b) owns the shared cache and core code: `src/cache/*`, `src/core/hip/scratch_arena*`, and `src/cli/serve/component_text_cache*`. Do not edit those. If you need a change there, write it in your notes for the coordinator.
- Do not commit. Keep notes in `plan/inkling2/I5-NOTES.md`.
- Get a separate Claude reviewer subagent to review your diff, fix what it finds, and have it re-review before you report.
- For genuinely hard questions, write a "Decision needed" entry and continue.

## Report (English, concise)

Design summary, files, tests and results (with commands), bytes and page numbers, I8 GPU commands, the reviewer's findings and their fixes, and open decisions.
