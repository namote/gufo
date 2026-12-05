# Brief: Flash-Next against upstream gufo, matched, then improve

User request 2026-12-05: after Qwen4 ("그거보고 플레시넥스트도 개선하자"), carry
the lessons back to Flash-Next. Follow the optimize-kernel skill's new-model
bring-up checklist (`.agents/skills/optimize-kernel/SKILL.md`), steps 2-5,
on Flash-Next: profile against our own ceiling first, upload formats, routes
not taken, upstream last.

## Files

- Same GGUF for both binaries: `unsloth/Qwen3.8-Flash-Next-GGUF@38bb39ee`
  UD-Q4_K_XL (four shards) and `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`,
  at `/home/m2on/projects/models/llm/qwen-3.8-flash-next-ud-q4-k-xl-gguf/`
  (DONE marker when verified). Upstream's documented target is this file.
- Production pack (ours only): `/home/m2on/projects/models/llm/flash-next-exl3-gufo-c03`
  with its documented command (MTP 6, kvarn-k8v8, q8-calibrated HC).
- Upstream: build `/home/m2on/projects/models/eval/gufo-upstream/build` (obj/gufo),
  source `.../gufo-upstream/source` (`816c2f8a`); its Flash-Next engine
  `src/models/qwen38_flash_next/`, docs `docs/internal/models/qwen3.8-flash-next/`.
- History: KNOWHOW entries on the 11-30 matched run (ours 7-11 % slower decode,
  4-10 % slower prefill on UD-Q4), the Qwen4 lessons at the top of KNOWHOW and
  `.agents/skills/optimize-kernel/references/new-model-lessons.md`.

## Steps

1. Matched quick look (ours HEAD vs upstream, same GGUF, FP16 KV, temperature
   0): `bench -p 2048 -n 128 -d 0,8192 -r 2`, plus MTP with the shared Q8_0
   file. Direction only; the lead runs the preflighted window.
2. Per-pass rocprofv3 traces of both (scripts in the session scratchpad
   `impC/`, `impD/`: `seg.py`, `esegs.py`, `cmpseg.py`, `prof1.sh`): per
   kernel time, launches, % of 240 GB/s (decode) for prefill, AR decode token,
   MTP draft and verify passes.
3. For every gap: upload format (stored vs uploaded vs what the fused route
   needs), routes not taken (route_policy rules, instance tables), upstream
   kernel deltas (diff upstream's Flash-Next files against the merge base).
   Fix in our structure (route_policy rules decided once, no negated profile
   checks, kernels with provenance).
4. Production rule: any change that alters the c03 EXL3 production output or
   its speed must not be committed; measure it, record it in KNOWHOW, and
   report it for the user to decide. Changes that touch only the GGUF path
   may be committed if c03 greedy outputs stay identical and c03 device code
   is identical per `tools/prof/kerncmp.py` for kernels c03 launches.
5. EXL3 (c03, production) is in scope too. Upstream has no EXL3 path, so
   there is no upstream baseline: profile c03 against our own ceiling (per
   kernel % of 240 GB/s at decode, launches, prefill per stage). Shared parts
   (attention, DeltaNet, HC, router, MTP) improved for the GGUF benefit c03 as
   well. For EXL3-only kernels: implement and measure candidates on the
   branch; commit those that keep c03 greedy output byte-identical and are
   faster; hold any that change c03 output (record the measured speed and
   accuracy in KNOWHOW, report them for the user's approval).

## Rules

GPU flock wrapper `scratchpad/gpu_run.sh`, `llm stop` before GPU work and
`llm start` after (always), no builds while timing, never `pgrep -f`/`pkill -f`,
KNOWHOW entry for every measured result in the same commit, CPU tests
(`qwen4exp.*`) and `check-format` pass, single-line Conventional Commits,
never push, second-reviewer review with each finding verified.
