# Brief: Qwen4 — pass upstream on the remaining metrics (decode, MTP)

State after `GAP-BRIEF.md` (matched window `build/q4perf/w5-20261205T041410/`,
top of `docs/GFX1151-KNOWHOW.md`): prefill now leads upstream `816c2f8a` by
1-4 % at every depth. Still behind:

| tok/s | upstream | ours |
| --- | ---: | ---: |
| tg128 (d0 / d8192 / d32768) | 58.78 / 56.38 / 56.16 | 58.30 / 56.14 / 55.98 |
| MTP own block (`--mtp-model <UD-Q4_K_XL>`): pp2048 / tg128 | 3234 / 82.19 (56/100 drafts) | 3168 / 80.60 (56/97) |
| MTP Q8_0 sidecar: pp2048 / tg128 | 3285 / 75.76 | 3271 / 76.05 |

Acceptance matches, so MTP's gap is per-cycle cost (draft and/or verify
passes) and MTP-mode prefill (plain prefill leads, MTP-mode prefill trails:
the draft block's catch-up over the prompt).

## Order

1. Trace both binaries (`tools/prof/prof.py` / rocprofv3, as agent C did:
   scripts in `scratchpad/impC/`, `seg.py`) on the MTP own-block bench:
   split prefill catch-up, draft steps and verify passes; compare per-kernel
   time and launches. Fix what differs (draft block's re-encoded Q5_K→Q8_0
   dense matrices and how the draft block reads them, routes not taken for
   its shapes, catch-up over the full prompt vs last rows only, etc.).
2. AR decode residual (0.3-0.8 %): C found identical launch counts under the
   profiler. Check per-kernel time differences of the top decode kernels at
   batch 1 (GEMV bandwidth: upstream ~170 GB/s of a measured 240 GB/s
   ceiling); a GEMV that is slower than upstream's is the fix target.
3. Only after 1-2: beyond-upstream ideas with the biggest expected gain —
   decode GEMV bandwidth (tuned GEMVs here reach 89-91 % of the ceiling),
   MTP draft width / verify batching from Flash-Next (`profiles.hpp` still
   uses the Flash-Next MTP cost table, `mtp_costs_measured=false`; agent B's
   Qwen4 table is in KNOWHOW). Measure, keep only wins.

## Rules

Same as `GAP-BRIEF.md` (GPU lock wrapper, `llm stop`/`llm start`, no builds
while timing, structure: `kernels/rocm/qwen4/` + `route_policy.hpp` enums
decided once, no negated profile checks, Flash-Next device code and output
unchanged, accuracy checks with `scratchpad/impA/kl.py` against the w2 refs —
current max KL 0.0124, top-1 5/5 and 10/10 — MTP greedy equal to AR,
KNOWHOW entry for every measured result in the same commit, single-line
Conventional Commits, never push).
