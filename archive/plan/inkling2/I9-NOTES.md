# I9 notes

Running notes for [I9-BRIEF.md](I9-BRIEF.md); design in [I9-DESIGN.md](I9-DESIGN.md).
Evidence: `build/b1/pass-20261129i9/`.

## A. Native MXFP8

- `convert.py text --mxfp8 native` (53 s) wrote
  `~/projects/models/llm/inkling-2-mini-gufo/inkling-2-mini-official-mx8.gguf`
  (18,917,992,032 bytes, 752 tensors; the BF16 file, 22.87 GB, is kept).
- `verify.py text --ours ...-mx8.gguf`: PASS (257 s).
  - All 8 MXFP8 tensors: E4M3 values and UE8M0 exponents bit-identical to
    official (all 128 experts), and the engine's integer rule equals the
    official `e4m3 * 2^(ue8m0-127)` on every element. Exponents 113..118;
    27k-47k subnormal E4M3 values per tensor.
  - Against unsloth UD-Q8_K_XL: every other tensor identical; the 8 MXFP8
    tensors decode to unsloth's BF16 bit for bit; the 8 `.mx_scale` tensors
    are ours only.
- `inkling2_weights_test` binds both GGUFs. MXFP8 file: BF16 2,999 MiB, F32
  141, MXFP8_E4M3 3,888, NVFP4 10,935, UE8M0 121.5.
- Choice: the BF16-expanded GGUF stays loadable (llama.cpp-readable, the A/B
  control of the bit-identity check, no extra code).

## B. WMMA prefill

- Head: prefill computes the LM head only for the rows it needs (last row,
  checkpoint rows, the oracle's sink); no change needed.
- Kernels: no scratch (an array captured by the load lambdas first gave 80 B;
  replaced by a struct). VGPRs 143-159 (BN 128), 54-75 (BN 32).

## C. Q8_0 drafter at load

- `inkling2_weights_test --draft-q8 ours-bf16-drafter unsloth-q8-drafter`:
  0 of 8,183,808 blocks differ. The load-time rule reproduces unsloth's
  `dspark-Inkling-2-Mini-Q8_0.gguf` byte for byte, so I8's DU measurements
  on our target (same acceptance, propose 4.5 vs 6.7 ms, +4 %) apply as they
  are.

## Reviews

- A+B round 1 (Claude reviewer): no P0/P1. P2: LDS vector alignment, the
  optional per-expert scale dropped by WMMA prefill, no load-time MXFP8
  contract check. P3: MXFP8 gate/up and down must match, SITU constant
  check, a MoE sub-ubatch test, near-zero split note, the term-count probe.
  All fixed.

## GPU rounds (evidence `build/b1/pass-20261129i9/`, production restored after each)

| Round | Content | Restore run |
| --- | --- | --- |
| r1 | A/B/C first pass, term counts, D profile (bf16_test, cache, server missed: script bugs) | b8b7b54dcdd0 |
| r2 | leftovers, profiles; **a build during the window replaced the binaries**: bench and server discarded | 141323fd99eb |
| r3 | 2 terms default, unbiased partial sums, Q8_0 drafter default; LDS-staged GEMV (rejected) | 02c9a7ee14f3 |
| r4 | two tiles per pass (rejected), staging reverted | 7ae41115f6f1 |
| r5 | no sched_barrier (rejected), one GEMV row per wave (kept) | 67f7da59db39 |
| r6 | final combined pass on the final code | 8fbc4169d900 |

Builds go through `safe-build.sh` (refuses while `window.lock` exists or a
started window has no rc file) since r4.
