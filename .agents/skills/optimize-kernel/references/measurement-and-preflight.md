# Measurement and preflight

Rules for getting a timing you can act on. Citations name the heading in
[docs/GFX1151-KNOWHOW.md](../../../../docs/GFX1151-KNOWHOW.md) (abbreviated)
and its date.

## Host state

- **Preflight every timed process** with `tools/bench/host_preflight.sh <out>`
  (no GPU containers or busy processes, `drop_caches`, `compact_memory`,
  `fstrim`, disk free, `vm.compaction_proactiveness` at 20, THP recorded).
  Without it, host state swung timings by 10-40 % ("Upstream U6/U7/U8",
  2026-11-09/10).
- **Fragmentation hurts latency-bound paths only.** With 1 free order-10 block
  MTP measured 39.09/68.39 tok/s; after drop+compact (15209 order-10 blocks)
  58.90/98.74; AR barely moved (31.76/31.48 against 32.63/32.13). MTP paid about
  +35 ms per cycle ("Upstream U6 combined GPU pass", 2026-11-09). MTP is the
  first metric to suffer from any host problem, so use it as the canary.
- **Sysctls matter invisibly.** `vm.compaction_proactiveness=50` cost MTP about
  18 % (d0 45.8-48.1 against 57.3-57.8) with nothing visible in buddyinfo or
  vmstat; AR unaffected ("Upstream U7 pre-reboot", 2026-11-09). A later run at
  50 did not reproduce the loss ("political-sensitivity direction", V1 entry,
  2026-11-11), so the cause is not fully separated: keep the preflight's value.
- **Small margins need a fresh host.** After a reboot the base MTP rates
  65.48/104.42 restored the 65.7/104.4 qualification, after 57.5/90-93 on a
  22-day host ("Upstream U8 post-reboot", 2026-11-10). An update and reboot
  together cannot be attributed to either.
- **No builds or other compute during a window**, not even "CPU-only" builds:
  one replaced the binaries a running window used ("Inkling I9 speed",
  2026-11-29); CPU work contends for LPDDR5X. A desktop GPU in use (busy
  11 %) makes timings advisory ("Request memory budgeting", 2026-11-03).
- The preflight's busy-process check counts only processes older than 5 s;
  it once flagged its own `ps` ("Upstream U8", 2026-11-10).
- A GPU health check must see busy and DRM engine counters moving, not only
  KFD0 or a small kernel succeeding: driver busy stayed 100 with KFD0 until a
  MODE2 reset ("EXL3 Layer44 scale-search completion stall", 2026-11-06).
- Record cold load separately from tok/s: single cold loads took 34.10, 34.48
  and 45.96 s with identical TG ("c03 sampled decode after full host
  preflight", 2026-12-03).

## Matched windows and controls

- **A deployed-model control first** in every window, reproducing its
  recorded numbers (Flash-Next c03 PP2048 about 1465, TG128 about 75): it
  proves the host is in the documented state ("Qwen4 ... matched windows",
  2026-12-04/05).
- **Alternate A B A B (or A B B A) in one window**; judge against the second
  control leg. Original-first ordering inflated an operator gain (512 rows
  0.55880 -> 0.42625 s in the matched rerun, "Original-first warmup inflated
  earlier gains") ("Elide discarded expert-down outputs", 2026-11-05). Arms
  from different windows are not comparable: upstream's own served TTFT moved
  1180 -> 1246 ms (+5.5 %) between windows ("FN-F window 4", 2026-12-01), and
  upstream's UD-Q4 pp2048 ranged 1823-1857 across windows without
  `--log-progress` ("Flash-Next against upstream main", 2026-11-30; "FN-F",
  2026-12-01).
- **Drop first-use runs.** A first run took 65.7576 s against 44.6663 s last
  ("Elide ...", 2026-11-05). The first trace pass over fresh weights ran up to
  ten times slower than the timed one (`tools/prof/prof.py` docstring).
- **Match everything that changes work:** pack, KV type, RoPE scaling,
  context capacity, sampling penalties (temperature 0 does not turn off
  presence penalty 1.5: "Same-pack TG/MTP attribution", 2026-11-02),
  diagnostic flags (`--log-progress` costs both arms about 100 ms of pp at d0:
  "FN-F rerun window", 2026-12-01), resident encoders (an embedded vision
  encoder of 927,587,264 B loads without `--mmproj`: "EXL3 refactor and native
  27B", 2026-11-04) and controls of the same source and capacity ("TG/MTP
  routed and HC optimization", 2026-11-02).
- **Equal output first.** Before attributing an MTP or decode delta, check
  output hashes and draft counts: draft work differed in 12 of 24 rows and
  explained most per-row gaps ("Upstream U8", 2026-11-10); c03's -5 % MTP d0
  came from a change that altered the greedy text ("FN-D", 2026-11-30).
- **Concurrent requests out of phase** route more experts: 26.9 tok/s each in
  step against 21.8 with the second request 0.45 s late ("FN-G windows
  G3-G4", 2026-12-01). Check start offsets before calling a C2/C4 regression.
- **Repetitive bench text inflates MTP**: 111 accepted at depth included 101
  lookup tokens ("TG/MTP routed and HC optimization", 2026-11-02); the d2048
  MTP rows are only comparable with rows measured the same way ("accuracy
  bring-up", 2026-12-04). Use real prose/chat/code prompts for policy.
- Cross-machine or published numbers are references, not controls ("Kyojin
  target comparison", 2026-11-02).

## Judging

- **Look per request and phase** (the harness flags 5 % and 10 ms); do not
  hide a slow phase in an average. A slower phase is acceptable inside a net
  gain when it is small and stated (AGENTS.md "Structure first") ("Exact
  live-row routed verification", 2026-11-02).
- **First pass flags are not regressions.** 89 of 692 timings crossed the gate;
  a cold reverse-order replay of the flagged ones left 6 of 216 above it, 48
  inconclusive ("c03 sampled decode after full host preflight", 2026-12-03).
- **Bimodal rows need a mechanism check.** Rows quantized by snapshot steps of
  about 80 ms were inconclusive ("EXL3 refactor and native 27B combined pass",
  2026-11-04; "Upstream U7", 2026-11-09). But short prefill at about 127 or 135
  ms was a real regression: every binary with one change was slow in all 21
  runs, and launch API time (8.2 against 5.4 ms) differed while GPU sync time
  was equal ("Upstream S3 batch regression", 2026-11-10).
- **Sampled decode** comparisons drift (up to +-30 % on the same request:
  "Inkling I13-I17", 2026-11-29); decide on greedy, keep sampled advisory.
- **Components do not add.** Changes that each won alone lost 1.27-1.66 % in
  combination ("Whole-model stream selection", 2026-11-02). Operator wins
  (2-3 %) are candidates until the whole model shows them.
- A gain smaller than the noise is not a gain (`s_setprio` under 2 %:
  "Inkling I10-I12", 2026-11-29). Record noisy results as noisy.
- A health-failed window qualifies nothing, including its control times
  ("Flash-Next Nix ROCm 10.1 prefill batch", 2026-11-01). A run that failed
  before inference is not a timing sample.
- When a metric's definition changes (decode-sum accounting since C4 charges a
  lockstep cycle to both members), older values are not comparable ("Upstream
  S3 batch regression", 2026-11-10).

## Profiling

- `tools/prof/prof.py run/show/diff`, with `--passes GAP_MS --pass N` to pick
  the timed pass. Summed kernel time is not latency: span 1434.413 ms, kernel
  union 1429.764 ms, summed 1770.529 ms ("Current shared5 prefill profile",
  2026-11-02).
- For model comparisons, rocprofv3 kernel traces split per forward at `Embed*`
  or the LM-head launch; compare per-kernel time and launch count per pass
  ("Qwen4 gap to upstream", "trace comparison", 2026-12-05).
- Tracing changes timing: under tracing the Qwen4 steady state matched
  upstream while unprofiled MTP stayed 1.6 % behind ("trace comparison",
  2026-12-05). Confirm with unprofiled runs.
- Profilers miss host pre-work before the first kernel ("Native PLE host
  attribution", 2026-11-02) and give no stall counters on this build; timing
  alone does not separate ALU, LDS and DRAM stalls ("Hardware facts";
  "Current shared5 prefill profile").
- Served processes: rocprofv3 can hang at exit and write nothing; use host perf
  or a bounded-wait kernel trace ("FN-G window G2", 2026-12-01).
- Engine-only against served gaps isolate serving-side work: -0.8 % against
  -2.6 %, about 25 ms per request outside the engine ("FN-F final window",
  2026-12-01).
- Per-stage sync flags (`EXL3_QUANT_PROFILE=1`) change timing and numerics
  ("Elide ...", 2026-11-05).

## Artifacts

- Check the binary that runs, not the source manifest: stale incremental ELFs
  and images without the needed kernels were caught several times ("c03
  final-pack runtime compatibility", 2026-11-07; "Flash-Next HC original
  BF16", 2026-11-09). Assert every changed object is linked ("Request memory
  budgeting", 2026-11-03).
- Docker and Nix binaries are not interchangeable controls (1567 against 1762
  tok/s, same model: "Measurement and process know-how"). Audit
  `LD_LIBRARY_PATH` so a Nix binary does not load the image's HIP.
- Keep stdout and stderr in separate logs when a script parses them ("c03 ...
  K8 runtime", 2026-11-07).
- bpftrace uretprobes break C++ unwinding (`std::terminate` 3 of 3); probe only
  non-throwing functions ("Upstream U7b", 2026-11-10).
- Avoid `pgrep -f` wait loops (they match themselves); wait on a PID or an rc
  file.
