# Memory, upload formats, startup and KV memory

Citations name the heading in
[docs/GFX1151-KNOWHOW.md](../../../../docs/GFX1151-KNOWHOW.md) (abbreviated)
and its date.

## Upload formats decide which routes run

The stored format of a tensor is not the format the kernels need. Decide the
uploaded format per tensor role from the kernels that read it
(`route::UploadEncodingFor(role, format)` in the qwen4exp engine), and refuse
formats no kernel of that role can read.

| Role | What went wrong | Fix and gain | Citation |
| --- | --- | --- | --- |
| HC inject rows | Stored Q8_0; fused inject paths need F32 | Expand to F32 at upload (exact): pp2048 +15.6 % | "Qwen4 gap to upstream", 2026-12-05 |
| DeltaNet alpha/beta | Q8_0 stack; fused GDN decode needs F32/F16/BF16 | F16 stack (host-decoded): 30 fewer GEMVs per token | same |
| Router | F32 kept for accuracy; ran SGEMM | F16: pp2048 +6.9 % | same |
| BF16 dense weights | Wide `Dense()` rounds activations to BF16 | Convert to F16 in place after upload: position-9 KL 0.0217 -> 0.0152 | "Qwen4 accuracy bring-up", 2026-12-04 |
| IQ4_NL embedding, Q6_K routed banks | No kernel reads them | Re-encode to Q8_0 on the host (IQ4_NL bit-exact; Q6_K at most d/2 per element) | same |
| Q5_K MTP block dense | Draft kernels read Q8_0 | Re-encode to Q8_0 (bound half a Q8_0 step, 0.40 % of block amax) | "Qwen4 decode and MTP imports", 2026-12-05 |
| BF16 dense (Inkling) | 5.49 GB per token | Q8_0 at load: 3.84 GB, decode +31-42 % | "Inkling I16", "Inkling I13-I17", 2026-11-29 |

Checklist per new file: for every role list stored format, uploaded format,
the fast route's accepted formats, and whether the route runs. A Flash-Next
pack whose inject rows were already host-widened F32 ran the fused routes;
the same engine on a GGUF with Q8_0 rows did not.

- Re-encoding is a quality decision: state the error bound and test it on
  random blocks plus an independent layout reference ("Qwen4 decode and MTP
  imports").
- Calibrated (statistics-aware) rounding, not the source dtype, carries quality:
  direct BF16 RTN and F16 RTN payloads matched exactly ("HC BF16-source Q8_0
  pilot", 2026-11-08). Lower per-projection error did not predict model quality
  ("All 200 HC matrices calibrated from BF16", 2026-11-08).
- Queued conversions must move with the buffers they convert: a split freed
  the combined `eh_proj` while a BF16 -> F16 conversion was queued on it ("Qwen4
  decode and MTP imports").
- Re-encode large banks in bounded chunks through the file handle and drop the
  page cache after each (64 MB chunks, 16 threads: "Qwen4 accuracy bring-up").

## Placement and page cache

- Match production allocation: device copies lost 3-8 % cold against mapped
  weights; anonymous huge pages gave about 2 % AR ("Loads, memory placement and
  scratch"). Weight placement keeps a 4 GiB reserve before choosing hipMalloc.
- Count only memory the GPU can use: `MemAvailable` included 5.3 GB of
  `CmaFree`, leaving about 4.5 GB GPU-usable ("political-sensitivity direction",
  production sessions correction, 2026-11-11). cgroup memory excludes most UMA
  GPU allocations ("Gufo FP16/native256K/C2 serving memory", 2026-11-04).
- Keep host-reserve headroom: a 35 GB KV pool dropped `MemAvailable` to 4.0 GiB
  and image requests failed; 30 GB left 11.3 GiB ("8 sessions sharing a 35 GB
  KV pool", 2026-12-01). A shared KV block pool beats per-session full-context
  allocation ("political-sensitivity direction", 4 slots sharing a 30 GB pool).
- Keep cache and disk I/O out of the page cache; drop and compact before the
  server allocates ("Upstream U6", 2026-11-09).
- Use internal NVMe for active artifacts (about 300 s load from USB against 30
  internal); write/delete cycles changed SSD latency ("Measurement and process
  know-how").

## Startup and code objects

- Load code objects at executor creation, one anchor kernel per translation
  unit, skipping objects the model cannot use (`exl3_moe` takes 194 ms to load,
  skipped for GGUF): first-token stalls over 0.5 ms 14 -> 1, Qwen4 AR on
  `prompt -n 16` 55.87 -> 58.51 tok/s; Flash-Next creation +259 ms ("Qwen4 long
  prompts, code-object loads", 2026-12-05; "FN-F window 7", 2026-12-01).
- Splitting one kernel TU into many changes codegen (per-TU IPSCCP and
  device-lib specialization); give shared helpers named-namespace `inline`
  linkage and check per-symbol identity with kerncmp (7,059 of 7,059 identical
  after the fix; the naive split changed 8 kernels) ("Flash-Next B9 structure
  split", 2026-11-08). Do not move a kernel or its helpers between TUs casually.
- Prefault mappings in bounded parallel chunks for cold startup; measure
  launch-to-ready and the first request (previous skill text).
- Warm each batch shape before capture or calibration; large lazy allocations
  caused 100 ms stalls (previous skill text). Flat scratch removed an 87.35 ms
  allocation stall ("Other: Qwen3.8-Flash-Next", PLE/I/O/graphs).
- Library reservations count: 32 MiB per rocBLAS handle (previous skill text).

## Scratch and KV sizing

- Size scratch from the real maximum of every model the engine serves, and
  document the margin: Qwen4 MTP long prompts fit because `max_q8_cols` was
  8192 on that file ("Qwen4 long prompts", 2026-12-05).
- Reserve decode and wide scratch at load ("Upstream U6").
- Size snapshots by valid KV rows and recurrent layers, not context capacity;
  size snapshot tails by cell ("FN-G variable-size KVarN snapshot tail",
  2026-12-01).
- Recurrent rollback can keep one full state plus exact update operands
  (about 147 MiB per session for seven drafts on Flash-Next) (previous skill
  text).
- Reuse scratch only after its last consumer; graph-captured addresses must
  stay valid ("Loads, memory placement and scratch").

## Long offline jobs (conversion, calibration)

- Stream huge checkpoints from disk; an eager reader of a 76.28 GiB checkpoint
  stalled below 8 GiB `MemAvailable` ("c03 calibration state residency repair",
  2026-11-05).
- Make jobs resumable at row granularity; budget disk per stage as reserve +
  new state + margin; size async write queues for the largest item (3.60 GiB
  logits exceeded a 2 GiB budget) ("completed row checkpoint recovery",
  "Elide ...", "terminal head 로그잇과 비동기쓰기큐 크기", 2026-11-05/07).
- For conversion the kernel choice dominates (17.837 -> 2.975 s); two streams
  was the sweet spot ("Offline EXL3 K8 ngram conversion", 2026-11-04).
