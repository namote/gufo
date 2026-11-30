# HC Q8_0 calibration

Offline conversion tools for Flash-Next HC down/up weights. They supplement
the EXL3 pack with calibrated **Q8_0**, not another EXL3 tensor format. The
source is the original BF16 snapshot; the existing F16 pack supplies a separate
legacy rounding control. The CPU quantizer is the reference; an optional validated HIP/FP64 worker
generates all 200 matrices. Neither generator changes a model pack. The explicit `capture_window --execute` command temporarily
stops the owned server, captures inputs on the GPU, and restores its settings.

| File | Role |
| --- | --- |
| `inventory.py`, `weights.py` | Header inventory and direct BF16-bit expansion to FP32; no intermediate F16 |
| `quant.py` | Full-H GPTQ-style sequential error feedback with fixed stored F16 group scales |
| `refine.py` | Reuses the saved GPTQ/control files and H; compares code-only and code-plus-scale coordinate refinement |
| `test_cpu.py`, `test_refine.py`, `check.py` | Optional NumPy/safetensors CPU checks, independent brute-force numerical oracles |
| `prepare_capture.py`, `build_capture.py`, `capture_hook.hpp` | Separate frozen collector build (4105c4b1 layout; B10 before 2026-11-30); first attention HC only |
| `prepare_inputs.py` | Bounded pilot from existing c03 and separate holdout token files; hash-checked, no retokenization |
| `capture_window.py` | Serialized GPU window, prefill/decode full-logit control, resource bounds and owned-server restoration |
| `prepare_stats.py`, `test_stats.py` | Validated saved captures to phase-specific H; excludes decode's prefill prefix |
| `score_saved.py` | Per-document evaluation of saved candidates on decode and prefill; no refitting |
| `ORIGIN.json` | Original source hashes and the preserved migration evidence |

Status: the first-site pilot has expanded to **100 HC sites / 200 matrices**,
including all three MTP HC sites. Bounded all-site collection and GPU generation
are complete; native, production-loader, BF16 quality and throughput qualification
have passed for plain GPTQ and are recorded separately in `build/exl3-hc/`. Do not treat file generation as
runtime qualification. See the active [HC plan](../../../plan/exl3/HC-Q8-CALIBRATION.md).

The full path is `prepare_all_capture` → `run_all` / resumable `run_saved` →
`package` → `qualify_quality` → `qualify_decode` → `qualify_runtime`. Saved successful captures,
H, packed results and B10/BF16 controls are reused. `gpu_window` serializes only
the owned service and restores its exact configuration after each bounded batch.
The all-site input set has 1024 calibration and 873 separate held-out scalar
rows at every site. MTP collection is teacher-forced; recurrent draft acceptance
is measured by the final actual MTP benchmark. Prefill and scalar decode are
scored separately because the down projection can retain F16 in prefill. The
explicit probe `--prefill-reference` option reuses stored BF16 logits at matching
corpus positions without relabeling the reference or weakening payload checks.

The production sidecar is a directory `hc_q8/` containing config, safetensors,
and receipts, plus **`hc_q8.json` at the model root**, copied from the sidecar's
manifest. All 200 entries must match the target F16 weights and packed payload
hashes. A missing pair, bad hash or invalid Q8 payload fails rather than silently
converting F16. When neither sidecar nor root manifest exists, legacy loading
is unchanged. Root receipt identity invalidates incompatible conversation caches.
Original F16 down remains available for high-precision prefill routes.

## Commands

From the gufo repository root, with NumPy and safetensors installed:

```sh
python3 -m tools.exl3_quant.hc --help
python3 -m tools.exl3_quant.hc inventory --model /path/to/BF16 --dtype BF16 --output build/exl3-hc/inventory.json
python3 -m tools.exl3_quant.hc quantize --source-model /path/to/BF16 --target-model /path/to/pack \
  --tensor exact.hc.input_mix_weight_down.weight --stats /path/to/stats.npz \
  --receipt /path/to/receipt.json --output build/exl3-hc/down-gptq
python3 -m tools.exl3_quant.hc refine --source-model /path/to/BF16 --target-model /path/to/pack \
  --baseline build/exl3-hc/down-gptq --stats /path/to/stats.npz \
  --output build/exl3-hc/down-refined --sweeps 6
python3 -m tools.exl3_quant.hc.prepare_stats --capture /path/to/clean-capture \
  --inputs /path/to/pilot-inputs --source-model /path/to/BF16 --target-model /path/to/pack \
  --phase decode --projection down --output build/exl3-hc/down-stats
```

The target on this host is `~/projects/models/llm/flash-next-exl3-gufo-c03`.
Both model paths are explicit; there is no retired-project path or automatic
substitute. Source models, completed controls and output directories are not
overwritten. New outputs belong under `build/exl3-hc/`.

Run the optional numerical tests in the existing shared pinned image:

```sh
python3 -m tools.exl3_quant.hc.check --output build/exl3-hc/cpu-001
```

The command uses `tools/docker/pinned_rocm101.py`, mounts source read-only,
exposes no GPU devices, disables network, and writes `cpu.log` in a new run
directory. It rejects an existing output directory and removes only its own
uniquely named container if the 120-second CPU check times out. It does not
install packages. The top-level hosted EXL3 suite stays
standard-library-only; `hc/` intentionally has no `__init__.py`, so unittest
discovery does not recurse into these optional numerical tests. Direct local
tests: `TMPDIR=/tmp python3 -B -m unittest tools.exl3_quant.hc.test_cpu tools.exl3_quant.hc.test_refine`.

## Numerical and file contract

- Statistics: `H = X.T @ X / calibration_rows`; full input-channel correlations,
  not diagonal/group-only H. Down inputs are after HC norm; up inputs are after
  scaled SiLU. Norm is not folded into weights. Keep phase, upstream down-weight
  state and runtime/source identities. A changed down path can change up inputs.
- `stats.npz` contains `H` and `X_holdout`. The receipt schema is
  `gufo-hc-input-gram-v2`: tensor, BF16 source and F16 target identities
  (`dtype`, `model_index_sha256`, raw `weight_sha256`, `shape`), `stats_sha256`,
  `input_space=unfolded_projection_input`, `H_normalization=sum_xxt_div_rows`,
  `synthetic=false`, calibration/holdout row counts and disjoint document IDs,
  `capture_source_sha256`, `capture_runtime_sha256`, `upstream_weight_state_sha256`.
  Content overlap must also be audited by the collector; the generator cannot
  establish provenance or semantic independence from IDs alone.
- GPTQ fixes actual F16 stored scales from BF16 RTN and uses full-H feedback
  with 1% mean-diagonal damping by default. No act-order permutation. Invalid
  data, unsupported scales or factorization failure stop explicitly.
- Refinement starts both branches from that same saved GPTQ candidate. Up to
  six sweeps; codes move ±1 only when the regularized objective decreases.
  The scale branch also chooses the fixed-code least-squares optimum on the
  positive F16 grid. Both use `H + existing damping I`; raw-H and held-out
  errors are reported separately. Holdout never drives the updates.
- Payload: U8 `[out,in/32,34]`, little-endian F16 scale + 32 int8 codes,
  codes [-127,127]. A zero group may retain zero scale. Code-only refinement
  retains scale bytes; joint refinement may change them. No new inference
  format or kernel is implied.
- Five-way comparison: legacy F16 RTN, BF16 RTN, GPTQ, GPTQ+codes,
  GPTQ+codes+scales. Reuse existing packed controls and H; no baseline rerun.
  Results include hashes, weighted SSE, held-out SSE/p99/max and refinement
  time. Outputs remain `NOT_RUNTIME_QUALIFIED`; there is no automatic selection.

The full-H CPU implementation is a correctness reference. The optional GPU
worker preserves its FP64 sequential feedback and passes byte-exact saved CPU
packing controls; generation speed is separate from inference throughput. A 10240-column H alone needs 800 MiB in FP64, with
additional factorization/work buffers. Screen a bounded real site first.
Projection error is not connected-HC/model quality, and this weight correction
does not remove activation-Q8 error. Final deployment requires native packing,
connected HC, decode quality and MTP acceptance/whole-model throughput checks.

## Bounded collector preparation

The collector instruments only a new source snapshot under `build/`; it does
not patch the running checkout. It records first-attention down inputs after
F32 norm and up inputs after scaled SiLU on both branches, using the same GPU
stream and an explicit completion before writing. Graphs are disabled during
capture so replay cannot skip the host export. Unsupported deferred/F16 norm
paths fail; this first-site pilot does not cover other sites or MTP.

The patch points follow the executor of 4105c4b1 (retargeted from the B10
revision 9eb3cbdb on 2026-11-30; ORIGIN.json `retarget`). The captured sites,
row layout and F32 dtype are unchanged, and the probe loads the mixers with
`HcMode::kQ8` (load-time Q8_0, as B10 always did; the fp16 default since
c16123f9 would change the decode up inputs and lacks the Q8_0 copies the
all-site registry needs; do not pass `--hc-mode` to the collector). Values are
not bit-identical to B10 captures: later kernels changed rounding upstream. `build/b1/obj` is the 4105c4b1 build, and its `gufo`
equals the installed `runtime-20261130a` (FN-MATCHED-BENCH notes): that
reference alone proves the object cache (`proof: reference-only`, weaker than
a B10 receipt). `prepare_all_capture` takes its revision and proof from the
`SOURCE.json` beside `--objects`, so it follows a 4105c4b1 `prepare_capture`.

```sh
python3 -m tools.exl3_quant.hc.prepare_capture --revision 4105c4b1 \
  --output build/exl3-hc/capture-4105-001 --objects build/b1/obj \
  --cache-reference ~/.local/share/gufo/runtime-20261130a/gufo
python3 tools/docker/pinned_rocm101.py run --build-dir build/exl3-hc/capture-4105-001 \
  --source build/exl3-hc/capture-4105-001/source --source-readonly \
  --mount "$PWD/tools/exl3_quant/hc:/hc-tools:ro" --raw /usr/bin/env -- \
  PYTHONPATH=/build/source PYTHONDONTWRITEBYTECODE=1 /opt/venv/bin/python3 /hc-tools/build_capture.py
python3 -m tools.exl3_quant.hc.prepare_inputs \
  --calibration tools/exl3_quant/flash_next/c03-input-ids.safetensors \
  --holdout /home/m2on/projects/models/eval/flash-next/hc-holdout \
  --output /home/m2on/projects/models/eval/flash-next/hc-pilot-002
```

These commands are CPU-only. The B10 `capture-b10-001` and `hc-pilot-001`
remain the recorded evidence of the earlier calibration; a capture on the
4105c4b1 collector is a new input set, and B10 controls compare against it
only as a cross-revision reference. A later GPU runner must
take the shared owner lock, preserve/restore the current owned service, check
source/ELF/input identities, validate exact coverage and finite exported rows,
and prove the small capture-on/off control before using the inputs. No full
baseline rerun. The legacy B10 cache's stale CMake revision is not its source
proof: its retained `gufo` must match the qualified B10 binary and receipt.
