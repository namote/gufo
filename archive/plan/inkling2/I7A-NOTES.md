# I7a notes

Running log of [I7A-BRIEF.md](I7A-BRIEF.md); design in
[I7A-DESIGN.md](I7A-DESIGN.md). No GPU, model or server run in this stage.

## 2026-11-29

- Read PLAN, I2-DESIGN (D3/D4, §6), FORMAT §6, I1-RESULTS, upstream
  README/BENCHMARKS/EXPERIMENTS, optimize-kernel skill, KNOWHOW ceilings.
- Checked the generic BF16 GEMM ISA (`gemm_k<30,1>` in the b1
  `kernels.hip.o`, extracted with `build/b1/tmp/i7a/isa.sh`): per 8-element
  chunk `v_fma_f32 s, w0, x0, 0` then 7 `v_fmac_f32`, then `v_add_f32 acc,
  acc, s`; xor-16…1 butterfly. The new BF16 kernels reproduce this order with
  explicit FMAs (bit-identical to the generic tier); the new `k_bgemv<2304,2>`
  ISA shows the same chain (`v_fma_f32 …, 0`, `v_fmac`/`v_dual_fmac`, then
  `v_add_f32 acc, 0, s0`, `acc += s1`, …).
- Design note written (I7A-DESIGN.md). DSpark choice: BF16 drafter kernels.

### Implemented

| File | What |
| --- | --- |
| `src/models/inkling2/hip/fast_plan.hpp` (new, host) | `PlanDecode`: per-layer decode kernels from tensor types; `batch_capable` |
| `src/models/inkling2/hip/fast_bf16.{hpp,hip}` (new) | `GemvBf16` (fused ≤ 8 matrices, row map, softcap, token groups of 256), `MoeGemvBf16` (expert-grouped), `PlanBf16`, `Bf16TileMatrix` |
| `src/models/inkling2/dspark_layout.{hpp,cpp}` (new, host) | `ClassifyDraftMatrices` (all Q8_0 / all BF16 / refused), `DraftTargetSupported` |
| `src/models/inkling2/engine.cpp` (dispatch, plan, drafter attach only) | `LayerFast` BF16 flags from `PlanOf`; DLayer BF16 projection / output / MoE branches; BF16 head; `BatchCapable()` = plan; `G`/`GenericG` route BF16 matrices to `GemvBf16` (same bits); `AttachDrafter` takes Q8_0 or BF16 embedding and head, requires batched verification |
| `src/models/inkling2/dspark.{hpp,cpp}` | BF16 drafter path (layers, injection, head through the row map, BF16 Markov table); `Target` gains the embedding / head types |
| `src/models/inkling2/hip/dspark.{hpp,hip}` | `Embed` BF16 rows, `Attn` F32 output, `Swiglu` F32 output, `LrLogitsBf16Batch` |
| `src/models/inkling2/tests/plan_test.cpp` (new, CTest `inkling2.plan`) | plan / tile plan / drafter layout |
| `src/models/inkling2/tests/bf16/bf16_test.cpp` (new GPU tool `inkling2_bf16_test`) | BF16 kernels vs generic kernels byte for byte |
| `src/models/inkling2/tests/oracle/npz_to_dump.py` (new) | R-A/R-B `.npz` → oracle `--ids` / `--ref` files |
| `src/models/inkling2/CMakeLists.txt` | the new sources and the two test targets |

### Build and tests (CPU, b1)

- While I6a's session-state change was mid-way, `engine.cpp` did not build
  in the shared tree; my engine hunks alone, applied to the committed
  `engine.cpp` against the committed headers (`build/b1/tmp/i7a/shadow2`,
  `g++ -c` with the b1 flags), built without errors or new warnings. Once
  I6a's state code landed (03:58), the shared tree built in full:
  `build/b1/build.sh gufo_inkling2_hip inkling2_plan_test inkling2_bf16_test
  inkling2_spec_test`, then `gufo inkling2_oracle inkling2_bench
  inkling2_cache_test` and the CPU tests (no new warnings from my files).
- `ctest -L inkling2`: 8 of 9 pass (probe, plan, weights, policy, text,
  framing, descriptor, cache_tree); `inkling2.state_memory` is I6a's new test,
  not built by my target list ("Not Run").
- `build/b1/build.sh --run /build/obj/src/models/inkling2/inkling2_plan_test`
  → `inkling2 plan test: OK`.
- `ctest -R '^inkling2\.(probe|plan|weights|policy|text|framing)$'` → 6/6
  passed (weights skips its model files: none mounted in b1).
- `npz_to_dump.py` on `ref/bf16/capital.ra.npz` (host, reference venv): 43
  rows; `compare_dumps.py ref ref` → KL 0, top-1 100 %.
- `build/b1/checkfmt.sh`: clean for every file I touched (formatted with the
  pinned clang-format, only my line ranges in `engine.cpp` and the dspark
  files). Remaining violations are in I6a's files (`src/ext/session_state*`,
  `session_rows.cpp`, `state_budget.cpp`, `state_layout.hpp`,
  `cache_adapter.hpp`, `inference_backend.cpp`) and `runner.cpp`.

### Kernel resources (`check-kernel-resources.py --report`, b1 objects)

- First build: `k_bgemv<3072,2>` 200 B scratch (49 spilled VGPRs),
  `k_bgemv<9216,1>` 488 B (121): the compiler keeps the widened F32 weights
  across the token loop (loop-invariant), twice the weight registers. Fix:
  one row per wave at K 3072; at K 9216 the packed weights are made opaque
  per token (empty `asm volatile`), so they are widened per token; input
  loads fenced in groups of three chunks.
- Release `gufo` (`--report inkling2`): the only Inkling kernels with
  scratch are the pre-existing `attn_prefill_db<8,32>` (20 B) and
  `conv_state_k` (16 B).
- Now: `fast_bf16.hip.o` 0 of 6 kernels use scratch (VGPRs 127 / 233 / 134 /
  190 / 234 / 127), `dspark.hip.o` 0 of 35. No allowance needed.

## I8 commands (GPU host, one combined window, after the timing preflight)

Build first, CPU only, outside the window (needs I6a's engine state to build):

```sh
build/b1/build.sh gufo inkling2_bf16_test inkling2_spec_test inkling2_cache_test \
  inkling2_oracle inkling2_bench inkling2_plan_test
```

GPU runs through the same pinned closure with the devices and the model
directory (read-only):

```sh
R="python3 -I tools/docker/pinned_rocm101.py run --gpu --build-dir build/b1 \
   --mount $HOME/projects/models:/models:ro --"
B=/build/obj/src/models/inkling2
M=/models/llm/inkling-2-mini-gufo
T=$M/inkling-2-mini-official.gguf
D=$M/dspark-inkling-2-mini-official.gguf
U=/models/llm/inkling-2-mini-unsloth/dspark-Inkling-2-Mini-Q8_0.gguf
mkdir -p build/b1/tmp/i8

# 1. kernels: BF16 tier = generic tier, byte for byte (random data)
$R $B/inkling2_bf16_test
# 2. verification rows / batched rows = lone decodes, DSpark output = plain,
#    with our BF16 drafter and with Unsloth's Q8_0 drafter on our target
$R $B/inkling2_spec_test --model $T --dspark $D
$R $B/inkling2_spec_test --model $T --dspark $U
# 3. cache capture/restore with the drafter (2,048-token ids from any text)
$R $B/inkling2_oracle --model $T --text /build/source/docs/GFX1151-KNOWHOW.md \
   --n 2048 --tokenize-only --ids-out /build/tmp/i8/ids2k.bin --out /dev/null
$R $B/inkling2_cache_test --model $T --ids /build/tmp/i8/ids2k.bin --dspark $D
# 4. accuracy against R-A (and R-B as the envelope): prefill and decode paths
for p in capital code korean math; do
  for m in ra rb; do
    ~/.local/share/inkling2-ref/venv/bin/python -I \
      src/models/inkling2/tests/oracle/npz_to_dump.py \
      ~/projects/models/eval/inkling2/ref/bf16/$p.$m.npz build/b1/tmp/i8/$p.$m
  done
  $R $B/inkling2_oracle --model $T --ids /build/tmp/i8/$p.ra.ids.bin \
     --ref /build/tmp/i8/$p.ra.ref.bin --out /build/tmp/i8/$p.prefill.bin
  $R $B/inkling2_oracle --model $T --ids /build/tmp/i8/$p.ra.ids.bin \
     --ref /build/tmp/i8/$p.ra.ref.bin --out /build/tmp/i8/$p.decode.bin --single
  python3 src/models/inkling2/tests/oracle/compare_dumps.py \
     build/b1/tmp/i8/$p.ra.ref.bin build/b1/tmp/i8/$p.prefill.bin
  python3 src/models/inkling2/tests/oracle/compare_dumps.py \
     build/b1/tmp/i8/$p.ra.ref.bin build/b1/tmp/i8/$p.decode.bin
done
# (R-B: rerun the two oracle lines with --ref $p.rb.ref.bin and compare
#  against $p.rb.ref.bin.)
# 5. speed: prefill/decode by depth, batched decode (+ its check against
#    single decode), verification steps, DSpark
$R $B/inkling2_bench --model $T --text /build/source/docs/GFX1151-KNOWHOW.md \
   --ctxs 64,4096,16384,32000 --decode 64 --batch 2,4,8 --verify --spec 2,4,8 \
   --dspark $D
# 6. kernel resources of the release binary
build/b1/build.sh --run python3 tools/ci/check-kernel-resources.py /build/obj/gufo --report inkling2
```

UD-Q4_K_XL regression (the integer tier is unchanged by plan; `plan_test`
covers its classification): `inkling2_spec_test` and `inkling2_bench` on the
UD-Q4_K_XL file with its Q8_0 drafter, against `main`'s numbers, once the file
is available (not on this host; 16.4 GB from unsloth `8078d149`).
Server smoke (text, reasoning, DSpark on): `gufo serve llm --model $T
--dspark-model $D` with the `tests/functional` text suites the coordinator
selects for I8.

## Decision needed

- D7a-1 / D7a-2 / D7a-3: see I7A-DESIGN.md (drafter Q8_0-at-load fallback,
  full proposal head, BF16 WMMA prefill).
- `AttachDrafter` now refuses a drafter when the target is not
  `batch_capable()` (no batched verification). Before, a Q8_0-head file with
  generic layers was accepted and then never verified more than one row.
  UD-Q4_K_XL is batch capable, so it is unaffected.
