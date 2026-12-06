# FN-C brief: make Flash-Next at least as fast as upstream main, and speed up EXL3 prefill

The user approved this on 2026-11-30:
- "최소 원본보다는 빨라야되";
- "응 그렇게 하자" for the plan below, including items 8 and 9 as written here.

Read these first:
- `plan/serving/FN-MATCHED-BENCH-NOTES.md`
- the "2026-11-30 Flash-Next against upstream main" section of `docs/GFX1151-KNOWHOW.md`
- `AGENTS.md`

Baseline:
- branch `ai-tools/port-u4f`, HEAD 4105c4b1;
- upstream build b53be212 in `/home/m2on/projects/gufo-up-b53be212` (`build/fnb-up/`).

## Goal

Ours must be at least as fast as upstream b53be212 on every matched metric of FN-B, on the UD-Q4 GGUF with the same settings:
- single-ar;
- single-mtp, on mixed and on repetitive text;
- multi-ar at C1, C2 and C4;
- the served path;
- the cached second turn;
- load time.

On top of that, make our EXL3 c03 prefill faster (item 9).

Bits may change where a quality pass decides it (memory: speed over bit-exactness). The cache and rollback contracts must hold.

## Items, in order

1. **Attention.**
   - Measure register use and occupancy of the decode `AttentionKernel` (48 against 25 ms in the profile) and of the prefill `WmmaCausalAttentionKernel`, in both builds.
   - Remove the paged-KV and KVarN overhead on the path production uses; do not only add a contiguous path for pool-off. Production runs K4V4 with a 30 GB pool, so measure that configuration too.
2. **GDN prefill:** port upstream #895, fused GDN prefill.
3. **Routed expert prefill:** port #890, the routed pair/down kernels. Also check the dense F16 GEMM tile choice and #933's grouped rasters.
4. **Long prompts:** wide passes for a lone prompt (#1265 / #933).
5. **Decode.**
   - First #1048 / #1107, the shared-expert overlap.
   - Then #1433 + #1453, the MALL prefetch.
   - Then #894 and the #1459 pieces, one at a time: fused GDN decode, router and indexer, chained state writes, `mul_mat_vec_q8_ahead`, the next-projection warm.
   - Keep rollback, snapshot and checkpoint behaviour of the deferred GDN state.
6. **MTP draft length:** our fixed 7 against upstream's adaptive length. On repetitive text upstream accepts 15 per step and ours 13.22.
7. **Load time:** cold, 66 s against 21 s. Find where it goes and fix it.
8. **Immediate reuse of a pending capture.** The user's design:
   - a checkpoint queued for disk is already held in host memory, so the lookup must also find pending, staged captures, not only published disk entries;
   - take the prompt-end capture when generation starts (or when the answer ends), not only when the next request reassigns the slot, so it exists when an immediate retry arrives;
   - with no disk cache, keep a bounded host-memory holding area so that the same immediate reuse works. Use a small default of a few GB, like upstream's RAM cache; state the bound.

   The staged copy is freed after the disk write, as now. Then the FN-B multi-ar method must run on ours (C1/C2/C4).
9. **EXL3 prefill, the exllama way** (Kyojin's exllamav3 in `~/.local/share/gufo/kyojin-runtime-20261110/source/exllamav3/modules/quant/exl3.py` and `modules/moe_batch_recon.py`; read for reference only, never run it). For large row counts, do not decode per tile:
   - reconstruct the layer's EXL3 weight once to fp16 in a scratch buffer, with both Hadamard rotations folded into the weight, and run a plain fp16 WMMA GEMM. Kyojin's gfx1151 notes put the crossover near 1,024 rows; measure ours;
   - for hot MoE experts (many rows), use a batched reconstruct and a grouped GEMM; small experts stay on the fused kernel;
   - for long prompts, keep reconstructed weights across chunks within a byte budget (LRU, about 2 GB), which is bit-exact for the same chunk;
   - folding the rotations rounds the weights to fp16, so the quality pass decides. Use the HC/oracle KL checks on c03 against the current path.

   Target: c03 pp2048 from 1,296 toward UD-Q4's ~1,775.

## Workflow

- You may run parallel implementer subagents on items that touch disjoint files. Serialize the items that share files (the Flash-Next executor and attention).
- Each item goes: implement, then a separate Claude reviewer subagent, then fix, then re-review.
- During iteration, run CPU builds and unit tests only:
  - builds through `flock /home/m2on/projects/gufo/build/b1/.build.lock build/b1/build.sh ...`;
  - `checkfmt.sh` in check mode on your own files only.
- You may consult Fable (model "fable") on hard parts only.
- When all items are done, run one combined GPU pass. It may take more than one window of about 3 h each, with production restored between windows (the `llm stop` / `llm start` EXIT-trap pattern and the preflight).
  - correctness first: the Flash-Next unit, cache and spec tests, oracle/KL on UD-Q4 and c03, functional `cache` and `long-context`, and `pi_agent.py` 8/8;
  - then speed: the FN-B matrix A B A B against b53be212, plus c03 pp/tg/MTP and the served path on the production settings.
  - Diagnose failures, fix them with review, and rerun only the affected checks.
- Port 18741 is held by an unrelated `r11_proxy.py`. Use another port and leave that process alone.
- No production install. The coordinator asks the user.

## Rules

- Never run `~/projects/_ai.tools` code. `ai-tools/*` docker images are fine.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Do not touch:
  - `tools/exl3_quant/hc/`;
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`.
- Never leave production down. Do not commit.
- Notes go in `plan/serving/FN-C-NOTES.md`. Record every measurement in KNOWHOW.
- If an item cannot reach parity, say why with evidence; do not drop it silently.
- Send the coordinator (`main`) a short progress message after each item's review passes.

## Report (English, concise)

- Per item: the change, the review, and the files.
- The final FN-B table: upstream / before / after, per request.
- The c03 table: before / after, with quality.
- Open items.
