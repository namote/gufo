# Brief R11: joint SPSA over the direction (a small subspace) and the per-layer strengths

The user wants training to adjust the steering direction slightly, together with the strengths. R10 (running now on the GPU) learns only per-layer residual strengths, with the direction fixed to `recheck-avgx`: L40–L47 projected rows of a fit on all xhigh traces, averaged and sign-aligned to L45. Build the joint version so it can run right after R10's evaluation.

Read:
- `tools/qwen38_flash_next/abliteration/{spsa.py,prepare.py}`, `tools/steer/{training.py,ops.py,pipeline.py,README.md}`;
- `docs/SERVER.md` (runtime profile updates `POST/DELETE /v1/abliteration/profiles/{name}`, the 8-profile cap, abliteration request members);
- `build/b1/r10/newavg.py` (how the averaged direction is made) and the R10 fit job outputs under `build/b1/r10/steer10/jobs/dcb2e26e18b1f128cb6a740d35fdfa84/` (read only);
- the collection it used, `build/b1/r10/collect/rcx-e1142a4f3142` (collect.cpp layout: per-record `[layers][hidden]` FP32).

## Design (keep it small; the data is 46 traces)

1. **Subspace basis (offline, NumPy, in the pinned container):** from the per-trace paired differences D_i at L40–L47, the same rows the fit used, build the direction family:
   - the base direction `d0`, equal to recheck-avgx's L45 row;
   - k orthonormal vectors u_1..u_k (default k = 6) that span the main variation of the D_i orthogonal to d0 (PCA of the residuals after projecting out d0, pooled over L40–L47, each layer's rows sign-aligned as newavg.py does).

   Write a JSON basis file (d0, u_k, the explained variance per component, the source collection and layers) and a small tool or job that makes it.
2. **Parameterization:** d(α) = normalize(d0 + Σ α_k u_k), with ‖α‖ capped so the angle to d0 stays at most `--max-angle` (default 20°). The direction is used for the profile's L45 row, as recheck-avgx is (direction_layer 45, projected, one direction, residual strengths per layer).
3. **SPSA over both:**
   - θ = [strength blocks, α];
   - separate perturbation and step sizes for α (`--c-dir`, `--a-dir`, smaller than the strengths');
   - start from given strengths, e.g. R10's best, with α = 0;
   - the same objective, rows, guard and checkpoint ordering as now.
4. **Scoring each θ:**
   - a direction change is a different profile, so before scoring a θ, build its profile (pure Python, no NumPy: encode the FP32 rows as prepare.py's format does) and upload it through the runtime API under rotating names (e.g. `r11-p`, `r11-m`, `r11-e`; never more than the cap);
   - score with that profile name, then delete or replace it;
   - θ+ and θ− still go in one burst, with two names.
5. **Logging:** each step logs α, the angle to d0, and the strengths. The best θ is written as a ready profile file (best direction + strengths).
6. **steer integration:**
   - `train` accepts `basis` (path) and the direction options;
   - results add `alpha` and `angle` per step;
   - the `profile` op builds the best profile including the tuned direction;
   - add a README section and an example pipeline step;
   - the lab page shows α and the angle if it can without large changes (a line chart). Otherwise list it as a follow-up.

## Tests (CPU, fake gufo)

- Basis building on synthetic D_i: orthonormal, residual PCA correct, sign alignment.
- The angle cap holds.
- The encoded profile round-trips through `prepare.load_base`/`decode_rows`, and matches prepare.py's own encoding for the same vector.
- The SPSA loop with α uploads and deletes profiles in the right order and never exceeds the cap.
- α = 0 reproduces the fixed-direction scores exactly.
- The steer train job wiring.

## Do not

- Use the GPU, call any live gufo server (R10 is training on 18740 now), start/stop `llm` or `gufo-*` containers, push, or use `pgrep -f`/`pkill -f`.
- Modify `build/b1/` except new files under `build/b1/r11/`, nor `~/.local/share/gufo/`, `tools/exl3_quant/hc/` or `plan/exl3/HC-Q8-CALIBRATION.md`.
- Run CPU-heavy work for long. Timing is not measured during R10, but keep the container NumPy steps short.

## Commit and review

Single-line Conventional Commit messages ending with:
```
Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_016Kh8svoeuCWVkepKUHx2XF
```
Stage only your files. Run the steer and abliteration unit tests. Before finishing, have a second reviewer agent review the diff, fix, and re-review.

## Report

The basis built from the R10 collection (explained variance per component), the new options, the exact R11 command or pipeline step (starting from R10's best once it exists: `build/b1/r10/steer10/jobs/631b98c155de13d8f1ec90ee5ab4b61c/best.json`), the per-step cost (an upload is about 1 s, scoring as R10), tests, review findings, open items.
