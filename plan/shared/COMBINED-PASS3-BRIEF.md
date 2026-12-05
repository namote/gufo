# Brief: combined GPU pass 3 (LoRA everywhere, 2026-12-06)

Candidate: `ai-tools/port-u4f` HEAD (75080d574 or later), built in
`build/merge` (built at 75080d574; rebuild test targets you need). Base for
"unchanged" checks: the pass-2 candidate state. Use pass-2's scripts in
`build/combined2-20261205/scripts/` (gpurun.sh GPU lock, greedy/probe/leak/
mix/lora_kl tools, s1b.sh, s3.sh, timing.sh); copy them to
`build/combined3-20261206/scripts/` and keep raw outputs there. Pass-2 base
binary: `build/combined2-20261205/bins/gufo-base` (76b660713). Build a
pass-2-candidate binary from `78570b39f` into `build/combined3-20261206/p2`
for the unchanged comparisons. Production is stopped; restart it with
`llm start` at the very end and confirm `llm status` says ready.

New since pass 2 (merged): LoRA hooks on every projection for qwen4exp
(GGUF + EXL3, routed experts incl. EXL3, MTP block and eh_proj, DFlash head),
Qwen 27B (head, attention, DeltaNet, FFN, MTP head, DFlash head; GGUF +
EXL3 with rotation folded into A), inkling2 (head, attention, experts,
DSpark head delta); route fallbacks for adapted sessions and batch splitting
of adapted vs unadapted sessions; abliteration host code moved to
src/core/adapt; inkling2 generic expert prefill `side()` fix (output change
on that route); cache streaming learned-first ordering; reasoning-budget end
rule; flaky-test fixes.

## Checks
1. Unchanged without adapters: c03 production flags and Flash-Next GGUF
   10-prompt greedy at 300 tokens identical to pass 2 (`s1b.sh`); Qwen4
   logits/NLL/MTP==AR identical to pass 2; 27B DFlash2 greedy identical;
   abliteration on/off on c03 and 27B identical to pass 2 (the host code
   moved). Any difference: bisect between 78570b39f and HEAD.
2. GPU tests: `qwen4exp.lora_ops`, `qwen4exp_lora_model_test` (GGUF Qwen4 and
   EXL3 c03; with `--draft mtp` and `--draft dflash`), `exl3_moe_kernel_test`
   (RoutedLora), `qwen27b_lora_model_test` (GGUF; EXL3 with `--reference` of
   an unrotated GGUF if one can be made quickly, else record), with
   `--mtp`), `inkling2_lora_model_test` (inkling-2-mini GGUF, `--scratch` on
   a disk with room, `--dspark`), plus the full `ctest -L gpu` set and
   `inference_backend_gpu_test`.
3. inkling2 generic expert route (output changed by the side() fix): check
   which Inkling 2 Mini pack takes it (`/home/m2on/projects/models/llm/
   inkling-2-mini-*`); quality on that pack vs its reference (KNOWHOW inkling2
   entries name the reference tools), greedy sanity, and that the fast-route
   packs are unchanged.
4. Real-adapter serving: Qwen4 + multilingual LoRA leakage and mixed
   sessions rerun (should equal pass 2); the same adapter on Flash-Next c03
   is not applicable (different model) — skip. Synthetic PEFT adapters on
   27B and inkling2 through `gufo serve --lora` with the `lora` request
   field: mixed sessions equal alone, cache identity separation (an adapted
   request never restores an unadapted checkpoint and vice versa).
5. c03 functional suites (`s3.sh suites`) and `publication_wait.py` pass.
6. Timing (create build/TIMING_WINDOW with a trap; host_preflight; nothing
   else running): c03 MTP, Qwen4 AR/MTP, 27B DFlash2 (`bench` config from
   KNOWHOW 27B entries), inkling2 decode if a bench config exists —
   candidate vs pass-2 binary, 2 rounds alternated: unadapted must not lose
   (host-side scope bookkeeping and batch split are the risks). Then
   adapter costs: Qwen4 AR/MTP with the real head LoRA and with a synthetic
   all-projection rank-16 adapter; 27B with a synthetic head+attention
   adapter; decode and prefill.
7. KNOWHOW entry "Combined pass 3" with every result; commit. Fix real bugs
   with tests (second Claude-subagent review); stale tests fixed only when
   the product is shown correct. Restart production at the end.

## Rules
Never `pgrep -f`/`pkill -f` (and never kill by a pattern that can match your
own shell). Never modify `~/.local/share/gufo`. One GPU process at a time.
Single-line Conventional Commits ending with the attribution lines; never
push. Hand back: table of checks with numbers, timing table, bugs fixed,
open items.
