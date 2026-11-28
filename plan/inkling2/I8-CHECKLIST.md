# I8 combined GPU pass checklist (collected from the stage reports)

Each stage's NOTES file has the exact commands. This list makes sure nothing is lost.
The order puts the correctness base first.

## 0. Preflight

- Timing preflight per `docs/GFX1151-KNOWHOW.md`: drop caches and compact (or reboot), sysctl, disk free, empty caches.
- No CPU builds during GPU timing.
- Production Flash-Next is stopped only temporarily, with automatic restore.
- The files needed:
  - `~/projects/models/llm/inkling-2-mini-gufo/` (official GGUF, DSpark, mmproj);
  - `~/projects/models/llm/inkling-2-mini-unsloth/` (UD-Q8_K_XL, UD-Q4_K_XL, the DSpark Q8_0, mmproj-BF16);
  - `~/projects/models/eval/inkling2/ref/` (R-A/R-B dumps, including the 1.5k/9k long ones).

## 1. Numerics (anchor: R-A; R-B is an envelope only)

- `inkling2_bf16_test`: new BF16 kernels against the generic ones, byte for byte (I7a).
- `npz_to_dump.py` on the R-A/R-B dumps, then `inkling2_oracle` prefill and `--single` decode, then `compare_dumps.py`. Record KLD, top-1 and greedy match. Do this for our GGUF and for UD-Q4_K_XL (context only).
- The long-context dumps (1.5k, 9k) exercise the window, the relative-bias cutoff and τ.
- Engine tokenization against HF on the reference prompts.
- Note (I7a P3b): official-file decode bits differ from 1f084fc7 in the sink and conv-tap projections. That is not a regression; compare against R-A.

## 2. Cache (I4, I6a)

- `inkling2_cache_test` on our GGUF and on UD-Q4_K_XL, with `--dspark` (capture/restore bit identity, in-pass checkpoints, window and drafter state).
- `gufo serve --cache-disk` with the functional `cache` and `long-context` suites. Check the rewind, write-back, release, learned-publication and `live_agreed` log lines.
- Capture time, disk write and restore time at 8k, 32k and 100k, plus cold prefill speed. This decides 2,048 vs 4,096 checkpoint spacing.
- Idle write-back while another session prefills (captures wait on the shared engine stream).
- A rewind point beyond the old 27.5k cap (after I6a), and its refusal or disk fallback as designed.
- Demand mapping (I6a): memory numbers at 32k, 262k and 1M; copy-on-write after a borrow; restore by mapping.
- Pinned arena memory with 2 sessions.
- Images: a cached second turn with an image.

## 3. Tools and structured output (I3b)

- tools auto/required/named/none, parallel calls (with the `<|message_model|>NAME` header between them).
- `response_format` json_object and json_schema, with and without a thought.
- Streaming and buffered, on Chat, Responses and Messages.
- A thought followed directly by a call header without `<|end_message|>` (required and auto).
- A held header at EOS and at `max_tokens`.
- `event=structured_output_prepared` startup cost.
- `tests/functional/openai_sdk.py --suite tools` and `--suite structured`; `pi_agent.py` coding-agent replay.

## 4. Speculative decoding and speed (I7a, I7b)

- `inkling2_spec_test` with our BF16 drafter and with the unsloth Q8_0 drafter.
- `inkling2_bench --ctxs 64,4096,16384,32000 --decode 64 --batch 2,4,8 --verify --spec 2,4,8 --dspark …`.
- `check-kernel-resources.py /build/obj/gufo --report inkling2`, and decide the allowances on the release binary.
- Prefill profile: the small-row BF16 matrices (rel, 384 rows) under `G()` (I7a P3c).
- D7a-1/2/3 decisions from the measurements.

## 5. Regression of other models

- Flash-Next and 27B: the affected functional suites plus the standard speed benchmark, against main controls. Shared code changed in I2, I3b, I6a and I6b.

## 6. Production (user confirmation required)

- Memory coexistence with Flash-Next (113 GB), or switching between the two like 27B.
- Supervisor, runtime directory and backup under `~/projects/_backup`, recreated with a README.
