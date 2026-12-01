# FN-B brief: Flash-Next, our build against upstream main, matched conditions

The user approved this on 2026-11-30 ("ㅇㅇ", after "다른 배포보다 조금씩 느린건 어쩔수 없어?").

Production now runs Flash-Next on `runtime-20261130a`:
- binary: our HEAD 4105c4b1 build;
- weights: EXL3 `flash-next-exl3-gufo-c03`;
- run a770d5dc6300.

Branch `ai-tools/port-u4f`, HEAD 4105c4b1. Upstream main is b53be212 (2026-11-29).

## Questions

1. With the same GGUF, the same settings and the same method, is our build slower than upstream main on any metric?
2. Our EXL3 c03 prefills about 1,502–1,523 tok/s at pp2048, against upstream's published UD-Q4 rate of 1,801. Is that gap from the weight format or from our code?

## Read first

- `.agents/skills/benchmark-model/SKILL.md`
- `tools/bench/model-bench.py`
- Upstream's `docs/internal/models/qwen3.8-flash-next/BENCHMARKS.md`, its method section, and `QUALITY.md#benchmark-method`, at `upstream/main`. Read them with `git show upstream/main:<path>`.
- `docs/GFX1151-KNOWHOW.md`: the preflight and timing rules, and the Flash-Next entries. Do not re-measure what it already records under matching conditions.
- `AGENTS.md`, and `docs/TESTING.md` for the timing rules: per request, 5 % and 10 ms, never averaged.

## Setup (CPU, before any window)

- Build upstream main b53be212 in its own worktree and build directory.
  - Use the same pinned toolchain and build type as `build/b1`: RelWithDebInfo, the ROCm 10.1 closure.
  - Do not touch `build/b1` or our tree.
  - Builds go through `flock /home/m2on/projects/gufo/build/b1/.build.lock`.
  - Nothing may be built during a window.
- Ours is the `runtime-20261130a` binary (gufo sha256 d9ed631e…), or `build/b1` at 4105c4b1.
- Weights:
  - `~/projects/models/llm/qwen-3.8-flash-next-ud-q4-k-xl-gguf`, with the same MTP / Q8_0 drafter upstream's table uses;
  - EXL3 `flash-next-exl3-gufo-c03`, ours only.
- Settings, identical on both binaries: upstream's benchmark command lines.
  - That is greedy, thinking off, upstream's context and drafting settings.
  - If an option exists only in our build, state its value. For example, our KV-cache type default: use FP16 KV on both, unless upstream has the same option.

## GPU window (about 3 h at most)

Use the usual pattern:
- wait for production to be ready and idle for 300 s;
- stop production with `llm stop`;
- an EXIT trap runs `llm start` and waits for ready;
- the scripted preflight;
- wait on PIDs or rc files.

Measure, alternating upstream and ours in A B A B order per metric. Use the UD-Q4 GGUF on both builds:
- single-user AR: pp2048 and tg128 at depths 0, 32,768 and 131,072;
- single-user MTP: pp and tg on mixed and on repetitive text, at depths 0 and 32,768;
- multi-user AR: 1, 2 and 4 users;
- one served-path check through `gufo serve`: C1 greedy on the standard short prompts, plus the 116,803-token prompt (prefill and decode).

Then, ours only: EXL3 c03 against UD-Q4 for pp2048, tg128 and MTP at depth 0. Take one profile of the pp2048 prefill for each, with `tools/prof/prof.py`, to show where the time goes.

## If ours is slower

Count it as slower when it loses by more than 5 % and 10 ms on a per-request metric, and the loss repeats in both alternations. Then:
- find the cause: a profile diff, and the commits or settings responsible;
- write it up with a proposed fix;
- you may implement a fix only if it is small and clearly safe. That means implement, then a separate Claude reviewer review, then fix and re-review.
- Rerun only the affected metric in a later window, with production restored in between.

No production change.

## Rules

- Never run `~/projects/_ai.tools` code. `ai-tools/*` docker images are fine.
- Do not use Codex. Do not use `pgrep -f` or `pkill -f`.
- Do not touch:
  - `tools/exl3_quant/hc/`;
  - `plan/exl3/HC-Q8-CALIBRATION.md`;
  - the untracked `plan/research/*.md`.
- Never leave production down. Do not commit.
- Notes go in `plan/serving/FN-MATCHED-BENCH-NOTES.md`. Record every number in KNOWHOW under "2026-11-30 Flash-Next against upstream main".
- Evidence goes in `build/b1/pass-20261130fnb/`.

## Report (English, concise)

- The setup: builds, settings, preflight.
- One table per section: upstream / ours / gain, per request.
- The EXL3 against UD-Q4 result and the profile summary.
- Each loss and its cause, plus any fix.
- The production state.
