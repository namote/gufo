# I8 long-context divergence: notes

Brief: `plan/inkling2/I8-LONGCTX-BRIEF.md`. Scripts used for the numbers
below are light numpy over the existing dumps (top-64 records), no GPU.

## 1. Per-position profile (existing outputs)

KL is compare_dumps.py's (R-A top-64 + tail). `t` = our lossless GGUF,
`q4` = UD-Q4_K_XL.

long1k5, t-pf vs R-A, per 64 rows (mean KL / top-1):
0-64 0.097/91, 64-128 0.019/94, ... 384-512 0.28-0.32/77, 704-896
0.36-0.47/82, 896-1024 0.07-0.10/88, 1024-1476 0.02-0.07/88-97.
The first large rows are 21 (0.14), 38 (1.76), 48 (2.41): inside the
first 55 positions, the same range the short prompts cover.

long9k, t-pf vs R-A, per 512: 0.037 0.134 0.209 0.316 0.084 0.096 0.064
0.085 0.055 0.076 0.114 0.100 0.088 0.086 0.112 0.083 0.117 0.099.
Content-driven bumps at 0.5-2k, then flat; no rise with length.

Boundaries: no step at 1,024 / 4,096 / 8,192, nor after the R-A cache
chunks (768k: first 64 rows 0.101 vs rest 0.109). The 1,024-1,088 bucket
(0.67) is one row (1057, KL 14.9) where R-A, not us, gives junk
(` `, `를`, `Ь`) and every engine variant says `->` at 1.0.

## 2. The engine disagrees with itself as much

Engine-vs-engine (both dumps' logits at R-A's ids):

| pair | mean KL | top-1 |
| --- | --- | --- |
| t-long1k5-pf vs t-long1k5-sg | 0.059 | 92.8 % |
| t-long9k-pf vs t-long9k-sg | 0.053 | 91.4 % |
| t-long1k5-pf vs q4-long1k5-pf | 0.147 | 87.6 % |
| t-capital-pf vs q4-capital-pf | 0.0017 | 100 % |

Per-row KL(R-A, t-pf) and KL(t-pf, t-sg) correlate (log-log r = 0.73 on
long9k): the same rows are sensitive whatever the perturbation. The ratio
is about 2 throughout (R-A noise is larger than prefill-vs-decode noise).

## 3. No quality gap against the real text

Mean probability of the actual next token, long9k per 1,024 rows (R-A /
t-pf / t-sg / q4-pf): 0.250/0.257/0.255/0.251, 0.337/0.346/0.341/0.338,
0.323/0.320/0.321/0.312, 0.293/0.292/0.286/0.294, 0.242/0.241/0.232/0.241,
0.320/0.313/0.317/0.312, 0.370/0.365/0.369/0.366, 0.319/0.319/0.317/0.318,
0.293/0.285/0.287/0.289. Same for long1k5. Rows where one side gives the
actual token > 0.9 and the other < 0.1: long9k R-A-only 6, ours-only 14;
long1k5 3 vs 1. A wrong window, bias, ring, tau or chunk path would make
our predictions of copies and links worse than R-A's; they are not.

Both long prompts are a user turn ("Summarize the following ..."). The
model predicts user-turn text badly (top-1 vs actual ~42 %, 20 % of actual
tokens outside the top 64; junk like ` `, `本`, `Ь` at high
probability). That regime is highly sensitive to rounding; the short
prompts are mostly model-turn (thinking) text, which is not.

## 4. R-A's own noise is what the short prompts measure

`~/projects/models/eval/inkling2/ref/{bf16,f32}/capital.ra.npz` (full
logits):

| pair (capital, 43 rows) | mean KL |
| --- | --- |
| R-A bf16 vs R-A float32 | 4.2e-3 (same per-row pattern as ours vs R-A: rows 5, 7, 12) |
| t-pf vs R-A float32 | 2.1e-6 (max 7.5e-5) |
| t-sg vs R-A float32 | 2.1e-6 |
| q4-pf vs R-A float32 | 1.7e-3 |
| t-pf vs R-A bf16 | 4.4e-3 |

So the 0.003-0.005 "short-prompt agreement" is the bf16 reference's own
rounding (transformers eager attention: q.k, bias and probabilities in
bf16), and our engine equals the float32 reference to 2e-6 on short input.
The long dumps' R-A is the same bf16 path.

Upstream's long-context validation (`docs/internal/models/inkling-2-mini/
QUALITY.md` on upstream/main) is 9,300 WikiText tokens (raw text, no chat
framing) against llama.cpp CPU: mean KL 1.6e-3, flat per range.

## 5. Code read side by side (no difference found)

Official transformers code vs engine (`hip/fast.hip` ia:: decode, prefill,
`k_kv_conv_write`, `k_qr_prep`; `engine.cpp` DLayer/prefill;
`tools/inkling2/convert.py`):
- no RoPE; position only via relative bias (proj [16,1024] -> GGUF [1024][16],
  bt[d*16+r]), d in [0,1024) both sides, zero outside;
- sliding mask: transformers keeps kv > q - 1024 (1,024 keys incl. self) =
  engine `d < WIN`;
- tau = 1 + 0.1 log(max((pos+1)/8192, 1)) on q and rel states of global
  layers only, after the clip (both);
- q: scale then L2 clip to 22.63, k: clip only, v: unweighted RMS norm (both);
- static conv: torch conv1d (tap 3 = current) = converter's oldest-first
  [C][4]; dynamic conv: static_weight[lag] flipped, dynamic taps [h][lag]
  applied to x[t-lag] (engine `d[lag] * xin[3-lag]`); scales 1/sqrt(5) and
  1/sqrt(9);
- sink: one zero-value logit per head from the query input (both);
- R-A chunked prefill: relative_distance from cache offsets; no effect at
  its 768-row chunk boundaries in the data.

## 6. Conclusion so far

No engine long-context bug. The long-dump KL is R-A's bf16 rounding
amplified by a rounding-sensitive regime (user-turn text), the same
amplification that makes our own prefill and decode paths differ by KL
0.05 there. Pending: a float32 R-A on a long prefix to confirm (CPU,
after the I8 GPU pass).

## 7. Independent review of sections 1-4 (Claude reviewer subagent)

Confirmed with its own scripts: the dump semantics (`at` = engine logits at
R-A's top-64 of the same row; row r = prediction after token r), claims 1-4
(capital t vs f32 2.6e-6; long pf-vs-sg 0.053-0.060 vs short 1e-7; actual-
token probability within +-0.01 per 1,024 rows; no step at 768/1024/4096/
8192 multiples). Its additions:
- pf vs sg is ~1e-7 for the first rows, then diverges abruptly at one row
  (long9k 69, long1k5 23) and stays apart: a discrete flip (expert routing
  top-8/128 in a 3-pass loop is the natural candidate) carried by the
  cache, not smooth rounding.
- On rows where the actual token is in both top-64 sets, engine log-loss is
  +0.02..+0.04 nats worse than R-A (t-pf long9k +0.024 [-0.001, +0.048];
  t-sg +0.043 [+0.020, +0.064]); weakly significant.
- Its caveat: the three engine runs share K/V fp16, bias, window, routing,
  so their agreement validates none of those; claim 1 is short-prompt only.
  Decisive test: float32 R-A on a long prefix.

## 8. Decisive test: float32 R-A on long1k5 rows 0-1023 (coordinator, 2026-11-29 12:10)

`reference.py --dtype float32 --save-logits full`, unchunked, 358 s CPU, peak RSS 8.1 GB.
KL(X || f32) over X's own top-64 + tail, f32 full logits:

| X | mean KL | p99 | top-1 vs f32 | per 256 rows |
| --- | --- | --- | --- | --- |
| R-A bf16 | 0.192 | 3.35 | 86.1 % | 0.069 0.221 0.227 0.248 |
| t-pf | 0.147 | 2.45 | 90.4 % | 0.057 0.216 0.133 0.180 |
| t-sg | 0.122 | 2.65 | 89.6 % | 0.035 0.172 0.144 0.136 |
| q4-pf | 0.188 | 3.23 | 87.2 % | 0.048 0.283 0.263 0.157 |
| t-sg k6v6 | 0.155 | 2.94 | 89.6 % | |
| t-sg k4v2 | 0.276 | 4.69 | 84.7 % | |

First row where KL(engine || f32) exceeds 1e-4: t-pf 34, t-sg 43. Before that, the top-8
log-prob differences are 4e-4 to 5e-3, the short-prompt level. q4 is 1e-2 from row 0 (its
weights differ).

Conclusion: no engine long-context bug.
- The engine tracks float32 at short-prompt precision for the first 34-43 rows. A wrong
  window, bias, conv, sink or tau would show from the first rows.
- Then it diverges by a discrete flip, as its own prefill and decode paths do from each
  other at row 23 (most likely a top-8 routing flip in the 3-visit loop), and stays apart.
- The engine is closer to float32 than the bf16 R-A is (0.12-0.15 vs 0.19).

On this rounding-sensitive user-turn prose, the floor is set by the model itself: any two
correct implementations differ by KL ~0.1. To compare implementations at long range, use
raw text or model-turn text, as upstream's WikiText check does (KL 1.6e-3).
