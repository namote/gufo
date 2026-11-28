#!/usr/bin/env python3
"""Compare two Inkling 2 reference/engine logit dumps (.npz from reference.py).

Metrics, over the positions whose input tokens are identical in both dumps
(prompt plus the common prefix of the generated tokens):

* KLD(ref || test) per position, from full logits (mean, max, p99);
* top-1 agreement: fraction of positions with the same argmax;
* greedy-match length: leading positions with the same argmax, and the
  length of the common prefix of the two greedy continuations;
* top-k overlap of the k highest logits (works with top-k-only dumps).

``ref`` and ``test`` may be two files or two directories; directories are
matched by the prompt name before the first dot (``capital.ra.npz`` and
``capital.rb.npz`` compare).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load(p: Path) -> dict:
    z = np.load(p, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"])) if "meta" in d else {}
    return d


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def compare(ref: dict, test: dict, k: int = 10) -> dict:
    ids_r, ids_t = ref["input_ids"], test["input_ids"]
    if not np.array_equal(ids_r, ids_t):
        raise ValueError("the two dumps were made from different prompts")
    gr, gt = list(ref["generated"]), list(test["generated"])
    common_gen = 0
    while common_gen < min(len(gr), len(gt)) and gr[common_gen] == gt[common_gen]:
        common_gen += 1
    # rows: one per input position; inputs are prompt + generated[:-1]
    n_rows = min(len(ref["topk_ids"]), len(test["topk_ids"]), len(ids_r) + common_gen)
    out = {"n_prompt": int(len(ids_r)), "positions": int(n_rows),
           "generated_ref": len(gr), "generated_test": len(gt), "greedy_gen_common_prefix": common_gen}
    top1_r = ref["topk_ids"][:n_rows, 0]
    top1_t = test["topk_ids"][:n_rows, 0]
    if "logits" in ref and "logits" in test:
        lr, lt = ref["logits"][:n_rows], test["logits"][:n_rows]
        top1_r, top1_t = lr.argmax(-1), lt.argmax(-1)
        pr = log_softmax(lr)
        pt = log_softmax(lt)
        kld = (np.exp(pr) * (pr - pt)).sum(-1)
        out.update(kld_mean=float(kld.mean()), kld_max=float(kld.max()),
                   kld_p99=float(np.quantile(kld, 0.99)), kld_per_position=[float(x) for x in kld],
                   max_abs_logit_diff=float(np.abs(lr - lt).max()))
    agree = top1_r == top1_t
    lead = int(np.argmin(agree)) if not agree.all() else int(len(agree))
    out.update(top1_agreement=float(agree.mean()), greedy_match_length=lead)
    kk = min(k, ref["topk_ids"].shape[1], test["topk_ids"].shape[1])
    ov = [len(set(ref["topk_ids"][i, :kk]) & set(test["topk_ids"][i, :kk])) / kk for i in range(n_rows)]
    out["topk_overlap"] = float(np.mean(ov))
    out["topk_overlap_k"] = kk
    out["ref_meta"] = {x: ref["meta"].get(x) for x in ("mode", "dtype", "hf_exact", "ids_sha256")}
    out["test_meta"] = {x: test["meta"].get(x) for x in ("mode", "dtype", "hf_exact", "ids_sha256")}
    return out


def pairs(a: Path, b: Path):
    if a.is_file() and b.is_file():
        yield a.name.split(".")[0], a, b
        return
    bt = {p.name.split(".")[0]: p for p in sorted(b.glob("*.npz"))}
    for p in sorted(a.glob("*.npz")):
        n = p.name.split(".")[0]
        if n in bt:
            yield n, p, bt[n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", type=Path)
    ap.add_argument("test", type=Path)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--json", type=Path, help="write the full results here")
    ap.add_argument("--glob-ref", default=None, help="restrict directory ref files (e.g. '*.ra.npz')")
    ap.add_argument("--glob-test", default=None)
    args = ap.parse_args()
    results = {}
    a, b = args.ref, args.test
    items = []
    if a.is_dir():
        def index(d, pat):
            m = {}
            for p in sorted(d.glob(pat or "*.npz")):
                n = p.name.split(".")[0]
                if n in m:
                    raise SystemExit(f"{d}: several dumps for prompt {n!r}; use --glob-ref/--glob-test")
                m[n] = p
            return m
        ra, tb = index(a, args.glob_ref), index(b, args.glob_test)
        for n in sorted(set(ra) ^ set(tb)):
            print(f"WARNING: {n} only in {'ref' if n in ra else 'test'}", file=sys.stderr)
        items = [(n, ra[n], tb[n]) for n in ra if n in tb]
    else:
        items = list(pairs(a, b))
    if not items:
        print("no matching dumps", file=sys.stderr)
        return 1
    for name, p, q in items:
        r = compare(load(p), load(q), args.topk)
        results[name] = r
        kl = f"KLD mean {r['kld_mean']:.3e} max {r['kld_max']:.3e}" if "kld_mean" in r else "KLD n/a (top-k dumps)"
        print(f"{name}: {r['positions']} positions, {kl}, top-1 {r['top1_agreement']:.3f}, "
              f"greedy match {r['greedy_match_length']}/{r['positions']}, "
              f"generated common prefix {r['greedy_gen_common_prefix']}/{min(r['generated_ref'], r['generated_test'])}, "
              f"top{r['topk_overlap_k']} overlap {r['topk_overlap']:.3f}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
