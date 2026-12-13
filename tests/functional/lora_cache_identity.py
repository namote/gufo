#!/usr/bin/env python3
"""Adapted and plain sessions keep separate cache histories (C27).

Runs the same `gufo serve` command twice, each with an empty disk cache, and
sends the same greedy requests over a long shared document: adapted
(`lora`) and plain requests with shared prefixes, cached and uncached, exact
repeats, and concurrent adapted/plain pairs.

  separate:    every plain request first, then every adapted one.
  interleaved: round by round, alternating which identity goes first.

The cache identity salts every checkpoint key with the adapter selection
(gufo-session-adapt-v1), so each identity sees the same history in both
runs: the same restores, the same learned divergence points and so the same
prefill passes. A request's plan is its restored boundary plus the end of
every prefill pass (`[progress] phase=prefill` lines, --log-progress). Checks:
  - serial requests: the same plan in both runs; a difference means one
    identity's history reached the other;
  - any request with the same plan in both runs: the same text;
  - exact repeats: the text of the request they repeat.
Requests with different plans may differ in text (Qwen3.8-27B KVarN: rows
of a pass of at most 64 rows attend to the quantized prefix, rows of a long
pass to FP16 in-pass rows), so they are not compared by text: a plain cached
request that stops at a divergence point learned from earlier plain requests
and an uncached one do not run the same passes. Each round reports that pair
as information (the pass-3 "plain after adapted" one-word difference).

Each run writes about 1 GB of checkpoints per request (Qwen3.8-27B), up to
the 64 GB disk budget given unless --cache-disk-bytes is passed.

usage: lora_cache_identity.py --output DIR --lora NAME [--rounds N]
           -- gufo serve llm ... --lora NAME=PATH ...
The test owns --host, --port and --cache-disk; --log-progress is added.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

QUESTIONS = [
    "Summarize the text above in two sentences.",
    "Summarize the text above in three bullet points.",
    "Name the two most important design choices in the text above.",
    "What does the text above say about checkpoints?",
    "List three risks the text above mentions.",
    "Explain the text above to a new engineer in one paragraph.",
    "Which limits does the text above give? Answer briefly.",
    "Write one question a reviewer might ask about the text above.",
    "What does the text above say about disk storage?",
    "Give a title for the text above and justify it in one sentence.",
]


# Tokens after a request's user turn (the assistant header and empty think
# block, 7 on Qwen3.8-27B) plus one: a restore this close to the prompt end
# reached the request's own question. A model with a longer assistant tail
# weakens this check; the plan comparison still catches a leak.
TEMPLATE_TAIL = 8


def option(command, name):
    for i, arg in enumerate(command):
        if arg == name and i + 1 < len(command):
            return command[i + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return None


def schedule(rounds, pairs):
    """(label, question, adapted, cache, group) in interleaved order. A group
    holds one request, or a concurrent adapted/plain pair."""
    out = []
    for r in range(rounds):
        q = QUESTIONS[r % len(QUESTIONS)] + ("" if r < len(QUESTIONS) else f" (round {r})")
        order = [True, False] if r % 2 == 0 else [False, True]
        for adapted in order:
            name = "lora" if adapted else "plain"
            out.append((f"r{r}-{name}", q, adapted, True, [f"r{r}-{name}"]))
        out.append((f"r{r}-plain-uncached", q, False, False, [f"r{r}-plain-uncached"]))
        if r:
            prev = out[[x[0] for x in out].index(f"r{r - 1}-lora")][1]
            for adapted in order:
                name = "lora" if adapted else "plain"
                out.append((f"r{r}-{name}-repeat", prev, adapted, True, [f"r{r}-{name}-repeat"]))
    for p in range(pairs):
        q = f"In one sentence, what is section {p + 1} of the text above about?"
        group = [f"pair{p}-lora", f"pair{p}-plain"]
        out += [(group[0], q, True, True, group), (group[1], q, False, True, group)]
    return out


class Server:
    def __init__(self, command, workdir, name, startup):
        self.dir = workdir / name
        self.dir.mkdir()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.disk = self.dir / "cache-disk"
        argv = command + ["--host", "127.0.0.1", "--port", str(self.port),
                          "--cache-disk", str(self.disk)]
        if "--log-progress" not in argv:
            argv.append("--log-progress")
        if option(argv, "--cache-disk-bytes") is None:
            # Room for every checkpoint of the run: byte-budget eviction
            # follows global recency, which differs between the two orders.
            # The prompt-end cap (two per session, any identity) is recency
            # based too; with --sessions 4 a repeat's prompt end survives in
            # both orders, and plan differences after a cap eviction are
            # reported as inconclusive.
            argv += ["--cache-disk-bytes", "64000000000"]
        self.argv, self.startup = argv, startup
        self.log_path = self.dir / "server.log"

    def __enter__(self):
        self.log = self.log_path.open("w")
        self.process = subprocess.Popen(self.argv, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + self.startup
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"server exited {self.process.returncode}; see {self.log_path}")
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1)
            try:
                c.request("GET", "/health")
                if c.getresponse().status == 200:
                    return self
            except (OSError, http.client.HTTPException):
                pass
            finally:
                c.close()
            time.sleep(0.5)
        raise TimeoutError(f"server startup timed out; see {self.log_path}")

    def __exit__(self, *exc):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()
        shutil.rmtree(self.disk, ignore_errors=True)


def body(model, doc, question, lora, adapted, cache, max_tokens):
    req = dict(model=model, messages=[{"role": "user", "content": doc + "\n\n" + question}],
               temperature=0, seed=1, stream=False, cache_prompt=cache,
               max_tokens=max_tokens, reasoning_effort="none")
    # Omission would select --default-lora on both sides of the comparison.
    req["lora"] = lora if adapted else []
    return json.dumps(req).encode()


def call(port, data):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=data,
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=3600) as resp:
        d = json.loads(resp.read())
    u = d.get("usage", {})
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", u.get("cached_tokens")) or 0
    return {"text": d["choices"][0]["message"].get("content"), "prompt": u.get("prompt_tokens"),
            "cached": cached}


RECEIVED = re.compile(r"\[http\] request=r(\d+) event=received method=POST "
                      r"path=/v1/chat/completions body_bytes=(\d+)")
COMPLETED = re.compile(r"\[http\] request=r(\d+) event=completed .*?prompt_tokens=(\d+) .*?cached_tokens=(\d+)")
PROGRESS = re.compile(r"\[progress\] request=(\d+) phase=prefill tokens=(\d+)/(\d+)")


def plans(log_path, sent):
    """{label: plan}: the restored boundary and every prefill pass end, from
    the server log. `sent` is [(label, body_bytes)] in send order."""
    lines = log_path.read_text(errors="replace").splitlines()
    pending = list(sent)
    http_label, in_flight, progress, info = {}, set(), {}, {}
    bracket = {}  # http id -> scheduler ids seen while it was alone in flight
    for line in lines:
        if m := RECEIVED.search(line):
            n, size = int(m[1]), int(m[2])
            i = next((i for i, (_, b) in enumerate(pending) if b == size), None)
            if i is None:
                continue
            http_label[n] = pending.pop(i)[0]
            in_flight.add(n)
            bracket[n] = set()
        elif m := COMPLETED.search(line):
            n = int(m[1])
            if n in http_label:
                info[n] = (int(m[2]), int(m[3]))
                in_flight.discard(n)
        elif m := PROGRESS.search(line):
            k = int(m[1])
            progress.setdefault(k, []).append((int(m[2]), int(m[3])))
            if len(in_flight) == 1:
                bracket[next(iter(in_flight))].add(k)
    # Scheduler ids follow http ids at a fixed offset once the server serves
    # only these requests; learn it from requests that ran alone.
    offsets = {n - next(iter(ks)) for n, ks in bracket.items() if len(ks) == 1}
    offset = offsets.pop() if len(offsets) == 1 else None
    out = {}
    for n, label in http_label.items():
        if n not in info:
            out[label] = None
            continue
        prompt, cached = info[n]
        ks = bracket[n] if len(bracket[n]) == 1 else ({n - offset} if offset is not None else set())
        steps = progress.get(next(iter(ks)), []) if len(ks) == 1 else None
        if steps is None or any(total != prompt - cached for _, total in steps):
            out[label] = None  # not attributable
            continue
        out[label] = sorted({cached} - {0} | {cached + x for x, _ in steps})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--lora", required=True, help="adapter name of the server's --lora NAME=PATH")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--pairs", type=int, default=2, help="concurrent adapted/plain pairs")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--settle", type=float, default=3.0,
                    help="seconds after each serial request, so its checkpoints publish")
    ap.add_argument("--doc", type=Path, default=Path(__file__).resolve().parents[2] / "docs" / "KV-CACHE.md")
    ap.add_argument("--doc-chars", type=int, default=6000)
    ap.add_argument("--startup", type=float, default=600)
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        ap.error("pass the gufo serve command after --")
    for flag in ("--host", "--port", "--cache-disk"):
        if option(command, flag) is not None:
            ap.error(f"the test owns {flag}")
    if a.rounds < 2:
        ap.error("--rounds must be at least 2")
    a.output.mkdir(parents=True, exist_ok=False)
    model = option(command, "--served-model-name") or "m"
    doc = a.doc.read_text()[:a.doc_chars]
    plan = schedule(a.rounds, a.pairs)
    data = {label: body(model, doc, q, a.lora, adapted, cache, a.max_tokens)
            for label, q, adapted, cache, _ in plan}
    adapted_of = {label: adapted for label, _, adapted, _, _ in plan}
    # Groups in interleaved order; the separate run sends every plain request
    # first (a pair's members alone), keeping each identity's own order.
    groups = []
    for _, _, _, _, group in plan:
        if group not in groups:
            groups.append(group)
    runs = {
        "interleaved": groups,
        "separate": [[x] for g in groups for x in g if not adapted_of[x]] +
                    [[x] for g in groups for x in g if adapted_of[x]],
    }
    report = {"command": command, "lora": a.lora, "rounds": a.rounds, "pairs": a.pairs, "runs": {}}
    for name in ("separate", "interleaved"):
        results, sent = {}, []
        with Server(command, a.output, name, a.startup) as server:
            for group in runs[name]:
                sent += [(x, len(data[x])) for x in group]
                with ThreadPoolExecutor(len(group)) as ex:
                    for x, r in zip(group, ex.map(lambda x: call(server.port, data[x]), group)):
                        results[x] = r
                time.sleep(a.settle)
                print(name, ", ".join(f"{x} cached {results[x]['cached']}" for x in group), flush=True)
        for label, p in plans(server.log_path, sent).items():
            results[label]["plan"] = p
        report.setdefault("prompt_end_cap_evictions", {})[name] = \
            server.log_path.read_text(errors="replace").count("reason=prompt_end_cap")
        report["runs"][name] = results
        (a.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))

    sep, mix = report["runs"]["separate"], report["runs"]["interleaved"]
    failures, notes = [], []
    evicted = any(report["prompt_end_cap_evictions"].values())
    for label, _, adapted, cache, group in plan:
        s, m = sep[label], mix[label]
        # Pair members are attributed by scheduler-id offset: best effort.
        concurrent = len(group) > 1
        # A new question restores at most a shared prefix, never its own
        # question: that would be another identity's checkpoint of it (round
        # r asks both identities the same one), at its user turn's end or
        # its prompt end. Different questions diverge inside the user text.
        # The shared document ends 17-24 tokens before the prompt end
        # (Qwen3.8-27B), so a margin of a whole question would reject it.
        for run, res in (("separate", s), ("interleaved", m)):
            if cache and not label.endswith("-repeat") and res["prompt"] is not None and \
                    res["cached"] + TEMPLATE_TAIL >= res["prompt"]:
                failures.append(f"{label} ({run}): new prompt restored {res['cached']} of {res['prompt']}")
        if s.get("plan") is None or m.get("plan") is None:
            (notes if concurrent else failures).append(f"{label}: plan not attributable")
            continue
        if s["plan"] != m["plan"]:
            (notes if concurrent or (evicted and label.endswith("-repeat")) else failures).append(
                f"{label}: plan separate {s['plan']} interleaved {m['plan']}")
        elif s["text"] != m["text"]:
            failures.append(f"{label}: same plan {m['plan']}, text differs")
        if label.endswith("-repeat"):
            r = int(label[1:label.index("-")])
            original = f"r{r - 1}-{'lora' if adapted else 'plain'}"
            for run, res in (("separate", sep), ("interleaved", mix)):
                if res[label]["text"] != res[original]["text"]:
                    # Only a repeat that restored its whole prompt runs the
                    # original's passes; after a prompt-end eviction it
                    # prefills the tail again.
                    whole = res[label].get("plan") == [res[label]["prompt"]]
                    (failures if whole or not evicted else notes).append(
                        f"{label} ({run}): repeat differs from {original}")
    info = []
    for r in range(a.rounds):
        p, u, l = mix[f"r{r}-plain"], mix[f"r{r}-plain-uncached"], mix[f"r{r}-lora"]
        info.append(f"round {r}: plain cached plan {p.get('plan')} vs uncached {u.get('plan')}: "
                    f"text {'equal' if p['text'] == u['text'] else 'differs'}; "
                    f"adapter changes text: {l['text'] != p['text']}")
    report.update(failures=failures, notes=notes, info=info, status="failed" if failures else "passed")
    (a.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    for line in info + [f"note: {x}" for x in notes] + [f"FAIL: {x}" for x in failures]:
        print(line)
    print("LORA CACHE IDENTITY", "OK" if not failures else f"FAIL ({len(failures)})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
