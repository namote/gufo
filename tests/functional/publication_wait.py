#!/usr/bin/env python3
"""A held disk publication must not cost a request its saved prefill.

Opt-in GPU test, outside hosted CI.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import socket
import threading
import time
import urllib.request

from run import check_loaded_mode, option, provenance, server, write_json


def wait_until(predicate, timeout, description):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.02)
    raise AssertionError(f"did not observe {description}")


def signature(answer):
    return (answer["choices"], answer["usage"]["completion_tokens"])


def archive():
    rng = random.Random(617)
    words = ("configuration checkpoint retention validation filesystem scheduler "
             "publication snapshot concurrency restore allocation execution "
             "repository diagnostics preservation continuation capacity metadata "
             "generation persistence").split()
    return " ".join(rng.choice(words) for _ in range(55000))


def run_case(args, command, report):
    output = args.output / "held"
    output.mkdir()
    disk, gate = output / "disk", output / "gate"
    gate.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [*command, "--host", "127.0.0.1", "--port", str(port),
               "--cache-disk", str(disk), "--cache-disk-bytes", str(8 * 1024**3)]
    environment = {**os.environ, "LD_PRELOAD": str(args.fault_library),
                   "GUFO_TEST_DISK_GATE": str(gate),
                   "GUFO_TEST_DISK_DIRECTORY": str(disk),
                   "GUFO_TEST_DISK_MANIFEST_ONLY": "1"}
    row = {"command": command, "status": "running", "requests": {}}
    report["cases"]["held"] = row
    write_json(args.output / "report.json", report)
    log = output / "server.log"
    release_lock = threading.Lock()

    def published():
        return [int(n) for n in re.findall(r"event=published tokens=(\d+)", log.read_text())]

    def chat(label, messages, cache=True):
        body = {"model": option(command, "--served-model-name", "publication-wait"),
                "messages": messages, "temperature": 0, "seed": 31,
                "reasoning_effort": "low", "max_tokens": 32,
                "cache_prompt": cache, "stream": False}
        write_json(output / f"{label}.request.json", body)
        start = time.monotonic()
        request = urllib.request.Request(base + "/v1/chat/completions",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as response:
            answer = json.load(response)
        write_json(output / f"{label}.response.json", answer)
        assert "error" not in answer and answer.get("choices"), answer
        row["requests"][label] = {"wall_ms": (time.monotonic() - start) * 1000,
                                   "usage": answer["usage"]}
        write_json(args.output / "report.json", report)
        return answer

    def release():
        with release_lock:
            if not (gate / "release").exists():
                row["release_time"] = time.time()
                (gate / "release").touch()

    try:
        with server(command, log, 300, environment):
            requested_mode = option(command, "--speculative", "off")
            check_loaded_mode(log, requested_mode)
            row["loaded_mode"] = requested_mode
            seed = [{"role": "system", "content": "Issue617 gate experiment. Reply with only ACK."},
                    {"role": "user", "content": "Initialize the archive."}]
            first = chat("seed", seed)
            wait_until(published, 30, "seed publication")
            (gate / "armed").touch()
            deep = seed + [first["choices"][0]["message"],
                {"role": "user", "content": archive() + "\nReply with only ACK."}]
            answer = chat("deep", deep)
            assert 50000 <= answer["usage"]["prompt_tokens"] <= 60000, answer["usage"]
            wait_until(lambda: (gate / "blocked").exists(), 60, "held manifest")
            row["blocked_file"] = (gate / "blocked").read_text()
            # A new user message branches before the previous assistant tail.
            # The deep prompt checkpoint matches it, but its write is queued
            # behind the held manifest.
            follow = deep + [{"role": "user", "content":
                "Updated final instruction: reply with only ACK."}]
            try:
                waited = chat("waiter", follow)
                # The boundary it restored was not yet on disk.
                before_release = published()
            finally:
                release()
            prompt_tokens = waited["usage"]["prompt_tokens"]
            # The waiter's own prompt end, queued behind the held manifest.
            wait_until(lambda: prompt_tokens in published(), 120,
                       "the waiter's prompt-end publication")
            hot = chat("immediate", follow)
            assert signature(hot) == signature(waited)
            usage = hot["usage"]
            assert not usage["gufo"]["cache_disk_hit"], usage
            assert usage["cached_tokens"] == prompt_tokens, usage
            assert usage["gufo"]["prefill_tokens"] == 0, usage
            text = log.read_text()
            held = [int(n) for n in re.findall(r"event=rewind_restored .*point=held tokens=(\d+)", text)]
            assert prompt_tokens in held, (held, usage)
        restart = output / "server-restarted.log"
        with server(command, restart, 300):
            check_loaded_mode(restart, requested_mode)
            retried = chat("retry", follow)
            cold = chat("cold", follow, cache=False)
            assert signature(retried) == signature(cold)
            assert signature(waited) == signature(cold)
            usage = waited["usage"]
            timing = usage["gufo"]
            assert cold["usage"]["cached_tokens"] == 0, cold["usage"]
            if option(command, "--speculative", "off") != "off":
                assert usage.get("draft_tokens", 0) > 0, usage
            # A held disk queue costs no wait and no re-prefill: the waiter
            # restores the deep checkpoint from the queued write's
            # captured bytes (#617 bounded the wait it once needed).
            assert "event=publication_wait " not in text, "waiter parked"
            assert not timing["cache_disk_hit"], timing
            assert usage["cached_tokens"] >= 50000, usage
            assert timing["prefill_tokens"] < 64, timing
            assert usage["cached_tokens"] + timing["prefill_tokens"] == prompt_tokens, usage
            queued = [int(n) for n in re.findall(r"event=rewind_restored .*point=queued tokens=(\d+)", text)]
            assert usage["cached_tokens"] in queued, (queued, usage)
            assert usage["cached_tokens"] not in before_release, (before_release, usage)
            # Without a live slot, the same prompt must restore from disk.
            usage = retried["usage"]
            assert usage["gufo"]["cache_disk_hit"], usage
            assert usage["cached_tokens"] == prompt_tokens, usage
            assert usage["gufo"]["prefill_tokens"] == 0, usage
            # Qualify the completed deep publication.
            payloads = [int(n) for n in re.findall(r"event=published .*payload_bytes=(\d+)", text)]
            assert payloads, "no publication"
            row.update(status="passed", max_payload_bytes=max(payloads))
    except BaseException as exc:
        row.update(status="failed", error=repr(exc))
        raise
    finally:
        release()
        write_json(args.output / "report.json", report)
        shutil.rmtree(disk, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fault-library", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.fault_library = args.fault_library.resolve(strict=True)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if len(command) < 3 or command[1:3] != ["serve", "llm"]:
        parser.error("pass a production gufo serve llm command after --")
    if int(option(command, "--context", "0")) < 60000:
        parser.error("use context >= 60000 for the 55K-token controlled workload")
    for reserved in ("--host", "--port", "--cache-disk", "--cache-disk-bytes", "--api-key"):
        if option(command, reserved) is not None:
            parser.error(f"the runner owns {reserved}")
    if option(command, "--served-model-name") is None:
        command += ["--served-model-name", "publication-wait"]
    args.output.mkdir(parents=True, exist_ok=False)
    report = {**provenance(), "cases": {},
              "workload_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "fault_library_sha256": hashlib.file_digest(args.fault_library.open("rb"), "sha256").hexdigest()}
    try:
        run_case(args, command, report)
    finally:
        report["status"] = "passed" if report["cases"] and all(
            row["status"] == "passed" for row in report["cases"].values()) else "failed"
        write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
