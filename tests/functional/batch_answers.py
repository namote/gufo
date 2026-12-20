#!/usr/bin/env python3
"""Score greedy solo and concurrent answers against calculated integer arrays.

Run explicitly against an idle local server with eight sessions. Use separate
outputs for off, mtp and dflash2. Text differences alone do not fail a case.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

from openai import DefaultHttpxClient, OpenAI

from openai_sdk import chat_result
from run import check_loaded_mode
from thinking import bound_thought, configure, exact_answer_controls


def cases():
    nums = [41, 3, 88, 17, 12, 65, 27, 96, 50, 23, 72, 6, 34, 59, 8, 10]
    primes = [n for n in range(2, 60) if all(n % i for i in range(2, n))]
    return [
        (f"Sort these numbers in ascending order: {nums}", sorted(nums)),
        ("Return the squares of the integers from 1 to 15 in order.", [i * i for i in range(1, 16)]),
        ("Return the even integers between 20 and 54 inclusive in decreasing order.",
         list(range(54, 19, -2))),
        ("Return the first 16 prime numbers in ascending order.", primes[:16]),
        (f"Reverse the order of the elements in this array: {nums}", nums[::-1]),
        ("Return the multiples of 5 from 15 through 95 inclusive, in ascending order.",
         list(range(15, 96, 5))),
        ("Return the powers of 2 for exponents 0 through 12, in that order.",
         [2 ** i for i in range(13)]),
        (f"다음 정수를 내림차순으로 정렬하세요. {nums}", sorted(nums, reverse=True)),
    ]


def correct(text, expected):
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return False
    return value == expected and all(type(item) is int for item in value)


def run(client, model, tasks, width):
    barrier = threading.Barrier(width)

    def ask(task):
        prompt, expected = task
        prompt += " Output only a JSON array of integers without explanation or markdown."
        body = dict(model=model, temperature=0, seed=1, max_tokens=128, reasoning_effort="none",
                    messages=[dict(role="user", content=prompt)],
                    extra_body={"cache_prompt": False, **exact_answer_controls()})
        barrier.wait(timeout=30)
        result = chat_result(client, body)
        return dict(prompt=prompt, expected=expected, result=result,
                    correct=correct(result["text"], expected) and result["finish"] == "stop")

    with ThreadPoolExecutor(width) as pool:
        return list(pool.map(ask, tasks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--model", required=True)
    parser.add_argument("--speculative", required=True, choices=("off", "mtp", "dflash2"))
    parser.add_argument("--server-log", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    check_loaded_mode(args.server_log, args.speculative)
    url = f"http://127.0.0.1:{args.port}/v1"
    configure(url)
    tasks = cases()
    passed = True
    with args.output.open("x", encoding="utf-8") as out, OpenAI(
            base_url=url, api_key="local-test", max_retries=0, timeout=150,
            http_client=DefaultHttpxClient(trust_env=False,
                                           event_hooks={"request": [bound_thought]})) as client:
        for width in (1, len(tasks)):
            rows = run(client, args.model, tasks, width)
            usage = [row["result"]["usage"] for row in rows]
            hits = sum(row["correct"] for row in rows)
            covered = all(u["gufo"]["physical_execution_width"] == width and
                          u["cached_tokens"] == 0 and
                          0 <= u["draft_tokens_accepted"] <= u["draft_tokens"] and
                          (u["draft_tokens"] > 0) == (args.speculative != "off") for u in usage)
            print(json.dumps(dict(model=args.model, speculative=args.speculative, width=width,
                                  covered=covered, rows=rows), ensure_ascii=False), file=out, flush=True)
            print(f"width {width} correct {hits}/{len(rows)} coverage {covered}")
            passed &= covered and hits == len(rows)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
