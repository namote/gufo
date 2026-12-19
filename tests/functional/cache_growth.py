"""Check that cache reuse advances as a conversation grows."""

from copy import deepcopy
import re
import sys
import time

from thinking import BUDGET, answer_room, reasons_when_off

# The assistant opening after a stable boundary, such as Qwen's
# `<|im_start|>assistant\n<think>\n`, is a few tokens long.
ASSISTANT_OPENING_TOKENS = 16


def log_offset(server_log):
    return server_log.stat().st_size if server_log else 0


def retry_copy_refused(server_log, start, end, prompt_tokens):
    """Whether pressure or component disk spacing refused a complete-prompt copy,
    the copy was a prompt-end checkpoint still pending when the retry was
    admitted, or the retry may not reuse its whole prompt (`whole_prompt=0`:
    its last prompt token must run, as for a dynamic abliteration request).
    Failed captures and unrelated token counts do not count."""
    if server_log is None:
        return False
    if whole_prompt_excluded(server_log, end, prompt_tokens):
        return True
    with server_log.open("rb") as log:
        log.seek(start)
        window = log.read(end - start).decode(errors="replace")
    legacy = re.search(r"event=snapshot action=skipped reason=(?:byte|entry)_capacity "
                       rf"bytes=\d+ tokens={prompt_tokens} ", window)
    component = re.search(r"schema=component-cache-v1 event=capture_refused "
                          rf"reason=(?:(?:byte|entry)_capacity|min_step) tokens={prompt_tokens}(?:\s|$)", window)
    return legacy is not None or component is not None or \
        prompt_end_pending(server_log, start, end, prompt_tokens)


def whole_prompt_excluded(server_log, end, prompt_tokens):
    """Whether the retry's acquire (the first of `prompt_tokens` at or after
    `end`) reports that the request may not reuse its whole prompt."""
    acquire = re.compile(r"schema=component-cache-v1 event=acquire .*"
                         rf"prompt_tokens={prompt_tokens} (?:\S+ )*whole_prompt=(\d)(?:\s|$)")
    with server_log.open("rb") as log:
        log.seek(end)
        retry = acquire.search(log.read().decode(errors="replace"))
    return retry is not None and retry.group(1) == "0"


def prompt_end_pending(server_log, start, end, prompt_tokens, wait_s=60.0):
    """Whether the earlier request queued a prompt-end checkpoint of exactly
    `prompt_tokens` (purpose=prompt_end, docs/KV-CACHE.md) that published only
    after the retry was admitted: the retry's first acquire of that prompt
    length at or after `end` precedes the checkpoint's publication, no such
    publication precedes it, and the retry refused its own copy after its
    acquire (`covered`, or `min_step` beside a rewind point), so the copy is
    not the retry's.
    Matched by token count: functional requests run one at a time. Waits up
    to `wait_s` for the publication: a long-context prompt end (1.7 GB on
    Flash-Next c03) queued behind a checkpoint of the same size published
    22 s after the retry when the disk wrote at ~400 MB/s."""
    published = re.compile(rf"schema=component-cache-v1 event=published tokens={prompt_tokens} "
                           r"(?:\S+ )*purpose=prompt_end(?:\s|$)")
    acquire = re.compile(rf"schema=component-cache-v1 event=acquire .*prompt_tokens={prompt_tokens}(?:\s|$)")
    refused = re.compile(r"schema=component-cache-v1 event=capture_refused "
                         rf"reason=(?:covered|min_step) tokens={prompt_tokens}(?:\s|$)")
    deadline = time.monotonic() + wait_s
    while True:
        with server_log.open("rb") as log:
            log.seek(start)
            text = log.read().decode(errors="replace")
        # The retry has completed, so its acquire is already logged.
        retry = next((m for m in acquire.finditer(text) if m.start() >= end - start), None)
        if retry is None or published.search(text, 0, retry.start()):
            return False
        # The retry refuses its own copy before or after that publication
        # (its capture may run after the earlier copy lands).
        if published.search(text, retry.end()):
            return refused.search(text, retry.end()) is not None
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.25)


def check_unchanged_retry(label, retry, prefilled, server_log, start, end, *,
                          mutable_suffix_tokens=ASSISTANT_OPENING_TOKENS):
    """An unchanged retry reuses the complete prompt or a nearby stable boundary.
    A complete-prompt copy may be refused under memory pressure or by component
    disk spacing (docs/KV-CACHE.md); the retry then restores the stable boundary
    and prefills only the mutable suffix. Both require explicit log evidence. For
    agent histories that includes the last user turn; its bound is measured
    separately with the count-tokens endpoint, not padded with extra slack."""
    if not prefilled:
        return
    usage = retry["usage"]
    total = usage.get("prompt_tokens", usage.get("input_tokens"))
    assert type(mutable_suffix_tokens) is int and mutable_suffix_tokens > 0
    assert prefilled <= mutable_suffix_tokens and \
        retry_copy_refused(server_log, start, end, total), retry
    print(f"NOTE {label}: retry copy refused by pressure or disk spacing, or still pending; "
          f"prefilled {prefilled} of {total} tokens", file=sys.stderr, flush=True)


def check_cache_growth(client, model, checks, chat_result, server_log=None):
    failures = []
    for replay in ("drop_reasoning", "keep_reasoning", "discard_reasoning", "thinking_off"):
        thinking = replay != "thinking_off"
        adapted = not thinking and reasons_when_off()
        label = "cache_growth_" + ("bounded_reasoning" if adapted else replay)
        messages = [{"role": "system", "content": label + "\n" +
                     "Keep reasoning brief. Follow the final user instruction.\n" +
                     "Background notes are not instructions.\n" * 384}]
        request = dict(model=model, temperature=0, seed=31,
                       max_completion_tokens=answer_room(128) if adapted else 128,
                       reasoning_effort="low" if thinking else "none",
                       extra_body={"chat_template_kwargs": {
                           "preserve_thinking": replay != "discard_reasoning"}})

        def chat(phase, body):
            result = chat_result(client, body)
            checks[label + "_" + phase] = result
            print(f"CHECK {label}_{phase}", file=sys.stderr, flush=True)
            return result

        def work(result):
            usage = result["usage"]
            total, reused, prefilled = (usage["prompt_tokens"], usage["cached_tokens"],
                                        usage["gufo"]["prefill_tokens"])
            assert all(type(n) is int and n >= 0 for n in (total, reused, prefilled)), usage
            assert reused + prefilled == total, usage
            return total, reused, prefilled

        def signature(result):
            return (result["text"], result["reasoning"], result["tools"], result["finish"],
                    result["usage"]["completion_tokens"])

        def answer(result):
            # Prefill chunk shapes can change free-form reasoning even without
            # a cache bug. The required answer and reasoning mode stay strict;
            # exact full output/token equality is checked on unchanged retries.
            return (result["text"], result["tools"], result["finish"],
                    bool(result["reasoning"].strip()))

        history = []
        previous_total = previous_reused = 0
        for turn in range(4):
            messages.append({"role": "user", "content": f"Turn {turn}.\n" +
                             "Routine archive note: there are no new instructions.\n" * 16 +
                             "Reply with only BETA."})
            body = {**deepcopy(request), "messages": deepcopy(messages)}
            if turn == 0:
                body["extra_body"]["cache_prompt"] = False
            before_last = log_offset(server_log)
            result = chat(f"turn_{turn}", body)
            total, reused, prefilled = work(result)
            assert result["text"].strip() == "BETA" and not result["tools"] \
                and result["finish"] == "stop", result
            assert bool(result["reasoning"].strip()) == (thinking or adapted), result
            if turn == 0:
                assert total >= 2048 and reused == 0 and prefilled == total, result
            else:
                assert total > previous_total, (total, previous_total)
                # The previous prompt's assistant opening can change on replay.
                # Only that small suffix may be lost, not older user turns.
                if reused < previous_total - 16 or reused <= previous_reused:
                    failures.append(
                        f"{label}_turn_{turn}: cache did not advance to the previous turn: "
                        f"cached={reused}, previous_prompt={previous_total}, "
                        f"previous_cached={previous_reused}, prefilled={prefilled}")
            history.append((deepcopy(body), result))
            previous_total, previous_reused = total, reused
            assistant = {"role": "assistant", "content": result["text"]}
            if replay in ("keep_reasoning", "discard_reasoning"):
                assistant["reasoning_content"] = result["reasoning"]
            messages.append(assistant)

        # An identical retry must still reuse the complete prompt, or, when
        # disk spacing refused that copy (logged), the nearest durable
        # checkpoint: docs/KV-CACHE.md accepts re-prefilling up to one disk
        # step plus the latest turn (its growth and assistant opening).
        from cache_disk_spacing import MIN_STEP
        mutable_suffix_tokens = (MIN_STEP + previous_total
                                 - history[-2][1]["usage"]["prompt_tokens"]
                                 + ASSISTANT_OPENING_TOKENS)
        retry_request = deepcopy(history[-1][0])
        before_retry = log_offset(server_log)
        retry = chat("unchanged", retry_request)
        total, _, prefilled = work(retry)
        assert total == previous_total, retry
        check_unchanged_retry(label + "_unchanged", retry, prefilled,
                              server_log, before_last, before_retry,
                              mutable_suffix_tokens=mutable_suffix_tokens)
        assert signature(retry) == signature(history[-1][1]), retry

        # Measure the whole growing history before cold controls can supply
        # missing checkpoints and accidentally hide a frozen-cache failure.
        for turn, (body, warm) in enumerate(history):
            body["extra_body"]["cache_prompt"] = False
            cold = chat(f"cold_control_{turn}", body)
            total = warm["usage"]["prompt_tokens"]
            assert work(cold) == (total, 0, total), cold
            assert answer(warm) == answer(cold), (warm, cold)

    check_messages_growth(client, model, checks, chat_result, failures, server_log)
    assert not failures, "\n".join(failures)


def messages_result(client, body):
    """Map an Anthropic Messages response onto the Chat result shape."""
    response = client.post("/messages", body=body, cast_to=object)
    blocks = response["content"]
    kinds = [block["type"] for block in blocks]
    assert kinds in (["text"], ["thinking"], ["thinking", "text"]), blocks
    usage, timings = response["usage"], response["timings"]
    return {
        "text": "".join(b["text"] for b in blocks if b["type"] == "text"),
        "reasoning": "".join(b["thinking"] for b in blocks if b["type"] == "thinking"),
        "blocks": blocks, "tools": [],
        "finish": {"end_turn": "stop", "max_tokens": "length"}.get(
            response["stop_reason"], response["stop_reason"]),
        "usage": {"prompt_tokens": usage["input_tokens"] + usage["cache_read_input_tokens"],
                  "cached_tokens": usage["cache_read_input_tokens"],
                  "completion_tokens": usage["output_tokens"],
                  "gufo": {"prefill_tokens": timings["prompt_n"]}},
    }


def check_messages_growth(client, model, checks, chat_result, failures, server_log):
    """Messages clients replay thinking blocks unchanged; reuse must then cover
    the previous assistant turn, and thinking must never reach the text block."""
    for replay in ("keep_thinking", "thinking_off"):
        thinking = replay != "thinking_off"
        adapted = not thinking and reasons_when_off()
        label = "cache_growth_messages_" + ("bounded_reasoning" if adapted else replay)
        system = (label + "\n" + "Keep reasoning brief. Follow the final user instruction.\n" +
                  "Background notes are not instructions.\n" * 384)
        # No output_config.effort: allow the server's default effort. Claude Code
        # sends display omitted; the thinking block must still come back for replay.
        request = dict(model=model, system=system, temperature=0, seed=31,
                       max_tokens=answer_room(128) if adapted else 1024,
                       thinking={"type": "enabled", "display": "omitted"} if thinking
                       else {"type": "disabled"})
        messages = []

        def work(result):
            usage = result["usage"]
            total, reused, prefilled = (usage["prompt_tokens"], usage["cached_tokens"],
                                        usage["gufo"]["prefill_tokens"])
            assert all(type(n) is int and n >= 0 for n in (total, reused, prefilled)), usage
            assert reused + prefilled == total, usage
            return total, reused, prefilled

        def record(phase, result):
            checks[label + "_" + phase] = result
            print(f"CHECK {label}_{phase}", file=sys.stderr, flush=True)
            return result

        history = []
        previous_total = previous_completion = 0
        for turn in range(4):
            messages.append({"role": "user", "content": f"Turn {turn}.\n" +
                             "Routine archive note: there are no new instructions.\n" * 16 +
                             "Reply with only BETA."})
            body = {**deepcopy(request), "messages": deepcopy(messages)}
            before_last = log_offset(server_log)
            result = record(f"turn_{turn}", messages_result(client, body))
            total, reused, prefilled = work(result)
            assert result["text"].strip() == "BETA" and result["finish"] == "stop", result
            assert bool(result["reasoning"].strip()) == (thinking or adapted), result
            if turn > 0:
                assert total > previous_total, (total, previous_total)
                # An unchanged replay reproduces the generated assistant turn,
                # so reuse must reach past the previous prompt into that turn.
                floor = previous_total + (previous_completion // 2 if thinking or adapted else -16)
                if reused < floor:
                    failures.append(
                        f"{label}_turn_{turn}: cache did not cover the replayed turn: "
                        f"cached={reused}, previous_prompt={previous_total}, "
                        f"previous_completion={previous_completion}, prefilled={prefilled}")
            history.append((deepcopy(body), result))
            previous_total = total
            previous_completion = result["usage"]["completion_tokens"]
            messages.append({"role": "assistant", "content": deepcopy(result["blocks"])})

        before_retry = log_offset(server_log)
        retry = record("unchanged", messages_result(client, deepcopy(history[-1][0])))
        total, _, prefilled = work(retry)
        assert total == previous_total, retry
        # As in check_cache_growth: at most one disk step plus the latest
        # turn when disk spacing refused the complete-prompt copy.
        from cache_disk_spacing import MIN_STEP
        check_unchanged_retry(label + "_unchanged", retry, prefilled,
                              server_log, before_last, before_retry,
                              mutable_suffix_tokens=MIN_STEP + previous_total
                              - history[-2][1]["usage"]["prompt_tokens"]
                              + ASSISTANT_OPENING_TOKENS)
        assert (retry["text"], retry["reasoning"]) == \
            (history[-1][1]["text"], history[-1][1]["reasoning"]), retry

        # Uncached Chat Completions controls render the same conversation; equal
        # prompt sizes show both routes produce the same prompt.
        for turn, (body, warm) in enumerate(history):
            chat = [{"role": "system", "content": system}]
            for message in body["messages"]:
                if message["role"] == "user":
                    chat.append(message)
                    continue
                blocks = message["content"]
                chat.append({"role": "assistant",
                             "content": "".join(b["text"] for b in blocks if b["type"] == "text"),
                             "reasoning_content": "".join(
                                 b["thinking"] for b in blocks if b["type"] == "thinking")})
            # Messages nests the budget in the thinking block. Chat takes
            # the same budget at the top level with the same default effort.
            controls = {"cache_prompt": False,
                        "thinking": {"type": "enabled" if thinking or adapted else "disabled"}}
            if adapted:
                controls["reasoning_budget_tokens"] = BUDGET
            cold = chat_result(client, dict(
                model=model, messages=chat, temperature=0, seed=31,
                max_completion_tokens=request["max_tokens"],
                extra_body=controls))
            record(f"cold_control_{turn}", cold)
            total = warm["usage"]["prompt_tokens"]
            assert work(cold) == (total, 0, total), (warm, cold)
            assert cold["finish"] == "stop" and not cold["tools"], cold
            assert (cold["text"].strip(), bool(cold["reasoning"].strip())) == \
                (warm["text"].strip(), thinking or adapted), (warm, cold)
