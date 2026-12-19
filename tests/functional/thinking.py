"""Thinking off, for models that always reason.

Suites ask for thinking off (`reasoning_effort: "none"`, `enable_thinking:
false`, `reasoning.effort: "none"`) to get a short, fixed answer. A server
whose model always reasons says so in /props (`reasoning.can_disable`
false) and rejects such a request. Against it the suites run the same cases
with reasoning on, as a client of such a model would:

* `bounded(body)` turns a thinking-off Chat Completions or Responses body
  into one with the lowest effort and a reasoning budget of BUDGET tokens
  (when it has none); `bound_thought` applies it to the SDK client's
  Chat Completions, Responses and Messages requests, and the raw-HTTP scripts call it themselves.
* `answer_room(n)` is the cap of a reply that must finish: `n` tokens for
  the answer, plus the bounded thought. Caps that test the limit itself stay
  exact.
* `no_reasoning(value)` replaces assertions that a thinking-off reply carries
  no reasoning (text or token count): it holds for any value when the model
  reasons anyway.

Each script calls `configure(url)` with the server's root URL before its
first request.
"""

import json
import urllib.request

# The reasoning budget of a thinking-off request, and the room its cap gets
# for the thought, the forced close and the answer block's framing.
BUDGET = 1024
ROOM = BUDGET + 16
# The effort a thinking-off request asks for instead; models map it onto
# their own lowest effort.
LOWEST_EFFORT = "low"

_reasons_when_off = False


def configure(url):
    """Read from the server's /props whether its model can stop reasoning;
    a server without the field can."""
    root = url.rstrip("/").removesuffix("/v1")
    # Direct, as the harness's other local requests: no proxy from the environment.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(root + "/props", timeout=60) as response:
        props = json.load(response)
    reasoning = props.get("reasoning")
    global _reasons_when_off
    _reasons_when_off = (isinstance(reasoning, dict)
                         and reasoning.get("can_disable") is False)


def reasons_when_off():
    """Whether a thinking-off request still returns a thought."""
    return _reasons_when_off


def answer_room(tokens):
    """The cap for a thinking-off reply that must finish within `tokens`."""
    return tokens + ROOM if _reasons_when_off else tokens


def exact_answer_controls():
    """Keep exact cache and batch comparisons free of unconstrained thoughts.

    For models that require an opener the server can immediately close
    it. Other models retain the request's original thinking-off control.
    """
    return {"reasoning_budget_tokens": 0} if _reasons_when_off else {}


def no_reasoning(value):
    """A thinking-off reply's reasoning (text or token count) is absent, or
    the model reasons anyway."""
    return _reasons_when_off or not value


def thinking_off(body):
    """Whether a Chat Completions or Responses body turns thinking off."""
    kwargs = body.get("chat_template_kwargs")
    reasoning = body.get("reasoning")
    thinking = body.get("thinking")
    return (body.get("reasoning_effort") == "none"
            or (isinstance(kwargs, dict) and kwargs.get("enable_thinking") is False)
            or (isinstance(reasoning, dict) and reasoning.get("effort") == "none")
            or (isinstance(thinking, dict) and thinking.get("type") == "disabled"))


def bounded(body):
    """A Chat Completions or Responses body; on a model that always reasons,
    a thinking-off body asks for the lowest effort with a reasoning budget
    (unless it has one) instead."""
    if not _reasons_when_off or not isinstance(body, dict) or not thinking_off(body):
        return body
    # An explicit effort combined with a disabled template is a negative
    # test of conflicting controls. Preserve it for server validation.
    if body.get("reasoning_effort") not in (None, "none"):
        return body
    body = dict(body)
    if body.get("reasoning_effort") == "none":
        body["reasoning_effort"] = LOWEST_EFFORT
    kwargs = body.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and kwargs.get("enable_thinking") is False:
        body["chat_template_kwargs"] = {**kwargs, "enable_thinking": True}
        body.setdefault("reasoning_effort", LOWEST_EFFORT)
    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort") == "none":
        body["reasoning"] = {**reasoning, "effort": LOWEST_EFFORT}
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        # Messages carries its budget in the thinking block.
        body["thinking"] = {**thinking, "type": "enabled"}
        body["thinking"].setdefault("budget_tokens", BUDGET)
    else:
        body.setdefault("reasoning_budget_tokens", BUDGET)
    return body


def bound_thought(request):
    """httpx request hook: `bounded` for the harness's SDK requests."""
    if (not _reasons_when_off or request.method != "POST"
            or not request.url.path.endswith(("/chat/completions", "/chat/completions/input_tokens",
                                              "/responses", "/responses/input_tokens",
                                              "/messages", "/messages/count_tokens"))):
        return
    try:
        body = json.loads(request.content)
    except ValueError:
        return
    budgeted = bounded(body)
    if budgeted is body:
        return
    content = json.dumps(budgeted).encode()
    import httpx
    request.stream = httpx.ByteStream(content)
    request._content = content
    request.headers["Content-Length"] = str(len(content))
