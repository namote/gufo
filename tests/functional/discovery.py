"""Cheap checks for health, readiness and model discovery."""

import sys


def add_input_modalities(parser):
    parser.add_argument("--expected-input-modalities",
                        choices=("text", "text,image", "text,image,video"),
                        help="Exact list of inputs expected from /v1/models")


def assert_model_listing(listing, model, context, input_modalities):
    assert listing["object"] == "list", listing
    entries = listing["data"]
    assert len(entries) == 1, listing  # The runner starts an isolated text server.
    entry = entries[0]
    assert entry["object"] == "model" and entry["id"] == model, entry
    assert entry["owned_by"] == "gufo" and entry["context_length"] == context, entry
    assert type(entry["created"]) is int and entry["created"] > 0, entry
    assert entry["architecture"]["input_modalities"] == input_modalities, entry


def assert_chat_capabilities(entry, can_disable):
    """All current text servers have a tool grammar and native effort levels."""
    assert entry["architecture"]["output_modalities"] == ["text"], entry
    params = entry["supported_parameters"]
    assert isinstance(params, list) and len(params) == len(set(params)), params
    assert {"tools", "tool_choice", "parallel_tool_calls", "reasoning",
            "reasoning_effort", "response_format", "structured_outputs"} <= set(params), params
    reasoning = entry["reasoning"]
    assert reasoning["can_disable"] is can_disable, reasoning
    levels = reasoning["supported_efforts"]
    assert isinstance(levels, list) and len(set(levels)) == len(levels), reasoning
    assert ("none" in levels) == can_disable and "low" in levels, reasoning
    assert reasoning["default_effort"] in levels, reasoning


def check_discovery(client, model, checks, context, input_modalities):
    # Absolute URLs keep native probes outside the SDK's /v1 base path.
    import httpx
    from thinking import reasons_when_off

    for path, expected in (
        ("/health", {"status": "ok"}), ("/v1/health", {"status": "ok"}),
        ("/ready", {"status": "ready", "model": model}),
        ("/v1/ready", {"status": "ready", "model": model}),
    ):
        response = client.get(client.base_url.copy_with(path=path), cast_to=httpx.Response)
        result = {"status": response.status_code, "body": response.json()}
        name = "discovery_" + path.strip("/").replace("/", "_")
        checks[name] = result
        print(f"CHECK {name}", file=sys.stderr, flush=True)
        assert result == {"status": 200, "body": expected}, result

    response = client.models.with_raw_response.list()
    listing = response.parse().to_dict()
    checks["discovery_models"] = {"status": response.status_code, "body": listing}
    print("CHECK discovery_models", file=sys.stderr, flush=True)
    assert response.status_code == 200, response.status_code
    assert_model_listing(listing, model, context, input_modalities)
    assert_chat_capabilities(listing["data"][0], can_disable=not reasons_when_off())
