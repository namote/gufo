"""Evaluate paired throughput and lower-is-better CPU-reference error."""
import hashlib
import json
import math


def reference_digest(manifest):
    """Bind the selected CPU fixture, token history and prompt metadata."""
    content = manifest.read_bytes()
    digest = hashlib.sha256(content)
    for prompt in json.loads(content)["prompts"]:
        for field in ("tokens", "fixture"):
            payload = (manifest.parent / prompt[field]).read_bytes()
            digest.update(hashlib.sha256(payload).digest())
    return digest.hexdigest()


def net_gain(base_rate, head_rate, base_error, head_error, max_speed_loss_pct, max_error_increase):
    values = (base_rate, head_rate, base_error, head_error, max_speed_loss_pct, max_error_increase)
    if not all(type(x) in (int, float) and math.isfinite(x) for x in values):
        raise ValueError("every throughput, error and loss limit must be finite")
    if min(base_rate, head_rate) <= 0 or min(base_error, head_error, max_speed_loss_pct, max_error_increase) < 0:
        raise ValueError("throughput must be positive and errors and loss limits nonnegative")
    return ((head_rate > base_rate or head_error < base_error)
            and head_rate >= base_rate * (1 - max_speed_loss_pct / 100)
            and head_error <= base_error + max_error_increase)
