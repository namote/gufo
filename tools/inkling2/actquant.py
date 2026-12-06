"""Activation fake-quantization required by hf_quant_config.json (R-B reference).

NVFP4 (layers with ``compute_dtype: nvfp4``):
  ``{"amax_type": "per_token", "block_size": 16, "format": "nvfp4_e2m1",
     "rounding": "nearest", "scale_dtype": "float8_e4m3fn",
     "scale_selection_rule": "fouroversix_mae"}``
  Re-implemented from the fouroversix 1.0.5 PyTorch reference
  (``fouroversix/quantize/pytorch/reference.py``: ``quantize_to_nvfp4``,
  ``fake_quantize_to_e2m1``, ``select_fouroversix``; MIT, Jack Cook), with the
  tensor-wide amax replaced by the per-token (per-row) amax.

MXFP8 (layers with ``compute_dtype: mxfp8``):
  ``{"block_size": 32, "format": "mxfp8_e4m3", "rounding": "nearest",
     "scale_dtype": "ue8m0"}``
  The power-of-two scale is the smallest one with |x|max / 2**s < 464
  (OCP floor(log2 amax) - 8, plus one when the maximum would round above
  448). This is a hypothesis consistent with the official MXFP8 weights
  (block maxima of 240..448 occur, 224 never does); the exact boundary convention at 464 is unknown.

Both functions return the dequantized (fake-quantized) values in float32.
"""

from __future__ import annotations

import torch

E2M1_MAX = 6.0
E4M3_MAX_FOUROVERSIX = 256.0


def fake_quantize_to_e2m1(x: torch.Tensor) -> torch.Tensor:
    # fouroversix reference.py:15-36, RoundStyle.nearest
    step1 = torch.round(2 * x.abs()) / 2
    step2 = torch.round(x.abs())
    step3 = 2 * torch.round(x.abs() / 2)
    mask1 = x.abs() < 2
    mask2 = x.abs() < 4
    return x.sign() * (step1 * mask1 + step2 * (~mask1) * mask2 + step3 * (~mask1) * (~mask2))


def fake_quant_nvfp4_fouroversix_mae(x: torch.Tensor, block: int = 16) -> torch.Tensor:
    """Per-token NVFP4 with four-over-six MAE block-scale selection.

    ``x``: [tokens, K]; returns float32 [tokens, K].
    """
    x = x.float()
    if not torch.isfinite(x).all():
        raise ValueError("non-finite activation in NVFP4 fake quantization")
    n, k = x.shape
    amax = x.abs().amax(dim=1, keepdim=True)  # per-token amax, [n, 1]
    blocks = x.reshape(n, k // block, block)
    a = amax[:, :, None]  # [n,1,1]
    denom = torch.tensor(E2M1_MAX * E4M3_MAX_FOUROVERSIX, dtype=torch.float32)
    safe_a = torch.where(a > 0, a, torch.ones_like(a))
    encode = denom / safe_a  # reference.py:207-215
    blockmax = blocks.abs().amax(dim=-1, keepdim=True)  # [n, k/16, 1]
    s6_hp = blockmax / torch.tensor(E2M1_MAX) * encode  # reference.py:216-224
    s4_hp = s6_hp * 1.5  # scale_expansion_factor=1.5, reference.py:226-227
    s6 = s6_hp.to(torch.float8_e4m3fn).float()
    s4 = s4_hp.to(torch.float8_e4m3fn).float()
    decode = 1 / (denom / safe_a)  # reference.py:231-239
    xs6 = torch.where(s6 != 0, blocks * (1 / (decode * s6)), torch.zeros_like(blocks))
    xs4 = torch.where(s4 != 0, blocks * (1 / (decode * s4)), torch.zeros_like(blocks))
    q6 = fake_quantize_to_e2m1(xs6)
    q4 = fake_quantize_to_e2m1(xs4)
    d6 = q6 * s6 * safe_a / denom  # reference.py:269-288
    d4 = q4 * s4 * safe_a / denom
    e6 = (d6 - blocks).abs().sum(dim=-1, keepdim=True)  # ScaleRule.mae, reference.py:293-295
    e4 = (d4 - blocks).abs().sum(dim=-1, keepdim=True)
    out = torch.where(e4 < e6, d4, d6)  # reference.py:300-305
    out = torch.where(a > 0, out, torch.zeros_like(out))
    return out.reshape(n, k)


def mxfp8_scale_exponent(amax: torch.Tensor) -> torch.Tensor:
    """Smallest integer s with amax * 2**-s < 464 (no E4M3 overflow after RNE)."""
    m, e = torch.frexp(amax)  # amax = m * 2**e, m in [0.5, 1)
    s = (e - 1) - 8  # floor(log2(amax)) - floor(log2(448))
    over = torch.ldexp(amax, -s) >= 464.0
    s = torch.where(over, s + 1, s)
    return s.clamp(-127, 127)


def fake_quant_mxfp8(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    x = x.float()
    if not torch.isfinite(x).all():
        raise ValueError("non-finite activation in MXFP8 fake quantization")
    n, k = x.shape
    blocks = x.reshape(n, k // block, block)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    s = mxfp8_scale_exponent(torch.where(amax > 0, amax, torch.ones_like(amax))).to(torch.int32)
    q = torch.ldexp(blocks, -s).to(torch.float8_e4m3fn).float()
    out = torch.ldexp(q, s)
    out = torch.where(amax > 0, out, torch.zeros_like(out))
    return out.reshape(n, k)
