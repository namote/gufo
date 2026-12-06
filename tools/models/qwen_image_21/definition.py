"""Matched-input CPU F32 equations for a joint text/image diffusion block."""

import torch
import torch.nn.functional as F


def rotary(x, gain, phases):
    """RMS followed by rotation of adjacent channels in each head."""
    rows = x.shape[0]
    x = x.reshape(rows, -1, gain.numel())
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * gain
    even, odd = x[..., ::2], x[..., 1::2]
    cosine, sine = phases.cos()[:, None], phases.sin()[:, None]
    return torch.stack((even * cosine - odd * sine,
                        odd * cosine + even * sine), dim=-1).flatten(-2)


def phases_from_positions(positions):
    bands = []
    for axis, pairs in enumerate((8, 28, 28)):
        frequencies = 10000.0 ** (-torch.arange(pairs, dtype=torch.float32) / pairs)
        bands.append(positions[:, axis, None] * frequencies)
    return torch.cat(bands, dim=1)


def diffusion_block(x, modulation, layer, phases, prefix, limits, cached):
    """Weights come from the checkpoint. The prefix KV belongs to step zero."""
    width = x.shape[-1]
    scale1, gate1, scale2, gate2 = modulation.reshape(2, 4, width).unbind(1)
    group = (torch.arange(x.shape[0]) < prefix).long()

    def linear(x, module):
        return F.linear(x, module.weight, module.bias)

    def normalized(x, scale):
        return F.layer_norm(x, (width,), eps=1e-6) * (1 + scale[group])

    h = normalized(x, scale1)
    attn = layer.attn
    dim = attn.norm_q.weight.numel()
    q = rotary(linear(h, attn.to_q), attn.norm_q.weight, phases)
    k = rotary(linear(h, attn.to_k), attn.norm_k.weight, phases)
    v = linear(h, attn.to_v).reshape_as(k)
    if cached is None:
        retained = k[:prefix].clone(), v[:prefix].clone()
    else:
        retained = cached
        k = torch.cat((cached[0], k))
        v = torch.cat((cached[1], v))
    score = q.transpose(0, 1) @ k.permute(1, 2, 0) * dim**-0.5
    if limits is not None:
        score.masked_fill_(torch.arange(k.shape[0])[None, :] >= limits[:, None], -torch.inf)
    context = (score.softmax(-1) @ v.transpose(0, 1)).transpose(0, 1).reshape_as(x)
    x = x + gate1[group].tanh() * linear(context, attn.to_out[0])
    h = normalized(x, scale2)
    mlp = layer.img_mlp
    h = F.silu(linear(h, mlp.gate_layer)) * linear(h, mlp.proj)
    return x + gate2[group].tanh() * linear(h, mlp.out), retained
