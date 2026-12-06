"""CPU-only analytic cases for the matched diffusion-block reference."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/models/qwen_image_21"))
from definition import diffusion_block, phases_from_positions, rotary


class DefinitionTest(unittest.TestCase):
    def test_axis_pairs(self):
        phases = phases_from_positions(torch.tensor([[1, 2, -3]]))
        torch.testing.assert_close(phases[0, [0, 8, 36]], torch.tensor([1., 2., -3.]))
        x = torch.tensor([[1., 0., 0., 1.]])
        out = rotary(x, torch.ones(4), torch.tensor([[torch.pi/2, 0.]]))
        expected = torch.tensor([[[0., 1., 0., 1.]]]) / (0.5 + 1e-6)**0.5
        torch.testing.assert_close(out, expected)

    def test_causal_prefix_and_reuse(self):
        ident = SimpleNamespace(weight=torch.eye(4), bias=None)
        zero = SimpleNamespace(weight=torch.zeros(4, 4), bias=None)
        gain = SimpleNamespace(weight=torch.ones(4))
        attn = SimpleNamespace(to_q=zero, to_k=zero, to_v=ident,
                               norm_q=gain, norm_k=gain, to_out=[ident])
        layer = SimpleNamespace(attn=attn, img_mlp=SimpleNamespace(
            gate_layer=zero, proj=zero, out=zero))
        x = torch.tensor([[1., -1., 1., -1.], [-1., 1., -1., 1.]])
        mod = torch.zeros(2, 4, 4)
        mod[:, 1] = torch.atanh(torch.tensor(.5))
        phase = torch.zeros(2, 2)
        actual, cache = diffusion_block(x, mod, layer, phase, 1, torch.tensor([1, 2]), None)
        unit = x / (1. + 1e-6)**0.5
        torch.testing.assert_close(actual[0], x[0] + .5 * unit[0])
        torch.testing.assert_close(actual[1], x[1])
        next_state, _ = diffusion_block(x[1:], mod, layer, phase[1:], 0, None, cache)
        torch.testing.assert_close(next_state, actual[1:])


if __name__ == "__main__":
    unittest.main()
