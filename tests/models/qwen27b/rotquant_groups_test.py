#!/usr/bin/env python3
"""The Qwen3.8 27B rotation group table matches the plan and the loader.

Run with NumPy: python3 -I tests/models/qwen27b/rotquant_groups_test.py
"""
from pathlib import Path
import re
import sys
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

from rotquant import prism  # noqa: E402
from rotquant.plan import PlanError, load_groups  # noqa: E402

GROUPS = load_groups("qwen27b")


def layer_names(layer: int, attention: bool) -> list:
    p = f"blk.{layer}."
    names = [p + n for n in ("attn_norm.weight", "post_attention_norm.weight", "ffn_gate.weight",
                             "ffn_up.weight", "ffn_down.weight")]
    if attention:
        names += [p + n for n in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                  "attn_q_norm.weight", "attn_k_norm.weight")]
    else:
        names += [p + n for n in ("attn_qkv.weight", "attn_gate.weight", "ssm_alpha.weight",
                                  "ssm_beta.weight", "ssm_out.weight", "ssm_a", "ssm_conv1d.weight",
                                  "ssm_dt.bias", "ssm_norm.weight")]
    return names


class GroupTableTest(unittest.TestCase):
    def test_plan_table(self):
        expected = {
            "attn_in": {"attn_qkv", "attn_gate", "attn_q", "attn_k", "attn_v"},
            "ssm_out_in": {"ssm_out"},
            "attn_out_in": {"attn_output"},
            "ffn_in": {"ffn_gate", "ffn_up"},
            "ffn_down_in": {"ffn_down"},
        }
        self.assertEqual(GROUPS.architecture, "qwen35")
        self.assertEqual(GROUPS.names, ("attn_in", "ssm_out_in", "attn_out_in", "ffn_in",
                                        "ffn_down_in", "head_in"))
        names = ["token_embd.weight", "output_norm.weight", "output.weight"]
        for layer in range(64):
            names += layer_names(layer, attention=layer % 4 == 3)
        seen = {}
        for name in names:
            group, instance = GROUPS.instance(name)
            role = GROUPS.role(name)
            self.assertIsNotNone(role, name)
            if group is None:
                # Only the DeltaNet ssm_alpha/ssm_beta projections stay unrotated
                # (upstream prism.hadamard cannot fold them; PLAN D8).
                if role == "projection":
                    self.assertRegex(name, r"^blk\.\d+\.ssm_(alpha|beta)\.weight$")
                continue
            # Every grouped tensor is a kind the upstream loader folds.
            self.assertTrue(prism.FOLDABLE.fullmatch(name), name)
            self.assertEqual(role, "projection", name)
            if group == "head_in":
                self.assertEqual((name, instance), ("output.weight", "head_in"))
                continue
            layer, short = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", name).groups()
            self.assertIn(short, expected[group], name)
            self.assertEqual(instance, f"{group}:{layer}")
            seen.setdefault(group, set()).add(short)
        self.assertEqual(seen, expected)
        self.assertEqual(GROUPS.instance("token_embd.weight"), (None, None))
        self.assertEqual(GROUPS.tied_heads, {"head_in": "token_embd.weight"})
        self.assertEqual(GROUPS.role("blk.3.ssm_conv1d.weight"), "ssm_parameter")
        self.assertEqual(GROUPS.role("blk.3.ffn_norm.weight"), "norm")
        self.assertIsNone(GROUPS.role("blk.0.attn_qkv.weight.rot"))

    def test_nextn_block_is_not_grouped(self):
        # The released file: 64 trunk blocks plus one NextN (MTP) block.
        bound = GROUPS.for_model({"qwen35.block_count": 65, "qwen35.nextn_predict_layers": 1})
        self.assertEqual(bound.layer_limit, 64)
        self.assertEqual(bound.instance("blk.63.attn_q.weight"), ("attn_in", "attn_in:63"))
        for name in ("blk.64.attn_q.weight", "blk.64.ffn_down.weight", "blk.64.attn_output.weight"):
            self.assertEqual(bound.instance(name), (None, None), name)
            self.assertEqual(bound.role(name), "projection", name)
        self.assertEqual(bound.instance("output.weight"), ("head_in", "head_in"))
        self.assertEqual(GROUPS.for_model({"qwen35.block_count": 64}).layer_limit, 64)
        for kv in ({}, {"qwen35.block_count": 1, "qwen35.nextn_predict_layers": 1}):
            with self.subTest(kv=kv), self.assertRaisesRegex(PlanError, "rotated block range"):
                GROUPS.for_model(kv)

    def test_supported_types_follow_the_loader(self):
        source = (ROOT / "src/core/weights/encoding.hpp").read_text()
        block_dot = (ROOT / "src/core/quant/ggml_gemm.hpp").read_text()
        packed = set(re.findall(r"case core::GgmlType::k(\w+):", block_dot))
        native = re.search(r"case UploadRole::kBlockDot:\s*return (.*?);", source, re.S).group(1)
        self.assertIn("quant::SupportsBlockDot(type)", native)
        formats = packed | set(re.findall(r"GgmlType::k(\w+)", native))
        # Rotation recipes cover the production quantization formats. The
        # shared kernels additionally read the Q5 legacy and Q8_K layouts.
        for role in ("embedding", "projection"):
            self.assertEqual(formats, GROUPS.supported[role] | {"Q5_0", "Q5_1", "Q8_K"})
        vector = re.search(r"case UploadRole::kFloatVector:\s*return (.*?);", source, re.S).group(1)
        self.assertEqual(set(re.findall(r"GgmlType::k(\w+)", vector)), GROUPS.supported["norm"])
        self.assertEqual(GROUPS.supported["ssm_parameter"], {"F32"})


if __name__ == "__main__":
    unittest.main()
