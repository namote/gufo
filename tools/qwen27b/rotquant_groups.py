"""Qwen3.8 27B input groups and tensor roles for tools/rotquant.

A group is the set of matrices that read one activation; the converter
rotates a group in every trunk layer or not at all. Signs follow the
upstream prism.hadamard rule: one sign vector per input width K, shared by
all groups and layers with that K. A group instance is one group in one layer.
Groups follow the UD-Q4_K_XL header (hidden 5120); every K is a multiple of
128, and token_embd is a row lookup, so it is not rotated.
"""
from __future__ import annotations

import re

ARCHITECTURE = "qwen35"

# Group name -> full-match tensor-name pattern. `layer` names the instance.
GROUPS = {
    # attn_norm output: DeltaNet attn_qkv/attn_gate and full-attention
    # attn_q/attn_k/attn_v. The DeltaNet ssm_alpha/ssm_beta read the same
    # activation but stay unrotated: upstream prism.hadamard folding does not
    # accept them (llama.cpp 8ab29fae src/llama-model.cpp:2166-2199; PLAN D8).
    "attn_in": r"blk\.(?P<layer>\d+)\.(attn_qkv|attn_gate|attn_q|attn_k|attn_v)\.weight",
    # SSM per-head norm and SiLU gate output.
    "ssm_out_in": r"blk\.(?P<layer>\d+)\.ssm_out\.weight",
    # Attention output after its gate.
    "attn_out_in": r"blk\.(?P<layer>\d+)\.attn_output\.weight",
    # post_attention_norm output.
    "ffn_in": r"blk\.(?P<layer>\d+)\.(ffn_gate|ffn_up)\.weight",
    # SwiGLU output.
    "ffn_down_in": r"blk\.(?P<layer>\d+)\.ffn_down\.weight",
    # output_norm output. The DFlash2 drafter shares this head, so its head
    # path must rotate too once the loader accepts rotated heads.
    "head_in": r"output\.weight",
}



def rotated_layers(kv: dict) -> int:
    """Number of leading blocks whose groups rotate.

    The trailing NextN (MTP) blocks keep their original weights: the 27B
    runtime has no rotation path for them, and their attn_norm input is not
    the trunk activation.
    """
    blocks = kv["qwen35.block_count"]
    nextn = kv.get("qwen35.nextn_predict_layers", 0)
    if not 0 <= nextn < blocks:
        raise ValueError(f"nextn_predict_layers {nextn} does not fit block_count {blocks}")
    return blocks - nextn


# Rotating a head that is tied to the embedding would change the lookup.
# The loader falls back to token_embd when output.weight is absent.
TIED_HEADS = {"head_in": "token_embd.weight"}

# Types accepted by src/models/qwen/weights.cpp SupportsTensorType. Q8_K is
# accepted there for projections but is an activation format that
# llama-quantize cannot target, so recipes cannot select it.
_PROJECTION = {"F32", "BF16", "Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q3_K", "IQ4_NL", "IQ4_XS", "IQ3_S"}
_EMBEDDING = {"F32", "BF16", "Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q3_K", "IQ4_NL", "IQ4_XS", "IQ3_S"}
SUPPORTED_TYPES = {
    "embedding": _EMBEDDING,
    "projection": _PROJECTION,
    "norm": {"F32"},
    "ssm_parameter": {"F32"},
}
# Roles whose type comes from the recipe; other roles keep the source type.
RECIPE_ROLES = ("embedding", "projection")

_PROJECTION_NAMES = re.compile(
    r"output\.weight|blk\.\d+\.(attn_qkv|attn_gate|ssm_alpha|ssm_beta|attn_q|attn_k|attn_v|"
    r"attn_output|ssm_out|ffn_gate|ffn_up|ffn_down)\.weight")
_NORM_NAMES = re.compile(
    r"output_norm\.weight|blk\.\d+\.(attn_norm|ffn_norm|post_attention_norm|attn_q_norm|attn_k_norm|ssm_norm)\.weight")
_SSM_NAMES = re.compile(r"blk\.\d+\.(ssm_a|ssm_conv1d\.weight|ssm_dt\.bias)")


def role(name: str) -> str | None:
    """Loader role of a tensor, or None for tensors the 27B loader ignores."""
    if name == "token_embd.weight":
        return "embedding"
    if _PROJECTION_NAMES.fullmatch(name):
        return "projection"
    if _NORM_NAMES.fullmatch(name):
        return "norm"
    if _SSM_NAMES.fullmatch(name):
        return "ssm_parameter"
    return None
