#!/usr/bin/env python3
"""Convert the official Inkling 2 Mini checkpoint to GGUF (llama.cpp layout).

Three outputs, each in the layout the upstream Gufo engine and llama.cpp
read (tensor names, shapes and metadata keys as in unsloth's
``Inkling-2-Mini-GGUF`` revision 8078d149):

* ``text``:   arch ``inkling2_loop``. BF16 tensors stay BF16, F32 tensors
              stay F32, small BF16 vectors/kernels are widened to F32 where
              llama.cpp keeps them in F32 (exact). NVFP4 experts (layers
              0-19) keep their E2M1 nibbles and E4M3 block scales bit for
              bit, repacked into ggml ``block_nvfp4``, plus the per-expert
              F32 ``ffn_*_exps.scale`` = fl32(amax / denominator). MXFP8
              experts (layers 20-23) keep their E4M3 values and UE8M0
              exponents as stored (``--mxfp8 native``, the default: types
              MXFP8_E4M3 and UE8M0 in ``ffn_*_exps.weight`` / ``.mx_scale``,
              Gufo-only) or are expanded to BF16, which is exact
              (``--mxfp8 bf16``, readable by llama.cpp).
* ``dspark``: ``mtp.safetensors`` as arch ``dflash`` (llama.cpp layout),
              every matrix in the official BF16 (no Q8_0).
* ``mmproj``: the vision tower as a ``clip`` mmproj, BF16 matrices.

Usage::

    python convert.py text   [--mxfp8 native|bf16] [--out .../inkling-2-mini-official-mx8.gguf]
    python convert.py dspark [--out .../dspark-inkling-2-mini-official.gguf]
    python convert.py mmproj [--out .../mmproj-inkling-2-mini-official.gguf]

The exact formulas are in official.py (dequantization) and reference.py
(forward pass) beside this file.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_io import (ARRAY, BOOL, FLOAT32, INT32, STRING, TYPE_ID, UINT32, GGUFWriter)  # noqa: E402
from official import OFFICIAL_DIR, OfficialModel, bf16_bits_to_f32, f32_to_bf16_bits, E4M3  # noqa: E402

OUT_DIR = Path.home() / "projects/models/llm/inkling-2-mini-gufo"
F32, BF16, NVFP4 = TYPE_ID["F32"], TYPE_ID["BF16"], TYPE_ID["NVFP4"]


def log(msg: str):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024
    print(f"[{time.strftime('%H:%M:%S')} rss {rss:.2f}G] {msg}", flush=True)


# ---------------------------------------------------------------------------
# tensor producers


def as_f32(st, name: str, transform: Callable[[np.ndarray], np.ndarray] | None = None):
    """Official BF16/F32 tensor -> F32 numpy (exact), optionally transformed."""
    a = st.float32(name)
    return transform(a) if transform else a


def bf16_raw(st, name: str, transform=None):
    """Official BF16 tensor as raw bf16 bits (no rounding)."""
    info = st.info(name)
    if info.dtype != "BF16":
        raise TypeError(f"{name}: expected BF16, found {info.dtype}")
    a = st.raw(name)
    return transform(a) if transform else a


def ne_of(np_shape) -> tuple[int, ...]:
    return tuple(reversed(np_shape))


class Builder:
    def __init__(self, writer: GGUFWriter):
        self.w = writer
        self.sources: dict[str, list[str]] = {}

    def add(self, gguf_name: str, ggml_type: int, np_shape: tuple[int, ...], produce, sources: list[str]):
        self.w.add_tensor(gguf_name, ne_of(np_shape), ggml_type, produce)
        self.sources[gguf_name] = sources

    def f32(self, gguf_name: str, st, src: str, shape=None, transform=None):
        info = st.info(src)
        shape = shape or info.shape
        self.add(gguf_name, F32, tuple(shape),
                 lambda: [np.ascontiguousarray(as_f32(st, src, transform), dtype=np.float32).reshape(shape)], [src])

    def bf16(self, gguf_name: str, st, src: str, shape=None, transform=None):
        info = st.info(src)
        shape = shape or info.shape
        self.add(gguf_name, BF16, tuple(shape),
                 lambda: [np.ascontiguousarray(bf16_raw(st, src, transform)).reshape(shape)], [src])


# ---------------------------------------------------------------------------
# NVFP4 / MXFP8 experts


def repack_nvfp4_rows(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Official NVFP4 rows -> ggml block_nvfp4 rows (bit-preserving).

    packed: uint8 [rows, cols/2], element 2j in the low nibble of byte j.
    scales: uint8 [rows, cols/16] (float8_e4m3fn bits), one per 16 columns.
    ggml block_nvfp4 (64 values, 36 bytes): d[4] (one UE4M3 scale per 16
    values), then qs[32]; in sub-block s, byte qs[8s + j] holds value j in its
    low nibble and value j + 8 in its high nibble.
    """
    if np.any(scales & 0x80) or np.any(scales == 0x7F):
        raise ValueError("NVFP4 block scales must be finite and non-negative")
    rows, nblk = scales.shape
    nib = np.stack([packed & 0x0F, packed >> 4], axis=-1).reshape(rows, nblk, 16)
    qs = (nib[:, :, :8] | (nib[:, :, 8:] << 4)).astype(np.uint8)
    nsup = nblk // 4
    blocks = np.concatenate([scales.reshape(rows, nsup, 4), qs.reshape(rows, nsup, 32)], axis=-1)
    return blocks.reshape(rows, nsup * 36)


def nvfp4_expert_tensor(st, prefix: str, w13: bool, n_exp: int) -> Callable[[], Iterator[np.ndarray]]:
    def produce():
        for e in range(n_exp):
            q = st.raw_rows(prefix, e)
            s = st.raw_rows(prefix + "_scale", e)
            if w13:  # rows interleaved (even = gate, odd = up) -> [gate; up]
                yield repack_nvfp4_rows(q[0::2], s[0::2])
                yield repack_nvfp4_rows(q[1::2], s[1::2])
            else:
                yield repack_nvfp4_rows(q, s)
    return produce


def mxfp8_expert_bf16(st, prefix: str, w13: bool, n_exp: int) -> Callable[[], Iterator[np.ndarray]]:
    def produce():
        for e in range(n_exp):
            q = st.raw_rows(prefix, e)
            s = st.raw_rows(prefix + "_scale", e)
            if np.any(s == 255):
                raise ValueError(f"{prefix}: UE8M0 255 (NaN) scale")
            v = E4M3[q].reshape(q.shape[0], s.shape[1], 32)
            if np.isnan(v).any():
                raise ValueError(f"{prefix}: E4M3 NaN")
            v = (v * np.ldexp(np.float32(1), s.astype(np.int32) - 127).astype(np.float32)[..., None]).reshape(q.shape)
            bits = v.view(np.uint32)
            if np.any(bits & 0xFFFF):
                raise ValueError(f"{prefix} expert {e}: MXFP8 value not exactly representable in BF16")
            b = (bits >> 16).astype(np.uint16)
            if w13:
                yield np.ascontiguousarray(b[0::2])
                yield np.ascontiguousarray(b[1::2])
            else:
                yield b
    return produce


# UE8M0 exponents the engine decodes exactly (every E4M3 code times 2^(s-127)
# a normal BF16, src/models/inkling2/mxfp8.hpp). The official ones lie inside.
MX_SCALE_MIN, MX_SCALE_MAX = 10, 246
MXFP8_E4M3, UE8M0 = TYPE_ID["MXFP8_E4M3"], TYPE_ID["UE8M0"]


def mxfp8_expert_native(st, prefix: str, w13: bool, n_exp: int, scales: bool) -> Callable[[], Iterator[np.ndarray]]:
    """Official MXFP8 expert bytes as stored: the E4M3 values (``scales`` False,
    one byte per value) or the UE8M0 exponents (one byte per 32 values), rows
    de-interleaved to [gate; up] for w13, like the BF16 expansion."""
    def produce():
        for e in range(n_exp):
            q = st.raw_rows(prefix, e)
            s = st.raw_rows(prefix + "_scale", e)
            if q.dtype != np.uint8 or s.dtype != np.uint8 or q.shape[1] != 32 * s.shape[1]:
                raise ValueError(f"{prefix}: unexpected MXFP8 layout {q.dtype}{q.shape} / {s.dtype}{s.shape}")
            if int(s.min()) < MX_SCALE_MIN or int(s.max()) > MX_SCALE_MAX:
                raise ValueError(f"{prefix} expert {e}: UE8M0 {int(s.min())}..{int(s.max())} outside "
                                 f"{MX_SCALE_MIN}..{MX_SCALE_MAX}")
            if np.any((q & 0x7F) == 0x7F):
                raise ValueError(f"{prefix} expert {e}: E4M3 NaN")
            a = s if scales else q
            if w13:  # rows interleaved (even = gate, odd = up) -> [gate; up]
                yield np.ascontiguousarray(a[0::2])
                yield np.ascontiguousarray(a[1::2])
            else:
                yield np.ascontiguousarray(a)
    return produce


# ---------------------------------------------------------------------------
# tokenizer metadata (same procedure as llama.cpp TextModel.get_vocab_base / SpecialVocab)


def add_tokenizer(w: GGUFWriter, official: OfficialModel, mask_token: bool = False):
    from transformers import AutoTokenizer

    d = official.dir
    tc = official.config["text_config"]
    tok = AutoTokenizer.from_pretrained(d)
    n = tc["unpadded_vocab_size"]
    vocab_size = tc["vocab_size"]
    reverse = {i: t for t, i in tok.vocab.items()}
    added = tok.get_added_vocab()
    decoder = tok.added_tokens_decoder
    tokens, types = [], []
    for i in range(vocab_size):
        if i not in reverse:
            tokens.append(f"[PAD{i}]")
            types.append(5)  # UNUSED
            continue
        t = reverse[i]
        if t in added:
            if not decoder[i].normalized:
                t = tok.decode(tok.encode(t, add_special_tokens=False))
            looks = (t.startswith("<|") and t.endswith("|>")) or t in ("<pad>", "<mask>", "<2mass>", "[@BOS@]") or (
                t.startswith("<unused") and t.endswith(">"))
            if decoder[i].special or looks:
                types.append(3)  # CONTROL
            else:
                t = t.replace("▁", " ")
                types.append(4)  # USER_DEFINED
        else:
            types.append(1)  # NORMAL
        tokens.append(t)
    tokens, types = tokens[:n], types[:n]
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    merges = tj["model"]["merges"]
    if merges and isinstance(merges[0], list):
        merges = [" ".join(m) for m in merges]
    tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    eos = official.config["eos_token_id"]
    pad_tok = tcfg.get("pad_token") or json.loads((d / "special_tokens_map.json").read_text())["pad_token"]
    pad_id = tok.convert_tokens_to_ids(pad_tok if isinstance(pad_tok, str) else pad_tok["content"])
    w.add_kv("tokenizer.ggml.model", STRING, "gpt2")
    w.add_kv("tokenizer.ggml.pre", STRING, "inkling2")
    w.add_kv("tokenizer.ggml.tokens", ARRAY, tokens, STRING)
    w.add_kv("tokenizer.ggml.token_type", ARRAY, types, INT32)
    w.add_kv("tokenizer.ggml.merges", ARRAY, merges, STRING)
    w.add_kv("tokenizer.ggml.eos_token_id", UINT32, eos)
    w.add_kv("tokenizer.ggml.eot_token_id", UINT32, eos)
    w.add_kv("tokenizer.ggml.add_bos_token", BOOL, False)
    w.add_kv("tokenizer.ggml.add_eos_token", BOOL, False)
    w.add_kv("tokenizer.ggml.clean_spaces", BOOL, bool(tcfg.get("clean_up_tokenization_spaces", False)))
    w.add_kv("tokenizer.chat_template", STRING, (d / "chat_template.jinja").read_text(encoding="utf-8"))
    w.add_kv("tokenizer.ggml.padding_token_id", UINT32, pad_id)
    if mask_token:
        w.add_kv("tokenizer.ggml.mask_token_id", UINT32, 0)


# ---------------------------------------------------------------------------
# text model


def convert_text(official: OfficialModel, out: Path, mxfp8: str = "native"):
    st = official.main
    c = official.config["text_config"]
    gen = json.loads((official.dir / "generation_config.json").read_text())
    H, NL = c["hidden_size"], c["num_hidden_layers"]
    n_exp, inter = c["n_routed_experts"], c["intermediate_size"]
    loop = c["loop_config"]
    local = set(c["local_layer_ids"])
    A = "inkling2_loop."
    w = GGUFWriter(out)
    w.add_kv("general.architecture", STRING, "inkling2_loop")
    w.add_kv("general.type", STRING, "model")
    w.add_kv("general.name", STRING, "Inkling-2-Mini")
    w.add_kv("general.size_label", STRING, "128x1.8B")
    w.add_kv(A + "block_count", UINT32, NL)
    w.add_kv(A + "context_length", UINT32, c["model_max_length"])
    w.add_kv(A + "embedding_length", UINT32, H)
    w.add_kv(A + "feed_forward_length", UINT32, inter)
    w.add_kv(A + "attention.head_count", ARRAY,
             [c["swa_num_attention_heads"] if i in local else c["num_attention_heads"] for i in range(NL)], INT32)
    w.add_kv(A + "attention.head_count_kv", ARRAY,
             [c["swa_num_key_value_heads"] if i in local else c["num_key_value_heads"] for i in range(NL)], INT32)
    w.add_kv(A + "attention.layer_norm_rms_epsilon", FLOAT32, c["rms_norm_eps"])
    w.add_kv(A + "expert_count", UINT32, n_exp)
    w.add_kv(A + "expert_used_count", UINT32, c["num_experts_per_tok"])
    w.add_kv(A + "attention.key_length", UINT32, c["head_dim"])
    w.add_kv(A + "attention.value_length", UINT32, c["head_dim"])
    w.add_kv("general.file_type", UINT32, 32)  # LLAMA_FTYPE_MOSTLY_BF16, as unsloth's UD-Q8_K_XL
    w.add_kv(A + "loop.count", UINT32, loop["num_passes"])
    w.add_kv(A + "loop.start", UINT32, loop["core_start"])
    w.add_kv(A + "loop.end", UINT32, loop["core_end"])
    w.add_kv(A + "loop.gate_rank", UINT32, loop["gate_rank"])
    w.add_kv(A + "vocab_size", UINT32, c["vocab_size"])
    w.add_kv(A + "vocab_size_unpadded", UINT32, c["unpadded_vocab_size"])
    w.add_kv(A + "expert_feed_forward_length", UINT32, inter)
    w.add_kv(A + "attention.key_length_swa", UINT32, c["swa_head_dim"])
    w.add_kv(A + "attention.value_length_swa", UINT32, c["swa_head_dim"])
    w.add_kv(A + "rope.dimension_count", UINT32, 0)
    w.add_kv(A + "attention.sliding_window", UINT32, c["sliding_window_size"])
    w.add_kv(A + "attention.sliding_window_pattern", ARRAY, [i in local for i in range(NL)], BOOL)
    w.add_kv(A + "shortconv.l_cache", UINT32, c["sconv_kernel_size"])
    w.add_kv(A + "expert_weights_scale", FLOAT32, c["route_scale"])
    w.add_kv(A + "activation.situ_beta", FLOAT32, c["mlp_gate_softcap"])
    w.add_kv(A + "activation.situ_linear_beta", FLOAT32, c["mlp_up_softcap"])
    w.add_kv(A + "attn_res.block_size", UINT32, c["n_layers_per_attn_res_block"])
    w.add_kv(A + "final_logit_softcapping", FLOAT32, c["final_logit_softcapping"])
    w.add_kv(A + "attention.relative_length", UINT32, c["d_rel"])
    w.add_kv(A + "attention.relative_extent", UINT32, c["rel_extent"])
    w.add_kv(A + "attention.qk_clip", FLOAT32, c["qk_l2_clip_threshold"])
    w.add_kv(A + "attention.relative_clip", FLOAT32, c["rel_l2_clip_threshold"])
    w.add_kv(A + "attention.log_scale_floor", UINT32, c["log_scaling_n_floor"])
    w.add_kv(A + "attention.log_scale_alpha", FLOAT32, c["log_scaling_alpha"])
    w.add_kv("general.quantization_version", UINT32, 2)
    add_tokenizer(w, official)
    w.add_kv("general.sampling.temp", FLOAT32, float(gen.get("temperature", 1.0)))
    w.add_kv("general.sampling.top_k", INT32, int(gen.get("top_k", 0)))
    w.add_kv("general.sampling.top_p", FLOAT32, float(gen.get("top_p", 1.0)))
    w.add_kv("general.sampling.min_p", FLOAT32, float(gen.get("min_p", 0.0)))
    w.add_kv("general.basename", STRING, "Inkling-2-Mini")
    w.add_kv(A + "loop.varying", BOOL, bool(loop["is_varloop"]))

    b = Builder(w)
    P = "model.llm."
    squeeze_conv = lambda a: a.reshape(a.shape[0], a.shape[-1])  # [C,1,4] -> [C,4], oldest tap first
    flip_t = lambda a: np.ascontiguousarray(a[::-1].T)  # static_w [4(lag), C] -> [C, 4] oldest first
    b.bf16("token_embd.weight", st, P + "embed.weight")
    b.f32("token_embd_norm.weight", st, P + "embed_norm.weight")
    b.f32("output_res_query.weight", st, P + "attn_res.output_query")
    for i in range(NL):
        L, a, x, o = f"{P}layers.{i}.", f"{P}layers.{i}.attn.", f"{P}layers.{i}.mlp.experts.", f"blk.{i}."
        if i > 0:
            b.f32(o + "attn_res_query.weight", st, f"{P}attn_res.attn_queries.{i - 1}")
        b.f32(o + "ffn_res_query.weight", st, f"{P}attn_res.mlp_queries.{i}")
        b.bf16(o + "attn_q.weight", st, a + "wq_du.weight")
        b.bf16(o + "attn_k.weight", st, a + "wk_dv.weight")
        b.bf16(o + "attn_v.weight", st, a + "wv_dv.weight")
        b.bf16(o + "attn_output.weight", st, a + "wo_ud.weight")
        b.bf16(o + "attn_gate.weight", st, a + "gate_attn.weight")
        b.bf16(o + "attn_rel.weight", st, a + "wr_du.weight")
        b.bf16(o + "attn_sink_proj.weight", st, a + "attn_sink_proj.weight")
        b.f32(o + "attn_q_clip.weight", st, a + "q_l2_clip.scale")
        b.f32(o + "attn_rel_clip.weight", st, a + "rel_l2_clip.scale")
        rel = st.info(a + "rel_logits_proj.proj").shape  # [16, 1024]
        b.f32(o + "attn_rel_bias.weight", st, a + "rel_logits_proj.proj", shape=(rel[1], rel[0]),
              transform=lambda t: np.ascontiguousarray(t.T))
        if i in local:
            b.f32(o + "attn_norm.weight", st, L + "attn_norm.weight")
            for kv in "kv":
                s = st.info(a + f"{kv}_sconv.weight").shape
                b.f32(o + f"attn_{kv}_conv.weight", st, a + f"{kv}_sconv.weight", shape=(s[0], s[2]),
                      transform=squeeze_conv)
        else:
            for n in "qkv":
                b.f32(o + f"attn_{n}_inp_norm.weight", st, L + f"{n}_input_norm.weight")
            for kv in "kv":
                s = st.info(a + f"{kv}_sconv.static_w").shape
                b.f32(o + f"attn_{kv}_conv.weight", st, a + f"{kv}_sconv.static_w", shape=(s[1], s[0]),
                      transform=flip_t)
                b.bf16(o + f"attn_{kv}_conv_proj.weight", st, a + f"{kv}_sconv.weight_proj")
        s = st.info(L + "attn_sconv.weight").shape
        b.f32(o + "attn_post_conv.weight", st, L + "attn_sconv.weight", shape=(s[0], s[2]), transform=squeeze_conv)
        b.f32(o + "ffn_post_conv.weight", st, L + "mlp_sconv.weight", shape=(s[0], s[2]), transform=squeeze_conv)
        b.f32(o + "ffn_norm.weight", st, L + "mlp_norm.weight")
        b.f32(o + "ffn_gate_inp.weight", st, L + "mlp.gate.weight")
        b.f32(o + "exp_probs_b.bias", st, L + "mlp.gate.bias")
        if loop["core_start"] <= i < loop["core_end"]:
            for g, ck in (("q", "attn"), ("k", "k"), ("v", "v"), ("ffn", "mlp")):
                for part, cw in (("down", "down_weight"), ("gain", "gain_weight"), ("forget", "forget_weight")):
                    b.bf16(o + f"loop_{g}_ctrl_{part}.weight", st, L + f"controllers.{ck}.{cw}")
        scheme = official.expert_scheme(i)
        for wname, gname, rows, cols in (("w13", "ffn_gate_up_exps", 2 * inter, H), ("w2", "ffn_down_exps", H, inter)):
            src = x + f"{wname}_weight"
            if scheme == "nvfp4":
                if cols % 64:
                    raise ValueError(f"{src}: {cols} columns are not a multiple of 64")
                b.w.add_tensor(o + gname + ".weight", (cols, rows, n_exp), NVFP4,
                               nvfp4_expert_tensor(st, src, wname == "w13", n_exp))
                b.sources[o + gname + ".weight"] = [src, src + "_scale"]
                factor = official.expert_factor(i, wname)
                if not np.isfinite(factor).all() or (factor <= 0).any():
                    raise ValueError(f"{src}: bad per-expert factor")
                b.add(o + gname + ".scale", F32, (n_exp,), lambda f=factor: [f],
                      [src + "_amax", src + "_outer_scale_denominator"])
            elif mxfp8 == "native":
                if cols % 32:
                    raise ValueError(f"{src}: {cols} columns are not a multiple of 32")
                b.w.add_tensor(o + gname + ".weight", (cols, rows, n_exp), MXFP8_E4M3,
                               mxfp8_expert_native(st, src, wname == "w13", n_exp, scales=False))
                b.sources[o + gname + ".weight"] = [src, src + "_scale"]
                b.w.add_tensor(o + gname + ".mx_scale", (cols // 32, rows, n_exp), UE8M0,
                               mxfp8_expert_native(st, src, wname == "w13", n_exp, scales=True))
                b.sources[o + gname + ".mx_scale"] = [src + "_scale"]
            else:
                b.w.add_tensor(o + gname + ".weight", (cols, rows, n_exp), BF16,
                               mxfp8_expert_bf16(st, src, wname == "w13", n_exp))
                b.sources[o + gname + ".weight"] = [src, src + "_scale"]
    # cross-pass message queries -> per core layer [4, H] = (q, k, v, ffn)
    qsrc, kvsrc = P + "middle_cycle_cross_pass_queries", P + "middle_cycle_cross_pass_kv_queries"
    for j in range(loop["core_end"] - loop["core_start"]):
        def mq(j=j):
            q, kv = st.float32(qsrc), st.float32(kvsrc)
            return [np.ascontiguousarray(np.stack([q[2 * j], kv[2 * j], kv[2 * j + 1], q[2 * j + 1]]))]
        b.add(f"blk.{loop['core_start'] + j}.loop_msg_query.weight", F32, (4, H), mq, [qsrc, kvsrc])
    b.f32("output_norm.weight", st, P + "norm.weight")
    b.bf16("output.weight", st, P + "unembed.weight")

    # every official text tensor must be consumed
    used = {s for v in b.sources.values() for s in v}
    text = {k for k in st.tensors if k.startswith(P)}
    missing = sorted(text - used)
    if missing:
        raise RuntimeError(f"unconverted official tensors: {missing[:10]} ... ({len(missing)})")
    w.write(log=log)
    return b.sources


# ---------------------------------------------------------------------------
# DSpark drafter


def convert_dspark(official: OfficialModel, out: Path):
    import torch

    st, mt = official.main, official.mtp
    c = official.config["text_config"]
    m = official.config["mtp_config"]
    n = m["num_hidden_layers"]
    n_vocab = c["unpadded_vocab_size"]
    loop = c["loop_config"]
    n_visits = c["num_hidden_layers"] + (loop["num_passes"] - 1) * (loop["core_end"] - loop["core_start"])
    targets = m["target_layer_ids"]
    if targets != sorted(set(targets)) or targets[-1] != n_visits or m["markov_head_type"] != "rnn_hidden":
        raise ValueError(f"unsupported mtp_config {m}")
    A = "dflash."
    w = GGUFWriter(out)
    w.add_kv("general.architecture", STRING, "dflash")
    w.add_kv("general.type", STRING, "model")
    w.add_kv("general.sampling.temp", FLOAT32, 1.0)
    w.add_kv("general.name", STRING, "Inkling-2-Mini-DSpark")
    w.add_kv("general.size_label", STRING, "368M")
    w.add_kv(A + "block_count", UINT32, n)
    w.add_kv(A + "context_length", UINT32, m["max_position_embeddings"])
    w.add_kv(A + "embedding_length", UINT32, m["hidden_size"])
    w.add_kv(A + "feed_forward_length", UINT32, m["intermediate_size"])
    w.add_kv(A + "attention.head_count", UINT32, m["num_attention_heads"])
    w.add_kv(A + "attention.head_count_kv", UINT32, m["num_key_value_heads"])
    w.add_kv(A + "attention.key_length", UINT32, m["head_dim"])
    w.add_kv(A + "attention.value_length", UINT32, m["head_dim"])
    w.add_kv(A + "rope.dimension_count", UINT32, m["head_dim"])
    w.add_kv(A + "rope.freq_base", FLOAT32, float(m["rope_theta"]))
    w.add_kv(A + "attention.layer_norm_rms_epsilon", FLOAT32, m["rms_norm_eps"])
    # llama.cpp n_swa: the block sees W positions before the anchor
    w.add_kv(A + "attention.sliding_window", UINT32, m["sliding_window_size"] + 1)
    w.add_kv(A + "attention.sliding_window_pattern", ARRAY, [i in m["local_layer_ids"] for i in range(n)], BOOL)
    w.add_kv(A + "final_logit_softcapping", FLOAT32, c["final_logit_softcapping"])
    w.add_kv(A + "block_size", UINT32, m["block_size"])
    w.add_kv(A + "target_layers", ARRAY, targets, INT32)
    w.add_kv(A + "sample_from_anchor", BOOL, False)
    w.add_kv(A + "has_confidence_head", BOOL, False)
    w.add_kv(A + "has_markov_context", BOOL, True)
    add_tokenizer(w, official, mask_token=True)
    w.add_kv("general.quantization_version", UINT32, 2)
    w.add_kv("general.file_type", UINT32, 32)

    b = Builder(w)
    H = m["hidden_size"]
    b.f32("joint_proj.bias", mt, "markov_head.rnn_proj.bias")
    b.bf16("joint_proj.weight", mt, "markov_head.rnn_proj.weight")
    fuse = torch.from_numpy(mt.float32("fuse_weight").copy())
    if tuple(fuse.shape) != (n + 1, len(targets)):
        raise ValueError(f"fuse_weight shape {tuple(fuse.shape)}")
    alpha = torch.softmax(fuse.float(), dim=-1).numpy()  # llama.cpp conversion/inkling2.py:541-545
    b.add("markov_ctx_mix.weight", F32, (len(targets),), lambda: [alpha[-1].copy()], ["fuse_weight"])
    b.f32("markov_ctx_norm.weight", mt, "markov_head.dflare_norm.weight")
    b.bf16("markov_w1.weight", mt, "markov_head.markov_w1.weight", shape=(n_vocab, 256),
           transform=lambda a: np.ascontiguousarray(a[:n_vocab]))

    # markov_w2 = unembed[:n_vocab] @ hidden_out, in float64 like llama.cpp / vLLM,
    # then float64 -> float32 -> bf16 (llama.cpp writes it via a float32 tensor).
    def fold(kind: str):
        U = bf16_bits_to_f32(st.raw("model.llm.unembed.weight")[:n_vocab])
        if kind == "w":
            Wo = mt.float32("markov_head.hidden_out.weight").astype(np.float64)  # [2304, 256]
            out = np.empty((n_vocab, Wo.shape[1]), dtype=np.uint16)
            for r in range(0, n_vocab, 4096):
                out[r:r + 4096] = f32_to_bf16_bits((U[r:r + 4096].astype(np.float64) @ Wo).astype(np.float32))
            return [out]
        bo = mt.float32("markov_head.hidden_out.bias").astype(np.float64)
        return [np.concatenate([(U[r:r + 4096].astype(np.float64) @ bo).astype(np.float32)
                                for r in range(0, n_vocab, 4096)])]
    b.add("markov_w2.bias", F32, (n_vocab,), lambda: fold("b"), ["model.llm.unembed.weight", "markov_head.hidden_out.bias"])
    b.add("markov_w2.weight", BF16, (n_vocab, 256), lambda: fold("w"),
          ["model.llm.unembed.weight", "markov_head.hidden_out.weight"])
    bs = m["block_size"]
    b.add("mask_embd.weight", F32, (bs - 1, H),
          lambda: [np.ascontiguousarray(np.broadcast_to(mt.float32("mask_embed"), (bs - 1, H)))], ["mask_embed"])
    b.f32("output_norm.weight", mt, "norm.weight")
    b.f32("token_embd_norm.weight", st, "model.llm.embed_norm.weight")
    for i in range(n):
        L, o = f"layers.{i}.", f"blk.{i}."
        b.bf16(o + "attn_k.weight", mt, L + "self_attn.k_proj.weight")
        b.bf16(o + "attn_k_ctx.weight", mt, L + "self_attn.k_proj_ctx.weight")
        b.f32(o + "attn_k_ctx_norm.weight", mt, L + "self_attn.k_norm_ctx.weight")
        b.f32(o + "attn_k_norm.weight", mt, L + "self_attn.k_norm.weight")
        b.f32(o + "attn_norm.weight", mt, L + "input_layernorm.weight")
        b.bf16(o + "attn_output.weight", mt, L + "self_attn.o_proj.weight")
        b.bf16(o + "attn_q.weight", mt, L + "self_attn.q_proj.weight")
        b.f32(o + "attn_q_norm.weight", mt, L + "self_attn.q_norm.weight")
        b.bf16(o + "attn_v.weight", mt, L + "self_attn.v_proj.weight")
        b.bf16(o + "attn_v_ctx.weight", mt, L + "self_attn.v_proj_ctx.weight")
        b.add(o + "ctx_mix.weight", F32, (len(targets),), lambda i=i: [alpha[i].copy()], ["fuse_weight"])
        b.f32(o + "ctx_norm.weight", mt, L + "dflare_norm.weight")
        b.bf16(o + "ffn_down.weight", mt, L + "mlp.down_proj.weight")
        b.bf16(o + "ffn_gate.weight", mt, L + "mlp.gate_proj.weight")
        b.f32(o + "ffn_norm.weight", mt, L + "post_attention_layernorm.weight")
        b.bf16(o + "ffn_up.weight", mt, L + "mlp.up_proj.weight")
    used = {s for v in b.sources.values() for s in v}
    missing = sorted(set(mt.tensors) - used)
    if missing:
        raise RuntimeError(f"unconverted MTP tensors: {missing}")
    w.write(log=log)
    return b.sources


# ---------------------------------------------------------------------------
# vision tower


def convert_mmproj(official: OfficialModel, out: Path):
    st = official.main
    v = official.config["vision_config"]
    proc = json.loads((official.dir / "processor_config.json").read_text())["image_processor"]
    H, nl, ps = v["hidden_size"], v["num_hidden_layers"], v["native_patch_size"]
    w = GGUFWriter(out)
    w.add_kv("general.architecture", STRING, "clip")
    w.add_kv("general.type", STRING, "mmproj")
    w.add_kv("general.name", STRING, "Inkling-2-Mini")
    w.add_kv("general.size_label", STRING, "318M")
    w.add_kv("general.file_type", UINT32, 32)
    w.add_kv("clip.has_vision_encoder", BOOL, True)
    w.add_kv("clip.vision.projection_dim", UINT32, v["text_hidden_size"])
    w.add_kv("clip.vision.image_size", UINT32, v["posemb_grid_size"] * ps)
    w.add_kv("clip.vision.patch_size", UINT32, ps)
    w.add_kv("clip.vision.embedding_length", UINT32, H)
    w.add_kv("clip.vision.feed_forward_length", UINT32, int(H * v["mlp_ratio"]))
    w.add_kv("clip.vision.block_count", UINT32, nl)
    w.add_kv("clip.vision.attention.head_count", UINT32, v["num_attention_heads"])
    w.add_kv("clip.vision.image_mean", ARRAY, [float(x) for x in proc["image_mean"]], FLOAT32)
    w.add_kv("clip.vision.image_std", ARRAY, [float(x) for x in proc["image_std"]], FLOAT32)
    w.add_kv("clip.vision.projector_type", STRING, "inkling2v")
    w.add_kv("clip.vision.attention.layer_norm_epsilon", FLOAT32, v["layer_norm_eps"])
    w.add_kv("clip.vision.spatial_merge_size", UINT32, v["adapter_merge_size"])
    w.add_kv("general.quantization_version", UINT32, 2)

    b = Builder(w)
    E = "model.visual.backbone.embeddings."
    b.f32("v.class_embd", st, E + "class_embedding")
    b.f32("v.class_position_embd.weight", st, E + "cls_position_embedding")
    # linear patch embedding over HWC patches -> conv2d weight [out, C, kh, kw]
    b.f32("v.patch_embd.weight", st, E + "patch_embedding.weight", shape=(H, 3, ps, ps),
          transform=lambda a: np.ascontiguousarray(a.reshape(H, ps, ps, 3).transpose(0, 3, 1, 2)))
    b.f32("v.position_embd.weight", st, E + "position_embedding")
    for i in range(nl):
        L, o = f"model.visual.backbone.layers.{i}.", f"v.blk.{i}."
        for p in ("weight", "bias"):
            b.f32(o + f"ln1.{p}", st, L + f"ln_1.{p}")
            b.f32(o + f"ln2.{p}", st, L + f"ln_2.{p}")
        b.f32(o + "ls1.weight", st, L + "ls_1.gamma")
        b.f32(o + "ls2.weight", st, L + "ls_2.gamma")
        for g, s in (("ffn_up", "mlp.c_fc"), ("ffn_down", "mlp.c_proj"), ("attn_k", "self_attn.k_proj"),
                     ("attn_out", "self_attn.out_proj"), ("attn_q", "self_attn.q_proj"), ("attn_v", "self_attn.v_proj")):
            b.f32(o + f"{g}.bias", st, L + f"{s}.bias")
            b.bf16(o + f"{g}.weight", st, L + f"{s}.weight")
    b.f32("v.pre_ln.bias", st, "model.visual.backbone.ln_pre.bias")
    b.f32("v.pre_ln.weight", st, "model.visual.backbone.ln_pre.weight")
    b.bf16("mm.1.weight", st, "model.visual.proj_in.weight")
    b.bf16("mm.2.weight", st, "model.visual.proj_out.weight")
    used = {s for vv in b.sources.values() for s in vv}
    missing = sorted(k for k in st.tensors if k.startswith("model.visual.") and k not in used)
    if missing:
        raise RuntimeError(f"unconverted vision tensors: {missing}")
    w.write(log=log)
    return b.sources


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["text", "dspark", "mmproj"])
    ap.add_argument("--official", type=Path, default=OFFICIAL_DIR)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--mxfp8", choices=["native", "bf16"], default="native",
                    help="text: store the layer 20-23 MXFP8 experts as they are (E4M3 values + UE8M0 "
                         "exponents, Gufo-only types) or expanded to BF16 (llama.cpp-readable)")
    args = ap.parse_args()
    default = {"text": "inkling-2-mini-official-mx8.gguf" if args.mxfp8 == "native"
               else "inkling-2-mini-official.gguf",
               "dspark": "dspark-inkling-2-mini-official.gguf",
               "mmproj": "mmproj-inkling-2-mini-official.gguf"}[args.what]
    out = args.out or OUT_DIR / default
    out.parent.mkdir(parents=True, exist_ok=True)
    official = OfficialModel(args.official)
    t0 = time.time()
    if args.what == "text":
        sources = convert_text(official, out, args.mxfp8)
    else:
        sources = {"dspark": convert_dspark, "mmproj": convert_mmproj}[args.what](official, out)
    (out.with_suffix(".sources.json")).write_text(json.dumps(sources, indent=0))
    log(f"wrote {out} ({out.stat().st_size} bytes) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
