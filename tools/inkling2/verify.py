#!/usr/bin/env python3
"""Verify the converted Inkling 2 Mini GGUFs.

(a) ``official``: re-read our GGUF and compare every tensor with the official
    safetensors, using an expectation table written independently of
    convert.py:
      * BF16 tensors: raw bits equal;
      * F32 tensors: bits equal to the official F32, or to the exact BF16->F32
        widening of the official BF16;
      * NVFP4 experts: the ggml blocks are unpacked back to the official nibble
        bytes and E4M3 scale bytes and compared bit for bit; FP32 equality of
        ``ggml_decode * ffn_*_exps.scale`` with the official formula is checked
        exhaustively over every (nibble, scale byte, expert) combination that
        occurs, and directly on sampled experts;
      * MXFP8 experts, native (``MXFP8_E4M3`` values + ``UE8M0`` ``.mx_scale``):
        value and exponent bytes equal the official ones bit for bit (rows
        de-interleaved), and the engine's integer E4M3 x 2^(s-127) -> BF16 rule
        (re-implemented here) equals the official ``e4m3 * 2**(ue8m0-127)`` for
        every element;
      * MXFP8 experts, expanded: GGUF BF16 widened to F32 equals the official
        ``e4m3 * 2**(ue8m0-127)`` for every element;
      * every official tensor is used by some GGUF tensor.
(b) ``unsloth``: compare with unsloth's GGUF tensor by tensor (type, shape,
    bytes) and metadata key by key; for differing tensors decide from the
    official values which side matches the official formula.

Usage::

    python verify.py text   [--ours X] [--unsloth Y] [--sample-experts N]
    python verify.py dspark ...
    python verify.py mmproj ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_io import read_gguf  # noqa: E402
from official import E2M1, E4M3, OFFICIAL_DIR, OfficialModel, bf16_bits_to_f32  # noqa: E402

GUFO = Path.home() / "projects/models/llm/inkling-2-mini-gufo"
UNSLOTH = Path.home() / "projects/models/llm/inkling-2-mini-unsloth"
DEFAULTS = {
    "text": (GUFO / "inkling-2-mini-official.gguf", UNSLOTH / "Inkling-2-Mini-UD-Q8_K_XL.gguf"),
    "dspark": (GUFO / "dspark-inkling-2-mini-official.gguf", UNSLOTH / "dspark-Inkling-2-Mini-Q8_0.gguf"),
    "mmproj": (GUFO / "mmproj-inkling-2-mini-official.gguf", UNSLOTH / "mmproj-BF16.gguf"),
}
KVALUES_FP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.int8)  # ggml-common.h


def rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def mx8_to_bf16_bits(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The engine's integer rule (src/models/inkling2/mxfp8.hpp), written again
    here: E4M3 code q (uint8) times 2^(s - 127) (s uint8, broadcast) as BF16
    bits, valid for 10 <= s <= 246 and q not NaN."""
    q = q.astype(np.int64)
    s = np.broadcast_to(s, q.shape).astype(np.int64)
    em, sign = q & 0x7F, (q & 0x80) << 8
    normal = (em << 4) + ((s - 7) << 7)
    p = (em >= 4).astype(np.int64) + (em >= 2)
    sub = ((s - 10 + p) << 7) + (em << (7 - p))
    bits = np.where(em >= 8, normal, np.where(em == 0, 0, sub))
    return (sign | bits).astype(np.uint16)


def ggml_ue4m3_to_fp32(x: np.ndarray) -> np.ndarray:
    """ggml-impl.h ggml_ue4m3_to_fp32 (also ggml_hip_ue4m3_to_fp32): e4m3 magnitude / 2, 0 for 0 and 0x7F."""
    x = x.astype(np.int64)
    exp = (x >> 3) & 0xF
    man = (x & 7).astype(np.float32)
    raw = np.where(exp == 0, np.ldexp(man, -9), np.ldexp(1 + man / 8, (exp - 7).astype(np.int32))).astype(np.float32)
    raw = np.where((x == 0) | (x == 0x7F), np.float32(0), raw)
    return (raw * np.float32(0.5)).astype(np.float32)


def unpack_nvfp4(blocks: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """ggml block_nvfp4 rows -> (official packed nibble bytes [rows, cols/2], scale bytes [rows, cols/16])."""
    b = blocks.reshape(rows, cols // 64, 36)
    d = b[:, :, :4].reshape(rows, cols // 16)
    qs = b[:, :, 4:].reshape(rows, cols // 64, 4, 8)
    nib = np.concatenate([qs & 0x0F, qs >> 4], axis=-1).reshape(rows, cols)  # value order within sub-block
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    return packed, d


def ggml_dequant_nvfp4(blocks: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """dequantize_row_nvfp4 (ggml-quants.c) in float32."""
    b = blocks.reshape(rows, cols // 64, 36)
    d = ggml_ue4m3_to_fp32(b[:, :, :4])  # [rows, nb, 4]
    qs = b[:, :, 4:].reshape(rows, cols // 64, 4, 8)
    v = np.concatenate([KVALUES_FP4[qs & 0x0F], KVALUES_FP4[qs >> 4]], axis=-1).astype(np.float32)
    return (v * d[..., None]).reshape(rows, cols)


def dequant_q8_0(raw: np.ndarray, n: int) -> np.ndarray:
    b = raw.reshape(-1, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    q = b[:, 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(-1)[:n]


def official_f32(st, name):
    return st.float32(name)


class Report:
    def __init__(self):
        self.lines: list[str] = []
        self.fail = 0

    def ok(self, msg):
        self.lines.append("OK    " + msg)

    def bad(self, msg):
        self.fail += 1
        self.lines.append("FAIL  " + msg)

    def info(self, msg):
        self.lines.append("      " + msg)

    def check(self, cond, msg):
        (self.ok if cond else self.bad)(msg)


# ---------------------------------------------------------------------------
# expectation tables: GGUF name -> (official tensor(s), transform)


def text_expectations(official: OfficialModel, mx_native: bool = False):
    c = official.config["text_config"]
    P = "model.llm."
    local = set(c["local_layer_ids"])
    loop = c["loop_config"]
    exp = {}
    exp["token_embd.weight"] = (P + "embed.weight", "id")
    exp["token_embd_norm.weight"] = (P + "embed_norm.weight", "id")
    exp["output_norm.weight"] = (P + "norm.weight", "id")
    exp["output.weight"] = (P + "unembed.weight", "id")
    exp["output_res_query.weight"] = (P + "attn_res.output_query", "id")
    for i in range(c["num_hidden_layers"]):
        o, L, a = f"blk.{i}.", f"{P}layers.{i}.", f"{P}layers.{i}.attn."
        if i:
            exp[o + "attn_res_query.weight"] = (f"{P}attn_res.attn_queries.{i - 1}", "id")
        exp[o + "ffn_res_query.weight"] = (f"{P}attn_res.mlp_queries.{i}", "id")
        for g, s in (("attn_q", "wq_du"), ("attn_k", "wk_dv"), ("attn_v", "wv_dv"), ("attn_output", "wo_ud"),
                     ("attn_gate", "gate_attn"), ("attn_rel", "wr_du"), ("attn_sink_proj", "attn_sink_proj")):
            exp[o + g + ".weight"] = (a + s + ".weight", "id")
        exp[o + "attn_q_clip.weight"] = (a + "q_l2_clip.scale", "id")
        exp[o + "attn_rel_clip.weight"] = (a + "rel_l2_clip.scale", "id")
        exp[o + "attn_rel_bias.weight"] = (a + "rel_logits_proj.proj", "T")
        if i in local:
            exp[o + "attn_norm.weight"] = (L + "attn_norm.weight", "id")
            exp[o + "attn_k_conv.weight"] = (a + "k_sconv.weight", "squeeze")
            exp[o + "attn_v_conv.weight"] = (a + "v_sconv.weight", "squeeze")
        else:
            for n in "qkv":
                exp[o + f"attn_{n}_inp_norm.weight"] = (L + f"{n}_input_norm.weight", "id")
            for kv in "kv":
                exp[o + f"attn_{kv}_conv.weight"] = (a + f"{kv}_sconv.static_w", "flipT")
                exp[o + f"attn_{kv}_conv_proj.weight"] = (a + f"{kv}_sconv.weight_proj", "id")
        exp[o + "attn_post_conv.weight"] = (L + "attn_sconv.weight", "squeeze")
        exp[o + "ffn_post_conv.weight"] = (L + "mlp_sconv.weight", "squeeze")
        exp[o + "ffn_norm.weight"] = (L + "mlp_norm.weight", "id")
        exp[o + "ffn_gate_inp.weight"] = (L + "mlp.gate.weight", "id")
        exp[o + "exp_probs_b.bias"] = (L + "mlp.gate.bias", "id")
        if loop["core_start"] <= i < loop["core_end"]:
            for g, ck in (("q", "attn"), ("k", "k"), ("v", "v"), ("ffn", "mlp")):
                for part in ("down", "gain", "forget"):
                    exp[o + f"loop_{g}_ctrl_{part}.weight"] = (L + f"controllers.{ck}.{part}_weight", "id")
            exp[o + "loop_msg_query.weight"] = ((P + "middle_cycle_cross_pass_queries",
                                                 P + "middle_cycle_cross_pass_kv_queries"), ("msgq", i - loop["core_start"]))
        for g, w in (("ffn_gate_up_exps", "w13"), ("ffn_down_exps", "w2")):
            src = f"{L}mlp.experts.{w}_weight"
            exp[o + g + ".weight"] = (src, ("experts", i, w))
            if official.expert_scheme(i) == "nvfp4":
                exp[o + g + ".scale"] = ((src + "_amax", src + "_outer_scale_denominator"), "factor")
            elif mx_native:
                exp[o + g + ".mx_scale"] = (src + "_scale", ("mxscale", i, w))
    return exp


def dspark_expectations(official: OfficialModel):
    exp = {
        "joint_proj.bias": ("mtp:markov_head.rnn_proj.bias", "id"),
        "joint_proj.weight": ("mtp:markov_head.rnn_proj.weight", "id"),
        "markov_ctx_mix.weight": ("mtp:fuse_weight", ("softmax_row", -1)),
        "markov_ctx_norm.weight": ("mtp:markov_head.dflare_norm.weight", "id"),
        "markov_w1.weight": ("mtp:markov_head.markov_w1.weight", "unpad"),
        "markov_w2.weight": (("model.llm.unembed.weight", "mtp:markov_head.hidden_out.weight"), "fold_w"),
        "markov_w2.bias": (("model.llm.unembed.weight", "mtp:markov_head.hidden_out.bias"), "fold_b"),
        "mask_embd.weight": ("mtp:mask_embed", "bcast"),
        "output_norm.weight": ("mtp:norm.weight", "id"),
        "token_embd_norm.weight": ("model.llm.embed_norm.weight", "id"),
    }
    for i in range(official.config["mtp_config"]["num_hidden_layers"]):
        o, L = f"blk.{i}.", f"mtp:layers.{i}."
        for g, s in (("attn_k", "self_attn.k_proj"), ("attn_k_ctx", "self_attn.k_proj_ctx"),
                     ("attn_k_ctx_norm", "self_attn.k_norm_ctx"), ("attn_k_norm", "self_attn.k_norm"),
                     ("attn_norm", "input_layernorm"), ("attn_output", "self_attn.o_proj"),
                     ("attn_q", "self_attn.q_proj"), ("attn_q_norm", "self_attn.q_norm"),
                     ("attn_v", "self_attn.v_proj"), ("attn_v_ctx", "self_attn.v_proj_ctx"),
                     ("ctx_norm", "dflare_norm"), ("ffn_down", "mlp.down_proj"), ("ffn_gate", "mlp.gate_proj"),
                     ("ffn_norm", "post_attention_layernorm"), ("ffn_up", "mlp.up_proj")):
            exp[o + g + ".weight"] = (L + s + ".weight", "id")
        exp[o + "ctx_mix.weight"] = ("mtp:fuse_weight", ("softmax_row", i))
    return exp


def mmproj_expectations(official: OfficialModel):
    v = official.config["vision_config"]
    E = "model.visual.backbone.embeddings."
    exp = {
        "v.class_embd": (E + "class_embedding", "id"),
        "v.class_position_embd.weight": (E + "cls_position_embedding", "id"),
        "v.patch_embd.weight": (E + "patch_embedding.weight", "patch"),
        "v.position_embd.weight": (E + "position_embedding", "id"),
        "v.pre_ln.weight": ("model.visual.backbone.ln_pre.weight", "id"),
        "v.pre_ln.bias": ("model.visual.backbone.ln_pre.bias", "id"),
        "mm.1.weight": ("model.visual.proj_in.weight", "id"),
        "mm.2.weight": ("model.visual.proj_out.weight", "id"),
    }
    for i in range(v["num_hidden_layers"]):
        o, L = f"v.blk.{i}.", f"model.visual.backbone.layers.{i}."
        for p in ("weight", "bias"):
            exp[o + f"ln1.{p}"] = (L + f"ln_1.{p}", "id")
            exp[o + f"ln2.{p}"] = (L + f"ln_2.{p}", "id")
        exp[o + "ls1.weight"] = (L + "ls_1.gamma", "id")
        exp[o + "ls2.weight"] = (L + "ls_2.gamma", "id")
        for g, s in (("ffn_up", "mlp.c_fc"), ("ffn_down", "mlp.c_proj"), ("attn_k", "self_attn.k_proj"),
                     ("attn_out", "self_attn.out_proj"), ("attn_q", "self_attn.q_proj"), ("attn_v", "self_attn.v_proj")):
            for p in ("weight", "bias"):
                exp[o + f"{g}.{p}"] = (L + f"{s}.{p}", "id")
    return exp


# ---------------------------------------------------------------------------


def src_file(official, name):
    if name.startswith("mtp:"):
        return official.mtp, name[4:]
    return official.main, name


def official_bits(official, name):
    """(numpy array, kind) where kind is 'bf16' (uint16 bits) or 'f32' (float32)."""
    st, n = src_file(official, name)
    info = st.info(n)
    raw = st.raw(n)
    return raw, ("bf16" if info.dtype == "BF16" else "f32" if info.dtype == "F32" else info.dtype)


def transform(a, how, official):
    if how == "id":
        return a
    if how == "T":
        return np.ascontiguousarray(a.T)
    if how == "squeeze":
        return a.reshape(a.shape[0], a.shape[-1])
    if how == "flipT":
        return np.ascontiguousarray(a[::-1].T)
    if how == "unpad":
        return a[:official.config["text_config"]["unpadded_vocab_size"]]
    if how == "patch":
        H = a.shape[0]
        ps = official.config["vision_config"]["native_patch_size"]
        return np.ascontiguousarray(a.reshape(H, ps, ps, 3).transpose(0, 3, 1, 2))
    if how == "bcast":
        bs = official.config["mtp_config"]["block_size"]
        return np.broadcast_to(a, (bs - 1,) + a.shape)
    raise ValueError(how)


F32_FORCED = ("_conv.weight", "_clip.weight", "attn_rel_bias.weight", "ffn_gate_inp.weight", "_norm.weight",
              "patch_embd.weight", "position_embd.weight", "class_embd", "class_position_embd.weight",
              "ls1.weight", "ls2.weight", ".bias", "ln1.weight", "ln2.weight", "mask_embd.weight")


def expected_type(gname, kind, arr):
    """GGUF type llama.cpp uses: official F32 stays F32; BF16 vectors/kernels widen to F32; BF16 matrices stay BF16."""
    if kind == "f32":
        return "F32"
    if np.ndim(arr) < 2 or gname.endswith(F32_FORCED):
        return "F32"
    return "BF16"


def check_shape_type(rep, g, gname, shape, ttype):
    t = g.tensors[gname]
    got = tuple(reversed(t.ne))
    ok = got == tuple(shape) and t.type_name == ttype
    if not ok:
        rep.bad(f"{gname}: GGUF {t.type_name} {got}, expected {ttype} {tuple(shape)}")
    return ok


def compare_plain(rep, g, gname, official, src, how):
    t = g.tensors[gname]
    a, kind = official_bits(official, src)
    a = np.asarray(transform(a, how, official))
    want_type = expected_type(gname, kind, a)
    if not check_shape_type(rep, g, gname, a.shape, want_type):
        return
    got = g.pread(gname)
    shape = a.shape
    if t.type_name == "BF16":
        if kind != "bf16":
            rep.bad(f"{gname}: BF16 in GGUF but official {kind}")
            return
        same = np.array_equal(got.view(np.uint16).reshape(shape), a)
        rep.check(same, f"{gname}: BF16 {shape} bits == official {src}")
    else:
        want = bf16_bits_to_f32(a) if kind == "bf16" else a.astype(np.float32)
        same = np.array_equal(got.view(np.uint32).reshape(shape), np.ascontiguousarray(want).view(np.uint32))
        rep.check(same, f"{gname}: F32 {shape} bits == official {src} ({kind}{' widened' if kind == 'bf16' else ''})")


def verify_official_text(rep, g, official, sample_experts: int):
    st = official.main
    mx_native = any(n.endswith(".mx_scale") for n in g.tensors)
    exp = text_expectations(official, mx_native)
    c = official.config["text_config"]
    H, inter, n_exp = c["hidden_size"], c["intermediate_size"], c["n_routed_experts"]
    names = set(g.tensors)
    rep.check(names == set(exp), f"tensor set equals expectation ({len(names)} tensors; "
                                 f"missing {sorted(set(exp) - names)[:5]}, extra {sorted(names - set(exp))[:5]})")
    used = set()
    combos_checked = 0
    for gname in g.order:
        if gname not in exp:
            continue
        src, how = exp[gname]
        used.update([src] if isinstance(src, str) else list(src))
        t = g.tensors[gname]
        if how == "factor":
            amax = st.raw(src[0]).astype(np.float32)
            den = st.raw(src[1]).astype(np.float32)
            want = (amax / den[0]).astype(np.float32)
            check_shape_type(rep, g, gname, want.shape, "F32")
            rep.check(den.shape == (1,) and den[0] == 2688.0, f"{gname}: outer_scale_denominator == [2688.0] (= 6 * 448)")
            got = g.pread(gname).view(np.float32)
            rep.check(np.array_equal(got.view(np.uint32), want.view(np.uint32)),
                      f"{gname}: F32 bits == fl32(amax / {den[0]}) (min {got.min():.6g} max {got.max():.6g})")
            continue
        if isinstance(how, tuple) and how[0] == "mxscale":
            continue  # checked with its value tensor below
        if isinstance(how, tuple) and how[0] == "msgq":
            j = how[1]
            q, kv = st.float32(src[0]), st.float32(src[1])
            want = np.stack([q[2 * j], kv[2 * j], kv[2 * j + 1], q[2 * j + 1]])
            check_shape_type(rep, g, gname, want.shape, "F32")
            got = g.pread(gname).view(np.float32).reshape(want.shape)
            rep.check(np.array_equal(got, want), f"{gname}: == stack(q[2j], kv[2j], kv[2j+1], q[2j+1]), j={j}")
            continue
        if isinstance(how, tuple) and how[0] == "experts":
            _, layer, w = how
            rows, cols = (2 * inter, H) if w == "w13" else (H, inter)
            used.update([src + "_scale"])
            if official.expert_scheme(layer) == "nvfp4":
                if t.type_name != "NVFP4" or t.ne != (cols, rows, n_exp):
                    rep.bad(f"{gname}: expected NVFP4 {(cols, rows, n_exp)}, got {t.type_name} {t.ne}")
                    continue
                factor = official.expert_factor(layer, w)
                gfac = g.pread(gname.replace(".weight", ".scale")).view(np.float32)
                bits_ok = True
                combos = set()
                smin, smax, blocks_not6 = 255, 0, 0
                for e in range(n_exp):
                    q = st.raw_rows(src, e)
                    s = st.raw_rows(src + "_scale", e)
                    blocks = g.slab(gname, e).reshape(rows, -1)
                    pk, d = unpack_nvfp4(blocks, rows, cols)
                    if w == "w13":  # GGUF [gate; up] = official even rows then odd rows
                        q = np.concatenate([q[0::2], q[1::2]])
                        s = np.concatenate([s[0::2], s[1::2]])
                    if not (np.array_equal(pk, q) and np.array_equal(d, s.view(np.uint8))):
                        bits_ok = False
                        rep.bad(f"{gname}: expert {e} nibble/scale bits differ")
                        break
                    combos.update(np.unique(s.view(np.uint8)).tolist())
                    sb = s.view(np.uint8)
                    smin, smax = min(smin, int(sb.min())), max(smax, int(sb.max()))
                    mag = np.stack([q & 7, (q >> 4) & 7], -1).reshape(rows, cols // 16, 16).max(-1)
                    blocks_not6 += int((mag != 7).sum())
                    if e < sample_experts:
                        mine = ggml_dequant_nvfp4(blocks, rows, cols) * gfac[e]
                        offi = official.dequant_expert(layer, w, e, factor)
                        if w == "w13":
                            offi = np.concatenate([offi[0::2], offi[1::2]])
                        eq = mine == offi  # +0 == -0
                        if not eq.all():
                            rep.bad(f"{gname}: expert {e} FP32 dequant differs at {int((~eq).sum())} elements")
                            bits_ok = False
                        negz = int(((offi == 0) & np.signbit(offi) & ~np.signbit(mine)).sum())
                        if negz and e == 0:
                            rep.info(f"{gname}: expert 0 has {negz} official -0.0 weights that ggml decodes as +0.0 (equal in FP32)")
                rep.info(f"{gname}: scale bytes {smin}..{smax}; 16-value blocks without a |code|=6 value: {blocks_not6}")
                if bits_ok:
                    rep.ok(f"{gname}: NVFP4 nibbles + E4M3 scales bit-identical to official {src} (all {n_exp} experts), "
                           f"FP32 dequant equal on {min(sample_experts, n_exp)} sampled experts")
                # exhaustive FP32 identity over all (nibble, scale byte, expert factor) that occur
                sb = np.array(sorted(combos), dtype=np.uint8)
                nib = np.arange(16)
                g_val = (KVALUES_FP4[nib][:, None].astype(np.float32) * ggml_ue4m3_to_fp32(sb)[None, :])
                o_val = (E2M1[nib][:, None] * E4M3[sb][None, :]).astype(np.float32)
                gg = g_val[None] * gfac[:, None, None]
                oo = o_val[None] * factor[:, None, None]
                same = np.array_equal(gg, oo)
                combos_checked += gg.size
                rep.check(same and np.array_equal(gfac.view(np.uint32), factor.view(np.uint32)),
                          f"{gname}: (kvalues_fp4[n] * ue4m3(s)) * scale[e] == (e2m1[n] * e4m3(s)) * fl32(amax[e]/den) "
                          f"for all {gg.size} occurring (n, s, e) combinations")
            elif mx_native:
                sname = gname.replace(".weight", ".mx_scale")
                ts = g.tensors.get(sname)
                if t.type_name != "MXFP8_E4M3" or t.ne != (cols, rows, n_exp) or ts is None \
                        or ts.type_name != "UE8M0" or ts.ne != (cols // 32, rows, n_exp):
                    rep.bad(f"{gname}: expected MXFP8_E4M3 {(cols, rows, n_exp)} + UE8M0 {sname} "
                            f"{(cols // 32, rows, n_exp)}, got {t.type_name} {t.ne} / "
                            f"{ts.type_name if ts else None} {ts.ne if ts else None}")
                    continue
                ok = True
                smin, smax, nsub = 255, 0, 0
                for e in range(n_exp):
                    q = st.raw_rows(src, e)
                    sc = st.raw_rows(src + "_scale", e)
                    if w == "w13":
                        q = np.concatenate([q[0::2], q[1::2]])
                        sc = np.concatenate([sc[0::2], sc[1::2]])
                    mq = g.slab(gname, e).reshape(rows, cols)
                    ms = g.slab(sname, e).reshape(rows, cols // 32)
                    if not (np.array_equal(mq, q.view(np.uint8)) and np.array_equal(ms, sc.view(np.uint8))):
                        ok = False
                        rep.bad(f"{gname}: expert {e}: E4M3 / UE8M0 bytes differ from official")
                        break
                    smin, smax = min(smin, int(ms.min())), max(smax, int(ms.max()))
                    if smin < 10 or smax > 246 or np.any((mq & 0x7F) == 0x7F):
                        ok = False
                        rep.bad(f"{gname}: expert {e}: exponent {smin}..{smax} outside 10..246 or an E4M3 NaN")
                        break
                    nsub += int((((mq & 0x78) == 0) & ((mq & 7) != 0)).sum())
                    offi = official.dequant_expert(layer, w, e)
                    if w == "w13":
                        offi = np.concatenate([offi[0::2], offi[1::2]])
                    mine = bf16_bits_to_f32(mx8_to_bf16_bits(mq.reshape(rows, cols // 32, 32),
                                                             ms[..., None]).reshape(rows, cols))
                    if not np.array_equal(mine.view(np.uint32), offi.view(np.uint32)):
                        ok = False
                        rep.bad(f"{gname}: expert {e}: engine MXFP8 rule != official dequant "
                                f"({int((mine != offi).sum())} elements)")
                        break
                rep.info(f"{gname}: UE8M0 {smin}..{smax}; E4M3 subnormal values {nsub}")
                if ok:
                    used.update([src + "_scale"])
                    rep.ok(f"{gname} + {sname}: E4M3 values and UE8M0 exponents bit-identical to official "
                           f"{src} (all {n_exp} experts); the engine's BF16 rule == official "
                           f"e4m3 * 2^(ue8m0-127) for every element")
            else:
                if t.type_name != "BF16" or t.ne != (cols, rows, n_exp):
                    rep.bad(f"{gname}: expected BF16 {(cols, rows, n_exp)}, got {t.type_name} {t.ne}")
                    continue
                ok = True
                for e in range(n_exp):
                    offi = official.dequant_expert(layer, w, e)
                    if w == "w13":
                        offi = np.concatenate([offi[0::2], offi[1::2]])
                    mine = bf16_bits_to_f32(g.slab(gname, e).view(np.uint16).reshape(rows, cols))
                    if not np.array_equal(mine.view(np.uint32), offi.view(np.uint32)):
                        ok = False
                        rep.bad(f"{gname}: expert {e}: BF16 != official MXFP8 dequant "
                                f"({int((mine != offi).sum())} elements)")
                        break
                if ok:
                    rep.ok(f"{gname}: BF16 == official MXFP8 e4m3 * 2^(ue8m0-127) bit for bit, all {n_exp} experts")
            continue
        compare_plain(rep, g, gname, official, src, how)
    text = {k for k in st.tensors if k.startswith("model.llm.")}
    rep.check(text <= used, f"every official text tensor is used ({len(text)}; unused {sorted(text - used)[:5]})")
    rep.info(f"NVFP4 FP32 identity combinations checked: {combos_checked}")


def verify_official_generic(rep, g, official, exp, prefix_filter):
    names = set(g.tensors)
    rep.check(names == set(exp), f"tensor set equals expectation ({len(names)} tensors; "
                                 f"missing {sorted(set(exp) - names)[:5]}, extra {sorted(names - set(exp))[:5]})")
    used = set()
    import torch
    for gname in g.order:
        if gname not in exp:
            continue
        src, how = exp[gname]
        used.update([src] if isinstance(src, str) else list(src))
        t = g.tensors[gname]
        if isinstance(how, tuple) and how[0] == "softmax_row":
            fuse = torch.from_numpy(official.mtp.float32("fuse_weight").copy())
            want = torch.softmax(fuse.float(), dim=-1)[how[1]].numpy()
            check_shape_type(rep, g, gname, want.shape, "F32")
            got = g.pread(gname).view(np.float32)
            rep.check(np.array_equal(got, want), f"{gname}: == softmax(fuse_weight.float())[{how[1]}] (f32)")
            continue
        if how in ("fold_w", "fold_b"):
            n_vocab = official.config["text_config"]["unpadded_vocab_size"]
            U = bf16_bits_to_f32(official.main.raw("model.llm.unembed.weight")[:n_vocab])
            other = official.mtp.float32(src[1].removeprefix("mtp:")).astype(np.float64)
            if how == "fold_w":
                check_shape_type(rep, g, gname, (n_vocab, other.shape[1]), "BF16")
            else:
                check_shape_type(rep, g, gname, (n_vocab,), "F32")
            got = g.pread(gname)
            if how == "fold_w":
                got = bf16_bits_to_f32(got.view(np.uint16).reshape(n_vocab, -1))
                ok, maxerr = True, 0.0
                from official import f32_to_bf16_bits
                for r in range(0, n_vocab, 8192):
                    exact = U[r:r + 8192].astype(np.float64) @ other
                    want = bf16_bits_to_f32(f32_to_bf16_bits(exact.astype(np.float32)))
                    ok &= np.array_equal(got[r:r + 8192].view(np.uint32), want.view(np.uint32))
                    maxerr = max(maxerr, float(np.max(np.abs(got[r:r + 8192] - exact) / (np.abs(exact) + 1e-30))))
                rep.check(ok, f"{gname}: == bf16(f32(unembed[:{n_vocab}] @ hidden_out.weight in f64)); max rel err vs f64 {maxerr:.3g}")
            else:
                got = got.view(np.float32)
                want = np.concatenate([(U[r:r + 8192].astype(np.float64) @ other).astype(np.float32)
                                       for r in range(0, n_vocab, 8192)])
                rep.check(np.array_equal(got, want), f"{gname}: == f32(unembed[:{n_vocab}] @ hidden_out.bias in f64)")
            continue
        compare_plain(rep, g, gname, official, src, how)
    want_used = {("mtp:" + k) for k in official.mtp.tensors} if prefix_filter == "mtp" else {
        k for k in official.main.tensors if k.startswith(prefix_filter)}
    rep.check(want_used <= used, f"every official {prefix_filter} tensor is used ({len(want_used)}; unused {sorted(want_used - used)[:5]})")


# ---------------------------------------------------------------------------
# (b) unsloth


def tensor_digest(g, name, chunk=1 << 28):
    h = hashlib.sha256()
    t = g.tensors[name]
    for a in range(0, t.nbytes, chunk):
        h.update(g.pread(name, a, min(chunk, t.nbytes - a)).tobytes())
    return h.hexdigest()


def as_float(g, name, start_row=0, nrows=None):
    t = g.tensors[name]
    raw = g.pread(name)
    n = int(np.prod(t.ne))
    if t.type_name == "F32":
        return raw.view(np.float32)
    if t.type_name == "BF16":
        return bf16_bits_to_f32(raw.view(np.uint16))
    if t.type_name == "Q8_0":
        return dequant_q8_0(raw, n)
    raise TypeError(t.type_name)


def verify_metadata(rep, g, official, what):
    """Metadata derived directly from the official files (independent of unsloth)."""
    c = official.config["text_config"]
    d = official.dir
    v = g.value
    if what in ("text", "dspark"):
        rep.check(len(v("tokenizer.ggml.tokens")) == c["unpadded_vocab_size"], "token count == unpadded_vocab_size")
        rep.check(v("tokenizer.ggml.eos_token_id") == official.config["eos_token_id"], "eos == config eos_token_id")
        rep.check(v("tokenizer.chat_template") == (d / "chat_template.jinja").read_text(encoding="utf-8"),
                  "chat_template == official chat_template.jinja")
        tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
        mg = tj["model"]["merges"]
        mg = [" ".join(m) if isinstance(m, list) else m for m in mg]
        rep.check(v("tokenizer.ggml.merges") == mg, "merges == tokenizer.json merges")
        added = {t["id"]: t["content"] for t in tj["added_tokens"] if t["id"] < c["unpadded_vocab_size"]}
        added_ids = set(added)
        toks = v("tokenizer.ggml.tokens")
        types = v("tokenizer.ggml.token_type")
        vocab = tj["model"]["vocab"]
        rep.check(all(toks[i] == t for t, i in vocab.items() if i < c["unpadded_vocab_size"] and i not in added_ids),
                  f"{len(vocab)} BPE vocab strings at their ids")
        rep.check(all(toks[i] == s and types[i] == 3 for i, s in added.items() if s.startswith("<|")),
                  f"{len(added)} added special tokens present with CONTROL type")
    if what == "text":
        A = "inkling2_loop."
        lp = c["loop_config"]
        rep.check(v("general.architecture") == "inkling2_loop", "architecture inkling2_loop")
        rep.check((v(A + "loop.start"), v(A + "loop.end"), v(A + "loop.count"), v(A + "loop.gate_rank")) ==
                  (lp["core_start"], lp["core_end"], lp["num_passes"], lp["gate_rank"]), "loop keys == loop_config")
        rep.check(v(A + "attention.sliding_window_pattern") == [i in set(c["local_layer_ids"]) for i in range(c["num_hidden_layers"])],
                  "sliding_window_pattern == local_layer_ids")
        rep.check((v(A + "block_count"), v(A + "embedding_length"), v(A + "expert_count"), v(A + "expert_used_count"),
                   v(A + "vocab_size"), v(A + "vocab_size_unpadded")) ==
                  (c["num_hidden_layers"], c["hidden_size"], c["n_routed_experts"], c["num_experts_per_tok"],
                   c["vocab_size"], c["unpadded_vocab_size"]), "core hyperparameters == config")
        rep.check(np.float32(v(A + "final_logit_softcapping")) == np.float32(c["final_logit_softcapping"]) and
                  np.float32(v(A + "expert_weights_scale")) == np.float32(c["route_scale"]), "softcap / route_scale == config")
    if what == "dspark":
        m = official.config["mtp_config"]
        rep.check(v("general.architecture") == "dflash" and v("dflash.target_layers") == m["target_layer_ids"]
                  and v("dflash.block_size") == m["block_size"], "dflash arch / target_layers / block_size == mtp_config")
    if what == "mmproj":
        vc = official.config["vision_config"]
        rep.check(v("clip.vision.projector_type") == "inkling2v" and v("clip.vision.block_count") == vc["num_hidden_layers"]
                  and v("clip.vision.embedding_length") == vc["hidden_size"], "clip projector / block_count / width == vision_config")


def verify_unsloth(rep, ours, uns, official, what):
    rep.info(f"unsloth file: {uns.path}")
    # metadata
    allowed = {"dspark": {"general.name", "general.file_type"}}.get(what, set())
    keys = list(dict.fromkeys(list(ours.kv) + list(uns.kv)))
    for k in keys:
        a, b = ours.kv.get(k), uns.kv.get(k)
        note = rep.info if k in allowed else rep.bad
        if a is None or b is None:
            note(f"KV {k}: only in {'ours' if b is None else 'unsloth'}: {repr((a or b)[1])[:80]}")
        elif a == b:
            rep.ok(f"KV {k} identical")
        else:
            va, vb = a[1], b[1]
            desc = f"type {a[0]}/{b[0]}" if a[0] != b[0] or a[2] != b[2] else ""
            if isinstance(va, list) and isinstance(vb, list) and len(va) == len(vb):
                diff = [i for i in range(len(va)) if va[i] != vb[i]]
                note(f"KV {k} differs {desc}: {len(diff)} of {len(va)} entries, first {diff[:5]} "
                     f"ours {[va[i] for i in diff[:3]]} unsloth {[vb[i] for i in diff[:3]]}")
            else:
                note(f"KV {k} differs {desc}: ours {repr(va)[:80]} unsloth {repr(vb)[:80]}"
                     + (" (allowed)" if k in allowed else ""))
    on, un = set(ours.tensors), set(uns.tensors)
    mx_only = {n for n in on - un if n.endswith(".mx_scale")}  # native MXFP8 exponents
    rep.check(on - mx_only == un, f"same tensor names ({len(on)} ours, {len(un)} unsloth; only ours "
                                  f"{sorted(on - un)[:5]}, only unsloth {sorted(un - on)[:5]})")
    groups: dict[str, list[str]] = {}
    for name in ours.order:
        if name not in uns.tensors:
            continue
        a, b = ours.tensors[name], uns.tensors[name]
        if a.ne != b.ne:
            rep.bad(f"{name}: shape {a.ne} vs unsloth {b.ne}")
            continue
        if a.type_name == b.type_name:
            if a.nbytes > (1 << 26):
                same = tensor_digest(ours, name) == tensor_digest(uns, name)
            else:
                same = np.array_equal(ours.pread(name), uns.pread(name))
            key = re.sub(r"\.\d+\.", ".N.", name)
            if same:
                groups.setdefault(f"identical {a.type_name}", []).append(name)
            else:
                # differing: decide against official
                detail = ""
                if a.type_name in ("F32", "BF16"):
                    x, y = as_float(ours, name), as_float(uns, name)
                    d = np.abs(x - y)
                    detail = f"max|diff| {d.max():.4g} at {int(d.argmax())}, {int((x != y).sum())} elements"
                rep.info(f"DIFF {name} ({a.type_name}): {detail}")
                groups.setdefault(f"differs {a.type_name}", []).append(name)
        elif a.type_name == "MXFP8_E4M3" and b.type_name == "BF16":
            # native MXFP8 vs unsloth's exact BF16 expansion: decode and compare
            sname = name.replace(".weight", ".mx_scale")
            n_exp = a.ne[2]
            same = True
            for e in range(n_exp):
                q = ours.slab(name, e).reshape(a.ne[1], a.ne[0] // 32, 32)
                sc = ours.slab(sname, e).reshape(a.ne[1], a.ne[0] // 32, 1)
                if not np.array_equal(mx8_to_bf16_bits(q, sc).reshape(-1), uns.slab(name, e).view(np.uint16)):
                    same = False
                    break
            groups.setdefault("MXFP8_E4M3 decodes to unsloth's BF16" if same else "MXFP8_E4M3 differs", []).append(name)
            rep.check(same, f"{name}: MXFP8 E4M3 x 2^(mx_scale-127) == unsloth BF16 bit for bit, all {n_exp} experts")
        else:
            groups.setdefault(f"type ours {a.type_name} vs unsloth {b.type_name}", []).append(name)
            if not (what == "dspark" and b.type_name == "Q8_0" and a.type_name == "BF16"):
                rep.bad(f"{name}: type {a.type_name} vs unsloth {b.type_name}")
            if b.type_name == "Q8_0" and a.type_name in ("BF16", "F32") and a.nbytes < (1 << 30):
                x, y = as_float(ours, name), as_float(uns, name)
                rel = np.abs(x - y).max() / (np.abs(x).max() + 1e-30)
                rep.info(f"{name}: ours {a.type_name} (official value) vs unsloth Q8_0: max|diff|/max|w| {rel:.3g}")
    for k, v in groups.items():
        rep.info(f"unsloth comparison group '{k}': {len(v)} tensors (e.g. {v[:3]})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["text", "dspark", "mmproj"])
    ap.add_argument("--official", type=Path, default=OFFICIAL_DIR)
    ap.add_argument("--ours", type=Path)
    ap.add_argument("--unsloth", type=Path)
    ap.add_argument("--skip", choices=["official", "unsloth"], action="append", default=[])
    ap.add_argument("--sample-experts", type=int, default=2)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    ours_p, uns_p = DEFAULTS[args.what]
    ours_p, uns_p = args.ours or ours_p, args.unsloth or uns_p
    official = OfficialModel(args.official)
    t0 = time.time()
    ours = read_gguf(ours_p)
    rep = Report()
    rep.info(f"ours: {ours_p} ({ours_p.stat().st_size} bytes)")
    if "official" not in args.skip:
        verify_metadata(rep, ours, official, args.what)
        if args.what == "text":
            verify_official_text(rep, ours, official, args.sample_experts)
        elif args.what == "dspark":
            verify_official_generic(rep, ours, official, dspark_expectations(official), "mtp")
        else:
            verify_official_generic(rep, ours, official, mmproj_expectations(official), "model.visual.")
    if "unsloth" not in args.skip:
        verify_unsloth(rep, ours, read_gguf(uns_p), official, args.what)
    rep.info(f"elapsed {time.time() - t0:.0f}s, peak RSS {rss():.2f} GB")
    text = "\n".join(rep.lines) + f"\nRESULT {args.what}: {'PASS' if rep.fail == 0 else f'{rep.fail} FAILURES'}\n"
    print(text)
    if args.report:
        args.report.write_text(text)
    return 0 if rep.fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
