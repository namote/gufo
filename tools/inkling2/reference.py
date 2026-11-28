#!/usr/bin/env python3
"""CPU reference forward for Inkling 2 Mini on the official checkpoint.

The model code is transformers' own ``Inkling2LoopForCausalLM`` (5.24.1).
Only two things are replaced, both in this file:

* weights are loaded by ``load_text_weights`` from the official safetensors
  with the checkpoint-to-module mapping of transformers'
  ``conversion_mapping.py`` (``inkling2_loop_text``), instead of
  ``from_pretrained`` (which would dequantize all 24.5 B expert weights);
* every ``mlp.experts`` module is a ``LazyExperts`` that dequantizes only
  the experts the router selected, one at a time, straight from the file.

Modes
  R-A  (``--mode ra``): official weights, no activation quantization.
  R-B  (``--mode rb``): R-A plus the official activation quantization of the
       expert GEMM inputs (NVFP4 per-token four-over-six MAE for layers 0-19,
       MXFP8 for layers 20-23; see actquant.py).

Precision (``--dtype``): ``bfloat16`` reproduces the transformers bf16 path
(activations rounded to bf16 where transformers rounds them); ``float32``
keeps every activation in float32.  Expert weights are the exact float32
dequantized values unless ``--hf-exact`` (then they are rounded to the model
dtype like ``Inkling2LoopDequantizeExperts`` does, and the lm_head output is
rounded to bf16 before the softcap, exactly like transformers).

Output: one ``.npz`` per run with the prompt ids, per-position float32
logits (``--save-logits full``) or top-k ids/logits plus logsumexp
(``--save-logits topk``), and optionally greedy-generated tokens.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from official import OFFICIAL_DIR, OfficialModel  # noqa: E402
import actquant  # noqa: E402

KEEP_FP32 = [  # Inkling2LoopPreTrainedModel._keep_in_fp32_modules_strict (modeling_inkling2_loop.py)
    "e_score_correction_bias", "mlp.gate.weight", "post_attention_convolution", "post_mlp_convolution",
    "sconv.conv1d", "attention_input", "mlp_input", "final_input", "message_input",
    "message_gate_proj", "forget_gate_proj",
]


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


# ---------------------------------------------------------------------------
# experts


class LazyExperts(nn.Module):
    """Drop-in for ``Inkling2LoopExperts`` (modeling_inkling2_loop.py:775-812)."""

    def __init__(self, official: OfficialModel, layer: int, config, dtype: torch.dtype,
                 actq: bool, hf_exact: bool, stats: dict):
        super().__init__()
        self.official = official
        self.layer = layer
        self.num_experts = config.n_routed_experts
        self.inter = config.moe_intermediate_size
        self.dtype = dtype
        self.actq = actq
        self.hf_exact = hf_exact
        self.stats = stats
        self.scheme = official.expert_scheme(layer)
        if self.scheme == "nvfp4":
            # transformers' loader casts amax to the model dtype before
            # Inkling2LoopDequantizeExperts runs; --hf-exact reproduces that.
            cast = dtype if hf_exact else None
            self.f13 = official.expert_factor(layer, "w13", cast)
            self.f2 = official.expert_factor(layer, "w2", cast)
        else:
            self.f13 = self.f2 = None
        self.gate_softcap = config.mlp_gate_softcap
        self.up_softcap = config.mlp_up_softcap

    def weights(self, e: int) -> tuple[torch.Tensor, torch.Tensor]:
        w13 = self.official.dequant_expert(self.layer, "w13", e, self.f13)
        # Interleave(dim=1): even rows are gate, odd rows are up -> [gate; up]
        w13 = np.concatenate([w13[0::2], w13[1::2]], axis=0)
        w2 = self.official.dequant_expert(self.layer, "w2", e, self.f2)
        a, b = torch.from_numpy(np.ascontiguousarray(w13)), torch.from_numpy(w2)
        if self.hf_exact:
            a, b = a.to(self.dtype), b.to(self.dtype)
        self.stats["experts"] = self.stats.get("experts", 0) + 1
        return a, b

    def quant(self, x: torch.Tensor) -> torch.Tensor:
        if not self.actq:
            return x
        if self.scheme == "nvfp4":
            return actquant.fake_quant_nvfp4_fouroversix_mae(x)
        return actquant.fake_quant_mxfp8(x)

    def linear(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # transformers: F.linear in the model dtype, output in the model dtype
        if self.hf_exact and not self.actq:
            return F.linear(x, w)
        return F.linear(self.quant(x.float()), w.float()).to(x.dtype)

    def act(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        # Inkling2LoopSoftcappedSwiGLU (modeling_inkling2_loop.py:760-771)
        dt = gate.dtype
        g, u = gate.float(), up.float()
        out = torch.tanh(g / self.gate_softcap) * self.gate_softcap * torch.sigmoid(g) * (
            torch.tanh(u / self.up_softcap) * self.up_softcap)
        return out.to(dt)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = int(e[0])
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            w13, w2 = self.weights(e)
            x = hidden_states[tok]
            gu = self.linear(x, w13)
            gate, up = gu.chunk(2, dim=-1)
            h = self.linear(self.act(gate, up), w2)
            h = h * top_k_weights[tok, pos, None]
            final.index_add_(0, tok, h.to(final.dtype))
        return final.to(hidden_states.dtype)


# ---------------------------------------------------------------------------
# weight loading (transformers conversion_mapping.py "inkling2_loop_text")


def checkpoint_source(name: str):
    """HF parameter name of Inkling2LoopForCausalLM -> (checkpoint name(s), transform)."""
    P = "model.llm."
    if name == "lm_head.weight":
        return P + "unembed.weight", "unpad"
    if name == "model.embed_tokens.weight":
        return P + "embed.weight", None
    if name == "model.embed_tokens.embed_norm.weight":
        return P + "embed_norm.weight", None
    if name == "model.norm.weight":
        return P + "norm.weight", None
    if name == "model.final_input.query":
        return P + "attn_res.output_query", None
    if name == "model.message_input.query":
        return (P + "middle_cycle_cross_pass_queries", P + "middle_cycle_cross_pass_kv_queries"), "msgq"
    parts = name.split(".")
    assert parts[0] == "model" and parts[1] == "layers", name
    i = int(parts[2])
    rest = ".".join(parts[3:])
    L = f"{P}layers.{i}."
    table = {
        "attention_input.query": (f"{P}attn_res.attn_queries.{i - 1}", None),
        "mlp_input.query": (f"{P}attn_res.mlp_queries.{i}", None),
        "input_layernorm.weight": (L + "attn_norm.weight", None),
        "q_input_layernorm.weight": (L + "q_input_norm.weight", None),
        "k_input_layernorm.weight": (L + "k_input_norm.weight", None),
        "v_input_layernorm.weight": (L + "v_input_norm.weight", None),
        "post_attention_layernorm.weight": (L + "mlp_norm.weight", None),
        "post_attention_convolution.conv1d.weight": (L + "attn_sconv.weight", None),
        "post_mlp_convolution.conv1d.weight": (L + "mlp_sconv.weight", None),
        "mlp.gate.weight": (L + "mlp.gate.weight", None),
        "mlp.gate.e_score_correction_bias": (L + "mlp.gate.bias", None),
        "self_attn.q_proj.linear.weight": (L + "attn.wq_du.weight", None),
        "self_attn.q_proj.norm.scale": (L + "attn.q_l2_clip.scale", None),
        "self_attn.k_proj.linear.weight": (L + "attn.wk_dv.weight", None),
        "self_attn.v_proj.linear.weight": (L + "attn.wv_dv.weight", None),
        "self_attn.k_proj.sconv.conv1d.weight": (L + "attn.k_sconv.weight", None),
        "self_attn.v_proj.sconv.conv1d.weight": (L + "attn.v_sconv.weight", None),
        "self_attn.k_proj.sconv.static_weight": (L + "attn.k_sconv.static_w", None),
        "self_attn.v_proj.sconv.static_weight": (L + "attn.v_sconv.static_w", None),
        "self_attn.k_proj.sconv.weight_proj.weight": (L + "attn.k_sconv.weight_proj", None),
        "self_attn.v_proj.sconv.weight_proj.weight": (L + "attn.v_sconv.weight_proj", None),
        "self_attn.o_proj.linear.weight": (L + "attn.wo_ud.weight", None),
        "self_attn.o_proj.gate_proj.weight": (L + "attn.gate_attn.weight", None),
        "self_attn.sink_proj.weight": (L + "attn.attn_sink_proj.weight", None),
        "self_attn.relative_position_bias.linear.weight": (L + "attn.wr_du.weight", None),
        "self_attn.relative_position_bias.norm.scale": (L + "attn.rel_l2_clip.scale", None),
        "self_attn.relative_position_bias.proj": (L + "attn.rel_logits_proj.proj", None),
    }
    for hf, ck in (("q", "attn"), ("k", "k"), ("v", "v"), ("mlp", "mlp")):
        table[f"{hf}_message_gate.down_proj.weight"] = (L + f"controllers.{ck}.down_weight", None)
        table[f"{hf}_message_gate.message_gate_proj.weight"] = (L + f"controllers.{ck}.gain_weight", None)
        table[f"{hf}_message_gate.forget_gate_proj.weight"] = (L + f"controllers.{ck}.forget_weight", None)
    if rest not in table:
        raise KeyError(f"no checkpoint source for {name}")
    return table[rest]


def load_text_weights(model: nn.Module, official: OfficialModel, dtype: torch.dtype, hf_vocab: int):
    st = official.main
    loaded = set()
    for name, p in list(model.named_parameters()) + list(model.named_buffers()):
        if ".mlp.experts." in name:
            continue
        src, how = checkpoint_source(name)
        if how == "msgq":
            q = torch.from_numpy(st.float32(src[0]).copy()).unflatten(0, (-1, 2))
            kv = torch.from_numpy(st.float32(src[1]).copy()).unflatten(0, (-1, 2))
            t = torch.cat([q[:, :1], kv, q[:, 1:]], dim=1)  # Inkling2LoopMergeMessageQueries
            loaded.update(src)
        else:
            raw = st.raw(src)
            info = st.info(src)
            if info.dtype == "BF16":
                t = torch.from_numpy(raw.copy()).view(torch.bfloat16)
            else:
                t = torch.from_numpy(raw.copy())
            if how == "unpad":
                t = t[:hf_vocab]
            loaded.add(src)
        target = torch.float32 if any(k in name for k in KEEP_FP32) else dtype
        t = t.to(target).reshape(p.shape).contiguous()
        mod_name, _, attr = name.rpartition(".")
        mod = model.get_submodule(mod_name)
        if attr in mod._parameters:
            mod._parameters[attr] = nn.Parameter(t, requires_grad=False)
        else:
            mod._buffers[attr] = t
    return loaded


def build_model(official: OfficialModel, dtype: torch.dtype, actq: bool, hf_exact: bool, stats: dict):
    from transformers import AutoConfig, Inkling2LoopForCausalLM

    cfg = AutoConfig.from_pretrained(official.dir)
    cfg = getattr(cfg, "text_config", None) or cfg
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(cfg)
    for i, layer in enumerate(model.model.layers):
        layer.mlp.experts = LazyExperts(official, i, cfg, dtype, actq, hf_exact, stats)
    loaded = load_text_weights(model, official, dtype, cfg.unpadded_vocab_size)
    model.eval()
    for n, p in model.named_parameters():
        assert p.device.type == "cpu", n
    return model, cfg, loaded


# ---------------------------------------------------------------------------
# forward


@torch.no_grad()
def logits_from_hidden(model, h: torch.Tensor, softcap: float, hf_exact: bool) -> torch.Tensor:
    """Final logits [T, V] float32 (modeling_inkling2_loop.py:1533-1535)."""
    W = model.lm_head.weight
    if hf_exact:
        logits = F.linear(h, W).float()
    else:
        # hf_quant_config: unembed fwd_output_dtype float32 -> no bf16 rounding of the logits
        out = []
        for a in range(0, W.shape[0], 16384):
            out.append(F.linear(h.float(), W[a:a + 16384].float()))
        logits = torch.cat(out, dim=-1)
    return torch.tanh(logits / softcap) * softcap


class LogitSink:
    """Collects per-position results without holding [T, V] logits unless asked to."""

    def __init__(self, full: bool, topk: int):
        self.full, self.k = full, topk
        self.lse, self.ids, self.vals, self.logits = [], [], [], []
        self.last = None

    def add(self, logits: torch.Tensor):
        lg = logits.float()
        self.lse.append(torch.logsumexp(lg, dim=-1).double())
        v, i = lg.topk(self.k, dim=-1)
        self.vals.append(v)
        self.ids.append(i)
        if self.full:
            self.logits.append(lg)
        self.last = int(lg[-1].argmax())

    def arrays(self) -> dict:
        out = {"logsumexp": torch.cat(self.lse).numpy(),
               "topk_ids": torch.cat(self.ids).numpy().astype(np.int32),
               "topk_logits": torch.cat(self.vals).numpy().astype(np.float32)}
        if self.full:
            out["logits"] = torch.cat(self.logits).numpy()
            self.logits = []
        return out

    def full_logits(self) -> torch.Tensor:
        return torch.cat(self.logits)


@torch.no_grad()
def run(model, cfg, ids: list[int], hf_exact: bool, generate: int = 0, log=print,
        chunk: int = 0, full: bool = True, topk: int = 64, row_block: int = 256):
    """Forward over ``ids`` (optionally prefilled in ``chunk``-token pieces through the
    transformers cache), then ``generate`` greedy tokens. Returns (LogitSink, generated)."""
    from transformers import DynamicCache

    sink = LogitSink(full, topk)
    softcap = cfg.final_logit_softcapping
    t0 = time.time()
    use_cache = bool(generate) or (chunk and chunk < len(ids))
    cache = DynamicCache(config=cfg) if use_cache else None
    step = chunk if chunk else len(ids)
    for a in range(0, len(ids), step):
        t1 = time.time()
        x = torch.tensor([ids[a:a + step]], dtype=torch.long)
        out = model.model(input_ids=x, cache=cache, use_cache=use_cache)
        h = out.last_hidden_state[0]
        for r in range(0, h.shape[0], row_block):
            sink.add(logits_from_hidden(model, h[r:r + row_block], softcap, hf_exact))
        del out, h
        if step < len(ids):
            log(f"  chunk {a}-{min(a + step, len(ids))}: {time.time() - t1:.1f}s, peak RSS {peak_rss_gb():.2f} GB")
    log(f"  prefill {len(ids)} tokens: {time.time() - t0:.1f}s, peak RSS {peak_rss_gb():.2f} GB")
    gen = []
    for _ in range(generate):
        nxt = sink.last
        gen.append(nxt)
        eos = cfg.eos_token_id
        if nxt in (set(eos) if isinstance(eos, (list, tuple)) else {eos}):
            break
        t1 = time.time()
        out = model.model(input_ids=torch.tensor([[nxt]]), cache=cache, use_cache=True)
        sink.add(logits_from_hidden(model, out.last_hidden_state[0], softcap, hf_exact))
        log(f"  step {len(gen)}: {time.time() - t1:.1f}s")
    return sink, gen


def chat_ids(official_dir: Path, messages: list[dict]) -> list[int]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(official_dir)
    enc = tok.apply_chat_template(messages, tokenize=True)
    return list(enc["input_ids"] if hasattr(enc, "keys") else enc)


def save(path: Path, ids, gen, sink: LogitSink, meta: dict):
    arr = {"input_ids": np.array(ids, dtype=np.int64), "generated": np.array(gen, dtype=np.int64)}
    arr.update(sink.arrays())
    arr["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official", type=Path, default=OFFICIAL_DIR)
    ap.add_argument("--mode", choices=["ra", "rb"], default="ra")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--hf-exact", action="store_true", help="round expert weights and lm_head output like transformers")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ids", help="comma-separated token ids")
    g.add_argument("--prompts", type=Path, help="JSON list of {name, messages} rendered with the official chat template")
    ap.add_argument("--out", type=Path, required=True, help=".npz file (--ids) or directory (--prompts)")
    ap.add_argument("--generate", type=int, default=0, help="greedy tokens to generate after the prompt")
    ap.add_argument("--save-logits", choices=["full", "topk"], default="full")
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=0,
                    help="prefill in pieces of this many tokens through the cache (bounds eager-attention memory)")
    args = ap.parse_args()
    torch.set_num_threads(min(args.threads, 16))

    dtype = getattr(torch, args.dtype)
    official = OfficialModel(args.official)
    stats: dict = {}
    t0 = time.time()
    model, cfg, _ = build_model(official, dtype, args.mode == "rb", args.hf_exact, stats)
    print(f"model built in {time.time() - t0:.1f}s, peak RSS {peak_rss_gb():.2f} GB", flush=True)

    jobs = []
    if args.ids:
        jobs.append(("ids", [int(t) for t in args.ids.split(",")], args.out))
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        for p in json.loads(args.prompts.read_text()):
            ids = chat_ids(args.official, p["messages"])
            jobs.append((p["name"], ids, args.out / f"{p['name']}.{args.mode}.npz"))
    for name, ids, path in jobs:
        ids_sha = hashlib.sha256(np.array(ids, dtype=np.int64).tobytes()).hexdigest()
        print(f"{name}: {len(ids)} tokens, ids sha256 {ids_sha}", flush=True)
        t1 = time.time()
        sink, gen = run(model, cfg, ids, args.hf_exact, args.generate, log=lambda s: print(s, flush=True),
                        chunk=args.chunk, full=args.save_logits == "full", topk=args.topk)
        meta = {
            "name": name, "mode": args.mode, "dtype": args.dtype, "hf_exact": args.hf_exact,
            "ids_sha256": ids_sha, "n_prompt": len(ids), "generated": gen,
            "official_dir": str(args.official), "seconds": time.time() - t1,
            "peak_rss_gb": peak_rss_gb(), "torch": torch.__version__,
            "transformers": __import__("transformers").__version__, "threads": torch.get_num_threads(),
        }
        meta.update(chunk=args.chunk, save_logits=args.save_logits, topk=args.topk,
                    rows="row r = prediction after input token r of input_ids + generated")
        save(path, ids, gen, sink, meta)
        print(f"  wrote {path} ({time.time() - t1:.1f}s, generated {gen})", flush=True)
    print(f"done, peak RSS {peak_rss_gb():.2f} GB, experts dequantized {stats.get('experts', 0)}")


if __name__ == "__main__":
    main()
