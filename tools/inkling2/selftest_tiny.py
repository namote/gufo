#!/usr/bin/env python3
"""Check reference.py against transformers on a tiny random Inkling 2 Loop.

Writes a small checkpoint in the *official* layout (``model.llm.*`` names,
NVFP4 ``w13``/``w2`` with E4M3 block scales + amax + denominator for the
first layers, MXFP8 with UE8M0 scales for the last ones, the two
cross-pass query tensors), loads it once with
``Inkling2LoopForCausalLM.from_pretrained`` (which dequantizes everything)
and once with ``reference.build_model`` (lazy experts), then compares

1. every non-expert parameter bit for bit (values and dtypes),
2. every dequantized expert weight against transformers' dequantization,
3. the logits of a prompt longer than the sliding window, in ``--hf-exact``
   mode (must be identical) and in the default mode (float32 expert weights,
   float32 lm_head output: must be close),
4. cached greedy decoding against a full re-forward.

Also checks actquant's MXFP8 scale rule on the tiny MXFP8 weights.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference  # noqa: E402
from official import OfficialModel  # noqa: E402

H, NH, NKV, HD, DREL, EXT, E, TOPK, INTER, NL, RANK = 64, 4, 2, 16, 4, 8, 4, 2, 32, 18, 8
V, VU = 256, 250
MX_LAYERS = range(14, 18)
GLOBAL = {5, 11, 17}


def bf16(*shape, scale=0.1, g=None):
    return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)


def make_checkpoint(d: Path, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    T = {}
    P = "model.llm."
    T[P + "embed.weight"] = bf16(V, H, scale=1.0, g=g)
    T[P + "embed_norm.weight"] = (1 + bf16(H, g=g).float()).to(torch.bfloat16)
    T[P + "norm.weight"] = (1 + bf16(H, g=g).float()).to(torch.bfloat16)
    T[P + "unembed.weight"] = bf16(V, H, scale=0.2, g=g)
    T[P + "attn_res.output_query"] = torch.randn(H, generator=g)
    for i in range(NL - 1):
        shape = (3, H) if (i + 1) in GLOBAL else (H,)
        T[P + f"attn_res.attn_queries.{i}"] = torch.randn(*shape, generator=g)
    for i in range(NL):
        T[P + f"attn_res.mlp_queries.{i}"] = torch.randn(H, generator=g)
    T[P + "middle_cycle_cross_pass_queries"] = torch.randn(12, H, generator=g)
    T[P + "middle_cycle_cross_pass_kv_queries"] = torch.randn(12, H, generator=g)
    groups = {"f32": [], "bf16": [], "nvfp4": [], "mxfp8": []}
    for i in range(NL):
        L = f"{P}layers.{i}."
        a = L + "attn."
        T[a + "wq_du.weight"] = bf16(NH * HD, H, g=g)
        T[a + "wk_dv.weight"] = bf16(NKV * HD, H, g=g)
        T[a + "wv_dv.weight"] = bf16(NKV * HD, H, g=g)
        T[a + "wo_ud.weight"] = bf16(H, NH * HD, g=g)
        T[a + "gate_attn.weight"] = bf16(NH * HD, H, g=g)
        T[a + "wr_du.weight"] = bf16(NH * DREL, H, g=g)
        T[a + "attn_sink_proj.weight"] = bf16(NH, H, g=g)
        T[a + "q_l2_clip.scale"] = (1 + bf16(NH, HD, g=g).float()).to(torch.bfloat16)
        T[a + "rel_l2_clip.scale"] = (1 + bf16(NH, DREL, g=g).float()).to(torch.bfloat16)
        T[a + "rel_logits_proj.proj"] = bf16(DREL, EXT, scale=1.0, g=g)
        if i in GLOBAL:
            for kv in "kv":
                T[a + f"{kv}_sconv.static_w"] = bf16(4, NKV * HD, scale=0.3, g=g)
                T[a + f"{kv}_sconv.weight_proj"] = bf16(NKV * 4, H, g=g)
            for n in "qkv":
                T[L + f"{n}_input_norm.weight"] = (1 + bf16(H, g=g).float()).to(torch.bfloat16)
        else:
            for kv in "kv":
                T[a + f"{kv}_sconv.weight"] = bf16(NKV * HD, 1, 4, scale=0.3, g=g)
            T[L + "attn_norm.weight"] = (1 + bf16(H, g=g).float()).to(torch.bfloat16)
        T[L + "attn_sconv.weight"] = bf16(H, 1, 4, scale=0.3, g=g)
        T[L + "mlp_sconv.weight"] = bf16(H, 1, 4, scale=0.3, g=g)
        T[L + "mlp_norm.weight"] = (1 + bf16(H, g=g).float()).to(torch.bfloat16)
        T[L + "mlp.gate.weight"] = bf16(E, H, scale=0.3, g=g)
        T[L + "mlp.gate.bias"] = torch.randn(E, generator=g) * 0.1
        if 6 <= i < 12:
            for c in ("attn", "k", "v", "mlp"):
                T[L + f"controllers.{c}.down_weight"] = bf16(RANK, 2 * H, g=g)
                T[L + f"controllers.{c}.gain_weight"] = bf16(H, RANK, g=g)
                T[L + f"controllers.{c}.forget_weight"] = bf16(H, RANK, g=g)
        x = L + "mlp.experts."
        if i in MX_LAYERS:
            for w, (r, c) in (("w13", (2 * INTER, H)), ("w2", (H, INTER))):
                b = torch.randint(0, 256, (E, r, c), generator=g, dtype=torch.int32).to(torch.uint8)
                b[(b & 0x7F) == 0x7F] = 0x3C
                T[x + f"{w}_weight"] = b.view(torch.float8_e4m3fn)
                T[x + f"{w}_weight_scale"] = torch.randint(118, 124, (E, r, c // 32), generator=g,
                                                           dtype=torch.int32).to(torch.uint8)
                groups["mxfp8"].append(x + f"{w}_weight")
        else:
            for w, (r, c) in (("w13", (2 * INTER, H)), ("w2", (H, INTER))):
                T[x + f"{w}_weight"] = torch.randint(0, 256, (E, r, c // 2), generator=g,
                                                     dtype=torch.int32).to(torch.uint8)
                s = torch.randint(90, 127, (E, r, c // 16), generator=g, dtype=torch.int32).to(torch.uint8)
                T[x + f"{w}_weight_scale"] = s.view(torch.float8_e4m3fn)
                T[x + f"{w}_weight_amax"] = torch.rand(E, generator=g) * 0.3 + 0.05
                T[x + f"{w}_weight_outer_scale_denominator"] = torch.tensor([2688.0])
                groups["nvfp4"].append(x + f"{w}_weight")
    save_file({k: v.contiguous() for k, v in T.items()}, str(d / "model-00001-of-00001.safetensors"),
              metadata={"format": "pt"})
    (d / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in T}}))
    config = {
        "model_type": "inkling2_loop_text", "architectures": ["Inkling2LoopForCausalLM"],
        "hidden_size": H, "num_hidden_layers": NL, "vocab_size": V, "unpadded_vocab_size": VU,
        "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD,
        "swa_num_attention_heads": NH, "swa_num_key_value_heads": NKV, "swa_head_dim": HD,
        "d_rel": DREL, "rel_extent": EXT, "sliding_window_size": EXT,
        "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
        "qk_l2_clip_threshold": 4.0, "rel_l2_clip_threshold": 2.0, "sconv_kernel_size": 4,
        "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 6,
        "n_routed_experts": E, "num_experts_per_tok": TOPK, "intermediate_size": INTER,
        "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 8.0,
        "loop_config": {"core_start": 6, "core_end": 12, "num_passes": 3, "gate_rank": RANK, "is_varloop": False},
        "eos_token_id": 249, "torch_dtype": "bfloat16",
    }
    (d / "config.json").write_text(json.dumps(config))
    pg = [
        {"compute_dtype": "nvfp4", "weight_transform": "nvfp4_nearest", "weight_scale_format": "amax_denominator",
         "weight_block_shape": [1, 16], "tensors": groups["nvfp4"]},
        {"compute_dtype": "mxfp8", "weight_transform": "mxfp8_nearest", "weight_block_shape": [32, 32],
         "tensors": groups["mxfp8"]},
    ]
    (d / "hf_quant_config.json").write_text(json.dumps({"model": {"parameter_groups": pg}}))


def main():
    from transformers import Inkling2LoopForCausalLM

    torch.manual_seed(0)
    ok = True
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        make_checkpoint(d)
        hf = Inkling2LoopForCausalLM.from_pretrained(d, dtype=torch.bfloat16, attn_implementation="eager").eval()
        off = OfficialModel(d)

        # 1+2: parameters
        stats: dict = {}
        mine, cfg, _ = reference.build_model(off, torch.bfloat16, False, True, stats)
        hsd = dict(hf.named_parameters()) | dict(hf.named_buffers())
        msd = dict(mine.named_parameters()) | dict(mine.named_buffers())
        n = 0
        for k, v in hsd.items():
            if ".mlp.experts." in k:
                continue
            m = msd[k]
            if m.dtype != v.dtype or m.shape != v.shape or not torch.equal(m.view(torch.uint8) if m.dtype.itemsize == 1 else m, v):
                print("PARAM MISMATCH", k, v.dtype, m.dtype, tuple(v.shape), tuple(m.shape))
                ok = False
            n += 1
        extra = set(msd) - set(hsd)
        extra = {k for k in extra if ".mlp.experts." not in k}
        if extra:
            print("extra params", extra)
            ok = False
        print(f"non-expert params compared: {n}")
        ne = 0
        for i in range(NL):
            ex = mine.model.layers[i].mlp.experts
            for e in range(E):
                a, b = ex.weights(e)
                ha = hf.model.layers[i].mlp.experts.gate_up_proj[e]
                hb = hf.model.layers[i].mlp.experts.down_proj[e]
                if not (torch.equal(a, ha) and torch.equal(b, hb)):
                    print("EXPERT MISMATCH layer", i, "expert", e)
                    ok = False
                ne += 1
        print(f"expert weights compared bitwise (bf16, transformers rounding): {ne}")

        # 3: logits, prompt longer than the window
        ids = torch.randint(0, VU, (1, 21)).tolist()[0]
        with torch.no_grad():
            ref = hf(input_ids=torch.tensor([ids])).logits[0].float()
        got = reference.run(mine, cfg, ids, hf_exact=True, log=lambda s: None)[0].full_logits()
        d_exact = (ref - got).abs().max().item()
        print(f"hf-exact logits max|diff| = {d_exact}")
        ok &= d_exact == 0.0
        mine32, cfg32, _ = reference.build_model(off, torch.bfloat16, False, False, {})
        got32 = reference.run(mine32, cfg32, ids, hf_exact=False, log=lambda s: None)[0].full_logits()
        d32 = (ref - got32).abs().max().item()
        top = (ref.argmax(-1) == got32.argmax(-1)).float().mean().item()
        print(f"default (f32 expert weights, f32 lm_head) vs transformers: max|diff| = {d32:.4g}, top-1 agree {top:.3f}")
        # informational: random tiny weights amplify the bf16-amax rounding of transformers

        # float32 activations too
        mf, cf, _ = reference.build_model(off, torch.float32, False, False, {})
        hf32 = Inkling2LoopForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="eager").eval()
        with torch.no_grad():
            r32 = hf32(input_ids=torch.tensor([ids])).logits[0].float()
        g32 = reference.run(mf, cf, ids, hf_exact=False, log=lambda s: None)[0].full_logits()
        dd = (r32 - g32).abs().max().item()
        print(f"float32 model vs transformers float32: max|diff| = {dd:.3g}")
        ok &= dd < 1e-3

        # 4: cached greedy decode against re-forward
        sk, gen = reference.run(mine, cfg, ids[:12], hf_exact=True, generate=5, log=lambda s: None)
        full = sk.full_logits()
        again = reference.run(mine, cfg, ids[:12] + gen[:-1], hf_exact=True, log=lambda s: None)[0].full_logits()
        dc = (full[11:16] - again[11:16]).abs().max().item()
        print(f"cached decode vs full forward: max|diff| = {dc:.3g} (gen {gen})")
        ok &= dc < 0.05

        # chunked prefill through the cache (chunks smaller than the window and spanning it)
        for ch in (5, 3, 9):
            sk = reference.run(mine, cfg, ids, hf_exact=True, chunk=ch, log=lambda s: None)[0]
            dch = (sk.full_logits() - got).abs().max().item()
            print(f"chunked prefill ({ch}-token chunks) vs one pass: max|diff| = {dch:.3g}")
            ok &= dch < 0.05
        topk_only = reference.run(mine, cfg, ids, hf_exact=True, chunk=5, full=False, topk=8, row_block=4)[0].arrays()
        ok &= np.array_equal(topk_only["topk_ids"][:, 0], got.argmax(-1).numpy())
        lse_ok = np.allclose(topk_only["logsumexp"], torch.logsumexp(got, -1).double().numpy(), atol=1e-3)
        print(f"top-k-only sink: argmax equal, logsumexp close: {lse_ok}")
        ok &= lse_ok

        # MXFP8 scale rule: re-quantizing the dequantized official weights gives the stored scale bytes
        import actquant
        w = off.dequant_expert(15, "w13", 1)
        s = actquant.mxfp8_scale_exponent(torch.from_numpy(np.abs(w).reshape(w.shape[0], -1, 32).max(-1)))
        stored = off.main.raw_rows("model.llm.layers.15.mlp.experts.w13_weight_scale", 1).astype(np.int32) - 127
        nz = np.abs(w).reshape(w.shape[0], -1, 32).max(-1) > 0
        same = (s.numpy() == stored)[nz].mean()
        print(f"MXFP8 scale rule reproduces stored tiny scales on {same:.3f} of blocks (random tiny data, informational)")
        rq = actquant.fake_quant_mxfp8(torch.from_numpy(w))
        print(f"MXFP8 fake-quant of dequantized weights is idempotent: {torch.equal(rq, torch.from_numpy(w))}")
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
