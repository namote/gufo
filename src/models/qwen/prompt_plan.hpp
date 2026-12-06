#pragma once

#include "src/kernels/rocm/gemm/prefill_fp16.hpp"
#include "src/models/qwen/gemm_route.hpp"
#include "src/models/qwen/launch_plan.hpp"

namespace gufo::models::qwen {

inline const auto& PromptWeight(const QwenLayerWeights& w, TextMatrix m) {
  return w.*text_matrices[m == WdPacked ? Wd : m];
}
inline bool PromptQuant(const QwenTensorRef& w) {
  return w.type == core::GgmlType::kQ8_0 ||
         hip::detail::IsNativeWmmaQuant(w.type);
}
enum PromptShape : unsigned {
  Multi = 1,
  Half = 2,
  Dual = 4,
  KvarnShort = 8,
  InputTerms = 16,
  WriterTerms = 32,
  GateTerms = 64,
  DownTerms = 128,
  Direction = 256
};
struct PromptRules {
  bool kvarn{}, fused_qk{}, wmma{}, split_ssm{}, epilogue_q8{}, norm_q8{},
      blas_lt{}, directions{};
};
struct PromptFragment : TextFragment {
  const ModelConfig& c;
  const QwenLayerWeights& w;
  unsigned key;
  PromptRules rules;
  bool half() const { return key & Half; }
  static constexpr std::string_view slots[] = {"qg", "k",     "v",    "qkv",
                                               "z",  "alpha", "beta", "ao",
                                               "so", "gate",  "up",   "down"};
  void MatrixOp(TextMatrix r, unsigned m, unsigned k) {
    const auto& weight = PromptWeight(w, r);
    const bool input = r <= Wb || r == Wg || r == Wu;
    const auto x = core::plan::Buffer{input                ? "normed"
                                      : r == Wo || r == Ws ? "context"
                                                           : "activation"};
    const auto y = core::plan::Buffer{slots[r == WdPacked ? Wd : r]};
    // Weights have their own immutable slots, separate from the activation.
    const core::plan::Buffer resident{"matrix", static_cast<unsigned>(r),
                                      core::plan::Format::kBytes};
    list.inputs.push_back(resident);
    auto op = [&](std::string_view name) {
      Add(name, {resident, x}, {y}, m, k, r);
    };
    if (weight.exl3) {
      op("exl3");
      return;
    }
    if (half()) {
      op("half_gemm");
      return;
    }
    const auto result =
        ResolveQwenGemmRoute({weight.type, 1, m, k, QwenGemmMode::kHipPrefill});
    switch (result.route) {
      case QwenGemmRoute::kHipPrefillBf16Fp32:
        op("bf16_gemm");
        break;
      case QwenGemmRoute::kHipPrefillF32Blas:
        op("f32_gemm");
        break;
      case QwenGemmRoute::kHipPrefillQuantDirect:
        if (PromptQuant(weight))
          op("q8_gemm");
        else if (key & Multi) {
          Add("dequant", {resident}, {{"unpacked_weight"}}, m, k, r);
          Add(rules.blas_lt && m >= 1024 && k >= 1024 ? "lt_gemm" : "blas_gemm",
              {x, {"unpacked_weight"}}, {y}, m, k, r);
        } else
          op("quant_gemm");
        break;
      default:
        throw std::invalid_argument("unsupported Qwen prompt matrix");
    }
  }
  void Norm(bool ffn, bool quant) {
    bool rotated = ffn ? w.rotation.ffn_in : w.rotation.attn_in;
    const auto kind = half()  ? (rotated ? "half_rot_norm" : "half_norm")
                      : quant ? (rotated ? "q8_rot_norm" : "q8_norm")
                              : (rotated ? "rot_norm" : "norm");
    Add(kind, {{"hidden"}}, {{"normed"}}, c.hidden_size, 0, ffn);
  }
  void Writer(TextMatrix r, unsigned k) {
    const bool mlp = r == Wd || r == WdPacked;
    const auto x = core::plan::Buffer{mlp ? "activation" : "context"},
               y = core::plan::Buffer{slots[r == WdPacked ? Wd : r]};
    if (half() && !(key & Direction))
      Add("half_residual", {x, {"hidden"}}, {{"hidden"}}, c.hidden_size, k, r);
    else
      MatrixOp(r, c.hidden_size, k);
    if (key & (mlp ? DownTerms : WriterTerms)) {
      const auto target =
          half() && !(key & Direction) ? core::plan::Buffer{"hidden"} : y;
      Term(true, adapt::AddTerm::kLora,
           half() ? "half_writer_terms" : "writer_terms", {x, target}, {target},
           c.hidden_size, k, r);
    }
    if (!half() || (key & Direction)) {
      Term(rules.directions, adapt::AddTerm::kAbliteration, "writer_direction",
           {y}, {y}, 0, 0, r);
      if (mlp || half())
        Add("residual", {{"hidden"}, y}, {{"hidden"}}, 0, 0, r);
    }
  }
};
inline core::plan::LaunchList PromptMixer(const ModelConfig& c,
                                          const QwenLayerWeights& w, unsigned l,
                                          unsigned key, PromptRules rules) {
  using core::plan::Buffer;
  PromptFragment f{{{{{"hidden"}}, {{"hidden"}}, {}}, l}, c, w, key, rules};
  const bool attn = w.is_full_attention;
  const bool allq =
      attn ? PromptQuant(w.attn_q) && PromptQuant(w.attn_k) &&
                 PromptQuant(w.attn_v)
           : PromptQuant(w.attn_qkv) && PromptQuant(w.attn_gate) &&
                 PromptQuant(w.ssm_alpha) && PromptQuant(w.ssm_beta);
  const bool quant = !f.half() && !(key & InputTerms) && rules.norm_q8 && allq;
  f.Norm(false, quant);
  if (!f.half() && !quant &&
      (!attn || PromptQuant(w.attn_q) || PromptQuant(w.attn_k) ||
       PromptQuant(w.attn_v)))
    f.Add("quantize", {{"normed"}}, {{"normed"}}, c.hidden_size);
  unsigned width = attn ? c.AttentionSize() : c.ssm_inner_size;
  auto writer = attn ? Wo : Ws;
  if (attn) {
    const unsigned kv = c.head_dim * c.num_key_value_heads;
    f.MatrixOp(Wq, 2 * width, c.hidden_size);
    f.MatrixOp(Wk, kv, c.hidden_size);
    f.MatrixOp(Wv, kv, c.hidden_size);
    if (key & InputTerms)
      f.Term(true, adapt::AddTerm::kLora,
             f.half() ? "half_qkv_terms" : "qkv_terms",
             {{"normed"}, {"qg"}, {"k"}, {"v"}}, {{"qg"}, {"k"}, {"v"}});
    f.Add("unpack", {{"qg"}}, {{"q"}, {"z"}});
    Buffer cache{"kv", l / c.full_attention_interval};
    f.list.inputs.push_back(cache);
    if (rules.fused_qk)
      f.Add("qk_store", {{"q"}, {"k"}, {"v"}, cache}, {{"q"}, {"k"}, cache});
    else {
      if (!w.attn_q_norm.empty())
        f.Add("q_norm", {{"q"}}, {{"q"}});
      if (!w.attn_k_norm.empty())
        f.Add("k_norm", {{"k"}}, {{"k"}});
      f.Add("rope", {{"q"}, {"k"}}, {{"q"}, {"k"}});
    }
    f.Add(rules.kvarn  ? (key & KvarnShort ? "kvarn_pass" : "kvarn_prefill")
          : rules.wmma ? "wmma"
                       : "attention",
          {{"q"}, {"k"}, {"v"}, {"z"}, cache}, {{"context"}, cache});
    if (w.rotation.attn_out_in)
      f.Add("rotate_writer", {{"context"}}, {{"context"}}, 0, width, Wo);
  } else {
    f.MatrixOp(Wqkv, c.SsmQkvSize(), c.hidden_size);
    f.MatrixOp(Wgate, width, c.hidden_size);
    f.MatrixOp(Wa, c.ssm_time_step_rank, c.hidden_size);
    f.MatrixOp(Wb, c.ssm_time_step_rank, c.hidden_size);
    if (key & InputTerms)
      f.Term(true, adapt::AddTerm::kLora,
             f.half() ? "half_ssm_terms" : "ssm_terms",
             {{"normed"}, {"qkv"}, {"z"}, {"alpha"}, {"beta"}},
             {{"qkv"}, {"z"}, {"alpha"}, {"beta"}});
    f.Add("capture_ssm", {{"qkv"}, {"alpha"}, {"beta"}}, {});
    Buffer state{"state", c.SsmLayerIndex(l)};
    f.list.inputs.push_back(state);
    f.Add(rules.split_ssm ? "row_split" : "recur",
          {{"qkv"}, {"z"}, {"alpha"}, {"beta"}, state}, {state, {"context"}}, 0,
          0,
          (f.half() ? 2u : 0u) |
              (!f.half() && !(key & WriterTerms) && PromptQuant(w.ssm_out) &&
                       rules.epilogue_q8
                   ? 1u
                   : 0u));
    if (!rules.split_ssm && w.rotation.ssm_out_in)
      f.Add("rotate_writer", {{"context"}}, {{"context"}}, 0, width, Ws);
  }
  const bool fused_out =
      !attn && rules.split_ssm &&
      (f.half() ||
       (!(key & WriterTerms) && PromptQuant(w.ssm_out) && rules.epilogue_q8));
  if (!fused_out) {
    const bool quant_writer = PromptQuant(PromptWeight(w, writer));
    f.Add(f.half()       ? "half_context"
          : quant_writer ? "q8_context"
                         : "bf16_context",
          {{"context"}}, {{"context"}}, 0, width, writer);
    if (!f.half() && !quant_writer)
      f.Add("quantize", {{"context"}}, {{"context"}}, width);
  }
  f.Writer(writer, width);
  return std::move(f.list);
}
inline core::plan::LaunchList PromptFfn(const ModelConfig& c,
                                        const QwenLayerWeights& w, unsigned l,
                                        unsigned key, PromptRules rules) {
  const auto writer = w.is_full_attention ? Wo : Ws;
  PromptFragment f{
      {{{{"hidden"}, {PromptFragment::slots[writer]}}, {{"hidden"}}, {}}, l},
      c,
      w,
      key,
      rules};
  const bool paired = PromptQuant(w.ffn_gate) && PromptQuant(w.ffn_up) &&
                      w.ffn_gate.type == w.ffn_up.type;
  const bool q8_norm = !f.half() && !(key & GateTerms) && rules.norm_q8 &&
                       PromptQuant(w.ffn_gate) && PromptQuant(w.ffn_up);
  if (!f.half() && !q8_norm)
    f.Add("residual", {{"hidden"}, {PromptFragment::slots[writer]}},
          {{"hidden"}}, 0, 0, writer);
  f.Norm(true, q8_norm);
  if (!f.half() && !q8_norm)
    f.Add("quantize", {{"normed"}}, {{"normed"}}, c.hidden_size);
  const bool rotated = w.rotation.ffn_down_in;
  TextMatrix down = Wd;
  if (f.half() && !(rotated || (key & GateTerms))) {
    if (hip::SupportsDualHalfGate(w.ffn_gate.type, w.ffn_up.type))
      f.Add("half_pair", {{"normed"}}, {{"activation"}});
    else {
      f.MatrixOp(Wg, c.intermediate_size, c.hidden_size);
      f.Add("half_up_swiglu", {{"gate"}, {"normed"}}, {{"activation"}});
    }
    down = WdPacked;
  } else if (!f.half() && paired && w.ffn_gate.type == core::GgmlType::kQ8_0 &&
             (key & Dual) && !(key & (GateTerms | DownTerms)) && !rotated &&
             PromptQuant(w.ffn_down)) {
    f.Add("pair_q8_swiglu", {{"normed"}}, {{"activation"}});
    down = WdPacked;
  } else {
    if (!f.half() && paired)
      f.Add("pair_q8", {{"normed"}}, {{"gate"}, {"up"}});
    else {
      f.MatrixOp(Wg, c.intermediate_size, c.hidden_size);
      f.MatrixOp(Wu, c.intermediate_size, c.hidden_size);
    }
    if (key & GateTerms)
      f.Term(true, adapt::AddTerm::kLora,
             f.half() ? "half_gate_terms" : "gate_terms",
             {{"normed"}, {"gate"}, {"up"}}, {{"gate"}, {"up"}});
    if (f.half())
      f.Add(rotated ? "half_rotate_swiglu" : "half_swiglu", {{"gate"}, {"up"}},
            {{"activation"}});
    else if (!(key & DownTerms) && PromptQuant(w.ffn_down))
      f.Add(rotated ? "rotate_q8_swiglu" : "q8_swiglu", {{"gate"}, {"up"}},
            {{"activation"}});
    else {
      f.Add(rotated ? "plain_swiglu" : "bf16_swiglu", {{"gate"}, {"up"}},
            {{"activation"}});
      if (rotated) {
        f.Add("rotate_down", {{"activation"}}, {{"activation"}});
        f.Add("bf16_down", {{"activation"}}, {{"activation"}});
      }
      f.Add("quantize", {{"activation"}}, {{"activation"}},
            c.intermediate_size);
    }
  }
  f.Writer(down, c.intermediate_size);
  f.Term(rules.directions, adapt::AddTerm::kAbliteration, "residual_direction",
         {{"hidden"}}, {{"hidden"}});
  return std::move(f.list);
}
}  // namespace gufo::models::qwen
