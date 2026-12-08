#pragma once

#include "src/kernels/rocm/gemm/prefill_formats.hpp"
#include "src/kernels/rocm/gemm/prefill_fp16.hpp"
#include "src/models/qwen/gemm_route.hpp"
#include "src/models/qwen/launch_plan.hpp"

namespace gufo::models::qwen {

inline const auto& PromptWeight(const QwenLayerWeights& w, TextMatrix m) {
  return w.*text_matrices[m == WdPacked ? Wd : m];
}
inline bool PromptQuant(const QwenTensorRef& w) {
  return quant::SupportsBlockDot(w.type);
}
enum PromptShape : unsigned {
  LargeExl3Wmma = hip::detail::kLargeDescriptorRows,
  SmallExl3Wmma = hip::detail::kSmallDescriptorRows,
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
      directions{};
};
struct PromptFragment : Fragment {
  const ModelConfig& c;
  const QwenLayerWeights& w;
  unsigned key;
  PromptRules rules;
  bool half() const { return key & Half; }
  static constexpr std::string_view slots[] = {"qg", "k",     "v",    "qkv",
                                               "z",  "alpha", "beta", "ao",
                                               "so", "gate",  "up",   "down"};
  core::plan::Launch Matrix(TextMatrix r, unsigned m, unsigned k) {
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
    const auto op = [&](auto name) {
      return Op(name, {resident, x}, {y}, m, k, r);
    };
    if (families::decoder::HasDescriptorProjection(weight, m, k)) {
      const auto bucket =
          hip::detail::DescriptorPrefillBand(weight.exl3, SIZE_MAX);
      return op(key & bucket ? "exl3_wmma" : "exl3");
    }
    if (half())
      return op("half_gemm");
    switch (
        ResolveQwenGemmRoute({weight.type, 1, m, k, QwenGemmMode::kHipPrefill})
            .route) {
      case QwenGemmRoute::kHipPrefillBf16Fp32:
        return op("bf16_gemm");
      case QwenGemmRoute::kHipPrefillF32Blas:
        return op("f32_gemm");
      case QwenGemmRoute::kHipPrefillQuantDirect:
        return op("q8_gemm");
      default:
        throw std::invalid_argument("unsupported Qwen prompt matrix");
    }
  }
  void MatrixOp(TextMatrix role, unsigned m, unsigned k) {
    auto matrix = Matrix(role, m, k);
    families::decoder::AppendProjection(list, std::move(matrix));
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
    const bool folded = half() && !(key & Direction);
    const auto target = folded ? core::plan::Buffer{"hidden"} : y;
    auto matrix = folded ? Op("half_residual", {x, {"hidden"}}, {target},
                              c.hidden_size, k, r)
                         : Matrix(r, c.hidden_size, k);
    core::plan::Launch term{};
    if (key & (mlp ? DownTerms : WriterTerms))
      term = Op(half() ? "half_writer_terms" : "writer_terms", {x, target},
                {target}, c.hidden_size, k, r);
    families::decoder::AppendProjection(list, std::move(matrix),
                                        std::move(term));
    if (!folded) {
      auto direction =
          Op(rules.directions ? "writer_direction" : "", {y}, {y}, 0, 0, r);
      if (mlp || half())
        families::decoder::AppendResidual(
            list, Op("residual", {{"hidden"}, y}, {{"hidden"}}, 0, 0, r),
            std::move(direction));
      else if (rules.directions)
        adapt::AppendAddTerm(list, adapt::AddTerm::kAbliteration,
                             std::move(direction));
    }
  }
};
inline core::plan::LaunchList PromptMixer(const ModelConfig& c,
                                          const QwenLayerWeights& w, unsigned l,
                                          unsigned key, PromptRules rules) {
  using core::plan::Buffer;
  PromptFragment f{{{{{"hidden"}}, {{"hidden"}}, {}}, l}, c, w, key, rules};
  const auto mixer = c.Decoder().At(l).mixer;
  const bool attn = !mixer.recurrent;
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
  mixer.Select(
      [&] {
        const unsigned kv = c.head_dim * c.num_key_value_heads;
        f.MatrixOp(Wq, 2 * width, c.hidden_size);
        f.MatrixOp(Wk, kv, c.hidden_size);
        f.MatrixOp(Wv, kv, c.hidden_size);
        if (key & InputTerms)
          f.Term(true, adapt::AddTerm::kLora,
                 f.half() ? "half_qkv_terms" : "qkv_terms",
                 {{"normed"}, {"qg"}, {"k"}, {"v"}}, {{"qg"}, {"k"}, {"v"}});
        f.Add("unpack", {{"qg"}}, {{"q"}, {"z"}});
        Buffer cache{"kv", c.Decoder().AttentionBefore(l)};
        f.list.inputs.push_back(cache);
        if (rules.fused_qk)
          f.Add("qk_store", {{"q"}, {"k"}, {"v"}, cache},
                {{"q"}, {"k"}, cache});
        else {
          families::decoder::AppendNormRope(
              f, Buffer{"q"}, Buffer{"k"},
              w.attn_q_norm.empty() ? "" : "q_norm",
              w.attn_k_norm.empty() ? "" : "k_norm", "rope");
        }
        families::decoder::AppendAttention(
            {"attention", key & KvarnShort ? "kvarn_pass" : "kvarn_prefill",
             "wmma"},
            {rules.kvarn, rules.wmma}, [&](auto name, bool, unsigned) {
              f.Add(name, {{"q"}, {"k"}, {"v"}, {"z"}, cache},
                    {{"context"}, cache});
            });
        if (w.rotation.attn_out_in)
          f.Add("rotate_writer", {{"context"}}, {{"context"}}, 0, width, Wo);
      },
      [&] {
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
        const unsigned epilogue =
            (f.half() ? 2u : 0u) |
            (!f.half() && !(key & WriterTerms) && PromptQuant(w.ssm_out) &&
                     rules.epilogue_q8
                 ? 1u
                 : 0u);
        families::decoder::AppendRecurrent(
            f.list,
            f.Op(rules.split_ssm ? "row_split" : "recur",
                 {{"qkv"}, {"z"}, {"alpha"}, {"beta"}}, {}, 0, 0, epilogue),
            state, {}, {}, {{"context"}});
        if (!rules.split_ssm && w.rotation.ssm_out_in)
          f.Add("rotate_writer", {{"context"}}, {{"context"}}, 0, width, Ws);
      });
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
  const auto writer = c.Decoder().Recurrent(l) ? Ws : Wo;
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
  using core::plan::Buffer;
  const Buffer in{"normed"}, gate{"gate"}, up{"up"}, act{"activation"};
  families::decoder::Mlp mlp{};
  bool packed = false, convert_activation = false;
  const auto matrix = [&](TextMatrix role) {
    return f.Matrix(role, c.intermediate_size, c.hidden_size);
  };
  if (f.half() && !(rotated || (key & GateTerms))) {
    packed = true;
    if (hip::SupportsDualHalfGate(w.ffn_gate.type, w.ffn_up.type,
                                  c.hidden_size))
      mlp.gate = f.Op("half_pair", {in}, {act});
    else {
      mlp.gate = matrix(Wg);
      mlp.up = f.Op("half_up_swiglu", {gate, in}, {act});
    }
  } else if (!f.half() && paired &&
             hip::detail::SupportsTiledSwiGluWeights(w.ffn_gate.type,
                                                     c.hidden_size) &&
             (key & Dual) && !(key & (GateTerms | DownTerms)) && !rotated &&
             PromptQuant(w.ffn_down)) {
    mlp.gate = f.Op("pair_q8_swiglu", {in}, {act});
    packed = true;
  } else {
    if (!f.half() && paired)
      mlp.gate = f.Op("pair_q8", {in}, {gate, up});
    else {
      mlp.gate = matrix(Wg);
      mlp.up = matrix(Wu);
    }
    if (key & GateTerms)
      mlp.gate_term = f.Op(f.half() ? "half_gate_terms" : "gate_terms",
                           {in, gate, up}, {gate, up});
    const bool q8 = !(key & DownTerms) && PromptQuant(w.ffn_down);
    const auto activation =
        f.half() ? (rotated ? "half_rotate_swiglu" : "half_swiglu")
        : q8     ? (rotated ? "rotate_q8_swiglu" : "q8_swiglu")
                 : (rotated ? "plain_swiglu" : "bf16_swiglu");
    mlp.activation = f.Op(activation, {gate, up}, {act});
    convert_activation = !f.half() && !q8;
  }
  families::decoder::AppendDenseMlp(f.list, std::move(mlp));
  if (convert_activation) {
    if (rotated) {
      f.Add("rotate_down", {act}, {act});
      f.Add("bf16_down", {act}, {act});
    }
    f.Add("quantize", {act}, {act}, c.intermediate_size);
  }
  f.Writer(packed ? WdPacked : Wd, c.intermediate_size);
  f.Term(rules.directions, adapt::AddTerm::kAbliteration, "residual_direction",
         {{"hidden"}}, {{"hidden"}});
  return std::move(f.list);
}
}  // namespace gufo::models::qwen
