#pragma once

#include "src/core/adapt/add_term_plan.hpp"
#include "src/models/qwen/state.hpp"

namespace gufo::models::qwen {

enum TextMatrix : unsigned {
  Wq,
  Wk,
  Wv,
  Wqkv,
  Wgate,
  Wa,
  Wb,
  Wo,
  Ws,
  Wg,
  Wu,
  Wd,
  Head,
  WdPacked
};
inline constexpr auto text_matrices =
    std::to_array({&QwenLayerWeights::attn_q, &QwenLayerWeights::attn_k,
                   &QwenLayerWeights::attn_v, &QwenLayerWeights::attn_qkv,
                   &QwenLayerWeights::attn_gate, &QwenLayerWeights::ssm_alpha,
                   &QwenLayerWeights::ssm_beta, &QwenLayerWeights::attn_output,
                   &QwenLayerWeights::ssm_out, &QwenLayerWeights::ffn_gate,
                   &QwenLayerWeights::ffn_up, &QwenLayerWeights::ffn_down});

inline core::plan::LaunchList ReplayList(
    std::span<const QwenLayerWeights> layers, bool staged) {
  using namespace core::plan;
  LaunchList list;
  for (unsigned i = 0; i < layers.size(); ++i) {
    if (layers[i].is_full_attention)
      continue;
    const Buffer log{"replay", i}, scratch{"staged"}, state{"recurrent", i};
    list.inputs.insert(list.inputs.end(), {log, state});
    list.outputs.push_back(state);
    if (staged)
      list.launches.push_back(
          {"StageRows", Shape::PassRows(), {log}, {scratch}, i});
    list.launches.push_back({staged ? "StagedRecurrence" : "Recurrence",
                             Shape::PassRows(),
                             {staged ? scratch : log, state},
                             {state},
                             i});
  }
  return list;
}

using TextProgram = std::vector<core::plan::BoundLaunch>;

// Layer numbers and slot indices identify resident weights. Row extents and
// views of the active session are supplied by the frame at execution.
struct TextTerms {
  bool inputs{}, writer{}, gate{}, down{}, directions{};
};
struct TextFragment {
  core::plan::LaunchList list;
  unsigned layer;
  void Add(std::string_view family,
           std::initializer_list<core::plan::Buffer> in,
           std::initializer_list<core::plan::Buffer> out, unsigned cols = 0,
           unsigned inner = 0, unsigned operand = 0) {
    list.launches.push_back({family,
                             core::plan::Shape::PassRows(cols, inner, operand),
                             in, out, layer});
  }
  void Term(bool present, adapt::AddTerm kind, std::string_view family,
            std::initializer_list<core::plan::Buffer> inputs,
            std::initializer_list<core::plan::Buffer> outputs,
            unsigned cols = 0, unsigned inner = 0, unsigned operand = 0) {
    if (present)
      adapt::AppendAddTerm(
          list, kind,
          {family, core::plan::Shape::PassRows(cols, inner, operand), inputs,
           outputs, layer});
  }
};

inline core::plan::LaunchList TextCarry(unsigned layers, bool kvarn,
                                        bool packed_prefill) {
  TextFragment f{{}, 0};
  if (kvarn) {
    for (unsigned layer = 0; layer < layers; ++layer)
      f.list.inputs.push_back({"kv_tail", layer});
    f.list.outputs = f.list.inputs;
    f.list.launches.push_back(
        {packed_prefill ? "prepare_kvarn_prefill" : "prepare_kvarn_pass",
         core::plan::Shape::PassRows(), f.list.inputs, f.list.outputs});
  }
  return std::move(f.list);
}

inline core::plan::LaunchList TextEmbedding(bool prefill) {
  TextFragment f{{{{"tokens", 0, core::plan::Format::kI32}}, {{"hidden"}}, {}},
                 0};
  f.Add(prefill ? "batch_embed" : "embed",
        {{"tokens", 0, core::plan::Format::kI32}}, {{"hidden"}});
  f.Add("image", {{"hidden"}}, {{"hidden"}});
  return std::move(f.list);
}
inline core::plan::LaunchList TextHead(const QwenModelWeights& w, bool prefill,
                                       bool sample = true, bool terms = true) {
  TextFragment f{{{{"hidden"}}, {{sample ? "sampled" : "logits"}}, {}},
                 w.config.num_layers};
  f.Add(w.head_in_rotation ? "head_rotated" : "head_norm", {{"hidden"}},
        {{"normed"}});
  f.Add(w.output.exl3 ? "head_exl3" : "head", {{"normed"}}, {{"logits"}},
        w.config.vocab_size, w.config.hidden_size);
  f.Term(terms, adapt::AddTerm::kLora, "head_terms",
         {{"hidden"}, {"normed"}, {"logits"}}, {{"logits"}});
  if (sample)
    f.Add(prefill ? "prompt_argmax" : "argmax", {{"logits"}}, {{"sampled"}});
  return std::move(f.list);
}
inline core::plan::LaunchList DecodeMixer(const ModelConfig& c,
                                          const QwenLayerWeights& w, unsigned l,
                                          bool fused, bool kvarn, bool split,
                                          bool fused_norm, TextTerms t) {
  using core::plan::Buffer;
  const Buffer hidden{"hidden"}, x{"normed"}, qkv{"qkv"}, q{"q"}, k{"k"},
      v{"v"}, z{"gate"}, alpha{"alpha"}, beta{"beta"}, ctx{"context"},
      out{"writer"}, kv{"kv", l / c.full_attention_interval},
      state{"state", w.is_full_attention ? 0 : c.SsmLayerIndex(l)};
  const Buffer matrix{w.is_full_attention ? "q_weight" : "qkv_weight", l};
  TextFragment f{{{hidden, matrix, kv, state}, {out}, {}}, l};
  const auto ex = w.is_full_attention ? w.attn_q.exl3 : w.attn_qkv.exl3;
  f.Add(fused_norm           ? "input_norm_exl3"
        : w.rotation.attn_in ? "input_norm_rotated"
                             : "input_norm",
        {hidden}, {x});
  if (w.is_full_attention) {
    f.Add(ex ? "exl3_qkv" : "qkv", {matrix, x}, {qkv, k, v},
          2 * (c.AttentionSize() + c.num_key_value_heads * c.head_dim),
          c.hidden_size);
    f.Term(t.inputs, adapt::AddTerm::kLora, "qkv_terms", {x, qkv, k, v},
           {qkv, k, v});
    f.Add("unpack", {qkv}, {q, z});
    if (fused)
      f.Add("qk_rope_store", {q, k, v, kv}, {q, k, kv});
    else {
      if (!w.attn_q_norm.empty())
        f.Add("q_norm", {q}, {q});
      if (!w.attn_k_norm.empty())
        f.Add("k_norm", {k}, {k});
      f.Add("rope", {q, k}, {q, k});
    }
    if (kvarn)
      f.Add("tail_write", {k, v}, {kv});
    f.Add(kvarn   ? "kvarn_attention"
          : split ? "split_attention"
                  : "attention",
          {q, z, k, v, kv}, {ctx});
  } else {
    if (ex) {
      f.Add("exl3_qkvz", {matrix, x}, {qkv, z});
      f.Add("gemv", {x}, {alpha}, c.ssm_time_step_rank, c.hidden_size, Wa);
      f.Add("gemv", {x}, {beta}, c.ssm_time_step_rank, c.hidden_size, Wb);
    } else
      f.Add("ssm_inputs", {matrix, x}, {qkv, z, alpha, beta});
    f.Term(t.inputs, adapt::AddTerm::kLora, "ssm_terms",
           {x, qkv, z, alpha, beta}, {qkv, z, alpha, beta});
    f.Add("recurrence", {qkv, z, alpha, beta, state}, {state, ctx});
  }
  const bool attention = w.is_full_attention;
  if (attention ? w.rotation.attn_out_in : w.rotation.ssm_out_in)
    f.Add("rotate_writer", {ctx}, {ctx});
  f.Add((attention ? w.attn_output : w.ssm_out).exl3 ? "exl3" : "gemv", {ctx},
        {out}, c.hidden_size, attention ? c.AttentionSize() : c.ssm_inner_size,
        attention ? Wo : Ws);
  f.Term(t.writer, adapt::AddTerm::kLora, "writer_terms", {ctx, out}, {out});
  f.Term(t.directions, adapt::AddTerm::kAbliteration, "writer_direction", {out},
         {out});
  f.Add("writer_add", {hidden, out}, {hidden});
  return std::move(f.list);
}

inline core::plan::LaunchList DecodeFfn(const ModelConfig& c,
                                        const QwenLayerWeights& w, unsigned l,
                                        bool fused_norm, bool split_gate,
                                        bool down_term, TextTerms t) {
  using core::plan::Buffer;
  const Buffer h{"hidden"}, x{"normed"}, g{"gate"}, u{"up"}, a{"activation"},
      out{"ffn_out"};
  TextFragment f{{{h}, {h}, {}}, l};
  f.Add(fused_norm          ? "ffn_norm_exl3"
        : w.rotation.ffn_in ? "ffn_norm_rotated"
                            : "ffn_norm",
        {h}, {x});
  const bool ex = bool(w.ffn_gate.exl3);
  if (ex && !(split_gate || down_term))
    f.Add("exl3_mlp", {x}, {out});
  else {
    if (split_gate || ex) {
      if (ex)
        f.Add("exl3_gate_up", {x}, {g, u});
      else {
        f.Add("gemv", {x}, {g}, c.intermediate_size, c.hidden_size, Wg);
        f.Add("gemv", {x}, {u}, c.intermediate_size, c.hidden_size, Wu);
      }
      f.Term(t.gate, adapt::AddTerm::kLora, "gate_terms", {x, g, u}, {g, u});
      f.Add("swiglu", {g, u}, {a});
    } else
      f.Add("gate_swiglu", {x}, {a});
    if (w.rotation.ffn_down_in)
      f.Add("rotate_down", {a}, {a});
    f.Add(w.ffn_down.exl3 ? "exl3" : "gemv", {a}, {out}, c.hidden_size,
          c.intermediate_size, Wd);
    f.Term(t.down, adapt::AddTerm::kLora, "down_terms", {a, out}, {out});
  }
  f.Term(t.directions, adapt::AddTerm::kAbliteration, "mlp_direction", {out},
         {out});
  f.Add("ffn_add", {h, out}, {h});
  f.Term(t.directions, adapt::AddTerm::kAbliteration, "residual_direction", {h},
         {h});
  f.Add("tap", {h}, {});
  return std::move(f.list);
}
}  // namespace gufo::models::qwen
