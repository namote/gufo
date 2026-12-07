#pragma once

#include "src/families/decoder/binding.hpp"
#include "src/families/decoder/blocks.hpp"
#include "src/families/decoder/projection.hpp"
#include "src/models/qwen/state.hpp"

namespace gufo::models::qwen {

using families::decoder::binding::TextMatrix;
using enum TextMatrix;
inline constexpr auto text_matrices =
    std::to_array({&QwenLayerWeights::attn_q, &QwenLayerWeights::attn_k,
                   &QwenLayerWeights::attn_v, &QwenLayerWeights::attn_qkv,
                   &QwenLayerWeights::attn_gate, &QwenLayerWeights::ssm_alpha,
                   &QwenLayerWeights::ssm_beta, &QwenLayerWeights::attn_output,
                   &QwenLayerWeights::ssm_out, &QwenLayerWeights::ffn_gate,
                   &QwenLayerWeights::ffn_up, &QwenLayerWeights::ffn_down});

inline core::plan::LaunchList ReplayList(families::decoder::HybridLayers layers,
                                         bool staged) {
  using namespace core::plan;
  LaunchList list;
  for (const unsigned i : layers.StateLayers(true)) {
    const Buffer log{"replay", i}, scratch{"staged"}, state{"recurrent", i};
    list.inputs.insert(list.inputs.end(), {log, state});
    list.outputs.push_back(state);
    if (staged)
      list.Add("StageRows", {log}, {scratch}, i);
    families::decoder::AppendRecurrent(
        list,
        families::decoder::RowLaunch{i}(
            staged ? "StagedRecurrence" : "Recurrence",
            {staged ? scratch : log}, {}),
        state);
  }
  return list;
}

using TextProgram = std::vector<core::plan::BoundLaunch>;

// Layer numbers and slot indices identify resident weights. Row extents and
// views of the active session are supplied by the frame at execution.
struct TextTerms {
  bool inputs{}, writer{}, gate{}, down{}, directions{};
};
using families::decoder::Fragment;

inline core::plan::LaunchList TextCarry(unsigned layers, bool kvarn,
                                        bool packed_prefill) {
  Fragment f{{}, 0};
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
  Fragment f{{{{"tokens", 0, core::plan::Format::kI32}}, {{"hidden"}}, {}}, 0};
  f.Add(prefill ? "batch_embed" : "embed",
        {{"tokens", 0, core::plan::Format::kI32}}, {{"hidden"}});
  f.Add("image", {{"hidden"}}, {{"hidden"}});
  return std::move(f.list);
}
inline core::plan::LaunchList TextHead(const QwenModelWeights& w, bool prefill,
                                       bool sample = true, bool terms = true) {
  Fragment f{{{{"hidden"}}, {{sample ? "sampled" : "logits"}}, {}},
             w.config.num_layers};
  f.Add(w.head_in_rotation ? "head_rotated" : "head_norm", {{"hidden"}},
        {{"normed"}});
  families::decoder::AppendProjection(
      f.list,
      f.Op(families::decoder::HasDescriptorProjection(
               w.output, w.config.vocab_size, w.config.hidden_size)
               ? "head_exl3"
               : "head",
           {{"normed"}}, {{"logits"}}, w.config.vocab_size,
           w.config.hidden_size),
      f.Op(terms ? "head_terms" : "", {{"hidden"}, {"normed"}, {"logits"}},
           {{"logits"}}));
  if (sample)
    f.Add(prefill ? "prompt_argmax" : "argmax", {{"logits"}}, {{"sampled"}});
  return std::move(f.list);
}
inline core::plan::LaunchList DecodeMixer(const ModelConfig& c,
                                          const QwenLayerWeights& w, unsigned l,
                                          bool fused, bool kvarn, bool split,
                                          bool fused_norm, TextTerms t) {
  using core::plan::Buffer;
  const auto mixer = c.Decoder().At(l).mixer;
  const bool attention = !mixer.recurrent;
  const Buffer hidden{"hidden"}, x{"normed"}, qkv{"qkv"}, q{"q"}, k{"k"},
      v{"v"}, z{"gate"}, alpha{"alpha"}, beta{"beta"}, ctx{"context"},
      out{"writer"}, kv{"kv", c.Decoder().AttentionBefore(l)},
      state{"state", attention ? 0 : c.SsmLayerIndex(l)};
  const Buffer matrix{attention ? "q_weight" : "qkv_weight", l};
  Fragment f{{{hidden, matrix, kv, state}, {out}, {}}, l};
  const bool grouped = families::decoder::HasDescriptorProjection(
      attention ? w.attn_q : w.attn_qkv,
      attention ? 2 * c.AttentionSize() : c.SsmQkvSize(), c.hidden_size);
  const unsigned writer_in = attention ? c.AttentionSize() : c.ssm_inner_size;
  families::decoder::Normalized(
      [&] {
        f.Add(fused_norm           ? "input_norm_exl3"
              : w.rotation.attn_in ? "input_norm_rotated"
                                   : "input_norm",
              {hidden}, {x});
      },
      [&] {
        mixer.Select(
            [&] {
              f.Add(
                  grouped ? "exl3_qkv" : "qkv", {matrix, x}, {qkv, k, v},
                  2 * (c.AttentionSize() + c.num_key_value_heads * c.head_dim),
                  c.hidden_size);
              f.Term(t.inputs, adapt::AddTerm::kLora, "qkv_terms",
                     {x, qkv, k, v}, {qkv, k, v});
              f.Add("unpack", {qkv}, {q, z});
              if (fused)
                f.Add("qk_rope_store", {q, k, v, kv}, {q, k, kv});
              else {
                families::decoder::AppendNormRope(
                    f, q, k, w.attn_q_norm.empty() ? "" : "q_norm",
                    w.attn_k_norm.empty() ? "" : "k_norm", "rope");
              }
              if (kvarn)
                f.Add("tail_write", {k, v}, {kv});
              families::decoder::AppendAttention(
                  {"attention", "kvarn_attention", "split_attention"},
                  {kvarn, split}, [&](auto name, bool, unsigned) {
                    f.Add(name, {q, z, k, v, kv}, {ctx});
                  });
            },
            [&] {
              if (grouped) {
                f.Add("exl3_qkvz", {matrix, x}, {qkv, z});
                f.Add("gemv", {x}, {alpha}, c.ssm_time_step_rank, c.hidden_size,
                      Wa);
                f.Add("gemv", {x}, {beta}, c.ssm_time_step_rank, c.hidden_size,
                      Wb);
              } else
                f.Add("ssm_inputs", {matrix, x}, {qkv, z, alpha, beta});
              f.Term(t.inputs, adapt::AddTerm::kLora, "ssm_terms",
                     {x, qkv, z, alpha, beta}, {qkv, z, alpha, beta});
              families::decoder::AppendRecurrent(
                  f.list, f.Op("recurrence", {qkv, z, alpha, beta}, {}), state,
                  {}, {}, {ctx});
            });
        if (attention ? w.rotation.attn_out_in : w.rotation.ssm_out_in)
          f.Add("rotate_writer", {ctx}, {ctx});
        families::decoder::AppendProjection(
            f.list,
            f.Op(families::decoder::HasDescriptorProjection(
                     attention ? w.attn_output : w.ssm_out, c.hidden_size,
                     writer_in)
                     ? "exl3"
                     : "gemv",
                 {ctx}, {out}, c.hidden_size, writer_in, attention ? Wo : Ws),
            f.Op(t.writer ? "writer_terms" : "", {ctx, out}, {out}));
      },
      [&] {
        families::decoder::AppendResidual(
            f.list, f.Op("writer_add", {hidden, out}, {hidden}),
            f.Op(t.directions ? "writer_direction" : "", {out}, {out}));
      });
  return std::move(f.list);
}

inline core::plan::LaunchList DecodeFfn(const ModelConfig& c,
                                        const QwenLayerWeights& w, unsigned l,
                                        bool fused_norm, bool split_gate,
                                        bool down_term, TextTerms t) {
  using core::plan::Buffer;
  const Buffer h{"hidden"}, x{"normed"}, g{"gate"}, u{"up"}, a{"activation"},
      out{"ffn_out"};
  Fragment f{{{h}, {h}, {}}, l};
  families::decoder::Normalized(
      [&] {
        f.Add(fused_norm          ? "ffn_norm_exl3"
              : w.rotation.ffn_in ? "ffn_norm_rotated"
                                  : "ffn_norm",
              {h}, {x});
      },
      [&] {
        const bool grouped = families::decoder::HasDescriptorProjection(
            w.ffn_gate, c.intermediate_size, c.hidden_size);
        if (grouped && !(split_gate || down_term))
          f.Add("exl3_mlp", {x}, {out});
        else {
          families::decoder::Mlp mlp{};
          if (split_gate || grouped) {
            if (grouped)
              mlp.gate = f.Op("exl3_gate_up", {x}, {g, u});
            else {
              mlp.gate = f.Op("gemv", {x}, {g}, c.intermediate_size,
                              c.hidden_size, Wg);
              mlp.up = f.Op("gemv", {x}, {u}, c.intermediate_size,
                            c.hidden_size, Wu);
            }
            mlp.gate_term = f.Op(t.gate ? "gate_terms" : "", {x, g, u}, {g, u});
            mlp.activation = f.Op("swiglu", {g, u}, {a});
          } else
            mlp.gate = f.Op("gate_swiglu", {x}, {a});
          families::decoder::AppendDenseMlp(f.list, std::move(mlp));
          if (w.rotation.ffn_down_in)
            f.Add("rotate_down", {a}, {a});
          families::decoder::AppendProjection(
              f.list,
              f.Op(families::decoder::HasDescriptorProjection(
                       w.ffn_down, c.hidden_size, c.intermediate_size)
                       ? "exl3"
                       : "gemv",
                   {a}, {out}, c.hidden_size, c.intermediate_size, Wd),
              f.Op(t.down ? "down_terms" : "", {a, out}, {out}));
        }
      },
      [&] {
        families::decoder::AppendResidual(
            f.list, f.Op("ffn_add", {h, out}, {h}),
            f.Op(t.directions ? "mlp_direction" : "", {out}, {out}),
            f.Op(t.directions ? "residual_direction" : "", {h}, {h}));
        f.Add("tap", {h}, {});
      });
  return std::move(f.list);
}
}  // namespace gufo::models::qwen
