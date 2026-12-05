#include "src/models/qwen/adaptation.hpp"

#include <array>

#include "src/core/quant/rotation.hpp"

namespace gufo::models::qwen {
namespace {

using adapt::ExpertGate;
using adapt::MatrixRole;
using adapt::MatrixRule;

// Hugging Face module paths: text-only checkpoints ("model.layers") and the
// multimodal ones ("model.language_model.layers").
#define QWEN_LAYER(path) \
  {"model.layers.{L}." path, "model.language_model.layers.{L}." path}

constexpr MatrixRule kHead{
    "output.weight", MatrixRole::kOutputHead, ExpertGate::kNone, {"lm_head"}};

// Full-attention layers. attn_q holds each head's query and output gate,
// in the Hugging Face q_proj row order (UnpackQG splits them at run time).
constexpr std::array kAttention = {
    MatrixRule{"blk.{L}.attn_q.weight", MatrixRole::kAttnQ, ExpertGate::kNone,
               QWEN_LAYER("self_attn.q_proj")},
    MatrixRule{"blk.{L}.attn_k.weight", MatrixRole::kAttnK, ExpertGate::kNone,
               QWEN_LAYER("self_attn.k_proj")},
    MatrixRule{"blk.{L}.attn_v.weight", MatrixRole::kAttnV, ExpertGate::kNone,
               QWEN_LAYER("self_attn.v_proj")},
    MatrixRule{"blk.{L}.attn_output.weight", MatrixRole::kAttnOut,
               ExpertGate::kNone, QWEN_LAYER("self_attn.o_proj")},
};

// Gated DeltaNet layers. llama.cpp's converter reorders the value heads of
// in_proj_qkv/z/a/b and the input columns of out_proj (grouped to tiled
// layout when the value heads outnumber the key heads, as in the 27B), so a
// PEFT adapter on linear_attn needs that conversion first
// (convert_lora_to_gguf): no PEFT path maps onto these tensors.
constexpr std::array kLinear = {
    MatrixRule{"blk.{L}.attn_qkv.weight", MatrixRole::kAttnQkv},
    MatrixRule{"blk.{L}.attn_gate.weight", MatrixRole::kAttnGate},
    MatrixRule{"blk.{L}.ssm_alpha.weight", MatrixRole::kSsmAlpha},
    MatrixRule{"blk.{L}.ssm_beta.weight", MatrixRole::kSsmBeta},
    MatrixRule{"blk.{L}.ssm_out.weight", MatrixRole::kSsmOut},
};

constexpr std::array kFfn = {
    MatrixRule{"blk.{L}.ffn_gate.weight", MatrixRole::kFfnGate,
               ExpertGate::kNone, QWEN_LAYER("mlp.gate_proj")},
    MatrixRule{"blk.{L}.ffn_up.weight", MatrixRole::kFfnUp, ExpertGate::kNone,
               QWEN_LAYER("mlp.up_proj")},
    MatrixRule{"blk.{L}.ffn_down.weight", MatrixRole::kFfnDown,
               ExpertGate::kNone, QWEN_LAYER("mlp.down_proj")},
};

#undef QWEN_LAYER

}  // namespace

bool LoraHooked(adapt::MatrixRole role) noexcept {
  switch (role) {
    case MatrixRole::kOutputHead:
    case MatrixRole::kAttnQ:
    case MatrixRole::kAttnK:
    case MatrixRole::kAttnV:
    case MatrixRole::kAttnOut:
    case MatrixRole::kAttnQkv:
    case MatrixRole::kAttnGate:
    case MatrixRole::kSsmAlpha:
    case MatrixRole::kSsmBeta:
    case MatrixRole::kSsmOut:
    case MatrixRole::kFfnGate:
    case MatrixRole::kFfnUp:
    case MatrixRole::kFfnDown:
      return true;
    // Embedding rows are a lookup, not a matrix product; the dense model has
    // no router, experts, indexer or MTP projection on its served routes.
    case MatrixRole::kEmbedding:
    case MatrixRole::kIndexerQ:
    case MatrixRole::kIndexerK:
    case MatrixRole::kRouter:
    case MatrixRole::kExpertGate:
    case MatrixRole::kExpertUp:
    case MatrixRole::kExpertDown:
    case MatrixRole::kSharedGate:
    case MatrixRole::kSharedUp:
    case MatrixRole::kSharedDown:
    case MatrixRole::kMtpProj:
    case MatrixRole::kExpertGateUp:
    case MatrixRole::kCount:
      return false;
  }
  return false;
}

std::shared_ptr<const adapt::AdaptationSchema> AdaptationSchemaFor(
    const ModelConfig& c) {
  auto s = std::make_shared<adapt::AdaptationSchema>(
      c.architecture, c.hidden_size, c.num_layers);
  // The hooks read the input rows each route materialises: plain rows, or a
  // prism-rotated group's rotated rows, into which the runtime folds A at
  // upload (src/models/qwen/hip/lora.cpp); the schema stays in the file's
  // basis.
  const auto add = [&](const MatrixRule& rule, std::uint32_t layer,
                       std::uint32_t in, std::uint32_t out) {
    s->Add(rule,
           layer == adapt::kGlobalLayer ? adapt::kGlobalLayer
                                        : static_cast<std::uint16_t>(layer),
           in, out, 0, adapt::InputBasis::kPlain, LoraHooked(rule.role));
  };
  const std::uint32_t hidden = c.hidden_size;
  add(kHead, adapt::kGlobalLayer, hidden, c.vocab_size);
  const std::uint32_t kv = c.num_key_value_heads * c.head_dim;
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    if (IsFullAttentionLayer(c, l)) {
      add(kAttention[0], l, hidden, 2 * c.AttentionSize());
      add(kAttention[1], l, hidden, kv);
      add(kAttention[2], l, hidden, kv);
      add(kAttention[3], l, c.AttentionSize(), hidden);
    } else {
      add(kLinear[0], l, hidden, c.SsmQkvSize());
      add(kLinear[1], l, hidden, c.ssm_inner_size);
      add(kLinear[2], l, hidden, c.ssm_time_step_rank);
      add(kLinear[3], l, hidden, c.ssm_time_step_rank);
      add(kLinear[4], l, c.ssm_inner_size, hidden);
    }
    add(kFfn[0], l, hidden, c.intermediate_size);
    add(kFfn[1], l, hidden, c.intermediate_size);
    add(kFfn[2], l, c.intermediate_size, hidden);
  }
  return s;
}

const std::uint32_t* LoraInputSigns(const QwenModelWeights& weights,
                                    adapt::MatrixId id) noexcept {
  if (id.layer == adapt::kGlobalLayer || id.layer >= weights.layers.size())
    return nullptr;
  const auto& r = weights.layers[id.layer].rotation;
  switch (id.role) {
    case MatrixRole::kAttnQ:
    case MatrixRole::kAttnK:
    case MatrixRole::kAttnV:
    case MatrixRole::kAttnQkv:
    case MatrixRole::kAttnGate:
    case MatrixRole::kSsmAlpha:
    case MatrixRole::kSsmBeta:
      return r.attn_in;
    case MatrixRole::kAttnOut:
      return r.attn_out_in;
    case MatrixRole::kSsmOut:
      return r.ssm_out_in;
    case MatrixRole::kFfnGate:
    case MatrixRole::kFfnUp:
      return r.ffn_in;
    case MatrixRole::kFfnDown:
      return r.ffn_down_in;
    default:
      return nullptr;
  }
}

bool FoldLoraInputRotation(std::span<float> a, std::uint32_t rank,
                           std::uint32_t in, const std::uint32_t* signs) {
  if (signs == nullptr)
    return true;
  if (in == 0 || in % 128 != 0 || a.size() != std::size_t{rank} * in)
    return false;
  const std::span<const std::uint32_t> bits(
      signs, quant::rotation::PackedSignWords(in));
  for (std::uint32_t r = 0; r < rank; ++r)
    quant::rotation::RotateRow(a.subspan(std::size_t{r} * in, in), bits);
  return true;
}

}  // namespace gufo::models::qwen
