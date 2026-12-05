#include "src/models/qwen4exp/adaptation.hpp"

#include <array>

namespace gufo::models::qwen4exp {
namespace {

using adapt::ExpertGate;
using adapt::MatrixRole;
using adapt::MatrixRule;

// Hugging Face module paths: text-only checkpoints ("model.layers") and the
// multimodal ones ("model.language_model.layers").
#define QFN_LAYER(path) \
  {"model.layers.{L}." path, "model.language_model.layers.{L}." path}

constexpr MatrixRule kHead{
    "output.weight", MatrixRole::kOutputHead, ExpertGate::kNone, {"lm_head"}};

// Full-attention layers. attn_q holds the query and its output gate.
constexpr std::array kAttention = {
    MatrixRule{"blk.{L}.attn_q.weight", MatrixRole::kAttnQ, ExpertGate::kNone,
               QFN_LAYER("self_attn.q_proj")},
    MatrixRule{"blk.{L}.attn_k.weight", MatrixRole::kAttnK, ExpertGate::kNone,
               QFN_LAYER("self_attn.k_proj")},
    MatrixRule{"blk.{L}.attn_v.weight", MatrixRole::kAttnV, ExpertGate::kNone,
               QFN_LAYER("self_attn.v_proj")},
    MatrixRule{"blk.{L}.attn_output.weight", MatrixRole::kAttnOut,
               ExpertGate::kNone, QFN_LAYER("self_attn.o_proj")},
    MatrixRule{"blk.{L}.indexer.q_proj.weight", MatrixRole::kIndexerQ,
               ExpertGate::kNone, QFN_LAYER("self_attn.indexer.q_proj")},
    MatrixRule{"blk.{L}.indexer.k_proj.weight", MatrixRole::kIndexerK,
               ExpertGate::kNone, QFN_LAYER("self_attn.indexer.k_proj")},
};

// Gated DeltaNet layers. The Hugging Face in_proj_qkvz / in_proj_ba
// interleave per head group, which llama.cpp's converter reorders into
// these tensors; a PEFT adapter on them needs that conversion first
// (convert_lora_to_gguf), so only out_proj maps directly.
constexpr std::array kLinear = {
    MatrixRule{"blk.{L}.attn_qkv.weight", MatrixRole::kAttnQkv},
    MatrixRule{"blk.{L}.attn_gate.weight", MatrixRole::kAttnGate},
    MatrixRule{"blk.{L}.ssm_beta.weight", MatrixRole::kSsmBeta},
    MatrixRule{"blk.{L}.ssm_alpha.weight", MatrixRole::kSsmAlpha},
    MatrixRule{"blk.{L}.ssm_out.weight", MatrixRole::kSsmOut, ExpertGate::kNone,
               QFN_LAYER("linear_attn.out_proj")},
};

// MoE: the routed experts' down output is weighted after the projection
// (MoeEpilogue), the shared expert by its sigmoid scalar gate.
constexpr std::array kMoe = {
    MatrixRule{"blk.{L}.ffn_gate_inp.weight", MatrixRole::kRouter,
               ExpertGate::kNone, QFN_LAYER("mlp.gate")},
    MatrixRule{"blk.{L}.ffn_gate_exps.weight", MatrixRole::kExpertGate,
               ExpertGate::kWeightAfterDown,
               QFN_LAYER("mlp.experts.{E}.gate_proj")},
    MatrixRule{"blk.{L}.ffn_up_exps.weight", MatrixRole::kExpertUp,
               ExpertGate::kWeightAfterDown,
               QFN_LAYER("mlp.experts.{E}.up_proj")},
    MatrixRule{"blk.{L}.ffn_down_exps.weight", MatrixRole::kExpertDown,
               ExpertGate::kWeightAfterDown,
               QFN_LAYER("mlp.experts.{E}.down_proj")},
    MatrixRule{"blk.{L}.ffn_gate_shexp.weight", MatrixRole::kSharedGate,
               ExpertGate::kSharedScalarGate,
               QFN_LAYER("mlp.shared_expert.gate_proj")},
    MatrixRule{"blk.{L}.ffn_up_shexp.weight", MatrixRole::kSharedUp,
               ExpertGate::kSharedScalarGate,
               QFN_LAYER("mlp.shared_expert.up_proj")},
    MatrixRule{"blk.{L}.ffn_down_shexp.weight", MatrixRole::kSharedDown,
               ExpertGate::kSharedScalarGate,
               QFN_LAYER("mlp.shared_expert.down_proj")},
};

// The MTP block (blk.{num_layers}, in the draft sidecar).
constexpr MatrixRule kMtpProj{"blk.{L}.nextn.eh_proj.weight",
                              MatrixRole::kMtpProj};

#undef QFN_LAYER

}  // namespace

bool LoraHooked(adapt::MatrixRole role, [[maybe_unused]] bool exl3) noexcept {
  switch (role) {
    case MatrixRole::kOutputHead:
    case MatrixRole::kAttnQ:
    case MatrixRole::kAttnK:
    case MatrixRole::kAttnV:
    case MatrixRole::kAttnQkv:
    case MatrixRole::kAttnGate:
    case MatrixRole::kAttnOut:
    case MatrixRole::kSsmBeta:
    case MatrixRole::kSsmAlpha:
    case MatrixRole::kSsmOut:
    case MatrixRole::kIndexerQ:
    case MatrixRole::kIndexerK:
    case MatrixRole::kRouter:
    case MatrixRole::kSharedGate:
    case MatrixRole::kSharedUp:
    case MatrixRole::kSharedDown:
      return true;
    // GGUF experts take the per-projection route (route::kRoutedFused);
    // EXL3 experts the routed GEMV route with the deltas added to its raw
    // dots, B folded into the output basis (route::kExl3Routed).
    case MatrixRole::kExpertGate:
    case MatrixRole::kExpertUp:
    case MatrixRole::kExpertDown:
    // eh_proj runs as two halves (embedding rows, and each HC stream's
    // hidden rows): A splits into its column halves over one B.
    case MatrixRole::kMtpProj:
      return true;
    // Dense FFN, embedding rows and fused expert gate|up rows do not exist
    // here.
    case MatrixRole::kExpertGateUp:
    case MatrixRole::kEmbedding:
    case MatrixRole::kFfnGate:
    case MatrixRole::kFfnUp:
    case MatrixRole::kFfnDown:
    case MatrixRole::kCount:
      return false;
  }
  return false;
}

std::shared_ptr<const adapt::AdaptationSchema> AdaptationSchemaFor(
    const Config& c, bool exl3) {
  auto s = std::make_shared<adapt::AdaptationSchema>("qwen4exp", c.hidden_size,
                                                     c.num_layers);
  // Every hooked route hands the hook the plain F32 input rows, also on
  // EXL3 (its dense projections rotate inside the kernel; the route rules
  // keep producers from leaving only rotated or staged rows), so no adapter
  // needs the Hadamard rotation folded into A.
  const auto basis = adapt::InputBasis::kPlain;
  // The MTP block has no Hugging Face module path of the trunk's form.
  bool trunk = true;
  const auto add = [&](MatrixRule rule, std::uint32_t layer, std::uint32_t in,
                       std::uint32_t out, std::uint32_t experts = 0) {
    if (!trunk)
      rule.peft = {};
    s->Add(rule,
           layer == adapt::kGlobalLayer ? adapt::kGlobalLayer
                                        : static_cast<std::uint16_t>(layer),
           in, out, experts, basis, LoraHooked(rule.role, exl3));
  };
  const std::uint32_t hidden = c.hidden_size;
  // The head reads the plain normed rows on every route (GGUF and EXL3).
  s->Add(kHead, adapt::kGlobalLayer, hidden, c.vocab_size, 0,
         adapt::InputBasis::kPlain, LoraHooked(kHead.role, exl3));
  const auto attention = [&](std::uint32_t l) {
    const std::array<std::array<std::uint32_t, 2>, kAttention.size()> dims = {{
        {hidden, 2 * c.AttentionQDim()},
        {hidden, c.AttentionKvDim()},
        {hidden, c.AttentionKvDim()},
        {c.AttentionQDim(), hidden},
        {hidden, c.indexer_heads * c.indexer_head_dim},
        {hidden, c.indexer_head_dim},
    }};
    for (std::size_t i = 0; i < kAttention.size(); ++i)
      add(kAttention[i], l, dims[i][0], dims[i][1]);
  };
  const auto moe = [&](std::uint32_t l) {
    add(kMoe[0], l, hidden, c.num_experts);
    add(kMoe[1], l, hidden, c.expert_ff, c.num_experts);
    add(kMoe[2], l, hidden, c.expert_ff, c.num_experts);
    add(kMoe[3], l, c.expert_ff, hidden, c.num_experts);
    add(kMoe[4], l, hidden, c.shared_expert_ff);
    add(kMoe[5], l, hidden, c.shared_expert_ff);
    add(kMoe[6], l, c.shared_expert_ff, hidden);
  };
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    if (c.IsLinearLayer(l)) {
      add(kLinear[0], l, hidden, c.SsmConvChannels());
      add(kLinear[1], l, hidden, c.SsmValueDim());
      add(kLinear[2], l, hidden, c.ssm_num_v_heads);
      add(kLinear[3], l, hidden, c.ssm_num_v_heads);
      add(kLinear[4], l, c.SsmValueDim(), hidden);
    } else {
      attention(l);
    }
    moe(l);
  }
  // The MTP block: an attention layer with its own MoE and input projection.
  const std::uint32_t mtp = c.num_layers;
  trunk = false;
  attention(mtp);
  moe(mtp);
  add(kMtpProj, mtp, 2 * hidden, hidden);
  return s;
}

}  // namespace gufo::models::qwen4exp
