#include "src/models/inkling2/adaptation.hpp"

#include <array>
#include <cstdint>

namespace gufo::models::inkling2 {
namespace {

using adapt::ExpertGate;
using adapt::MatrixRole;
using adapt::MatrixRule;

// Hugging Face module paths (tools/inkling2/convert.py, prefix "model.llm.").
#define INKLING2_LAYER(path) {"model.llm.layers.{L}." path}

constexpr MatrixRule kHead{"output.weight",
                           MatrixRole::kOutputHead,
                           ExpertGate::kNone,
                           {"model.llm.unembed"}};

constexpr std::array kAttention = {
    MatrixRule{"blk.{L}.attn_q.weight", MatrixRole::kAttnQ, ExpertGate::kNone,
               INKLING2_LAYER("attn.wq_du")},
    MatrixRule{"blk.{L}.attn_k.weight", MatrixRole::kAttnK, ExpertGate::kNone,
               INKLING2_LAYER("attn.wk_dv")},
    MatrixRule{"blk.{L}.attn_v.weight", MatrixRole::kAttnV, ExpertGate::kNone,
               INKLING2_LAYER("attn.wv_dv")},
    MatrixRule{"blk.{L}.attn_gate.weight", MatrixRole::kAttnGate,
               ExpertGate::kNone, INKLING2_LAYER("attn.gate_attn")},
    MatrixRule{"blk.{L}.attn_output.weight", MatrixRole::kAttnOut,
               ExpertGate::kNone, INKLING2_LAYER("attn.wo_ud")},
};

// The experts are one stacked parameter each (mlp.experts.w13_weight,
// w2_weight), which PEFT does not wrap: GGUF LoRAs only. Each expert's
// output is weighted after down (sigmoid routing; the fast kernels fold the
// weight into the down launch).
constexpr std::array kExperts = {
    MatrixRule{"blk.{L}.ffn_gate_up_exps.weight", MatrixRole::kExpertGateUp,
               ExpertGate::kWeightAfterDown},
    MatrixRule{"blk.{L}.ffn_down_exps.weight", MatrixRole::kExpertDown,
               ExpertGate::kWeightAfterDown},
};

#undef INKLING2_LAYER

}  // namespace

bool LoraHooked(adapt::MatrixRole role) noexcept {
  switch (role) {
    case MatrixRole::kOutputHead:
    case MatrixRole::kAttnQ:
    case MatrixRole::kAttnK:
    case MatrixRole::kAttnV:
    case MatrixRole::kAttnGate:
    case MatrixRole::kAttnOut:
    case MatrixRole::kExpertGateUp:
    case MatrixRole::kExpertDown:
      return true;
    // The router's top-k runs inside its kernel; the remaining roles do not
    // exist in this model.
    case MatrixRole::kRouter:
    case MatrixRole::kEmbedding:
    case MatrixRole::kAttnQkv:
    case MatrixRole::kSsmBeta:
    case MatrixRole::kSsmAlpha:
    case MatrixRole::kSsmOut:
    case MatrixRole::kIndexerQ:
    case MatrixRole::kIndexerK:
    case MatrixRole::kFfnGate:
    case MatrixRole::kFfnUp:
    case MatrixRole::kFfnDown:
    case MatrixRole::kExpertGate:
    case MatrixRole::kExpertUp:
    case MatrixRole::kSharedGate:
    case MatrixRole::kSharedUp:
    case MatrixRole::kSharedDown:
    case MatrixRole::kMtpProj:
    case MatrixRole::kCount:
      return false;
  }
  return false;
}

std::shared_ptr<const adapt::AdaptationSchema> AdaptationSchemaFor(
    const Inkling2Config& c) {
  auto s = std::make_shared<adapt::AdaptationSchema>(kLoraArchitecture,
                                                     c.n_embd, c.n_phys);
  const auto add = [&](const MatrixRule& rule, std::uint16_t layer,
                       std::uint32_t in, std::uint32_t out,
                       std::uint32_t experts = 0) {
    s->Add(rule, layer, in, out, experts, adapt::InputBasis::kPlain,
           LoraHooked(rule.role));
  };
  // The head's B covers every stored row; the logits keep n_vocab_text.
  add(kHead, adapt::kGlobalLayer, c.n_embd, c.n_vocab);
  const std::uint32_t q = c.n_head * c.head_dim;
  const std::uint32_t kv = c.n_head_kv * c.head_dim;
  for (std::uint32_t l = 0; l < c.n_phys; ++l) {
    const auto il = static_cast<std::uint16_t>(l);
    add(kAttention[0], il, c.n_embd, q);
    add(kAttention[1], il, c.n_embd, kv);
    add(kAttention[2], il, c.n_embd, kv);
    add(kAttention[3], il, c.n_embd, q);
    add(kAttention[4], il, q, c.n_embd);
    add(kExperts[0], il, c.n_embd, 2 * c.n_ff_expert, c.n_expert);
    add(kExperts[1], il, c.n_ff_expert, c.n_embd, c.n_expert);
  }
  return s;
}

}  // namespace gufo::models::inkling2
