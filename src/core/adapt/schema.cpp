#include "src/core/adapt/schema.hpp"

#include <charconv>
#include <stdexcept>

namespace gufo::adapt {

std::string_view RoleName(MatrixRole role) noexcept {
  switch (role) {
    case MatrixRole::kOutputHead:
      return "output_head";
    case MatrixRole::kEmbedding:
      return "embedding";
    case MatrixRole::kAttnQ:
      return "attn_q";
    case MatrixRole::kAttnK:
      return "attn_k";
    case MatrixRole::kAttnV:
      return "attn_v";
    case MatrixRole::kAttnQkv:
      return "attn_qkv";
    case MatrixRole::kAttnGate:
      return "attn_gate";
    case MatrixRole::kAttnOut:
      return "attn_out";
    case MatrixRole::kSsmBeta:
      return "ssm_beta";
    case MatrixRole::kSsmAlpha:
      return "ssm_alpha";
    case MatrixRole::kSsmOut:
      return "ssm_out";
    case MatrixRole::kIndexerQ:
      return "indexer_q";
    case MatrixRole::kIndexerK:
      return "indexer_k";
    case MatrixRole::kRouter:
      return "router";
    case MatrixRole::kFfnGate:
      return "ffn_gate";
    case MatrixRole::kFfnUp:
      return "ffn_up";
    case MatrixRole::kFfnDown:
      return "ffn_down";
    case MatrixRole::kExpertGate:
      return "expert_gate";
    case MatrixRole::kExpertUp:
      return "expert_up";
    case MatrixRole::kExpertDown:
      return "expert_down";
    case MatrixRole::kSharedGate:
      return "shared_gate";
    case MatrixRole::kSharedUp:
      return "shared_up";
    case MatrixRole::kSharedDown:
      return "shared_down";
    case MatrixRole::kMtpProj:
      return "mtp_proj";
    case MatrixRole::kExpertGateUp:
      return "expert_gate_up";
    case MatrixRole::kCount:
      break;
  }
  return "unknown";
}

std::string ExpandLayer(std::string_view pattern, std::uint32_t layer) {
  std::string out;
  const std::string index = std::to_string(layer);
  for (std::size_t i = 0; i < pattern.size();) {
    if (pattern.substr(i, 3) == "{L}") {
      out += index;
      i += 3;
    } else {
      out += pattern[i++];
    }
  }
  return out;
}

std::optional<std::uint32_t> MatchExpert(std::string_view pattern,
                                         std::string_view text) {
  const auto at = pattern.find("{E}");
  if (at == std::string_view::npos)
    return std::nullopt;
  const auto head = pattern.substr(0, at);
  const auto tail = pattern.substr(at + 3);
  if (text.size() <= head.size() + tail.size() || !text.starts_with(head) ||
      !text.ends_with(tail))
    return std::nullopt;
  const auto digits =
      text.substr(head.size(), text.size() - head.size() - tail.size());
  // Plain decimal: no sign, no leading zero (except "0").
  if (digits.empty() || (digits.size() > 1 && digits[0] == '0'))
    return std::nullopt;
  std::uint32_t value = 0;
  const auto [end, error] =
      std::from_chars(digits.data(), digits.data() + digits.size(), value);
  if (error != std::errc{} || end != digits.data() + digits.size())
    return std::nullopt;
  return value;
}

void AdaptationSchema::Add(const MatrixRule& rule, std::uint16_t layer,
                           std::uint32_t in, std::uint32_t out,
                           std::uint32_t experts, InputBasis basis,
                           bool adaptable) {
  SchemaMatrix m;
  m.tensor = layer == kGlobalLayer ? std::string(rule.gguf)
                                   : ExpandLayer(rule.gguf, layer);
  m.id = {rule.role, layer};
  m.in = in;
  m.out = out;
  m.experts = experts;
  m.gate = rule.gate;
  m.basis = basis;
  m.adaptable = adaptable;
  if (in == 0 || out == 0)
    throw std::invalid_argument("adaptation schema: empty matrix " + m.tensor);
  if ((rule.gate == ExpertGate::kWeightBeforeDown ||
       rule.gate == ExpertGate::kWeightAfterDown) != (experts != 0))
    throw std::invalid_argument(
        "adaptation schema: routed-expert gate without experts: " + m.tensor);
  const auto index = matrices_.size();
  if (!by_tensor_.emplace(m.tensor, index).second)
    throw std::invalid_argument("adaptation schema: duplicate tensor " +
                                m.tensor);
  for (const auto pattern : rule.peft) {
    if (pattern.empty())
      continue;
    auto module = layer == kGlobalLayer ? std::string(pattern)
                                        : ExpandLayer(pattern, layer);
    if (module.find("{E}") != std::string::npos) {
      if (experts == 0)
        throw std::invalid_argument(
            "adaptation schema: {E} module for a dense matrix: " + module);
      expert_modules_.emplace_back(module, index);
    } else if (!by_module_.emplace(module, index).second) {
      throw std::invalid_argument("adaptation schema: duplicate module " +
                                  module);
    }
    m.peft.push_back(std::move(module));
  }
  matrices_.push_back(std::move(m));
}

const SchemaMatrix* AdaptationSchema::FindTensor(
    std::string_view tensor) const {
  const auto it = by_tensor_.find(std::string(tensor));
  return it == by_tensor_.end() ? nullptr : &matrices_[it->second];
}

const SchemaMatrix* AdaptationSchema::Find(MatrixId id) const {
  for (const auto& m : matrices_)
    if (m.id == id)
      return &m;
  return nullptr;
}

std::optional<PeftTarget> AdaptationSchema::FindPeftModule(
    std::string_view module) const {
  if (const auto it = by_module_.find(std::string(module));
      it != by_module_.end())
    return PeftTarget{it->second, std::nullopt};
  for (const auto& [pattern, index] : expert_modules_)
    if (const auto expert = MatchExpert(pattern, module))
      return PeftTarget{index, *expert};
  return std::nullopt;
}

void AdaptationSchema::SetAdaptable(MatrixRole role, bool adaptable) {
  for (auto& m : matrices_)
    if (m.id.role == role)
      m.adaptable = adaptable;
}

}  // namespace gufo::adapt
