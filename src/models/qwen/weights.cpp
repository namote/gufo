#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/core/quant/host_convert.hpp"
#include "src/core/quant/rotation.hpp"
#include "src/models/qwen/gguf_vocab.hpp"
#include "src/models/qwen/weight_map.hpp"

namespace gufo::models {
namespace {

// One FP32 row encoded back to `type`, with the reference rounding of each
// format (ggml quantize_row_q8_0_ref for Q8_0).
void EncodeRow(core::GgmlType type, std::span<const float> row,
               std::uint8_t* out) {
  switch (type) {
    case core::GgmlType::kF32:
      std::memcpy(out, row.data(), row.size() * sizeof(float));
      return;
    case core::GgmlType::kBF16:
      for (std::size_t i = 0; i < row.size(); ++i) {
        const std::uint16_t half = gufo::quant::FloatToBf16Rne(row[i]);
        std::memcpy(out + i * sizeof(half), &half, sizeof(half));
      }
      return;
    case core::GgmlType::kQ8_0:
      static_assert(sizeof(gufo::quant::block_q8_0) ==
                    gufo::quant::kQ8_0RefBlockBytes);
      for (std::size_t b = 0;
           b < row.size() / gufo::quant::kQ8_0RefBlockElements; ++b) {
        gufo::quant::EncodeQ8_0BlockRef(
            row.data() + b * gufo::quant::kQ8_0RefBlockElements,
            out + b * gufo::quant::kQ8_0RefBlockBytes);
      }
      return;
    default:
      return;
  }
}

// Folds ssm_alpha and ssm_beta of every DeltaNet layer into the rotated
// basis, W' = W·D·H with the attn_in (hidden-width) signs, re-encoded in
// their own type so every prefill and decode route selection is unchanged.
// Each layer's alpha and beta stay adjacent for the packed verification
// path. The file keeps them unrotated (upstream llama.cpp cannot fold them).
bool FoldAlphaBeta(QwenModelWeights& weights, const std::uint32_t* bits,
                   std::string* error_msg) {
  const auto start = std::chrono::steady_clock::now();
  const std::size_t k = weights.config.hidden_size;
  std::size_t total = 0;
  for (std::size_t i = 0; i < weights.layers.size(); ++i) {
    auto& layer = weights.layers[i];
    if (layer.is_full_attention) {
      continue;
    }
    for (const auto* tensor : {&layer.ssm_alpha, &layer.ssm_beta}) {
      if (tensor->type != core::GgmlType::kF32 &&
          tensor->type != core::GgmlType::kBF16 &&
          tensor->type != core::GgmlType::kQ8_0) {
        if (error_msg != nullptr) {
          *error_msg = "Rotated GGUF refused: blk." + std::to_string(i) +
                       " ssm_alpha/ssm_beta type " +
                       std::string(core::ToString(tensor->type)) +
                       " cannot be folded into the rotated attn_in basis "
                       "(F32, BF16 and Q8_0 are supported)";
        }
        return false;
      }
      total += tensor->EncodedSizeBytes();
    }
  }
  auto storage = std::make_shared<std::vector<std::uint8_t>>(total);
  const std::span<const std::uint32_t> signs(
      bits, gufo::quant::rotation::PackedSignWords(k));
  std::vector<float> row(k);
  std::size_t offset = 0;
  for (auto& layer : weights.layers) {
    if (layer.is_full_attention) {
      continue;
    }
    for (auto* tensor : {&layer.ssm_alpha, &layer.ssm_beta}) {
      const std::size_t rows = tensor->num_elements / k;
      const std::size_t row_bytes = tensor->EncodedSizeBytes() / rows;
      std::uint8_t* destination = storage->data() + offset;
      for (std::size_t r = 0; r < rows; ++r) {
        const auto* source =
            static_cast<const std::uint8_t*>(tensor->data) + r * row_bytes;
        quant::Dequantize(tensor->type, source, row.data(), k);
        gufo::quant::rotation::RotateRow(row, signs);
        EncodeRow(tensor->type, row, destination + r * row_bytes);
      }
      tensor->data = destination;
      tensor->available_bytes = total - offset;
      offset += rows * row_bytes;
    }
  }
  weights.folded_weights = std::move(storage);
  weights.folded_bytes = total;
  weights.fold_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  return true;
}

// Reads the prism.hadamard metadata, binds one sign vector per input width
// to every rotated group (5120: attn_in, ffn_in, head_in; 6144: ssm_out_in,
// attn_out_in; 17408: ffn_down_in) and folds alpha/beta.
bool BindRotation(const core::GgufReader& reader, QwenModelWeights& weights,
                  const quant::rotation::GroupTable& groups,
                  std::string* error_msg) {
  const auto info =
      gufo::quant::rotation::ReadRotation(reader, groups, error_msg);
  if (!info.has_value()) {
    return false;
  }
  if (!info->Any()) {
    return true;
  }
  auto storage = std::make_shared<std::vector<std::uint32_t>>();
  std::size_t words = 0;
  for (const auto& width : info->widths) {
    words += width.bits.size();
  }
  storage->reserve(words);
  std::vector<std::pair<std::size_t, std::size_t>> offsets;
  for (const auto& width : info->widths) {
    offsets.emplace_back(width.k, storage->size());
    storage->insert(storage->end(), width.bits.begin(), width.bits.end());
  }
  const auto signs = [&](std::string_view group,
                         std::size_t k) -> const std::uint32_t* {
    if (!info->IsGroupRotated(group)) {
      return nullptr;
    }
    for (const auto& [width, offset] : offsets) {
      if (width == k) {
        return storage->data() + offset;
      }
    }
    return nullptr;
  };
  const std::size_t hidden = weights.config.hidden_size;
  const std::size_t attention = weights.config.AttentionSize();
  const std::size_t inner = weights.config.ssm_inner_size;
  const std::size_t intermediate = weights.config.intermediate_size;
  for (auto& layer : weights.layers) {
    auto& rotation = layer.rotation;
    rotation.attn_in = signs("attn_in", hidden);
    rotation.ffn_in = signs("ffn_in", hidden);
    rotation.ffn_down_in = signs("ffn_down_in", intermediate);
    if (layer.is_full_attention) {
      rotation.attn_out_in = signs("attn_out_in", attention);
    } else {
      rotation.ssm_out_in = signs("ssm_out_in", inner);
    }
  }
  weights.head_in_rotation = signs("head_in", hidden);
  const auto* attn_in = signs("attn_in", hidden);
  weights.rotation_signs = std::move(storage);
  weights.rotated_groups = info->GroupList();
  if (attn_in != nullptr) {
    return FoldAlphaBeta(weights, attn_in, error_msg);
  }
  return true;
}

}  // namespace

std::optional<QwenModelWeights> QwenModelWeights::LoadFromGguf(
    const core::GgufReader& reader, std::string* error_msg,
    const std::vector<std::pair<std::string, QwenTensorRef>>* projections) try {
  using namespace core::weights;
  const auto find = [&](const std::string& name,
                        std::initializer_list<std::uint64_t> dims = {}) {
    if (reader.HasTensor(name) || !projections)
      return FindGgufTensor(reader, name, dims);
    for (const auto& [key, ref] : *projections)
      if (key == name)
        return ref;
    return QwenTensorRef{};
  };
  const auto config_opt = models::qwen::ExtractModelConfig(reader, error_msg);
  if (!config_opt.has_value()) {
    return std::nullopt;
  }

  QwenModelWeights weights;
  weights.config = *config_opt;
  const auto generation = qwen::GgufGenerationVocabSize(
      reader, weights.config.vocab_size, error_msg);
  if (!generation)
    return std::nullopt;
  if (*generation < weights.config.vocab_size)
    weights.config.generation_vocab_size = *generation;

  const auto& c = weights.config;
  const std::size_t hidden = c.hidden_size, vocab = c.vocab_size;
  weights.token_embd = find("token_embd.weight", {hidden, vocab});
  weights.output_norm = find("output_norm.weight", {hidden});
  weights.output = find("output.weight", {hidden, vocab});
  if (weights.output.empty())
    weights.output = weights.token_embd;
  RequireTensor(weights.token_embd, "token_embd.weight", UploadRole::kBlockDot,
                vocab * hidden, hidden);
  RequireTensor(weights.output_norm, "output_norm.weight",
                UploadRole::kFloatVector, hidden);
  RequireTensor(weights.output, "output.weight", UploadRole::kBlockDot,
                vocab * hidden, hidden, true);

  quant::rotation::GroupTable groups;
  weights.layers.resize(c.num_layers);
  for (std::uint32_t i = 0; i < c.num_layers; ++i) {
    const auto index = std::to_string(i);
    const auto prefix = "blk." + index + ".";
    auto& layer = weights.layers[i];
    layer.is_full_attention = (i + 1) % c.full_attention_interval == 0;
    if (!layer.is_full_attention && (!find(prefix + "attn_q.weight").empty() ||
                                     !find(prefix + "wq.weight").empty()))
      throw std::runtime_error("Unexpected Qwen layer kind at blk." + index +
                               ": expected Gated DeltaNet");
    qwen::VisitLayerWeights(
        c, layer.is_full_attention, [&](const qwen::LayerWeight& field) {
          auto& ref = layer.*field.member;
          std::string name;
          for (const auto suffix : field.names) {
            name = prefix + std::string(suffix);
            if (field.row)
              ref = find(name, {field.row, field.elements / field.row});
            else if (field.member == &QwenLayerWeights::ssm_conv1d)
              ref = find(name, {c.ssm_conv_kernel, c.SsmQkvSize()});
            else
              ref = find(name, {field.elements});
            if (!ref.empty())
              break;
          }
          RequireTensor(
              ref, name,
              field.row ? UploadRole::kBlockDot : UploadRole::kFloatVector,
              field.elements, field.row, field.row != 0);
          if (!field.rotation.empty()) {
            const std::string group(field.rotation), key = group + ":" + index;
            if (groups.instances.empty() || groups.instances.back().key != key)
              groups.instances.push_back({group, key, {}});
            if (reader.HasTensor(name))
              groups.instances.back().tensors.push_back(name);
          }
        });
  }
  if (reader.HasTensor("output.weight"))
    groups.instances.push_back({"head_in", "head_in", {"output.weight"}});
  if (!BindRotation(reader, weights, groups, error_msg))
    return std::nullopt;
  return weights;
} catch (const std::exception& e) {
  if (error_msg)
    *error_msg = e.what();
  return std::nullopt;
}

}  // namespace gufo::models
