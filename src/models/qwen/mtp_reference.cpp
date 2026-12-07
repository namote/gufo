#include "src/models/qwen/mtp_reference.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <ranges>
#include <string>
#include <string_view>
#include <utility>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/rotation.hpp"
#include "src/models/qwen/forward.hpp"
#include "src/models/qwen/weight_map.hpp"

namespace gufo::speculative {
namespace {

const void* OutputRow(const models::QwenTensorRef& output, std::size_t token_id,
                      std::size_t hidden_size) noexcept {
  if (output.type == core::GgmlType::kF32) {
    return static_cast<const float*>(output.data) + (token_id * hidden_size);
  }
  if (output.type == core::GgmlType::kBF16) {
    return static_cast<const std::uint16_t*>(output.data) +
           (token_id * hidden_size);
  }
  const std::size_t row_bytes =
      quant::QuantizedRowBytes(output.type, hidden_size);
  return static_cast<const std::uint8_t*>(output.data) + (token_id * row_bytes);
}

}  // namespace

std::optional<QwenMtpWeights> QwenMtpWeights::LoadFromGguf(
    const core::GgufReader& reader, std::string* error_msg) try {
  const auto config = models::qwen::ExtractModelConfig(reader, error_msg);
  if (!config.has_value()) {
    return std::nullopt;
  }

  const auto folded =
      reader.GetMetadataStringArray(::gufo::quant::rotation::kWeightNamesKey);
  if (std::find(folded.begin(), folded.end(), "output.weight") !=
      folded.end()) {
    if (error_msg != nullptr) {
      *error_msg = kMtpRotatedHeadError;
    }
    return std::nullopt;
  }

  QwenMtpWeights weights;
  weights.config = *config;
  const std::size_t hidden = weights.config.hidden_size;
  using namespace core::weights;
  const std::size_t vocab = weights.config.vocab_size;
  const std::string prefix =
      "blk." + std::to_string(weights.config.num_layers) + ".";
  const auto bind = [&](TensorRef& ref, std::string name, std::size_t elements,
                        std::size_t row = 0) {
    ref =
        row ? FindGgufTensor(reader, name,
                             std::array<std::uint64_t, 2>{row, elements / row})
            : FindGgufTensor(reader, name,
                             std::array<std::uint64_t, 1>{elements});
    RequireTensor(ref, name,
                  row ? UploadRole::kNextTokenMatrix : UploadRole::kFloatOrBf16,
                  elements, row);
  };
  bind(weights.token_embedding, "token_embd.weight", vocab * hidden, hidden);
  if (reader.HasTensor("output.weight"))
    bind(weights.output, "output.weight", vocab * hidden, hidden);
  else
    weights.output = weights.token_embedding;
  weights.layer.is_full_attention = true;
  models::qwen::VisitPredictionWeights(
      weights, [&](auto& ref, std::string_view name, std::size_t elements,
                   std::size_t row) {
        bind(ref, prefix + std::string(name), elements, row);
      });
  return weights;
} catch (const std::exception& e) {
  if (error_msg)
    *error_msg = e.what();
  return std::nullopt;
}

std::unique_ptr<QwenMtpReference> QwenMtpReference::Create(
    std::shared_ptr<const core::GgufReader> reader, std::uint32_t max_context,
    std::string* error_msg) {
  if (reader == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "Qwen MTP GGUF reader must not be null";
    }
    return nullptr;
  }
  auto weights = QwenMtpWeights::LoadFromGguf(*reader, error_msg);
  if (!weights.has_value()) {
    return nullptr;
  }
  if (max_context == 0 || max_context > weights->config.context_length) {
    if (error_msg != nullptr) {
      *error_msg = "Qwen MTP context length is invalid";
    }
    return nullptr;
  }
  return std::unique_ptr<QwenMtpReference>(new QwenMtpReference(
      std::move(reader), nullptr, std::move(*weights), max_context));
}

std::unique_ptr<QwenMtpReference> QwenMtpReference::CreateWithTiedWeights(
    std::shared_ptr<const core::GgufReader> reader,
    std::shared_ptr<const core::GgufReader> tied_reader,
    std::uint32_t max_context, std::string* error_msg) {
  if (reader == nullptr || tied_reader == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "Qwen MTP and tied-weight readers must not be null";
    }
    return nullptr;
  }
  auto weights = QwenMtpWeights::LoadFromGguf(*reader, error_msg);
  auto tied_weights =
      models::QwenModelWeights::LoadFromGguf(*tied_reader, error_msg);
  if (!weights.has_value() || !tied_weights.has_value()) {
    return nullptr;
  }
  if (tied_weights->head_in_rotation != nullptr) {
    if (error_msg != nullptr) {
      *error_msg = kMtpRotatedHeadError;
    }
    return nullptr;
  }
  if (weights->config.hidden_size != tied_weights->config.hidden_size ||
      weights->config.vocab_size != tied_weights->config.vocab_size) {
    if (error_msg != nullptr) {
      *error_msg = "Qwen MTP and tied model dimensions are incompatible";
    }
    return nullptr;
  }
  if (max_context == 0 || max_context > weights->config.context_length) {
    if (error_msg != nullptr) {
      *error_msg = "Qwen MTP context length is invalid";
    }
    return nullptr;
  }
  weights->token_embedding = tied_weights->token_embd;
  weights->output = tied_weights->output;
  return std::unique_ptr<QwenMtpReference>(
      new QwenMtpReference(std::move(reader), std::move(tied_reader),
                           std::move(*weights), max_context));
}

QwenMtpReference::QwenMtpReference(
    std::shared_ptr<const core::GgufReader> reader,
    std::shared_ptr<const core::GgufReader> tied_reader, QwenMtpWeights weights,
    std::uint32_t max_context)
    : reader_(std::move(reader)),
      tied_reader_(std::move(tied_reader)),
      weights_(std::move(weights)),
      kv_cache_(1, weights_.config.num_key_value_heads, max_context,
                weights_.config.head_dim),
      ssm_cache_(
          1, weights_.config.SsmQkvSize(), weights_.config.ssm_conv_kernel,
          weights_.config.ssm_time_step_rank, weights_.config.ssm_state_size,
          weights_.config.SsmValueSize()),
      arena_(weights_.config),
      max_context_(max_context),
      embedding_(weights_.config.hidden_size),
      normalized_embedding_(weights_.config.hidden_size),
      normalized_hidden_(weights_.config.hidden_size),
      fusion_input_(std::size_t{2} * weights_.config.hidden_size),
      feedback_hidden_(weights_.config.hidden_size) {}

void QwenMtpReference::Reset() noexcept {
  kv_cache_.Reset();
  ssm_cache_.Reset();
  next_position_ = 0;
  std::ranges::fill(feedback_hidden_, 0.0F);
}

std::span<const float> QwenMtpReference::ForwardHidden(
    tokenization::TokenId input_token,
    std::span<const float> target_or_feedback_hidden, std::uint32_t position) {
  const std::size_t hidden = weights_.config.hidden_size;
  if (target_or_feedback_hidden.size() != hidden || position >= max_context_ ||
      position != next_position_) {
    return {};
  }

  models::ForwardEmbedding(input_token, weights_.token_embedding, hidden,
                           embedding_);
  models::ForwardRMSNorm(embedding_, weights_.embedding_norm, 1.0e-6F,
                         normalized_embedding_);
  models::ForwardRMSNorm(target_or_feedback_hidden, weights_.hidden_norm,
                         1.0e-6F, normalized_hidden_);
  std::ranges::copy(normalized_embedding_, fusion_input_.begin());
  std::ranges::copy(
      normalized_hidden_,
      fusion_input_.begin() + static_cast<std::ptrdiff_t>(hidden));
  models::TensorGEMV(weights_.fusion_projection, fusion_input_, hidden,
                     2 * hidden, arena_.hidden);
  models::ForwardLayer(arena_.hidden, weights_.layer, weights_.config,
                       kv_cache_, ssm_cache_, 0, position, arena_);
  models::ForwardRMSNorm(arena_.hidden, weights_.shared_head_norm, 1.0e-6F,
                         feedback_hidden_);
  ++next_position_;
  return feedback_hidden_;
}

float QwenMtpReference::ComputeLogit(std::uint32_t token_id) const noexcept {
  const std::size_t hidden = weights_.config.hidden_size;
  if (token_id >= weights_.config.vocab_size) {
    return 0.0F;
  }
  const void* row = OutputRow(weights_.output, token_id, hidden);
  const models::QwenTensorRef tensor{
      .data = row, .type = weights_.output.type, .num_elements = hidden};
  float result = 0.0F;
  models::TensorGEMV(tensor, feedback_hidden_, 1, hidden,
                     std::span<float>(&result, 1));
  return result;
}

}  // namespace gufo::speculative
