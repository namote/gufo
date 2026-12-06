#include "src/models/qwen/continuation_layout.hpp"

#include <cassert>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

#include "src/models/qwen/continuation_frontier.hpp"
#include "src/models/qwen/hip/kvarn_layout.hpp"

namespace gufo::models::qwen {
namespace {
std::size_t Product(std::initializer_list<std::size_t> factors) {
  std::size_t result = 1;
  for (auto factor : factors) {
    if (factor && result > std::numeric_limits<std::size_t>::max() / factor)
      throw std::overflow_error("Qwen continuation geometry overflows");
    result *= factor;
  }
  return result;
}
}  // namespace

void ContinuationMetadata::RecordImage(std::span<const std::uint8_t> identity,
                                       const AbliterationSettings* active) {
  // Rejects an identity other than 32 bytes. OFF keeps the raw identity.
  const auto record = RecordAbliterationContinuation(identity, active);
  image_bytes = static_cast<std::uint32_t>(identity.size());
  image = record.image;
  abliteration = record.mode;
}

bool ContinuationMetadata::ImageMatches(
    std::span<const std::uint8_t> identity,
    const AbliterationSettings* active) const {
  return AbliterationContinuationMatches(abliteration, image_bytes, image,
                                         identity, active);
}

ContinuationLayout::ContinuationLayout(const models::qwen::ModelConfig& c,
                                       hip::QwenExecutionPolicy policy,
                                       std::uint32_t context,
                                       std::uint32_t draft_tokens)
    : context_(context),
      frontier_prefix_bytes_(
          std::max(kContinuationFrontierMetadataBytes,
                   sizeof(FrontierMetadata) + (std::size_t{draft_tokens} + 2) *
                                                  sizeof(std::uint32_t))) {
  if (const auto unsupported = hip::QwenContinuationUnsupportedReason(policy);
      !unsupported.empty())
    throw std::invalid_argument(std::string(unsupported));
  if (!c.IsValidQwen() || !context || context > c.context_length)
    throw std::invalid_argument("invalid Qwen continuation geometry or policy");
  std::size_t fixed_total = 0, row_total = 0;
  const auto add = [&](ContinuationPart part, std::size_t row,
                       std::size_t state, std::uint32_t layer = 0,
                       std::uint32_t version = 1) {
    if (state > std::numeric_limits<std::size_t>::max() - fixed_total ||
        row > std::numeric_limits<std::size_t>::max() - row_total)
      throw std::overflow_error("Qwen continuation inventory overflows");
    fixed_total += state;
    row_total += row;
    components_.push_back(
        {{{static_cast<std::uint32_t>(components_.size() + 1)},
          version,
          row ? cache::ComponentKind::kAppendRows
              : cache::ComponentKind::kPrivateState,
          row,
          row ? cache::Rows{part == ContinuationPart::kKvarnSink
                                ? hip::kKvarnGroupTokens
                                : 256}
              : 0,
          state},
         part,
         layer});
  };
  add(ContinuationPart::kMetadata, 0, kContinuationMetadataBytes);
  add(ContinuationPart::kLogits, 0, Product({c.vocab_size, sizeof(float)}));
  const auto kv_row = Product({c.num_key_value_heads, c.head_dim,
                               policy.UsesFp16AttentionKv() ? 2U : 4U});
  const auto key_width = Product({2, c.ssm_group_count, c.ssm_state_size});
  if (key_width > std::numeric_limits<std::uint32_t>::max() - c.ssm_inner_size)
    throw std::invalid_argument(
        "Qwen convolution width exceeds native geometry");
  const auto qkv = key_width + c.ssm_inner_size;
  const auto conv = Product({qkv, c.ssm_conv_kernel, sizeof(float)});
  const auto recurrent = Product(
      {c.ssm_time_step_rank, c.ssm_state_size, c.SsmValueSize(),
       hip::QwenRecurrentStateElementBytes(policy.recurrent_state_storage)});
  // KVarN records: 128 token rows hold one group's records of every KV
  // head, so a 256-row chunk is one pool block's record bytes. Layout
  // versions 3 (k4v2) and 4 (k4v4) keep them apart from FP16 (1) and FP32
  // (2) rows.
  const int kvarn_bits = hip::KvarnValueBits(policy.kv_cache_storage);
  if (kvarn_bits != 0 &&
      !hip::KvarnSupportsGeometry(c.num_attention_heads, c.num_key_value_heads,
                                  c.head_dim))
    throw std::invalid_argument(
        "KVarN needs six queries per KV head with a supported wave tile width");
  const auto kvarn_row =
      kvarn_bits == 0 ? 0
                      : std::size_t{c.num_key_value_heads} *
                            hip::KvarnRecord(
                                kvarn_bits, hip::KvarnValueOrder::kChannelMajor,
                                4, c.head_dim)
                                .bytes /
                            hip::kKvarnGroupTokens;
  const auto kv_version = ContinuationKvLayoutVersion(policy.kv_cache_storage);
  for (std::uint32_t layer = 0; layer < c.num_layers; ++layer) {
    if ((layer + 1) % c.full_attention_interval == 0 && kvarn_bits != 0) {
      add(ContinuationPart::kKvarnRecords, kvarn_row, 0, layer, kv_version);
    } else if ((layer + 1) % c.full_attention_interval == 0) {
      add(ContinuationPart::kKey, kv_row, 0, layer, kv_version);
      add(ContinuationPart::kValue, kv_row, 0, layer, kv_version);
    } else {
      add(ContinuationPart::kConvolution, 0, conv, layer);
      // Recurrent layout versions: FP32 1, BF16 2, FP16 3.
      add(ContinuationPart::kRecurrent, 0, recurrent, layer,
          policy.UsesFp16RecurrentState()   ? 3
          : policy.UsesBf16RecurrentState() ? 2
                                            : 1);
    }
  }
  if (kvarn_bits != 0) {
    // Sink rows: one position of every layer's FP16 K and V; one 128-row
    // chunk, complete (and shared by later checkpoints) from position 128.
    const auto fp16_row =
        Product({2, c.FullAttentionLayerCount(), c.num_key_value_heads,
                 c.head_dim, sizeof(std::uint16_t)});
    add(ContinuationPart::kKvarnSink, fp16_row, 0, 0, kv_version);
    // The tail state and every layer's FP16 tail ring.
    add(ContinuationPart::kKvarnTail, 0,
        kContinuationKvarnHeaderBytes +
            Product({hip::kKvarnTailRingTokens, fp16_row}),
        0, kv_version);
  }
  add(ContinuationPart::kFrontier, 0,
      frontier_prefix_bytes_ + Product({c.vocab_size, sizeof(float)}));
  // Qwen private state never names rows (cache::PrivateStateBytes is then
  // state_bytes; row-sized private state exists only in Flash-Next KVarN).
  for ([[maybe_unused]] const auto& component : components_)
    assert(component.descriptor.kind == cache::ComponentKind::kAppendRows ||
           (!component.descriptor.row_bytes &&
            !component.descriptor.rows_per_chunk));
  // Check the complete retained representation, not just individual tensors.
  const auto private_bytes = PrivateBytes();
  const auto row_bytes = Product({context, BytesPerToken()});
  if (row_bytes > std::numeric_limits<std::size_t>::max() - private_bytes)
    throw std::overflow_error("Qwen continuation payload overflows");
}

std::vector<cache::ComponentPosition> ContinuationLayout::Positions(
    cache::Rows position) const {
  if (position > context_)
    throw std::invalid_argument("Qwen continuation frontier exceeds context");
  std::vector<cache::ComponentPosition> result;
  result.reserve(components_.size());
  for (const auto& component : components_)
    result.push_back({component.descriptor.id, position});
  return result;
}
std::size_t ContinuationLayout::PrivateBytes() const noexcept {
  std::size_t bytes = 0;
  for (const auto& component : components_)
    if (component.descriptor.kind == cache::ComponentKind::kPrivateState)
      bytes += cache::PrivateStateMaxBytes(component.descriptor);
  return bytes;
}
std::size_t ContinuationLayout::BytesPerToken() const noexcept {
  std::size_t bytes = 0;
  for (const auto& component : components_)
    if (component.descriptor.kind == cache::ComponentKind::kAppendRows)
      bytes += component.descriptor.row_bytes;
  return bytes;
}
std::vector<ContinuationBackingClass> ContinuationLayout::BackingPlan(
    std::size_t ram) const {
  return cache::BackingPlan(ram);
}
}  // namespace gufo::models::qwen
