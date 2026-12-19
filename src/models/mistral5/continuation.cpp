#include "src/models/mistral5/continuation.hpp"

#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>

#include "src/cache/persistence_identity.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/kernels/rocm/kv/cell.hpp"

namespace gufo::models::mistral5 {
namespace {

/// Append rows travel in chunks of this many rows (shared between
/// checkpoints of a common prefix).
constexpr cache::Rows kChunkRows = 256;
/// Metadata header: version, position, MTP entry, logits flag.
constexpr std::size_t kMetadataHeader = 4 * sizeof(std::uint32_t);
constexpr std::uint32_t kMetadataVersion = 1;
/// Names the tekken v15 renderer (chat_template.hpp); token ids are the
/// cache keys, so only a renderer change that alters them would bump it.
constexpr std::string_view kTemplateId = "mistral5-tekken-v15";

void Put(std::span<std::byte> out, std::size_t at, std::uint32_t value) {
  std::memcpy(out.data() + at, &value, sizeof(value));
}
std::uint32_t Get(std::span<const std::byte> in, std::size_t at) {
  std::uint32_t value;
  std::memcpy(&value, in.data() + at, sizeof(value));
  return value;
}

}  // namespace

ContinuationLayout::ContinuationLayout(const Config& c, std::uint32_t context,
                                       std::uint32_t owed_rows, int kvarn_bits)
    : context_(context),
      owed_rows_(owed_rows),
      vocab_(c.vocab),
      kvarn_bits_(kvarn_bits) {
  const auto& a = c.attention;
  if (!context || !c.vocab || c.blocks.empty() || !a.kv_heads || !a.head_dim ||
      !a.indexer.head_dim || !c.gdp.heads || !c.gdp.qk_head_dim ||
      !c.gdp.v_head_dim || c.gdp.conv_kernel < 2 ||
      (kvarn_bits && (!hip::attention::SupportedKvarnBits(kvarn_bits) ||
                      !hip::KvarnSupportsHeadDim(a.head_dim))) ||
      (owed_rows && (!c.mtp || !c.mtp->indexer.head_dim)))
    throw std::invalid_argument("invalid Mistral 5 continuation geometry");
  const std::size_t kv_row = std::size_t{a.kv_heads} * a.head_dim * 2;
  const auto& g = c.gdp;
  const std::size_t channels =
      std::size_t{g.heads} * g.qk_head_dim * (1 + g.householder) +
      std::size_t{g.heads} * g.householder * g.v_head_dim;
  const auto add = [&](ContinuationPart part, std::size_t row,
                       std::size_t state, unsigned layer = 0) {
    AddSlot(part, row, state, layer, kChunkRows, 1);
  };
  add(ContinuationPart::kLogits, 0, std::size_t{c.vocab} * sizeof(float));
  add(ContinuationPart::kMetadata, 0, MetadataBytes());
  for (unsigned b = 0; b < c.blocks.size(); ++b) {
    if (c.blocks[b].kind.mixer.recurrent) {
      add(ContinuationPart::kRecurrent, 0,
          std::size_t{g.heads} * g.v_head_dim * g.qk_head_dim * sizeof(float),
          b);
      add(ContinuationPart::kConvolution, 0,
          std::size_t{g.conv_kernel - 1} * channels * sizeof(float), b);
    } else {
      if (kvarn_bits) {
        AddKvarnSlots(b, a.kv_heads, a.head_dim, kvarn_bits,
                      hip::kKvarnGroupTokens);
      } else {
        add(ContinuationPart::kKey, kv_row, 0, b);
        add(ContinuationPart::kValue, kv_row, 0, b);
      }
      add(ContinuationPart::kIndexKeys, std::size_t{a.indexer.head_dim} * 2, 0,
          b);
    }
  }
  if (owed_rows) {
    add(ContinuationPart::kMtpKey, kv_row, 0);
    add(ContinuationPart::kMtpValue, kv_row, 0);
    add(ContinuationPart::kMtpIndexKeys,
        std::size_t{c.mtp->indexer.head_dim} * 2, 0);
    add(ContinuationPart::kOwedHidden, 0,
        std::size_t{owed_rows} * c.hidden * sizeof(float));
  }
}

std::size_t ContinuationLayout::MetadataBytes() const noexcept {
  return kMetadataHeader +
         (owed_rows_ ? std::size_t{owed_rows_ - 1} * sizeof(std::int32_t) : 0);
}

bool ContinuationLayout::Valid(ContinuationFrontier f) const noexcept {
  if (f.position > context_ || f.mtp_entry > f.position)
    return false;
  if (!owed_rows_)
    return f.mtp_entry == 0;
  // A held position owes at least its last entry (the next token joins it).
  return f.position == 0 ? f.mtp_entry == 0
                         : f.mtp_entry < f.position &&
                               f.position - f.mtp_entry <= owed_rows_;
}

cache::Rows ContinuationLayout::RowsOf(ContinuationPart part,
                                       ContinuationFrontier f) {
  if (part == ContinuationPart::kKvarnRecords)
    return hip::KvarnReadGroups(f.position);
  return IsMtpRows(part) ? f.mtp_entry : f.position;
}

std::vector<cache::ComponentPosition> ContinuationLayout::Positions(
    ContinuationFrontier f) const {
  if (!Valid(f))
    throw std::invalid_argument("invalid Mistral 5 continuation frontier");
  return SlotPositions([&](const ContinuationComponent& c) -> cache::Rows {
    return RowsOf(c.part, f);
  });
}

ContinuationFrontier ContinuationLayout::FrontierOf(
    std::span<const cache::ComponentPosition> ordered) const {
  if (ordered.size() != components_.size())
    throw std::invalid_argument("incomplete Mistral 5 continuation frontier");
  ContinuationFrontier f;
  for (std::size_t i = 0; i < ordered.size(); ++i) {
    if (ordered[i].valid_rows > context_)
      throw std::invalid_argument("Mistral 5 frontier exceeds the context");
    const auto rows = static_cast<std::uint32_t>(ordered[i].valid_rows);
    if (components_[i].part == ContinuationPart::kLogits)
      f.position = rows;
    else if (components_[i].part == ContinuationPart::kMtpKey)
      f.mtp_entry = rows;
  }
  if (!Valid(f) || !std::ranges::equal(Positions(f), ordered))
    throw std::invalid_argument(
        "inconsistent Mistral 5 continuation frontiers");
  return f;
}

const ContinuationComponent& ContinuationLayout::Component(
    cache::ComponentId id) const {
  if (!id.value || id.value > components_.size())
    throw std::invalid_argument("invalid Mistral 5 component id");
  return components_[id.value - 1];
}

std::size_t ContinuationLayout::OwedTokens(
    ContinuationFrontier f) const noexcept {
  return owed_rows_ && f.position > f.mtp_entry ? f.position - f.mtp_entry - 1
                                                : 0;
}

bool ContinuationLayout::ValidTokens(
    std::span<const std::int32_t> tokens) const noexcept {
  return std::ranges::all_of(tokens, [&](auto t) {
    return t >= 0 && static_cast<std::uint32_t>(t) < vocab_;
  });
}

void ContinuationLayout::EncodeMetadata(const ContinuationMetadata& m,
                                        std::span<std::byte> out) const {
  const auto& f = m.frontier;
  if (out.size() != MetadataBytes() || !Valid(f) || (m.logits && !f.position) ||
      !ValidTokens(m.owed_tokens) || m.owed_tokens.size() != OwedTokens(f))
    throw std::invalid_argument("invalid Mistral 5 continuation metadata");
  std::fill(out.begin(), out.end(), std::byte{});
  Put(out, 0, kMetadataVersion);
  Put(out, 4, f.position);
  Put(out, 8, f.mtp_entry);
  Put(out, 12, m.logits ? 1 : 0);
  if (!m.owed_tokens.empty())
    std::memcpy(out.data() + kMetadataHeader, m.owed_tokens.data(),
                m.owed_tokens.size() * sizeof(std::int32_t));
}

bool ContinuationLayout::DecodeMetadata(std::span<const std::byte> in,
                                        ContinuationMetadata* m) const {
  if (in.size() != MetadataBytes() || Get(in, 0) != kMetadataVersion ||
      Get(in, 12) > 1)
    return false;
  const ContinuationFrontier f{Get(in, 4), Get(in, 8)};
  if (!Valid(f))
    return false;
  const auto owed = OwedTokens(f);
  std::vector<std::int32_t> tokens(owed);
  if (owed)
    std::memcpy(tokens.data(), in.data() + kMetadataHeader,
                owed * sizeof(std::int32_t));
  if ((!f.position && Get(in, 12)) || !ValidTokens(tokens))
    return false;
  // Unused slots are zero: anything else is not this record.
  for (std::size_t at = kMetadataHeader + owed * sizeof(std::int32_t);
       at < in.size(); ++at)
    if (in[at] != std::byte{})
      return false;
  m->frontier = f;
  m->logits = Get(in, 12) != 0;
  m->owed_tokens = std::move(tokens);
  return true;
}

std::vector<std::uint8_t> ContinuationIdentity(
    const ContinuationLayout& layout, const ContinuationIdentityInputs& in) {
  if (bool(in.draft_tokens) != layout.mtp() ||
      (layout.mtp() && layout.owed_rows() != in.draft_tokens + 1))
    throw std::invalid_argument(
        "Mistral 5 identity draft tokens do not match the layout");
  const auto template_sha = crypto::Sha256Hex(
      std::span(reinterpret_cast<const std::uint8_t*>(kTemplateId.data()),
                kTemplateId.size()));
  std::optional<server::DraftIdentity> draft;
  if (in.draft_tokens)
    // The MTP module is part of the checkpoint: its artifact is the target's.
    draft = server::DraftIdentity{.backend = "mistral5-mtp-v1",
                                  .fingerprint = in.artifact_fingerprint,
                                  .max_tokens = in.draft_tokens};
  return server::TextCompatibilityIdentity(
      {.model_kind = "mistral5",
       .artifact_scheme = core::kNativeIdentityScheme,
       .artifact_fingerprint = in.artifact_fingerprint,
       .template_id = kTemplateId,
       .template_sha256 = template_sha,
       .state_abi_version = kContinuationStateAbiVersion,
       .payload_layout = "mistral5-rocm-session",
       .payload_version = kContinuationStateAbiVersion,
       .position_policy = "nope",
       .recurrent_state = "fp32",
       .process_instance = in.process_instance,
       .layout = {{"kv_storage", layout.kvarn_bits()
                                     ? hip::attention::KvCacheTypeName(
                                           true, layout.kvarn_bits())
                                     : std::string_view("f16")},
                  {"indexer_keys", "f16"},
                  {"mxfp4_nibbles", in.nibbles == quant::Mxfp4Nibbles::kLowEven
                                        ? "low-even"
                                        : "high-even"},
                  {"owed_rows", layout.owed_rows()}}},
      draft);
}

}  // namespace gufo::models::mistral5
