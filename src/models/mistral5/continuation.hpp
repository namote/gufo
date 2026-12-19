#ifndef GUFO_MODELS_MISTRAL5_CONTINUATION_HPP_
#define GUFO_MODELS_MISTRAL5_CONTINUATION_HPP_

// The cache components of one Mistral 5 session (cache::ComponentDescriptor):
// what a checkpoint holds, where each component's frontier stands, the host
// metadata record and the compatibility identity. Host-only: the device
// adapter (continuation_adapter.hpp) moves the bytes.
//
// A session at position P holds
//   - the F32 logits of its last row (private, host) and its metadata;
//   - per GDP block its recurrent state and convolution history (private,
//     FP32, at P);
//   - per attention block its FP16 index keys and either FP16 K/V rows
//     or immutable packed groups and the live half-precision sink and tail;
//   - with the MTP module, the module's K, V and indexer-key rows (one row
//     per MTP entry done, E <= P) and the target hidden rows of the entries
//     [E, P) the session still owes (private, at most `owed_rows`), whose
//     tokens after the first ride in the metadata.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "src/cache/types.hpp"
#include "src/core/quant/mxfp4.hpp"
#include "src/families/decoder/snapshot.hpp"
#include "src/models/mistral5/config.hpp"

namespace gufo::models::mistral5 {

/// Bump when the state encoding or the arithmetic producing it changes.
inline constexpr std::uint32_t kContinuationStateAbiVersion = 1;

enum class ContinuationPart : std::uint8_t {
  kLogits,
  kMetadata,
  kRecurrent,
  kConvolution,
  kKey,
  kValue,
  kIndexKeys,
  kMtpKey,
  kMtpValue,
  kMtpIndexKeys,
  kOwedHidden,
  kKvarnRecords,
  kKvarnKeyTail,
  kKvarnValueTail,
};

[[nodiscard]] constexpr bool IsMtpRows(ContinuationPart part) {
  return part == ContinuationPart::kMtpKey ||
         part == ContinuationPart::kMtpValue ||
         part == ContinuationPart::kMtpIndexKeys;
}

/// `layer` is the block index (decoder order) of a per-block component.
using ContinuationComponent = families::decoder::SnapshotSlot<ContinuationPart>;

/// A session's frontier: its position and, with MTP, the entries done.
struct ContinuationFrontier {
  std::uint32_t position{};
  std::uint32_t mtp_entry{};
  bool operator==(const ContinuationFrontier&) const = default;
};

/// The metadata component's contents. Fixed size: MetadataBytes().
struct ContinuationMetadata {
  ContinuationFrontier frontier;
  /// Whether the logits component holds the last row's logits (a frontier
  /// that can select its next token).
  bool logits{};
  /// The tokens at positions (mtp_entry, position): the token each owed MTP
  /// entry but the last joins (the last joins the next token).
  std::vector<std::int32_t> owed_tokens;
};

class ContinuationLayout
    : public families::decoder::SnapshotSlots<ContinuationComponent> {
public:
  /// `owed_rows` is the most MTP entries a session owes (its verification
  /// rows); zero for a session without the MTP module. Throws
  /// std::invalid_argument on an empty geometry or an MTP session of a
  /// checkpoint without the module.
  ContinuationLayout(const Config& config, std::uint32_t context,
                     std::uint32_t owed_rows, int kvarn_bits = 0);

  [[nodiscard]] int kvarn_bits() const noexcept { return kvarn_bits_; }
  [[nodiscard]] static cache::Rows RowsOf(ContinuationPart part,
                                          ContinuationFrontier f);
  [[nodiscard]] bool mtp() const noexcept { return owed_rows_ != 0; }
  [[nodiscard]] std::uint32_t owed_rows() const noexcept { return owed_rows_; }
  [[nodiscard]] std::uint32_t context() const noexcept { return context_; }
  [[nodiscard]] std::size_t MetadataBytes() const noexcept;

  /// Whether a frontier can be held: within the context, entries done not
  /// past the position, and with MTP 1..owed_rows owed entries at a
  /// nonzero position.
  [[nodiscard]] bool Valid(ContinuationFrontier) const noexcept;
  /// Every component's position at `frontier`, in component order. Throws
  /// std::invalid_argument for an invalid frontier.
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      ContinuationFrontier frontier) const;
  /// The frontier `ordered` (component order) names; throws
  /// std::invalid_argument unless it is exactly Positions() of one.
  [[nodiscard]] ContinuationFrontier FrontierOf(
      std::span<const cache::ComponentPosition> ordered) const;
  [[nodiscard]] const ContinuationComponent& Component(
      cache::ComponentId id) const;

  /// Tokens the metadata of `frontier` holds: its owed entries less one.
  [[nodiscard]] std::size_t OwedTokens(
      ContinuationFrontier frontier) const noexcept;
  /// Serializes `metadata` into MetadataBytes() bytes (unused token slots
  /// zero). Throws std::invalid_argument for an invalid frontier or a token
  /// count other than its owed entries less one.
  void EncodeMetadata(const ContinuationMetadata& metadata,
                      std::span<std::byte> out) const;
  /// The record EncodeMetadata wrote; false for any other bytes.
  [[nodiscard]] bool DecodeMetadata(std::span<const std::byte> bytes,
                                    ContinuationMetadata* metadata) const;

private:
  bool ValidTokens(std::span<const std::int32_t> tokens) const noexcept;
  std::uint32_t context_, owed_rows_, vocab_;
  int kvarn_bits_;
};

/// What a session's continuation depends on besides the token ids.
struct ContinuationIdentityInputs {
  /// FileSetIdentityHex of the checkpoint files (persistent caches), or
  /// empty for a process-local identity keyed by `process_instance`.
  std::string_view artifact_fingerprint;
  const void* process_instance{};
  quant::Mxfp4Nibbles nibbles{quant::Mxfp4Nibbles::kLowEven};
  /// MTP verification drafts; zero without the MTP module.
  std::uint32_t draft_tokens{};
};

/// The cache compatibility identity (server::TextCompatibilityIdentity) of
/// `layout`'s sessions.
[[nodiscard]] std::vector<std::uint8_t> ContinuationIdentity(
    const ContinuationLayout& layout, const ContinuationIdentityInputs& inputs);

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_CONTINUATION_HPP_
