#ifndef GUFO_MODELS_QWEN4EXP_CONTINUATION_LAYOUT_HPP_
#define GUFO_MODELS_QWEN4EXP_CONTINUATION_LAYOUT_HPP_

#include <cstdint>
#include <span>
#include <vector>

#include "src/cache/backing_plan.hpp"
#include "src/cache/types.hpp"
#include "src/models/qwen4exp/config.hpp"
#include "src/models/qwen4exp/recurrent_state.hpp"

namespace gufo::models::qwen4exp {

// Bump when a change in state encoding or arithmetic invalidates checkpoints.
inline constexpr std::uint32_t kContinuationStateAbiVersion = 5;

// State inventory shared by the adapter and its model-local capacity checks.
// IDs refer to this representation, never to an allocation or serving slot.
enum class ContinuationPart {
  kTokens,
  kLogits,
  kMetadata,
  kConvolution,
  kRecurrent,
  kPleHistory,
  kKey,
  kValue,
  kKvarnRecords,
  kKvarnKeyTail,
  kKvarnValueTail,
  kPooledKeys,
  kRawKeys,
  kDraftKey,
  kDraftValue,
  kDraftPooledKeys,
  kDraftRawKeys,
  kDraftResidual,
  kKeptHidden,
};

/// The parts of the draft (MTP) block's state.
[[nodiscard]] constexpr bool IsDraftPart(ContinuationPart part) {
  return part == ContinuationPart::kDraftKey ||
         part == ContinuationPart::kDraftValue ||
         part == ContinuationPart::kDraftPooledKeys ||
         part == ContinuationPart::kDraftRawKeys ||
         part == ContinuationPart::kDraftResidual;
}
/// The parts whose rows are pooled indexer blocks.
[[nodiscard]] constexpr bool IsPoolPart(ContinuationPart part) {
  return part == ContinuationPart::kPooledKeys ||
         part == ContinuationPart::kDraftPooledKeys;
}

struct ContinuationComponent {
  cache::ComponentDescriptor descriptor;
  ContinuationPart part;
  std::uint32_t layer{0};
};

// Host metadata has an explicit fixed-size representation. It includes the
// model-owned length policy, PLE n-gram tail, hidden frontier and input
// identity. Vision layout is rebuilt from the matching request attachment on
// restoration.
inline constexpr std::size_t kContinuationMetadataBytes = 160;

using cache::ContinuationBackingClass;

class ContinuationLayout {
public:
  /// FP16 recurrent state components hold half the bytes under layout
  /// version 2 (FP32: 1), so neither restores into the other.
  ContinuationLayout(
      const Config&, bool mtp, std::uint32_t context, std::uint32_t kept_rows,
      bool kvarn = false, int kvarn_bits = 4,
      rocm::GdnStateFormat recurrent_state = rocm::GdnStateFormat::kFp32);
  [[nodiscard]] std::span<const ContinuationComponent> Components() const {
    return components_;
  }
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      std::uint32_t target, std::uint32_t draft, std::uint32_t blocks,
      std::uint32_t draft_blocks) const;
  [[nodiscard]] std::size_t PrivateBytes() const noexcept;
  // Precommitted classes include allocator headroom. Preserve row capacity
  // for independent execution slots and budget checkpoint tails explicitly;
  // remaining capacity extends private-state retention.
  [[nodiscard]] std::vector<ContinuationBackingClass> BackingPlan(
      std::size_t ram_bytes, std::uint32_t concurrency) const;
  // Completed pools contribute indexer_head_dim * sizeof(f16) per block,
  // rather than per token. Returns the exact total at the supplied frontiers.
  [[nodiscard]] std::size_t RowBytes(std::uint32_t target, std::uint32_t draft,
                                     std::uint32_t blocks,
                                     std::uint32_t draft_blocks) const;
  [[nodiscard]] std::uint32_t RawCapacity() const noexcept {
    return raw_capacity_;
  }

private:
  std::uint32_t context_, ratio_, raw_capacity_;
  bool mtp_;
  std::vector<ContinuationComponent> components_;
};

}  // namespace gufo::models::qwen4exp
#endif
