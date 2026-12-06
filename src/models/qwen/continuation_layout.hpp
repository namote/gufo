#ifndef GUFO_MODELS_QWEN_CONTINUATION_LAYOUT_HPP_
#define GUFO_MODELS_QWEN_CONTINUATION_LAYOUT_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "src/cache/backing_plan.hpp"
#include "src/cache/types.hpp"
#include "src/core/hip/kvarn_checkpoint.hpp"
#include "src/models/qwen/abliteration.hpp"
#include "src/models/qwen/hip/execution_policy.hpp"
#include "src/models/qwen/model_config.hpp"

namespace gufo::models::qwen {

// Bump when a change in state encoding or arithmetic invalidates checkpoints.
inline constexpr std::uint32_t kContinuationStateAbiVersion = 3;

enum class ContinuationPart {
  kMetadata,
  kLogits,
  kFrontier,
  kKey,
  kValue,
  kConvolution,
  kRecurrent,
  kDraftMetadata,
  kDraftKey,
  kDraftValue,
  kDraftFeatures,
  // KVarN: one attention layer's quantized group records as token rows (a
  // pool block's record bytes, KvarnRecord(bits).bytes * kv heads per 128
  // rows); the FP16 sink rows [0, min(position, 128)), one position of
  // every layer (K then V) per row; and, as private state, the tail state
  // and every layer's FP16 tail ring. Tail rows change in place when a group
  // is quantized, so they cannot be append rows (cache histories only grow);
  // keeping only [base, position) needs private state of varying size.
  kKvarnRecords,
  kKvarnSink,
  kKvarnTail
};
struct ContinuationComponent {
  cache::ComponentDescriptor descriptor;
  ContinuationPart part;
  std::uint32_t layer{};
};

inline constexpr std::size_t kContinuationMetadataBytes = 64;
/// The kMetadata component. A capture zero-fills the bytes after it.
struct ContinuationMetadata {
  std::uint32_t version{1}, position{}, logits_valid{}, has_next{}, next{},
      image_bytes{};
  /// Raw image identity OFF; salted with the settings identity ON.
  std::array<std::uint8_t, 32> image{};
  /// AbliterationContinuationRecord::mode. Appended in four bytes every
  /// earlier capture zero-filled, so OFF (0) entries keep their bytes.
  std::uint32_t abliteration{};

  /// Records `identity` (empty or 32 bytes) and the capture's mode; `active`
  /// is the slot's settings while abliteration is ON, else null.
  void RecordImage(std::span<const std::uint8_t> identity,
                   const AbliterationSettings* active);
  /// Whether this entry restores into a slot whose image identity at its
  /// position is `identity` and whose active settings are `active`.
  [[nodiscard]] bool ImageMatches(std::span<const std::uint8_t> identity,
                                  const AbliterationSettings* active) const;
};
static_assert(offsetof(ContinuationMetadata, abliteration) == 56 &&
              offsetof(ContinuationMetadata, abliteration) ==
                  offsetof(ContinuationMetadata, image) +
                      sizeof(ContinuationMetadata::image));
static_assert(sizeof(ContinuationMetadata) <= kContinuationMetadataBytes);
inline constexpr std::size_t kContinuationFrontierMetadataBytes = 96;

// Leads the kKvarnTail state: version, flushed_end, written_end.
inline constexpr std::size_t kContinuationKvarnHeaderBytes = 64;
// Layout version of the attention KV row components: FP16 K and V rows 1,
// FP32 2, KVarN 5 (k4v2) and 6 (k4v4). KVarN 3 and 4 kept the sink in the
// private FP16 rows too; their checkpoints are refused.
[[nodiscard]] constexpr std::uint32_t ContinuationKvLayoutVersion(
    hip::QwenKvCacheStorage storage) noexcept {
  switch (storage) {
    case hip::QwenKvCacheStorage::kFp16:
      return 1;
    case hip::QwenKvCacheStorage::kFp32:
      return 2;
    case hip::QwenKvCacheStorage::kKvarnK4V2:
      return 5;
    case hip::QwenKvCacheStorage::kKvarnK4V4:
      return 6;
  }
  return 0;
}

using hip::KvarnCheckpointRows;
using hip::KvarnRestoredTail;
using hip::KvarnRowsAt;
using hip::KvarnTailBase;

using cache::ContinuationBackingClass;

// KV rows have a canonical token/head/channel order. FP32's native head-major
// planes are gathered without conversion; their layout version differs from
// FP16. The recurrent storage policy also has its own layout version.
class ContinuationLayout {
public:
  ContinuationLayout(const models::qwen::ModelConfig&, hip::QwenExecutionPolicy,
                     std::uint32_t context, std::uint32_t draft_tokens = 0);
  [[nodiscard]] std::span<const ContinuationComponent> Components() const {
    return components_;
  }
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      cache::Rows) const;
  [[nodiscard]] std::size_t FrontierPrefixBytes() const noexcept {
    return frontier_prefix_bytes_;
  }
  [[nodiscard]] std::size_t PrivateBytes() const noexcept;
  [[nodiscard]] std::size_t BytesPerToken() const noexcept;
  [[nodiscard]] std::vector<ContinuationBackingClass> BackingPlan(
      std::size_t ram_bytes) const;

private:
  std::uint32_t context_;
  std::size_t frontier_prefix_bytes_;
  std::vector<ContinuationComponent> components_;
};

}  // namespace gufo::models::qwen
#endif
