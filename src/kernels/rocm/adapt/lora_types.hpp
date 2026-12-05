#ifndef GUFO_KERNELS_ROCM_ADAPT_LORA_TYPES_HPP_
#define GUFO_KERNELS_ROCM_ADAPT_LORA_TYPES_HPP_

// Host-visible types of the multi-LoRA kernels (lora.hpp): the device slot
// table entry, a session's per-matrix words and the pass's row spans.

#include <hip/hip_fp16.h>

#include <cstddef>
#include <cstdint>

namespace gufo::kernels::rocm::adapt {

inline constexpr unsigned kMaxSessionLoras = 4;  // adapt::kMaxSessionLoras
inline constexpr unsigned kMaxRank = 128;        // adapt::kMaxLoraRank
inline constexpr unsigned kMaxSpans = 8;

/// One adapter's pair for one matrix (dense: experts 0).
struct LoraSlot {
  const __half* a;  ///< [max(experts, 1)][rank][in]
  const __half* b;  ///< [max(experts, 1)][out][rank]
  std::uint32_t rank;
  std::uint32_t in;
  std::uint32_t out;
  std::uint32_t experts;
  float scale;  ///< alpha / rank
};

/// A session's choice for one matrix: kMaxSessionLoras of these in a row.
struct LoraWord {
  std::int32_t slot;  ///< index into the slot table, -1 for none
  float scale;        ///< the request's run-time scale
};

/// Rows [previous end_row, end_row) read `words` (null: unchanged).
struct LoraSpan {
  std::uint32_t end_row;
  const LoraWord* words;
};

struct LoraSpans {
  LoraSpan spans[kMaxSpans];
  std::uint32_t count;
};

/// How a launch's rows read x and pick an expert's pair. Row r reads x row
/// r / x_div (x_div 0 counts as 1); with `ids`, an expert slot (experts > 0)
/// uses pair ids[r], and a row whose id is outside [0, experts) is skipped.
/// Without `ids` every slot uses pair 0 (dense matrices). Routed experts:
/// the gate/up projections read token row r / used (x_div = used), the down
/// projection its own assignment row (x_div = 1).
struct LoraRows {
  const std::int32_t* ids;
  std::uint32_t x_div;
};

/// Per row: kMaxSessionLoras x kMaxRank FP32 values.
inline constexpr std::size_t kTRowFloats =
    std::size_t{kMaxSessionLoras} * kMaxRank;

}  // namespace gufo::kernels::rocm::adapt

#endif  // GUFO_KERNELS_ROCM_ADAPT_LORA_TYPES_HPP_
