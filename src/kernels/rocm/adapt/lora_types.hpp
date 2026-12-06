#ifndef GUFO_KERNELS_ROCM_ADAPT_LORA_TYPES_HPP_
#define GUFO_KERNELS_ROCM_ADAPT_LORA_TYPES_HPP_

// Host-visible types of the multi-LoRA kernels (lora.hpp): the device slot
// table entry, a session's per-matrix words and the pass's row spans.

#include <hip/hip_fp16.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace gufo::kernels::rocm::adapt {

// Default delta-row stride for standalone callers. Loaded banks use LoraTRank.
inline constexpr unsigned kDefaultRankStride = 128;
inline constexpr unsigned kDefaultStackStride = 4;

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

/// A session's choice for one matrix: the loaded stack stride of these in a
/// row.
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
  const LoraSpan* table{};
  std::uint32_t count{};
  LoraSpan single{};
  std::uint32_t first_row{};
  std::size_t word_offset{};  ///< Matrix row in each session's device words.

  static LoraSpans Single(LoraSpan span) { return {nullptr, 1, span}; }
};

/// How a launch's rows read x and pick an expert's pair. Launch row i
/// stands for source row r: r = i, or with a `list`, r = list[list_first +
/// i] (rows at or past *list_end, or with a negative entry, are skipped).
/// Source row r reads x row r / x_div (x_div 0 counts as 1), the words of
/// the span holding r, and writes y row r; t row i holds its delta. With
/// `ids`, an expert slot (experts > 0) uses pair ids[r], and a row whose id
/// is outside [0, experts) is skipped. Without `ids` every slot uses pair 0
/// (dense matrices). Routed experts: the gate/up projections read token row
/// r / used (x_div = used), the down projection its own assignment row
/// (x_div = 1). A list sorted by expert (the routed GEMMs' compacted rows)
/// lets neighbouring launch rows share one expert's A and B reads.
struct LoraRows {
  const std::int32_t* ids;
  std::uint32_t x_div;
  const std::int32_t* list;
  const std::int32_t* list_end;
  std::uint32_t list_first;
  std::uint32_t stack{kDefaultStackStride};
};

/// Default delta-row storage for the standalone operator API.
inline constexpr std::size_t kTRowFloats =
    std::size_t{kDefaultStackStride} * kDefaultRankStride;

/// Round a loaded rank up to whole shrink chunks. Zero signals overflow.
constexpr std::uint32_t LoraTRank(std::uint32_t rank) noexcept {
  if (rank > std::numeric_limits<std::uint32_t>::max() - 7U)
    return 0;
  return rank ? (rank + 7U) / 8U * 8U : 8U;
}

}  // namespace gufo::kernels::rocm::adapt

#endif  // GUFO_KERNELS_ROCM_ADAPT_LORA_TYPES_HPP_
