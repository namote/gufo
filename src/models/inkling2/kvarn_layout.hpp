// KVarN storage of Inkling 2 Mini's global K/V.
//
// The shared KVarN format (src/kernels/rocm/kv/kvarn_layout.hpp) is unchanged:
// one record holds a 256-channel tile, here a pair of 128-wide KV heads (heads
// 2p and 2p+1, channels 256p..256p+255 of the 1,024-wide row), rotated by
// the normalised 256-point Hadamard. A group of 128 positions is four such
// records. Group 0 (the sink) and the tail stay FP16 in a plane of
// kKvarnFp16Tokens rows (KvarnFp16Row), unrotated.
//
// Records live on the session's demand-mapped pages (src/ext): regions take
// 1 KiB sub-rows, and each 2 MiB page holds a whole number of groups, so a
// group never crosses a page. Record row r is group r + 1.
//
// Host-only arithmetic: geometry, the record rows a pass writes, the tail
// after it, and the plane rows a checkpoint holds.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

#include "src/core/hip/kvarn_checkpoint.hpp"
#include "src/kernels/rocm/kv/kvarn_layout.hpp"
#include "src/models/inkling2/config.hpp"

namespace gufo::models::inkling2 {

/// Storage of the global visits' K/V (--kv-cache-type).
enum class KvType : std::uint8_t { kFp16, kKvarnK4V2, kKvarnK4V4, kKvarnK6V6 };

[[nodiscard]] constexpr bool IsKvarn(KvType type) {
  return type != KvType::kFp16;
}

/// The canonical --kv-cache-type spelling.
[[nodiscard]] constexpr std::string_view KvTypeName(KvType type) {
  switch (type) {
    case KvType::kKvarnK4V2:
      return "kvarn-k4v2";
    case KvType::kKvarnK4V4:
      return "kvarn-k4v4";
    case KvType::kKvarnK6V6:
      return "kvarn-k6v6";
    case KvType::kFp16:
      break;
  }
  return "fp16";
}

/// The type of a canonical spelling (the server maps --kv-cache-type by
/// name); empty for anything else.
[[nodiscard]] constexpr std::optional<KvType> ParseKvType(
    std::string_view name) {
  for (const auto type : {KvType::kFp16, KvType::kKvarnK4V2, KvType::kKvarnK4V4,
                          KvType::kKvarnK6V6})
    if (KvTypeName(type) == name)
      return type;
  return std::nullopt;
}

/// KV heads per record, records per group.
inline constexpr std::uint32_t kKvarnHeadsPerRecord = 2;
inline constexpr std::uint32_t kKvarnPairs =
    Inkling2Config{}.n_head_kv / kKvarnHeadsPerRecord;
inline constexpr std::uint32_t kKvarnPairWidth =
    Inkling2Config{}.head_dim * kKvarnHeadsPerRecord;
/// Bytes of one region sub-row (record regions are declared in these).
inline constexpr std::size_t kKvarnSubRowBytes = 1024;
/// The page size of demand-mapped session state (mem::kPageBytes).
inline constexpr std::size_t kKvarnPageBytes = std::size_t{2} << 20;
inline constexpr std::size_t kKvarnPageSubRows =
    kKvarnPageBytes / kKvarnSubRowBytes;
/// One K or V plane: kKvarnFp16Tokens rows of 1,024 f16.
inline constexpr std::size_t kKvarnPlaneRowBytes =
    std::size_t{kKvarnPairs} * kKvarnPairWidth * sizeof(std::uint16_t);
inline constexpr std::size_t kKvarnPlaneRows = hip::kKvarnFp16Tokens;
inline constexpr std::size_t kKvarnPlaneBytes =
    kKvarnPlaneRows * kKvarnPlaneRowBytes;
/// A visit's plane state for the cache: the K plane, then the V plane.
inline constexpr std::size_t kKvarnPlaneStateBytes = 2 * kKvarnPlaneBytes;

/// The geometry of one KVarN type.
struct KvarnFormat {
  int value_bits{0};
  int key_bits{0};
  hip::KvarnValueOrder order{hip::KvarnValueOrder::kChannelMajor};
  std::size_t record_bytes{0};  // one pair
  std::size_t group_bytes{0};   // kKvarnPairs records
  std::size_t group_sub_rows{0};
  std::size_t groups_per_page{0};
  std::size_t tokens_per_page{0};
};

/// k4v2 and k4v4: channel-major values (27B's records); k6v6: token-major
/// (the only order the quantizer has for 6 bits). Zeros for fp16.
[[nodiscard]] constexpr KvarnFormat KvarnFormatOf(KvType type) {
  KvarnFormat f;
  switch (type) {
    case KvType::kKvarnK4V2:
      f.value_bits = 2;
      f.key_bits = 4;
      break;
    case KvType::kKvarnK4V4:
      f.value_bits = 4;
      f.key_bits = 4;
      break;
    case KvType::kKvarnK6V6:
      f.value_bits = 6;
      f.key_bits = 6;
      f.order = hip::KvarnValueOrder::kTokenMajor;
      break;
    case KvType::kFp16:
      return f;
  }
  f.record_bytes =
      hip::KvarnRecord(f.value_bits, f.order, f.key_bits, kKvarnPairWidth)
          .bytes;
  f.group_bytes = kKvarnPairs * f.record_bytes;
  f.group_sub_rows =
      (f.group_bytes + kKvarnSubRowBytes - 1) / kKvarnSubRowBytes;
  f.groups_per_page = kKvarnPageSubRows / f.group_sub_rows;
  f.tokens_per_page = f.groups_per_page * hip::kKvarnGroupTokens;
  return f;
}
static_assert(KvarnFormatOf(KvType::kKvarnK4V2).group_bytes == 107520 &&
              KvarnFormatOf(KvType::kKvarnK4V2).group_sub_rows == 105 &&
              KvarnFormatOf(KvType::kKvarnK4V2).groups_per_page == 19);
static_assert(KvarnFormatOf(KvType::kKvarnK4V4).group_bytes == 140288 &&
              KvarnFormatOf(KvType::kKvarnK4V4).groups_per_page == 14);
static_assert(KvarnFormatOf(KvType::kKvarnK6V6).group_bytes == 205824 &&
              KvarnFormatOf(KvType::kKvarnK6V6).groups_per_page == 10);
// Every group is a whole number of sub-rows, so record offsets need no
// rounding inside a page.
static_assert(
    KvarnFormatOf(KvType::kKvarnK4V2).group_bytes % kKvarnSubRowBytes == 0 &&
    KvarnFormatOf(KvType::kKvarnK4V4).group_bytes % kKvarnSubRowBytes == 0 &&
    KvarnFormatOf(KvType::kKvarnK6V6).group_bytes % kKvarnSubRowBytes == 0);

/// Record rows a session at `position` holds: every complete group after
/// the sink (KvarnReadGroups).
[[nodiscard]] constexpr std::size_t KvarnRecordRows(std::uint64_t position) {
  return hip::KvarnReadGroups(static_cast<std::uint32_t>(
      std::min<std::uint64_t>(position, 0xFFFFFFFFU)));
}

/// First sub-row of record row `row` (group row + 1).
[[nodiscard]] constexpr std::size_t KvarnRecordSubRow(const KvarnFormat& f,
                                                      std::size_t row) {
  return (row / f.groups_per_page) * kKvarnPageSubRows +
         (row % f.groups_per_page) * f.group_sub_rows;
}
/// Byte offset of record row `row` from the region base.
[[nodiscard]] constexpr std::size_t KvarnRecordOffset(const KvarnFormat& f,
                                                      std::size_t row) {
  return KvarnRecordSubRow(f, row) * kKvarnSubRowBytes;
}
/// Sub-rows that back record rows [0, rows): up to the end of the last one.
[[nodiscard]] constexpr std::size_t KvarnSubRowsFor(const KvarnFormat& f,
                                                    std::size_t rows) {
  return rows == 0 ? 0 : KvarnRecordSubRow(f, rows - 1) + f.group_sub_rows;
}
/// Pages of one region that hold record rows [0, rows).
[[nodiscard]] constexpr std::size_t KvarnRecordPages(const KvarnFormat& f,
                                                     std::size_t rows) {
  return (rows + f.groups_per_page - 1) / f.groups_per_page;
}
/// Sub-rows of a record region for `context` positions: whole pages.
[[nodiscard]] constexpr std::size_t KvarnRegionSubRows(const KvarnFormat& f,
                                                       std::uint32_t context) {
  return std::max<std::size_t>(1,
                               KvarnRecordPages(f, KvarnRecordRows(context))) *
         kKvarnPageSubRows;
}

/// Growing bytes per token of `regions` record regions, with the unused tail
/// of each page.
[[nodiscard]] constexpr std::size_t KvarnBytesPerToken(const KvarnFormat& f,
                                                       std::size_t regions) {
  return (regions * kKvarnPageBytes + f.tokens_per_page - 1) /
         f.tokens_per_page;
}

/// The tail of a reset session: nothing written, the sink not flushed.
[[nodiscard]] constexpr hip::KvarnTail KvarnResetTail() {
  return {.flushed_end = hip::kKvarnSinkTokens, .written_end = 0};
}

/// What a pass writing positions [first, end) does. Inkling quantizes a group
/// as soon as its last row is written (Flash-Next's group-end rule), so no
/// group lags: a pass quantizes the groups that complete inside it,
/// (first, end], and every earlier complete group is already a record.
/// The record rows it writes are [first_record, end_record) (empty when they
/// are equal); `tail` is the state after it. `error` names a pass that cannot
/// run: a rewind into a group the ring no longer holds (PlanKvarnPass /
/// PlanKvarnPrefill), more than kKvarnMaxPassRows rows outside a prefill, or
/// a lagging group.
struct KvarnWrites {
  std::size_t first_record{0};
  std::size_t end_record{0};
  hip::KvarnTail tail{KvarnResetTail()};
  std::string_view error;
};

/// The record rows a pass over [first, end) can write, from the tail before
/// it (no validation): every group that completes inside the pass.
[[nodiscard]] constexpr KvarnWrites KvarnWrittenRecords(
    const hip::KvarnTail& tail, std::uint32_t first, std::uint32_t end) {
  KvarnWrites w;
  const std::uint32_t target =
      std::max(hip::kKvarnSinkTokens,
               first >> hip::kKvarnGroupShift << hip::kKvarnGroupShift);
  const std::uint32_t lo =
      std::max(1U, std::min(tail.flushed_end, target) >> hip::kKvarnGroupShift);
  const std::uint32_t hi = end >> hip::kKvarnGroupShift;
  w.first_record = lo - 1;
  w.end_record = hi > lo ? hi - 1 : lo - 1;
  w.tail.flushed_end =
      std::max(hip::kKvarnSinkTokens,
               end >> hip::kKvarnGroupShift << hip::kKvarnGroupShift);
  w.tail.written_end = std::max(tail.written_end, end);
  return w;
}

/// KvarnWrittenRecords with the shared rules' checks: PlanKvarnPrefill for a
/// prompt chunk, PlanKvarnPass for decode and verification rows.
[[nodiscard]] constexpr KvarnWrites PlanKvarnWrites(const hip::KvarnTail& tail,
                                                    std::uint32_t first,
                                                    std::uint32_t end,
                                                    bool prefill) {
  KvarnWrites w;
  if (end <= first) {
    w.error = "KVarN passes write at least one row";
    return w;
  }
  std::uint32_t groups = 0;
  if (prefill) {
    const auto plan = hip::PlanKvarnPrefill(tail, first, end - first);
    w.error = plan.error;
    groups = plan.groups;
  } else {
    const auto plan = hip::PlanKvarnPass(tail, first, end - first);
    w.error = plan.error;
    groups = plan.groups;
  }
  if (!w.error.empty())
    return w;
  if (groups != 0) {
    w.error = "KVarN group left unquantized before a pass";
    return w;
  }
  return KvarnWrittenRecords(tail, first, end);
}

/// The tail of a session restored at `position`: records of every complete
/// group, the sink, and the FP16 tail [floor128(position), position).
[[nodiscard]] constexpr hip::KvarnTail KvarnRestoredTailAt(
    std::uint64_t position) {
  const auto tail =
      hip::KvarnRestoredTail(position, hip::KvarnRowsAt(position, position));
  return tail.value_or(KvarnResetTail());
}

/// Whether plane row `row` holds a valid FP16 row for a session at
/// `position`: the sink rows below it, and the tail positions
/// [max(128, floor128(position)), position).
[[nodiscard]] constexpr bool KvarnPlaneRowValid(std::uint64_t position,
                                                std::size_t row) {
  if (row < hip::kKvarnSinkTokens)
    return row < position;
  if (position <= hip::kKvarnSinkTokens || row >= kKvarnPlaneRows)
    return false;
  const auto rows = hip::KvarnRowsAt(position, position);
  const std::uint64_t base = position - rows.tail;
  // The ring row of a position p >= 128 is 128 + (p - 128) % 256; the tail
  // has fewer than 128 positions, so at most one of them maps to `row`.
  const std::uint64_t first_row =
      hip::KvarnFp16Row(static_cast<std::uint32_t>(base));
  const std::uint64_t ring = hip::kKvarnTailRingTokens;
  const std::uint64_t offset = (row - hip::kKvarnSinkTokens + ring -
                                (first_row - hip::kKvarnSinkTokens)) %
                               ring;
  return offset < rows.tail;
}

}  // namespace gufo::models::inkling2
