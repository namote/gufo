// Component layout of an Inkling 2 Mini session for Gufo's component cache.
//
// One session holds, per layer visit (48 of them), a K and a V row stream (f16,
// 8 heads x 128 = 1024 values = 2 KiB per row), and a short-convolution
// history. The 8 full-attention visits are append rows (the whole history).
// This fork's cache has no window-row component kind (upstream's
// kWindowRows), so each of the 40 sliding-window visits' K and V is a private
// state of the last kWindowRows rows at the boundary (row r at index
// r - max(position - kWindowRows, 0), zero past the position): the rows a
// continuation reads (plan/inkling2/I2-DESIGN.md §3.2). Everything else
// (conv state, logits of the last token, position and block framing) is
// private state that is valid only at its exact boundary. With a DSpark drafter
// the drafter's context rows (two window layers, one global layer, same row
// shape) and its Markov vector join them, so a restored prompt keeps its
// proposals.
//
// With --kv-cache-type kvarn-*, each global target visit's K and V streams are
// replaced by two components (plan/inkling2/I5-DESIGN.md §2.3): its KVarN
// records (append rows of one group, 128 positions, each) and its FP16 plane
// (the sink and the tail, private state of the rows valid at the boundary).
// The drafter's global layer stays FP16.
//
// Host-side arithmetic only (no HIP): the engine access lives in
// SessionStateAccess (host part in state_layout.cpp, HIP copies in
// state_access.cpp), the single place that knows how a Session lays its
// buffers out.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/adapter.hpp>
#include <span>
#include <string>
#include <vector>

#include "src/models/inkling2/config.hpp"
#include "src/models/inkling2/kvarn_layout.hpp"

namespace gufo::mem {
class Region;
}  // namespace gufo::mem

namespace gufo::models::inkling2 {

class Session;
class Engine;
class SessionHooks;

inline constexpr std::size_t kVisits = 48;
inline constexpr std::size_t kKvRowBytes = 1024 * 2;  // one K or V row, f16
inline constexpr std::size_t kConvBytesPerVisit =
    6656 * 3 * 4;  // F32 [6656][3]
inline constexpr std::size_t kConvBytes = kVisits * kConvBytesPerVisit;
inline constexpr cache::Rows kRowsPerChunk = 256;
inline constexpr cache::Rows kWindowRows = 1024;
inline constexpr std::size_t kMetaBytes = 64;
/// One sliding-window K or V stream as private state: kWindowRows rows.
inline constexpr std::size_t kWindowStateBytes = kWindowRows * kKvRowBytes;
/// The first row a window state at `position` holds.
[[nodiscard]] constexpr cache::Rows WindowFirstRow(cache::Rows position) {
  return position > kWindowRows ? position - kWindowRows : 0;
}
/// Splits rows [first, end) of one K or V stream of `rows` rows into the
/// contiguous pieces that hold them: a window ring keeps row r at r % rows
/// (wrapping), a global stream at r. Calls `piece(stream_row, count)` in
/// order while it returns true.
template<typename Piece>
void ForEachRowPiece(cache::Rows first, cache::Rows end, std::size_t rows,
                     bool ring, Piece&& piece) {
  while (first < end) {
    const std::size_t at = ring ? first % rows : first;
    const std::size_t n =
        ring ? std::min<std::size_t>(end - first, rows - at) : end - first;
    if (!piece(at, n))
      return;
    first += n;
  }
}
/// Whether a component holds rows (the global visits' K/V append rows).
[[nodiscard]] constexpr bool HasRows(cache::ComponentKind kind) {
  return kind == cache::ComponentKind::kAppendRows;
}
/// Drafter layers after the 48 target visits: visit kVisits + l.
inline constexpr std::uint32_t kDraftLayers = 3;
inline constexpr std::size_t kDraftFBytes = 2304 * 4;  // Markov vector, F32

enum class Part : std::uint8_t {
  kMeta,
  kLogits,
  kConv,
  kKey,
  kValue,
  kDraftF,
  kKvarnRecords,
  kKvarnPlane
};

struct StateComponent {
  cache::ComponentDescriptor descriptor;
  Part part;
  std::uint32_t visit{0};  // slot index 0..47 for kKey / kValue / kKvarn*
  /// kKey / kValue: a global visit (append rows) or a window ring (private
  /// window state). kKvarn*: always a global visit.
  bool global{false};
};

/// Whether a component holds a global visit's KVarN records.
[[nodiscard]] constexpr bool IsKvarnRecords(const StateComponent& c) {
  return c.part == Part::kKvarnRecords;
}

/// What the runner keeps beside the device state of a slot: where the text
/// stands inside the model's block structure (see runner.cpp Piece()).
enum class Block : std::uint8_t {
  kIdle,
  kAfterHeader,
  kText,
  kThinking,
  kTool,
  kToolBody
};

/// The 64-byte private metadata component. Fixed layout, little endian on the
/// supported hosts.
struct StateMeta {
  static constexpr std::uint32_t kVersion = 2;
  std::uint32_t version{kVersion};
  std::uint32_t block{0};
  std::uint64_t position{0};
  std::uint32_t logits_valid{0};
  std::uint32_t ring_rows{0};
  /// Drafter context: rows [draft_first, draft_valid), Markov vector of
  /// draft_f_pos (all zero without a drafter).
  std::uint64_t draft_first{0}, draft_valid{0}, draft_f_pos{0};
  /// KvType of the global visits (0 = fp16, as every earlier checkpoint).
  std::uint8_t kv_type{0};
  std::uint8_t reserved[15]{};
};
static_assert(sizeof(StateMeta) == kMetaBytes);

class StateLayout {
public:
  /// `ring_rows`: rows of one sliding-window ring (at least window + chunk -
  /// 1). `drafter`: the session also holds a DSpark drafter's context.
  /// `kv`: the storage of the global target visits.
  StateLayout(const Inkling2Config& config, std::uint32_t ring_rows,
              bool drafter = false, KvType kv = KvType::kFp16);

  [[nodiscard]] std::span<const StateComponent> components() const {
    return components_;
  }
  [[nodiscard]] const StateComponent& Component(cache::ComponentId id) const;
  [[nodiscard]] std::uint32_t ring_rows() const { return ring_rows_; }
  [[nodiscard]] std::size_t logits_bytes() const { return logits_bytes_; }
  [[nodiscard]] std::size_t vocab() const { return vocab_; }
  [[nodiscard]] bool drafter() const { return drafter_; }
  [[nodiscard]] KvType kv_type() const { return kv_; }
  [[nodiscard]] const KvarnFormat& kvarn() const { return kvarn_; }

  /// The frontier of every component for a session standing at `position`
  /// tokens.
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      std::size_t position) const;
  /// Bytes (rows, or private state) a restore to `position` must write into
  /// component `c`: rows [0, position), or the whole private state.
  [[nodiscard]] static std::pair<cache::Rows, cache::Rows> RestoreRange(
      const cache::ComponentDescriptor& d, cache::Rows position);
  /// Device bytes of one session for `context` tokens (matches
  /// Engine::session_bytes()): KVarN records in whole pages.
  [[nodiscard]] std::size_t SessionBytes(std::uint32_t context) const;
  [[nodiscard]] std::size_t PrivateBytes() const;
  /// Bytes the growing streams take per token: 2 KiB per FP16 row stream,
  /// a record region's pages per the tokens one page holds.
  [[nodiscard]] std::size_t GrowingBytesPerToken() const;

private:
  std::vector<StateComponent> components_;
  std::uint32_t ring_rows_;
  std::size_t logits_bytes_, vocab_;
  bool drafter_;
  KvType kv_;
  KvarnFormat kvarn_;
};

/// Zeroes the plane rows of `bytes` (bytes [offset, offset + size) of a
/// kKvarnPlane state, K plane then V plane) that a session at `position`
/// does not hold (KvarnPlaneRowValid), so a checkpoint's bytes depend only on
/// its rows.
void MaskKvarnPlane(std::uint64_t position, std::size_t offset,
                    std::span<std::byte> bytes);

/// The only code that touches a Session's buffers for the cache: row ranges in
/// and out (with the ring arithmetic of the window visits), conv history,
/// logits and the frontier. Synchronous (copies on the engine's default
/// stream); the engine mutex is NOT taken, so these are safe from the guard
/// callbacks inside Forward and from capture threads of an idle slot.
class SessionStateAccess {
public:
  [[nodiscard]] static std::size_t Position(const Session&);
  [[nodiscard]] static bool Global(const Session&, std::uint32_t visit);
  [[nodiscard]] static bool HasLogits(const Session&);
  static void LogitsOut(const Session&, std::byte* dst, std::size_t bytes);
  static void RowsOut(const Session&, std::uint32_t visit, bool value,
                      cache::Rows first, cache::Rows end, std::byte* dst);
  static void RowsIn(Session&, std::uint32_t visit, bool value,
                     cache::Rows first, cache::Rows end, const std::byte* src);
  /// `n` bytes at byte `inner` of the conv history of one visit.
  static void ConvVisitOut(const Session&, std::uint32_t visit,
                           std::size_t inner, std::size_t n, std::byte* dst);
  static void ConvVisitIn(Session&, std::uint32_t visit, std::size_t inner,
                          std::size_t n, const std::byte* src);
  /// Sets the frontier after a restore: position and (when `logits` is
  /// non-null) the logits.
  static void SetFrontier(Session&, std::size_t position, const float* logits,
                          std::size_t n);
  static void SetHooks(Session&, SessionHooks*);
  /// The KVarN tail of the global visits (session_rows.cpp); the reset tail
  /// for an fp16 session.
  [[nodiscard]] static hip::KvarnTail KvarnTailOf(const Session&);
  static void SetKvarnTail(Session&, const hip::KvarnTail& tail);
  /// Record rows [first, end) of a global visit through its region (park
  /// addresses), `end - first` groups of KvarnFormat::group_bytes.
  static void KvarnRecordsOut(const Session&, std::uint32_t visit,
                              cache::Rows first, cache::Rows end,
                              std::byte* dst);
  /// Record rows into the restore's staged pages.
  static void KvarnRecordsIn(Session&, std::uint32_t visit, cache::Rows first,
                             cache::Rows end, const std::byte* src);
  /// The page holding record rows [first, end), kept for a checkpoint; empty
  /// when it cannot be (rows past the frontier, across a page, or whole).
  [[nodiscard]] static cache::Adapter::RetainedRows KvarnRetainRecords(
      Session&, std::uint32_t visit, cache::Rows first, cache::Rows end);
  /// Bytes [offset, offset + n) of a visit's plane state (K plane, then V
  /// plane) at the session's position, invalid rows zero (state_access.cpp).
  static void KvarnPlaneOut(const Session&, std::uint32_t visit,
                            std::size_t offset, std::size_t n, std::byte* dst);
  /// A whole plane state (kKvarnPlaneStateBytes) into the visit's planes.
  static void KvarnPlaneIn(Session&, std::uint32_t visit, const std::byte* src);
  /// The drafter's context bounds and Markov vector (kDraftFBytes).
  static void DraftOut(const Session&, StateMeta& meta);
  static void DraftFOut(const Session&, std::size_t inner, std::size_t n,
                        std::byte* dst);
  static void DraftFIn(Session&, std::size_t inner, std::size_t n,
                       const std::byte* src);
  /// After SetFrontier: the restored drafter context, when `meta` holds one
  /// that ends at the frontier.
  static void DraftIn(Session&, const StateMeta& meta);
  /// Device bytes of rows [first, end) of a global visit, which never wrap.
  [[nodiscard]] static std::span<const std::byte> RowsView(const Session&,
                                                           std::uint32_t visit,
                                                           bool value,
                                                           cache::Rows first,
                                                           cache::Rows end);
  static void PrepareRestore(Session&, std::size_t rows);
  /// After every load of a restore: the staged pages take the session
  /// addresses (session_rows.cpp). False, with `error`, on failure.
  [[nodiscard]] static bool FinishRestore(Session&, std::string* error);
  static void AbortRestore(Session&) noexcept;
  /// A reset: the session's K/V pages go (those a checkpoint keeps stay).
  static void ReleaseRows(Session&) noexcept;
  /// Whether the global streams are demand-mapped (pages can be retained).
  [[nodiscard]] static bool DemandMapped(const Session&);
  /// The global rows of a visit, through their region (park addresses).
  static void GlobalRowsOut(const Session&, std::uint32_t visit, bool value,
                            cache::Rows first, cache::Rows end, std::byte* dst);
  static void GlobalRowsIn(Session&, std::uint32_t visit, bool value,
                           cache::Rows first, cache::Rows end,
                           const std::byte* src);
  /// The page holding rows [first, end) of a global stream, kept for a
  /// checkpoint; empty when it cannot be (rows past the position, across a
  /// page, or whole allocation).
  [[nodiscard]] static cache::Adapter::RetainedRows RetainRows(
      Session&, std::uint32_t visit, bool value, cache::Rows first,
      cache::Rows end);
  /// Copies `n` bytes from an arbitrary device pointer (e.g. an in-pass
  /// checkpoint buffer) to a cache host buffer via the snapshot copy path.
  static void DeviceBytesOut(const void* src, std::size_t n, std::byte* dst);

private:
  [[nodiscard]] static mem::Region* GlobalRegion(const Session&,
                                                 std::uint32_t visit,
                                                 bool value);
  /// One K or V row stream: a target visit's slot, or (visit >= kVisits) a
  /// drafter layer.
  struct Stream {
    void* base;
    std::size_t rows;
    bool global;
  };
  static Stream RowStream(const Session&, std::uint32_t visit, bool value);
};

}  // namespace gufo::models::inkling2
