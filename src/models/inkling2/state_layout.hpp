// Component layout of an Inkling 2 Mini session for Gufo's component cache.
//
// One session holds, per layer visit (48 of them), a K and a V row stream (f16,
// 8 heads x 128 = 1024 values = 2 KiB per row), and a short-convolution
// history. The 8 full-attention visits are append rows (the whole history).
// This fork's cache has no window-row component kind (upstream's
// kWindowRows), so each of the 40 sliding-window visits' K and V is a private
// state of the last kWindowRows rows at the boundary (row r at index
// r - max(position - kWindowRows, 0), zero past the position): the rows a
// continuation reads. Everything else
// (conv state, logits of the last token, position and block framing) is
// private state that is valid only at its exact boundary. With a DSpark drafter
// the drafter's context rows (two window layers, one global layer, same row
// shape) and its Markov vector join them, so a restored prompt keeps its
// proposals.
//
// With --kv-cache-type kvarn-*, each global target visit's K and V streams are
// replaced by two components: its KVarN
// records (append rows of one group, 128 positions, each) and its FP16 plane
// (the sink and the tail, private state of the rows valid at the boundary).
// The drafter's global layer stays FP16.
//
// Host-side arithmetic only (no HIP): the engine access lives in
// session slot (host part in state_layout.cpp, HIP copies in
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

#include "src/families/decoder/snapshot.hpp"
#include "src/models/inkling2/config.hpp"
#include "src/models/inkling2/dspark_shape.hpp"
#include "src/models/inkling2/kvarn_layout.hpp"

namespace gufo::mem {
class Region;
}  // namespace gufo::mem

namespace gufo::models::inkling2 {

class Session;
class Engine;
class SessionHooks;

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

class StateLayout : public families::decoder::SnapshotSlots<StateComponent> {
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
  /// Bytes the growing streams take per token: 2 KiB per FP16 row stream,
  /// a record region's pages per the tokens one page holds.
  [[nodiscard]] std::size_t GrowingBytesPerToken() const;

private:
  std::uint32_t ring_rows_;
  std::size_t logits_bytes_, vocab_, conv_bytes_;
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

}  // namespace gufo::models::inkling2
