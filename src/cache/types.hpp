#ifndef GUFO_CACHE_TYPES_HPP_
#define GUFO_CACHE_TYPES_HPP_

#include <cstddef>
#include <cstdint>

namespace gufo::cache {

using Token = std::uint32_t;
using Rows = std::uint64_t;

// IDs are internal handles, never model pointers or user-provided labels.
struct ComponentId {
  std::uint32_t value{0};
  bool operator==(const ComponentId&) const = default;
};
struct SlotId {
  std::uint64_t value{0};
  bool operator==(const SlotId&) const = default;
};

struct BorrowedLocation {
  SlotId slot;
  std::uint64_t generation{};
  bool operator==(const BorrowedLocation&) const = default;
};

enum class ComponentKind : std::uint8_t {
  kAppendRows,
  kPrivateState,
};

struct ComponentDescriptor {
  ComponentId id;
  std::uint32_t layout_version{0};
  ComponentKind kind{ComponentKind::kAppendRows};
  // Private state may also name rows: it then holds state_bytes plus
  // row_bytes per valid row past the last multiple of rows_per_chunk (a
  // window of rows that restarts every rows_per_chunk; PrivateStateBytes).
  std::size_t row_bytes{0};
  Rows rows_per_chunk{0};
  std::size_t state_bytes{0};
};

// The bytes of a private component's state at `valid_rows`.
[[nodiscard]] constexpr std::size_t PrivateStateBytes(
    const ComponentDescriptor& d, Rows valid_rows) noexcept {
  return d.state_bytes +
         (d.rows_per_chunk
              ? static_cast<std::size_t>(valid_rows % d.rows_per_chunk) *
                    d.row_bytes
              : 0);
}
// The most bytes a private component's state can hold.
[[nodiscard]] constexpr std::size_t PrivateStateMaxBytes(
    const ComponentDescriptor& d) noexcept {
  return d.state_bytes +
         (d.rows_per_chunk
              ? static_cast<std::size_t>(d.rows_per_chunk - 1) * d.row_bytes
              : 0);
}
// A private component's rows are both named or both absent.
[[nodiscard]] constexpr bool PrivateRowsValid(
    const ComponentDescriptor& d) noexcept {
  return bool(d.row_bytes) == bool(d.rows_per_chunk);
}

struct ComponentPosition {
  ComponentId id;
  // Append components count their own rows, not target prompt tokens.
  // Private components report their exact logical execution boundary.
  Rows valid_rows{0};
  bool operator==(const ComponentPosition&) const = default;
};

struct Capabilities {
  // False explicitly describes models with no token-prefix continuation.
  bool continuation{false};
  bool persistent_encoding{false};
};

}  // namespace gufo::cache

#endif
