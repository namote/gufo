// Extension state declarations. Shape and buffer IDs follow the Gufo
// extension interface (MIT, gufo-org/gufo 71440da3). Each declaration
// records the memory that its allocator and capacity planner will use.
#ifndef GUFO_EXT_STATE_DECLARATION_HPP_
#define GUFO_EXT_STATE_DECLARATION_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gufo::mem {

/// Bytes of one page of demand-mapped state (where it is mapped).
inline constexpr std::size_t kPageBytes = std::size_t{2} << 20;

/// Rows of a region: `segments` runs of `rows` rows of `row_bytes`, each
/// `segment_stride` bytes apart.
struct RegionShape {
  std::size_t row_bytes{0};
  std::size_t rows{0};
  std::size_t segments{1};
  /// Zero means rows * row_bytes: segments back to back.
  std::size_t segment_stride{0};
};

/// The segment stride of `shape` (rows * row_bytes when it is zero).
[[nodiscard]] std::size_t SegmentStride(const RegionShape& shape) noexcept;

/// Bytes of 2 MiB pages that rows [0, rows) of every segment of `shape`
/// cover: the union of the segments' page ranges.
[[nodiscard]] std::size_t RegionPageBytes(const RegionShape& shape,
                                          std::size_t rows) noexcept;

/// How a buffer of session state takes memory.
enum class StateKind : std::uint8_t {
  /// Rows that grow with the context (K/V and the like).
  kContext,
  /// Rows at a fixed address, backed whole when the session is created.
  kWhole,
  /// State of a fixed size per session: one device allocation, zeroed.
  kFixed,
};

struct StateBuffer {
  StateKind kind{StateKind::kFixed};
  /// kFixed: one row of the buffer's bytes.
  RegionShape shape{};
  std::size_t tokens_per_row{1};
  std::size_t bytes{}, page_bytes{};
};

/// Index of a buffer in its declaration, in the order it was declared.
using StateBufferId = std::size_t;

/// How StateDeclaration counts a region's bytes.
enum class StateBytes : std::uint8_t {
  /// Its size: what it allocates without demand mapping.
  kSize,
  /// Its whole 2 MiB pages.
  kPages,
};

/// The state one session of a model holds, declared by the model and
/// allocated by the core (mem::SessionState). The same declaration gives the
/// bytes a runner claims, so a claim cannot drift from what sessions allocate.
class StateDeclaration {
public:
  /// `margin_tokens`: tokens the model backs past a frontier.
  explicit StateDeclaration(std::size_t margin_tokens = 0) noexcept
      : margin_tokens_(margin_tokens) {}

  /// A kContext buffer of `shape.rows` rows of `tokens_per_row` tokens.
  StateBufferId Context(const RegionShape& shape,
                        std::size_t tokens_per_row = 1) {
    return Append(
        {StateKind::kContext, shape, tokens_per_row ? tokens_per_row : 1});
  }
  /// A kWhole buffer.
  StateBufferId Whole(const RegionShape& shape) {
    return Append({StateKind::kWhole, shape});
  }
  /// A kFixed buffer of `bytes`.
  StateBufferId Fixed(std::size_t bytes) {
    return Append({StateKind::kFixed, {bytes ? bytes : 1, 1}});
  }

  [[nodiscard]] const std::vector<StateBuffer>& buffers() const noexcept {
    return buffers_;
  }
  [[nodiscard]] const StateBuffer& buffer(StateBufferId id) const {
    return buffers_.at(id);
  }
  [[nodiscard]] std::size_t margin_tokens() const noexcept {
    return margin_tokens_;
  }
  /// Whether any buffer grows with the context.
  [[nodiscard]] bool has_context() const noexcept {
    return context_regions_ != 0;
  }
  [[nodiscard]] std::size_t context_regions() const noexcept {
    return context_regions_;
  }

  /// Bytes of buffer `id`.
  [[nodiscard]] std::size_t Bytes(StateBufferId id, StateBytes count) const {
    const auto& b = buffer(id);
    return count == StateBytes::kSize ? b.bytes : b.page_bytes;
  }
  /// Bytes of every buffer.
  [[nodiscard]] std::size_t Bytes(StateBytes count) const noexcept {
    return count == StateBytes::kSize ? size_ : page_bytes_;
  }
  /// Bytes of the kContext buffers.
  [[nodiscard]] std::size_t ContextBytes(StateBytes count) const noexcept {
    return count == StateBytes::kSize ? context_size_ : context_pages_;
  }

private:
  StateBufferId Append(StateBuffer buffer);
  std::size_t size_{}, page_bytes_{}, context_size_{}, context_pages_{},
      context_regions_{};
  std::size_t margin_tokens_{0};
  std::vector<StateBuffer> buffers_;
};

/// Bytes a region of `shape` spans: every segment's stride but the last's,
/// plus one segment's rows. What a region allocates without demand mapping.
[[nodiscard]] std::size_t RegionSpanBytes(const RegionShape& shape) noexcept;

}  // namespace gufo::mem

#endif  // GUFO_EXT_STATE_DECLARATION_HPP_
