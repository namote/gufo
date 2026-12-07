#include "src/ext/state_declaration.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace gufo::mem {
namespace {

constexpr auto limit = std::numeric_limits<std::size_t>::max();

std::size_t CheckedTotal(std::size_t previous, std::size_t amount) {
  if (amount > limit - previous)
    throw std::overflow_error("session state byte count exceeds address space");
  return previous + amount;
}

}  // namespace

std::size_t SegmentStride(const RegionShape& s) noexcept {
  return s.segment_stride ? s.segment_stride : s.row_bytes * s.rows;
}

std::size_t RegionSpanBytes(const RegionShape& s) noexcept {
  return s.segments ? (s.segments - 1) * SegmentStride(s) + s.rows * s.row_bytes
                    : 0;
}

std::size_t RegionPageBytes(const RegionShape& s, std::size_t rows) noexcept {
  const auto bytes = std::min(s.rows, rows) * s.row_bytes;
  if (!bytes || !s.segments)
    return 0;
  // The page intervals start and end in order. Charge only the suffix
  // beyond the preceding interval, including when segments share pages.
  const auto stride = SegmentStride(s);
  std::size_t pages = 0, covered_end = 0;
  for (std::size_t i = 0; i < s.segments; ++i) {
    const auto offset = i * stride;
    const auto end = (offset + (bytes - 1)) / kPageBytes + 1;
    pages += end - std::max(offset / kPageBytes, covered_end);
    covered_end = end;
  }
  return pages * kPageBytes;
}

StateBufferId StateDeclaration::Append(StateBuffer b) {
  const auto& s = b.shape;
  if (!s.rows || !s.row_bytes || !s.segments)
    throw std::invalid_argument("session state needs nonempty rows");
  if (s.rows > limit / s.row_bytes)
    throw std::overflow_error("session state row extent exceeds address space");
  const auto run = s.rows * s.row_bytes, stride = SegmentStride(s);
  if (stride < run)
    throw std::invalid_argument("session state segments overlap");
  if (s.segments - 1 > (limit - run) / stride)
    throw std::overflow_error("session state span exceeds address space");

  b.bytes = RegionSpanBytes(s);
  if (b.kind != StateKind::kFixed && b.bytes > limit - (kPageBytes - 1))
    throw std::overflow_error(
        "session state page extent exceeds address space");
  b.page_bytes =
      b.kind == StateKind::kFixed ? b.bytes : RegionPageBytes(s, s.rows);
  const auto bytes = CheckedTotal(size_, b.bytes);
  const auto pages = CheckedTotal(page_bytes_, b.page_bytes);
  buffers_.push_back(b);
  size_ = bytes;
  page_bytes_ = pages;
  if (b.kind == StateKind::kContext) {
    ++context_regions_;
    context_size_ += b.bytes;
    context_pages_ += b.page_bytes;
  }
  return buffers_.size() - 1;
}

}  // namespace gufo::mem
