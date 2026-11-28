// Copied from upstream Gufo src/mem/state_declaration.cpp and
// src/mem/account.cpp (RegionShape arithmetic), MIT, gufo-org/gufo 71440da3.
#include "src/ext/state_declaration.hpp"

#include <algorithm>
#include <stdexcept>

namespace gufo::mem {

namespace {

void CheckShape(const RegionShape& shape) {
  if (shape.row_bytes == 0 || shape.rows == 0 || shape.segments == 0)
    throw std::invalid_argument("state buffer without rows");
  // Compare in rows to avoid overflowing rows * row_bytes.
  if (shape.segment_stride != 0 &&
      shape.rows > shape.segment_stride / shape.row_bytes)
    throw std::invalid_argument("state buffer segments overlap");
}

}  // namespace

std::size_t SegmentStride(const RegionShape& shape) noexcept {
  return shape.segment_stride ? shape.segment_stride
                              : shape.rows * shape.row_bytes;
}

std::size_t RegionPageBytes(const RegionShape& shape,
                            std::size_t rows) noexcept {
  rows = std::min(rows, shape.rows);
  if (rows == 0 || shape.row_bytes == 0)
    return 0;
  const std::size_t stride = SegmentStride(shape);
  const std::size_t run = rows * shape.row_bytes;
  std::size_t pages = 0, previous_end = 0;
  for (std::size_t s = 0; s < shape.segments; ++s) {
    const std::size_t first = std::max(s * stride / kPageBytes, previous_end);
    const std::size_t end = (s * stride + run + kPageBytes - 1) / kPageBytes;
    pages += end > first ? end - first : 0;
    previous_end = std::max(previous_end, end);
  }
  return pages * kPageBytes;
}

std::size_t RegionSpanBytes(const RegionShape& shape) noexcept {
  if (shape.segments == 0)
    return 0;
  return (shape.segments - 1) * SegmentStride(shape) +
         shape.rows * shape.row_bytes;
}

StateBufferId StateDeclaration::Context(const RegionShape& shape,
                                        std::size_t tokens_per_row) {
  CheckShape(shape);
  buffers_.push_back(
      {.kind = StateKind::kContext,
       .shape = shape,
       .tokens_per_row = std::max<std::size_t>(tokens_per_row, 1)});
  return buffers_.size() - 1;
}

StateBufferId StateDeclaration::Whole(const RegionShape& shape) {
  CheckShape(shape);
  buffers_.push_back({.kind = StateKind::kWhole, .shape = shape});
  return buffers_.size() - 1;
}

StateBufferId StateDeclaration::Fixed(std::size_t bytes) {
  buffers_.push_back(
      {.kind = StateKind::kFixed,
       .shape = {.row_bytes = std::max<std::size_t>(bytes, 1), .rows = 1}});
  return buffers_.size() - 1;
}

bool StateDeclaration::has_context() const noexcept {
  return std::any_of(buffers_.begin(), buffers_.end(), [](const auto& b) {
    return b.kind == StateKind::kContext;
  });
}

std::size_t StateDeclaration::Bytes(StateBufferId id, StateBytes count) const {
  const StateBuffer& b = buffers_.at(id);
  if (b.kind == StateKind::kFixed)
    return b.shape.row_bytes;
  return count == StateBytes::kPages ? RegionPageBytes(b.shape, b.shape.rows)
                                     : RegionSpanBytes(b.shape);
}

std::size_t StateDeclaration::Bytes(StateBytes count) const noexcept {
  std::size_t bytes = 0;
  for (StateBufferId id = 0; id < buffers_.size(); ++id)
    bytes += Bytes(id, count);
  return bytes;
}

std::size_t StateDeclaration::ContextBytes(StateBytes count) const noexcept {
  std::size_t bytes = 0;
  for (StateBufferId id = 0; id < buffers_.size(); ++id) {
    if (buffers_[id].kind == StateKind::kContext)
      bytes += Bytes(id, count);
  }
  return bytes;
}

}  // namespace gufo::mem
