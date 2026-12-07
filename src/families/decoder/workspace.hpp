#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

namespace gufo::families::decoder {

inline std::size_t CheckedMultiply(std::size_t a, std::size_t b) {
  if (a && b > std::numeric_limits<std::size_t>::max() / a)
    throw std::overflow_error("decoder workspace dimension overflow");
  return a * b;
}

// A pass declares its resident rows once. The same walk measures the backing
// allocation, binds typed kernel operands and accounts for alignment padding.
class Workspace {
public:
  explicit Workspace(std::size_t rows, void* base = nullptr)
      : rows_(rows), base_(static_cast<std::byte*>(base)) {}
  // Placement-sensitive allocators decide device vs managed storage per
  // allocation. An overlay still takes one allocation shared by its stages.
  Workspace(std::size_t rows, std::function<void*(std::size_t)> allocate)
      : rows_(rows), base_(nullptr), allocate_(std::move(allocate)) {}
  static Workspace Packed(std::size_t rows, void* base) {
    Workspace slots(rows, base);
    slots.alignment_ = alignof(float);
    return slots;
  }
  bool ok() const { return ok_; }
  static constexpr std::size_t kAlignment = 256;
  std::size_t bytes() const { return used_; }

  void* Bytes(std::size_t n, std::size_t alignment = 1) {
    n = std::max<std::size_t>(n, 1);
    if (allocate_) {
      auto* ptr = allocate_(n);
      ok_ &= ptr != nullptr;
      return ptr;
    }
    const std::size_t padding = -used_ % std::max(alignment_, alignment);
    const auto max = std::numeric_limits<std::size_t>::max();
    if (padding > max - used_ || n > max - (used_ + padding))
      throw std::overflow_error("decoder workspace size overflow");
    const auto offset = used_ + padding;
    used_ = offset + n;
    return base_ ? base_ + offset : nullptr;
  }
  template<class T>
  void Elements(T*& slot, std::size_t count) {
    slot =
        static_cast<T*>(Bytes(CheckedMultiply(count, sizeof(T)), alignof(T)));
  }
  template<class T>
  void operator()(T*& slot, std::size_t width) {
    Elements(slot, CheckedMultiply(rows_, width));
  }
  void operator()(void*& slot, std::size_t row_bytes) {
    slot = Bytes(CheckedMultiply(rows_, row_bytes));
  }
  void Rows(std::size_t width, auto&... slots) { ((*this)(slots, width), ...); }
  // Mutually exclusive stages start at the same offset. A slot used by
  // concurrent lanes belongs outside the overlay.
  void Overlay(auto&&... stages) {
    if (allocate_) {
      AllocateRows(
          rows_,
          [&](Workspace& packed) {
            // Overlay operands are whole 32-bit rows. Keep their original
            // packed strides within the aligned stage allocation.
            packed.alignment_ = alignof(float);
            packed.Overlay(stages...);
          },
          [&](std::size_t n) { return Bytes(n); });
      return;
    }
    const auto start = used_;
    auto end = start;
    const auto place = [&](auto& stage) {
      used_ = start;
      stage(*this);
      end = std::max(end, used_);
    };
    (place(stages), ...);
    used_ = end;
  }

  template<class Declare, class Allocate>
  static void* AllocateRows(std::size_t rows, Declare declare,
                            Allocate allocate) {
    Workspace size(rows);
    declare(size);
    void* base = allocate(size.bytes());
    if (base) {
      Workspace slots(rows, base);
      declare(slots);
    }
    return base;
  }

private:
  std::size_t rows_, used_{};
  std::byte* base_;
  std::function<void*(std::size_t)> allocate_;
  std::size_t alignment_{kAlignment};
  bool ok_{true};
};

template<class Visit>
void AttentionRows(Visit&& visit, float*& q, float*& k, float*& v,
                   std::size_t query, std::size_t kv) {
  visit(q, query);
  visit(k, kv);
  visit(v, kv);
}
}  // namespace gufo::families::decoder
