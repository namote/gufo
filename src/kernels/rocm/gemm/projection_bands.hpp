#pragma once
#include <bit>
#include <cstddef>
#include <stdexcept>
#include <vector>
namespace gufo::hip::gemm {
// Exact descriptors cover dyadic row bands and the configured endpoint. A
// missing descriptor selects the native projection when binding the range.
template<class Plan>
class ProjectionBands {
public:
  template<class Resolve>
  ProjectionBands(std::size_t capacity, bool prefer_native, Resolve resolve)
      : capacity_(capacity) {
    if (!capacity)
      throw std::invalid_argument("empty projection row capacity");
    if (prefer_native)
      return;
    for (std::size_t rows = 1; rows <= capacity; rows *= 2) {
      powers_.push_back(resolve(rows));
      native_only_ &= !powers_.back();
      if (rows > capacity / 2)
        break;
    }
    if (!std::has_single_bit(capacity)) {
      endpoint_ = resolve(capacity);
      native_only_ &= !endpoint_;
    }
  }
  std::size_t Capacity() const { return capacity_; }
  template<class Dispatch>
  void ForEach(std::size_t rows, Dispatch dispatch) const {
    if (rows > capacity_)
      throw std::out_of_range("projection exceeds its prepared range");
    if (!rows)
      return;
    if (native_only_ || (rows == capacity_ && !std::has_single_bit(rows))) {
      dispatch(rows, endpoint_);
      return;
    }
    while (rows) {
      const auto span = std::bit_floor(rows);
      dispatch(span, powers_[std::bit_width(span) - 1]);
      rows -= span;
    }
  }

private:
  std::size_t capacity_;
  bool native_only_{true};
  std::vector<Plan> powers_;
  Plan endpoint_{};
};
}  // namespace gufo::hip::gemm
