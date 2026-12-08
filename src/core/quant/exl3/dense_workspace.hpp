#pragma once

#include <algorithm>
#include <array>
#include <limits>
#include <type_traits>

#include "src/core/hip/device_buffer.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/quant/exl3/reference.hpp"

namespace gufo::quant::exl3 {
struct ProjectionCapacity {
  std::size_t input_width, output_width, mlp_width, prefill_rows;
  std::size_t dense_elements{};
};

struct ProjectionWorkspace : ReferenceScratch {
  explicit ProjectionWorkspace(ProjectionCapacity cap) {
    std::size_t i = 0;
    bytes = Visit(*this, cap, [&](auto*& ptr, std::size_t size) {
      auto& allocation = allocations[i++];
      allocation.Reset(size);
      ptr = allocation.template As<
          std::remove_pointer_t<std::remove_reference_t<decltype(ptr)>>>();
    });
    HIP_CHECK(hipMemset(fast_counters, 0,
                        fast_counter_count * sizeof(*fast_counters)));
  }
  static std::size_t Bytes(ProjectionCapacity cap) {
    ReferenceScratch view{};
    return Visit(view, cap, [](auto*&, auto) {});
  }
  std::size_t bytes{};

private:
  // Typed region sizes drive both the load-time allocation and footprint
  // report.
  static std::size_t Visit(ReferenceScratch& s, ProjectionCapacity cap,
                           auto bind) {
    const auto [k, n, mlp, prefill, dense] = cap;
    if (!k || !n)
      throw std::invalid_argument("empty EXL3 projection capacity");
    const auto product = [](std::size_t a, std::size_t b) {
      if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("EXL3 workspace size overflow");
      return a * b;
    };
    const auto pass = gufo::hip::kExl3FastRotatedRows;
    const auto rows =
        prefill ? std::max(prefill, pass) : gufo::hip::kExl3FastMaxRows;
    s.rotated_elements = product(rows, k);
    s.weight_elements = std::max(product(kHadamardSize, k), dense / 2);
    s.fast_input_elements = product(pass, k);
    s.fast_counter_count = 1 + (n - 1) / kHadamardSize;
    s.fast_down_input_elements = product(pass, mlp);
    s.fast_prefill_input_elements = product(prefill, k);
    std::size_t total = 0;
    const auto region = [&](auto*& ptr, std::size_t count) {
      const auto size = product(count, sizeof(*ptr));
      if (size > std::numeric_limits<std::size_t>::max() - total)
        throw std::overflow_error("EXL3 workspace size overflow");
      if (size)
        bind(ptr, size);
      total += size;
    };
    region(s.rotated, s.rotated_elements);
    region(s.weight, s.weight_elements);
    region(s.fast_input, s.fast_input_elements);
    region(s.fast_counters, s.fast_counter_count);
    region(s.fast_down_input, s.fast_down_input_elements);
    region(s.fast_prefill_input, s.fast_prefill_input_elements);
    return total;
  }
  std::array<core::hip::DeviceBuffer<>, 6> allocations;
};
}  // namespace gufo::quant::exl3
