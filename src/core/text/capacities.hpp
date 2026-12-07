#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace gufo::core {

// A footprint can be measured before upload or counted from resident
// allocations. Saturate so that an unrepresentable total never appears to fit.
struct WeightBudget {
  std::size_t bytes{};
  constexpr void Add(std::size_t allocation) noexcept {
    bytes +=
        std::min(allocation, std::numeric_limits<std::size_t>::max() - bytes);
  }
  constexpr std::size_t Remaining(std::size_t available) const noexcept {
    return available - std::min(available, bytes);
  }
};

// Physical batch width from configured sessions and the resident row workspace.
struct Capacities {
  std::size_t batch{};
  std::uint32_t draft{}, context{};
  std::size_t lora_spans{};
  std::uint32_t lora_rank{}, lora_stack{};
  WeightBudget weights{};

  static constexpr Capacities FromRows(std::size_t sessions, std::size_t rows,
                                       std::uint32_t draft = 0,
                                       std::uint32_t context = 0) {
    if (!sessions || rows <= draft)
      throw std::invalid_argument(
          "pass scratch cannot hold one configured session");
    return {std::min(sessions, rows / (std::size_t{draft} + 1)), draft,
            context};
  }
};
}  // namespace gufo::core
