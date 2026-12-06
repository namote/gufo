#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace gufo::core {

// Physical batch width from configured sessions and the resident row workspace.
struct Capacities {
  std::size_t batch{};
  std::uint32_t draft{}, context{};
  std::size_t lora_spans{};
  std::uint32_t lora_rank{}, lora_stack{};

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
