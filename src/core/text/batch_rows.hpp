#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace gufo::core {

// Packing order also determines scatter offsets for logits and speculative
// state. Validate the whole request before touching any participant's slots.
struct BatchRows {
  enum class Error { None, Session, Duplicate, Width, Capacity };
  Error error{};
  std::uint32_t total{}, widest{};

  static BatchRows Pack(std::size_t sessions, std::uint32_t capacity,
                        auto session, auto width,
                        std::span<std::uint32_t> offsets = {}) {
    if (!offsets.empty() && offsets.size() < sessions)
      throw std::invalid_argument("insufficient batch row offsets");
    if (!sessions)
      return {Error::Width};
    BatchRows result;
    for (std::size_t i = 0; i < sessions; ++i) {
      const auto* owner = session(i);
      if (!owner)
        return {Error::Session};
      for (std::size_t j = 0; j < i; ++j)
        if (session(j) == owner)
          return {Error::Duplicate};
      const std::size_t count = width(i);
      if (!count)
        return {Error::Width};
      if (count > capacity - result.total)
        return {Error::Capacity};
      if (!offsets.empty())
        offsets[i] = result.total;
      result.total += static_cast<std::uint32_t>(count);
      result.widest =
          std::max(result.widest, static_cast<std::uint32_t>(count));
    }
    return result;
  }

  template<class Item>
  static BatchRows PackTokens(std::span<const Item> items,
                              std::uint32_t capacity,
                              std::span<std::uint32_t> offsets) {
    return Pack(
        items.size(), capacity, [&](auto i) { return items[i].session; },
        [&](auto i) { return items[i].tokens.size(); }, offsets);
  }
  static bool FitsContext(std::size_t start, std::size_t count,
                          std::size_t context) {
    return start <= context && count <= context - start;
  }

  // Preserve order across runs of the primary route. Within a run the
  // secondary route can use a separate physical submission with its own rows.
  template<class Item>
  static bool ForCohorts(std::span<const Item> pending, std::span<Item> scratch,
                         auto primary, auto secondary, bool split, auto observe,
                         auto submit) {
    while (!pending.empty()) {
      const auto route = primary(pending.front());
      const auto end = std::ranges::find_if(
          pending, [&](const Item& item) { return primary(item) != route; });
      const auto run = pending.first(end - pending.begin());
      pending = pending.subspan(run.size());
      const auto count =
          static_cast<std::size_t>(std::ranges::count_if(run, secondary));
      observe(count, run.size());
      if (split && count && count != run.size()) {
        std::ranges::partition_copy(run, scratch.begin(),
                                    scratch.begin() + count, secondary);
        const auto packed = std::span<const Item>(scratch).first(run.size());
        if (!submit(packed.first(count), true) ||
            !submit(packed.subspan(count), false))
          return false;
      } else if (!submit(run, split && count == run.size())) {
        return false;
      }
    }
    return true;
  }
};
}  // namespace gufo::core
