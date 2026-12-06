#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/text/capacities.hpp"

namespace gufo::core::plan {

enum class PassKind { kPrefill, kDecode, kVerify };
struct PassShape {
  PassKind kind;
  std::uint32_t rows, sessions, context;
};
enum class Format { kF32, kF16, kBF16, kQ8, kI32, kBytes };
// Slot and kernel names refer to static names from the model or kernel family.
struct Buffer {
  std::string_view slot{};
  std::uint32_t index{};
  Format format{Format::kF32};
  bool operator==(const Buffer&) const = default;
};
struct Shape {
  std::uint32_t rows{}, cols{}, inner{};
};
struct Launch {
  std::string_view kernel;
  Shape shape;
  std::vector<Buffer> reads, writes;
  std::uint32_t layer{};
};
// The model supplies its unfused launches in execution order.
struct LaunchList {
  std::vector<Buffer> inputs, outputs;
  std::vector<Launch> launches;
};
// A family rule returns its fused launch only when the kernel accepts the
// shapes and operand bindings in this adjacent sequence. First match wins.
struct Rewrite {
  std::span<const std::string_view> pattern;
  std::optional<Launch> (*fuse)(std::span<const Launch>);
};

using Slot = std::pair<std::string_view, std::uint32_t>;
inline Slot SlotOf(Buffer b) {
  return {b.slot, b.index};
}
using Slots = std::map<Slot, Format>;
inline void Require(const Slots& available, Buffer b) {
  auto it = available.find(SlotOf(b));
  if (it == available.end() || it->second != b.format)
    throw std::invalid_argument(
        "launch plan reads an unavailable slot or format");
}
// One kernel cannot bind the same physical slot in two formats at once.
inline Slots Bindings(std::span<const Buffer> buffers) {
  Slots slots;
  for (Buffer b : buffers) {
    if (b.slot.empty())
      throw std::invalid_argument("unnamed launch slot");
    const auto [it, added] = slots.emplace(SlotOf(b), b.format);
    if (!added && it->second != b.format)
      throw std::invalid_argument("conflicting formats for a launch slot");
  }
  return slots;
}

// A rewrite may remove scratch results only until their next definition.
// Check the original use chain even when an older value of the same slot
// happens to be in the same format.
inline bool PreservesUses(std::span<const Launch> pattern, const Launch& fused,
                          std::span<const Launch> later,
                          std::span<const Buffer> outputs) {
  Slots produced, external;
  for (const auto& op : pattern) {
    for (Buffer b : op.reads)
      if (!produced.contains(SlotOf(b)))
        external[SlotOf(b)] = b.format;
    for (Buffer b : op.writes)
      produced[SlotOf(b)] = b.format;
  }
  if (Bindings(fused.reads) != external)
    return false;
  for (const auto& [slot, format] : Bindings(fused.writes)) {
    auto it = produced.find(slot);
    if (it == produced.end() || it->second != format)
      return false;
    produced.erase(it);
  }
  for (const auto& op : later) {
    if (produced.empty())
      return true;
    for (Buffer b : op.reads)
      if (produced.contains(SlotOf(b)))
        return false;
    for (Buffer b : op.writes)
      produced.erase(SlotOf(b));
  }
  return std::ranges::none_of(
      outputs, [&](Buffer b) { return produced.contains(SlotOf(b)); });
}

inline std::vector<Launch> BuildPlan(LaunchList graph,
                                     const Capacities& capacity, PassShape pass,
                                     std::span<const Rewrite> rules = {}) {
  if (!pass.sessions || pass.sessions > capacity.batch ||
      pass.rows < pass.sessions || pass.context > capacity.context ||
      (pass.kind == PassKind::kDecode && pass.rows != pass.sessions) ||
      (pass.kind == PassKind::kVerify &&
       pass.rows >
           std::uint64_t{pass.sessions} * (std::uint64_t{capacity.draft} + 1)))
    throw std::invalid_argument("pass shape exceeds capacity");
  Slots available = Bindings(graph.inputs);
  auto validate = [](const Launch& op) {
    if (op.kernel.empty() || !op.shape.rows)
      throw std::invalid_argument("invalid launch");
  };
  for (const auto& op : graph.launches) {
    validate(op);
    for (Buffer b : op.reads)
      Require(available, b);
    for (const auto& [slot, format] : Bindings(op.writes))
      available[slot] = format;
  }
  for (Buffer b : graph.outputs)
    Require(available, b);
  if (rules.empty())
    return std::move(graph.launches);
  for (auto rule : rules)
    if (rule.pattern.empty() || !rule.fuse)
      throw std::invalid_argument("invalid rewrite");

  std::vector<Launch> result;
  auto remaining = std::span(graph.launches);
  while (!remaining.empty()) {
    std::size_t matched = 0;
    for (const auto& rule : rules) {
      if (rule.pattern.size() > remaining.size())
        continue;
      auto prefix = remaining.first(rule.pattern.size());
      if (!std::ranges::equal(prefix, rule.pattern, {}, &Launch::kernel))
        continue;
      auto fused = rule.fuse(prefix);
      if (!fused ||
          !PreservesUses(prefix, *fused, remaining.subspan(prefix.size()),
                         graph.outputs))
        continue;
      validate(*fused);
      result.push_back(std::move(*fused));
      matched = prefix.size();
      break;
    }
    if (!matched) {
      result.push_back(std::move(remaining.front()));
      matched = 1;
    }
    remaining = remaining.subspan(matched);
  }
  return result;
}
}  // namespace gufo::core::plan
