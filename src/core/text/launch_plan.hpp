#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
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
  std::uint32_t rows{}, cols{}, inner{}, first_row{};
};
enum class Lane { kMain, kSide };

template<class KernelId>
struct LaunchOp {
  KernelId kernel;
  Shape shape;
  std::vector<Buffer> reads, writes;
  std::uint32_t layer{};
  Lane lane{Lane::kMain};
  bool join_before{};  // Main waits for the open side window before this op.
};

using Launch = LaunchOp<std::string_view>;
struct BoundLaunch;
using Kernel = void (*)(void*, const BoundLaunch&);
struct BoundLaunch : LaunchOp<Kernel> {};
using KernelTable = std::map<std::string_view, Kernel>;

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

// The first side launch forks after the preceding main work. Between that
// fork and the join, lanes may share inputs but cannot modify each other's
// inputs or outputs. Successive launches on one lane are already ordered.
inline void ValidateLanes(std::span<const Launch> launches) {
  std::map<Slot, bool> main, side;  // true if written since the fork
  bool open = false;
  for (const Launch& op : launches) {
    const bool on_side = op.lane == Lane::kSide;
    if (op.join_before) {
      if (!open || on_side)
        throw std::invalid_argument(
            "join requires an open side lane and a main launch");
      main.clear();
      side.clear();
      open = false;
    }
    open |= on_side;
    if (!open)
      continue;
    auto& own = on_side ? side : main;
    const auto& other = on_side ? main : side;
    auto access = [&](Buffer b, bool write) {
      const auto slot = SlotOf(b);
      auto it = other.find(slot);
      if (it != other.end() && (write || it->second))
        throw std::invalid_argument(
            "conflicting launch slots across open lanes");
      own[slot] |= write;
    };
    for (Buffer b : op.reads)
      access(b, false);
    for (Buffer b : op.writes)
      access(b, true);
  }
  if (open)
    throw std::invalid_argument("pass ends before its side lane joins");
}

inline void ValidatePassShape(const Capacities& capacity, PassShape pass) {
  if (!pass.sessions || pass.sessions > capacity.batch ||
      pass.rows < pass.sessions || pass.context > capacity.context ||
      (pass.kind == PassKind::kDecode && pass.rows != pass.sessions) ||
      (pass.kind == PassKind::kVerify &&
       pass.rows >
           std::uint64_t{pass.sessions} * (std::uint64_t{capacity.draft} + 1)))
    throw std::invalid_argument("pass shape exceeds capacity");
}

inline std::vector<BoundLaunch> BuildPlan(LaunchList graph,
                                          const Capacities& capacity,
                                          PassShape pass,
                                          const KernelTable& kernels,
                                          std::span<const Rewrite> rules = {}) {
  ValidatePassShape(capacity, pass);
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
  ValidateLanes(graph.launches);
  for (auto rule : rules)
    if (rule.pattern.empty() || !rule.fuse)
      throw std::invalid_argument("invalid rewrite");

  std::vector<BoundLaunch> result;
  result.reserve(graph.launches.size());
  auto bind = [&](Launch& op) {
    const auto it = kernels.find(op.kernel);
    if (it == kernels.end() || !it->second)
      throw std::invalid_argument("unbound launch kernel: " +
                                  std::string(op.kernel));
    result.push_back(
        {{it->second, op.shape, std::move(op.reads), std::move(op.writes),
          op.layer, op.lane, op.join_before}});
  };
  auto remaining = std::span(graph.launches);
  while (!remaining.empty()) {
    std::size_t matched = 0;
    for (const auto& rule : rules) {
      if (rule.pattern.size() > remaining.size())
        continue;
      auto prefix = remaining.first(rule.pattern.size());
      if (!std::ranges::equal(prefix, rule.pattern, {}, &Launch::kernel))
        continue;
      const auto lane = prefix.front().lane;
      if (std::ranges::any_of(prefix.subspan(1), [lane](const Launch& op) {
            return op.join_before || op.lane != lane;
          }))
        continue;
      auto fused = rule.fuse(prefix);
      if (!fused ||
          !PreservesUses(prefix, *fused, remaining.subspan(prefix.size()),
                         graph.outputs))
        continue;
      validate(*fused);
      fused->lane = lane;
      fused->join_before = prefix.front().join_before;
      bind(*fused);
      matched = prefix.size();
      break;
    }
    if (!matched) {
      bind(remaining.front());
      matched = 1;
    }
    remaining = remaining.subspan(matched);
  }
  return result;
}
// A host-bound family launch. The callable binds its actual buffer views and
// must outlive this synchronous traversal (device work may queue normally).
struct Step {
  const void* buffers{};
  bool (*kernel)(const void*, const Shape&){};
  Shape shape{};
  Lane lane{Lane::kMain};
  bool join_before{};

  template<class F>
  static Step Bind(F& call, Shape shape, Lane lane = Lane::kMain,
                   bool join_before = false) {
    return {&call,
            [](const void* ptr, const Shape& s) {
              const auto& f = *static_cast<const F*>(ptr);
              if constexpr (std::is_invocable_v<const F&, const Shape&>)
                return f(s);
              else
                return f();
            },
            shape, lane, join_before};
  }
};

// Fork orders side after main. Join orders main after side and owns backend
// recovery if ordering fails. On a failed launch the tail never executes.
template<class Op, class Run, class Fork, class Join>
bool ExecuteSteps(std::span<const Op> plan, Run run, Fork fork, Join join) {
  bool side_open = false;
  try {
    for (const auto& op : plan) {
      if (op.join_before) {
        side_open = false;
        if (!join())
          return false;
      }
      if (op.lane == Lane::kSide && !side_open) {
        if (!fork())
          return false;
        side_open = true;
      }
      if (!run(op)) {
        if (side_open) {
          side_open = false;
          join();
        }
        return false;
      }
    }
  } catch (...) {
    if (side_open)
      join();
    throw;
  }
  return !side_open || join();
}

template<class Fork, class Join>
bool ExecutePlan(std::span<const Step> steps, Fork fork, Join join) {
  return ExecuteSteps(
      steps, [](const Step& op) { return op.kernel(op.buffers, op.shape); },
      fork, join);
}

template<class Fork, class Join>
void ExecutePlan(std::span<const BoundLaunch> plan, void* context, Fork fork,
                 Join join) {
  ExecuteSteps(
      plan,
      [&](const BoundLaunch& op) {
        op.kernel(context, op);
        return true;
      },
      [&] {
        fork();
        return true;
      },
      [&] {
        join();
        return true;
      });
}
}  // namespace gufo::core::plan
