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
// kF16Fragments: FP16 rows in the fragment-major prefill GEMM token layout
// (kernels/rocm/gemm/half_fragments.hpp).
enum class Format { kF32, kF16, kBF16, kQ8, kI32, kBytes, kF16Fragments };
// Slot and kernel names refer to static names from the model or kernel family.
struct Buffer {
  std::string_view slot{};
  std::uint32_t index{};
  Format format{Format::kF32};
  bool operator==(const Buffer&) const = default;
};
struct Shape {
  std::uint32_t rows{}, cols{}, inner{}, first_row{};
  // A cached layer fragment takes its row extent from its invocation.
  bool from_pass{};
  std::uint32_t range{};  // Index into the invocation's row ranges.
  static constexpr Shape PassRows(std::uint32_t cols = 0,
                                  std::uint32_t inner = 0,
                                  std::uint32_t range = 0) {
    return {0, cols, inner, 0, true, range};
  }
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
  bool fork_before{};  // Side also waits for the main work since its last fork.
};

using Launch = LaunchOp<std::string_view>;
struct BoundLaunch;
using Kernel = bool (*)(void*, const BoundLaunch&);
struct BoundLaunch : LaunchOp<Kernel> {};
using KernelTable = std::map<std::string_view, Kernel>;

// Type erase a family method when registering its kernel at load time.
template<class T, class Owner>
std::type_identity<Owner> MethodOwner(T Owner::*);

template<auto Method,
         class Frame = typename decltype(MethodOwner(Method))::type>
constexpr Kernel FamilyKernel = [](void* context, const BoundLaunch& op) {
  auto& frame = *static_cast<Frame*>(context);
  auto run = [&]() -> decltype(auto) {
    if constexpr (requires { (frame.*Method)(op); })
      return (frame.*Method)(op);
    else
      return (frame.*Method)();
  };
  if constexpr (std::is_void_v<decltype(run())>) {
    run();
    return true;
  } else
    return run();
};

// Some passes bind the same block at different row offsets or in different
// workspaces. Resolve its view from this invocation, then call the bound op.
template<auto View, auto Method>
constexpr Kernel ViewKernel = [](void* context, const BoundLaunch& op) {
  using Frame = typename decltype(MethodOwner(View))::type;
  auto& frame = *static_cast<Frame*>(context);
  auto view = [&] {
    if constexpr (requires { (frame.*View)(op); })
      return (frame.*View)(op);
    else
      return (frame.*View)();
  }();
  return FamilyKernel<Method, decltype(view)>(&view, op);
};

// The model supplies its unfused launches in execution order.
struct LaunchList {
  std::vector<Buffer> inputs, outputs;
  std::vector<Launch> launches;
  Launch& Add(std::string_view name, std::vector<Buffer> reads,
              std::vector<Buffer> writes, unsigned layer = 0,
              Shape shape = Shape::PassRows(), Lane lane = Lane::kMain,
              bool join = false) {
    return launches.emplace_back(Launch{name, shape, std::move(reads),
                                        std::move(writes), layer, lane, join});
  }
  Launch& Unary(std::string_view name, Buffer input, Buffer output,
                unsigned layer = 0) {
    return Add(name, {input}, {output}, layer);
  }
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
    if (op.fork_before && !on_side)
      throw std::invalid_argument("only a side launch can fork");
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
                                          const KernelTable& kernels,
                                          std::span<const Rewrite> rules = {}) {
  Slots available = Bindings(graph.inputs);
  auto validate = [](const Launch& op) {
    if (op.kernel.empty() || (op.shape.rows == 0) != op.shape.from_pass)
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
          op.layer, op.lane, op.join_before, op.fork_before}});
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
            return op.join_before || op.fork_before || op.lane != lane;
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
      fused->fork_before = prefix.front().fork_before;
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
inline std::vector<BoundLaunch> BuildPlan(LaunchList graph,
                                          const Capacities& capacity,
                                          PassShape pass,
                                          const KernelTable& kernels,
                                          std::span<const Rewrite> rules = {}) {
  ValidatePassShape(capacity, pass);
  return BuildPlan(std::move(graph), kernels, rules);
}

// Bind each distinct launch layout once. A pass supplies only its shape-class
// bits at execution, including for decode. The layout map owns stable entries.
template<class Layout, class Launches = std::vector<BoundLaunch>>
class PlanCache {
public:
  struct Program {
    Layout layout;
    Launches launches;
  };
  template<class Classify, class Build>
  PlanCache(unsigned mask, Classify classify, Build build)
      : mask_(mask), index_(std::size_t{mask} + 1) {
    for (unsigned key = mask;; key = (key - 1) & mask) {
      const auto layout = classify(key);
      auto [it, added] = programs_.try_emplace(layout);
      if (added)
        it->second = {layout, build(layout)};
      index_[key] = &it->second;
      if (!key)
        break;
    }
  }
  PlanCache(const PlanCache&) = delete;
  PlanCache& operator=(const PlanCache&) = delete;
  const Program& operator[](unsigned key) const { return *index_[key & mask_]; }

private:
  unsigned mask_;
  std::map<Layout, Program> programs_;
  std::vector<const Program*> index_;
};

// Splits a program into the launches computable from `ready` buffers alone
// (reading only those and the writes of launches already taken) and the
// rest, both in program order. A launch is taken only if running it ahead
// of every launch left behind before it changes no access order: it writes
// nothing they read or write and reads nothing they write. Side-lane, fork
// and join launches stay behind. The taken launches may run as soon as the
// ready buffers exist, e.g. on a side lane beside the producer of the other
// inputs. The split orders the taken launches only against those left
// behind before them: a lane split must join before any rest launch that
// reads the taken writes or writes what they read (check with
// ValidateLanes).
template<class Op>
std::pair<std::vector<Op>, std::vector<Op>> SplitReady(
    std::span<const Op> plan, std::span<const Buffer> ready) {
  std::map<Slot, bool> available, behind;  // behind: true if written
  for (Buffer b : ready)
    available[SlotOf(b)] = true;
  std::pair<std::vector<Op>, std::vector<Op>> split;
  for (const Op& op : plan) {
    bool take = op.lane == Lane::kMain && !op.join_before && !op.fork_before;
    for (Buffer b : op.reads) {
      const auto slot = SlotOf(b);
      const auto it = behind.find(slot);
      take = take && available.contains(slot) &&
             (it == behind.end() || !it->second);
    }
    for (Buffer b : op.writes)
      take = take && !behind.contains(SlotOf(b));
    if (take) {
      for (Buffer b : op.writes)
        available[SlotOf(b)] = true;
      split.first.push_back(op);
      continue;
    }
    for (Buffer b : op.reads)
      behind.emplace(SlotOf(b), false);
    for (Buffer b : op.writes)
      behind[SlotOf(b)] = true;
    split.second.push_back(op);
  }
  return split;
}

// Fork orders side after main. Join owns backend recovery if ordering fails.
// A failed launch drains any open side lane before releasing the call frame.
template<class Fork, class Join>
bool ExecutePlan(std::span<const BoundLaunch> plan, void* context, Fork fork,
                 Join join) {
  bool side_open = false;
  try {
    for (const auto& op : plan) {
      if (op.join_before) {
        side_open = false;
        if (!join())
          return false;
      }
      if (op.lane == Lane::kSide && (!side_open || op.fork_before)) {
        if (!fork()) {
          if (std::exchange(side_open, false))
            join();
          return false;
        }
        side_open = true;
      }
      if (!op.kernel(context, op)) {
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

// Single-stream programs have no backend lane operations.
inline bool ExecutePlan(std::span<const BoundLaunch> plan, void* context) {
  constexpr auto single = []() -> bool {
    throw std::logic_error("side lane in single-stream program");
  };
  return ExecutePlan(plan, context, single, single);
}
}  // namespace gufo::core::plan
