#pragma once

#include "src/core/text/launch_plan.hpp"

namespace gufo::adapt {

enum class AddTerm { kLora, kAbliteration, kSteering };

// Grouped shrink/expand reads projection inputs. Removing a direction or
// adding a steering vector operates on the result of the preceding row op.
inline void AppendAddTerm(core::plan::LaunchList& list, AddTerm kind,
                          core::plan::Launch launch) {
  using namespace core::plan;
  const Buffer settings{"term_settings", static_cast<unsigned>(kind),
                        Format::kBytes};
  if (std::ranges::find(list.inputs, settings) == list.inputs.end())
    list.inputs.push_back(settings);
  launch.reads.push_back(settings);
  list.launches.push_back(std::move(launch));
}

inline auto BindAddTerm(bool present, AddTerm kind, core::plan::Kernel kernel) {
  using namespace core::plan;
  const Buffer x{"input"}, y{"output"};
  LaunchList list{{x, y}, {y}, {}};
  if (present)
    AppendAddTerm(list, kind,
                  {"add_term",
                   Shape::PassRows(),
                   kind == AddTerm::kLora ? std::vector<Buffer>{x, y}
                                          : std::vector<Buffer>{y},
                   {y}});
  return BuildPlan(std::move(list), {{"add_term", kernel}});
}

// Session ends are in tokens. A pass can start inside a session or emit
// several expert assignments per token. Zero and repeated ends are empty.
inline unsigned TermEndRow(unsigned end, unsigned first, unsigned rows,
                           unsigned per_row) {
  if (end <= first)
    return 0;
  return static_cast<unsigned>(
      std::min<std::uint64_t>(rows, std::uint64_t{end - first} * per_row));
}

// Clip empty ranges and coalesce adjacent sessions sharing a device table.
template<class Span, class SpanAt>
std::optional<std::span<Span>> PackTermRows(std::span<Span> buffer,
                                            std::size_t count, SpanAt at) {
  std::size_t used = 0;
  for (std::size_t i = 0; i < count; ++i) {
    auto row = at(i);
    if (!row.end_row || (used && row.end_row <= buffer[used - 1].end_row))
      continue;
    if (used && buffer[used - 1].words == row.words)
      buffer[used - 1].end_row = row.end_row;
    else {
      if (used == buffer.size())
        return std::nullopt;
      buffer[used++] = row;
    }
  }
  return buffer.first(used);
}

// Consecutive outputs sharing x share a shrink. A matrix can occur more
// than once (the full and indexed slices of a draft head).
template<class Binding, class SharesInput>
std::span<const Binding> FirstTermGroup(std::span<const Binding> bindings,
                                        std::size_t capacity,
                                        SharesInput shares) {
  if (!capacity)
    throw std::invalid_argument("no workspace for projection terms");
  auto group = bindings.first(std::min(bindings.size(), capacity));
  const auto last = std::ranges::find_if_not(
      group, [&](const auto& b) { return shares(group.front(), b); });
  return group.first(last - group.begin());
}

inline bool RunAddTerm(std::span<const core::plan::BoundLaunch> plan,
                       void* frame) {
  return core::plan::ExecutePlan(
      plan, frame, [] { return true; }, [] { return true; });
}

}  // namespace gufo::adapt
