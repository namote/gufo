#pragma once
#include <stdexcept>

#include "src/kernels/rocm/kv/kvarn_layout.hpp"

namespace gufo::hip::attention {

[[nodiscard]] constexpr bool SupportedKvarnBits(int bits) {
  return bits == 4 || bits == 6 || bits == 8;
}

/// The `--kv-cache-type` spelling of a session's trunk KV storage.
[[nodiscard]] constexpr std::string_view KvCacheTypeName(bool kvarn, int bits) {
  if (!kvarn)
    return "fp16";
  switch (bits) {
    case 4:
      return "kvarn-k4v4";
    case 6:
      return "kvarn-k6v6";
    case 8:
      return "kvarn-k8v8";
    default:
      return "invalid";
  }
}

template<class Launch>
inline void DispatchKvarnBits(int bits, Launch launch) {
  switch (bits) {
    case 4:
      return launch.template operator()<4>();
    case 6:
      return launch.template operator()<6>();
    case 8:
      return launch.template operator()<8>();
    default:
      throw std::invalid_argument("KVarN bits must be 4, 6 or 8");
  }
}

/// The KVarN FP16 plane: the shared layout's sink (group 0) and a
/// tail ring longer than its kKvarnTailRingTokens. A prompt row reads the
/// records of the groups that ended before its 2048-token cell and FP16 rows
/// from the cell start on (KvarnSource), so its values do not depend on where
/// the pass that runs it starts, and the ring keeps a whole cell plus the
/// groups a pass may still reopen.
inline constexpr std::uint32_t kKvarnCellTokens = 2048;
inline constexpr std::uint32_t kKvarnRingTokens =
    kKvarnCellTokens + 2 * hip::kKvarnGroupTokens;
static_assert(kKvarnCellTokens % hip::kKvarnGroupTokens == 0 &&
              kKvarnRingTokens % hip::kKvarnGroupTokens == 0);
inline constexpr std::uint32_t kKvarnPlaneTokens =
    hip::kKvarnSinkTokens + kKvarnRingTokens;
/// Row of `position` in the FP16 plane: the sink, then the tail ring.
[[nodiscard]] constexpr std::uint32_t KvarnPlaneRow(std::uint32_t position) {
  return hip::KvarnFp16Row(position, kKvarnRingTokens);
}
/// First position of the cell holding `position`.
[[nodiscard]] constexpr std::uint32_t KvarnCellStart(std::uint32_t position) {
  return position / kKvarnCellTokens * kKvarnCellTokens;
}
/// First FP16 ring row the frontier needs, excluding the sink.
[[nodiscard]] constexpr std::uint32_t KvarnHeldStart(std::uint32_t position) {
  return std::max(kKvarnSinkTokens, KvarnCellStart(position));
}

/// An unstaged write must leave room for the partial group leading it.
inline constexpr auto kKvarnDirectRows =
    kKvarnRingTokens - (hip::kKvarnGroupTokens - 1);

/// A checkpoint holds the FP16 sink, then the current window's live
/// rows at their offsets in that window. Only these spans may be read
/// from a reused ring. In the first window the sink occupies its own
/// slot and any overlapping window offsets are padding.
template<class Visit>
inline void VisitKvarnTail(std::uint32_t position, std::uint32_t window,
                           std::size_t width, Visit visit) {
  const auto sink = std::min(position, kKvarnSinkTokens);
  if (sink)
    visit(0, 0, sink * width);
  const auto first = position - position % window;
  for (auto p = std::max(kKvarnSinkTokens, first); p < position;) {
    const auto row = KvarnPlaneRow(p);
    const auto n = std::min(position - p, kKvarnPlaneTokens - row);
    visit((kKvarnSinkTokens + (p - first)) * width, row * width, n * width);
    p += n;
  }
}

struct KvarnCellPass {
  bool prefill{};
  std::uint32_t start{}, rows{}, staging_first{};
  std::uint32_t quant_first{kKvarnSinkTokens};
  std::uint32_t flushed_end{kKvarnSinkTokens};
};

struct KvarnCellWrite {
  KvarnCellPass pass;
  std::uint32_t first_group, groups;
  std::string_view error;
};

// Prompt arithmetic depends on the cell boundary even for a one-row chunk.
// Validate the entire staging range before quantizing any earlier group.
[[nodiscard]] constexpr KvarnCellWrite PlanKvarnCellWrite(
    const KvarnTail& tail, std::uint32_t start, std::uint32_t rows,
    std::size_t scratch_rows, bool prompt) {
  KvarnCellPass pass{.start = start, .rows = rows};
  if (!prompt && rows <= kKvarnMaxPassRows) {
    const auto plan = PlanKvarnPass(tail, start, rows, kKvarnRingTokens);
    pass.flushed_end = plan.flushed_end;
    return {pass, plan.first_group, plan.groups, plan.error};
  }
  const auto plan = PlanKvarnPrefill(tail, start, rows, kKvarnRingTokens);
  auto error = plan.error;
  pass.prefill = true;
  pass.staging_first = KvarnCellStart(start);
  pass.quant_first = plan.target;
  pass.flushed_end = plan.flushed_end;
  const auto held = KvarnHeldStart(start);
  if (error.empty() && start < tail.written_end && held < tail.written_end &&
      tail.written_end - held > kKvarnRingTokens)
    error =
        "KVarN cannot rewind into a cell whose FP16 rows the tail "
        "ring no longer holds";
  if (error.empty() && std::size_t{start - pass.staging_first} + rows >
                           scratch_rows + kKvarnCellTokens)
    error = "KVarN prompt chunk exceeds its staging rows";
  return {pass, plan.first_group, plan.groups, error};
}
}  // namespace gufo::hip::attention
