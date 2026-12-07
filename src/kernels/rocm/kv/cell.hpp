#pragma once
#include <stdexcept>

#include "src/kernels/rocm/kv/kvarn_layout.hpp"

namespace gufo::hip::attention {

[[nodiscard]] constexpr bool SupportedKvarnBits(int bits) {
  return bits == 4 || bits == 6 || bits == 8;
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
