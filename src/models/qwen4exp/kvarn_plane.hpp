#ifndef GUFO_MODELS_QWEN4EXP_KVARN_PLANE_HPP_
#define GUFO_MODELS_QWEN4EXP_KVARN_PLANE_HPP_

#include <algorithm>
#include <cstdint>
#include <string_view>

#include "src/core/hip/kvarn_layout.hpp"

namespace gufo::models::qwen4exp {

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
  return position < hip::kKvarnSinkTokens
             ? position
             : hip::kKvarnSinkTokens +
                   (position - hip::kKvarnSinkTokens) % kKvarnRingTokens;
}
/// First position of the cell holding `position`.
[[nodiscard]] constexpr std::uint32_t KvarnCellStart(std::uint32_t position) {
  return position / kKvarnCellTokens * kKvarnCellTokens;
}
/// First position whose FP16 ring row a frontier at `position` needs
/// (KvarnSource): its cell start, past the sink.
[[nodiscard]] constexpr std::uint32_t KvarnHeldStart(std::uint32_t position) {
  return std::max(hip::kKvarnSinkTokens, KvarnCellStart(position));
}
/// The tail of a session resumed at `position` from a saved frontier: its
/// records reach the group floor and its ring holds FP16 rows from the
/// position's cell on, so a rewind before that is refused: written_end is
/// raised past the ring's reach of the group before (hip::PlanKvarnPass).
[[nodiscard]] constexpr hip::KvarnTail KvarnTailAt(std::uint32_t position) {
  const std::uint32_t held = KvarnHeldStart(position);
  return {
      .flushed_end =
          std::max(hip::kKvarnSinkTokens,
                   position / hip::kKvarnGroupTokens * hip::kKvarnGroupTokens),
      .written_end = held == hip::kKvarnSinkTokens
                         ? position
                         : std::max(position, held + kKvarnRingTokens -
                                                  hip::kKvarnGroupTokens + 1)};
}
/// Whether a pass ending at `end` closes a group after the sink, which it
/// quantizes at once: group (end >> kKvarnGroupShift) - 1 (FinishKvarn).
[[nodiscard]] constexpr bool KvarnEndsGroup(std::uint32_t end) {
  return end % hip::kKvarnGroupTokens == 0 && end > hip::kKvarnSinkTokens;
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_MODELS_QWEN4EXP_KVARN_PLANE_HPP_
