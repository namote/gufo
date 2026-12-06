#ifndef GUFO_MODELS_QWEN4EXP_KVARN_PLANE_HPP_
#define GUFO_MODELS_QWEN4EXP_KVARN_PLANE_HPP_

#include <algorithm>
#include <cstdint>
#include <string_view>

#include "src/kernels/rocm/attention/cell.hpp"

namespace gufo::models::qwen4exp {

using hip::attention::SupportedKvarnBits;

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

using hip::attention::kKvarnCellTokens;
using hip::attention::kKvarnPlaneTokens;
using hip::attention::kKvarnRingTokens;
using hip::attention::KvarnCellStart;
using hip::attention::KvarnPlaneRow;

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
