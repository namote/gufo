#pragma once
#include <cstdint>

namespace gufo::hip {
// DeltaNet state matrix storage. Updates and reductions stay FP32; compact
// storage rounds once per pass when the state is stored. Values are
// serialized in compact snapshots: append, never renumber.
enum class RecurrentStateStorage : std::uint8_t {
  kFp32,
  kBf16,
  // FP16 saturated to +-65504 on store (exllamav3 0244652).
  kFp16,
};

}  // namespace gufo::hip
