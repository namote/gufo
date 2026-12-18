#pragma once
#include <cstdint>

#include "src/kernels/rocm/gemm/half_fragments.hpp"
namespace gufo::hip::residual {
constexpr unsigned kBlockThreads = 256;
constexpr unsigned kRegisterChunks = 10;
constexpr bool HcFourLaneCombine(unsigned streams, unsigned hidden) {
  return streams == 4 && hidden && hidden % 128 == 0 &&
         hidden <= kRegisterChunks * kBlockThreads;
}
// At eight tokens the static LDS consists of the reduction, two work
// counters and four 32-channel gates per token. Each dynamic row has
// one 36-byte Q8_1 block (two half headers and 32 codes) per rank tile.
constexpr unsigned kFusedWaves = kBlockThreads / 32;
constexpr unsigned kFusedStreams = 4;
constexpr unsigned kPackedRankBytes = 2 * sizeof(std::uint16_t) + 32;
constexpr bool FusedHcMixer(unsigned streams, unsigned hidden, unsigned rank) {
  constexpr unsigned static_bytes =
      (32 + kFusedWaves * kFusedStreams * 32) * sizeof(float) +
      2 * sizeof(unsigned);
  constexpr unsigned rank_blocks =
      (64 * 1024 - static_bytes) / (kFusedWaves * kPackedRankBytes);
  return HcFourLaneCombine(streams, hidden) && hidden % kBlockThreads == 0 &&
         rank > 0 && rank % 32 == 0 && rank / 32 <= rank_blocks;
}
/// Three float4 input fragments per lane are reused across four HC streams.
inline constexpr unsigned kHalfExpertChunks = 12;
constexpr bool HcHalfExpertCombine(unsigned streams, unsigned hidden) {
  return streams == 4 && hidden > 0 && hidden % 128 == 0 &&
         hidden <= kHalfExpertChunks * kBlockThreads;
}

// Wide residual streams (wide.hpp). The fused read holds a short row in
// registers and stages a longer one in LDS, at most 32 KiB (8192 values)
// beside the reduction; Q8 rows take whole 32-value blocks and FP16
// fragments whole K16 operands (HalfFragmentWidth).
inline constexpr unsigned kWideReadStagedWidth = 32 * 1024 / sizeof(float);
constexpr bool WideReadShape(unsigned streams, unsigned width) {
  return streams > 0 && width > 0 && width <= kWideReadStagedWidth;
}
constexpr bool WideReadQ8(unsigned width) {
  return width % 32 == 0;
}
constexpr bool WideWriteShape(unsigned streams, unsigned width) {
  return streams > 0 && width > 0;
}
}  // namespace gufo::hip::residual
