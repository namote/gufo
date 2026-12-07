#pragma once
#include <cstdint>
namespace gufo::hip::residual {
// The attention-mix launch argument carries these state pointers by value.
inline constexpr unsigned kAttentionMixStateSlots = 8;
constexpr bool AttentionMixStateShape(unsigned states) {
  return states > 0 && states <= kAttentionMixStateSlots;
}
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

}  // namespace gufo::hip::residual
