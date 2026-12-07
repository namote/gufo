#pragma once

#include "src/core/weights/kernel_registry.hpp"
#include "src/core/weights/reencode.hpp"

namespace gufo::core::weights {

using NgramRowDecoder = void (*)(const std::uint8_t*, float*, unsigned);
struct NgramRowLayout {
  unsigned block, bytes;
  NgramRowDecoder decode;
};

namespace detail {
inline constexpr NgramRowLayout kNgramIq4{
    32, sizeof(quant::block_iq4_nl),
    [](const std::uint8_t* source, float* dest, unsigned width) {
      quant::DequantizeIQ4_NL(source, dest, width);
    }};
inline constexpr NgramRowLayout kNgramQ8{
    32, sizeof(quant::block_q8_0),
    [](const std::uint8_t* source, float* dest, unsigned width) {
      quant::DequantizeQ8_0(source, dest, width);
    }};
inline constexpr NgramRowLayout kNgramBfloat{
    1, sizeof(std::uint16_t),
    [](const std::uint8_t* source, float* dest, unsigned width) {
      DecodeRowsF32(GgmlType::kBF16, source, sizeof(std::uint16_t) * width, 1,
                    width, dest);
    }};
using NgramRegistry = KernelRegistry<unsigned, const NgramRowLayout*>;
inline constexpr NgramRegistry::Entry kNgramEntries[]{
    {{"ngram", GgmlType::kIQ4_NL, "blocks"},
     [](unsigned w) { return w && w % kNgramIq4.block == 0; },
     &kNgramIq4},
    {{"ngram", GgmlType::kQ8_0, "blocks"},
     [](unsigned w) { return w && w % kNgramQ8.block == 0; },
     &kNgramQ8},
    {{"ngram", GgmlType::kBF16, "rows"},
     [](unsigned w) { return w != 0; },
     &kNgramBfloat}};
inline constexpr NgramRegistry kNgramRegistry(kNgramEntries);
}  // namespace detail

inline constexpr const NgramRowLayout* ResolveNgramRow(GgmlType format,
                                                       unsigned width) {
  return detail::kNgramRegistry.Resolve("ngram", format, width);
}

}  // namespace gufo::core::weights
