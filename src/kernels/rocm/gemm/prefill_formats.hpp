#pragma once

#include "src/core/quant/exl3/device.hpp"
#include "src/core/weights/kernel_registry.hpp"

namespace gufo::hip::detail {
namespace prefill_formats {
struct Recipe {
  bool low_bit;
};
inline constexpr Recipe kBlockRoute{false}, kLowBitRoute{true};
using Registry = core::weights::KernelRegistry<unsigned, const Recipe*>;
inline constexpr Registry::Entry kEntries[]{
    {{"half_prompt", core::GgmlType::kQ8_0, "blocks"},
     [](unsigned k) { return k % 32 == 0; },
     &kBlockRoute},
    {{"half_prompt", core::GgmlType::kQ4_K, "blocks"},
     [](unsigned k) { return k % 256 == 0; },
     &kLowBitRoute},
    {{"half_prompt", core::GgmlType::kQ5_K, "blocks"},
     [](unsigned k) { return k % 256 == 0; },
     &kLowBitRoute},
    {{"half_prompt", core::GgmlType::kQ6_K, "blocks"},
     [](unsigned k) { return k % 256 == 0; },
     &kLowBitRoute},
    {{"half_prompt", core::GgmlType::kQ3_K, "blocks"},
     [](unsigned k) { return k % 256 == 0; },
     &kLowBitRoute},
    {{"half_prompt", core::GgmlType::kIQ4_NL, "blocks"},
     [](unsigned k) { return k % 32 == 0; },
     &kLowBitRoute},
    {{"half_prompt", core::GgmlType::kIQ4_XS, "blocks"},
     [](unsigned k) { return k % 256 == 0; },
     &kLowBitRoute},
    {{"half_prompt", core::GgmlType::kIQ3_S, "blocks"},
     [](unsigned k) { return k % 256 == 0; },
     &kLowBitRoute},
    {{"tiled_swiglu", core::GgmlType::kQ8_0, "blocks"},
     [](unsigned k) { return k % 32 == 0; },
     &kBlockRoute},
};
inline constexpr Registry kRegistry(kEntries);
}  // namespace prefill_formats

[[nodiscard]] constexpr auto HalfPrefillRecipe(core::GgmlType type,
                                               unsigned k = 0) noexcept {
  return prefill_formats::kRegistry.Resolve("half_prompt", type, k);
}
[[nodiscard]] constexpr bool SupportsTiledSwiGluWeights(core::GgmlType type,
                                                        unsigned k) noexcept {
  return prefill_formats::kRegistry.Resolve("tiled_swiglu", type, k);
}
// Keep the two measured descriptor thresholds in one row-class rule.
enum DescriptorRows : unsigned {
  kLargeDescriptorRows = 1,
  kSmallDescriptorRows = 512
};
inline unsigned DescriptorPrefillBand(const quant::exl3::DeviceLinear* weight,
                                      std::size_t capacity) {
  if (!weight)
    return 0;
  const auto crossover = Exl3WmmaMinRows(*weight);
  if (capacity < crossover)
    return 0;
  return crossover == kExl3WmmaMinRowsLarge ? kLargeDescriptorRows
                                            : kSmallDescriptorRows;
}
inline unsigned DescriptorPrefillRows(std::size_t rows) {
  return (rows >= kExl3WmmaMinRowsLarge ? kLargeDescriptorRows : 0u) |
         (rows >= kExl3WmmaMinRows ? kSmallDescriptorRows : 0u);
}
}  // namespace gufo::hip::detail
