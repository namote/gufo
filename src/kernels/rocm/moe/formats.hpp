#pragma once

#include <optional>

#include "src/core/weights/encoding.hpp"
#include "src/core/weights/kernel_registry.hpp"
#include "src/core/weights/matrix.hpp"
#include "src/kernels/rocm/moe/shape.hpp"

namespace gufo::hip::moe {

using BankFormat = std::optional<core::GgmlType>;
struct BankLayout {
  BankFormat format;  // Resident descriptor when empty.
  unsigned rows, cols, experts;
  bool present;
};

inline BankLayout DescribeBank(const core::weights::DeviceTensor& w) {
  return {w.row_format(), w.rows, w.cols, w.experts, !w.empty()};
}

enum class FormatRole {
  kHalfRouter,
  kShared,
  kSharedHalf,
  kSharedTiled,
  kRouted,
  kTiledPair,
  kGatedPair,
  kDescriptor,
  kInject,
  kUngatedTiles  ///< Ungated up/down over expert tiles (RoutedMxfp4Tiles).
};

struct FormatShape {
  FormatRole role;
  BankLayout bank;
  unsigned used;
};

using FormatRegistry =
    core::weights::KernelRegistry<FormatShape, const FormatRole*, BankFormat>;

inline constexpr FormatRole kHalfRouter = FormatRole::kHalfRouter,
                            kShared = FormatRole::kShared,
                            kSharedHalf = FormatRole::kSharedHalf,
                            kSharedTiled = FormatRole::kSharedTiled,
                            kRouted = FormatRole::kRouted,
                            kTiledPair = FormatRole::kTiledPair,
                            kGatedPair = FormatRole::kGatedPair,
                            kDescriptor = FormatRole::kDescriptor,
                            kInject = FormatRole::kInject,
                            kUngatedTiles = FormatRole::kUngatedTiles;

template<FormatRole Role>
constexpr bool AcceptFormat(FormatShape shape) {
  if (shape.role != Role)
    return false;
  if constexpr (Role == FormatRole::kSharedTiled)
    return shape.bank.cols % 32 == 0;
  if constexpr (Role == FormatRole::kGatedPair)
    return shape.used <= 32;
  if constexpr (Role == FormatRole::kUngatedTiles)
    return Mxfp4RowShape(shape.bank.cols);
  return true;
}

using Ggml = core::GgmlType;
inline constexpr FormatRegistry::Entry kMoeFormatEntries[]{
    {{"moe", Ggml::kF16, "half_router"},
     AcceptFormat<kHalfRouter>,
     &kHalfRouter},
    {{"moe", Ggml::kQ8_0, "shared"}, AcceptFormat<kShared>, &kShared},
    {{"moe", Ggml::kQ8_0, "shared_half"},
     AcceptFormat<kSharedHalf>,
     &kSharedHalf},
    {{"moe", Ggml::kQ8_0, "shared_tiled"},
     AcceptFormat<kSharedTiled>,
     &kSharedTiled},
    {{"moe", Ggml::kQ8_0, "routed_final"}, AcceptFormat<kRouted>, &kRouted},
    {{"moe", Ggml::kQ4_K, "tiled_pair"}, AcceptFormat<kTiledPair>, &kTiledPair},
    {{"moe", Ggml::kQ4_K, "gated_pair"}, AcceptFormat<kGatedPair>, &kGatedPair},
    {{"moe", Ggml::kQ5_K, "gated_pair"}, AcceptFormat<kGatedPair>, &kGatedPair},
    {{"moe", Ggml::kQ8_0, "gated_pair"}, AcceptFormat<kGatedPair>, &kGatedPair},
    {{"moe", {}, "descriptor"}, AcceptFormat<kDescriptor>, &kDescriptor},
    {{"moe", Ggml::kF32, "combine_inject"}, AcceptFormat<kInject>, &kInject},
    {{"moe", Ggml::kMXFP4, "ungated_tiles"},
     AcceptFormat<kUngatedTiles>,
     &kUngatedTiles}};
inline constexpr FormatRegistry kMoeFormats(kMoeFormatEntries);

constexpr bool Supports(FormatRole role, BankLayout bank, unsigned used = 0,
                        const FormatRegistry& registry = kMoeFormats) {
  return bank.present &&
         registry.Resolve("moe", bank.format, {role, bank, used});
}

constexpr bool PairedBank(BankLayout a, BankLayout b) {
  return a.format == b.format && a.rows == b.rows && a.cols == b.cols &&
         a.experts == b.experts;
}

}  // namespace gufo::hip::moe
