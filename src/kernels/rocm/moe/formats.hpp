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
  kInject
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
                            kInject = FormatRole::kInject;

template<FormatRole Role>
constexpr bool AcceptFormat(FormatShape shape) {
  if (shape.role != Role)
    return false;
  if constexpr (Role == FormatRole::kSharedTiled)
    return shape.bank.cols % 32 == 0;
  if constexpr (Role == FormatRole::kGatedPair)
    return shape.used <= 32;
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
    {{"moe", Ggml::kF32, "combine_inject"}, AcceptFormat<kInject>, &kInject}};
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

struct ExpertPairShape {
  int hidden, intermediate;
};
struct ExpertPairRecipe {
  int integer_mode = -1;
  bool exact{};
};
inline constexpr ExpertPairRecipe kPacked8Experts{0}, kPacked4Experts{1},
    kExactExperts{.exact = true};
using ExpertPairRegistry =
    core::weights::KernelRegistry<ExpertPairShape, const ExpertPairRecipe*>;
template<ExpertAlignment Alignment>
constexpr bool ExpertPairFits(ExpertPairShape shape) {
  return Alignment.Supports(shape.hidden, shape.intermediate);
}
inline constexpr ExpertPairRegistry::Entry kExpertPairs[]{
    {{"expert_pair", Ggml::kQ8_0, "whole input blocks"},
     ExpertPairFits<kQ8Experts>,
     &kPacked8Experts},
    {{"expert_pair", core::weights::kNvfp4, "whole input blocks"},
     ExpertPairFits<kNvfp4Experts>,
     &kPacked4Experts},
    {{"expert_pair", core::weights::kMxfp8E4m3, "whole input blocks"},
     ExpertPairFits<kMxExperts>,
     &kExactExperts},
    {{"expert_pair", Ggml::kBF16, "fragment alignment"},
     ExpertPairFits<kBf16Experts>,
     &kExactExperts},
};
inline constexpr ExpertPairRegistry kExpertPairRegistry(kExpertPairs);
constexpr ExpertPairRecipe BindExpertPair(Ggml gate, Ggml down,
                                          ExpertPairShape shape) {
  if (gate == down)
    if (const auto* recipe =
            kExpertPairRegistry.Resolve("expert_pair", gate, shape))
      return *recipe;
  return {};
}

}  // namespace gufo::hip::moe
