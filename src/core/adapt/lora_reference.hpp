#ifndef GUFO_CORE_ADAPT_LORA_REFERENCE_HPP_
#define GUFO_CORE_ADAPT_LORA_REFERENCE_HPP_

// FP32 CPU references for LoRA deltas: the merged weight W + s B A (what
// PEFT's merge_and_unload computes) and the runtime's unmerged delta
// s B (A x). Tests check the device kernels and model hooks against them.

#include <cstdint>
#include <span>
#include <vector>

#include "src/core/adapt/lora_adapter.hpp"
#include "src/core/adapt/schema.hpp"

namespace gufo::adapt {

/// W [out][in] (expert `expert`'s slice for a routed matrix) plus
/// `scale * target.scale * B A`, in double precision, rounded to float.
[[nodiscard]] std::vector<float> MergedWeight(const LoraTarget& target,
                                              float scale,
                                              std::span<const float> w,
                                              std::uint32_t expert = 0);

/// y[row][o] += scale * target.scale * sum_r B[o][r] sum_i A[r][i] x[row][i]
/// for `rows` rows of x ([rows][in]) and y ([rows][out]); FP32 sums in
/// double. `expert` selects the pair of a routed matrix.
void LoraDeltaRows(const LoraTarget& target, float scale,
                   std::span<const float> x, std::span<float> y,
                   std::uint32_t rows, std::uint32_t expert = 0);

/// y[o] = sum_i w[o][i] x[i] for a [out][in] matrix, in double.
[[nodiscard]] std::vector<float> MatVec(std::span<const float> w,
                                        std::span<const float> x,
                                        std::uint32_t out, std::uint32_t in);

/// The routed-expert reference of one token: x [in] through the `ids`
/// experts of `w_experts` ([experts][out][in]), weighted by `weights` per
/// `gate` (kWeightAfterDown: sum_k w_k W_k x; kWeightBeforeDown: sum_k
/// W_k (w_k x)), each expert's delta included when `target` is set.
[[nodiscard]] std::vector<float> RoutedExpertsReference(
    std::span<const float> w_experts, std::uint32_t out, std::uint32_t in,
    std::span<const std::uint32_t> ids, std::span<const float> weights,
    ExpertGate gate, std::span<const float> x,
    const LoraTarget* target = nullptr, float scale = 1.0f);

}  // namespace gufo::adapt

#endif  // GUFO_CORE_ADAPT_LORA_REFERENCE_HPP_
