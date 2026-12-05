#ifndef GUFO_CORE_ADAPT_OUTPUT_BASIS_HPP_
#define GUFO_CORE_ADAPT_OUTPUT_BASIS_HPP_

// LoRA B folded into a route's output basis (plan/shared/survey/host.md
// section 3.2.4, the output side of "rotated inputs folded into A"). An EXL3
// projection's kernel leaves raw dots t and restores y = svh * H(t) per
// 128-element block (H the orthonormal natural-order Sylvester Hadamard,
// symmetric, so H H = I). A hook that can only reach t adds the delta d as
// H(d / svh): B' = H diag(1 / svh) B, so svh * H(t + B' (A x)) = y + B A x.
// No per-pass cost; the fold runs once at upload.

#include <cstdint>
#include <span>
#include <string>

namespace gufo::adapt {

/// Folds the EXL3 output restore into B ([max(experts, 1)][out][rank],
/// in place): column r of expert e's B becomes H(B[e][:][r] / svh_e).
/// `svh` holds max(experts, 1) x `out` FP16 bit patterns (expert e's at
/// e * out). Refuses (false, *error set) an `out` that is not a multiple of
/// 128, a size mismatch, a zero or non-finite svh, or a folded value outside
/// the F16 range the device stores B in.
[[nodiscard]] bool FoldExl3OutputBasis(std::span<float> b, std::uint32_t rank,
                                       std::uint32_t out, std::uint32_t experts,
                                       std::span<const std::uint16_t> svh,
                                       std::string* error = nullptr);

}  // namespace gufo::adapt

#endif  // GUFO_CORE_ADAPT_OUTPUT_BASIS_HPP_
