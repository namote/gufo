#ifndef GUFO_MODELS_QWEN4EXP_ROPE_SCALING_HPP_
#define GUFO_MODELS_QWEN4EXP_ROPE_SCALING_HPP_

#include <cstdint>
#include <optional>
#include <string>

#include "src/kernels/rocm/attention/rope.hpp"

namespace gufo::models::qwen4exp {

/// Static YaRN context extension as in Hugging Face `rope_type: yarn`:
/// truncated correction range, linear ramp between the beta bounds, and
/// attention factor 0.1 ln(factor) + 1 applied to cos and sin. `factor == 1`
/// is off and leaves every rope site on its original instruction sequence.
struct RopeScaling {
  float factor{1.0F};
  std::uint32_t original_context{0};  ///< Pretraining context (262144).
  float beta_fast{32.0F};
  float beta_slow{1.0F};

  [[nodiscard]] bool Enabled() const noexcept { return factor != 1.0F; }
  friend bool operator==(const RopeScaling&, const RopeScaling&) = default;
};

/// Rope angles use float positions, which are exact below 2^24.
inline constexpr std::uint32_t kMaxRopePositions = 1U << 24;

using hip::attention::YarnPairMultiplier;
using hip::attention::YarnRope;

/// Rejects non-finite or sub-unit factors, an original context outside
/// (0, native], betas that are not beta_fast > beta_slow > 0, and scaled
/// contexts past kMaxRopePositions. `factor == 1` is always valid (off).
[[nodiscard]] bool ValidateRopeScaling(const RopeScaling& scaling,
                                       std::uint32_t native_context,
                                       std::string* error);

/// Native context when off; floor(original x factor), never below native.
[[nodiscard]] std::uint32_t ScaledContextLength(
    const RopeScaling& scaling, std::uint32_t native_context) noexcept;

/// Derives a static YaRN scaling from a requested serving context (factor =
/// requested / native, Qwen's own advice). Returns nullopt when `native ==
/// 0` or `requested <= native` (YaRN stays off). Otherwise nudges the float
/// factor up with `std::nextafter` when needed so `ScaledContextLength` of
/// the result does not round below `requested`; only needed for a
/// non-power-of-two native context. Bounded by `ScaledContextLength`'s own
/// kMaxRopePositions clamp, so it always terminates.
[[nodiscard]] std::optional<RopeScaling> RopeScalingForContext(
    std::uint32_t requested, std::uint32_t native) noexcept;

/// Applies the `--enable-yarn` opt-in to a requested context. Above `native`
/// the flag is required, and `*scaling` receives `RopeScalingForContext`;
/// at or below `native` the flag has no effect and is rejected. Returns
/// false and sets `*error` on either violation. An unknown `native` (0)
/// leaves YaRN off, so the model's own context check rejects the request,
/// and rejects the flag.
[[nodiscard]] bool ResolveRopeScaling(std::uint32_t requested,
                                      std::uint32_t native, bool enable_yarn,
                                      std::optional<RopeScaling>* scaling,
                                      std::string* error);

/// Correction range and scale for a rotary dimension and base.
[[nodiscard]] YarnRope MakeYarnRope(const RopeScaling& scaling,
                                    std::uint32_t rotary_dim,
                                    float theta) noexcept;

/// Disk-cache position policy: "absolute-v1" when off (unchanged identity).
[[nodiscard]] std::string RopePositionPolicy(const RopeScaling& scaling);

/// Collapses a disabled scaling (`factor == 1`) to the same default fields
/// regardless of whatever `original_context`/beta values happen to be set on
/// it (they are unused while off), so two off configurations always compare
/// equal wherever the raw struct is used as an identity key. An enabled
/// scaling passes through unchanged.
[[nodiscard]] inline RopeScaling NormalizedRopeScaling(
    const RopeScaling& scaling) noexcept {
  return scaling.Enabled() ? scaling : RopeScaling{};
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_MODELS_QWEN4EXP_ROPE_SCALING_HPP_
