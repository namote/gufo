#ifndef GUFO_MODELS_QWEN4EXP_PROFILES_HPP_
#define GUFO_MODELS_QWEN4EXP_PROFILES_HPP_

// The size profiles of the `qwen4exp` architecture and everything that is
// decided per profile, in one table. A fact belongs here when it depends on
// which profile is loaded and on nothing else; the loader matches a GGUF to a
// profile by `ProfileTraits::dims` (config.cpp) and every other reader takes
// its decision from `Traits(profile)` instead of testing the profile:
//
//   name               the profile's name in errors and logs
//   model_name         the model's display name: a native EXL3 pack's
//                      general.name (native_metadata.cpp) and the fallback
//                      for a GGUF without one (engine.cpp ModelName)
//   dims               which GGUF metadata is this profile (config.cpp)
//   precision          numeric choices of the device upload (device_model.cpp)
//   kernels_qualified  whether DeviceModel::Upload runs the profile at all
//   chat_family        the compiled prompt formatter (inference_backend.cpp)
//   mtp_costs          the MTP draft cost table (mtp_policy.hpp)
//
// Not here: shape routes (route_policy.hpp), which follow tensor dimensions,
// and upload re-encoding (route::UploadEncodingFor), which follows the tensor
// role and stored format. Neither depends on the profile.
//
// Adding a profile: add the enumerator before kCount, list it in kProfiles and
// give it a `case` in Traits. Each step is enforced at compile time: kProfiles
// must hold kCount entries; the static_assert at the end evaluates Traits for
// every entry, and a profile without a case reaches a call that is not a
// constant expression; ProfileTraits and PrecisionPolicy have no default
// constructor, so an entry that leaves a field out does not compile; a
// dimension left out of the designated list is zero, which the static_assert
// rejects.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string_view>

#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen4exp/mtp_costs.hpp"

namespace gufo::models::qwen4exp {

/// The `qwen4exp` size profiles the loader recognizes. Every profile shares the
/// layer pattern, attention, indexer, DeltaNet head and PLE geometry that
/// config.cpp checks; they differ in `ProfileDims`.
enum class Profile : std::uint8_t {
  /// Qwen3.8-Flash-Next: 48 trunk layers, hidden 2560.
  kFlashNext,
  /// Qwen4-35B-A3B: 40 trunk layers, hidden 2048.
  kQwen4_35bA3b,
  /// The number of profiles; not a profile.
  kCount,
};

inline constexpr std::array<Profile, 2> kProfiles = {Profile::kFlashNext,
                                                     Profile::kQwen4_35bA3b};
static_assert(kProfiles.size() == static_cast<std::size_t>(Profile::kCount),
              "kProfiles must list every qwen4exp profile");

namespace detail {
/// Reached only for a value without traits; not constexpr, so constant
/// evaluation of Traits for such a value fails to compile.
[[noreturn]] inline void ProfileWithoutTraits() noexcept {
  std::abort();
}
}  // namespace detail

/// The dimensions that differ between size profiles. Every one is positive;
/// the PLE head dimension only counts when the artifact carries a PLE layer.
struct ProfileDims {
  std::uint32_t layers;
  std::uint32_t hidden;
  std::uint32_t hc_low_rank;
  std::uint32_t heads;
  std::uint32_t ssm_v_heads;
  std::uint32_t experts;
  std::uint32_t experts_used;
  std::uint32_t expert_ff;
  std::uint32_t shared_expert_ff;
  std::uint32_t ple_head_dim;

  [[nodiscard]] constexpr bool Complete() const noexcept {
    return layers != 0 && hidden != 0 && hc_low_rank != 0 && heads != 0 &&
           ssm_v_heads != 0 && experts != 0 && experts_used != 0 &&
           expert_ff != 0 && shared_expert_ff != 0 && ple_head_dim != 0;
  }
};

/// Numeric choices the device upload makes. They are independent of the
/// shape routes and of each other.
struct PrecisionPolicy {
  constexpr PrecisionPolicy(bool router_f32_value,
                            bool bf16_matrices_as_f16_value) noexcept
      : router_f32(router_f32_value),
        bf16_matrices_as_f16(bf16_matrices_as_f16_value) {}

  /// The router matrix (and the shared-expert gate stacked with it) stays F32
  /// on the device. Narrowing it to F16 flips near-tied top-k expert choices.
  bool router_f32;
  /// BF16 weight matrices are converted to F16 in place after upload, so the
  /// wide GEMM rounds activations to F16 (11 mantissa bits) rather than BF16
  /// (8). Matrices only: BF16 vectors are read as F32 and are never touched.
  bool bf16_matrices_as_f16;
};

/// Everything decided per profile. Constructed only with every field.
struct ProfileTraits {
  constexpr ProfileTraits(std::string_view name_value,
                          std::string_view model_name_value,
                          ProfileDims dims_value,
                          PrecisionPolicy precision_value,
                          bool kernels_qualified_value,
                          tokenization::ChatTemplateFamily chat_family_value,
                          const MtpCostTable& mtp_costs_value,
                          bool mtp_costs_measured_value) noexcept
      : name(name_value),
        model_name(model_name_value),
        dims(dims_value),
        precision(precision_value),
        kernels_qualified(kernels_qualified_value),
        chat_family(chat_family_value),
        mtp_costs(&mtp_costs_value),
        mtp_costs_measured(mtp_costs_measured_value) {}

  /// Shown in errors and logs.
  std::string_view name;
  /// The model's display name (general.name of a native pack, the fallback
  /// of a GGUF without one).
  std::string_view model_name;
  ProfileDims dims;
  PrecisionPolicy precision;
  /// The HIP kernels and runtime are validated for the profile. The metadata
  /// loader accepts every profile; DeviceModel::Upload refuses one for which
  /// this is false, so dimensions the kernels do not handle never reach them.
  bool kernels_qualified;
  /// The prompt formatter. The loader checks that the GGUF chat template
  /// selects the same family.
  tokenization::ChatTemplateFamily chat_family;
  /// Cycle costs that price MTP draft widths (never correctness).
  const MtpCostTable* mtp_costs;
  /// `mtp_costs` was measured on this profile.
  bool mtp_costs_measured;
};

[[nodiscard]] constexpr ProfileTraits Traits(Profile profile) noexcept {
  switch (profile) {
    case Profile::kFlashNext:
      return ProfileTraits(
          "flash-next", "Qwen3.8 Flash Next",
          ProfileDims{.layers = 48,
                      .hidden = 2560,
                      .hc_low_rank = 320,
                      .heads = 24,
                      .ssm_v_heads = 48,
                      .experts = 512,
                      .experts_used = 10,
                      .expert_ff = 640,
                      .shared_expert_ff = 640,
                      .ple_head_dim = 160},
          // The deployed numerics (F16 router, no BF16 conversion); changing
          // them changes production output.
          PrecisionPolicy(/*router_f32=*/false,
                          /*bf16_matrices_as_f16=*/false),
          /*kernels_qualified=*/true, tokenization::ChatTemplateFamily::kQwen38,
          kFlashNextMtpCosts, /*mtp_costs_measured=*/true);
    case Profile::kQwen4_35bA3b:
      return ProfileTraits(
          "qwen4-35b-a3b", "Qwen4 35B A3B",
          ProfileDims{.layers = 40,
                      .hidden = 2048,
                      .hc_low_rank = 256,
                      .heads = 16,
                      .ssm_v_heads = 32,
                      .experts = 256,
                      .experts_used = 8,
                      .expert_ff = 512,
                      .shared_expert_ff = 512,
                      .ple_head_dim = 128},
          // Qwen4 stores attention, DeltaNet and shared experts in BF16; the
          // F16 activations were needed to match llama.cpp (docs/GFX1151-
          // KNOWHOW.md, Qwen4 accuracy bring-up). The router runs F16 as
          // upstream's does: once the inject rows were F32 it measured as
          // accurate as the F32 router (KNOWHOW, the gap-to-upstream entry).
          PrecisionPolicy(/*router_f32=*/false, /*bf16_matrices_as_f16=*/true),
          // Routes follow route_policy.hpp's shape rules and instance
          // tables, which cover its dimensions.
          /*kernels_qualified=*/true, tokenization::ChatTemplateFamily::kQwen4,
          // Unmeasured: Qwen4 prices drafts with the Flash-Next table until
          // its own cost audit exists. Only the draft width can be mistuned.
          kFlashNextMtpCosts, /*mtp_costs_measured=*/false);
    case Profile::kCount:
      break;
  }
  detail::ProfileWithoutTraits();
}

[[nodiscard]] constexpr std::string_view ProfileName(Profile profile) noexcept {
  return Traits(profile).name;
}

/// The profile whose dimensions equal `d`. The PLE head dimension only counts
/// when the artifact carries a PLE layer (`has_ple`).
[[nodiscard]] constexpr std::optional<Profile> MatchProfile(
    const ProfileDims& d, bool has_ple) noexcept {
  for (const Profile profile : kProfiles) {
    const ProfileDims p = Traits(profile).dims;
    if (d.layers == p.layers && d.hidden == p.hidden &&
        d.hc_low_rank == p.hc_low_rank && d.heads == p.heads &&
        d.ssm_v_heads == p.ssm_v_heads && d.experts == p.experts &&
        d.experts_used == p.experts_used && d.expert_ff == p.expert_ff &&
        d.shared_expert_ff == p.shared_expert_ff &&
        (!has_ple || d.ple_head_dim == p.ple_head_dim))
      return profile;
  }
  return std::nullopt;
}

namespace detail {
[[nodiscard]] constexpr bool ProfileTableComplete() noexcept {
  for (std::size_t i = 0; i < kProfiles.size(); ++i) {
    const ProfileTraits t = Traits(kProfiles[i]);
    if (static_cast<std::size_t>(kProfiles[i]) != i || t.name.empty() ||
        t.model_name.empty() || !t.dims.Complete() || t.mtp_costs == nullptr)
      return false;
  }
  return true;
}
}  // namespace detail

static_assert(detail::ProfileTableComplete(),
              "every qwen4exp profile needs names, all dimensions and an MTP "
              "cost table; kProfiles lists them in enumerator order");

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_MODELS_QWEN4EXP_PROFILES_HPP_
