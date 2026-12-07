#ifndef GUFO_MODELS_QWEN4EXP_HC_MODE_HPP_
#define GUFO_MODELS_QWEN4EXP_HC_MODE_HPP_

#include <cstdint>
#include <optional>
#include <string_view>

#include "src/core/gguf_reader.hpp"
#include "src/core/text/model_option.hpp"

namespace gufo::models::qwen4exp {

/// How the hyper-connection mixers' down/up projections compute
/// (`--hc-mode`). The modes give different numbers: cached states of one
/// are never restored into another.
enum class HcMode : std::uint8_t {
  /// The stored F16 weights, unconverted (default).
  kFp16,
  /// Q8_0 copies of the F16 weights, rounded at load without calibration.
  kQ8,
  /// The calibrated Q8_0 sidecar beside the pack (`hc_q8/`, `hc_q8.json`);
  /// loading fails without a valid one.
  kQ8Calibrated,
};

inline constexpr HcMode kDefaultHcMode = HcMode::kFp16;

struct HcModeSpec {
  HcMode mode;
  std::string_view name;
  std::string_view requires_native;
  bool convert{};
  bool sidecar{};
};

inline constexpr HcModeSpec kHcModes[]{
    {HcMode::kFp16, "fp16", {}},
    {HcMode::kQ8, "q8",
     "--hc-mode q8 requires a native EXL3 pack (it converts the "
     "pack's F16 HC weights)",
     true},
    {HcMode::kQ8Calibrated, "q8-calibrated",
     "--hc-mode q8-calibrated requires a native EXL3 pack with its "
     "calibrated hc_q8/ sidecar",
     false, true}};

[[nodiscard]] constexpr const HcModeSpec& HcModeSpecFor(HcMode mode) noexcept {
  for (const auto& spec : kHcModes)
    if (spec.mode == mode)
      return spec;
  return kHcModes[0];
}

[[nodiscard]] constexpr std::string_view HcModeName(HcMode mode) noexcept {
  return HcModeSpecFor(mode).name;
}

[[nodiscard]] constexpr std::optional<HcMode> ParseHcMode(
    std::string_view value) noexcept {
  for (const auto& spec : kHcModes)
    if (spec.name == value)
      return spec.mode;
  return std::nullopt;
}

inline constexpr core::GgmlType kHcSidecarFormat = core::GgmlType::kQ8_0;

inline constexpr server::TextModelOption kHcModeOption{
    "--hc-mode",
    "Flash-Next HyperConnection mixer weights: fp16 (stored F16), q8 "
    "(Q8_0 rounded at load) or q8-calibrated (the pack's hc_q8/ sidecar, "
    "required) (default: fp16)",
    "--hc-mode must be fp16, q8 or q8-calibrated",
    [](std::string_view value) { return ParseHcMode(value).has_value(); }};

/// Why `mode` cannot load an artifact (empty: it can). Both Q8 modes act
/// only on a native EXL3 pack: q8 converts its F16 HC weights at load (no
/// GGUF reader takes a Q8_0 copy) and q8-calibrated reads the sidecar beside
/// it. On a GGUF either would load fp16 numerics under another mode's name,
/// which keys cache identity, so they are refused rather than recorded.
[[nodiscard]] constexpr std::string_view HcModeUnavailable(HcMode mode,
                                                           bool exl3) noexcept {
  return exl3 ? std::string_view{} : HcModeSpecFor(mode).requires_native;
}

/// Device placement of one mixer's down/up weights under a mode.
struct HcMixerPlan {
  bool valid{true};          ///< False: the sidecar presence contradicts mode.
  bool calibrated{false};    ///< Upload the sidecar's down/up Q8_0 pair.
  bool convert_down{false};  ///< Add a Q8_0 copy of the F16 down.
  bool convert_up{false};    ///< Replace the F16 up by its Q8_0 copy.
};

/// `calibrated` whether the mixer carries the sidecar pair; `can_copy_down` /
/// `can_copy_up` whether the upload registry supports a packed copy; `exl3` a
/// native EXL3 pack. Only q8-calibrated uploads the sidecar, and it must be
/// present there; only q8 on a native EXL3 pack converts (no GGUF reader takes
/// a Q8_0 copy); fp16 uploads the stored weights.
[[nodiscard]] constexpr HcMixerPlan PlanHcMixer(HcMode mode, bool calibrated,
                                                bool can_copy_down,
                                                bool can_copy_up,
                                                bool exl3) noexcept {
  const auto& spec = HcModeSpecFor(mode);
  if (calibrated != spec.sidecar)
    return {.valid = false};
  if (calibrated)
    return {.calibrated = true};
  if (!spec.convert || !exl3 || !can_copy_down)
    return {};
  return {.convert_down = true, .convert_up = can_copy_up};
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_MODELS_QWEN4EXP_HC_MODE_HPP_
