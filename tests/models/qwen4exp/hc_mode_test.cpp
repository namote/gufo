#include "src/models/qwen4exp/hc_mode.hpp"

#include <iostream>
#include <stdexcept>

#include "src/kernels/rocm/residual/mix_registry.hpp"

namespace q = gufo::models::qwen4exp;

namespace {
void Require(bool value, const char* message) {
  if (!value)
    throw std::runtime_error(message);
}

void ParsesCanonicalNames() {
  Require(q::kDefaultHcMode == q::HcMode::kFp16, "default is not fp16");
  for (const auto mode :
       {q::HcMode::kFp16, q::HcMode::kQ8, q::HcMode::kQ8Calibrated})
    Require(q::ParseHcMode(q::HcModeName(mode)) == mode, "name round trip");
  Require(q::HcModeName(q::HcMode::kFp16) == "fp16", "fp16 name");
  Require(q::HcModeName(q::HcMode::kQ8) == "q8", "q8 name");
  Require(q::HcModeName(q::HcMode::kQ8Calibrated) == "q8-calibrated",
          "q8-calibrated name");
  // One canonical spelling per mode: no aliases.
  for (const char* other : {"", "f16", "FP16", "q8_0", "Q8", "calibrated",
                            "q8_calibrated", "q8-calibrated "})
    Require(!q::ParseHcMode(other), "accepted a non-canonical mode");
}

void PlansMixerUploads() {
  // fp16 uploads the stored weights, never a Q8 copy.
  for (const bool exl3 : {false, true}) {
    const auto plan = q::PlanHcMixer(q::HcMode::kFp16, false, true, true, exl3);
    Require(plan.valid && !plan.calibrated && !plan.convert_down &&
                !plan.convert_up,
            "fp16 converted the mixer");
  }
  // q8 is the load-time conversion on native EXL3 packs only.
  auto plan = q::PlanHcMixer(q::HcMode::kQ8, false, true, true, true);
  Require(
      plan.valid && !plan.calibrated && plan.convert_down && plan.convert_up,
      "q8 did not convert an EXL3 mixer");
  plan = q::PlanHcMixer(q::HcMode::kQ8, false, true, true, false);
  Require(plan.valid && !plan.convert_down && !plan.convert_up,
          "q8 converted a GGUF mixer");
  plan = q::PlanHcMixer(q::HcMode::kQ8, false, false, true, true);
  Require(plan.valid && !plan.convert_down && !plan.convert_up,
          "q8 converted without an F16 down projection");
  // q8-calibrated uploads the sidecar pair and converts nothing.
  plan = q::PlanHcMixer(q::HcMode::kQ8Calibrated, true, true, true, true);
  Require(
      plan.valid && plan.calibrated && !plan.convert_down && !plan.convert_up,
      "q8-calibrated did not take the sidecar");
  // Sidecar presence must match the mode: no silent switch.
  Require(
      !q::PlanHcMixer(q::HcMode::kQ8Calibrated, false, true, true, true).valid,
      "q8-calibrated accepted a mixer without the sidecar");
  Require(!q::PlanHcMixer(q::HcMode::kFp16, true, true, true, true).valid,
          "fp16 accepted calibrated weights");
  Require(!q::PlanHcMixer(q::HcMode::kQ8, true, true, true, true).valid,
          "q8 accepted calibrated weights");
}

void BindsMixerFormatCombinations() {
  namespace hc = gufo::hip::residual;
  using T = gufo::core::GgmlType;
  using S = hc::MixStep;
  const int launchers = 1;
  const auto entries = hc::MixEntries(launchers);
  const hc::MixRegistry<int> registry(entries);
  const auto binds = [&](S step, hc::MixShape shape) {
    return hc::ResolveMix(registry, step, shape) == &launchers;
  };
  constexpr hc::MixMatrix packed_down{T::kQ8_0, 256, 8192, true};
  constexpr hc::MixMatrix packed_up{T::kQ8_0, 8192, 256, true};
  const hc::MixShape gguf{4, 2048, 256, packed_down, packed_up};
  Require(binds(S::kFused, gguf) && binds(S::kWide, gguf),
          "packed pair lost fused decode or wide mixer");
  const int replacement = 2;
  const hc::MixRegistry<int>::Override overrides[]{
      hc::MixRegistry<int>::OverrideKernel(
          {hc::kHcMix, {T::kQ8_0, T::kQ8_0}, "wide_mix"}, &replacement,
          "test package replaces its wide mixer")};
  const auto scoped = registry.ForPackage({}, overrides);
  Require(hc::ResolveMix(scoped, S::kWide, gguf) == &replacement &&
              hc::ResolveMix(scoped, S::kFused, gguf) == &launchers &&
              binds(S::kWide, gguf),
          "wide override leaked to a different rule or package");
  auto native = gguf;
  native.down.format = T::kF16;
  native.up.format = T::kF16;
  Require(binds(S::kHalfDown, native) && !binds(S::kPackedUp, native) &&
              !binds(S::kFused, native),
          "stored half mixer selected a packed route");
  native.up = packed_up;
  Require(!binds(S::kHalfDown, native) && binds(S::kBatchHalfDown, native) &&
              binds(S::kHalfGateUp, native) && binds(S::kPackedUp, native) &&
              !binds(S::kWide, native),
          "mixed resident pair selected the wrong route");
  native.down = packed_down;  // Native optional down copy.
  Require(binds(S::kTiledDown, native) && binds(S::kPackedDown, native),
          "packed down copy lost tiled or decode fusion");
  native.down.cols += 1;
  Require(!binds(S::kTiledDown, native) && !binds(S::kPackedDown, native) &&
              !binds(S::kFused, native) && !binds(S::kWide, native),
          "misaligned down selected a specialized launcher");
  native.down = {};
  Require(!binds(S::kTiledDown, native),
          "absent down copy selected a launcher");
}

void RefusesQ8ModesOnGguf() {
  // Only a native EXL3 pack takes the Q8 modes; on a GGUF they would load
  // fp16 numerics under another mode's (cache identity) name.
  for (const auto mode :
       {q::HcMode::kFp16, q::HcMode::kQ8, q::HcMode::kQ8Calibrated})
    Require(q::HcModeUnavailable(mode, true).empty(),
            "an EXL3 pack refused a mode");
  Require(q::HcModeUnavailable(q::HcMode::kFp16, false).empty(),
          "a GGUF refused fp16");
  Require(!q::HcModeUnavailable(q::HcMode::kQ8, false).empty(),
          "a GGUF accepted q8");
  Require(!q::HcModeUnavailable(q::HcMode::kQ8Calibrated, false).empty(),
          "a GGUF accepted q8-calibrated");
}
}  // namespace

int main() {
  try {
    ParsesCanonicalNames();
    PlansMixerUploads();
    BindsMixerFormatCombinations();
    RefusesQ8ModesOnGguf();
    std::cout << "Flash-Next HC mode parsing and mixer plans passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
