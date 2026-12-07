#ifndef GUFO_MODELS_QWEN4EXP_ABLITERATION_HPP_
#define GUFO_MODELS_QWEN4EXP_ABLITERATION_HPP_

// Flash-Next runtime abliteration: profiles placed before the HC writer.
// The profile set, table and plan live in src/core/adapt/abliteration_table
// (the per-session additive layer); Flash-Next names them here.

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

#include "src/core/adapt/abliteration.hpp"
#include "src/core/adapt/abliteration_table.hpp"
#include "src/models/qwen4exp/dynamic_abliteration.hpp"

namespace gufo::models::qwen4exp {

/// The shared Qwen runtime projection profile, bound to qwen4exp's
/// `writer-before-hc` placement. No model weights are edited.
struct AbliterationProfile : adapt::AbliterationProfile {
  static AbliterationProfile Load(const std::filesystem::path& path,
                                  std::uint32_t hidden, std::uint32_t layers,
                                  std::string_view model_identity);
  /// A runtime upload of the same file bytes, named `name`.
  static AbliterationProfile Parse(std::string_view bytes, std::string name,
                                   std::uint32_t hidden, std::uint32_t layers,
                                   std::string_view model_identity);
};

using adapt::AbliterationBlockPlan;
using adapt::AbliterationContinuationMatches;
using adapt::AbliterationContinuationRecord;
using adapt::AbliterationInputIdentity;
using adapt::AbliterationOverrides;
using adapt::AbliterationPlan;
using adapt::AbliterationProfileSet;
using adapt::AbliterationSettings;
using adapt::AbliterationTable;
using adapt::AbliterationTrigger;
using adapt::kAbliterationMaxBlocks;
using adapt::PlanAbliteration;
using adapt::PlanAbliterationTriggers;
using adapt::RecordAbliterationContinuation;
using adapt::ResolveAbliterationDefaults;
using adapt::ResolveAbliterationSettings;
using adapt::SelectAbliterationProfile;
using adapt::WithAbliterationProfile;
using adapt::WithoutAbliterationProfile;

/// Loads the profile files (adapt::ListAbliterationProfiles of
/// `--abliteration-profiles`), each bound to this model and placed before
/// the HC writer. Names must be unique.
inline AbliterationProfileSet LoadAbliterationProfiles(
    std::span<const std::string> files, std::uint32_t hidden,
    std::uint32_t layers, std::string_view model_identity) {
  return adapt::LoadAbliterationProfiles(files, hidden, layers, model_identity,
                                         adapt::kAbliterationWriterBeforeHc);
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_MODELS_QWEN4EXP_ABLITERATION_HPP_
