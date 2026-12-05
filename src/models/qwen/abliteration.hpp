#ifndef GUFO_MODELS_QWEN_ABLITERATION_HPP_
#define GUFO_MODELS_QWEN_ABLITERATION_HPP_

// Runtime abliteration lives in src/core/adapt/abliteration.hpp (the
// per-session additive layer); the Qwen runtimes name it here.

#include "src/core/adapt/abliteration.hpp"

namespace gufo::models::qwen {

using adapt::AbliterationContinuationMatches;
using adapt::AbliterationContinuationRecord;
using adapt::AbliterationDeviceWords;
using adapt::AbliterationDirectionKind;
using adapt::AbliterationDirectionKindName;
using adapt::AbliterationForState;
using adapt::AbliterationInputIdentity;
using adapt::AbliterationOverrides;
using adapt::AbliterationParts;
using adapt::AbliterationPoint;
using adapt::AbliterationProfile;
using adapt::AbliterationReadout;
using adapt::AbliterationSettings;
using adapt::AbliterationSettingsFit;
using adapt::AbliterationTrigger;
using adapt::AbliterationWeightedWords;
using adapt::AbliterationWeightIndex;
using adapt::CombineAbliterationSettings;
using adapt::DynamicAbliterationSettings;
using adapt::kAbliterationAddBit;
using adapt::kAbliterationCountShift;
using adapt::kAbliterationMaxAddWeight;
using adapt::kAbliterationMaxDirections;
using adapt::kAbliterationMaxProfileBytes;
using adapt::kAbliterationMaxProfileName;
using adapt::kAbliterationMaxProfiles;
using adapt::kAbliterationMaxWeight;
using adapt::kAbliterationPreserveNormBit;
using adapt::kAbliterationRowMask;
using adapt::kAbliterationSchemaV1;
using adapt::kAbliterationSchemaV2;
using adapt::kAbliterationSpanTolerance;
using adapt::kAbliterationTriggerSchema;
using adapt::kAbliterationWeightedBit;
using adapt::kAbliterationWriterBeforeHc;
using adapt::kAbliterationWriterBeforeResidual;
using adapt::ListAbliterationProfiles;
using adapt::LoadAbliterationOption;
using adapt::OrthonormalizeDirections;
using adapt::OrthonormalRows;
using adapt::ParseAbliterationDirectionKind;
using adapt::RecordAbliterationContinuation;
using adapt::ResolveAbliterationSet;
using adapt::ResolveAbliterationSettings;
using adapt::SelectAbliterationProfile;
using adapt::ValidAbliterationProfileName;

}  // namespace gufo::models::qwen

#endif  // GUFO_MODELS_QWEN_ABLITERATION_HPP_
