#ifndef GUFO_MODELS_QWEN4EXP_DYNAMIC_ABLITERATION_HPP_
#define GUFO_MODELS_QWEN4EXP_DYNAMIC_ABLITERATION_HPP_

// Dynamic abliteration lives in src/core/adapt/dynamic_abliteration.hpp (the
// per-session additive layer); Flash-Next names it here.

#include "src/core/adapt/dynamic_abliteration.hpp"
#include "src/models/qwen/abliteration.hpp"

namespace gufo::models::qwen4exp {

using adapt::AbliterationResolver;
using adapt::DetectorPass;
using adapt::DynamicAbliteration;
using adapt::DynamicAbliterationCandidate;
using adapt::DynamicAbliterationReport;
using adapt::kDetectorColumns;

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_MODELS_QWEN4EXP_DYNAMIC_ABLITERATION_HPP_
