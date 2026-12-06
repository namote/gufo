#pragma once

#include <array>

#include "src/core/quant/exl3/experts.hpp"
#include "src/models/qwen4exp/runtime/device_model.hpp"

namespace gufo::models::qwen4exp::rocm {
using quant::exl3::Exl3BucketChunkBytes;
using quant::exl3::Exl3BucketGemm;
using quant::exl3::Exl3BuildExpertBuckets;
using quant::exl3::Exl3ExpertBucket;
using quant::exl3::Exl3PrefillBucketInner;
using quant::exl3::Exl3PrefillCombine;
using quant::exl3::Exl3PrefillDown;
using quant::exl3::Exl3PrefillExperts;
using quant::exl3::Exl3PrefillExpertsRaw;
using quant::exl3::Exl3PrefillScratch;
using quant::exl3::Exl3PrefillTrace;
using quant::exl3::Exl3RestoreActivateScale;
using quant::exl3::Exl3RestoreRows;
using quant::exl3::Exl3RotateExpertBuckets;
using quant::exl3::Exl3RotateGateUpTokens;
using quant::exl3::Exl3RoutedCombine;
using quant::exl3::Exl3RoutedDown;
using quant::exl3::Exl3RoutedGate;
using quant::exl3::Exl3RoutedMlp;
using quant::exl3::Exl3RoutedTrace;
using quant::exl3::Exl3RouteTile;
using quant::exl3::Exl3RouteTileRows;
using quant::exl3::Exl3Scatter;
using quant::exl3::Exl3ScatterExpertBuckets;
using quant::exl3::Exl3Scratch;
using quant::exl3::kExl3FusedTileAssignments;
using quant::exl3::kExl3RoutedGridRows;

/// Bind compressed decode projection kernels to the resident format and the
/// lane's workspace. A second output reads another slice of the same parent.
using Exl3DecodeLaunch = void (*)(const DeviceTensor&, const float*, float*,
                                  unsigned, const Exl3Scratch&, hipStream_t,
                                  const std::uint16_t*, const DeviceTensor*,
                                  float*);
using Exl3DecodeKernels = std::array<Exl3DecodeLaunch, 2>;
Exl3DecodeKernels ResolveExl3Decode(const DeviceTensor& weight,
                                    const Exl3Scratch& scratch, bool fast);

/// Prefix plus unique complete 128-column segments for the dynamic IDs.
/// Original trellis N stride is retained, and only final logits are gathered.
void Exl3DraftHead(const DeviceTensor& head, const float* x, float* logits,
                   std::uint32_t prefix, const std::int32_t* ids,
                   std::uint32_t extras, const Exl3Scratch& scratch,
                   hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm
