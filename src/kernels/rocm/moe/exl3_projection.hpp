#pragma once

#include <array>

#include "src/core/quant/exl3/experts.hpp"
#include "src/core/weights/matrix.hpp"

namespace gufo::hip::moe {
using core::weights::DeviceTensor;
using quant::exl3::Exl3Scratch;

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

}  // namespace gufo::hip::moe
