#include <stdexcept>

#include "src/kernels/rocm/elementwise/transform.hpp"
#include "src/kernels/rocm/residual/fused_q8.hpp"
#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/route_policy.hpp"
namespace gufo::models::qwen4exp::rocm {
using namespace hip::residual;
using hip::attention::Blocks;
std::uint32_t HcInjectParts(std::uint32_t hidden) {
  return Blocks(hidden);
}

std::uint32_t HcInjectPartsVec4(std::uint32_t hidden) {
  return Blocks((hidden + 3) / 4);
}

namespace {
/// A combine that writes the next layer's inject partials over the ones it
/// reads (inject_out == inject) is race-free only when both use the same
/// stride: block t would otherwise write into token t - 1's read region.
void CheckInPlaceInject(const float* inject, std::uint32_t inject_parts,
                        const float* inject_out, const float* inject_w,
                        std::uint32_t hidden) {
  if (inject_w != nullptr && inject_out == inject &&
      inject_parts != HcInjectPartsVec4(hidden))
    throw std::invalid_argument(
        "in-place HC inject needs the vec4 partial stride");
}
}  // namespace

bool HcMixEpilogue(const float* xn, const float* gate, const float* inject_w,
                   float* mixed, float* inject, std::uint32_t n_tokens,
                   std::uint32_t hidden, std::uint32_t streams,
                   hipStream_t stream, void* mixed_q8,
                   const Exl3InputSlabs& slabs) {
  // HcMixEpilogueKernel<0> holds at most eight streams per token.
  if (streams == 0 || streams > 8)
    throw std::invalid_argument("HcMixEpilogue takes 1 to 8 streams");
  if (hidden % 32 != 0) {
    mixed_q8 = nullptr;
  }
  const bool rotate = slabs.count != 0 && streams == 4 && hidden % 256 == 0 &&
                      slabs.k == hidden && n_tokens <= slabs.pass_rows;
  const Exl3InputSlabs launch_slabs = rotate ? slabs : Exl3InputSlabs{};
  if (streams == 4) {
    hipLaunchKernelGGL(HcMixEpilogueKernel<4>, dim3(n_tokens, Blocks(hidden)),
                       dim3(kThreads), 0, stream, xn, gate, inject_w, mixed,
                       inject, hidden, streams, mixed_q8, launch_slabs);
    return rotate;
  }
  hipLaunchKernelGGL(HcMixEpilogueKernel<0>, dim3(n_tokens, Blocks(hidden)),
                     dim3(kThreads), 0, stream, xn, gate, inject_w, mixed,
                     inject, hidden, streams, mixed_q8, launch_slabs);
  return false;
}

bool HcMixEpilogueVec4(const float* xn, const float* gate,
                       const float* inject_w, float* mixed, float* inject,
                       std::uint32_t n_tokens, std::uint32_t hidden,
                       std::uint32_t streams, hipStream_t stream,
                       __half* mixed_half, const __half* gate_half) {
  if (gate_half == nullptr && (streams != 4 || hidden % 4 != 0)) {
    HcMixEpilogue(xn, gate, inject_w, mixed, inject, n_tokens, hidden, streams,
                  stream);
    return false;
  }
  const dim3 grid(n_tokens, HcInjectPartsVec4(hidden));
  if (gate_half != nullptr)
    hipLaunchKernelGGL((HcMixEpilogueVec4Kernel<float, false, __half>), grid,
                       dim3(kThreads), 0, stream, xn, gate_half, inject_w,
                       mixed, inject, hidden, nullptr, nullptr, mixed_half);
  else
    hipLaunchKernelGGL(HcMixEpilogueVec4Kernel<float>, grid, dim3(kThreads), 0,
                       stream, xn, gate, inject_w, mixed, inject, hidden,
                       nullptr, nullptr, mixed_half);
  return mixed_half != nullptr;
}

void HcMixEpilogueVec4FromRes(const float* res, const float* gamma,
                              const float* xn_scale, const float* gate,
                              const float* inject_w, float* mixed,
                              float* inject, std::uint32_t n_tokens,
                              std::uint32_t hidden, hipStream_t stream,
                              __half* mixed_half, const __half* gate_half,
                              DeferredResidual prior) {
  const dim3 grid(n_tokens, HcInjectPartsVec4(hidden));
  if (gate_half != nullptr)
    hipLaunchKernelGGL((HcMixEpilogueVec4Kernel<float, true, __half>), grid,
                       dim3(kThreads), 0, stream, res, gate_half, inject_w,
                       mixed, inject, hidden, gamma, xn_scale, mixed_half,
                       prior);
  else
    hipLaunchKernelGGL((HcMixEpilogueVec4Kernel<float, true>), grid,
                       dim3(kThreads), 0, stream, res, gate, inject_w, mixed,
                       inject, hidden, gamma, xn_scale, mixed_half, prior);
}

void HcNormFromRes(const float* res, const float* gamma, const float* xn_scale,
                   float* xn, std::uint32_t n_tokens, std::uint32_t hidden,
                   hipStream_t stream, DeferredResidual prior) {
  // Four residual streams of width hidden give hidden float4 vectors per token.
  hip::elementwise::Transform(
      std::size_t{n_tokens} * hidden, stream, [=] __device__(size_t i) {
        const size_t token = i / hidden, column = (i % hidden) * 4;
        const auto scale = token * 4 + column / hidden;
        float4 value = reinterpret_cast<const float4*>(res)[i];
        if (prior.block_out) {
          const auto* update =
              prior.block_out + token * hidden + column % hidden;
          value = CombineAdd(value, *reinterpret_cast<const float4*>(update),
                             prior.w[scale]);
        }
        reinterpret_cast<float4*>(xn)[i] =
            HcNorm4(value, xn_scale[scale],
                    *reinterpret_cast<const float4*>(gamma + column));
      });
}

void HcMixInjectF16(const __half* xn, const float* inject_w, float* inject,
                    std::uint32_t n_tokens, std::uint32_t hidden,
                    hipStream_t stream) {
  HcMixEpilogueVec4Kernel<__half, false, float, false>
      <<<dim3(n_tokens, HcInjectPartsVec4(hidden)), kThreads, 0, stream>>>(
          xn, nullptr, inject_w, nullptr, inject, hidden);
}

void HcMixEpilogueVec4F16(const __half* xn, const float* gate,
                          const float* inject_w, float* mixed,
                          __half* mixed_half, void* mixed_q8, float* inject,
                          std::uint32_t n_tokens, std::uint32_t hidden,
                          hipStream_t stream) {
  if (mixed_q8 && hidden % 32)
    throw std::invalid_argument("HC mixed Q8 output needs whole blocks");
  HcMixEpilogueVec4Kernel<__half>
      <<<dim3(n_tokens, HcInjectPartsVec4(hidden)), kThreads, 0, stream>>>(
          xn, gate, inject_w, mixed, inject, hidden, nullptr, nullptr,
          mixed_half, {}, mixed_q8);
}

bool HcCombine(float* res, const float* block_out, const float* inject,
               std::uint32_t inject_parts, const float* gamma, float* xn,
               std::uint32_t n_tokens, std::uint32_t hidden,
               std::uint32_t streams, float eps, hipStream_t stream,
               bool decode, bool any_width, __half* xn_half, float* xn_scale,
               const Exl3PrefillMoeRows* moe, void* xn_q8t, float* defer_w,
               DeferredResidual prior) {
  // One block per token wants a batch: a decode step keeps the
  // one-block-per-stream kernel's parallelism.
  if (!decode && (n_tokens >= 16 || any_width) &&
      HcFourLaneCombine(streams, hidden)) {
    xn_half = gamma != nullptr ? xn_half : nullptr;
    xn_q8t = gamma != nullptr ? xn_q8t : nullptr;
    const bool side = xn_half != nullptr || xn_q8t != nullptr;
    xn_scale = side ? xn_scale : nullptr;
    // Deferral needs the recomputing consumers: a deferred norm (xn_scale).
    if (defer_w != nullptr && (xn_scale == nullptr || moe != nullptr))
      throw std::invalid_argument(
          "HC combine: a deferred update needs a deferred norm and no MoE");
    if (moe != nullptr) {
      hipLaunchKernelGGL(
          (HcCombineVec4Kernel<float, false, false, Exl3PrefillMoeRows>),
          dim3(n_tokens), dim3(kThreads), 0, stream, res, *moe, inject,
          inject_parts, gamma, xn, xn_q8t, hidden, eps, nullptr, nullptr,
          nullptr, xn_half, xn_scale, prior);
    } else if (defer_w != nullptr) {
      hipLaunchKernelGGL((HcCombineVec4Kernel<float, true>), dim3(n_tokens),
                         dim3(kThreads), 0, stream, res, block_out, inject,
                         inject_parts, gamma, xn, xn_q8t, hidden, eps, defer_w,
                         nullptr, nullptr, xn_half, xn_scale, prior);
    } else {
      hipLaunchKernelGGL(HcCombineVec4Kernel<float>, dim3(n_tokens),
                         dim3(kThreads), 0, stream, res, block_out, inject,
                         inject_parts, gamma, xn, xn_q8t, hidden, eps, nullptr,
                         nullptr, nullptr, xn_half, xn_scale, prior);
    }
    return side;
  }
  if (moe != nullptr || defer_w != nullptr || prior.block_out != nullptr)
    throw std::invalid_argument(
        "HC combine: fused MoE and deferred updates need the four-lane "
        "prefill kernel");
  hipLaunchKernelGGL(HcCombineKernel<float>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                     nullptr);
  return false;
}

bool HcCombineQ8_1(float* res, const float* block_out, const float* inject,
                   std::uint32_t inject_parts, const float* gamma, float* xn,
                   void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                   std::uint32_t streams, float eps, hipStream_t stream) {
  if (gamma == nullptr || hidden % 32 != 0) {
    return false;
  }
  hipLaunchKernelGGL(HcCombineKernel<float>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, nullptr, hidden, streams, eps,
                     xn_q8);
  return true;
}

std::size_t HcMixQ8FusedStateBytes(unsigned hidden, unsigned rank) {
  return sizeof(HcFusedState) +
         sizeof(float) * kFusedMaxTokens *
             (size_t(rank) + size_t(kFusedStreams) * (hidden / 32));
}

bool HcMixQ8Fused(void* state, const HcFusedMix& mix, std::uint32_t n_tokens,
                  hipStream_t stream) {
  if (state == nullptr || n_tokens == 0 || n_tokens > kFusedMaxTokens ||
      mix.gamma == nullptr || mix.xn_q8 == nullptr || mix.lo_q8 == nullptr ||
      mix.lo_q8_cols < mix.rank || mix.lo_q8_cols % 32 != 0 ||
      (mix.inject_w != nullptr && mix.inject_out == nullptr) ||
      (mix.next_bytes % 16 != 0) ||
      (mix.moe_out != nullptr &&
       (mix.moe_k == 0 || mix.moe_k > kFusedMoeSlots ||
        mix.moe_block_out != mix.block_out))) {
    return false;
  }
  if (!FusedHcMixer(mix.streams, mix.hidden, mix.rank))
    return false;
  LaunchHcMixQ8Fused(mix, static_cast<HcFusedState*>(state), n_tokens, stream);
  return true;
}

bool HcCombineMoeF16(float* res, const __half* expert_out, const float* weights,
                     const float* shared_out, const float* gate,
                     std::uint32_t gate_stride, std::uint32_t used,
                     const float* inject, std::uint32_t inject_parts,
                     const float* gamma, __half* xn, void* xn_q8,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, float eps, hipStream_t stream,
                     const float* prior_out, const float* prior_w,
                     float* inject_out, const float* inject_w,
                     float* xn_float) {
  CheckInPlaceInject(inject, inject_parts, inject_out, inject_w, hidden);
  static_assert(kThreads == 256);
  if (!route::HcHalfExpertCombine(streams, hidden) ||
      (gamma != nullptr && xn_float == nullptr && xn_q8 == nullptr) ||
      (inject_w != nullptr &&
       (gamma == nullptr || prior_out == nullptr || xn_float != nullptr))) {
    return false;
  }
  const HalfExpertRows expert{expert_out, weights,     shared_out,
                              gate,       gate_stride, used};
  const auto launch = [&](auto combine, auto* norm, void* tiled) {
    hipLaunchKernelGGL(combine, dim3(n_tokens), dim3(kThreads), 0, stream, res,
                       expert, inject, inject_parts, gamma, norm, tiled, hidden,
                       eps, nullptr, inject_w, inject_out, nullptr, nullptr,
                       (DeferredResidual{prior_out, prior_w}));
  };
  if (xn_float)
    launch(HcCombineVec4Kernel<float, false, false, HalfExpertRows>, xn_float,
           nullptr);
  else
    launch(inject_w ? HcCombineVec4Kernel<__half, false, true, HalfExpertRows>
                    : HcCombineVec4Kernel<__half, false, false, HalfExpertRows>,
           xn, xn_q8);
  return true;
}

void HcApplyDeferred(float* res, const float* block_out, const float* w,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     hipStream_t stream) {
  hipLaunchKernelGGL(HcApplyDeferredKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, res, block_out, w, hidden);
}

bool HcCombineF16(float* res, const float* block_out, const float* inject,
                  std::uint32_t inject_parts, const float* gamma, __half* xn,
                  void* xn_q8, std::uint32_t n_tokens, std::uint32_t hidden,
                  std::uint32_t streams, float eps, hipStream_t stream,
                  float* defer_w, float* inject_out, const float* inject_w) {
  CheckInPlaceInject(inject, inject_parts, inject_out, inject_w, hidden);
  // F16 prefill keeps the same reduction even for a one-token tail.
  if (HcFourLaneCombine(streams, hidden)) {
    if (inject_w != nullptr && defer_w != nullptr && gamma != nullptr) {
      // The inject partials may replace the logits this combine reads;
      // every thread reads them before its first barrier.
      hipLaunchKernelGGL((HcCombineVec4Kernel<__half, true, true>),
                         dim3(n_tokens), dim3(kThreads), 0, stream, res,
                         block_out, inject, inject_parts, gamma, xn, xn_q8,
                         hidden, eps, defer_w, inject_w, inject_out);
      return true;
    }
    const auto combine = defer_w != nullptr ? HcCombineVec4Kernel<__half, true>
                                            : HcCombineVec4Kernel<__half>;
    hipLaunchKernelGGL(combine, dim3(n_tokens), dim3(kThreads), 0, stream, res,
                       block_out, inject, inject_parts, gamma, xn, xn_q8,
                       hidden, eps, defer_w, nullptr, nullptr, nullptr, nullptr,
                       DeferredResidual{});
    return defer_w != nullptr;
  }
  hipLaunchKernelGGL(HcCombineKernel<__half>, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, res, block_out, inject,
                     inject_parts, gamma, xn, xn_q8, hidden, streams, eps,
                     nullptr);
  return false;
}

void HcStreamMean(const float* res, float* out, std::uint32_t rows,
                  std::uint32_t hidden, std::uint32_t streams,
                  std::size_t out_stride, hipStream_t stream) {
  if (rows == 0)
    return;
  const std::size_t total = std::size_t{rows} * hidden;
  hipLaunchKernelGGL(
      HcStreamMeanKernel, dim3(static_cast<unsigned>((total + 255) / 256)),
      dim3(256), 0, stream, res, out, rows, hidden, streams, out_stride);
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kCodeObject{HcCombineKernel<float>};

}  // namespace gufo::models::qwen4exp::rocm
