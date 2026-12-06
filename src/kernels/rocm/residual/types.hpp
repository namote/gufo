#pragma once
#include <cstddef>
#include <cstdint>
namespace gufo::hip::residual {
/// A four-lane combine's residual update left out of res (HcCombine
/// defer_w): res[t][s][i] + block_out[t][i] * w[t * 4 + s].
struct DeferredResidual {
  const float* block_out{nullptr};
  const float* w{nullptr};
};

/// Operands of HcMixQ8Fused: the decode combine HcCombineQ8_1 would run
/// (res, block_out, inject, gamma, xn, xn_q8), the next mixer's Q8_0
/// projections with its SiluScaleQ8_1 rows (lo, lo_q8 of `lo_q8_cols`), and
/// HcMixEpilogue's outputs; a null `inject_w` writes no inject partials.
struct HcFusedMix {
  const void* down;  ///< Q8_0 [rank][streams * hidden]
  const void* up;    ///< Q8_0 [streams * hidden][rank]
  float* res;
  const float* block_out;
  const float* inject;
  std::uint32_t inject_parts;
  const float* gamma;
  float* xn;
  void* xn_q8;
  float* lo;
  void* lo_q8;
  std::uint32_t lo_q8_cols;
  const float* inject_w;
  float* mixed;
  void* mixed_q8;     ///< optional Q8_1 rows of mixed
  float* inject_out;  ///< HcInjectParts(hidden) partials per logit
  std::uint32_t hidden;
  std::uint32_t streams;
  std::uint32_t rank;
  float eps;
  float scale;  ///< the SiLU input scale, 1 / streams
  /// Optional: the first `next_bytes` (a multiple of 16) of the weights the
  /// next kernel reads, loaded into the cache by blocks left idle.
  const void* next{nullptr};
  std::size_t next_bytes{0};
  /// Optional: MoeEpilogue's operands. With `moe_out`, the launch first runs
  /// MoeEpilogueKernel (1 to 16 slots) into `moe_block_out`, which must be
  /// `block_out`, and the combine waits for it.
  const float* moe_out{nullptr};  ///< F32 slot rows [t][k][hidden]
  float* moe_block_out{nullptr};
  const float* moe_weights{nullptr};
  const float* moe_shared{nullptr};
  const float* moe_gate{nullptr};  ///< per token, at moe_gate_stride
  std::uint32_t moe_gate_stride{0};
  std::uint32_t moe_k{0};
};
/// Most routed slots HcMixQ8Fused's MoE epilogue sums (MoeEpilogueKernel's
/// unrolled route).
inline constexpr std::uint32_t kHcMixFusedMoeSlots = 16;
}  // namespace gufo::hip::residual
