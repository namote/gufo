#pragma once
#include <cstddef>
#include <cstdint>
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
namespace gufo::hip {
[[nodiscard]] bool IsFusedSSMEpilogueQuantizeQ8_1Supported(
    std::uint32_t val_dim, std::size_t inner_size) noexcept;

/// SSM per-head post-RMSNorm + SiLU gate writing the tiled Q8_1 activation
/// directly (opt-c174-ssm-epilogue-quant). Use when `ssm_out` is Q8_0, so the
/// FP32 gated row has no other consumer. Non-null `signs`
/// (val_dim 128) rotates each gated head before quantization.
void LaunchBatchedFusedSSMPostNormGateQuantizeQ8_1(
    const float* raw_out, const float* ssm_norm, const float* gate,
    void* q8_1_out, std::size_t batch_size, std::size_t inner_size,
    std::uint32_t num_heads, std::uint32_t val_dim,
    hipStream_t stream = nullptr, const std::uint32_t* signs = nullptr);

namespace recurrent {
// kHalfFragments: FP16 rows in the fragment-major prefill GEMM layout
// (gemm/half_fragments.hpp) over the output row width.
enum class HeadOutput { kFloat, kHalf, kTiledQ8, kHalfFragments };
enum class GateActivation { kSigmoid, kSilu };
// kNormFirst: RMSNorm(o) * w * gate(z). kGateFirst: RMSNorm(o * gate(z)) * w.
enum class GateOrder { kNormFirst, kGateFirst };
/// Zero strides: gate rows `row_stride` apart, output rows likewise, one
/// norm weight row shared by every head. A `weight_stride` gives each head
/// its own weights, head h's at weight + h * weight_stride.
struct HeadGate {
  GateActivation activation{GateActivation::kSilu};
  float epsilon{1e-6F};
  std::size_t gate_stride{}, output_stride{};
  GateOrder order{GateOrder::kNormFirst};
  std::size_t weight_stride{};
};
void StoreGatedHeads(const float* raw, const float* weight, const float* gate,
                     void* output, std::size_t rows, std::size_t row_stride,
                     unsigned heads, unsigned width, HeadOutput format,
                     const std::uint32_t* signs, hipStream_t stream,
                     HeadGate math = {});
}  // namespace recurrent
}  // namespace gufo::hip
#endif
