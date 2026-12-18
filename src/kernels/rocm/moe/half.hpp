#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/core/weights/kernel_registry.hpp"
#include "src/kernels/rocm/gemm/weight_type.hpp"
#include "src/kernels/rocm/moe/group_types.hpp"
namespace gufo::hip::moe {
using gemm::WeightType;
// Each tile packs the expert in the low 16 bits and its bucket tile in the
// high 16. Negative gather/scatter indices represent padded rows.
struct HalfTiles {
  const int *tiles, *bounds, *gather, *scatter;
  unsigned count, height;
  const moe::Bucket* buckets{};
  const unsigned* bucket_count{};
};
hipError_t PrepareHalfTiles();
/// Epilogue of a one-product tile with F16 output: silu(gate) * result over
/// the gate projection's F32 rows (`swiglu_gate`, SwiGLU), or
/// ClampedSquaredRelu(result, squared_relu_clamp) when the clamp is
/// positive (ungated MLP); neither for a plain projection.
struct HalfActivation {
  const float* swiglu_gate{};
  float squared_relu_clamp{};
  constexpr HalfActivation(const float* gate = nullptr) : swiglu_gate(gate) {}
  static constexpr HalfActivation SquaredRelu(float clamp) {
    HalfActivation a;
    a.squared_relu_clamp = clamp;
    return a;
  }
  constexpr bool Active() const {
    return swiglu_gate || squared_relu_clamp != 0.F;
  }
};
using HalfTileKernel = bool (*)(const void* weights, const void* up,
                                const __half* input, HalfTiles tiles,
                                HalfActivation activation, float* output,
                                __half* output_half, unsigned channels,
                                unsigned columns, hipStream_t stream);

inline constexpr std::string_view kHalfTileGateUp = "gate_up";
inline constexpr std::string_view kHalfTileDown = "down";
struct HalfTileShape {
  unsigned channels, columns;
};
using HalfTileRegistry =
    core::weights::KernelRegistry<HalfTileShape, HalfTileKernel>;
const HalfTileRegistry& SharedHalfTileRegistry();
bool ProjectHalfTiles(core::GgmlType type, const void* weights, const void* up,
                      const __half* input, HalfTiles tiles,
                      HalfActivation activation, float* out, __half* half,
                      unsigned channels, unsigned k, hipStream_t stream);

/// Routed expert GEMMs. RoutedCompact sorts the (token, slot) assignments
/// by expert into `rows_token`/`rows_slot` (RoutedCompactRows(slots,
/// experts) entries, -1 for padding) with every bucket padded to 16 rows
/// (`pad_bounds`, experts + 1 entries) from the per-expert `counts`; at most
/// 1024 experts (std::invalid_argument).
std::size_t RoutedCompactRows(std::size_t slots, std::size_t n_experts);
void RoutedCompact(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* pad_bounds, std::int32_t* cursors,
                   std::int32_t* rows_token, std::int32_t* rows_slot,
                   std::uint32_t n_tokens, std::uint32_t k,
                   std::uint32_t n_experts, hipStream_t stream);

/// Routed expert GEMM on the F16 WMMA cores over F16 activation rows
/// `x` ([rows][k]): the weights are dequantized to F16 after the LDS read
/// and the whole K extent accumulates in F32. `tiles` (n_tiles entries)
/// packs each launched (expert, 48-row token tile) as expert | tile << 16,
/// so empty tiles cost nothing. Exactly one of `out` (F32) and `out_half`
/// (F16) receives the result; a non-null `swiglu_gate` (the gate
/// projection's F32 output over the same rows) turns it into
/// silu(gate) * result.
/// `tile_rows` is the token rows per tile the map was built with: 16 or 48,
/// or 128 for the prefill down projection (Q5_1/Q8_0, F16 output and no
/// `swiglu_gate`). Every tile height gives each row the same bits.
/// Q4_K and Q5_K need k % 256 == 0, Q5_1 and Q8_0 k % 64 == 0; other types
/// and tile widths return false. MXFP4 rows (core/quant/mxfp4.hpp) take
/// ProjectHalfTiles with k % 256 == 0 (8-byte aligned code runs); the
/// row-relative scales decode in F16 and the row scale multiplies the F32
/// sums (core/quant/mxfp4.hpp).
bool RoutedF16Gemm(const void* w, WeightType type, const __half* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                   const std::int32_t* rows_in, const std::int32_t* rows_out,
                   const float* swiglu_gate, float* out, __half* out_half,
                   std::size_t m, std::size_t k, hipStream_t stream);

/// Paired Q4_K/Q5_K gate/up GEMM with SwiGLU and F16 output. Uses the same
/// routing layout as RoutedF16Gemm, with 128 token rows per tile. The two
/// projections share one launch and never materialize the gate output;
/// every row equals the separate gate and up launches bit for bit.
bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream);

}  // namespace gufo::hip::moe
