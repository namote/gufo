#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/core/weights/kernel_registry.hpp"
#include "src/kernels/rocm/gemm/weight_type.hpp"
#include "src/kernels/rocm/moe/group_types.hpp"
namespace gufo::hip::moe {
using gemm::WeightType;
// Tiles pack expert | tile << 16. Negative gather/scatter indices pad rows.
// Full tiles may read input row zero before masking padded gathers.
struct HalfTiles {
  const int *tiles, *bounds, *gather, *scatter;
  unsigned count, height;
  const moe::Bucket* buckets{};
  const unsigned* bucket_count{};
};
hipError_t PrepareHalfTiles();
using HalfTileKernel = bool (*)(const void* weights, const void* up,
                                const __half* input, HalfTiles tiles,
                                const float* gate, float* output,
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
                      const __half* input, HalfTiles tiles, const float* gate,
                      float* out, __half* half, unsigned channels, unsigned k,
                      hipStream_t stream);

/// Compact assignments by expert in 16-row tiles, padding both maps with -1.
std::size_t RoutedCompactRows(std::size_t slots, std::size_t n_experts);
void RoutedCompact(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* pad_bounds, std::int32_t* cursors,
                   std::int32_t* rows_token, std::int32_t* rows_slot,
                   std::uint32_t n_tokens, std::uint32_t k,
                   std::uint32_t n_experts, hipStream_t stream);

/// F16 WMMA over gathered activation rows and dequantized weights, with F32
/// accumulation. The map encodes (expert | tile << 16) at the supplied height.
/// Exactly one output pointer is set. A SwiGLU gate scales F16 output rows.
bool RoutedF16Gemm(const void* w, WeightType type, const __half* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                   const std::int32_t* rows_in, const std::int32_t* rows_out,
                   const float* swiglu_gate, float* out, __half* out_half,
                   std::size_t m, std::size_t k, hipStream_t stream);

/// Paired Q4_K/Q5_K gate/up and SwiGLU over the same map at height 128.
bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream);

}  // namespace gufo::hip::moe
