// Small-batch GEMMs over GGUF weights (SmallGemm, SmallGemmStable) and
// the HC down projection's stable deep-step F16 route.
// HIP kernels follow the layouts and operator formulas in reference.cpp.

#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels_internal.hpp"
#include "src/models/qwen4exp/route_policy.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace {

/// One wave per weight row (SmallGemmRow), kSmallGemmRows rows per block.
constexpr unsigned kSmallGemmRows = 4;
template<WeightType type, unsigned tokens, bool grouped = false,
         bool kWhole = false, bool stable = false, bool kHcDown = false,
         bool kTailVector = false, unsigned kDeepSteps = 0>
__global__ void SmallGemmKernel(const void* w, const float* x, float* out,
                                std::uint32_t m, std::uint32_t k) {
  if constexpr (grouped) {
    x += std::size_t{blockIdx.y} * tokens * k;
    out += std::size_t{blockIdx.y} * tokens * m;
  }
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= m) {
    return;
  }
  SmallGemmRow<type, tokens, kWhole, stable, kHcDown, kTailVector, kDeepSteps>(
      w, x, out, m, k, row, lane);
}

}  // namespace

template<WeightType type, unsigned tokens, bool stable = false,
         bool kHcDown = false, bool grouped = false>
void LaunchSmallGemm(const void* w, const float* x, float* out, std::uint32_t m,
                     std::uint32_t k, hipStream_t stream, unsigned groups = 1) {
  const dim3 grid((m + kSmallGemmRows - 1) / kSmallGemmRows, groups);
  if constexpr (type != WeightType::kQ8_0) {
    // Rows of whole four-step passes (K 2560: router and GDN alpha/beta in
    // F16, indexer in BF16) take the unchecked vector loads, four steps at a
    // time at any width: the same products in the same order.
    const bool aligned = (reinterpret_cast<std::uintptr_t>(w) |
                          reinterpret_cast<std::uintptr_t>(x)) %
                             16 ==
                         0;
    if constexpr (stable && type == WeightType::kF16 && !kHcDown) {
      if (aligned && route::SmallGemmTailVector(k)) {
        hipLaunchKernelGGL((SmallGemmKernel<type, tokens, grouped, false,
                                            stable, false, true>),
                           grid, dim3(kSmallGemmRows * 32), 0, stream, w, x,
                           out, m, k);
        return;
      }
    }
    if (aligned && k % (32 * 4 * 4) == 0) {
      hipLaunchKernelGGL(
          (SmallGemmKernel<type, tokens, grouped, true, stable, kHcDown>), grid,
          dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
      return;
    }
  }
  hipLaunchKernelGGL(
      (SmallGemmKernel<type, tokens, grouped, false, stable, kHcDown>), grid,
      dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
}

template<WeightType type, bool stable = false, bool kHcDown = false>
void SmallGemmForType(const void* w, const float* x, float* out,
                      std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                      hipStream_t stream) {
  if (tokens > 8) {
    const auto groups = tokens / 8;
    if constexpr (stable) {
      // Each group owns eight complete rows, preserving vector alignment.
      // Stable scalar/vector loads share the same four-step FMA chain.
      LaunchSmallGemm<type, 8, stable, kHcDown, true>(w, x, out, m, k, stream,
                                                      groups);
    } else {
      hipLaunchKernelGGL(
          (SmallGemmKernel<type, 8, true, false, stable, kHcDown>),
          dim3((m + kSmallGemmRows - 1) / kSmallGemmRows, groups),
          dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
    }
    const auto consumed = groups * 8;
    x += std::size_t{consumed} * k;
    out += std::size_t{consumed} * m;
    tokens -= consumed;
    if (tokens == 0)
      return;
  }
  switch (tokens) {
    case 1:
      return LaunchSmallGemm<type, 1, stable, kHcDown>(w, x, out, m, k, stream);
    case 2:
      return LaunchSmallGemm<type, 2, stable, kHcDown>(w, x, out, m, k, stream);
    case 3:
      return LaunchSmallGemm<type, 3, stable, kHcDown>(w, x, out, m, k, stream);
    case 4:
      return LaunchSmallGemm<type, 4, stable, kHcDown>(w, x, out, m, k, stream);
    case 5:
      return LaunchSmallGemm<type, 5, stable, kHcDown>(w, x, out, m, k, stream);
    case 6:
      return LaunchSmallGemm<type, 6, stable, kHcDown>(w, x, out, m, k, stream);
    case 7:
      return LaunchSmallGemm<type, 7, stable, kHcDown>(w, x, out, m, k, stream);
    case 8:
      return LaunchSmallGemm<type, 8, stable, kHcDown>(w, x, out, m, k, stream);
    default:
      throw std::logic_error("small projection requires 1-8 token rows");
  }
}

/// HC down's stable whole-pass kernel with `steps` four-element steps of a
/// lane in flight per pass instead of four: 80 blocks stream 10240-wide rows
/// and were latency-bound. Every lane still visits its steps in increasing
/// order with the same pinned FMA chain, so each output keeps its bits.
template<unsigned tokens, unsigned steps>
void LaunchHcDownDeep(const void* w, const float* x, float* out,
                      hipStream_t stream) {
  constexpr std::uint32_t m = 320;
  constexpr std::uint32_t k = 10240;
  static_assert(k % (32 * 4 * steps) == 0);
  static_assert(route::HcDownTiles(m, k), "route::kHcDownDecodeShapes");
  hipLaunchKernelGGL((SmallGemmKernel<WeightType::kF16, tokens, false, true,
                                      true, false, false, steps>),
                     dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                     dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
}

void HcDownSiluF16(const void* w, const float* x, float* out,
                   std::uint32_t n_tokens, hipStream_t stream, std::uint32_t m,
                   std::uint32_t k) {
  // The fused SiLU compiled differently for some rows despite nominally
  // identical source expressions. Keep the established F32 store boundary.
  // Steps in flight are bounded by the live x registers (4 * tokens each);
  // seven or eight rows already fill the registers at four steps (five
  // spilled), so they keep the generic launch.
  const bool aligned = (reinterpret_cast<std::uintptr_t>(w) |
                        reinterpret_cast<std::uintptr_t>(x)) %
                           16 ==
                       0;
  // The deep-step launches are sized for 320 x 10240 (their step counts need
  // K % (128 * steps) == 0); other shapes take the generic launch.
  if (!aligned || n_tokens == 0 || n_tokens > 6 || !route::HcDownTiles(m, k)) {
    SmallGemmStable(w, WeightType::kF16, x, out, n_tokens, m, k, stream);
  } else {
    switch (n_tokens) {
      case 1:
        LaunchHcDownDeep<1, 10>(w, x, out, stream);
        break;
      case 2:
        LaunchHcDownDeep<2, 10>(w, x, out, stream);
        break;
      case 3:
        LaunchHcDownDeep<3, 8>(w, x, out, stream);
        break;
      case 4:
        LaunchHcDownDeep<4, 8>(w, x, out, stream);
        break;
      case 5:
        LaunchHcDownDeep<5, 5>(w, x, out, stream);
        break;
      default:
        LaunchHcDownDeep<6, 5>(w, x, out, stream);
        break;
    }
  }
  SiluScale(out, 0.25F, std::size_t{n_tokens} * m, stream);
}

void SmallGemm(const void* w, WeightType type, const float* x, float* out,
               std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream) {
  switch (type) {
    case WeightType::kF32:
      return SmallGemmForType<WeightType::kF32>(w, x, out, n_tokens, m, k,
                                                stream);
    case WeightType::kBF16:
      return SmallGemmForType<WeightType::kBF16>(w, x, out, n_tokens, m, k,
                                                 stream);
    case WeightType::kF16:
      return SmallGemmForType<WeightType::kF16>(w, x, out, n_tokens, m, k,
                                                stream);
    default:
      throw std::logic_error("unsupported small projection format");
  }
}

void SmallGemmStable(const void* w, WeightType type, const float* x, float* out,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     hipStream_t stream) {
  switch (type) {
    case WeightType::kF32:
      return SmallGemmForType<WeightType::kF32, true>(w, x, out, n_tokens, m, k,
                                                      stream);
    case WeightType::kBF16:
      return SmallGemmForType<WeightType::kBF16, true>(w, x, out, n_tokens, m,
                                                       k, stream);
    case WeightType::kF16:
      return SmallGemmForType<WeightType::kF16, true>(w, x, out, n_tokens, m, k,
                                                      stream);
    default:
      throw std::logic_error("unsupported small projection format");
  }
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kCodeObject{
    SmallGemmKernel<WeightType::kF16, 1, false, true>};

}  // namespace gufo::models::qwen4exp::rocm
