// The dense F16/BF16 WMMA GEMM (DenseF16GEMMKernel) and its fused
// epilogues: stacked QKV with head norm and RoPE, HC up and mix, the SSM
// projection with its convolution, EXL3 plain prefill, plus the EXL3 dense
// prefill problem setup.
// HIP kernels follow the layouts and operator formulas in reference.cpp.

#include "src/models/qwen4exp/kernels/rocm/dense_gemm.hpp"

#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/dense_launch.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels_internal.hpp"
#include "src/models/qwen4exp/route_policy.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace {

struct Exl3DensePrefillArguments {
  Exl3DensePrefillProblem problems[3];
  unsigned count;
};
__global__ void PrepareExl3DensePrefillKernel(
    Exl3DensePrefillArguments args, gufo::hip::Exl3RotateProblem* rotations,
    gufo::hip::Exl3GemmProblem* gemms) {
  const auto i = threadIdx.x;
  if (i >= args.count)
    return;
  const auto p = args.problems[i];
  rotations[i] = {p.x, p.x_stride, nullptr, p.suh, p.rotated, p.rows, 0};
  gemms[i] = {p.trellis, p.svh, p.rotated, p.y, p.rows, p.trellis_rows};
}

}  // namespace

using dense_gemm::AttentionProjectionOutput;
using dense_gemm::DenseF16GEMMKernel;
using dense_gemm::kSsmProjectionTileTokens;
using dense_gemm::SsmConvBoundaryKernel;

bool AttentionF16Gemm(const void* weights, const __half* input,
                      const float* q_gamma, const float* k_gamma, float* query,
                      float* gate, __half* keys, __half* values,
                      std::uint32_t n_tokens, const std::uint32_t* position,
                      float theta, float eps, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope,
                      const YarnRope& yarn, const std::uint32_t* kv_blocks,
                      std::uint32_t heads, std::uint32_t kv_heads,
                      std::uint32_t hidden) {
  if (n_tokens == 0 || weights == nullptr || input == nullptr ||
      q_gamma == nullptr || k_gamma == nullptr || query == nullptr ||
      gate == nullptr || keys == nullptr || values == nullptr ||
      position == nullptr)
    return false;
  // The epilogue's tile roles (48 query/gate tiles, two key, two value) are
  // the 24-head geometry's; K is the hidden size.
  const std::uint32_t rows = 2 * (heads + kv_heads) * 256;
  if (route::AttentionQkvEpilogueKernel(rows, hidden, heads, kv_heads, 256,
                                        64) != route::QkvEpilogue::kHeads24)
    return false;
  const AttentionProjectionOutput output{q_gamma, k_gamma, query,    gate,
                                         keys,    values,  position, kv_blocks,
                                         theta,   eps,     rope,     yarn};
  // One 256-row tile per query, gate, key or value head (52). Four row
  // tiles per token tile in launch order share each activation tile's read
  // (8.8 to 7.9 ms at 4,096 tokens). One K block per LDS stage halves the
  // stage to 24 KB, so three blocks share a WGP instead of two (7.8 to
  // 7.3 ms); the K order is unchanged.
  if (yarn.enabled != 0) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 1, 8, 1, 4, false, false,
                                           true, false, false, false, true>),
                       dim3((n_tokens + 127) / 128, 52), dim3(kThreads), 0,
                       stream, weights, input, nullptr, n_tokens, rows, hidden,
                       nullptr, nullptr, nullptr, nullptr, nullptr, output);
    return true;
  }
  hipLaunchKernelGGL(
      (DenseF16GEMMKernel<256, 128, 1, 8, 1, 4, false, false, true>),
      dim3((n_tokens + 127) / 128, 52), dim3(kThreads), 0, stream, weights,
      input, nullptr, n_tokens, rows, hidden, nullptr, nullptr, nullptr,
      nullptr, nullptr, output);
  return true;
}

bool HcMixF16Gemm(const void* up, const __half* low_rank, const __half* xn,
                  const float* inject_w, float* mixed, __half* mixed_half,
                  void* mixed_q8, float* inject, std::uint32_t n_tokens,
                  std::uint32_t hidden, std::uint32_t rank,
                  hipStream_t stream) {
  // The eight-row-tile groups of the kHcMix epilogue (whole 256-row tiles,
  // K = rank in 32 blocks; route::HcFusedProjectionKernel).
  if (n_tokens < 96 ||
      route::HcFusedProjectionKernel(4, hidden, rank) !=
          route::HcProjection::kRowGroup8 ||
      up == nullptr || low_rank == nullptr || xn == nullptr ||
      (mixed == nullptr && mixed_half == nullptr && mixed_q8 == nullptr) ||
      (inject_w != nullptr && inject == nullptr)) {
    return false;
  }
  const dim3 grid((n_tokens + 127) / 128, 4 * hidden / 256);
  hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 1, 4, 2, 8, true>), grid,
                     dim3(kThreads), 0, stream, up, low_rank, mixed, n_tokens,
                     4 * hidden, rank, xn, mixed_half, mixed_q8);
  if (inject_w != nullptr) {
    HcMixInjectF16(xn, inject_w, inject, n_tokens, hidden, stream);
  }
  return true;
}

bool UnquantizedF16Gemm(const void* w, const __half* x, float* out,
                        std::size_t batch, std::size_t m, std::size_t k,
                        hipStream_t stream) {
  if (m == 0 || batch == 0 || k == 0 || k % 32 != 0)
    return false;
  // Wide batches reuse each staged fragment across twice the rows and
  // tokens (router 0.61 to 0.52 ms, GDN alpha/beta 0.14 to 0.09 ms at 4,096
  // tokens). Every output keeps its two K16 chains in K order.
  if (batch >= 1024) {
    hipLaunchKernelGGL(
        (DenseF16GEMMKernel<128, 128, 2, 2, 4, 1, false, false, false, true>),
        dim3((batch + 127) / 128, (m + 127) / 128), dim3(kThreads), 0, stream,
        w, x, out, batch, m, k);
    return true;
  }
  hipLaunchKernelGGL(
      (DenseF16GEMMKernel<64, 64, 2, 2, 4, 1, false, false, false, true>),
      dim3((batch + 63) / 64, (m + 63) / 64), dim3(kThreads), 0, stream, w, x,
      out, batch, m, k);
  return true;
}

namespace {
template<WeightType Plain, bool Wide = false>
bool PlainPrefill(const void* w, const __half* x, float* out, std::size_t batch,
                  std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || batch == 0 || k == 0 || k % 32 != 0)
    return false;
  if constexpr (Wide) {
    gufo::hip::LaunchPlainF16PrefillGemm(w, x, out, batch,
                                         static_cast<std::uint32_t>(m),
                                         static_cast<std::uint32_t>(k), stream);
  } else {
    // One K16 chain per half of a K32 block, including singleton tails.
    hipLaunchKernelGGL(
        (DenseF16GEMMKernel<128, 128, 2, 2, 4, 1, false, false, false, true,
                            false, false, false, Plain, true>),
        dim3((batch + 127) / 128, (m + 127) / 128), dim3(kThreads), 0, stream,
        w, x, out, batch, m, k);
  }
  return true;
}
}  // namespace

PlainPrefillLaunch ResolvePlainPrefill(WeightType type, std::size_t m,
                                       std::size_t k) {
  switch (type) {
    // Wide HC projections take the X3 core at 0.59 / 0.76 ms vs
    // 1.09 / 0.88 ms for the standard FP16 tile at 2,048 tokens.
    case WeightType::kF16:
      return (m >= 4096 || k >= 8192) ? PlainPrefill<WeightType::kF16, true>
                                      : PlainPrefill<WeightType::kF16>;
    case WeightType::kBF16:
      return PlainPrefill<WeightType::kBF16>;
    case WeightType::kF32:
      return PlainPrefill<WeightType::kF32>;
    default:
      return nullptr;
  }
}
bool PlainPrefillGemm(const void* w, WeightType type, const __half* x,
                      float* out, std::size_t batch, std::size_t m,
                      std::size_t k, hipStream_t stream) {
  const auto gemm = ResolvePlainPrefill(type, m, k);
  return gemm && gemm(w, x, out, batch, m, k, stream);
}

bool DenseBf16Gemm(const void* w, const void* x, float* out, std::size_t batch,
                   std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || batch == 0 || k == 0 || k % 32 != 0)
    return false;
  hipLaunchKernelGGL((DenseF16GEMMKernel<64, 128, 2, 2, 4, 1, false, false,
                                         false, false, true>),
                     dim3((batch + 127) / 128, (m + 63) / 64), dim3(kThreads),
                     0, stream, w, static_cast<const __half*>(x), out, batch, m,
                     k);
  return true;
}

bool DenseF16Gemm(const void* w, const __half* x, float* out, std::size_t batch,
                  std::size_t m, std::size_t k, hipStream_t stream,
                  std::size_t input_stride) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0) {
    return false;
  }
  if (input_stride != 0 && input_stride != k) {
    // The SSM output projection's padded F16 rows (route::SsmOutF16).
    if (batch < 1024 ||
        route::SsmOutF16Kernel(static_cast<std::uint32_t>(m),
                               static_cast<std::uint32_t>(k)) !=
            route::SsmOutF16::kRowGroup5 ||
        input_stride < k || input_stride % 8 != 0)
      return false;
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, 5, false, false,
                                           false, false, false, true>),
                       dim3((batch + 127) / 128, (m + 255) / 256),
                       dim3(kThreads), 0, stream, w, x, out, batch, m, k,
                       nullptr, nullptr, nullptr, nullptr, nullptr,
                       AttentionProjectionOutput{}, 0, input_stride);
    return true;
  }
  // The same tile plan as the W8A8 route: a 128-token macro tile for wide
  // batches, 64-row tiles for narrow projections, 64 tokens below 96.
  constexpr int kBM = 128;
  if (m <= 512 && batch >= 96) {
    constexpr int kBN = 128;
    constexpr int kNarrowBM = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kNarrowBM - 1) / kNarrowBM));
    hipLaunchKernelGGL((DenseF16GEMMKernel<kNarrowBM, kBN, 2, 2, 4>), grid,
                       dim3(kThreads), 0, stream, w, x, out, batch, m, k);
  } else if (batch >= 96) {
    // 64 x 64 wave tiles: half the LDS fragment bytes per matrix product
    // of the 32 x 64 tile (the F16 fragments are twice the int8 ones).
    constexpr int kWideBM = 256;
    constexpr int kBN = 128;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kWideBM - 1) / kWideBM));
    // The row-group and BK 2 routes are tuned to specific shapes; every other
    // shape takes the plain tile (route_policy.hpp).
    const auto tile = route::DenseF16WideTile(m, k, batch);
    if (tile == route::DenseF16Tile::kHcUpGrouped8) {
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 1, 4, 2, 8>), grid,
                         dim3(kThreads), 0, stream, w, x, out, batch, m, k);
    } else if (tile == route::DenseF16Tile::kOutProjGrouped5) {
      // The output projection's activation is 50 MB at 4,096 tokens. In
      // grid order the resident blocks each walk a different token tile of
      // it; walking five row tiles of a token tile first shares each
      // activation tile between them (5.7 to 3.4 ms). Only the launch order
      // changes.
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 2, 8, 1, 5>), grid,
                         dim3(kThreads), 0, stream, w, x, out, batch, m, k);
    } else if (tile == route::DenseF16Tile::kSsmQkvTile) {
      // Eight row groups reuse each weight fragment across all token tiles
      // and keep fewer weight fragments live. K accumulation is unchanged.
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 2, 8, 1>), grid,
                         dim3(kThreads), 0, stream, w, x, out, batch, m, k);
    } else if (tile == route::DenseF16Tile::kSharedDownGrouped2) {
      // Shared-expert down: pairs of row tiles per token tile (-11 %).
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 1, 4, 2, 2>), grid,
                         dim3(kThreads), 0, stream, w, x, out, batch, m, k);
    } else {
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 1, 4, 2>), grid,
                         dim3(kThreads), 0, stream, w, x, out, batch, m, k);
    }
  } else {
    constexpr int kBN = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL((DenseF16GEMMKernel<kBM, kBN, 4, 4, 2>), grid,
                       dim3(kThreads), 0, stream, w, x, out, batch, m, k);
  }
  return true;
}

bool HcUpF16Gemm(const void* w, const __half* x, __half* gate,
                 std::size_t batch, std::size_t m, std::size_t k,
                 hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0 || m % 8 != 0)
    return false;
  // DenseF16Gemm's tiles for this shape, with F16 stores.
  auto* out = reinterpret_cast<float*>(gate);
  constexpr auto kF16 = WeightType::kF16;
  if (batch >= 96) {
    const dim3 grid(static_cast<unsigned int>((batch + 127) / 128),
                    static_cast<unsigned int>((m + 255) / 256));
    if (route::DenseF16WideTile(m, k, batch) ==
        route::DenseF16Tile::kHcUpGrouped8)
      hipLaunchKernelGGL(
          (DenseF16GEMMKernel<256, 128, 1, 4, 2, 8, false, false, false, false,
                              false, false, false, kF16, false, true>),
          grid, dim3(kThreads), 0, stream, w, x, out, batch, m, k);
    else
      hipLaunchKernelGGL(
          (DenseF16GEMMKernel<256, 128, 1, 4, 2, 1, false, false, false, false,
                              false, false, false, kF16, false, true>),
          grid, dim3(kThreads), 0, stream, w, x, out, batch, m, k);
  } else {
    const dim3 grid(static_cast<unsigned int>((batch + 63) / 64),
                    static_cast<unsigned int>((m + 127) / 128));
    hipLaunchKernelGGL(
        (DenseF16GEMMKernel<128, 64, 4, 4, 2, 1, false, false, false, false,
                            false, false, false, kF16, false, true>),
        grid, dim3(kThreads), 0, stream, w, x, out, batch, m, k);
  }
  return true;
}

bool DenseF16SsmGemm(const void* w, const __half* x, const float* conv_w,
                     const float* history, float* qkvz, float* convolved,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     std::uint32_t channels, std::uint32_t kernel,
                     hipStream_t stream, std::uint32_t checkpoint_tokens,
                     hipStream_t z_stream, hipEvent_t z_start) {
  if (n_tokens == 0 ||
      route::SsmFusedConvKernel(m, k, channels) != route::SsmConv::kFlash ||
      kernel != kSsmConvTaps) {
    return false;
  }
  // Row-tile pairs per token tile in launch order (-0.9 %).
  const unsigned token_tiles = (n_tokens + 127) / 128;
  const unsigned qkv_tiles = z_stream != nullptr ? channels / 256 : m / 256;
  hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, 2, false, true>),
                     dim3(token_tiles, qkv_tiles), dim3(kThreads), 0, stream, w,
                     x, qkvz, n_tokens, m, k, nullptr, nullptr, nullptr, conv_w,
                     convolved, AttentionProjectionOutput{}, checkpoint_tokens);
  if (z_stream != nullptr) {
    // Start after the QKV tiles: both GEMMs are compute bound, the
    // recurrence that follows them is not. If the fork cannot be ordered,
    // the Z tiles stay on `stream`.
    if (hipEventRecord(z_start, stream) != hipSuccess ||
        hipStreamWaitEvent(z_stream, z_start, 0) != hipSuccess)
      z_stream = stream;
    hipLaunchKernelGGL(
        (DenseF16GEMMKernel<256, 128, 2, 8, 1, 2, false, true>),
        dim3(token_tiles, m / 256 - qkv_tiles), dim3(kThreads), 0, z_stream, w,
        x, qkvz, n_tokens, m, k, nullptr, nullptr, nullptr, conv_w, convolved,
        AttentionProjectionOutput{}, checkpoint_tokens, 0, qkv_tiles);
  }
  hipLaunchKernelGGL(
      SsmConvBoundaryKernel,
      dim3(Blocks(channels / 4), (n_tokens + kSsmProjectionTileTokens - 1) /
                                     kSsmProjectionTileTokens),
      dim3(kThreads), 0, stream, qkvz, conv_w, history, convolved, n_tokens,
      channels, m);
  return true;
}

void PrepareExl3DensePrefill(std::span<const Exl3DensePrefillProblem> problems,
                             gufo::hip::Exl3RotateProblem* rotations,
                             gufo::hip::Exl3GemmProblem* gemms,
                             hipStream_t stream) {
  if (problems.empty() || problems.size() > 3)
    throw std::invalid_argument("EXL3 dense prefill requires 1..3 projections");
  Exl3DensePrefillArguments args{};
  args.count = static_cast<unsigned>(problems.size());
  for (unsigned i = 0; i < args.count; ++i)
    args.problems[i] = problems[i];
  hipLaunchKernelGGL(PrepareExl3DensePrefillKernel, dim3(1), dim3(32), 0,
                     stream, args, rotations, gemms);
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kCodeObject{SsmConvBoundaryKernel};

}  // namespace gufo::models::qwen4exp::rocm
