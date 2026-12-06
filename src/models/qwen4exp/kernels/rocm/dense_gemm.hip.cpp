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
namespace gemm = ::gufo::hip::gemm;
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
  const unsigned m = 2 * (heads + kv_heads) * 256;
  if (!route::AttentionQkvEpilogueSupported(m, hidden, heads, kv_heads, 256,
                                            64))
    return false;
  const AttentionProjectionOutput out{q_gamma, k_gamma, query,    gate,
                                      keys,    values,  position, kv_blocks,
                                      theta,   eps,     rope,     yarn};
  gemm::LaunchQ8Half<256, 128, 8, 1>(
      weights, input, n_tokens, m, hidden, hidden,
      dense_gemm::AttentionEpilogue{{}, out, n_tokens, heads, kv_heads},
      stream);
  return hipGetLastError() == hipSuccess;
}

bool HcMixF16Gemm(const void* up, const __half* low_rank, const __half* xn,
                  const float* inject_w, float* mixed, __half* mixed_half,
                  void* mixed_q8, float* inject, std::uint32_t n_tokens,
                  std::uint32_t hidden, std::uint32_t rank,
                  hipStream_t stream) {
  if (n_tokens < 96 || !route::HcFusedProjectionSupported(4, hidden, rank) ||
      !up || !low_rank || !xn || (!mixed && !mixed_half && !mixed_q8) ||
      (inject_w && !inject))
    return false;
  gemm::LaunchQ8Half<256, 128, 8, 1, true>(
      up, low_rank, n_tokens, 4 * hidden, rank, rank,
      dense_gemm::MixEpilogue{
          {}, xn, mixed, mixed_half, mixed_q8, n_tokens, hidden},
      stream);
  if (inject_w != nullptr) {
    if (hipGetLastError() != hipSuccess)
      return false;
    HcMixInjectF16(xn, inject_w, inject, n_tokens, hidden, stream);
  }
  return hipGetLastError() == hipSuccess;
}

bool UnquantizedF16Gemm(const void* w, const __half* x, float* out,
                        std::size_t batch, std::size_t m, std::size_t k,
                        hipStream_t stream) {
  if (m == 0 || batch == 0 || k == 0)
    return false;
  gemm::LaunchTiled<false>(static_cast<const __half*>(w), x, out, batch, m, k,
                           k, k, m, stream);
  return hipGetLastError() == hipSuccess;
}

namespace {
template<WeightType Plain>
bool PlainPrefill(const void* w, const __half* x, float* out, std::size_t batch,
                  std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || batch == 0 || k == 0)
    return false;
  gemm::LaunchTiled<false>(static_cast<const DenseWeight<Plain>*>(w), x, out,
                           batch, m, k, k, k, m, stream);
  return hipGetLastError() == hipSuccess;
}
}  // namespace

PlainPrefillLaunch ResolvePlainPrefill(WeightType type) {
  switch (type) {
    case WeightType::kF16:
      return PlainPrefill<WeightType::kF16>;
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
  const auto gemm = ResolvePlainPrefill(type);
  return gemm && gemm(w, x, out, batch, m, k, stream);
}

bool DenseBf16Gemm(const void* w, const void* x, float* out, std::size_t batch,
                   std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || batch == 0 || k == 0)
    return false;
  gemm::LaunchTiled<true>(static_cast<const hip_bfloat16*>(w),
                          static_cast<const hip_bfloat16*>(x), out, batch, m, k,
                          k, k, m, stream);
  return hipGetLastError() == hipSuccess;
}

bool DenseF16Gemm(const void* w, const __half* x, float* out, std::size_t batch,
                  std::size_t m, std::size_t k, hipStream_t stream,
                  std::size_t input_stride) {
  if (!m || !k || !batch || k % 32)
    return false;
  if (!input_stride)
    input_stride = k;
  if (input_stride != k && (batch < 1024 || !route::SsmOutF16Supported(m, k) ||
                            input_stride < k || input_stride % 8))
    return false;
  gemm::LaunchQ8Half<128, 64, 4, 2>(w, x, batch, m, k, input_stride,
                                    gemm::FloatOutput{out, m}, stream);
  return hipGetLastError() == hipSuccess;
}

bool HcUpF16Gemm(const void* w, const __half* x, __half* gate,
                 std::size_t batch, std::size_t m, std::size_t k,
                 hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0 || m % 8 != 0)
    return false;
  gemm::LaunchQ8Half<128, 64, 4, 2>(w, x, batch, m, k, k,
                                    dense_gemm::HalfOutput{gate}, stream);
  return hipGetLastError() == hipSuccess;
}

bool DenseF16SsmGemm(const void* w, const __half* x, const float* conv_w,
                     const float* history, float* qkvz, float* convolved,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     std::uint32_t channels, std::uint32_t kernel,
                     hipStream_t stream, std::uint32_t checkpoint_tokens,
                     hipStream_t z_stream, hipEvent_t z_start) {
  if (!n_tokens || !route::SsmFusedConvSupported(m, k, channels) ||
      kernel != kSsmConvTaps)
    return false;
  const dense_gemm::ConvEpilogue epilogue{
      {}, conv_w, qkvz, convolved, n_tokens, m, channels, checkpoint_tokens};
  const auto project = [&](unsigned first, unsigned count, hipStream_t target) {
    gemm::LaunchQ8Half<128, 128, 4, 2>(w, x, n_tokens, m, k, k, epilogue,
                                       target, first, count);
  };
  project(0, z_stream ? channels : m, stream);
  if (hipGetLastError() != hipSuccess)
    return false;
  if (z_stream) {
    if (hipEventRecord(z_start, stream) != hipSuccess ||
        hipStreamWaitEvent(z_stream, z_start, 0) != hipSuccess)
      return false;
    project(channels, m - channels, z_stream);
    if (hipGetLastError() != hipSuccess)
      return false;
  }
  hipLaunchKernelGGL(
      SsmConvBoundaryKernel,
      dim3(Blocks(channels / 4), (n_tokens + kSsmProjectionTileTokens - 1) /
                                     kSsmProjectionTileTokens),
      dim3(kThreads), 0, stream, qkvz, conv_w, history, convolved, n_tokens,
      channels, m);
  return hipGetLastError() == hipSuccess;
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
