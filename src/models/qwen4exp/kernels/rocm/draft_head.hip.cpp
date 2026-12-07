// Load-time 4-bit copy of the MTP draft head prefix (DeviceModel::
// SetDraftVocab, upstream #1209 on an EXL3 head, #1459 on a Q8_0 head) and
// its two-bit sketch for greedy drafts (upstream #1459). Built without
// fast math or contraction (CMakeLists.txt): the quantizer rounds as ggml's
// single-precision reference, like its CPU test (encode_q4k.hpp).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

#include "src/core/quant/exl3/reference.hpp"
#include "src/core/weights/kernel_registry.hpp"
#include "src/kernels/rocm/elementwise/transpose.hpp"
#include "src/kernels/rocm/ggml/encode_q4k.hpp"
#include "src/kernels/rocm/ggml/requantize.hpp"
#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/draft_prefix.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace q4k = hip::ggml::q4k;
namespace {

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Q4_K draft head: ") + what + ": " +
                             hipGetErrorString(status));
}

struct EncodeQ4 {
  __device__ void operator()(const float* values, std::size_t stride,
                             q4k::Block* output) const {
    q4k::QuantizeSuperblock(values, stride, output);
  }
};
}  // namespace

void QuantizeQ8_0ToQ4K(const void* q8, void* q4k, std::size_t rows,
                       std::uint32_t cols, hipStream_t stream) {
  if (cols % 256 != 0)
    throw std::invalid_argument("Q4_K draft head: unsupported shape");
  const std::size_t count = rows * (cols / 256);
  if (count == 0)
    return;
  hip::ggml::Requantize<<<(count + 63) / 64, 64, 0, stream>>>(
      hip::ggml::Q8Blocks{q8}, static_cast<q4k::Block*>(q4k), count,
      EncodeQ4{});
  Check(hipGetLastError(), "Q8_0 quantize launch");
}

void SketchQ4K(const void* q4k, DraftSketchGroup* codes, std::uint8_t* scales,
               float* row_scales, std::size_t rows, std::uint32_t cols,
               hipStream_t stream) {
  const auto status = hip::ggml::EncodeSketch(q4k, codes, scales, row_scales,
                                              rows, cols, stream);
  if (status == hipErrorInvalidValue)
    throw std::invalid_argument("draft head sketch: unsupported shape");
  Check(status, "sketch launch");
}

std::size_t DraftHeadQ4KChunkFloats(std::uint32_t cols) {
  return std::size_t{kDraftHeadQ4KChunkRows} * cols;
}

void BuildDraftHeadQ4K(const quant::exl3::DeviceLinear& head,
                       std::uint32_t rows, void* q4k, float* scratch_a,
                       float* scratch_b, hipStream_t stream) {
  const std::uint32_t k = head.k;
  if (k % 256 != 0 || rows % 128 != 0 || rows > head.n)
    throw std::invalid_argument("Q4_K draft head: unsupported shape");
  auto* out = static_cast<q4k::Block*>(q4k);
  for (std::uint32_t n0 = 0; n0 < rows; n0 += kDraftHeadQ4KChunkRows) {
    const std::uint32_t count = std::min(kDraftHeadQ4KChunkRows, rows - n0);
    // A dense row of the projection y = x W (reference.hpp):
    //   W[n][i] = svh[n] * sum_m H[n][m] * suh[i] * (H W'[m])[i]
    // with H the orthonormal, symmetric 128-block Hadamard rotation.
    quant::exl3::LaunchReferenceDequantF32(head, n0, count, scratch_a, stream);
    quant::exl3::LaunchReferenceRotateRows(scratch_a, k, count, k, nullptr,
                                           head.suh, scratch_a, k, stream);
    hipLaunchKernelGGL(hip::elementwise::TransposeKernel<float>,
                       dim3((k + 31) / 32, (count + 31) / 32), dim3(32, 8), 0,
                       stream, scratch_a, scratch_b, count, k);
    Check(hipGetLastError(), "transpose launch");
    // scratch_b is [k][count]: rotate each input column along the rows.
    quant::exl3::LaunchReferenceRotateRows(scratch_b, count, k, count, nullptr,
                                           head.svh + n0, scratch_b, count,
                                           stream);
    const unsigned per_row = k / 256;
    const std::size_t blocks = std::size_t{count} * per_row;
    hip::ggml::Requantize<<<(blocks + 63) / 64, 64, 0, stream>>>(
        hip::ggml::ColumnBlocks{scratch_b, count, per_row},
        out + std::size_t{n0} * per_row, blocks, EncodeQ4{});
    Check(hipGetLastError(), "quantize launch");
  }
}

namespace {
using core::weights::DeviceTensor;
struct PrefixShape {
  const DeviceTensor& head;
  unsigned rows;
};
bool PackedPrefix(PrefixShape shape) {
  return shape.head.cols % 256 == 0;
}
bool DescriptorPrefix(PrefixShape shape) {
  const auto& head = shape.head;
  return PackedPrefix(shape) && head.output_begin == 0 &&
         head.exl3->k == head.cols && shape.rows % 128 == 0;
}
constexpr DraftPrefixEncoder kPackedPrefix{
    core::GgmlType::kQ4_K, nullptr,
    [](const DeviceTensor& h, unsigned rows, void* out, float*, float*) {
      QuantizeQ8_0ToQ4K(h.data, out, rows, h.cols, nullptr);
    }};
constexpr DraftPrefixEncoder kDescriptorPrefix{
    core::GgmlType::kQ4_K, DraftHeadQ4KChunkFloats,
    [](const DeviceTensor& h, unsigned rows, void* out, float* a, float* b) {
      BuildDraftHeadQ4K(*h.exl3, rows, out, a, b, nullptr);
    }};

using PrefixRegistry =
    core::weights::KernelRegistry<PrefixShape, const DraftPrefixEncoder*,
                                  std::optional<core::GgmlType>>;
constexpr auto kPrefixExtensions = std::array{
    PrefixRegistry::ExtendKernel(
        {"draft_prefix", core::GgmlType::kQ8_0, "whole_blocks"}, PackedPrefix,
        &kPackedPrefix,
        "MTP verifies every draft from the requantized vocabulary prefix"),
    PrefixRegistry::ExtendKernel(
        {"draft_prefix", std::nullopt, "whole_rotations"}, DescriptorPrefix,
        &kDescriptorPrefix,
        "MTP restores dense prefix rows from the native head descriptor"),
};
constexpr PrefixRegistry kPrefixRegistry({}, kPrefixExtensions);
}  // namespace

const DraftPrefixEncoder* ResolveDraftPrefix(const DeviceTensor& head,
                                             std::uint32_t rows) {
  return kPrefixRegistry.Resolve(
      "draft_prefix", head.exl3 ? std::nullopt : std::optional{head.type},
      {head, rows});
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kCodeObject{hip::elementwise::TransposeKernel<float>};

}  // namespace gufo::models::qwen4exp::rocm
