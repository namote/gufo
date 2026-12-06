#pragma once
#include <algorithm>
#include <stdexcept>

#include "src/core/quant/exl3/prefill_gemm.hpp"
#include "src/core/quant/exl3/reference.hpp"

namespace gufo::hip {
/// y[r][0..n) = x[r][0..k) W for `rows` rows of an EXL3 projection; strides
/// in floats (0 means dense: k and n). `scratch` is the session's workspace
/// selected at load time.
inline void LaunchExl3Projection(const quant::exl3::DeviceLinear* descriptor,
                                 const float* x, std::size_t rows, float* y,
                                 const quant::exl3::ReferenceScratch* scratch,
                                 hipStream_t stream, std::size_t x_stride = 0,
                                 std::size_t y_stride = 0,
                                 Exl3Pass pass = Exl3Pass::kDecodeVerify) {
  if (descriptor == nullptr || scratch == nullptr) {
    throw std::logic_error(
        "EXL3 projection without a descriptor or session workspace");
  }
  if (!rows)
    return;
  const auto& linear = *descriptor;
  if (pass == Exl3Pass::kPrefillGemm) {
    if (!linear.k || !scratch->fast_prefill_input ||
        rows > scratch->fast_prefill_input_elements / linear.k ||
        (y_stride && y_stride != linear.n))
      throw std::invalid_argument(
          "EXL3 prefill operand does not fit its bound workspace");
    LaunchExl3RotateRows(x, x_stride != 0 ? x_stride : linear.k, rows, linear.k,
                         linear.suh, scratch->fast_prefill_input, stream);
    LaunchExl3PrefillGemm(linear, scratch->fast_prefill_input, y, rows, false,
                          stream);
    return;
  }
  x_stride = x_stride ? x_stride : linear.k;
  y_stride = y_stride ? y_stride : linear.n;
  if (scratch->fast_input) {
    LaunchExl3FastProjection(linear, x, x_stride, rows, y, y_stride,
                             scratch->FastWorkspace(), stream);
    return;
  }
  if (!linear.k || scratch->rotated_elements < linear.k)
    throw std::invalid_argument(
        "EXL3 reference workspace cannot hold one input row");
  const auto tile = scratch->rotated_elements / linear.k;
  for (std::size_t first = 0; first < rows; first += tile) {
    quant::exl3::LaunchReferenceProjection(
        linear, x + first * x_stride, x_stride, std::min(tile, rows - first),
        y + first * y_stride, y_stride, *scratch, stream);
  }
}

/// One projection of a shared-input group (q/k/v, qkv/z, gate/up): its
/// weight, output rows and output stride in floats (0: dense, n).
/// Every output's projection of the same input rows. Decode and verify rows
/// of a group the fast path takes run as one launch per pass of 8 rows; any
/// other group runs projection by projection through LaunchExl3Projection.
/// `input_rotated`: the input norm wrote this group's rotated
/// input (rows == 1); x still holds the unrotated rows for any fallback.
inline void LaunchExl3Projections(std::span<const Exl3FastTarget> outputs,
                                  const float* x, std::size_t rows,
                                  const quant::exl3::ReferenceScratch* scratch,
                                  hipStream_t stream, bool grouped,
                                  std::size_t x_stride = 0,
                                  bool input_rotated = false) {
  if (scratch == nullptr || outputs.empty()) {
    throw std::logic_error(
        "EXL3 projection group without outputs or workspace");
  }
  if (grouped && rows <= kExl3FastMaxRows) {
    LaunchExl3FastProjections(
        outputs, x, x_stride ? x_stride : outputs.front().linear->k, rows,
        scratch->FastWorkspace(), stream, input_rotated && rows == 1);
    return;
  }
  for (const auto& output : outputs) {
    LaunchExl3Projection(output.linear, x, rows, output.y, scratch, stream,
                         x_stride, output.y_stride);
  }
}

}  // namespace gufo::hip
