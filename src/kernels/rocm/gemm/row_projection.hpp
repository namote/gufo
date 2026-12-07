#pragma once

#include "src/core/weights/encoding.hpp"
#include "src/core/weights/reencode.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/ggml/projection.hpp"

namespace gufo::hip::gemm {

template<class Apply>
bool VisitPlainWeightRows(core::GgmlType format, Apply&& apply) {
  using enum core::GgmlType;
  switch (format) {
    case kF32:
      apply.template operator()<float>();
      return true;
    case kF16:
      apply.template operator()<__half>();
      return true;
    case kBF16:
      apply.template operator()<hip_bfloat16>();
      return true;
    default:
      return false;
  }
}

// The scalar loads follow GGML's row layout, including the aligned vector
// loads for plain rows and whole blocks for packed rows.
inline std::size_t DirectRowBytes(core::GgmlType format, std::size_t width) {
  using namespace core::weights;
  if (format == kNvfp4)
    return Nvfp4Bytes(width);
  if (!KernelsRead(UploadRole::kDirectDense, format))
    return 0;
  if (IsFloatWeight(format)) {
    const unsigned alignment = format == core::GgmlType::kF32 ? 4 : 8;
    if (width % alignment)
      return 0;
  }
  return UploadedRowBytes(format, width);
}

inline bool ProjectResidentRows(core::GgmlType format, const void* weights,
                                const float* input, float* output,
                                unsigned tokens, unsigned rows, unsigned width,
                                unsigned input_stride, unsigned output_stride,
                                hipStream_t stream) {
  if (VisitPlainWeightRows(format, [&]<class W> {
        LaunchRows(static_cast<const W*>(weights), input, output, tokens, rows,
                   width, input_stride, output_stride, stream);
      }))
    return true;
  if (core::weights::DescribeExpertStorage(format).scale_required)
    return ggml::ProjectIndexed(
        format, weights, nullptr, input, output, nullptr, rows, width,
        {.pairs = tokens, .ldx = input_stride, .ldy = output_stride},
        ggml::Input::kF32, stream);
  return ggml::ProjectRows(format, weights, input, output, tokens, rows, width,
                           input_stride, output_stride, stream);
}

}  // namespace gufo::hip::gemm
