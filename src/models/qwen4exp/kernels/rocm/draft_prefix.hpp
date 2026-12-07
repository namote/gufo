#pragma once

#include "src/core/weights/matrix.hpp"

namespace gufo::models::qwen4exp::rocm {

struct DraftPrefixEncoder {
  core::GgmlType resident;
  std::size_t (*scratch)(std::uint32_t width);
  void (*encode)(const core::weights::DeviceTensor&, std::uint32_t rows,
                 void* output, float* scratch_a, float* scratch_b);
};

const DraftPrefixEncoder* ResolveDraftPrefix(
    const core::weights::DeviceTensor& head, std::uint32_t rows);

}  // namespace gufo::models::qwen4exp::rocm
