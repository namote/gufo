#pragma once

#include <cstddef>
#include <limits>

#include "src/core/gguf_reader.hpp"

namespace gufo::hip::ggml {
constexpr bool PackedSwiGluShape(std::size_t ff, std::size_t k) {
  return ff > 0 && ff <= std::numeric_limits<unsigned>::max() / 2 && k > 0 &&
         k % 256 == 0;
}
constexpr bool PackedSwiGluRows(std::size_t tokens) {
  return tokens >= 9;
}
}  // namespace gufo::hip::ggml

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
namespace gufo::hip::ggml {
hipError_t PrepareGroupedProjection();
bool TryProjectGrouped(core::GgmlType type, const void* w, const float* x,
                       float* y, std::size_t tokens, std::size_t outputs,
                       std::size_t k, hipStream_t stream);
bool TryPackedSwiGlu(core::GgmlType type, const void* w, const float* x,
                     float* y, std::size_t tokens, std::size_t outputs,
                     std::size_t k, hipStream_t stream);
}  // namespace gufo::hip::ggml
#endif
