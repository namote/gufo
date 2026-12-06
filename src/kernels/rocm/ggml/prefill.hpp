#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include "src/core/gguf_reader.hpp"

namespace gufo::hip::ggml {
// X is the shared inline F32-scale Q8 tile layout, with a sum sidecar for
// affine weights. Y is contiguous [tokens, outputs].
void PrefillTiled(core::GgmlType type, const void* w, const void* x, float* y,
                  std::size_t tokens, std::size_t outputs, std::size_t k,
                  hipStream_t stream);

namespace detail {
bool TryLaunchQuantPrefillWave64(core::GgmlType type, const void* w,
                                 const void* x, float* y, std::size_t tokens,
                                 std::size_t outputs, std::size_t k,
                                 hipStream_t stream);
}
}  // namespace gufo::hip::ggml

namespace gufo::hip {
void LaunchDequantizeToBf16(core::GgmlType type, const void* w,
                            hip_bfloat16* out, std::size_t elements,
                            hipStream_t stream);
}
