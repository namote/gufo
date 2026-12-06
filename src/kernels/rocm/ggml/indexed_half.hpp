#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/core/gguf_reader.hpp"

namespace gufo::hip::ggml {
// Each tile packs the expert in the low 16 bits and its bucket tile in the
// high 16. Negative gather/scatter indices represent padded rows.
struct HalfTiles {
  const int *tiles, *bounds, *gather, *scatter;
  unsigned count, height;
};
hipError_t PrepareHalfTiles();
bool ProjectHalfTiles(core::GgmlType type, const void* weights, const void* up,
                      const __half* input, HalfTiles tiles, const float* gate,
                      float* out, __half* half, unsigned channels, unsigned k,
                      hipStream_t stream);
}  // namespace gufo::hip::ggml
