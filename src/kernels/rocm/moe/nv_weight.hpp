#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::hip::moe {
// Four E2M1 strips share a K64 block, each with its own unsigned E4M3
// scale. Decode to doubled signed integers so a strip feeds either dot4 or
// WMMA.
struct NvWeight {
  static constexpr unsigned gguf_type = 40;
  static constexpr unsigned width = 16;
  __host__ __device__ static size_t RowBytes(unsigned k) {
    return size_t(k / 64) * 36;
  }
  __device__ static void Strip(const uint8_t* row, unsigned group,
                               int8_t (&values)[16], float& scale) {
    const uint8_t* block = row + size_t(group / 4) * 36;
    const unsigned sub = group % 4, bits = block[sub], e = (bits >> 3) & 15,
                   m = bits & 7;
    scale = bits == 127 ? 0.f
            : e         ? __uint_as_float(((e + 119) << 23) | (m << 20))
                        : float(m) / 1024;
    const auto* q = block + 4 + sub * 8;
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
      const unsigned nibble = (q[i % 8] >> (4 * (i / 8))) & 15,
                     mag = nibble & 7;
      const int doubled =
          mag < 4 ? int(mag) : (2 + int(mag % 2)) << (mag / 2 - 1);
      values[i] = nibble & 8 ? -doubled : doubled;
    }
  }
  __device__ void Read(const void* base, size_t row, unsigned group, unsigned k,
                       float* out) const {
    int8_t codes[16];
    float scale;
    Strip(static_cast<const uint8_t*>(base) + row * RowBytes(k), group, codes,
          scale);
#pragma unroll
    for (unsigned i = 0; i < 16; ++i)
      out[i] = float(codes[i]) * scale;
  }
};
}  // namespace gufo::hip::moe
