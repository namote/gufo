#include "src/core/weights/reencode.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <system_error>
#include <thread>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/ggml_gemm.hpp"
#include "src/core/quant/host_convert.hpp"

namespace gufo::core::weights {

std::uint16_t FloatToFp16Bits(float value) noexcept {
  return quant::FloatToHalfRne(value);
}

namespace {

template<class Function>
void ForRowRanges(std::size_t rows, std::size_t workers, Function range) {
  if (!rows)
    return;
  workers = std::clamp<std::size_t>(workers, 1, rows);
  if (workers == 1) {
    range(0, rows);
    return;
  }
  const std::size_t chunk = 1 + (rows - 1) / workers;
  std::vector<std::exception_ptr> failures(workers);
  std::vector<std::jthread> threads;
  for (std::size_t first = chunk; first < rows;
       first += std::min(chunk, rows - first)) {
    const auto run = [&, first] {
      try {
        range(first, std::min(chunk, rows - first));
      } catch (...) {
        failures[first / chunk] = std::current_exception();
      }
    };
    try {
      threads.emplace_back(run);
    } catch (const std::system_error&) {
      run();
    }
  }
  range(0, chunk);
  threads.clear();
  for (const auto& failure : failures) {
    if (failure)
      std::rethrow_exception(failure);
  }
}

void EncodeRows(core::GgmlType type, const std::uint8_t* src,
                std::size_t src_row_bytes, std::size_t first, std::size_t last,
                std::size_t cols, std::uint8_t* dst) {
  const std::size_t blocks = cols / kQ8_0BlockElements;
  std::vector<float> values(
      type == core::GgmlType::kIQ4_NL || type == core::GgmlType::kBF16 ? 0
                                                                       : cols);
  for (std::size_t r = first; r < last; ++r) {
    const std::uint8_t* in = src + r * src_row_bytes;
    std::uint8_t* out = dst + (r - first) * blocks * kQ8_0BlockBytes;
    if (type == core::GgmlType::kBF16) {
      for (std::size_t b = 0; b < blocks; ++b) {
        float values32[32];
        quant::DecodeRowsF32(type, in + b * 64, 64, 1, 32, values32);
        quant::EncodeQ8_0BlockRef(values32, out + b * kQ8_0BlockBytes);
      }
      continue;
    }
    if (type == core::GgmlType::kIQ4_NL) {
      // 18-byte block: F16 scale, then 16 bytes of nibble pairs holding
      // elements j (low) and j + 16 (high).
      for (std::size_t b = 0; b < blocks; ++b) {
        const std::uint8_t* q = in + b * 18;
        std::uint8_t* o = out + b * kQ8_0BlockBytes;
        std::memcpy(o, q, 2);
        auto* qs = reinterpret_cast<std::int8_t*>(o + 2);
        for (std::size_t j = 0; j < 16; ++j) {
          qs[j] = quant::kValuesIq4Nl[q[2 + j] & 0x0F];
          qs[j + 16] = quant::kValuesIq4Nl[q[2 + j] >> 4];
        }
      }
      continue;
    }
    if (type == core::GgmlType::kQ5_K)
      quant::DequantizeQ5_K(in, values.data(), cols);
    else
      quant::DequantizeQ6_K(in, values.data(), cols);
    for (std::size_t b = 0; b < blocks; ++b) {
      const float* x = values.data() + b * kQ8_0BlockElements;
      float amax = 0.0F;
      for (std::size_t j = 0; j < kQ8_0BlockElements; ++j)
        amax = std::max(amax, std::fabs(x[j]));
      std::uint16_t scale_bits = FloatToFp16Bits(amax / 127.0F);
      float scale = quant::Fp16ToFloat(scale_bits);
      // Subnormal scales are coarse: step up until no code needs clamping.
      while (amax > 127.5F * scale && scale_bits < 0x7BFF)
        scale = quant::Fp16ToFloat(++scale_bits);
      const float inverse = scale != 0.0F ? 1.0F / scale : 0.0F;
      std::uint8_t* o = out + b * kQ8_0BlockBytes;
      std::memcpy(o, &scale_bits, 2);
      auto* qs = reinterpret_cast<std::int8_t*>(o + 2);
      for (std::size_t j = 0; j < kQ8_0BlockElements; ++j) {
        const float q = std::nearbyint(x[j] * inverse);
        qs[j] = static_cast<std::int8_t>(std::clamp(q, -127.0F, 127.0F));
      }
    }
  }
}

}  // namespace

std::size_t UploadedRowBytes(core::GgmlType type, std::size_t cols) noexcept {
  return type == core::GgmlType::kI32 ? 0 : quant::EncodedSizeBytes(type, cols);
}

void EncodeRowsQ8_0(core::GgmlType type, const std::uint8_t* src,
                    std::size_t src_row_bytes, std::size_t rows,
                    std::size_t cols, std::uint8_t* dst) {
  EncodeRows(type, src, src_row_bytes, 0, rows, cols, dst);
}

void EncodeRowsQ8_0Parallel(core::GgmlType type, const std::uint8_t* src,
                            std::size_t src_row_bytes, std::size_t rows,
                            std::size_t cols, std::uint8_t* dst,
                            std::size_t workers) {
  ForRowRanges(rows, workers, [&](std::size_t first, std::size_t count) {
    EncodeRows(type, src + first * src_row_bytes, src_row_bytes, 0, count, cols,
               dst + first * Q8_0Bytes(1, cols));
  });
}

void DecodeFloatRows(GgmlType stored, GgmlType resident,
                     const std::uint8_t* source, std::size_t source_stride,
                     std::size_t rows, std::size_t columns,
                     std::uint8_t* destination, std::size_t destination_stride,
                     std::size_t workers) {
  const auto packed = UploadedRowBytes(resident, columns);
  const auto narrow = resident == GgmlType::kF16 ? quant::FloatToHalfRne
                                                 : quant::FloatToBf16Rne;
  ForRowRanges(rows, workers, [&](std::size_t first, std::size_t count) {
    std::vector<float> decoded(columns);
    for (std::size_t i = first; i < first + count; ++i) {
      auto* out = destination + i * destination_stride;
      quant::Dequantize(stored, source + i * source_stride, decoded.data(),
                        columns);
      if (resident == GgmlType::kF32)
        std::memcpy(out, decoded.data(), packed);
      else
        std::transform(decoded.begin(), decoded.end(),
                       reinterpret_cast<std::uint16_t*>(out), narrow);
      std::fill(out + packed, out + destination_stride, 0);
    }
  });
}

}  // namespace gufo::core::weights
