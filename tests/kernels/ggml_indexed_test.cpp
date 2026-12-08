#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/ggml_gemm.hpp"
#include "src/kernels/rocm/ggml/projection.hpp"
#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"
#include "tests/models/qwen/hip/support/device_buffer.hpp"

namespace {
using Type = gufo::core::GgmlType;
namespace quant = gufo::quant;
namespace ggml = gufo::hip::ggml;
using gufo::test::DeviceBuffer;
constexpr unsigned k = 256, m = 19, experts = 4, tokens = 10, pairs = 23,
                   entries = 26, ldx = k + 3, ldy = m + 4;
constexpr float poison = -17393.F;

// Deterministic bytes span every code and sign plane. Constrain the scale
// fields to exactly representable signed powers of two.
std::vector<std::uint8_t> Weights(Type type) {
  const auto bytes = quant::QuantizedRowBytes(type, k);
  const auto block =
      quant::QuantizedRowBytes(type, quant::QuantizedBlockElements(type));
  std::vector<std::uint8_t> w(experts * m * bytes);
  std::uint32_t state = 19;
  for (auto& b : w) {
    state = state * 1664525U + 1013904223U;
    b = state >> 24;
  }
  for (std::size_t i = 0; i < w.size(); i += block) {
    auto* p = w.data() + i;
    const std::uint16_t d = (i / block) % 3 == 0 ? 0xa400 : 0x2400,
                        low = 0x2200;
    if (type == Type::kQ8_K) {
      const float ds = quant::Fp16ToFloat(d);
      std::memcpy(p, &ds, 4);
    } else {
      const unsigned at =
          type == Type::kQ6_K || type == Type::kQ3_K ? block - 2 : 0;
      std::memcpy(p + at, &d, 2);
      if (type == Type::kQ5_K || type == Type::kQ4_K || type == Type::kQ5_1)
        std::memcpy(p + 2, &low, 2);
    }
  }
  return w;
}

void CheckDot(Type type, float got, const float* w, const float* x,
              float scale) {
  float dot = 0;
  double mag = 0;
  for (unsigned i = 0; i < k; ++i) {
    dot = std::fma(w[i], x[i], dot);
    mag += std::abs(double(w[i]) * x[i]);
  }
  const float ref = dot * scale;
  const double bound = (1 + (k + 15) / 16) *
                       std::numeric_limits<float>::epsilon() * mag *
                       std::abs(scale);
  if (!std::isfinite(got) || std::abs(double(got) - ref) > bound)
    throw std::runtime_error(std::string(gufo::core::ToString(type)) + " GPU " +
                             std::to_string(got) + " CPU " +
                             std::to_string(ref));
}

void Check(Type type) {
  const auto w = Weights(type);
  const auto bytes = quant::QuantizedRowBytes(type, k);
  std::vector<float> decoded(experts * m * k), x(tokens * k),
      strided(tokens * ldx, poison);
  for (unsigned r = 0; r < experts * m; ++r)
    quant::Dequantize(type, w.data() + r * bytes, decoded.data() + r * k, k);
  // A known full-scale code per K32 makes these F32 rows representable in Q8.
  for (unsigned t = 0; t < tokens; ++t)
    for (unsigned i = 0; i < k; ++i) {
      const int code = i % 32 == 0 ? 127 : int((t * 97 + i * 53) % 253) - 126;
      x[t * k + i] = strided[t * ldx + i] =
          std::ldexp(float(code), -int(6 + (t + i / 32) % 3));
    }
  DeviceBuffer<std::uint8_t> dw(w);
  DeviceBuffer<float> dx(x), ds(strided),
      direct(std::vector<float>(tokens * ldy, poison));
  if (!ggml::ProjectRows(type, dw.data(), ds.data(), direct.data(), tokens, m,
                         k, ldx, ldy, nullptr))
    throw std::runtime_error("strided GGML rejected");
  const auto actual = direct.CopyToHost();
  for (unsigned t = 0; t < tokens; ++t)
    for (unsigned r = 0; r < ldy; ++r)
      if (r < m)
        CheckDot(type, actual[t * ldy + r], decoded.data() + r * k,
                 x.data() + t * k, 1.F);
      else if (actual[t * ldy + r] != poison)
        throw std::runtime_error("strided GGML padding");

  std::vector<int> bounds{0, 5, 21, 21, 26}, src(entries), dst(entries),
      owner(pairs, -1);
  unsigned next = 0;
  for (unsigned i = 0; i < entries; ++i) {
    if (i == 4 || i == 14 || i == 24) {
      src[i] = dst[i] = -1;
      continue;
    }
    dst[i] = (next++ * 11) % pairs;
    src[i] = i == 7 ? -1 : i == 17 ? int(tokens) : int((3 * i + 1) % tokens);
    if (src[i] >= 0 && unsigned(src[i]) < tokens)
      owner[dst[i]] = i;
  }
  std::vector<float> scales{1.F, -.5F, .125F, 2.F};
  DeviceBuffer<float> gain(scales),
      out(std::vector<float>(pairs * ldy, poison));
  DeviceBuffer<int> source(src), dest(dst), off(bounds);
  DeviceBuffer<std::uint8_t> tiled(gufo::hip::Q8ActTiledBytes(tokens, k));
  DeviceBuffer<std::uint8_t> packed(ggml::PackedRowsBytes(tokens, k));
  HIP_CHECK(ggml::PackRows(dx.data(), packed.data(), tokens, k, nullptr));
  HIP_CHECK(ggml::PackTiles(dx.data(), tiled.data(), tokens, k, nullptr));
  ggml::Rows map{.pairs = pairs,
                 .experts = experts,
                 .ldy = ldy,
                 .source = source.data(),
                 .destination = dest.data(),
                 .offsets = off.data(),
                 .scale = gain.data(),
                 .entries = entries,
                 .source_rows = tokens};
  // Unmapped packed rows run grouped jobs; each row must equal its one-row
  // launch bit for bit (verify rows reproduce the AR row).
  const auto row_bytes = ggml::PackedRowsBytes(1, k);
  for (const unsigned rows : {3U, tokens}) {
    DeviceBuffer<float> many(std::vector<float>(rows * m, poison)),
        one(std::vector<float>(m, poison));
    if (!ggml::ProjectIndexed(type, dw.data(), nullptr, packed.data(),
                              many.data(), nullptr, m, k, {.pairs = rows},
                              ggml::Input::kPackedQ8, nullptr))
      throw std::runtime_error("grouped GGML rejected");
    const auto y = many.CopyToHost();
    for (unsigned t = 0; t < rows; ++t) {
      if (!ggml::ProjectIndexed(type, dw.data(), nullptr,
                                packed.data() + t * row_bytes, one.data(),
                                nullptr, m, k, {.pairs = 1},
                                ggml::Input::kPackedQ8, nullptr))
        throw std::runtime_error("one-row GGML rejected");
      const auto single = one.CopyToHost();
      for (unsigned r = 0; r < m; ++r) {
        CheckDot(type, y[t * m + r], decoded.data() + r * k, x.data() + t * k,
                 1.F);
        if (std::memcmp(&single[r], &y[t * m + r], sizeof(float)))
          throw std::runtime_error(std::string(gufo::core::ToString(type)) +
                                   " grouped row differs from one row");
      }
    }
  }
  const std::vector<float> empty(pairs * ldy, poison);
  for (const auto format :
       {ggml::Input::kF32, ggml::Input::kPackedQ8, ggml::Input::kTiledQ8}) {
    out.CopyFrom(empty);
    if (!ggml::ProjectIndexed(
            type, dw.data(), nullptr,
            format == ggml::Input::kF32
                ? static_cast<const void*>(dx.data())
                : (format == ggml::Input::kPackedQ8 ? packed.data()
                                                    : tiled.data()),
            out.data(), nullptr, m, k, map, format, nullptr))
      throw std::runtime_error("indexed GGML rejected");
    const auto y = out.CopyToHost();
    for (unsigned t = 0; t < pairs; ++t)
      for (unsigned r = 0; r < ldy; ++r) {
        const auto value = y[t * ldy + r];
        if (owner[t] < 0 || r >= m) {
          if (value != poison)
            throw std::runtime_error("unassigned GGML output changed");
        } else {
          const int i = owner[t], e = i < 5 ? 0 : i < 21 ? 1 : 3;
          CheckDot(type, value, decoded.data() + (e * m + r) * k,
                   x.data() + src[i] * k, scales[e]);
        }
      }
  }
}
}  // namespace
int main() {
  try {
    for (auto type : {Type::kQ5_0, Type::kQ5_1, Type::kQ8_0, Type::kQ8_K,
                      Type::kQ4_K, Type::kQ5_K, Type::kQ6_K, Type::kQ3_K,
                      Type::kIQ4_NL, Type::kIQ4_XS, Type::kIQ3_S})
      Check(type);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
