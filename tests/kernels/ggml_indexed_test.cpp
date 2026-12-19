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
std::vector<std::uint8_t> Weights(Type type, unsigned cols = k,
                                  unsigned rows = experts * m) {
  const auto bytes = quant::QuantizedRowBytes(type, cols);
  const auto block =
      quant::QuantizedRowBytes(type, quant::QuantizedBlockElements(type));
  std::vector<std::uint8_t> w(rows * bytes);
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

void CheckDot(Type type, float got, const float* w, const float* x, float scale,
              unsigned cols = k) {
  float dot = 0;
  double mag = 0;
  for (unsigned i = 0; i < cols; ++i) {
    dot = std::fma(w[i], x[i], dot);
    mag += std::abs(double(w[i]) * x[i]);
  }
  const float ref = dot * scale;
  const double bound = (1 + (cols + 15) / 16) *
                       std::numeric_limits<float>::epsilon() * mag *
                       std::abs(scale);
  if (!std::isfinite(got) || std::abs(double(got) - ref) > bound)
    throw std::runtime_error(std::string(gufo::core::ToString(type)) + " GPU " +
                             std::to_string(got) + " CPU " +
                             std::to_string(ref));
}

// Verification can put a partial second tile after a full one. Offset
// the packed input by one row and check each tile against the F32 dot.
void CheckDecodeOrder() {
  constexpr auto op = ggml::PackedOp::kDecodeOrder;
  constexpr auto type = Type::kQ8_0;
  if (ggml::ResolvePackedProjection(op, type, 63))
    throw std::runtime_error("decode order accepted a partial Q8 block");
  struct Shape {
    unsigned cols, outputs, count;
  };
  for (const auto [cols, outputs, count] :
       {Shape{96, 19, 1025}, Shape{3072, 256, 33}, Shape{12288, 19, 17}}) {
    const auto project = ggml::ResolvePackedProjection(op, type, cols);
    const auto weights = Weights(type, cols, outputs);
    const auto bytes = quant::QuantizedRowBytes(type, cols);
    std::vector<float> decoded(outputs * cols), x((count + 1) * cols);
    for (unsigned r = 0; r < outputs; ++r)
      quant::Dequantize(type, weights.data() + r * bytes,
                        decoded.data() + r * cols, cols);
    for (unsigned i = 0; i < x.size(); ++i) {
      const int code = i % 32 == 0 ? 127 : int(i * 53 % 253) - 126;
      x[i] = std::ldexp(float(code), -int(3 + i / 32 % 11));
    }
    DeviceBuffer<float> dx(x);
    const auto stride = ggml::PackedRowsBytes(1, cols);
    DeviceBuffer<std::uint8_t> dw(weights), packed((count + 1) * stride);
    HIP_CHECK(
        ggml::PackRows(dx.data(), packed.data(), count + 1, cols, nullptr));
    for (unsigned n : {1U, 8U, 9U, 16U, 17U, 33U, 1023U, 1024U, 1025U}) {
      if (n > count)
        break;
      DeviceBuffer<float> out(std::vector<float>(n * outputs, poison));
      if (!project || !project(dw.data(), nullptr, packed.data() + stride,
                               out.data(), outputs, n, cols, nullptr))
        throw std::runtime_error("decode-order packed projection rejected");
      const auto y = out.CopyToHost();
      for (unsigned t = 0; t < n; ++t)
        for (unsigned r = 0; r < outputs; ++r)
          CheckDot(type, y[t * outputs + r], decoded.data() + r * cols,
                   x.data() + (t + 1) * cols, 1.F, cols);
    }
  }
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
  // Slot 17 starts a four-slot group with an invalid source. The paired
  // projection must still write both products for slots 18 through 20.
  const auto check = [&](ggml::Input format, bool paired = false) {
    DeviceBuffer<float> second(empty);
    out.CopyFrom(empty);
    if (!ggml::ProjectIndexed(
            type, dw.data(), paired ? dw.data() : nullptr,
            format == ggml::Input::kF32
                ? static_cast<const void*>(dx.data())
                : (format == ggml::Input::kPackedQ8 ? packed.data()
                                                    : tiled.data()),
            out.data(), paired ? second.data() : nullptr, m, k, map, format,
            nullptr))
      throw std::runtime_error("indexed GGML rejected");
    for (unsigned product = 0; product < (paired ? 2u : 1u); ++product) {
      const auto y = (product ? second : out).CopyToHost();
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
  };
  check(ggml::Input::kF32);
  check(ggml::Input::kPackedQ8);
  check(ggml::Input::kTiledQ8);
  if (type == Type::kQ4_K)
    check(ggml::Input::kPackedQ8, true);
  // Original IDs have a padded stride and are indexed by destination.
  // Offsets still own the result when an ID is missing or disagrees.
  if (type == Type::kQ5_1 || type == Type::kQ8_0 || type == Type::kQ4_K) {
    map.ids_stride = 2;
    std::vector<int> ids(pairs * map.ids_stride, -1);
    for (unsigned i = 0; i < entries; ++i)
      if (dst[i] >= 0)
        ids[dst[i] * map.ids_stride] = i < 5 ? 0 : i < 21 ? 1 : 3;
    ids[dst[0] * map.ids_stride] = 3;
    ids[dst[5] * map.ids_stride] = -1;
    ids[dst[21] * map.ids_stride] = 0;
    DeviceBuffer<int> hints(ids);
    map.ids = hints.data();
    check(ggml::Input::kPackedQ8, type == Type::kQ4_K);
  }
}
// Routed F32 rows by expert id (the decode and verify down map): the row
// stripe (several output rows per wave, half-wave rows up to K512) must equal
// the one-row launch bit for bit, for AR (pairs == used) and verify maps.
void CheckRowStripe(Type type) {
  constexpr unsigned used = 3, rows = 37;
  for (const unsigned cols : {256U, 512U, 768U, 1024U}) {
    for (const unsigned tokens_used : {1U, 4U}) {
      const unsigned pairs = tokens_used * used;
      const auto w = Weights(type, cols, experts * rows);
      std::vector<float> x(pairs * cols);
      for (unsigned i = 0; i < x.size(); ++i)
        x[i] =
            std::ldexp(float(int((i * 97 + 13) % 251) - 125), -int(5 + i % 7));
      x[3] = -0.F;
      std::vector<int> ids(pairs);
      for (unsigned i = 0; i < pairs; ++i)
        ids[i] = int((i * 5 + i / used) % experts);
      DeviceBuffer<std::uint8_t> dw(w);
      DeviceBuffer<float> dx(x);
      DeviceBuffer<int> di(ids);
      const ggml::Rows map{.pairs = pairs,
                           .experts = experts,
                           .used = used,
                           .ids_stride = used,
                           .ids = di.data(),
                           .zero_invalid = true};
      std::vector<float> results[2];
      for (const unsigned units : {1U, std::numeric_limits<unsigned>::max()}) {
        DeviceBuffer<float> out(std::vector<float>(pairs * rows, poison));
        if (!ggml::ProjectIndexed(type, dw.data(), nullptr, dx.data(),
                                  out.data(), nullptr, rows, cols, map,
                                  ggml::Input::kF32, nullptr, units))
          throw std::runtime_error("routed stripe rejected");
        results[units == 1 ? 0 : 1] = out.CopyToHost();
        // Every row block of every pair is written, the banded raster's
        // short last band included.
        for (const float value : results[units == 1 ? 0 : 1])
          if (value == poison)
            throw std::runtime_error("routed stripe left a row unwritten");
      }
      if (std::memcmp(results[0].data(), results[1].data(),
                      results[0].size() * sizeof(float)))
        throw std::runtime_error(
            std::string(gufo::core::ToString(type)) +
            " routed stripe differs from one row, k=" + std::to_string(cols));
    }
  }
}
// The paired routed gate/up by expert id (two-row blocks) runs the banded
// raster: 37 rows make 19 blocks, a band of 16 and a short band of 3. Every
// row of both products must match the F32 dot of its Q8-exact input.
void CheckBandedPair() {
  constexpr unsigned used = 3, rows = 37, count = 4, pairs = count * used;
  const auto type = Type::kQ4_K;
  const auto gate = Weights(type, k, experts * rows),
             up = Weights(type, k, experts * rows + 1);
  const auto bytes = quant::QuantizedRowBytes(type, k);
  std::vector<float> dg(experts * rows * k), du(experts * rows * k),
      x(count * k);
  for (unsigned r = 0; r < experts * rows; ++r) {
    quant::Dequantize(type, gate.data() + r * bytes, dg.data() + r * k, k);
    quant::Dequantize(type, up.data() + (r + 1) * bytes, du.data() + r * k, k);
  }
  for (unsigned i = 0; i < x.size(); ++i) {
    const int code = i % 32 == 0 ? 127 : int((i * 53 + 7) % 253) - 126;
    x[i] = std::ldexp(float(code), -int(6 + i / 32 % 3));
  }
  std::vector<int> ids(pairs);
  for (unsigned i = 0; i < pairs; ++i)
    ids[i] = int((i % used + i / used) % experts);
  DeviceBuffer<std::uint8_t> dw(gate), dv(up);
  DeviceBuffer<float> dx(x), y(std::vector<float>(pairs * rows, poison)),
      z(std::vector<float>(pairs * rows, poison));
  DeviceBuffer<int> di(ids);
  DeviceBuffer<std::uint8_t> packed(ggml::PackedRowsBytes(count, k));
  HIP_CHECK(ggml::PackRows(dx.data(), packed.data(), count, k, nullptr));
  const ggml::Rows map{.pairs = pairs,
                       .experts = experts,
                       .used = used,
                       .ids_stride = used,
                       .input_divisor = used,
                       .ids = di.data()};
  if (!ggml::ProjectIndexed(type, dw.data(), dv.data() + bytes, packed.data(),
                            y.data(), z.data(), rows, k, map,
                            ggml::Input::kPackedQ8, nullptr))
    throw std::runtime_error("banded routed pair rejected");
  const auto first = y.CopyToHost(), second = z.CopyToHost();
  for (unsigned p = 0; p < pairs; ++p)
    for (unsigned r = 0; r < rows; ++r) {
      const auto row = (std::size_t(ids[p]) * rows + r) * k;
      CheckDot(type, first[p * rows + r], dg.data() + row,
               x.data() + p / used * k, 1.F);
      CheckDot(type, second[p * rows + r], du.data() + row,
               x.data() + p / used * k, 1.F);
    }
}
// Routed Q5_1 F32 rows by expert id (the decode and verify down map) run the
// staged int8 rows: each block quantizes its pair's input to K32 codes. With
// inputs exact in those codes the result must match the F32 dot; with any
// input a verify row (several tokens sharing experts) must equal its AR row
// (one token) bit for bit.
void CheckStaged(Type type) {
  constexpr unsigned used = 3, rows = 37, verify = 4;
  for (const unsigned cols : {256U, 512U, 640U, 768U, 1024U, 2048U}) {
    const auto w = Weights(type, cols, experts * rows);
    const auto bytes = quant::QuantizedRowBytes(type, cols);
    std::vector<float> decoded(std::size_t(experts) * rows * cols);
    for (unsigned r = 0; r < experts * rows; ++r)
      quant::Dequantize(type, w.data() + r * bytes, decoded.data() + r * cols,
                        cols);
    DeviceBuffer<std::uint8_t> dw(w);
    const auto run = [&](const std::vector<float>& x,
                         const std::vector<int>& ids, unsigned pairs) {
      DeviceBuffer<float> dx(x);
      DeviceBuffer<int> di(ids);
      DeviceBuffer<float> out(std::vector<float>(pairs * rows, poison));
      const ggml::Rows map{.pairs = pairs,
                           .experts = experts,
                           .used = used,
                           .ids_stride = used,
                           .ids = di.data(),
                           .zero_invalid = true};
      if (!ggml::ProjectIndexed(type, dw.data(), nullptr, dx.data(), out.data(),
                                nullptr, rows, cols, map, ggml::Input::kF32,
                                nullptr))
        throw std::runtime_error("staged routed rows rejected");
      return out.CopyToHost();
    };
    const auto name =
        std::string(gufo::core::ToString(type)) + " k=" + std::to_string(cols);
    for (const bool exact : {true, false}) {
      const unsigned pairs = verify * used;
      std::vector<float> x(pairs * cols);
      for (unsigned i = 0; i < x.size(); ++i) {
        if (exact) {
          // A full-scale code per K32 makes the row exact in int8 codes.
          const int code = i % 32 == 0 ? 127 : int((i * 53 + 7) % 253) - 126;
          x[i] = std::ldexp(float(code), -int(6 + i / 32 % 3));
        } else {
          x[i] = std::ldexp(float(int((i * 97 + 13) % 251) - 125),
                            -int(5 + i % 7));
        }
      }
      x[3] = -0.F;
      // Tokens 0 and 1 share expert 1 in some slot; token 3 repeats token 2.
      std::vector<int> ids(pairs);
      for (unsigned i = 0; i < pairs; ++i)
        ids[i] = int((i % used + (i / used == 3 ? 2 : i / used)) % experts);
      const auto many = run(x, ids, pairs);
      for (unsigned t = 0; t < verify; ++t) {
        const std::vector<float> xt(x.begin() + t * used * cols,
                                    x.begin() + (t + 1) * used * cols);
        const std::vector<int> it(ids.begin() + t * used,
                                  ids.begin() + (t + 1) * used);
        const auto one = run(xt, it, used);
        if (std::memcmp(one.data(), many.data() + t * used * rows,
                        one.size() * sizeof(float)))
          throw std::runtime_error(name + " verify row differs from AR row");
      }
      if (!exact)
        continue;
      for (unsigned p = 0; p < pairs; ++p)
        for (unsigned r = 0; r < rows; ++r) {
          const float* wr =
              decoded.data() + (std::size_t(ids[p]) * rows + r) * cols;
          double ref = 0, mag = 0;
          for (unsigned i = 0; i < cols; ++i) {
            ref += double(wr[i]) * x[p * cols + i];
            mag += std::abs(double(wr[i]) * x[p * cols + i]);
          }
          const float got = many[p * rows + r];
          if (!std::isfinite(got) || std::abs(got - ref) > 1e-5 * mag)
            throw std::runtime_error(name + " GPU " + std::to_string(got) +
                                     " CPU " + std::to_string(ref));
        }
    }
  }
}
}  // namespace
int main() {
  try {
    CheckDecodeOrder();
    for (auto type : {Type::kQ8_0, Type::kQ4_K, Type::kQ5_K})
      CheckRowStripe(type);
    CheckStaged(Type::kQ5_1);
    CheckBandedPair();
    for (auto type : {Type::kQ5_0, Type::kQ5_1, Type::kQ8_0, Type::kQ8_K,
                      Type::kQ4_K, Type::kQ5_K, Type::kQ6_K, Type::kQ3_K,
                      Type::kIQ4_NL, Type::kIQ4_XS, Type::kIQ3_S})
      Check(type);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
