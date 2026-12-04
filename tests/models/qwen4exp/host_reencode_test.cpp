// Host Q8_0 re-encoding (host_reencode.hpp): IQ4_NL is exact, Q6_K stays
// within the documented per-block bound, the parallel driver equals the serial
// one, and the F16 rounding helper is right.

#include "src/models/qwen4exp/host_reencode.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"

namespace q = gufo::models::qwen4exp;
namespace quant = gufo::quant;
using gufo::core::GgmlType;

namespace {

int failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

float Q8Value(const std::uint8_t* block, std::size_t j) {
  std::uint16_t bits;
  std::memcpy(&bits, block, 2);
  return quant::Fp16ToFloat(bits) *
         static_cast<float>(static_cast<std::int8_t>(block[2 + j]));
}

void TestFp16Rounding() {
  bool exact = true;
  for (std::uint32_t h = 0; h < 0x10000; ++h) {
    if ((h & 0x7C00) == 0x7C00)
      continue;  // inf / NaN
    if (q::FloatToFp16Bits(quant::Fp16ToFloat(static_cast<std::uint16_t>(h))) !=
        h)
      exact = false;
  }
  Check(exact, "every finite half round-trips through float");
  Check(
      q::FloatToFp16Bits(1.0F) == 0x3C00 && q::FloatToFp16Bits(-2.0F) == 0xC000,
      "simple values");
  Check(q::FloatToFp16Bits(65504.0F) == 0x7BFF &&
            q::FloatToFp16Bits(65520.0F) == 0x7C00,
        "overflow boundary");
  // Halfway between 1 and 1 + 2^-10 rounds to even (1); just above goes up.
  Check(q::FloatToFp16Bits(1.0F + 0x1p-11F) == 0x3C00 &&
            q::FloatToFp16Bits(1.0F + 0x1p-11F + 0x1p-20F) == 0x3C01,
        "round to nearest even");
  // Random floats: result is the nearest half (compare with neighbours).
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-8.0F, 8.0F);
  bool nearest = true;
  for (int i = 0; i < 200000; ++i) {
    const float v = dist(rng) * std::exp2(static_cast<float>(rng() % 20) - 14);
    const std::uint16_t h = q::FloatToFp16Bits(v);
    const float got = std::fabs(quant::Fp16ToFloat(h) - v);
    for (const int step : {-1, 1}) {
      const auto n = static_cast<std::uint16_t>(h + step);
      if ((n & 0x7C00) != 0x7C00 && std::fabs(quant::Fp16ToFloat(n) - v) < got)
        nearest = false;
    }
  }
  Check(nearest, "random floats round to the nearest half");
}

void TestIq4nlExact() {
  // One block per code book value pair: all 16 values in both nibble slots.
  std::vector<std::uint8_t> blocks;
  std::mt19937 rng(11);
  const auto add_block = [&](auto fill) {
    std::uint8_t b[18];
    const std::uint16_t d = q::FloatToFp16Bits(
        std::ldexp(1.0F + static_cast<float>(rng() % 100) / 100.0F,
                   static_cast<int>(rng() % 12) - 10));
    std::memcpy(b, &d, 2);
    for (int j = 0; j < 16; ++j)
      b[2 + j] = fill(j);
    blocks.insert(blocks.end(), b, b + 18);
  };
  for (int v = 0; v < 16; ++v)  // low nibble v, high nibble 15 - v
    add_block(
        [&](int) { return static_cast<std::uint8_t>(v | ((15 - v) << 4)); });
  for (int j0 = 0; j0 < 16; ++j0)  // every code in its own slot of one block
    add_block([&](int j) {
      return static_cast<std::uint8_t>(((j + j0) & 15) |
                                       (((j * 7 + j0) & 15) << 4));
    });
  for (int i = 0; i < 512; ++i)
    add_block([&](int) { return static_cast<std::uint8_t>(rng()); });
  const std::size_t count = blocks.size() / 18;
  // Treat the blocks as rows of 64 elements (two blocks) plus a tail row
  // layout check: rows = count / 2.
  const std::size_t cols = 64;
  const std::size_t rows = count / 2;
  std::vector<std::uint8_t> out(q::Q8_0Bytes(rows, cols));
  q::EncodeRowsQ8_0(GgmlType::kIQ4_NL, blocks.data(), 36, rows, cols,
                    out.data());
  std::vector<float> ref(cols);
  bool exact = true;
  for (std::size_t r = 0; r < rows; ++r) {
    quant::DequantizeIQ4_NL(blocks.data() + r * 36, ref.data(), cols);
    for (std::size_t b = 0; b < 2; ++b)
      for (std::size_t j = 0; j < 32; ++j) {
        const float got = Q8Value(out.data() + (r * 2 + b) * 34, j);
        if (std::memcmp(&got, &ref[b * 32 + j], 4) != 0)
          exact = false;
      }
  }
  Check(exact, "IQ4_NL -> Q8_0 dequantizes bit-identically");
  // The scale bytes are copied, not recomputed.
  bool scales = true;
  for (std::size_t b = 0; b < rows * 2; ++b)
    scales = scales &&
             std::memcmp(out.data() + b * 34, blocks.data() + b * 18, 2) == 0;
  Check(scales, "IQ4_NL scale kept verbatim");
  Check(q::CanEncodeQ8_0(GgmlType::kQ5_K) && !q::CanEncodeQ8_0(GgmlType::kQ4_K),
        "Q5_K is re-encodable, Q4_K is not");
}

struct Q6Stats {
  double worst_ratio{0};    // max |error| / (d16 / 2) over all elements
  double worst_of_amax{0};  // max |error| / block amax
  std::size_t elements{0};
  double sum_sq_err{0}, sum_sq_val{0};
};

Q6Stats TestQ6Bound(std::mt19937& rng, std::size_t rows, std::size_t cols,
                    float d_min, float d_max, bool zero_some) {
  const std::size_t blocks_per_row = cols / 256;
  std::vector<std::uint8_t> src(rows * blocks_per_row * 210);
  for (auto& b : src)
    b = static_cast<std::uint8_t>(rng());
  std::uniform_real_distribution<float> dd(d_min, d_max);
  for (std::size_t i = 0; i < rows * blocks_per_row; ++i) {
    std::uint8_t* block = src.data() + i * 210;
    for (int s = 0; s < 16; ++s)  // plausible Q6_K sub-block scales
      block[192 + s] = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(static_cast<int>(rng() % 120) - 60));
    const std::uint16_t d = q::FloatToFp16Bits(dd(rng));
    std::memcpy(block + 208, &d, 2);
    if (zero_some && i % 5 == 0)
      std::memset(block + 192, 0, 16);  // all scales zero: all-zero block
  }
  std::vector<std::uint8_t> out(q::Q8_0Bytes(rows, cols));
  q::EncodeRowsQ8_0(GgmlType::kQ6_K, src.data(), blocks_per_row * 210, rows,
                    cols, out.data());
  Q6Stats st;
  std::vector<float> ref(cols);
  for (std::size_t r = 0; r < rows; ++r) {
    quant::DequantizeQ6_K(src.data() + r * blocks_per_row * 210, ref.data(),
                          cols);
    for (std::size_t b = 0; b < cols / 32; ++b) {
      const std::uint8_t* block = out.data() + (r * (cols / 32) + b) * 34;
      std::uint16_t bits;
      std::memcpy(&bits, block, 2);
      const float d16 = quant::Fp16ToFloat(bits);
      float amax = 0;
      for (std::size_t j = 0; j < 32; ++j)
        amax = std::max(amax, std::fabs(ref[b * 32 + j]));
      for (std::size_t j = 0; j < 32; ++j) {
        const double err = std::fabs(Q8Value(block, j) - ref[b * 32 + j]);
        if (d16 > 0)
          st.worst_ratio = std::max(st.worst_ratio, err / (0.5 * d16));
        else if (err != 0)
          st.worst_ratio = 1e9;  // zero scale only for all-zero blocks
        if (amax > 0)
          st.worst_of_amax = std::max(st.worst_of_amax, err / amax);
        st.sum_sq_err += err * err;
        st.sum_sq_val += static_cast<double>(ref[b * 32 + j]) * ref[b * 32 + j];
        ++st.elements;
      }
    }
  }
  return st;
}

// Q5_K blocks of random codes, scales and mins with plausible d and dmin:
// the Q8_0 error stays within half a step and 0.40 % of the block's amax.
Q6Stats TestQ5Bound(std::mt19937& rng, std::size_t rows, std::size_t cols,
                    float d_min, float d_max, bool zero_some) {
  constexpr std::size_t kBytes = 176;  // d, dmin, scales[12], qh[32], qs[128]
  const std::size_t blocks_per_row = cols / 256;
  std::vector<std::uint8_t> src(rows * blocks_per_row * kBytes);
  for (auto& b : src)
    b = static_cast<std::uint8_t>(rng());
  std::uniform_real_distribution<float> dd(d_min, d_max);
  for (std::size_t i = 0; i < rows * blocks_per_row; ++i) {
    std::uint8_t* block = src.data() + i * kBytes;
    const std::uint16_t d = q::FloatToFp16Bits(dd(rng));
    const std::uint16_t dmin = q::FloatToFp16Bits(dd(rng) * 0.5F);
    std::memcpy(block, &d, 2);
    std::memcpy(block + 2, &dmin, 2);
    if (zero_some && i % 5 == 0)
      std::memset(block + 4, 0, 12);  // scales and mins zero: all-zero block
  }
  std::vector<std::uint8_t> out(q::Q8_0Bytes(rows, cols));
  q::EncodeRowsQ8_0(GgmlType::kQ5_K, src.data(), blocks_per_row * kBytes, rows,
                    cols, out.data());
  Q6Stats st;
  std::vector<float> ref(cols);
  for (std::size_t r = 0; r < rows; ++r) {
    quant::DequantizeQ5_K(src.data() + r * blocks_per_row * kBytes, ref.data(),
                          cols);
    for (std::size_t b = 0; b < cols / 32; ++b) {
      const std::uint8_t* block = out.data() + (r * (cols / 32) + b) * 34;
      std::uint16_t bits;
      std::memcpy(&bits, block, 2);
      const float d16 = quant::Fp16ToFloat(bits);
      float amax = 0;
      for (std::size_t j = 0; j < 32; ++j)
        amax = std::max(amax, std::fabs(ref[b * 32 + j]));
      for (std::size_t j = 0; j < 32; ++j) {
        const double err = std::fabs(Q8Value(block, j) - ref[b * 32 + j]);
        if (d16 > 0)
          st.worst_ratio = std::max(st.worst_ratio, err / (0.5 * d16));
        else if (err != 0)
          st.worst_ratio = 1e9;
        if (amax > 0)
          st.worst_of_amax = std::max(st.worst_of_amax, err / amax);
        st.sum_sq_err += err * err;
        st.sum_sq_val += static_cast<double>(ref[b * 32 + j]) * ref[b * 32 + j];
        ++st.elements;
      }
    }
  }
  return st;
}

void TestQ5() {
  std::mt19937 rng(29);
  const Q6Stats a = TestQ5Bound(rng, 64, 2048, 4e-4F, 3e-2F, true);
  std::printf(
      "Q5_K -> Q8_0: %zu elements, worst |err| = %.5f * (d/2), "
      "%.5f of block amax, rms error %.5f of rms value\n",
      a.elements, a.worst_ratio, a.worst_of_amax,
      std::sqrt(a.sum_sq_err / a.sum_sq_val));
  Check(a.worst_ratio <= 1.001, "Q5_K error within half a Q8_0 step");
  Check(a.worst_of_amax <= 1.0 / 254 * (1 + 1.0 / 1024) + 1e-6,
        "Q5_K error within 0.40 % of the block's largest weight");
  const Q6Stats b = TestQ5Bound(rng, 8, 1024, 1e-9F, 1e-7F, false);
  Check(b.worst_ratio <= 1.001, "Q5_K tiny-scale blocks within half a step");
}

void TestQ6() {
  std::mt19937 rng(23);
  // Normal-range scales (amax >= 127 * 2^-14, the documented bound) ...
  const Q6Stats a = TestQ6Bound(rng, 64, 2048, 4e-4F, 3e-2F, true);
  std::printf(
      "Q6_K -> Q8_0: %zu elements, worst |err| = %.5f * (d/2), "
      "%.5f of block amax, rms error %.5f of rms value\n",
      a.elements, a.worst_ratio, a.worst_of_amax,
      std::sqrt(a.sum_sq_err / a.sum_sq_val));
  Check(a.worst_ratio <= 1.001, "Q6_K error within half a Q8_0 step");
  Check(a.worst_of_amax <= 1.0 / 254 * (1 + 1.0 / 1024) + 1e-6,
        "Q6_K error within 0.40 % of the block's largest weight");
  // ... and tiny scales (subnormal Q8_0 scales): the half-step bound holds.
  const Q6Stats b = TestQ6Bound(rng, 8, 1024, 1e-9F, 1e-7F, false);
  Check(b.worst_ratio <= 1.001, "Q6_K tiny-scale blocks within half a step");
}

// ggml reference vectors written from the block layouts (ggml-common.h
// block_iq4_nl / block_q6_K, dequantize_row_iq4_nl / dequantize_row_q6_K),
// independent of quant::kValuesIq4Nl and quant::DequantizeQ6_K.
void TestReferenceVectors() {
  // IQ4_NL code book kvalues_iq4nl, as listed in ggml.
  constexpr int kBook[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                             1,    13,   25,  38,  53,  69,  89,  113};
  std::uint8_t iq4[18];
  const std::uint16_t half_scale = 0x3800;  // 0.5
  std::memcpy(iq4, &half_scale, 2);
  for (int j = 0; j < 16;
       ++j)  // element j = low nibble j, j + 16 = high 15 - j
    iq4[2 + j] = static_cast<std::uint8_t>(j | ((15 - j) << 4));
  std::uint8_t q8[34];
  q::EncodeRowsQ8_0(GgmlType::kIQ4_NL, iq4, 18, 1, 32, q8);
  bool iq4_ok = true;
  for (int j = 0; j < 16; ++j) {
    iq4_ok = iq4_ok && Q8Value(q8, j) == 0.5F * kBook[j] &&
             Q8Value(q8, j + 16) == 0.5F * kBook[15 - j];
  }
  Check(iq4_ok && Q8Value(q8, 0) == -63.5F && Q8Value(q8, 16) == 56.5F,
        "IQ4_NL reference vector");
  float iq4_ref[32];
  quant::DequantizeIQ4_NL(iq4, iq4_ref, 32);
  Check(iq4_ref[0] == -63.5F && iq4_ref[15] == 56.5F && iq4_ref[31] == -63.5F,
        "core IQ4_NL dequantization matches the ggml layout");

  // Q6_K, d = 1, scales[k] = k + 1, ql and qh zero except ql[0] = 0x21 and
  // qh[0] = 0b11'10'01'00. ggml: q1 = (ql[l] & 15 | (qh[l] & 3) << 4) - 32
  // for y[l], q2 from ql[l + 32] low and qh bits 2-3 for y[l + 32], q3 from
  // ql[l] high and qh bits 4-5 for y[l + 64], q4 from ql[l + 32] high and qh
  // bits 6-7 for y[l + 96], scale index l / 16 + 0, 2, 4, 6; the second 128
  // elements use ql + 64, qh + 32, scales + 8.
  std::uint8_t q6[210] = {};
  q6[0] = 0x21;
  q6[128] = 0xE4;  // qh[0]
  for (int k = 0; k < 16; ++k)
    q6[192 + k] = static_cast<std::uint8_t>(k + 1);
  const std::uint16_t one = 0x3C00;
  std::memcpy(q6 + 208, &one, 2);
  float y[256];
  quant::DequantizeQ6_K(q6, y, 256);
  Check(y[0] == -31.0F && y[32] == -48.0F && y[64] == 10.0F &&
            y[96] == 112.0F && y[1] == -32.0F && y[16] == -64.0F &&
            y[128] == -288.0F && y[255] == -32.0F * 16,
        "core Q6_K dequantization matches the ggml layout");
  std::uint8_t q6_q8[8 * 34];
  q::EncodeRowsQ8_0(GgmlType::kQ6_K, q6, 210, 1, 256, q6_q8);
  // Block 0 holds y[0..31]: amax 64 (y[16..31] = -32 * 2), d = 64 / 127
  // rounded to F16; y[0] = -31 -> round(-31 / d) * d.
  std::uint16_t bits;
  std::memcpy(&bits, q6_q8, 2);
  const float d = quant::Fp16ToFloat(bits);
  Check(bits == q::FloatToFp16Bits(64.0F / 127.0F) &&
            Q8Value(q6_q8, 0) == std::nearbyint(-31.0F / d) * d &&
            Q8Value(q6_q8, 16) == -127.0F * d,
        "Q6_K reference block re-encoded");
}

// Q5_K from the ggml layout (block_q5_K, dequantize_row_q5_K), independent
// of quant::DequantizeQ5_K: d = 1, dmin = 0.5, sub-block j has scale j + 1
// and min 2 * j (get_scale_min_k4: j < 4 from the low six bits of
// scales[j] and scales[j + 4]; j >= 4 from the nibbles of scales[j + 4]
// and the top two bits of scales[j - 4] and scales[j]); qs[0] = 0x3A
// (element 0 low nibble 10, element 32 high nibble 3) and qh[0] = 0b11
// (elements 0 and 32 get + 16). y = d * sc * q - dmin * m.
void TestQ5ReferenceVector() {
  std::uint8_t q5[176] = {};
  const std::uint16_t one = 0x3C00, half = 0x3800;
  std::memcpy(q5, &one, 2);
  std::memcpy(q5 + 2, &half, 2);
  std::uint8_t* scales = q5 + 4;
  int sc[8], mn[8];
  for (int j = 0; j < 8; ++j) {
    sc[j] = j + 1;
    mn[j] = 2 * j;
  }
  for (int j = 0; j < 4; ++j) {
    scales[j] = static_cast<std::uint8_t>(sc[j]);
    scales[j + 4] = static_cast<std::uint8_t>(mn[j]);
  }
  for (int j = 4; j < 8; ++j) {
    scales[j + 4] =
        static_cast<std::uint8_t>((sc[j] & 0xF) | ((mn[j] & 0xF) << 4));
    scales[j - 4] |= static_cast<std::uint8_t>((sc[j] >> 4) << 6);
    scales[j] |= static_cast<std::uint8_t>((mn[j] >> 4) << 6);
  }
  q5[16] = 0x03;  // qh[0]
  q5[48] = 0x3A;  // qs[0]
  float y[256];
  quant::DequantizeQ5_K(q5, y, 256);
  // Element 0: sub-block 0, q = 10 + 16 -> 1 * 26 - 0.5 * 0 = 26. Element
  // 32: sub-block 1, q = 3 + 16 -> 2 * 19 - 0.5 * 2 = 37. Element 1: 0.
  // Element 33: -1. Element 255: sub-block 7, q = 0 -> -0.5 * 14 = -7.
  Check(y[0] == 26.0F && y[32] == 37.0F && y[1] == 0.0F && y[33] == -1.0F &&
            y[255] == -7.0F,
        "core Q5_K dequantization matches the ggml layout");
  std::uint8_t q8[8 * 34];
  q::EncodeRowsQ8_0(GgmlType::kQ5_K, q5, 176, 1, 256, q8);
  std::uint16_t bits;
  std::memcpy(&bits, q8, 2);
  const float d = quant::Fp16ToFloat(bits);
  Check(bits == q::FloatToFp16Bits(26.0F / 127.0F) &&
            Q8Value(q8, 0) == 127.0F * d && Q8Value(q8, 1) == 0.0F,
        "Q5_K reference block re-encoded");
}

void TestUploadedRowBytes() {
  Check(q::UploadedRowBytes(GgmlType::kQ8_0, 2048) == 2176 &&
            q::UploadedRowBytes(GgmlType::kQ6_K, 2048) == 1680 &&
            q::UploadedRowBytes(GgmlType::kIQ4_NL, 2048) == 1152 &&
            q::UploadedRowBytes(GgmlType::kF16, 2048) == 4096 &&
            q::UploadedRowBytes(GgmlType::kBF16, 2048) == 4096 &&
            q::UploadedRowBytes(GgmlType::kF32, 2048) == 8192 &&
            q::UploadedRowBytes(GgmlType::kQ4_K, 2048) == 1152 &&
            q::UploadedRowBytes(GgmlType::kQ5_K, 2048) == 1408,
        "uploaded row bytes per format");
  Check(q::UploadedRowBytes(GgmlType::kQ6_K, 100) == 0,
        "misaligned rows have no stride");
}

void TestParallel() {
  std::mt19937 rng(5);
  const std::size_t rows = 37, cols = 512;
  std::vector<std::uint8_t> src(rows * (cols / 256) * 210);
  for (auto& b : src)
    b = static_cast<std::uint8_t>(rng());
  for (std::size_t i = 0; i < rows * 2; ++i) {
    const std::uint16_t d = q::FloatToFp16Bits(0.01F);
    std::memcpy(src.data() + i * 210 + 208, &d, 2);
  }
  std::vector<std::uint8_t> serial(q::Q8_0Bytes(rows, cols)), parallel(serial);
  q::EncodeRowsQ8_0(GgmlType::kQ6_K, src.data(), 2 * 210, rows, cols,
                    serial.data());
  for (const std::size_t workers : {1U, 2U, 5U, 16U, 100U}) {
    std::fill(parallel.begin(), parallel.end(), 0);
    q::EncodeRowsQ8_0Parallel(GgmlType::kQ6_K, src.data(), 2 * 210, rows, cols,
                              parallel.data(), workers);
    Check(parallel == serial, "parallel encode equals serial");
  }
}

}  // namespace

// DecodeRowsF32: the GGML dequantization row by row (Q8_0, Q6_K), exact
// BF16 and F16 widening, rows at their stride.
void TestDecodeF32() {
  std::mt19937 rng(11);
  std::uniform_int_distribution<int> byte(0, 255);
  constexpr std::size_t cols = 512;
  constexpr std::size_t rows = 3;
  for (const GgmlType type : {GgmlType::kQ8_0, GgmlType::kQ6_K}) {
    const std::size_t row_bytes = quant::QuantizedRowBytes(type, cols);
    std::vector<std::uint8_t> src(rows * row_bytes);
    for (auto& b : src)
      b = static_cast<std::uint8_t>(byte(rng));
    // Finite scales: F16 0x3C00-ish exponents in every block's scale bytes.
    const std::size_t block_bytes = type == GgmlType::kQ8_0 ? 34 : 210;
    const std::size_t scale_at = type == GgmlType::kQ8_0 ? 0 : 208;
    for (std::size_t o = 0; o < src.size(); o += block_bytes)
      src[o + scale_at + 1] = 0x2C;
    std::vector<float> got(rows * cols), want(cols);
    q::DecodeRowsF32(type, src.data(), row_bytes, rows, cols, got.data());
    bool same = true;
    for (std::size_t r = 0; r < rows; ++r) {
      if (type == GgmlType::kQ8_0)
        quant::DequantizeQ8_0(src.data() + r * row_bytes, want.data(), cols);
      else
        quant::DequantizeQ6_K(src.data() + r * row_bytes, want.data(), cols);
      same = same && std::memcmp(want.data(), got.data() + r * cols,
                                 cols * sizeof(float)) == 0;
    }
    Check(same, "DecodeRowsF32 equals the GGML dequantization");
  }
  const std::uint16_t halves[4] = {0x3C00, 0xC000, 0x0001, 0x7BFF};
  float f16[4];
  q::DecodeRowsF32(GgmlType::kF16,
                   reinterpret_cast<const std::uint8_t*>(halves), 8, 1, 4, f16);
  Check(f16[0] == 1.0F && f16[1] == -2.0F && f16[2] == 0x1p-24F &&
            f16[3] == 65504.0F,
        "F16 widens exactly");
  const std::uint16_t bf[2] = {0x3F80, 0xC040};
  float bf32[2];
  q::DecodeRowsF32(GgmlType::kBF16, reinterpret_cast<const std::uint8_t*>(bf),
                   4, 1, 2, bf32);
  Check(bf32[0] == 1.0F && bf32[1] == -3.0F, "BF16 widens exactly");
}

int main() {
  TestFp16Rounding();
  TestDecodeF32();
  TestIq4nlExact();
  TestQ6();
  TestQ5();
  TestQ5ReferenceVector();
  TestParallel();
  TestReferenceVectors();
  TestUploadedRowBytes();
  if (failures != 0) {
    std::fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
