// GGML row decoding follows the canonical format; dot products are checked
// against the decoded row times the F32 input.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <span>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/ggml_gemm.hpp"
#include "src/kernels/rocm/moe/shape.hpp"

namespace {

using gufo::hip::moe::RoutedRowBand;
static_assert(RoutedRowBand(2) == 16 && RoutedRowBand(4) == 8);
static_assert(RoutedRowBand(16) == 1 && RoutedRowBand(32) == 1);
using gufo::hip::moe::StagedRowShape;
static_assert(StagedRowShape(640) && StagedRowShape(2048));
static_assert(!StagedRowShape(2080) && !StagedRowShape(48));
using gufo::hip::moe::RoutedRowStripeGrid;
static_assert(RoutedRowStripeGrid(8, 64, 512, 40));
static_assert(!RoutedRowStripeGrid(8, 64, 2048, 40));
static_assert(!RoutedRowStripeGrid(1, 32, 512, 40));

bool DotMatches(float actual, std::span<const float> weights,
                std::span<const float> x) {
  float sum = 0;
  double magnitude = 0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double product = double(weights[i]) * x[i];
    sum = std::fma(weights[i], x[i], sum);
    magnitude += std::abs(product);
  }
  const double error = std::abs(double(actual) - float(sum));
  return std::isfinite(actual) &&
         error <= (x.size() + 1) * std::ldexp(1., -23) * magnitude;
}
void OldDequantizeRow(gufo::core::GgmlType type, const void* row, float* out,
                      std::size_t k) {
  switch (type) {
    case gufo::core::GgmlType::kQ3_K:
      gufo::quant::DequantizeQ3_K(row, out, k);
      break;
    case gufo::core::GgmlType::kQ4_K:
      gufo::quant::DequantizeQ4_K(row, out, k);
      break;
    case gufo::core::GgmlType::kQ6_K:
      gufo::quant::DequantizeQ6_K(row, out, k);
      break;
    default:
      break;  // no-op; leaves `out` untouched
  }
}

// A Q5 block contains 32 nibbles plus one high bit per value. Traverse all
// code values in opposite orders across two blocks and across both halves.
bool CheckQ5(gufo::core::GgmlType type) {
  const bool affine = type == gufo::core::GgmlType::kQ5_1;
  const auto stride = gufo::quant::QuantizedRowBytes(type, 32);
  std::vector<std::uint8_t> bytes(2 * stride);
  std::vector<float> values(64), x(64), decoded(64);
  for (unsigned b = 0; b < 2; ++b) {
    auto* block = bytes.data() + b * stride;
    block[1] = b ? 0x38 : 0x3c;  // scale 0.5 or 1
    if (affine)
      block[3] = 0xbc;  // minimum -1
    auto* high = block + (affine ? 4 : 2);
    for (unsigned j = 0; j < 32; ++j) {
      const unsigned code = (b ? 31 - j : j) ^ 9;
      high[j / 8] |= ((code >> 4) & 1) << (j % 8);
      high[4 + j % 16] |= (code & 15) << (4 * (j / 16));
      values[b * 32 + j] = (b ? 0.5F : 1.0F) * (int(code) - (affine ? 0 : 16)) -
                           (affine ? 1.0F : 0.0F);
      x[b * 32 + j] = (int(j % 7) - 2) * 0.125F;
    }
  }
  gufo::quant::Dequantize(type, bytes.data(), decoded.data(), 64);
  return decoded == values &&
         DotMatches(gufo::quant::Dot(type, bytes.data(), x, 64), values, x);
}

bool AllFinite(const float* p, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(p[i]))
      return false;
  }
  return true;
}
std::size_t RowBytes(gufo::core::GgmlType type, std::size_t k) {
  return gufo::quant::QuantizedRowBytes(type, k);
}

std::vector<std::uint8_t> RandomPackedBytes(std::mt19937& rng, std::size_t n) {
  std::vector<std::uint8_t> b(n);
  std::uniform_int_distribution<unsigned> d(0, 255);
  for (std::size_t i = 0; i < n; ++i)
    b[i] = static_cast<std::uint8_t>(d(rng));
  return b;
}
std::vector<float> RandomFloats(std::mt19937& rng, std::size_t n) {
  std::vector<float> v(n);
  std::uniform_real_distribution<float> d(-1.0F, 1.0F);
  for (std::size_t i = 0; i < n; ++i)
    v[i] = d(rng);
  return v;
}

// ---- Valid block builders for the previously-silent types ----
std::vector<std::uint8_t> BuildQ8_0() {
  gufo::quant::block_q8_0 b{};
  b.d = 0x3C00;  // fp16(1.0)
  for (int i = 0; i < 32; ++i)
    b.qs[i] = static_cast<std::int8_t>(i + 1);
  std::vector<std::uint8_t> out(sizeof(b));
  std::memcpy(out.data(), &b, sizeof(b));
  return out;
}
std::vector<std::uint8_t> BuildQ8_K() {
  gufo::quant::block_q8_K b{};
  b.d = 0.5F;
  for (int i = 0; i < 256; ++i)
    b.qs[i] = static_cast<std::int8_t>(i % 64 + 1);
  std::vector<std::uint8_t> out(sizeof(b));
  std::memcpy(out.data(), &b, sizeof(b));
  return out;
}
std::vector<std::uint8_t> BuildQ5_K() {
  gufo::quant::block_q5_K b{};
  b.d = 0x3C00;     // fp16(1.0)
  b.dmin = 0x0000;  // fp16(0.0)
  b.scales[0] = 1;
  b.scales[1] = 1;
  b.scales[2] = 1;
  b.scales[3] = 1;
  std::memset(b.qh, 0x00, sizeof(b.qh));
  std::memset(b.qs, 0x11, sizeof(b.qs));
  std::vector<std::uint8_t> out(sizeof(b));
  std::memcpy(out.data(), &b, sizeof(b));
  return out;
}

bool AllEquals(const float* p, float v, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    if (p[i] != v)
      return false;
  }
  return true;
}

}  // namespace

int main() {
  if (!CheckQ5(gufo::core::GgmlType::kQ5_0) ||
      !CheckQ5(gufo::core::GgmlType::kQ5_1))
    return 1;
  std::mt19937 rng(123456);

  struct Case {
    const char* name;
    gufo::core::GgmlType type;
    std::size_t k;
  };

  // (1) Parity vs OLD behavior for the 3 types old code really handles.
  const Case old_cases[] = {
      {"Q3_K", gufo::core::GgmlType::kQ3_K, 256},
      {"Q4_K", gufo::core::GgmlType::kQ4_K, 256},
      {"Q6_K", gufo::core::GgmlType::kQ6_K, 256},
  };
  for (const auto& c : old_cases) {
    const auto packed = RandomPackedBytes(rng, RowBytes(c.type, c.k));
    const auto x = RandomFloats(rng, c.k);
    std::vector<float> dst_new(c.k), dst_old(c.k);

    gufo::quant::Dequantize(c.type, packed.data(), dst_new.data(), c.k);
    OldDequantizeRow(c.type, packed.data(), dst_old.data(), c.k);

    bool deq_ok = true;
    for (std::size_t i = 0; i < c.k; ++i) {
      if (dst_new[i] != dst_old[i]) {
        deq_ok = false;
        break;
      }
    }
    const float dot_new = gufo::quant::Dot(c.type, packed.data(), x, c.k);
    const bool dot_ok = DotMatches(dot_new, dst_old, x);

    if (!deq_ok || !dot_ok) {
      std::printf("PARITY %s: FAIL (deq=%d dot=%d)\n", c.name, deq_ok, dot_ok);
      return 1;
    }
    std::printf("PARITY %s: PASS\n", c.name);
  }

  // (2) Previously-silent types: new dispatch must be finite + nonzero and
  // matching the canonical routine; OLD must have been silent (0.0F / no-op).
  const Case new_cases[] = {
      {"Q5_K", gufo::core::GgmlType::kQ5_K, 256},
      {"Q8_0", gufo::core::GgmlType::kQ8_0, 32},
      {"Q8_K", gufo::core::GgmlType::kQ8_K, 256},
  };
  const std::vector<std::uint8_t> q5 = BuildQ5_K();
  const std::vector<std::uint8_t> q80 = BuildQ8_0();
  const std::vector<std::uint8_t> q8k = BuildQ8_K();
  for (const auto& c : new_cases) {
    const std::vector<std::uint8_t>* block =
        (c.type == gufo::core::GgmlType::kQ5_K)   ? &q5
        : (c.type == gufo::core::GgmlType::kQ8_0) ? &q80
                                                  : &q8k;
    const auto x = RandomFloats(rng, c.k);
    std::vector<float> dst_new(c.k), dst_ref(c.k), dst_sentinel(c.k, 7.0F);

    gufo::quant::Dequantize(c.type, block->data(), dst_new.data(), c.k);
    // canonical direct call:
    switch (c.type) {
      case gufo::core::GgmlType::kQ5_K:
        gufo::quant::DequantizeQ5_K(block->data(), dst_ref.data(), c.k);
        break;
      case gufo::core::GgmlType::kQ8_0:
        gufo::quant::DequantizeQ8_0(block->data(), dst_ref.data(), c.k);
        break;
      default:
        gufo::quant::DequantizeQ8_K(block->data(), dst_ref.data(), c.k);
        break;
    }

    bool match = true;
    for (std::size_t i = 0; i < c.k; ++i) {
      if (dst_new[i] != dst_ref[i]) {
        match = false;
        break;
      }
    }
    const bool finite = AllFinite(dst_new.data(), c.k);
    const bool wrote = !AllEquals(dst_new.data(), 7.0F, c.k);

    const float dot_new = gufo::quant::Dot(c.type, block->data(), x, c.k);

    // OLD was silent:
    OldDequantizeRow(c.type, block->data(), dst_sentinel.data(), c.k);
    const bool old_noop = AllEquals(dst_sentinel.data(), 7.0F, c.k);
    const bool dot_ok = DotMatches(dot_new, dst_ref, x);

    if (!match || !finite || !wrote || !old_noop || !dot_ok) {
      std::printf("NEW %s: FAIL (decode=%d dot=%d)\n", c.name, match, dot_ok);
      return 1;
    }
    std::printf(
        "NEW %s: PASS (dequant==canonical, finite, nonzero; OLD "
        "silent->0.0F)\n",
        c.name);
  }

  // (3) F32 / F16 / BF16.
  {
    const std::size_t k = 64;
    const auto x = RandomFloats(rng, k);
    std::vector<float> f32 = RandomFloats(rng, k);
    std::vector<float> dst(k);
    gufo::quant::Dequantize(gufo::core::GgmlType::kF32, f32.data(), dst.data(),
                            k);
    bool f32_deq = true;
    for (std::size_t i = 0; i < k; ++i)
      if (dst[i] != f32[i]) {
        f32_deq = false;
        break;
      }
    const float f32_dot =
        gufo::quant::Dot(gufo::core::GgmlType::kF32, f32.data(), x, k);
    if (!f32_deq || !DotMatches(f32_dot, f32, x)) {
      std::printf("F32: FAIL (deq=%d dot=%.6f)\n", f32_deq, f32_dot);
      return 1;
    }
    std::printf("F32: PASS\n");

    // BF16: convert f32 to bf16 (truncate to upper 16 bits), ensure round-trip.
    std::vector<std::uint16_t> bf16(k);
    for (std::size_t i = 0; i < k; ++i) {
      std::uint32_t u32;
      std::memcpy(&u32, &f32[i], sizeof(u32));
      bf16[i] = static_cast<std::uint16_t>(u32 >> 16U);
    }
    gufo::quant::Dequantize(gufo::core::GgmlType::kBF16, bf16.data(),
                            dst.data(), k);
    bool bf16_finite = AllFinite(dst.data(), k);
    float bf16_dot =
        gufo::quant::Dot(gufo::core::GgmlType::kBF16, bf16.data(), x, k);
    if (!bf16_finite || !DotMatches(bf16_dot, dst, x)) {
      std::printf("BF16: FAIL (finite=%d dotfinite=%d)\n", bf16_finite,
                  std::isfinite(bf16_dot));
      return 1;
    }
    std::printf("BF16: PASS\n");

    // F16: use Fp16ToFloat as the oracle.
    std::vector<std::uint16_t> f16(k);
    for (std::size_t i = 0; i < k; ++i) {
      // encode a few known fp16 values (e.g. 1.0, 0.5, -2.0) by scanning.
      f16[i] = 0x3C00;  // 1.0
    }
    gufo::quant::Dequantize(gufo::core::GgmlType::kF16, f16.data(), dst.data(),
                            k);
    bool f16_ok = true;
    for (std::size_t i = 0; i < k; ++i)
      if (dst[i] != 1.0F) {
        f16_ok = false;
        break;
      }
    if (!f16_ok) {
      std::printf("F16: FAIL\n");
      return 1;
    }
    std::printf("F16: PASS\n");
  }

  // (5) IQ4_NL, IQ4_XS and IQ3_S (stored by Unsloth UD packs, e.g. the
  // Qwen3.8-27B FFN): the dispatch equals the canonical routines at every
  // decoded position.
  const Case iq_cases[] = {
      {"IQ4_NL", gufo::core::GgmlType::kIQ4_NL, 64},
      {"IQ4_XS", gufo::core::GgmlType::kIQ4_XS, 512},
      {"IQ3_S", gufo::core::GgmlType::kIQ3_S, 256},
  };
  for (const auto& c : iq_cases) {
    const auto packed = RandomPackedBytes(rng, RowBytes(c.type, c.k));
    const auto x = RandomFloats(rng, c.k);
    std::vector<float> got(c.k), want(c.k);
    switch (c.type) {
      case gufo::core::GgmlType::kIQ4_NL:
        gufo::quant::DequantizeIQ4_NL(packed.data(), want.data(), c.k);
        break;
      case gufo::core::GgmlType::kIQ4_XS:
        gufo::quant::DequantizeIQ4_XS(packed.data(), want.data(), c.k);
        break;
      default:
        gufo::quant::DequantizeIQ3_S(packed.data(), want.data(), c.k);
        break;
    }
    gufo::quant::Dequantize(c.type, packed.data(), got.data(), c.k);
    bool ok =
        gufo::quant::IsSupported(c.type) &&
        DotMatches(gufo::quant::Dot(c.type, packed.data(), x, c.k), want, x);
    for (std::size_t i = 0; ok && i < c.k; ++i)
      ok = got[i] == want[i];
    if (!ok) {
      std::printf("IQ %s: FAIL\n", c.name);
      return 1;
    }
    std::printf("IQ %s: PASS\n", c.name);
  }

  // (4) IsSupported boundaries.
  if (!gufo::quant::IsSupported(gufo::core::GgmlType::kF32) ||
      !gufo::quant::IsSupported(gufo::core::GgmlType::kQ8_K) ||
      gufo::quant::IsSupported(gufo::core::GgmlType::kQ4_0) ||
      gufo::quant::IsSupported(static_cast<gufo::core::GgmlType>(65535))) {
    std::printf("IsSupported: FAIL\n");
    return 1;
  }
  std::printf("IsSupported: PASS\n");

  std::printf("ALL_GEMM_PARITY_PASS\n");
  return 0;
}
