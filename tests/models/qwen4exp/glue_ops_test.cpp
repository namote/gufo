// Operator checks for the small glue launchers of kernels.hpp: the PLE gate
// and inject, the fused activation quantizers, expert counts, the BF16 to
// F16 conversion, the MTP draft glue, the rolling-history prefix and the
// token embedding lookup. Oracles are independent host formulas written from
// the header contracts, plus byte equality between fused and separate device
// routes. Device code is built with fast-math, so float formulas carry an
// explicit bound; pure data movement must match bit for bit.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/kernels/rocm/mmq/qfn_mmq.h"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

// Model geometry. Flash-Next: hidden 2560, 4 HC streams, 512 experts, top-10,
// expert FF 640, attention q_dim 24 x 256. Qwen4-35B-A3B: hidden 2048,
// 4 streams, 256 experts, top-8, expert FF 512, q_dim 16 x 256. Both keep
// (4 - 1) * 3 = 9 PLE history rows.
constexpr std::uint32_t kFnHidden = 2560;
constexpr std::uint32_t kQ4Hidden = 2048;
constexpr std::uint32_t kStreams = 4;
constexpr std::uint32_t kFnExperts = 512;
constexpr std::uint32_t kQ4Experts = 256;
constexpr std::uint32_t kFnTopK = 10;
constexpr std::uint32_t kQ4TopK = 8;
constexpr std::uint32_t kFnExpertFf = 640;
constexpr std::uint32_t kQ4ExpertFf = 512;
constexpr std::uint32_t kFnQDim = 6144;
constexpr std::uint32_t kQ4QDim = 4096;
constexpr std::uint32_t kPleHistory = 9;
constexpr std::uint32_t kTokenCounts[] = {1, 8, 9, 33};

// Elements past (and, with an offset, before) every output region that a
// launcher must leave untouched.
constexpr std::size_t kGuard = 64;
constexpr std::uint32_t kSentinelBits = 0xDEADBEEFU;
constexpr std::uint8_t kSentinelByte = 0xA5U;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

[[noreturn]] void Fail(const std::string& what) {
  throw std::runtime_error(what);
}

/// Surfaces a launch error, then waits for the queued work.
void Sync(const char* operation) {
  CheckHip(hipGetLastError(), operation);
  CheckHip(hipDeviceSynchronize(), operation);
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count)
      : count_(std::max<std::size_t>(count, 1)) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, bytes()), "hipMalloc");
    data_ = static_cast<T*>(allocation);
  }
  ~HipBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }

  HipBuffer(const HipBuffer&) = delete;
  HipBuffer& operator=(const HipBuffer&) = delete;
  HipBuffer(HipBuffer&&) = delete;
  HipBuffer& operator=(HipBuffer&&) = delete;

  [[nodiscard]] T* get() noexcept { return data_; }
  [[nodiscard]] std::size_t count() const noexcept { return count_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

class Rng {
public:
  explicit Rng(std::uint32_t seed) : state_(seed != 0 ? seed : 1U) {}
  std::uint32_t Next() noexcept {
    state_ ^= state_ << 13;
    state_ ^= state_ >> 17;
    state_ ^= state_ << 5;
    return state_;
  }
  float Uniform(float lo, float hi) noexcept {
    return lo + (hi - lo) * static_cast<float>(Next() >> 8) / 16777216.0F;
  }
  std::uint32_t Below(std::uint32_t n) noexcept { return Next() % n; }

private:
  std::uint32_t state_;
};

template<typename T>
void ToDevice(HipBuffer<T>* device, const std::vector<T>& host) {
  if (host.size() > device->count()) {
    Fail("upload larger than its buffer");
  }
  CheckHip(hipMemcpy(device->get(), host.data(), host.size() * sizeof(T),
                     hipMemcpyHostToDevice),
           "upload");
}

template<typename T>
std::vector<T> FromDevice(HipBuffer<T>* device, std::size_t count) {
  std::vector<T> host(count);
  CheckHip(hipMemcpy(host.data(), device->get(), count * sizeof(T),
                     hipMemcpyDeviceToHost),
           "download");
  return host;
}

float Sentinel() {
  return std::bit_cast<float>(kSentinelBits);
}

std::uint32_t Bits(float value) {
  return std::bit_cast<std::uint32_t>(value);
}

/// First element whose bytes differ, or a.size() when all match.
template<typename T>
std::size_t FirstDifference(const std::vector<T>& a, const std::vector<T>& b) {
  if (a.size() != b.size()) {
    Fail("comparison of differently sized vectors");
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) {
      return i;
    }
  }
  return a.size();
}

template<typename T>
void ExpectSameBytes(const std::vector<T>& actual,
                     const std::vector<T>& expected, const std::string& what) {
  const std::size_t first = FirstDifference(actual, expected);
  if (first != actual.size()) {
    Fail(what + " differs at element " + std::to_string(first));
  }
}

/// A float vector of `off + count + kGuard` sentinels with `count` values
/// uniform in [lo, hi) at `off`.
std::vector<float> Guarded(std::size_t off, std::size_t count, Rng* rng,
                           float lo, float hi) {
  std::vector<float> values(off + count + kGuard, Sentinel());
  for (std::size_t i = 0; i < count; ++i) {
    values[off + i] = rng->Uniform(lo, hi);
  }
  return values;
}

/// Exact F16 to F32 widening (every F16 value is an F32 value).
float HalfBitsToFloat(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
  const std::uint32_t exponent = (h >> 10) & 0x1FU;
  const std::uint32_t mantissa = h & 0x3FFU;
  if (exponent == 0) {
    const float magnitude = std::ldexp(static_cast<float>(mantissa), -24);
    return sign != 0 ? -magnitude : magnitude;
  }
  if (exponent == 0x1FU) {
    return std::bit_cast<float>(sign | 0x7F800000U | (mantissa << 13));
  }
  return std::bit_cast<float>(sign | ((exponent + 112U) << 23) |
                              (mantissa << 13));
}

std::uint16_t HalfBits(__half value) {
  return std::bit_cast<std::uint16_t>(value);
}

double SigmoidD(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}
double SiluD(double x) {
  return x * SigmoidD(x);
}

// ---------------------------------------------------------------------------
// PleInject: res[i] += gated[i] + conv[i] over `count` elements.

std::string PleInjectCase(std::size_t count, std::size_t res_off,
                          std::size_t gated_off, std::size_t conv_off,
                          std::uint32_t seed) {
  Rng rng(seed);
  auto res = Guarded(res_off, count, &rng, -4.0F, 4.0F);
  auto gated = Guarded(gated_off, count, &rng, -1.0F, 1.0F);
  auto conv = Guarded(conv_off, count, &rng, -0.25F, 0.25F);
  // Exact cancellation of the two addends, zero residuals and wide
  // magnitude gaps exercise the addition order.
  for (std::size_t i = 0; i < count; i += 5) {
    conv[conv_off + i] = -gated[gated_off + i];
  }
  for (std::size_t i = 2; i < count; i += 11) {
    res[res_off + i] = 0.0F;
  }
  for (std::size_t i = 3; i < count; i += 13) {
    res[res_off + i] *= 65536.0F;
    conv[conv_off + i] *= 1.0F / 65536.0F;
  }
  HipBuffer<float> d_res(res.size());
  HipBuffer<float> d_gated(gated.size());
  HipBuffer<float> d_conv(conv.size());
  ToDevice(&d_res, res);
  ToDevice(&d_gated, gated);
  ToDevice(&d_conv, conv);
  q::PleInject(d_res.get() + res_off, d_gated.get() + gated_off,
               d_conv.get() + conv_off, count, nullptr);
  Sync("PleInject");
  const auto out = FromDevice(&d_res, res.size());
  ExpectSameBytes(FromDevice(&d_gated, gated.size()), gated, "gated input");
  ExpectSameBytes(FromDevice(&d_conv, conv.size()), conv, "conv input");
  for (std::size_t i = 0; i < out.size(); ++i) {
    const bool inside = i >= res_off && i < res_off + count;
    if (!inside && Bits(out[i]) != Bits(res[i])) {
      Fail("write outside the residual range at " + std::to_string(i));
    }
  }
  std::size_t formula_mismatches = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const float r = res[res_off + i];
    const float g = gated[gated_off + i];
    const float c = conv[conv_off + i];
    const float actual = out[res_off + i];
    const double reference = static_cast<double>(r) +
                             (static_cast<double>(g) + static_cast<double>(c));
    // Two F32 roundings in any association order.
    const double bound =
        0x1p-23 *
        (std::fabs(static_cast<double>(r)) + std::fabs(static_cast<double>(g)) +
         std::fabs(static_cast<double>(c))) *
        1.0001;
    if (!(std::fabs(static_cast<double>(actual) - reference) <= bound)) {
      Fail("residual " + std::to_string(i) + " is " + std::to_string(actual) +
           ", expected " + std::to_string(reference));
    }
    volatile float sum = g + c;
    volatile float total = r + sum;
    if (Bits(actual) != Bits(total)) {
      ++formula_mismatches;
    }
  }
  return "elements differing from fl(res + fl(gated + conv)): " +
         std::to_string(formula_mismatches);
}

// ---------------------------------------------------------------------------
// PleGate: per (t, s), sc = dot(key_n[t][s], query_n[t][s]) / sqrt(hidden);
// gated[t][s][i] = value[t][i] * sigmoid(sgn(sc) * sqrt(max(|sc|, 1e-6))).

std::string PleGateCase(std::uint32_t n_tokens, std::uint32_t hidden,
                        std::uint32_t streams, std::size_t off,
                        std::uint32_t seed) {
  const std::size_t rows = static_cast<std::size_t>(n_tokens) * streams;
  const std::size_t wide = rows * hidden;
  const std::size_t narrow = static_cast<std::size_t>(n_tokens) * hidden;
  Rng rng(seed);
  std::vector<float> key(wide);
  std::vector<float> query(wide);
  // Per-row query = mix * key + noise: strongly positive, strongly negative
  // and near-zero scores. The last row of a multi-row case has a zero key,
  // so its score is exactly zero.
  constexpr float kMix[] = {2.0F, -2.0F, 0.3F, -0.3F, 0.0F, 1.0F};
  for (std::size_t r = 0; r < rows; ++r) {
    const float mix = kMix[r % 6];
    const bool zero_key = rows > 1 && r == rows - 1;
    for (std::size_t i = 0; i < hidden; ++i) {
      const float k = zero_key ? 0.0F : rng.Uniform(-1.7F, 1.7F);
      key[r * hidden + i] = k;
      query[r * hidden + i] = mix * k + rng.Uniform(-1.0F, 1.0F);
    }
  }
  const auto value = Guarded(off, narrow, &rng, -2.0F, 2.0F);
  const std::vector<float> gated(off + wide + kGuard, Sentinel());
  HipBuffer<float> d_key(wide);
  HipBuffer<float> d_query(wide);
  HipBuffer<float> d_value(value.size());
  HipBuffer<float> d_gated(gated.size());
  ToDevice(&d_key, key);
  ToDevice(&d_query, query);
  ToDevice(&d_value, value);
  ToDevice(&d_gated, gated);
  q::PleGate(d_key.get(), d_query.get(), d_value.get() + off,
             d_gated.get() + off, n_tokens, hidden, streams, nullptr);
  Sync("PleGate");
  const auto out = FromDevice(&d_gated, gated.size());
  ExpectSameBytes(FromDevice(&d_key, wide), key, "key input");
  ExpectSameBytes(FromDevice(&d_query, wide), query, "query input");
  ExpectSameBytes(FromDevice(&d_value, value.size()), value, "value input");
  for (std::size_t i = 0; i < out.size(); ++i) {
    if ((i < off || i >= off + wide) && Bits(out[i]) != kSentinelBits) {
      Fail("write outside the gated range at " + std::to_string(i));
    }
  }
  const double root = std::sqrt(static_cast<double>(hidden));
  // Float path per score: ceil(hidden / 256) sequential adds per thread, a
  // five-step wave tree and eight serial wave adds, plus the product.
  const double path = std::ceil(hidden / 256.0) + 14.0;
  double worst_gate = 0.0;
  for (std::size_t r = 0; r < rows; ++r) {
    const std::size_t t = r / streams;
    double dot = 0.0;
    double sum_abs = 0.0;
    for (std::size_t i = 0; i < hidden; ++i) {
      const double p = static_cast<double>(key[r * hidden + i]) *
                       static_cast<double>(query[r * hidden + i]);
      dot += p;
      sum_abs += std::fabs(p);
    }
    double gate = 0.5;
    double gate_tol = 1e-7;
    if (sum_abs != 0.0) {
      const double sc = dot / root;
      const double bound =
          path * 0x1p-24 * sum_abs / root * 1.01 + 0x1p-21 * std::fabs(sc);
      const double sign = sc < 0.0 ? -1.0 : (sc > 0.0 ? 1.0 : 0.0);
      gate = SigmoidD(sign * std::sqrt(std::max(std::fabs(sc), 1e-6)));
      // __expf plus reciprocal, then the score error times the gate's
      // slope (at most 0.125 / sqrt|sc|); a score within its error of
      // zero may take either sign.
      gate_tol = 4e-6;
      if (std::fabs(sc) <= bound) {
        gate_tol +=
            2.0 *
            (SigmoidD(std::sqrt(std::max(std::fabs(sc) + bound, 1e-6))) - 0.5);
      } else {
        gate_tol +=
            0.125 * bound / std::sqrt(std::max(std::fabs(sc) - bound, 1e-6));
      }
    }
    for (std::size_t i = 0; i < hidden; ++i) {
      const double v = value[off + t * hidden + i];
      const double reference = v * gate;
      const double actual = out[off + r * hidden + i];
      const double err = std::fabs(actual - reference);
      const double tol =
          std::fabs(v) * gate_tol + 0x1p-23 * std::fabs(reference) + 1e-30;
      if (!(err <= tol)) {
        Fail("gated[" + std::to_string(r) + "][" + std::to_string(i) + "] is " +
             std::to_string(actual) + ", expected " +
             std::to_string(reference));
      }
      if (v != 0.0) {
        worst_gate = std::max(worst_gate, err / std::fabs(v));
      }
    }
  }
  return "worst gate error " + std::to_string(worst_gate);
}

// ---------------------------------------------------------------------------
// SigmoidMulQ8_1 against SigmoidMul + qfn_mmq_quantize_q8_1.

constexpr std::size_t kQ8_1BlockBytes = 36;  // half2 (d, d*sum) + 32 codes

std::string SigmoidMulQ8Case(std::uint32_t rows, std::uint32_t width,
                             std::uint32_t seed) {
  const std::size_t count = static_cast<std::size_t>(rows) * width;
  Rng rng(seed);
  std::vector<float> x(count);
  std::vector<float> g(count);
  for (std::size_t i = 0; i < count; ++i) {
    x[i] = rng.Uniform(-3.0F, 3.0F);
    g[i] = rng.Uniform(-6.0F, 6.0F);
  }
  // An all-zero block (amax == 0) and a block with one dominant value.
  if (count >= 96) {
    std::fill(x.begin() + 32, x.begin() + 64, 0.0F);
    x[70] = 40.0F;
  }
  const std::size_t fused_bytes = count / 32 * kQ8_1BlockBytes;
  const std::size_t sep_bytes =
      qfn_mmq_q8_1_bytes(static_cast<int>(rows), static_cast<int>(width));
  HipBuffer<float> d_x_fused(count);
  HipBuffer<float> d_x_sep(count);
  HipBuffer<float> d_g(count);
  HipBuffer<std::uint8_t> d_q_fused(fused_bytes + kGuard);
  HipBuffer<std::uint8_t> d_q_sep(sep_bytes);
  ToDevice(&d_x_fused, x);
  ToDevice(&d_x_sep, x);
  ToDevice(&d_g, g);
  CheckHip(hipMemset(d_q_fused.get(), kSentinelByte, d_q_fused.bytes()),
           "clear fused Q8_1");
  CheckHip(hipMemset(d_q_sep.get(), 0x5A, d_q_sep.bytes()),
           "clear separate Q8_1");
  if (!q::SigmoidMulQ8_1(d_x_fused.get(), d_g.get(), count, d_q_fused.get(),
                         nullptr)) {
    Fail("SigmoidMulQ8_1 rejected a count that is a multiple of 32");
  }
  q::SigmoidMul(d_x_sep.get(), d_g.get(), count, nullptr);
  if (qfn_mmq_quantize_q8_1(d_x_sep.get(), d_q_sep.get(),
                            static_cast<int>(rows), static_cast<int>(width),
                            nullptr) != 0) {
    Fail("qfn_mmq_quantize_q8_1 failed");
  }
  Sync("SigmoidMulQ8_1");
  const auto x_fused = FromDevice(&d_x_fused, count);
  const auto x_sep = FromDevice(&d_x_sep, count);
  ExpectSameBytes(x_fused, x_sep, "fused versus separate x");
  ExpectSameBytes(FromDevice(&d_g, count), g, "gate input");
  for (std::size_t i = 0; i < count; ++i) {
    const double reference =
        static_cast<double>(x[i]) * SigmoidD(static_cast<double>(g[i]));
    if (!(std::fabs(x_fused[i] - reference) <=
          1e-5 * std::fabs(reference) + 1e-6)) {
      Fail("x[" + std::to_string(i) + "] is " + std::to_string(x_fused[i]) +
           ", expected " + std::to_string(reference));
    }
  }
  const auto q_fused = FromDevice(&d_q_fused, d_q_fused.count());
  const auto q_sep = FromDevice(&d_q_sep, sep_bytes);
  // Fused rows are unpadded; qfn rows are padded to MATRIX_ROW_PADDING.
  const std::size_t blocks_per_row = width / 32;
  const std::size_t sep_blocks_per_row = sep_bytes / rows / kQ8_1BlockBytes;
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t b = 0; b < blocks_per_row; ++b) {
      const std::size_t fused_at = (r * blocks_per_row + b) * kQ8_1BlockBytes;
      const std::size_t sep_at = (r * sep_blocks_per_row + b) * kQ8_1BlockBytes;
      if (std::memcmp(q_fused.data() + fused_at, q_sep.data() + sep_at,
                      kQ8_1BlockBytes) != 0) {
        Fail("Q8_1 block " + std::to_string(b) + " of row " +
             std::to_string(r) + " differs");
      }
    }
  }
  for (std::size_t i = fused_bytes; i < q_fused.size(); ++i) {
    if (q_fused[i] != kSentinelByte) {
      Fail("write past the fused Q8_1 blocks at byte " + std::to_string(i));
    }
  }
  return {};
}

std::string SigmoidMulQ8RejectCase() {
  constexpr std::size_t kCount = 1024;
  Rng rng(0x51D3U);
  std::vector<float> x(kCount);
  for (float& v : x) {
    v = rng.Uniform(-1.0F, 1.0F);
  }
  HipBuffer<float> d_x(kCount);
  HipBuffer<float> d_g(kCount);
  HipBuffer<std::uint8_t> d_q(kCount / 32 * kQ8_1BlockBytes);
  ToDevice(&d_x, x);
  ToDevice(&d_g, x);
  CheckHip(hipMemset(d_q.get(), kSentinelByte, d_q.bytes()), "clear Q8_1");
  for (const std::size_t count :
       {std::size_t{0}, std::size_t{1}, std::size_t{16}, std::size_t{48},
        std::size_t{1000}}) {
    if (q::SigmoidMulQ8_1(d_x.get(), d_g.get(), count, d_q.get(), nullptr)) {
      Fail("SigmoidMulQ8_1 accepted count " + std::to_string(count));
    }
  }
  Sync("SigmoidMulQ8_1 rejection");
  ExpectSameBytes(FromDevice(&d_x, kCount), x, "x after a rejected call");
  for (const std::uint8_t byte : FromDevice(&d_q, d_q.count())) {
    if (byte != kSentinelByte) {
      Fail("a rejected call wrote Q8_1 codes");
    }
  }
  return {};
}

// ---------------------------------------------------------------------------
// SwigluQ8Tiled against Swiglu + QuantizeQ8Tiled, and the tiled layout
// decoded on the host against silu(gate) * up.

constexpr std::size_t kTileTokens = 16;
constexpr std::size_t kTileBytes = 576;
constexpr std::size_t kTileScaleOffset = 512;

/// Dequantized element (row, i) of the W8A8 tiled Q8 layout, and its scale.
float TiledValue(const std::vector<std::uint8_t>& tiles, std::size_t k,
                 std::size_t row, std::size_t i, float* scale) {
  const std::size_t tile =
      ((row / kTileTokens) * (k / 32) + i / 32) * kTileBytes;
  const std::size_t tl = row % kTileTokens;
  const std::size_t pos = i % 32;
  const auto code = static_cast<std::int8_t>(
      tiles[tile + (pos >> 4U) * 256 + tl * 16 + (pos & 15U)]);
  std::memcpy(scale, tiles.data() + tile + kTileScaleOffset + tl * 4,
              sizeof(float));
  return *scale * static_cast<float>(code);
}

std::string SwigluQ8TiledCase(std::size_t rows, std::size_t k,
                              std::uint32_t seed) {
  const std::size_t count = rows * k;
  Rng rng(seed);
  std::vector<float> gate(count);
  std::vector<float> up(count);
  for (std::size_t i = 0; i < count; ++i) {
    gate[i] = rng.Uniform(-6.0F, 6.0F);
    up[i] = rng.Uniform(-2.0F, 2.0F);
  }
  // A zero block (silu(0) == 0: scale 0, codes 0).
  std::fill(gate.begin(), gate.begin() + 32, 0.0F);
  const std::size_t tile_bytes = q::Q8TiledBytes(rows, k);
  HipBuffer<float> d_gate(count);
  HipBuffer<float> d_gate_sep(count);
  HipBuffer<float> d_up(count);
  HipBuffer<std::uint8_t> d_fused(tile_bytes);
  HipBuffer<std::uint8_t> d_sep(tile_bytes);
  ToDevice(&d_gate, gate);
  ToDevice(&d_gate_sep, gate);
  ToDevice(&d_up, up);
  // Same fill in both: tile slots past the batch are compared too.
  CheckHip(hipMemset(d_fused.get(), kSentinelByte, tile_bytes), "clear fused");
  CheckHip(hipMemset(d_sep.get(), kSentinelByte, tile_bytes), "clear sep");
  if (!q::SwigluQ8Tiled(d_gate.get(), d_up.get(), d_fused.get(), rows, k,
                        nullptr)) {
    Fail("SwigluQ8Tiled rejected k % 32 == 0");
  }
  q::Swiglu(d_gate_sep.get(), d_up.get(), count, nullptr);
  q::QuantizeQ8Tiled(d_gate_sep.get(), d_sep.get(), rows, k, nullptr);
  Sync("SwigluQ8Tiled");
  ExpectSameBytes(FromDevice(&d_gate, count), gate,
                  "gate (the fused route writes only the Q8 tiles)");
  ExpectSameBytes(FromDevice(&d_up, count), up, "up input");
  const auto fused = FromDevice(&d_fused, tile_bytes);
  const auto sep = FromDevice(&d_sep, tile_bytes);
  const std::size_t first = FirstDifference(fused, sep);
  if (first != fused.size()) {
    Fail("fused and separate tiles differ at byte " + std::to_string(first));
  }
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t i = 0; i < k; ++i) {
      float scale = 0.0F;
      const double actual = TiledValue(fused, k, r, i, &scale);
      const double reference =
          SiluD(gate[r * k + i]) * static_cast<double>(up[r * k + i]);
      // Half a quantization step, plus the device SiLU's fast-math error.
      const double tol =
          0.5 * scale * 1.001 + 4e-6 * std::fabs(reference) + 1e-12;
      if (!(std::fabs(actual - reference) <= tol)) {
        Fail("dequantized [" + std::to_string(r) + "][" + std::to_string(i) +
             "] is " + std::to_string(actual) + ", expected " +
             std::to_string(reference));
      }
    }
  }
  return {};
}

std::string SwigluQ8TiledRejectCase() {
  constexpr std::size_t kRows = 2;
  constexpr std::size_t kK = 64;
  HipBuffer<float> d_gate(kRows * kK);
  HipBuffer<float> d_up(kRows * kK);
  const std::size_t tile_bytes = q::Q8TiledBytes(kRows, kK);
  HipBuffer<std::uint8_t> d_out(tile_bytes);
  CheckHip(hipMemset(d_gate.get(), 0, d_gate.bytes()), "clear gate");
  CheckHip(hipMemset(d_up.get(), 0, d_up.bytes()), "clear up");
  CheckHip(hipMemset(d_out.get(), kSentinelByte, tile_bytes), "clear tiles");
  for (const std::size_t k :
       {std::size_t{4}, std::size_t{16}, std::size_t{48}, std::size_t{60}}) {
    if (q::SwigluQ8Tiled(d_gate.get(), d_up.get(), d_out.get(), 1, k,
                         nullptr)) {
      Fail("SwigluQ8Tiled accepted k = " + std::to_string(k));
    }
  }
  Sync("SwigluQ8Tiled rejection");
  for (const std::uint8_t byte : FromDevice(&d_out, tile_bytes)) {
    if (byte != kSentinelByte) {
      Fail("a rejected call wrote tiles");
    }
  }
  return {};
}

// ---------------------------------------------------------------------------
// SwigluHalf against Swiglu then round-to-nearest F16 on the host. Whole
// quads take the vector path; the last count % 4 elements the scalar tail.

int OrderedHalf(std::uint16_t bits) {
  return (bits & 0x8000U) != 0 ? -static_cast<int>(bits & 0x7FFFU)
                               : static_cast<int>(bits);
}

std::string SwigluHalfCase(std::size_t count, std::uint32_t seed) {
  Rng rng(seed);
  std::vector<float> gate(count);
  std::vector<float> up(count);
  for (std::size_t i = 0; i < count; ++i) {
    gate[i] = rng.Uniform(-8.0F, 8.0F);
    up[i] = rng.Uniform(-4.0F, 4.0F);
  }
  const auto sentinel = static_cast<std::uint16_t>(0xBEEFU);
  HipBuffer<float> d_gate(count);
  HipBuffer<float> d_gate_f32(count);
  HipBuffer<float> d_up(count);
  HipBuffer<std::uint16_t> d_out(count + kGuard);
  ToDevice(&d_gate, gate);
  ToDevice(&d_gate_f32, gate);
  ToDevice(&d_up, up);
  ToDevice(&d_out, std::vector<std::uint16_t>(count + kGuard, sentinel));
  q::SwigluHalf(d_gate.get(), d_up.get(),
                reinterpret_cast<__half*>(d_out.get()), count, nullptr);
  q::Swiglu(d_gate_f32.get(), d_up.get(), count, nullptr);
  Sync("SwigluHalf");
  ExpectSameBytes(FromDevice(&d_gate, count), gate, "gate input");
  const auto out = FromDevice(&d_out, count + kGuard);
  const auto f32 = FromDevice(&d_gate_f32, count);
  std::size_t one_ulp = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint16_t expected = HalfBits(__float2half_rn(f32[i]));
    if (out[i] == expected) {
      continue;
    }
    if (std::abs(OrderedHalf(out[i]) - OrderedHalf(expected)) > 1) {
      Fail("half[" + std::to_string(i) + "] is " +
           std::to_string(HalfBitsToFloat(out[i])) + ", expected " +
           std::to_string(HalfBitsToFloat(expected)));
    }
    ++one_ulp;
  }
  for (std::size_t i = count; i < out.size(); ++i) {
    if (out[i] != sentinel) {
      Fail("write past count at " + std::to_string(i));
    }
  }
  return one_ulp == 0 ? std::string("bit-exact")
                      : "within 1 ulp; " + std::to_string(one_ulp) +
                            " elements differ by 1 ulp";
}

// ---------------------------------------------------------------------------
// ExpertCounts: counts[e] = number of (token, slot) pairs routed to e;
// negative ids are skipped.

enum class IdPattern { kRandom, kWithEmpty, kHot };

std::string ExpertCountsCase(std::uint32_t n_tokens, std::uint32_t n_experts,
                             std::uint32_t k, IdPattern pattern,
                             std::uint32_t seed) {
  Rng rng(seed);
  std::vector<std::int32_t> ids(static_cast<std::size_t>(n_tokens) * k);
  std::vector<std::int32_t> experts(n_experts);
  for (std::size_t t = 0; t < n_tokens; ++t) {
    std::iota(experts.begin(), experts.end(), 0);
    for (std::size_t j = 0; j < k; ++j) {
      // Distinct experts per token, as top-k selects them.
      const std::size_t pick =
          j + rng.Below(static_cast<std::uint32_t>(n_experts - j));
      std::swap(experts[j], experts[pick]);
      std::int32_t id = experts[j];
      if (pattern == IdPattern::kHot) {
        id = static_cast<std::int32_t>(j);
      } else if (pattern == IdPattern::kWithEmpty && (t * k + j) % 7 == 3) {
        id = -1;
      }
      ids[t * k + j] = id;
    }
  }
  std::vector<std::uint32_t> expected(n_experts + kGuard, 0);
  std::fill(expected.begin() + n_experts, expected.end(), kSentinelBits);
  for (const std::int32_t id : ids) {
    if (id >= 0) {
      ++expected[static_cast<std::size_t>(id)];
    }
  }
  HipBuffer<std::int32_t> d_ids(ids.size());
  HipBuffer<std::uint32_t> d_counts(n_experts + kGuard);
  ToDevice(&d_ids, ids);
  // Stale counts: the launcher must clear them first.
  ToDevice(&d_counts,
           std::vector<std::uint32_t>(n_experts + kGuard, kSentinelBits));
  q::ExpertCounts(d_ids.get(), d_counts.get(), n_tokens, n_experts, k, nullptr);
  Sync("ExpertCounts");
  ExpectSameBytes(FromDevice(&d_counts, expected.size()), expected,
                  "expert counts");
  return {};
}

// ---------------------------------------------------------------------------
// ConvertBf16ToF16InPlace: exact for F16 normal magnitudes. The oracle
// rebuilds the F16 bits from the BF16 fields (no host conversion intrinsic).

/// Round-to-nearest-even F16 bits of a BF16 value; `subnormal` is set when
/// the result is an F16 subnormal or underflows to zero from a nonzero value.
std::uint16_t Bf16ToHalfBits(std::uint16_t b, bool* subnormal) {
  *subnormal = false;
  const auto sign = static_cast<std::uint16_t>(b & 0x8000U);
  const std::uint32_t e = (b >> 7) & 0xFFU;
  const std::uint32_t m = b & 0x7FU;
  if (e == 0xFFU) {
    return static_cast<std::uint16_t>(sign | 0x7C00U | (m != 0 ? 0x200U : 0U));
  }
  if (e == 0 && m == 0) {
    return sign;
  }
  const int unbiased = static_cast<int>(e) - 127;
  if (unbiased > 15) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);  // overflow to inf
  }
  if (unbiased >= -14 && e != 0) {
    return static_cast<std::uint16_t>(
        sign | (static_cast<std::uint32_t>(unbiased + 15) << 10) | (m << 3));
  }
  *subnormal = true;
  if (e == 0) {
    return sign;  // BF16 subnormal: far below the F16 range
  }
  // value = (128 + m) * 2^(unbiased - 7) = units * 2^-24 with
  // units = (128 + m) * 2^(unbiased + 17), rounded to nearest even.
  const std::uint32_t full = 128U + m;
  const int shift = -(unbiased + 17);
  std::uint32_t units = 0;
  if (shift <= 0) {
    units = full << static_cast<unsigned>(-shift);
  } else if (shift < 32) {
    units = full >> static_cast<unsigned>(shift);
    const std::uint32_t rest =
        full & ((1U << static_cast<unsigned>(shift)) - 1);
    const std::uint32_t half = 1U << static_cast<unsigned>(shift - 1);
    if (rest > half || (rest == half && (units & 1U) != 0)) {
      ++units;
    }
  }
  return static_cast<std::uint16_t>(sign | units);
}

std::string ConvertBf16Case(std::size_t count, std::size_t off,
                            std::uint32_t seed) {
  Rng rng(seed);
  const auto sentinel = static_cast<std::uint16_t>(0xBEEFU);
  std::vector<std::uint16_t> data(off + count + kGuard, sentinel);
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t sign = rng.Next() & 0x8000U;
    // Mostly the F16 normal range, some subnormal, overflow and tiny values.
    const std::uint32_t pick = rng.Below(16);
    int unbiased = static_cast<int>(rng.Below(30)) - 14;
    if (pick == 0) {
      unbiased = -15 - static_cast<int>(rng.Below(12));
    } else if (pick == 1) {
      unbiased = 16 + static_cast<int>(rng.Below(40));
    } else if (pick == 2) {
      unbiased = -40 - static_cast<int>(rng.Below(60));
    }
    const auto e = static_cast<std::uint32_t>(unbiased + 127);
    data[off + i] =
        static_cast<std::uint16_t>(sign | (e << 7) | (rng.Next() & 0x7FU));
  }
  // Specials: +-0, +-inf, NaN, the largest BF16 below 65504, 65536,
  // the smallest F16 normal and the F16 subnormal boundary.
  constexpr std::uint16_t kSpecials[] = {
      0x0000U, 0x8000U, 0x7F80U, 0xFF80U, 0x7FC0U, 0x477FU, 0xC77FU, 0x4780U,
      0xC780U, 0x3880U, 0xB880U, 0x3800U, 0x3300U, 0x3280U, 0x0001U};
  for (std::size_t i = 0; i < std::size(kSpecials) && i < count; ++i) {
    data[off + i] = kSpecials[i];
  }
  HipBuffer<std::uint16_t> d_data(data.size());
  ToDevice(&d_data, data);
  q::ConvertBf16ToF16InPlace(d_data.get() + off, count, nullptr);
  Sync("ConvertBf16ToF16InPlace");
  const auto out = FromDevice(&d_data, data.size());
  std::size_t flushed = 0;
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (i < off || i >= off + count) {
      if (out[i] != sentinel) {
        Fail("write outside the range at " + std::to_string(i));
      }
      continue;
    }
    const std::uint16_t b = data[i];
    bool subnormal = false;
    const std::uint16_t expected = Bf16ToHalfBits(b, &subnormal);
    const bool nan = ((b >> 7) & 0xFFU) == 0xFFU && (b & 0x7FU) != 0;
    if (nan) {
      if ((out[i] & 0x7C00U) != 0x7C00U || (out[i] & 0x3FFU) == 0) {
        Fail("NaN at " + std::to_string(i) + " did not stay NaN");
      }
      continue;
    }
    if (out[i] == expected) {
      continue;
    }
    // Outside the normal range the contract promises no exactness; accept
    // a flush to signed zero there.
    if (subnormal && out[i] == (b & 0x8000U)) {
      ++flushed;
      continue;
    }
    Fail("element " + std::to_string(i - off) + " (bf16 " + std::to_string(b) +
         ") became " + std::to_string(out[i]) + ", expected " +
         std::to_string(expected));
  }
  return flushed == 0 ? std::string()
                      : std::to_string(flushed) +
                            " F16-subnormal values flushed to zero";
}

// ---------------------------------------------------------------------------
// MaskDraftLogits: logits[i] = -inf where table[i] < 0, else unchanged.

std::string MaskDraftLogitsCase(std::uint32_t n, std::size_t off,
                                std::uint32_t seed) {
  Rng rng(seed);
  const auto logits = Guarded(off, n, &rng, -20.0F, 20.0F);
  std::vector<std::int32_t> table(n);
  for (std::uint32_t i = 0; i < n; ++i) {
    const std::uint32_t pick = rng.Below(10);
    table[i] = pick < 3   ? -1
               : pick < 4 ? -static_cast<std::int32_t>(rng.Below(1000)) - 2
                          : static_cast<std::int32_t>(rng.Below(200000));
  }
  std::vector<float> expected = logits;
  for (std::uint32_t i = 0; i < n; ++i) {
    if (table[i] < 0) {
      expected[off + i] = -INFINITY;
    }
  }
  HipBuffer<float> d_logits(logits.size());
  HipBuffer<std::int32_t> d_table(n);
  ToDevice(&d_logits, logits);
  ToDevice(&d_table, table);
  q::MaskDraftLogits(d_logits.get() + off, d_table.get(), n, nullptr);
  Sync("MaskDraftLogits");
  ExpectSameBytes(FromDevice(&d_logits, logits.size()), expected, "logits");
  return {};
}

// ---------------------------------------------------------------------------
// GatherDraftLogits: logits[prefix + i] = table[i] < 0 ? -inf :
// logits[table[i]] with every read before any write (in place).

std::string GatherDraftLogitsCase(std::uint32_t vocab, std::uint32_t prefix,
                                  std::uint32_t n, std::uint32_t seed) {
  Rng rng(seed);
  const auto logits = Guarded(0, vocab, &rng, -20.0F, 20.0F);
  std::vector<std::int32_t> table(n);
  for (std::uint32_t i = 0; i < n; ++i) {
    const std::uint32_t pick = rng.Below(8);
    if (pick == 0) {
      table[i] = -1;
    } else if (pick < 4) {
      // Sources inside the rows being overwritten.
      table[i] = static_cast<std::int32_t>(prefix + rng.Below(n));
    } else {
      table[i] = static_cast<std::int32_t>(rng.Below(vocab));
    }
  }
  std::vector<float> expected = logits;
  for (std::uint32_t i = 0; i < n; ++i) {
    expected[prefix + i] =
        table[i] < 0 ? -INFINITY : logits[static_cast<std::size_t>(table[i])];
  }
  HipBuffer<float> d_logits(logits.size());
  HipBuffer<std::int32_t> d_table(n);
  ToDevice(&d_logits, logits);
  ToDevice(&d_table, table);
  q::GatherDraftLogits(d_logits.get(), d_table.get(), prefix, n, nullptr);
  Sync("GatherDraftLogits");
  ExpectSameBytes(FromDevice(&d_logits, logits.size()), expected, "logits");
  return {};
}

// ---------------------------------------------------------------------------
// MtpHidden: dst[t] = *row < 0 ? alt[t] : base[*row + t]. Vector path when
// base, alt and dst are 16-byte aligned and width % 4 == 0; else scalar.

std::string MtpHiddenCase(std::uint32_t n_tokens, std::uint32_t width,
                          std::int32_t row, std::size_t base_off,
                          std::size_t alt_off, std::size_t dst_off,
                          std::uint32_t seed) {
  Rng rng(seed);
  const std::size_t base_rows =
      (row < 0 ? 0 : static_cast<std::size_t>(row)) + n_tokens + 1;
  const std::size_t span = static_cast<std::size_t>(n_tokens) * width;
  const auto base = Guarded(base_off, base_rows * width, &rng, -5.0F, 5.0F);
  const auto alt = Guarded(alt_off, span, &rng, -5.0F, 5.0F);
  const std::vector<float> dst(dst_off + span + kGuard, Sentinel());
  std::vector<float> expected = dst;
  for (std::size_t t = 0; t < n_tokens; ++t) {
    for (std::size_t i = 0; i < width; ++i) {
      expected[dst_off + t * width + i] =
          row < 0 ? alt[alt_off + t * width + i]
                  : base[base_off +
                         (static_cast<std::size_t>(row) + t) * width + i];
    }
  }
  HipBuffer<float> d_base(base.size());
  HipBuffer<float> d_alt(alt.size());
  HipBuffer<float> d_dst(dst.size());
  HipBuffer<std::int32_t> d_row(1);
  ToDevice(&d_base, base);
  ToDevice(&d_alt, alt);
  ToDevice(&d_dst, dst);
  ToDevice(&d_row, std::vector<std::int32_t>{row});
  q::MtpHidden(d_base.get() + base_off, d_alt.get() + alt_off, d_row.get(),
               d_dst.get() + dst_off, n_tokens, width, nullptr);
  Sync("MtpHidden");
  ExpectSameBytes(FromDevice(&d_dst, dst.size()), expected, "hidden rows");
  ExpectSameBytes(FromDevice(&d_base, base.size()), base, "base input");
  ExpectSameBytes(FromDevice(&d_alt, alt.size()), alt, "alt input");
  return {};
}

// ---------------------------------------------------------------------------
// MtpAddEmbedding: residual[t][s][i] += embedding[t][i] (one add, exact).
// Vector path when both are 16-byte aligned and hidden % 4 == 0.

std::string MtpAddEmbeddingCase(std::uint32_t n_tokens, std::uint32_t hidden,
                                std::uint32_t streams, std::size_t emb_off,
                                std::size_t res_off, std::uint32_t seed) {
  Rng rng(seed);
  const std::size_t narrow = static_cast<std::size_t>(n_tokens) * hidden;
  const std::size_t wide = narrow * streams;
  const auto embedding = Guarded(emb_off, narrow, &rng, -3.0F, 3.0F);
  const auto residual = Guarded(res_off, wide, &rng, -30.0F, 30.0F);
  std::vector<float> expected = residual;
  for (std::size_t t = 0; t < n_tokens; ++t) {
    for (std::size_t s = 0; s < streams; ++s) {
      for (std::size_t i = 0; i < hidden; ++i) {
        float& r = expected[res_off + (t * streams + s) * hidden + i];
        r = r + embedding[emb_off + t * hidden + i];
      }
    }
  }
  HipBuffer<float> d_emb(embedding.size());
  HipBuffer<float> d_res(residual.size());
  ToDevice(&d_emb, embedding);
  ToDevice(&d_res, residual);
  q::MtpAddEmbedding(d_emb.get() + emb_off, d_res.get() + res_off, n_tokens,
                     hidden, streams, nullptr);
  Sync("MtpAddEmbedding");
  ExpectSameBytes(FromDevice(&d_res, residual.size()), expected, "residual");
  ExpectSameBytes(FromDevice(&d_emb, embedding.size()), embedding,
                  "embedding input");
  return {};
}

// ---------------------------------------------------------------------------
// HistoryPrefix: destination = the last `history_rows` rows of
// [history ; in[0 .. tokens)] (in rows `stride` apart), history unchanged.

std::string HistoryPrefixCase(std::uint32_t tokens, std::uint32_t channels,
                              std::uint32_t stride, std::uint32_t history_rows,
                              std::uint32_t seed) {
  Rng rng(seed);
  const std::size_t in_count =
      static_cast<std::size_t>(std::max<std::uint32_t>(tokens, 1)) * stride;
  const std::size_t hist_count =
      static_cast<std::size_t>(history_rows) * channels;
  const auto in = Guarded(0, in_count, &rng, -1.0F, 1.0F);
  const auto history = Guarded(0, hist_count, &rng, 2.0F, 3.0F);
  const std::vector<float> destination(hist_count + kGuard, Sentinel());
  std::vector<float> expected = destination;
  for (std::size_t j = 0; j < history_rows; ++j) {
    const std::size_t src = tokens + j;
    for (std::size_t c = 0; c < channels; ++c) {
      expected[j * channels + c] = src < history_rows
                                       ? history[src * channels + c]
                                       : in[(src - history_rows) * stride + c];
    }
  }
  HipBuffer<float> d_in(in.size());
  HipBuffer<float> d_history(history.size());
  HipBuffer<float> d_destination(destination.size());
  ToDevice(&d_in, in);
  ToDevice(&d_history, history);
  ToDevice(&d_destination, destination);
  q::HistoryPrefix(d_in.get(), stride, d_history.get(), d_destination.get(),
                   tokens, channels, history_rows, nullptr);
  Sync("HistoryPrefix");
  ExpectSameBytes(FromDevice(&d_destination, destination.size()), expected,
                  "history prefix");
  ExpectSameBytes(FromDevice(&d_history, history.size()), history,
                  "live history");
  ExpectSameBytes(FromDevice(&d_in, in.size()), in, "input rows");
  return {};
}

// ---------------------------------------------------------------------------
// EmbedTokens: res[t][s] = row tokens[t] of the table, for every stream,
// over the F32, F16, BF16 and Q8_0 tables the kernel reads.

const char* TypeName(q::WeightType type) {
  switch (type) {
    case q::WeightType::kF32:
      return "F32";
    case q::WeightType::kF16:
      return "F16";
    case q::WeightType::kBF16:
      return "BF16";
    case q::WeightType::kQ8_0:
      return "Q8_0";
    default:
      return "other";
  }
}

std::string EmbedTokensCase(q::WeightType type, std::uint32_t n_tokens,
                            std::uint32_t hidden, std::uint32_t streams,
                            std::uint32_t seed) {
  constexpr std::uint32_t kVocab = 64;
  Rng rng(seed);
  std::vector<std::uint8_t> table;
  // Expected row values, built from the same bytes the kernel reads.
  std::vector<float> rows(static_cast<std::size_t>(kVocab) * hidden);
  auto append = [&table](const void* bytes, std::size_t size) {
    const auto* p = static_cast<const std::uint8_t*>(bytes);
    table.insert(table.end(), p, p + size);
  };
  for (std::size_t v = 0; v < kVocab; ++v) {
    for (std::size_t i = 0; i < hidden; ++i) {
      float& expected = rows[v * hidden + i];
      switch (type) {
        case q::WeightType::kF32: {
          const float value = rng.Uniform(-4.0F, 4.0F);
          append(&value, sizeof(value));
          expected = value;
          break;
        }
        case q::WeightType::kF16: {
          const auto bits = static_cast<std::uint16_t>(
              (rng.Next() & 0x8000U) | ((1U + rng.Below(30)) << 10) |
              (rng.Next() & 0x3FFU));
          append(&bits, sizeof(bits));
          expected = HalfBitsToFloat(bits);
          break;
        }
        case q::WeightType::kBF16: {
          const auto bits = static_cast<std::uint16_t>(
              (rng.Next() & 0x8000U) | ((100U + rng.Below(50)) << 7) |
              (rng.Next() & 0x7FU));
          append(&bits, sizeof(bits));
          expected =
              std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
          break;
        }
        case q::WeightType::kQ8_0: {
          // One block per 32 elements: an F16 scale, then 32 int8 codes.
          if (i % 32 == 0) {
            const auto scale = static_cast<std::uint16_t>(
                ((5U + rng.Below(8)) << 10) | (rng.Next() & 0x3FFU));
            append(&scale, sizeof(scale));
            for (std::size_t j = 0; j < 32; ++j) {
              const auto code = static_cast<std::uint8_t>(rng.Next());
              append(&code, 1);
            }
          }
          const std::size_t block = table.size() - 34;
          std::uint16_t scale = 0;
          std::memcpy(&scale, table.data() + block, sizeof(scale));
          const auto code = static_cast<std::int8_t>(table[block + 2 + i % 32]);
          // An 11-bit scale times an 8-bit code is exact in F32.
          expected = HalfBitsToFloat(scale) * static_cast<float>(code);
          break;
        }
        default:
          Fail("unsupported embedding type");
      }
    }
  }
  std::vector<std::int32_t> tokens(n_tokens);
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    tokens[t] = static_cast<std::int32_t>(rng.Below(kVocab));
  }
  tokens[0] = static_cast<std::int32_t>(kVocab - 1);
  if (n_tokens > 2) {
    tokens[1] = 0;
    tokens[2] = tokens[0];  // a repeated token
  }
  const std::size_t wide =
      static_cast<std::size_t>(n_tokens) * streams * hidden;
  std::vector<float> expected(wide + kGuard, Sentinel());
  for (std::size_t t = 0; t < n_tokens; ++t) {
    for (std::size_t s = 0; s < streams; ++s) {
      std::copy_n(
          rows.begin() + static_cast<std::ptrdiff_t>(
                             static_cast<std::size_t>(tokens[t]) * hidden),
          hidden,
          expected.begin() +
              static_cast<std::ptrdiff_t>((t * streams + s) * hidden));
    }
  }
  HipBuffer<std::uint8_t> d_table(table.size());
  HipBuffer<std::int32_t> d_tokens(n_tokens);
  HipBuffer<float> d_res(expected.size());
  ToDevice(&d_table, table);
  ToDevice(&d_tokens, tokens);
  ToDevice(&d_res, std::vector<float>(expected.size(), Sentinel()));
  q::EmbedTokens(d_table.get(), type, d_tokens.get(), d_res.get(), n_tokens,
                 hidden, streams, nullptr);
  Sync("EmbedTokens");
  ExpectSameBytes(FromDevice(&d_res, expected.size()), expected,
                  "embedded rows");
  return {};
}

// ---------------------------------------------------------------------------

class Runner {
public:
  void Run(const std::string& name, const std::function<std::string()>& body) {
    try {
      const std::string note = body();
      std::cout << name << ": passed" << (note.empty() ? "" : " (" + note + ")")
                << '\n';
    } catch (const std::exception& error) {
      std::cerr << name << ": FAILED: " << error.what() << '\n';
      ++failures_;
      // Clear a sticky launch error so later cases report their own state.
      (void)hipGetLastError();
    }
  }
  [[nodiscard]] int failures() const noexcept { return failures_; }

private:
  int failures_{0};
};

std::string Shape(std::initializer_list<std::size_t> dims) {
  std::string text;
  for (const std::size_t dim : dims) {
    text += (text.empty() ? "" : "x") + std::to_string(dim);
  }
  return text;
}

void RunPleInject(Runner* runner) {
  std::uint32_t seed = 0x1E1EC7U;
  for (const std::size_t count :
       {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4},
        std::size_t{5}, std::size_t{255}, std::size_t{256}, std::size_t{257},
        std::size_t{1023}, std::size_t{1025}}) {
    runner->Run("PleInject count " + std::to_string(count),
                [=] { return PleInjectCase(count, 0, 0, 0, seed); });
    runner->Run("PleInject count " + std::to_string(count) + " offsets 1/2/3",
                [=] { return PleInjectCase(count, 1, 2, 3, seed + 1); });
    seed += 7;
  }
  for (const std::uint32_t hidden : {kFnHidden, kQ4Hidden}) {
    for (const std::uint32_t tokens : kTokenCounts) {
      const std::size_t count =
          static_cast<std::size_t>(tokens) * kStreams * hidden;
      runner->Run(
          "PleInject tokens x hc_dim " + Shape({tokens, kStreams * hidden}),
          [=] { return PleInjectCase(count, 0, 0, 0, seed); });
      seed += 7;
    }
  }
  runner->Run("PleInject 9x8192 offsets 3/0/1", [=] {
    return PleInjectCase(std::size_t{9} * kStreams * kQ4Hidden, 3, 0, 1, seed);
  });
}

void RunPleGate(Runner* runner) {
  std::uint32_t seed = 0x6A7EU;
  for (const std::uint32_t hidden : {kFnHidden, kQ4Hidden}) {
    for (const std::uint32_t tokens : kTokenCounts) {
      runner->Run("PleGate " + Shape({tokens, kStreams, hidden}), [=] {
        return PleGateCase(tokens, hidden, kStreams, 0, seed);
      });
      seed += 11;
    }
  }
  runner->Run("PleGate ragged 1x1x33",
              [] { return PleGateCase(1, 33, 1, 0, 0x33U); });
  runner->Run("PleGate ragged 9x3x300 offset 1",
              [] { return PleGateCase(9, 300, 3, 1, 0x300U); });
  runner->Run("PleGate ragged 2x4x257 offset 3",
              [] { return PleGateCase(2, 257, 4, 3, 0x257U); });
  runner->Run("PleGate ragged 8x2x1",
              [] { return PleGateCase(8, 1, 2, 0, 0x1U); });
}

void RunSigmoidMulQ8(Runner* runner) {
  std::uint32_t seed = 0x5160U;
  for (const std::uint32_t width : {kFnQDim, kQ4QDim}) {
    for (const std::uint32_t tokens : kTokenCounts) {
      runner->Run("SigmoidMulQ8_1 " + Shape({tokens, width}),
                  [=] { return SigmoidMulQ8Case(tokens, width, seed); });
      seed += 13;
    }
  }
  // Widths that are not multiples of 512: qfn pads its rows, the fused
  // route does not, so rows are compared block by block.
  runner->Run("SigmoidMulQ8_1 1x32",
              [] { return SigmoidMulQ8Case(1, 32, 0x32U); });
  runner->Run("SigmoidMulQ8_1 3x96",
              [] { return SigmoidMulQ8Case(3, 96, 0x96U); });
  runner->Run("SigmoidMulQ8_1 9x544",
              [] { return SigmoidMulQ8Case(9, 544, 0x544U); });
  runner->Run("SigmoidMulQ8_1 rejects count % 32 != 0 and 0",
              SigmoidMulQ8RejectCase);
}

void RunSwigluQ8Tiled(Runner* runner) {
  // QuantizeQ8Tiled picks its vector kernel at rows * k >= 4096, so both
  // separate kernels are covered.
  struct Case {
    std::size_t rows;
    std::size_t k;
  };
  constexpr Case kCases[] = {
      {1, 32},           {1, kFnExpertFf},  {5, 96},
      {17, 96},          {8, kQ4ExpertFf},  {9, kFnExpertFf},
      {33, kFnExpertFf}, {33, kQ4ExpertFf}, {130, kQ4ExpertFf}};
  std::uint32_t seed = 0x5016U;
  for (const Case c : kCases) {
    runner->Run("SwigluQ8Tiled " + Shape({c.rows, c.k}) +
                    (c.rows * c.k >= 4096 ? " (vs vec4 quantize)"
                                          : " (vs scalar quantize)"),
                [=] { return SwigluQ8TiledCase(c.rows, c.k, seed); });
    seed += 17;
  }
  runner->Run("SwigluQ8Tiled rejects k % 32 != 0", SwigluQ8TiledRejectCase);
}

void RunSwigluHalf(Runner* runner) {
  std::uint32_t seed = 0x4A1FU;
  for (const std::size_t count :
       {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4},
        std::size_t{5}, std::size_t{7}, std::size_t{1027},
        std::size_t{kFnExpertFf}, std::size_t{9} * kQ4ExpertFf,
        std::size_t{33} * kFnExpertFf, std::size_t{33} * kQ4ExpertFf + 3}) {
    runner->Run("SwigluHalf count " + std::to_string(count) +
                    (count % 4 != 0 ? " (vector + tail)" : " (vector)"),
                [=] { return SwigluHalfCase(count, seed); });
    seed += 19;
  }
}

void RunExpertCounts(Runner* runner) {
  struct Case {
    std::uint32_t tokens;
    std::uint32_t experts;
    std::uint32_t k;
    IdPattern pattern;
    const char* label;
  };
  const Case cases[] = {
      {1, kFnExperts, kFnTopK, IdPattern::kRandom, "random"},
      {8, kFnExperts, kFnTopK, IdPattern::kRandom, "random"},
      {33, kFnExperts, kFnTopK, IdPattern::kRandom, "random"},
      {9, kFnExperts, kFnTopK, IdPattern::kWithEmpty, "with -1 slots"},
      {1, kQ4Experts, kQ4TopK, IdPattern::kRandom, "random"},
      {9, kQ4Experts, kQ4TopK, IdPattern::kRandom, "random"},
      {33, kQ4Experts, kQ4TopK, IdPattern::kWithEmpty, "with -1 slots"},
      {33, kQ4Experts, kQ4TopK, IdPattern::kHot, "all tokens on the same k"},
      {5, 7, 3, IdPattern::kRandom, "random"},
  };
  std::uint32_t seed = 0xEC0U;
  for (const Case& c : cases) {
    runner->Run(
        "ExpertCounts " + Shape({c.tokens, c.experts, c.k}) + " " + c.label,
        [=] {
          return ExpertCountsCase(c.tokens, c.experts, c.k, c.pattern, seed);
        });
    seed += 23;
  }
}

void RunConvertBf16(Runner* runner) {
  std::uint32_t seed = 0xBF16U;
  for (const std::size_t count :
       {std::size_t{1}, std::size_t{7}, std::size_t{256}, std::size_t{257},
        std::size_t{3} * kFnHidden + 5}) {
    for (const std::size_t off : {std::size_t{0}, std::size_t{1}}) {
      runner->Run("ConvertBf16ToF16InPlace count " + std::to_string(count) +
                      " offset " + std::to_string(off),
                  [=] { return ConvertBf16Case(count, off, seed); });
      seed += 29;
    }
  }
}

void RunDraftLogits(Runner* runner) {
  std::uint32_t seed = 0xD4AFU;
  for (const std::uint32_t n : {1U, 7U, 256U, 257U, 1024U, 1500U}) {
    for (const std::size_t off : {std::size_t{0}, std::size_t{37}}) {
      runner->Run("MaskDraftLogits n " + std::to_string(n) + " offset " +
                      std::to_string(off),
                  [=] { return MaskDraftLogitsCase(n, off, seed); });
      seed += 31;
    }
  }
  struct Case {
    std::uint32_t vocab;
    std::uint32_t prefix;
    std::uint32_t n;
  };
  constexpr Case kCases[] = {{4096, 0, 1024},
                             {4096, 37, 1024},
                             {2048, 1000, 7},
                             {64, 3, 1},
                             {1500, 476, 1024}};
  for (const Case c : kCases) {
    runner->Run(
        "GatherDraftLogits vocab " + std::to_string(c.vocab) + " prefix " +
            std::to_string(c.prefix) + " n " + std::to_string(c.n),
        [=] { return GatherDraftLogitsCase(c.vocab, c.prefix, c.n, seed); });
    seed += 31;
  }
}

void RunMtp(Runner* runner) {
  std::uint32_t seed = 0x3779U;
  for (const std::uint32_t width :
       {kFnHidden, kQ4Hidden, kStreams * kFnHidden}) {
    for (const std::uint32_t tokens : kTokenCounts) {
      for (const std::int32_t row : {-1, 0, 5}) {
        runner->Run(
            "MtpHidden vec4 " + Shape({tokens, width}) + " row " +
                std::to_string(row),
            [=] { return MtpHiddenCase(tokens, width, row, 0, 0, 0, seed); });
        seed += 37;
      }
    }
  }
  runner->Run("MtpHidden scalar (width 33) 9x33 row -1",
              [] { return MtpHiddenCase(9, 33, -1, 0, 0, 0, 0x33U); });
  runner->Run("MtpHidden scalar (width 2562) 8x2562 row 3",
              [] { return MtpHiddenCase(8, 2562, 3, 0, 0, 0, 0x2562U); });
  runner->Run("MtpHidden scalar (dst offset 1) 33x2560 row 2",
              [] { return MtpHiddenCase(33, kFnHidden, 2, 0, 0, 1, 0x1U); });
  runner->Run("MtpHidden scalar (base offset 2) 1x2048 row 0",
              [] { return MtpHiddenCase(1, kQ4Hidden, 0, 2, 0, 0, 0x2U); });
  runner->Run("MtpHidden scalar (alt offset 3) 9x2048 row -1",
              [] { return MtpHiddenCase(9, kQ4Hidden, -1, 0, 3, 0, 0x3U); });

  for (const std::uint32_t hidden : {kFnHidden, kQ4Hidden}) {
    for (const std::uint32_t tokens : kTokenCounts) {
      runner->Run(
          "MtpAddEmbedding vec4 " + Shape({tokens, kStreams, hidden}), [=] {
            return MtpAddEmbeddingCase(tokens, hidden, kStreams, 0, 0, seed);
          });
      seed += 41;
    }
  }
  runner->Run("MtpAddEmbedding scalar (hidden 33) 9x3x33",
              [] { return MtpAddEmbeddingCase(9, 33, 3, 0, 0, 0xA33U); });
  runner->Run("MtpAddEmbedding scalar (residual offset 1) 8x4x2560", [] {
    return MtpAddEmbeddingCase(8, kFnHidden, kStreams, 0, 1, 0xA01U);
  });
  runner->Run("MtpAddEmbedding scalar (embedding offset 2) 1x4x2048", [] {
    return MtpAddEmbeddingCase(1, kQ4Hidden, kStreams, 2, 0, 0xA02U);
  });
}

void RunHistoryPrefix(Runner* runner) {
  std::uint32_t seed = 0x4157U;
  for (const std::uint32_t hidden : {kFnHidden, kQ4Hidden}) {
    const std::uint32_t hc_dim = kStreams * hidden;
    for (const std::uint32_t tokens : {0U, 1U, 8U, 9U, 33U}) {
      runner->Run("HistoryPrefix tokens " + std::to_string(tokens) +
                      " channels " + std::to_string(hc_dim) + " history 9",
                  [=] {
                    return HistoryPrefixCase(tokens, hc_dim, hc_dim,
                                             kPleHistory, seed);
                  });
      seed += 43;
    }
  }
  runner->Run("HistoryPrefix ragged tokens 4 channels 33 stride 40",
              [] { return HistoryPrefixCase(4, 33, 40, kPleHistory, 0x40U); });
  runner->Run("HistoryPrefix ragged tokens 12 channels 33 stride 40",
              [] { return HistoryPrefixCase(12, 33, 40, kPleHistory, 0x41U); });
  runner->Run("HistoryPrefix ragged tokens 0 channels 5 history 1",
              [] { return HistoryPrefixCase(0, 5, 5, 1, 0x42U); });
  runner->Run("HistoryPrefix ragged tokens 2 channels 5 history 1",
              [] { return HistoryPrefixCase(2, 5, 7, 1, 0x43U); });
}

void RunEmbedTokens(Runner* runner) {
  std::uint32_t seed = 0xE3BDU;
  for (const q::WeightType type :
       {q::WeightType::kF32, q::WeightType::kF16, q::WeightType::kBF16,
        q::WeightType::kQ8_0}) {
    struct Case {
      std::uint32_t tokens;
      std::uint32_t hidden;
      std::uint32_t streams;
    };
    const bool q8 = type == q::WeightType::kQ8_0;
    // Q8_0 rows hold whole 32-element blocks; the others take any width.
    const Case cases[] = {{1, kFnHidden, kStreams},
                          {9, kQ4Hidden, kStreams},
                          {33, kFnHidden, kStreams},
                          {8, q8 ? 96U : 33U, q8 ? 1U : 3U}};
    for (const Case c : cases) {
      runner->Run(std::string("EmbedTokens ") + TypeName(type) + " " +
                      Shape({c.tokens, c.streams, c.hidden}),
                  [=] {
                    return EmbedTokensCase(type, c.tokens, c.hidden, c.streams,
                                           seed);
                  });
      seed += 47;
    }
  }
}

}  // namespace

int main() {
  try {
    Runner runner;
    RunPleInject(&runner);
    RunPleGate(&runner);
    RunSigmoidMulQ8(&runner);
    RunSwigluQ8Tiled(&runner);
    RunSwigluHalf(&runner);
    RunExpertCounts(&runner);
    RunConvertBf16(&runner);
    RunDraftLogits(&runner);
    RunMtp(&runner);
    RunHistoryPrefix(&runner);
    RunEmbedTokens(&runner);
    if (runner.failures() != 0) {
      std::cerr << runner.failures() << " glue operator cases failed\n";
      return 1;
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
