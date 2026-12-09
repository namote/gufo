#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/ggml_gemm.hpp"
#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/kernels/rocm/moe/group.hpp"
#include "src/kernels/rocm/moe/half.hpp"
#include "src/kernels/rocm/moe/shape.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "tests/core/quant/q8_reference.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

namespace ggml = gufo::hip::ggml;
bool Project(q::WeightType type, const void* w, const void* x, const int* ids,
             float* out, unsigned rows, unsigned k, unsigned tokens,
             unsigned experts, unsigned used, const void* other = nullptr,
             float* second = nullptr, ggml::Input input = ggml::Input::kF32) {
  return ggml::ProjectIndexed(
      static_cast<gufo::core::GgmlType>(type), w, other, x, out, second, rows,
      k, ggml::ExpertRows(tokens, experts, used, ids), input, nullptr);
}

// The stored half weights and half activations enter each WMMA product.
// Account for F32 accumulation plus the final F16 conversion in the epilogue.
gufo::test::Q8Reference HalfDot(q::WeightType fmt,
                                const std::vector<uint8_t>& bytes, size_t row,
                                std::span<const __half> x,
                                std::vector<float>& w) {
  const auto type = static_cast<gufo::core::GgmlType>(fmt);
  const auto stride = gufo::quant::QuantizedRowBytes(type, x.size());
  gufo::quant::Dequantize(type, bytes.data() + row * stride, w.data(),
                          x.size());
  float dot = 0;
  double mag = 0;
  for (size_t j = 0; j < x.size(); ++j) {
    const float a = __half2float(x[j]), b = __half2float(__float2half(w[j]));
    dot = std::fma(a, b, dot);
    mag += std::abs(double(a) * b);
  }
  return {dot, (8 + x.size()) * std::numeric_limits<float>::epsilon() * mag};
}
bool HalfCovers(gufo::test::Q8Reference ref, __half h) {
  ref.error += (std::abs(ref.value) + ref.error) * 0x1p-11 + 0x1p-25;
  return ref.Covers(__half2float(h));
}

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

float Uniform(std::uint32_t* state, float scale) {
  return scale *
         static_cast<float>(static_cast<int>(NextRandom(state) & 0xFFFFU) -
                            32768) /
         32768.0F;
}

template<typename T>
T* Upload(const std::vector<T>& host, std::size_t extra_bytes = 0) {
  T* device = nullptr;
  CheckHip(hipMalloc(&device, host.size() * sizeof(T) + extra_bytes + 4096),
           "hipMalloc");
  CheckHip(hipMemcpy(device, host.data(), host.size() * sizeof(T),
                     hipMemcpyHostToDevice),
           "upload");
  return device;
}

template<typename T>
std::vector<T> Download(const T* device, std::size_t count) {
  std::vector<T> host(count);
  CheckHip(
      hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost),
      "download");
  return host;
}

/// Packed expert weights plus their dequantized values [e][m][k].
struct Experts {
  std::vector<std::uint8_t> packed;
  std::vector<float> values;
};

/// Random Q4_K blocks with the real 6-bit scale/min packing.
Experts MakeQ4K(std::size_t e, std::size_t m, std::size_t k,
                std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 256);
  w.packed.resize(blocks * 144);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * 144;
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    const __half dmin = __float2half(Uniform(&seed, 0.01F) + 0.015F);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &dmin, 2);
    std::uint8_t sc[8];
    std::uint8_t mn[8];
    for (int i = 0; i < 8; ++i) {
      sc[i] = static_cast<std::uint8_t>(NextRandom(&seed) % 64);
      mn[i] = static_cast<std::uint8_t>(NextRandom(&seed) % 64);
    }
    std::uint8_t* scales = blk + 4;
    for (int i = 0; i < 4; ++i) {
      scales[i] = static_cast<std::uint8_t>(sc[i] | ((sc[i + 4] >> 4) << 6));
      scales[i + 4] =
          static_cast<std::uint8_t>(mn[i] | ((mn[i + 4] >> 4) << 6));
      scales[i + 8] = static_cast<std::uint8_t>((sc[i + 4] & 0xF) |
                                                ((mn[i + 4] & 0xF) << 4));
    }
    std::uint8_t* qs = blk + 16;
    for (int i = 0; i < 128; ++i) {
      qs[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    }
    const float df = __half2float(d);
    const float mf = __half2float(dmin);
    for (int j = 0; j < 256; ++j) {
      const int sb32 = j / 32;
      const int base = (sb32 / 2) * 32 + (j % 32);
      const int shift = 4 * (sb32 & 1);
      const int code = (qs[base] >> shift) & 0xF;
      w.values[b * 256 + j] =
          df * static_cast<float>(sc[sb32]) * static_cast<float>(code) -
          mf * static_cast<float>(mn[sb32]);
    }
  }
  return w;
}

/// Random Q5_K blocks: the Q4_K header, 32 high-bit bytes, 128 nibble bytes.
Experts MakeQ5K(std::size_t e, std::size_t m, std::size_t k,
                std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 256);
  w.packed.resize(blocks * 176);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * 176;
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    const __half dmin = __float2half(Uniform(&seed, 0.01F) + 0.015F);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &dmin, 2);
    std::uint8_t sc[8];
    std::uint8_t mn[8];
    for (int i = 0; i < 8; ++i) {
      sc[i] = static_cast<std::uint8_t>(NextRandom(&seed) % 64);
      mn[i] = static_cast<std::uint8_t>(NextRandom(&seed) % 64);
    }
    std::uint8_t* scales = blk + 4;
    for (int i = 0; i < 4; ++i) {
      scales[i] = static_cast<std::uint8_t>(sc[i] | ((sc[i + 4] >> 4) << 6));
      scales[i + 4] =
          static_cast<std::uint8_t>(mn[i] | ((mn[i + 4] >> 4) << 6));
      scales[i + 8] = static_cast<std::uint8_t>((sc[i + 4] & 0xF) |
                                                ((mn[i + 4] & 0xF) << 4));
    }
    std::uint8_t* qh = blk + 16;
    for (int i = 0; i < 32; ++i) {
      qh[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    }
    std::uint8_t* qs = blk + 48;
    for (int i = 0; i < 128; ++i) {
      qs[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    }
    const float df = __half2float(d);
    const float mf = __half2float(dmin);
    for (int j = 0; j < 256; ++j) {
      const int sb32 = j / 32;
      const int base = (sb32 / 2) * 32 + (j % 32);
      const int shift = 4 * (sb32 & 1);
      const int code =
          ((qs[base] >> shift) & 0xF) | (((qh[j % 32] >> sb32) & 1) << 4);
      w.values[b * 256 + j] =
          df * static_cast<float>(sc[sb32]) * static_cast<float>(code) -
          mf * static_cast<float>(mn[sb32]);
    }
  }
  return w;
}

/// Random Q5_1 blocks: d, m, 32 high bits, 16 packed low nibbles.
Experts MakeQ5_1(std::size_t e, std::size_t m, std::size_t k,
                 std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * 24);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * 24;
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    const __half mn = __float2half(Uniform(&seed, 0.5F));
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &mn, 2);
    const std::uint32_t qh = NextRandom(&seed);
    std::memcpy(blk + 4, &qh, 4);
    std::uint8_t* qs = blk + 8;
    for (int i = 0; i < 16; ++i) {
      qs[i] = static_cast<std::uint8_t>(NextRandom(&seed) & 0xFF);
    }
    const float df = __half2float(d);
    const float mf = __half2float(mn);
    for (int j = 0; j < 32; ++j) {
      const int low = j < 16 ? (qs[j] & 0xF) : (qs[j - 16] >> 4);
      const int code = low | (static_cast<int>((qh >> j) & 1U) << 4);
      w.values[b * 32 + j] = df * static_cast<float>(code) + mf;
    }
  }
  return w;
}

/// Q5_1 blocks quantized from Gaussian weights as llama.cpp's
/// quantize_row_q5_1 does (m = block minimum, d = (max - min) / 31), so the
/// dequantized values centre on zero like a model's weights.
Experts MakeQuantizedQ5_1(std::size_t e, std::size_t m, std::size_t k,
                          std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * 24);
  w.values.resize(e * m * k);
  constexpr float kTwoPi = 6.28318530717958647692F;
  for (std::size_t b = 0; b < blocks; ++b) {
    float x[32];
    for (float& v : x) {
      const float u1 =
          (static_cast<float>(NextRandom(&seed) >> 8) + 1.0F) / 16777217.0F;
      const float u2 = static_cast<float>(NextRandom(&seed) >> 8) / 16777216.0F;
      v = 0.02F * std::sqrt(-2.0F * std::log(u1)) * std::cos(kTwoPi * u2);
    }
    const float lo = *std::min_element(x, x + 32);
    const float hi = *std::max_element(x, x + 32);
    const float scale = (hi - lo) / 31.0F;
    const float inverse = scale != 0.0F ? 1.0F / scale : 0.0F;
    std::uint8_t* blk = w.packed.data() + b * 24;
    const __half d = __float2half(scale);
    const __half mn = __float2half(lo);
    std::memcpy(blk, &d, 2);
    std::memcpy(blk + 2, &mn, 2);
    std::uint32_t qh = 0;
    std::uint8_t* qs = blk + 8;
    int codes[32];
    for (int j = 0; j < 32; ++j) {
      codes[j] = std::min(31, static_cast<int>((x[j] - lo) * inverse + 0.5F));
      qh |= static_cast<std::uint32_t>(codes[j] >> 4) << j;
    }
    for (int j = 0; j < 16; ++j) {
      qs[j] = static_cast<std::uint8_t>((codes[j] & 0xF) |
                                        ((codes[j + 16] & 0xF) << 4));
    }
    std::memcpy(blk + 4, &qh, 4);
    const float df = __half2float(d);
    const float mf = __half2float(mn);
    for (int j = 0; j < 32; ++j) {
      w.values[b * 32 + j] = df * static_cast<float>(codes[j]) + mf;
    }
  }
  return w;
}

/// Random Q8_0 blocks: d and 32 signed codes.
Experts MakeQ8_0(std::size_t e, std::size_t m, std::size_t k,
                 std::uint32_t seed) {
  Experts w;
  const std::size_t blocks = e * m * (k / 32);
  w.packed.resize(blocks * 34);
  w.values.resize(e * m * k);
  for (std::size_t b = 0; b < blocks; ++b) {
    std::uint8_t* blk = w.packed.data() + b * 34;
    const __half d = __float2half(Uniform(&seed, 0.02F) + 0.03F);
    std::memcpy(blk, &d, 2);
    const float df = __half2float(d);
    for (int j = 0; j < 32; ++j) {
      const auto q = static_cast<std::int8_t>(NextRandom(&seed) & 0xFF);
      blk[2 + j] = static_cast<std::uint8_t>(q);
      w.values[b * 32 + j] = df * static_cast<float>(q);
    }
  }
  return w;
}

struct Result {
  double vs_indexed;
  double vs_ref;
  double indexed_vs_ref;
  double scale;
  double indexed_sq_error = 0.0;
  double ref_sq = 0.0;
};

const char* TypeName(q::WeightType type) {
  return type == q::WeightType::kQ4_K   ? "Q4_K"
         : type == q::WeightType::kQ5_K ? "Q5_K"
         : type == q::WeightType::kQ5_1 ? "Q5_1"
                                        : "Q8_0";
}

/// The routed down's staged activations (`StagedRows`): each 32-wide block
/// becomes its F32 scale amax / 127 times the rounded codes. The Q5_1
/// minimum multiplies the unquantized block sum.
std::vector<float> StagedActivations(const std::vector<float>& x) {
  std::vector<float> out(x.size());
  for (std::size_t b = 0; b < x.size(); b += 32) {
    float amax = 0.0F;
    for (std::size_t i = b; i < b + 32; ++i)
      amax = std::max(amax, std::abs(x[i]));
    const float d = amax / 127.0F;
    for (std::size_t i = b; i < b + 32; ++i)
      out[i] = amax == 0.0F ? 0.0F : d * std::round(x[i] / d);
  }
  return out;
}

/// Measures indexed and F16 projections against the F32 weight dot.
Result Run(q::WeightType type, std::size_t n_tokens, std::size_t used,
           std::size_t experts, std::size_t m, std::size_t k,
           std::uint32_t seed, std::uint32_t tile_rows = 48,
           float input_scale = 2.0F, bool device_buckets = false) {
  const Experts w =
      type == q::WeightType::kQ4_K   ? MakeQ4K(experts, m, k, seed)
      : type == q::WeightType::kQ5_K ? MakeQ5K(experts, m, k, seed)
      : type == q::WeightType::kQ5_1 ? MakeQ5_1(experts, m, k, seed)
                                     : MakeQ8_0(experts, m, k, seed);
  const std::size_t slots = n_tokens * used;
  // Skewed top-k without replacement: the low experts see most rows.
  std::vector<std::int32_t> ids(slots);
  std::uint32_t state = seed ^ 0x5A5A5A5AU;
  for (std::size_t t = 0; t < n_tokens; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < used) {
      const std::uint32_t r = NextRandom(&state);
      const auto e =
          static_cast<std::int32_t>((r % 3 == 0 ? r / 3 % 4 : r / 3) % experts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
        chosen.push_back(e);
      }
    }
    std::copy(chosen.begin(), chosen.end(), ids.begin() + t * used);
  }
  std::vector<float> x(n_tokens * k);
  for (float& v : x) {
    v = Uniform(&state, input_scale);
  }
  std::vector<std::uint32_t> counts(experts, 0);
  for (std::int32_t e : ids) {
    ++counts[e];
  }
  std::uint32_t max_bucket = 0;
  for (std::uint32_t c : counts) {
    max_bucket = std::max(max_bucket, (c + 15u) / 16u * 16u);
  }

  std::uint8_t* d_w = Upload(w.packed);
  float* d_x = Upload(x);
  std::int32_t* d_ids = Upload(ids);
  std::uint32_t* d_counts = Upload(counts);
  const std::size_t compact = q::RoutedCompactRows(slots, experts);
  std::vector<std::int32_t> zeros(compact + experts + 1, 0);
  std::int32_t* d_bounds = Upload(std::vector<std::int32_t>(experts + 1, 0));
  std::int32_t* d_cursors = Upload(std::vector<std::int32_t>(experts, 0));
  std::int32_t* d_rows_token = Upload(zeros);
  std::int32_t* d_rows_slot = Upload(zeros);
  std::vector<float> zero_out(slots * m, 0.0F);
  float* d_indexed = Upload(zero_out);

  if (!Project(type, d_w, d_x, d_ids, d_indexed, m, k, n_tokens, experts,
               used)) {
    throw std::runtime_error("indexed routed GEMM failed");
  }
  // The F16 route over the same assignments: F16 activation rows and the
  // host-built tile map. `used == 1` (the down projection's view) gathers
  // slot rows; the gate/up view gathers tokens.
  q::RoutedCompact(d_ids, d_counts, d_bounds, d_cursors, d_rows_token,
                   d_rows_slot, static_cast<std::uint32_t>(n_tokens),
                   static_cast<std::uint32_t>(used),
                   static_cast<std::uint32_t>(experts), nullptr);
  const auto bounds = Download(d_bounds, experts + 1);
  const auto token_rows = Download(d_rows_token, compact);
  const auto slot_rows = Download(d_rows_slot, compact);
  std::vector<bool> seen(slots, false);
  for (std::size_t e = 0; e < experts; ++e) {
    for (auto row = bounds[e]; row < bounds[e + 1]; ++row) {
      const auto slot = slot_rows[row];
      if (static_cast<std::uint32_t>(row - bounds[e]) >= counts[e]) {
        if (slot != -1 || token_rows[row] != -1)
          throw std::runtime_error(
              "routed padding retained a stale assignment");
      } else {
        if (slot < 0 || static_cast<std::size_t>(slot) >= slots || seen[slot] ||
            ids[slot] != static_cast<std::int32_t>(e) ||
            token_rows[row] != slot / static_cast<std::int32_t>(used))
          throw std::runtime_error("routed compaction lost an assignment");
        seen[slot] = true;
      }
    }
  }
  if (std::find(seen.begin(), seen.end(), false) != seen.end())
    throw std::runtime_error("routed compaction omitted a slot");
  std::vector<__half> x_half(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    x_half[i] = __float2half(x[i]);
  }
  // The 128-row tile is the wide down projection (F16 output only): the F32
  // output comes from the 48-row tile over the same inputs.
  const std::uint32_t f32_rows = tile_rows == 128 ? 48 : tile_rows;
  const auto tile_map = [&](std::uint32_t rows) {
    std::vector<std::int32_t> map;
    for (std::size_t e = 0; e < experts; ++e) {
      const std::uint32_t padded = (counts[e] + 15u) / 16u * 16u;
      for (std::uint32_t j = 0; j < (padded + rows - 1) / rows; ++j)
        map.push_back(static_cast<std::int32_t>(e | (j << 16)));
    }
    return map;
  };
  const std::vector<std::int32_t> tiles = tile_map(f32_rows);
  const std::vector<std::int32_t> half_tiles = tile_map(tile_rows);
  __half* d_x_half = nullptr;
  CheckHip(hipMalloc(&d_x_half, x_half.size() * sizeof(__half)),
           "exact F16 input allocation");
  CheckHip(hipMemcpy(d_x_half, x_half.data(), x_half.size() * sizeof(__half),
                     hipMemcpyHostToDevice),
           "F16 input upload");
  std::int32_t* d_tiles = Upload(tiles);
  std::int32_t* d_half_tiles = Upload(half_tiles);
  float* d_f16 = Upload(zero_out);
  if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_tiles,
                        static_cast<std::uint32_t>(tiles.size()), f32_rows,
                        d_bounds, d_rows_token, d_rows_slot, nullptr, d_f16,
                        nullptr, m, k, nullptr)) {
    throw std::runtime_error("routed F16 GEMM rejected the shape");
  }
  // Exercise the output conversion and guard the scattered row tail.
  constexpr std::size_t kHalfGuard = 16;
  const __half half_guard = __float2half(123.0F);
  __half* d_f16_half =
      Upload(std::vector<__half>(slots * m + kHalfGuard, half_guard));
  if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_half_tiles,
                        static_cast<std::uint32_t>(half_tiles.size()),
                        tile_rows, d_bounds, d_rows_token, d_rows_slot, nullptr,
                        nullptr, d_f16_half, m, k, nullptr)) {
    throw std::runtime_error("routed F16 GEMM (F16 out) rejected the shape");
  }
  CheckHip(hipDeviceSynchronize(), "routed GEMMs");
  const auto indexed = Download(d_indexed, slots * m);
  const auto f16 = Download(d_f16, slots * m);
  const auto f16_half = Download(d_f16_half, slots * m);
  const auto half_tail = Download(d_f16_half + slots * m, kHalfGuard);
  for (__half value : half_tail) {
    if (std::memcmp(&value, &half_guard, sizeof(__half)) != 0)
      throw std::runtime_error("routed F16 output overwrote its guard");
  }

  if (device_buckets) {
    namespace moe = gufo::hip::moe;
    const unsigned capacity =
        static_cast<unsigned>(slots);  // greater than live tile count
    auto* buckets = Upload(std::vector<moe::Bucket>(capacity));
    auto* count = Upload(std::vector<unsigned>{capacity});
    CheckHip(moe::BuildBuckets(
                 d_ids, slots, experts, tile_rows,
                 reinterpret_cast<unsigned*>(d_bounds), d_rows_slot,
                 {.tiles = buckets, .size = count, .capacity = capacity},
                 nullptr, nullptr, nullptr, 0, false, used, d_rows_token),
             "production device bucket plan");
    const auto live = Download(count, 1)[0];
    if (!live || live >= capacity)
      throw std::runtime_error(
          "device bucket fixture did not cover empty capacity");
    const ::gufo::hip::moe::HalfTiles map{nullptr,     d_bounds, d_rows_token,
                                          d_rows_slot, capacity, tile_rows,
                                          buckets,     count};
    CheckHip(hipMemset(d_f16, 0xFF, slots * m * sizeof(float)),
             "poison device-bucket outputs");
    if (!::gufo::hip::moe::ProjectHalfTiles(
            static_cast<gufo::core::GgmlType>(type), d_w, nullptr, d_x_half,
            map, nullptr, d_f16, nullptr, m, k, nullptr))
      throw std::runtime_error("device bucket projection rejected");
    const auto via_buckets = Download(d_f16, slots * m);
    std::vector<float> decoded(k);
    for (std::size_t slot = 0; slot < slots; ++slot)
      for (std::size_t c = 0; c < m; ++c) {
        auto cpu =
            HalfDot(type, w.packed, std::size_t(ids[slot]) * m + c,
                    std::span(x_half).subspan(slot / used * k, k), decoded);
        if (!cpu.Covers(via_buckets[slot * m + c]) ||
            !cpu.Covers(f16[slot * m + c]))
          throw std::runtime_error("routed tile product differs from F32");
      }
    CheckHip(hipFree(count), "free device bucket count");
    CheckHip(hipFree(buckets), "free device buckets");
    // Subsequent legacy tile-map tests use padded (token, slot) positions.
    q::RoutedCompact(d_ids, d_counts, d_bounds, d_cursors, d_rows_token,
                     d_rows_slot, n_tokens, used, experts, nullptr);
  }

  // Exercise the scattered SwiGLU epilogue with alternating gate signs.
  std::vector<float> gate_values;
  std::vector<__half> gated;
  if (tile_rows != 128) {
    gate_values.resize(slots * m);
    for (std::size_t i = 0; i < gate_values.size(); ++i)
      gate_values[i] = (int(i % 7) - 3) * .25F;
    auto* device_gate = Upload(gate_values);
    if (!q::RoutedF16Gemm(d_w, type, d_x_half, d_half_tiles, half_tiles.size(),
                          tile_rows, d_bounds, d_rows_token, d_rows_slot,
                          device_gate, nullptr, d_f16_half, m, k, nullptr))
      throw std::runtime_error("Q8 routed SwiGLU rejected");
    gated = Download(d_f16_half, slots * m);
    CheckHip(hipFree(device_gate), "SwiGLU gate free");
  }
  // Prefill pairs gate/up for buckets the separate 16- and 48-row tiles take.
  if ((tile_rows == 16 || tile_rows == 48) &&
      (type == q::WeightType::kQ4_K || type == q::WeightType::kQ5_K)) {
    // Different gate/up weights, with the up scale small enough that these
    // deliberately large synthetic weights do not overflow the F16 output.
    auto up = w.packed;
    const std::size_t block_bytes = type == q::WeightType::kQ4_K ? 144 : 176;
    for (std::size_t b = 0; b < up.size(); b += block_bytes) {
      for (std::size_t offset : {0U, 2U}) {
        __half scale;
        std::memcpy(&scale, up.data() + b + offset, sizeof(scale));
        scale = __float2half(__half2float(scale) / 1024.0F);
        std::memcpy(up.data() + b + offset, &scale, sizeof(scale));
      }
    }
    auto* d_up = Upload(up);
    __half* d_pair = nullptr;
    CheckHip(hipMalloc(&d_pair, (slots * m + kHalfGuard) * sizeof(__half)),
             "paired output allocation");
    const std::vector<__half> pair_initial(slots * m + kHalfGuard, half_guard);
    CheckHip(
        hipMemcpy(d_pair, pair_initial.data(),
                  pair_initial.size() * sizeof(__half), hipMemcpyHostToDevice),
        "paired output upload");
    if (!q::RoutedF16Gemm(d_up, type, d_x_half, d_tiles,
                          static_cast<std::uint32_t>(tiles.size()), tile_rows,
                          d_bounds, d_rows_token, d_rows_slot, d_f16, nullptr,
                          d_f16_half, m, k, nullptr)) {
      throw std::runtime_error("separate routed SwiGLU launch failed");
    }
    const auto separate = Download(d_f16_half, slots * m);
    {
      constexpr std::uint32_t pair_rows = 128;
      std::vector<std::int32_t> gate_tiles;
      for (std::size_t e = 0; e < experts; ++e) {
        for (std::uint32_t j = 0; j < (counts[e] + pair_rows - 1) / pair_rows;
             ++j) {
          gate_tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
        }
      }
      auto* d_gate_tiles = Upload(gate_tiles);
      auto launch_pair = [&] {
        if (!q::RoutedGatedF16Gemm(
                d_w, d_up, type, d_x_half, d_gate_tiles,
                static_cast<std::uint32_t>(gate_tiles.size()), d_bounds,
                d_rows_token, d_rows_slot, d_pair, m, k, nullptr)) {
          throw std::runtime_error("paired routed SwiGLU launch failed");
        }
      };
      // The paired launch must write the whole output itself; stale results
      // can hide an incomplete launch grid.
      CheckHip(hipMemcpy(d_pair, pair_initial.data(),
                         pair_initial.size() * sizeof(__half),
                         hipMemcpyHostToDevice),
               "paired output reset");
      launch_pair();
      const auto paired = Download(d_pair, slots * m);
      const auto guard = Download(d_pair + slots * m, kHalfGuard);
      if (std::memcmp(guard.data(), pair_initial.data() + slots * m,
                      kHalfGuard * sizeof(__half)) != 0)
        throw std::runtime_error("paired output overwrote its guard");
      launch_pair();
      const auto replay = Download(d_pair, slots * m);
      std::vector<float> decoded(k);
      for (std::size_t i = 0; i < paired.size(); ++i) {
        const auto slot = i / m, row = i % m;
        if (__half2float(separate[i]) == __half2float(paired[i]) &&
            __half2float(paired[i]) == __half2float(replay[i]) &&
            std::isfinite(__half2float(paired[i])) && row != 0 &&
            row + 1 != m && row != slot % m)
          continue;
        const auto input = std::span(x_half).subspan(slot / used * k, k);
        const auto wr = std::size_t(ids[slot]) * m + row;
        const auto expected =
            gufo::test::Q8SwiGLU(HalfDot(type, w.packed, wr, input, decoded),
                                 HalfDot(type, up, wr, input, decoded));
        if (!HalfCovers(expected, separate[i]) ||
            !HalfCovers(expected, paired[i]) ||
            !HalfCovers(expected, replay[i]))
          throw std::runtime_error("paired routed SwiGLU differs from F32 CPU");
      }
      CheckHip(hipFree(d_gate_tiles), "paired tile map free");
    }
    CheckHip(hipFree(d_up), "paired up free");
    CheckHip(hipFree(d_pair), "paired output free");
  }

  Result r{0.0, 0.0, 0.0, 0.0};
  // The staged Q5_1 down (`StagedRows`) takes 8-bit activations with an F32
  // block scale for the codes and the F32 block sum for the minimum; its
  // indexed output is held to that dot, with either code near a tie.
  const bool staged = type == q::WeightType::kQ5_1 &&
                      ::gufo::hip::moe::StagedRowShape(k) && m >= 4;
  const std::vector<float> xs = staged ? StagedActivations(x) : x;
  for (std::size_t s = 0; s < slots; ++s) {
    const std::size_t t = s / used;
    const std::int32_t e = ids[s];
    for (std::size_t row = 0; row < m; ++row) {
      float ref = 0.0F;
      double magnitude = 0.0, staged_ref = 0.0, ties = 0.0;
      float d = 0.0F;  // staged block scale
      const float* wr = w.values.data() + (e * m + row) * k;
      const float* xr = x.data() + t * k;
      const float* xsr = xs.data() + t * k;
      for (std::size_t i = 0; i < k; ++i) {
        ref = std::fma(wr[i], xr[i], ref);
        magnitude += std::abs(double(wr[i]) * xr[i]);
        if (!staged)
          continue;
        __half mn;
        std::memcpy(
            &mn, w.packed.data() + ((e * m + row) * (k / 32) + i / 32) * 24 + 2,
            sizeof(mn));
        const double lo = __half2float(mn);
        staged_ref += (wr[i] - lo) * xsr[i] + lo * xr[i];
        if (i % 32 == 0) {
          float peak = 0.0F;
          for (std::size_t j = i; j < i + 32; ++j)
            peak = std::max(peak, std::abs(xr[j]));
          d = peak / 127.0F;
        }
        const float code = d == 0.0F ? 0.0F : xr[i] / d;
        if (std::abs(std::abs(code - std::round(code)) - .5F) <=
            8 * std::numeric_limits<float>::epsilon() * std::abs(code))
          ties += std::abs(wr[i] - lo) * d;
      }
      const double expected = staged ? staged_ref : double(ref);
      const float f = f16[s * m + row];
      if (!std::isfinite(f)) {
        throw std::runtime_error("routed F16 output is not finite");
      }
      const float v = indexed[s * m + row];
      const double bound = (1 + (k + 15) / 16) *
                               std::numeric_limits<float>::epsilon() *
                               magnitude +
                           ties;
      if (!std::isfinite(v) || std::abs(double(v) - expected) > bound)
        throw std::runtime_error("routed indexed output differs from F32 CPU");
      r.vs_indexed =
          std::max(r.vs_indexed, std::abs(static_cast<double>(v - f)));
      r.vs_ref = std::max(r.vs_ref, double(std::abs(ref - f)));
      {
        const auto i = s * m + row;
        const float half = __half2float(f16_half[i]);
        if (!std::isfinite(half))
          throw std::runtime_error("nonfinite Q8 half output");
        r.vs_ref = std::max(r.vs_ref, double(std::abs(ref - half)));
        if (!gated.empty()) {
          const float gate = gate_values[i], value = __half2float(gated[i]);
          if (!std::isfinite(value))
            throw std::runtime_error("nonfinite Q8 SwiGLU output");
          r.vs_ref = std::max(
              r.vs_ref,
              std::abs(double(ref) * (gate / (1 + std::exp(-gate))) - value));
        }
      }
      r.indexed_vs_ref = std::max(r.indexed_vs_ref, double(std::abs(ref - v)));
      r.scale = std::max(r.scale, double(std::abs(ref)));
      r.indexed_sq_error += (ref - v) * (ref - v);
      r.ref_sq += ref * ref;
    }
  }
  std::cout << TypeName(type) << " routed n=" << n_tokens << " used=" << used
            << " E=" << experts << " m=" << m << " k=" << k
            << ": worst F16-route error vs F32 CPU " << r.vs_ref
            << ", worst indexed error vs F32 CPU " << r.indexed_vs_ref
            << ", worst |F16 - indexed| " << r.vs_indexed << ", indexed NMSE "
            << r.indexed_sq_error / r.ref_sq << " (scale " << r.scale
            << ", widest bucket " << max_bucket << ")\n";
  for (void* p :
       {static_cast<void*>(d_w), static_cast<void*>(d_x),
        static_cast<void*>(d_ids), static_cast<void*>(d_counts),
        static_cast<void*>(d_bounds), static_cast<void*>(d_cursors),
        static_cast<void*>(d_rows_token), static_cast<void*>(d_rows_slot),
        static_cast<void*>(d_indexed), static_cast<void*>(d_x_half),
        static_cast<void*>(d_tiles), static_cast<void*>(d_half_tiles),
        static_cast<void*>(d_f16), static_cast<void*>(d_f16_half)}) {
    (void)hipFree(p);
  }
  return r;
}

bool Ok(const Result& r) {
  return r.vs_ref < 2e-3 * r.scale;
}

/// The activations as quantize_q8_1 hands them to the dot products: each
/// 32-wide block becomes its F16 scale times the rounded codes.
std::vector<float> Q8_1Activations(const std::vector<float>& x) {
  std::vector<float> out(x.size());
  for (std::size_t b = 0; b < x.size(); b += 32) {
    float amax = 0.0F;
    for (std::size_t i = b; i < b + 32; ++i)
      amax = std::max(amax, std::abs(x[i]));
    const float d = amax / 127.0F;
    const float dh = __half2float(__float2half(d));
    for (std::size_t i = b; i < b + 32; ++i)
      out[i] = amax == 0.0F ? 0.0F : dh * std::round(x[i] / d);
  }
  return out;
}

/// Checks decode and verification widths against the F32 dot. The second
/// measurement reports the effect of quantizing the reference activations.
void ReportVectorAccuracy() {
  constexpr int experts = 8;
  struct Case {
    q::WeightType type;
    bool quantized;
  };
  for (const bool down : {false, true}) {
    const int rows = down ? 2560 : 640;
    const int cols = down ? 640 : 2560;
    const int used = down ? 1 : 2;
    const std::vector<Case> cases =
        down ? std::vector<Case>{{q::WeightType::kQ5_1, false},
                                 {q::WeightType::kQ5_1, true},
                                 {q::WeightType::kQ8_0, false}}
             : std::vector<Case>{{q::WeightType::kQ4_K, false},
                                 {q::WeightType::kQ5_K, false},
                                 {q::WeightType::kQ5_1, false},
                                 {q::WeightType::kQ5_1, true},
                                 {q::WeightType::kQ8_0, false}};
    for (const auto [type, quantized] : cases) {
      for (const int n : {1, 4, 8}) {
        const std::uint32_t seed =
            0x7EC70000U + 256U * static_cast<int>(type) + (down ? 64U : 0U) + n;
        const Experts w =
            quantized ? MakeQuantizedQ5_1(experts, rows, cols, seed)
            : type == q::WeightType::kQ4_K ? MakeQ4K(experts, rows, cols, seed)
            : type == q::WeightType::kQ5_K ? MakeQ5K(experts, rows, cols, seed)
            : type == q::WeightType::kQ5_1
                ? MakeQ5_1(experts, rows, cols, seed)
                : MakeQ8_0(experts, rows, cols, seed);
        std::uint32_t state = seed ^ 0xA5A5A5A5U;
        std::vector<float> x(static_cast<std::size_t>(n) * cols);
        for (float& v : x)
          v = Uniform(&state, 2.0F);
        std::vector<std::int32_t> ids(static_cast<std::size_t>(n) * used);
        for (std::size_t i = 0; i < ids.size(); ++i)
          ids[i] = static_cast<std::int32_t>((3 * i + 1) % experts);
        auto* dw = Upload(w.packed);
        auto* dx = Upload(x);
        auto* di = Upload(ids);
        auto* dout = Upload(std::vector<float>(ids.size() * rows, 0.0F));
        if (!Project(type, dw, dx, di, dout, rows, cols, n, experts, used))
          throw std::runtime_error("vector accuracy launch failed");
        const auto out = Download(dout, ids.size() * rows);
        const auto xq = Q8_1Activations(x);
        // The staged Q5_1 down quantizes its activations once to 8 bits for
        // the codes (the minimum takes the F32 block sum), so it is held to
        // that dot; the rest to the F32 dot.
        const bool staged = down && type == q::WeightType::kQ5_1 &&
                            ::gufo::hip::moe::StagedRowShape(cols);
        const auto xs = staged ? StagedActivations(x) : x;
        double error_s = 0.0;
        double worst = 0.0, error = 0.0, norm = 0.0;
        double worst_q = 0.0, error_q = 0.0;
        for (std::size_t s = 0; s < ids.size(); ++s) {
          const float* xr = x.data() + (s / used) * cols;
          const float* xqr = xq.data() + (s / used) * cols;
          const float* xsr = xs.data() + (s / used) * cols;
          for (int row = 0; row < rows; ++row) {
            const float* wr =
                w.values.data() +
                (static_cast<std::size_t>(ids[s]) * rows + row) * cols;
            float ref = 0.0F;
            double ref_q = 0.0, ref_s = 0.0, tie = 0.0;
            float d = 0.0F;  // staged block scale
            for (int i = 0; i < cols; ++i) {
              ref = std::fma(wr[i], xr[i], ref);
              ref_q += static_cast<double>(wr[i]) * xqr[i];
              if (staged) {
                // Codes times the 8-bit activations; the block minimum
                // times the F32 activation sum.
                __half mn;
                std::memcpy(
                    &mn,
                    w.packed.data() +
                        ((static_cast<std::size_t>(ids[s]) * rows + row) *
                             (cols / 32) +
                         i / 32) *
                            24 +
                        2,
                    2);
                const double lo = __half2float(mn);
                ref_s += (wr[i] - lo) * xsr[i] + lo * xr[i];
                // Under fast math the device may take the other code at a
                // rounding tie.
                if (i % 32 == 0) {
                  float peak = 0.0F;
                  for (int j = i; j < i + 32; ++j)
                    peak = std::max(peak, std::abs(xr[j]));
                  d = peak / 127.0F;
                }
                const float code = d == 0.0F ? 0.0F : xr[i] / d;
                if (std::abs(std::abs(code - std::round(code)) - .5F) <=
                    8 * std::numeric_limits<float>::epsilon() * std::abs(code))
                  tie += std::abs(wr[i] - lo) * d;
              }
            }
            const double es =
                std::max(0.0, std::abs(ref_s - out[s * rows + row]) - tie);
            error_s += es * es;
            const double e = ref - out[s * rows + row];
            const double eq = ref_q - out[s * rows + row];
            worst = std::max(worst, std::abs(e));
            worst_q = std::max(worst_q, std::abs(eq));
            error += e * e;
            error_q += eq * eq;
            norm += ref * ref;
          }
        }
        if (!std::isfinite(error) || (staged ? error_s : error) > norm * 1.e-8)
          throw std::runtime_error(
              "indexed GEMV exceeds reference NMSE: " +
              std::to_string((staged ? error_s : error) / norm) + " (F32 " +
              std::to_string(error / norm) + ")");
        std::cout << TypeName(type) << (quantized ? " quantized" : "")
                  << " vector n=" << n << " m=" << rows << " k=" << cols
                  << ": worst |vector - F32 CPU| " << worst << ", NMSE "
                  << error / norm << "; against the q8_1 activations: worst "
                  << worst_q << ", NMSE " << error_q / norm;
        if (staged)
          std::cout << "; against the staged activations: NMSE "
                    << error_s / norm;
        std::cout << '\n';
        for (void* p : {static_cast<void*>(dw), static_cast<void*>(dx),
                        static_cast<void*>(di), static_cast<void*>(dout)})
          (void)hipFree(p);
      }
    }
  }
}

void CheckVectorGrouping(bool down = false) {
  constexpr int experts = 8;
  const int cols = down ? 640 : 2560;
  const int tokens = down ? 640 : 64;
  const int used = down ? 1 : 3;
  constexpr std::size_t guard = 16;
  constexpr float poison = -1234567.0F;
  const std::vector<q::WeightType> formats =
      down ? std::vector{q::WeightType::kQ5_1, q::WeightType::kQ8_0}
           : std::vector{q::WeightType::kQ4_K, q::WeightType::kQ5_K,
                         q::WeightType::kQ5_1, q::WeightType::kQ8_0};
  std::vector<float> x(tokens * cols);
  std::uint32_t seed = 37;
  // Mix ordinary and small activations: saturated SwiGLU alone misses
  // rounding changes that appear in real predictor inputs.
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = Uniform(&seed, !down && (i / cols) % 2 ? 1.0F / 128.0F : 2.0F);
  std::vector<std::int32_t> ids(tokens * used);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < used; ++j)
      ids[t * used + j] =
          j == 1 || (down && t % 11 == 1) ? -1 : (t + j) % experts;
  if (!down) {
    // Exercise both repeated experts across tokens and duplicate slots
    // within one token; each output must retain its original slot.
    ids[2] = ids[0];
    ids[6 * used + 2] = ids[6 * used];
  }
  auto* dx = Upload(x);
  auto* di = Upload(ids);
  for (int rows : {down ? 2560 : 64, down ? 2561 : 65}) {
    std::vector<Experts> weights, paired_weights;
    if (down) {
      weights = {MakeQ5_1(experts, rows, cols, 17),
                 MakeQ8_0(experts, rows, cols, 23)};
      paired_weights = {MakeQ5_1(experts, rows, cols, 79),
                        MakeQ8_0(experts, rows, cols, 83)};
    } else {
      weights = {
          MakeQ4K(experts, rows, cols, 11), MakeQ5K(experts, rows, cols, 13),
          MakeQ5_1(experts, rows, cols, 17), MakeQ8_0(experts, rows, cols, 23)};
      paired_weights = {
          MakeQ4K(experts, rows, cols, 71), MakeQ5K(experts, rows, cols, 73),
          MakeQ5_1(experts, rows, cols, 79), MakeQ8_0(experts, rows, cols, 83)};
    }
    const std::size_t count = tokens * used * rows;
    const std::vector<float> dirty(count + 2 * guard, poison);
    auto* scalar = Upload(dirty);
    auto* batch = Upload(dirty);
    auto* paired_scalar = Upload(dirty);
    auto* paired_batch = Upload(dirty);
    const auto check_output = [&](const float* device, int n) {
      const auto output = Download(device, dirty.size());
      for (std::size_t i = 0; i < output.size(); ++i) {
        if (i < guard || i >= guard + n * used * rows) {
          if (output[i] != poison)
            throw std::runtime_error("routed vector output guard changed");
          continue;
        }
        const std::size_t slot = (i - guard) / rows;
        const bool zero =
            ids[slot] < 0 || (ids[slot] == 0 && (i - guard) % rows == 0);
        if (!std::isfinite(output[i]) || output[i] == poison ||
            (zero && output[i] != 0.0F))
          throw std::runtime_error("routed vector did not write a valid row");
      }
      return output;
    };
    for (std::size_t f = 0; f < weights.size(); ++f) {
      // Every format starts with an F16 scale. A nonfinite projection must
      // still produce zero, just as an inactive expert does.
      const __half infinite_scale = __float2half(INFINITY);
      std::memcpy(weights[f].packed.data(), &infinite_scale,
                  sizeof(infinite_scale));
      std::memcpy(paired_weights[f].packed.data(), &infinite_scale,
                  sizeof(infinite_scale));
      auto* wb = Upload(paired_weights[f].packed);
      auto* w = Upload(weights[f].packed);
      CheckHip(hipMemcpy(scalar, dirty.data(), dirty.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "poison scalar output");
      for (int t = 0; t < tokens; ++t)
        if (!Project(formats[f], w, dx + t * cols, di + t * used,
                     scalar + guard + t * used * rows, rows, cols, 1, experts,
                     used))
          throw std::runtime_error("scalar routed vector launch failed");
      const auto reference = check_output(scalar, tokens);
      CheckHip(hipMemcpy(paired_scalar, dirty.data(),
                         dirty.size() * sizeof(float), hipMemcpyHostToDevice),
               "poison paired reference");
      if (!Project(formats[f], wb, dx, di, paired_scalar + guard, rows, cols,
                   tokens, experts, used))
        throw std::runtime_error("paired reference projection failed");
      const auto reference_b = check_output(paired_scalar, tokens);
      // Q8 compares both launch shapes to the CPU projection. Cache the
      // sampled rows across grouping widths, including every differing row.
      std::unordered_map<std::size_t, gufo::test::Q8Reference> cpu[2][2];
      // The staged Q5_1 down (`StagedRows`) multiplies the codes by 8-bit
      // activations with an F32 block scale and the minimum by the F32
      // block sum, on every width.
      const bool staged = down && formats[f] == q::WeightType::kQ5_1 &&
                          ::gufo::hip::moe::StagedRowShape(cols);
      const auto cpu_dot = [&](int bank, std::size_t i, bool packed) {
        auto [iter, need] = cpu[bank][packed].try_emplace(i);
        if (need) {
          const auto slot = i / rows, row = i % rows, token = slot / used;
          const auto e = ids[slot];
          if (e < 0 || (e == 0 && row == 0))
            return iter->second;
          const auto& weights_f32 =
              (bank ? paired_weights[f] : weights[f]).values;
          const auto w =
              std::span(weights_f32)
                  .subspan((std::size_t(e) * rows + row) * cols, cols);
          const auto x_row = std::span(x).subspan(token * cols, cols);
          float value = 0;
          double bias = 0, tie_error = 0, magnitude = 0;
          for (int b = 0; b < cols; b += 32) {
            float peak = 0;
            for (int j = b; j < b + 32; ++j)
              peak = std::max(peak, std::abs(x_row[j]));
            const float d = peak / 127,
                        dh = staged ? d : __half2float(__float2half(d));
            float lo = 0;
            if (staged) {
              __half mn;
              std::memcpy(
                  &mn,
                  (bank ? paired_weights[f] : weights[f]).packed.data() +
                      ((std::size_t(e) * rows + row) * (cols / 32) + b / 32) *
                          24 +
                      2,
                  sizeof(mn));
              lo = __half2float(mn);
            }
            float sum = 0;
            for (int j = b; j < b + 32; ++j) {
              sum = std::fma(w[j], x_row[j], sum);
              magnitude += std::abs(double(w[j]) * x_row[j]);
              if (!packed)
                continue;
              const float code = d == 0 ? 0 : x_row[j] / d;
              const float q = dh * std::round(code);
              magnitude += std::abs(double(w[j]) * q);
              bias += (double(w[j]) - lo) * (double(q) - x_row[j]);
              // An F32 divide can select either adjacent code near a tie;
              // the staged divide runs under device fast math (reciprocal).
              if (std::abs(std::abs(code - std::round(code)) - .5F) <=
                  (staged ? 8 : 2) * std::numeric_limits<float>::epsilon() *
                      std::abs(code))
                tie_error += std::abs(w[j] - lo) * dh;
            }
            value += sum;
          }
          // Staged rows are centered on the staged dot (F32 dot plus its
          // quantization bias); packed rows keep the F32 dot with the bias
          // as their envelope.
          iter->second =
              packed && staged
                  ? gufo::test::Q8Reference{value + bias,
                                            tie_error + 1e-6 * magnitude}
                  : gufo::test::Q8Reference{
                        value, std::abs(bias) + tie_error + 1e-6 * magnitude};
        }
        return iter->second;
      };
      const auto matches = [&](const std::vector<float>& baseline,
                               const std::vector<float>& output, int n,
                               int bank, bool gated = false,
                               bool packed = false, bool paired = false) {
        const auto size = std::size_t(n) * used * rows;
        for (std::size_t i = 0; i < size; ++i) {
          const auto row = i % rows, token = i / rows / used;
          const float scalar_value = baseline[guard + i],
                      value = output[guard + i];
          if (rows > 256 && scalar_value == value && row != 0 &&
              row + 1 != std::size_t(rows) && row % 256 != token % 256)
            continue;
          const auto expected = [&](bool quantized) {
            const auto dot = cpu_dot(bank, i, quantized);
            return gated ? gufo::test::Q8SwiGLU(dot, cpu_dot(1, i, quantized))
                         : dot;
          };
          const auto scalar_cpu = expected(staged),
                     grouped_cpu = expected(packed || (staged && !paired));
          if (!scalar_cpu.Covers(scalar_value) || !grouped_cpu.Covers(value)) {
            std::cerr << "slot/row=" << i << " scalar=" << scalar_value
                      << " CPU=" << scalar_cpu.value
                      << " bound=" << scalar_cpu.error << " grouped=" << value
                      << " CPU=" << grouped_cpu.value
                      << " bound=" << grouped_cpu.error << '\n';
            return false;
          }
        }
        return true;
      };
      const auto widths =
          down ? std::vector{2,  3,  4,  7,  8,   10,  20, 21,
                             30, 40, 79, 80, 160, 319, 640}
               : std::vector{2, 3, 4, 7, 8, 9, 16, 31, 32, 33, 64};
      for (int n : widths) {
        CheckHip(hipMemcpy(batch, dirty.data(), dirty.size() * sizeof(float),
                           hipMemcpyHostToDevice),
                 "poison batched output");
        if (!Project(formats[f], w, dx, di, batch + guard, rows, cols, n,
                     experts, used))
          throw std::runtime_error("batched routed vector launch failed");
        const auto output = check_output(batch, n);
        if (!matches(reference, output, n, 0))
          throw std::runtime_error("routed vector grouping changed format " +
                                   std::to_string(f) + " width " +
                                   std::to_string(n));
      }
      for (int n : {1, 4, 7}) {
        CheckHip(hipMemcpy(batch, dirty.data(), dirty.size() * sizeof(float),
                           hipMemcpyHostToDevice),
                 "poison paired gate");
        CheckHip(hipMemcpy(paired_batch, dirty.data(),
                           dirty.size() * sizeof(float), hipMemcpyHostToDevice),
                 "poison paired up");
        if (!Project(formats[f], w, dx, di, batch + guard, rows, cols, n,
                     experts, used, wb, paired_batch + guard))
          throw std::runtime_error("paired vector projection failed");
        const auto gate = check_output(batch, n);
        const auto up = check_output(paired_batch, n);
        // A paired launch takes the F32 path, never the staged one.
        if (!matches(reference, gate, n, 0, false, false, true) ||
            !matches(reference_b, up, n, 1, false, false, true))
          throw std::runtime_error(
              "paired vector differs from separate projections");
      }
      if (formats[f] == q::WeightType::kQ4_K ||
          formats[f] == q::WeightType::kQ5_K ||
          formats[f] == q::WeightType::kQ8_0) {
        // Compare the fused vector path with the original GPU SwiGLU too:
        // inactive experts, nonfinite scales and a ragged last row must
        // retain their exact values and output guards.
        q::Swiglu(scalar + guard, paired_scalar + guard, count, nullptr);
        const auto gated_reference = Download(scalar, dirty.size());
        const auto gated_widths =
            !down && formats[f] == q::WeightType::kQ4_K
                ? std::vector{1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 31, 32, 33, 64}
                : std::vector{1, 2, 3, 4, 5, 6, 7, 8};
        for (int n : gated_widths) {
          CheckHip(hipMemcpy(batch, dirty.data(), dirty.size() * sizeof(float),
                             hipMemcpyHostToDevice),
                   "poison gated output");
          if (!Project(formats[f], w, dx, di, batch + guard, rows, cols, n,
                       experts, used, wb))
            throw std::runtime_error("gated vector launch failed");
          if (formats[f] == q::WeightType::kQ8_0 && n == 7) {
            auto* packed = Upload(
                std::vector<std::uint8_t>(ggml::PackedRowsBytes(n, cols)));
            CheckHip(
                hipMemcpy(paired_batch, dirty.data(),
                          dirty.size() * sizeof(float), hipMemcpyHostToDevice),
                "poison prequantized output");
            if (ggml::PackRows(dx, packed, n, cols, nullptr) ||
                !Project(formats[f], w, packed, di, paired_batch + guard, rows,
                         cols, n, experts, used, wb, nullptr,
                         ggml::Input::kPackedQ8))
              throw std::runtime_error("prequantized routed Q8 SwiGLU failed");
            const auto preq = check_output(paired_batch, n);
            if (!matches(gated_reference, preq, n, 0, true, true))
              throw std::runtime_error(
                  "prequantized routed Q8 SwiGLU differs from CPU");
            CheckHip(hipFree(packed), "free prequantized input");
          }
          const auto gated = check_output(batch, n);
          if (!matches(gated_reference, gated, n, 0, true)) {
            throw std::runtime_error(
                "gated vector changed SwiGLU output for format " +
                std::to_string(f) + " width " + std::to_string(n) +
                (down ? " down rows" : " gate rows"));
          }
        }
      }
      CheckHip(hipFree(wb), "paired weight free");
      CheckHip(hipFree(w), "grouping weight free");
    }
    CheckHip(hipFree(scalar), "scalar output free");
    CheckHip(hipFree(batch), "batch output free");
    CheckHip(hipFree(paired_scalar), "paired reference free");
    CheckHip(hipFree(paired_batch), "paired output free");
  }
  CheckHip(hipFree(dx), "grouping input free");
  CheckHip(hipFree(di), "grouping IDs free");
}

void CheckPairedIndexed() {
  constexpr int experts = 8, rows = 64, cols = 512, tokens = 65, used = 3;
  constexpr int packed_tokens = 43;
  const auto a = MakeQ4K(experts, rows, cols, 11);
  const auto b = MakeQ4K(experts, rows, cols, 23);
  std::vector<float> x(tokens * cols);
  std::uint32_t seed = 37;
  for (std::size_t j = 0; j < x.size(); j += 2) {
    // Every pair cancels and each K32 has a peak of 127/64. The Q8_1 scale,
    // codes and scale-weighted sum represent these inputs exactly.
    x[j] = (j % 32 ? std::round(Uniform(&seed, 126.F)) : 127.F) / 64.F;
    x[j + 1] = -x[j];
  }
  std::vector<std::int32_t> ids(tokens * used);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < used; ++j)
      ids[t * used + j] = (t + j) % experts;
  auto* wa = Upload(a.packed);
  auto* wb = Upload(b.packed);
  auto* dx = Upload(x);
  auto* di = Upload(ids);
  const std::vector<float> zeros(tokens * used * rows);
  auto* ra = Upload(zeros);
  auto* rb = Upload(zeros);
  auto* pa = Upload(zeros);
  auto* pb = Upload(zeros);
  if (!Project(q::WeightType::kQ4_K, wa, dx, di, ra, rows, cols, tokens,
               experts, used) ||
      !Project(q::WeightType::kQ4_K, wb, dx, di, rb, rows, cols, tokens,
               experts, used) ||
      !Project(q::WeightType::kQ4_K, wa, dx, di, pa, rows, cols, tokens,
               experts, used, wb, pb))
    throw std::runtime_error("paired indexed launch failed");
  auto check = [&](const Experts& bank, float* single, float* both, int n) {
    const auto s = Download(single, zeros.size()),
               p = Download(both, zeros.size());
    std::vector<float> decoded(cols);
    for (size_t i = 0; i < std::size_t(n) * used * rows; ++i) {
      const auto slot = i / rows, r = size_t(ids[slot]) * rows + i % rows;
      const auto ref = gufo::test::Q8CpuDot(
          gufo::core::GgmlType::kQ4_K,
          bank.packed.data() + r * gufo::quant::QuantizedRowBytes(
                                       gufo::core::GgmlType::kQ4_K, cols),
          std::span(x).subspan(slot / used * cols, cols), decoded);
      if (!ref.Covers(s[i]) || !ref.Covers(p[i]))
        return false;
    }
    return true;
  };
  const bool equal = check(a, ra, pa, tokens) && check(b, rb, pb, tokens);
  auto* packed = Upload(
      std::vector<std::uint8_t>(ggml::PackedRowsBytes(packed_tokens, cols)));
  CheckHip(hipMemset(pa, 0xff, zeros.size() * sizeof(float)), "poison gate");
  CheckHip(hipMemset(pb, 0xff, zeros.size() * sizeof(float)), "poison up");
  const bool grouped =
      !ggml::PackRows(dx, packed, packed_tokens, cols, nullptr) &&
      Project(q::WeightType::kQ4_K, wa, packed, di, pa, rows, cols,
              packed_tokens, experts, used, wb, pb, ggml::Input::kPackedQ8) &&
      check(a, ra, pa, packed_tokens) && check(b, rb, pb, packed_tokens);
  CheckHip(hipFree(packed), "paired indexed packed input free");
  for (void* ptr :
       {static_cast<void*>(wa), static_cast<void*>(wb), static_cast<void*>(dx),
        static_cast<void*>(di), static_cast<void*>(ra), static_cast<void*>(rb),
        static_cast<void*>(pa), static_cast<void*>(pb)})
    CheckHip(hipFree(ptr), "paired indexed free");
  if (!equal || !grouped)
    throw std::runtime_error(
        "paired indexed differs from separate projections");
}

/// Routing over `experts` with host-built tile maps for one token range.
struct Routing {
  std::vector<std::int32_t> ids;
  std::vector<std::uint32_t> counts;
  std::int32_t* d_bounds = nullptr;
  std::int32_t* d_rows_token = nullptr;
  std::int32_t* d_rows_slot = nullptr;
  std::size_t slots = 0;

  Routing(const std::vector<std::int32_t>& all_ids, std::size_t first,
          std::size_t n_tokens, std::size_t used, std::size_t experts)
      : ids(all_ids.begin() + first * used,
            all_ids.begin() + (first + n_tokens) * used),
        counts(experts, 0),
        slots(n_tokens * used) {
    for (const auto e : ids)
      ++counts[e];
    auto* d_ids = Upload(ids);
    auto* d_counts = Upload(counts);
    auto* d_cursors = Upload(std::vector<std::int32_t>(experts, 0));
    const std::size_t compact = q::RoutedCompactRows(slots, experts);
    d_bounds = Upload(std::vector<std::int32_t>(experts + 1, 0));
    d_rows_token = Upload(std::vector<std::int32_t>(compact, 0));
    d_rows_slot = Upload(std::vector<std::int32_t>(compact, 0));
    q::RoutedCompact(d_ids, d_counts, d_bounds, d_cursors, d_rows_token,
                     d_rows_slot, static_cast<std::uint32_t>(n_tokens),
                     static_cast<std::uint32_t>(used),
                     static_cast<std::uint32_t>(experts), nullptr);
    CheckHip(hipDeviceSynchronize(), "routing compaction");
    for (void* p : {static_cast<void*>(d_ids), static_cast<void*>(d_counts),
                    static_cast<void*>(d_cursors)})
      (void)hipFree(p);
  }
  ~Routing() {
    for (void* p :
         {static_cast<void*>(d_bounds), static_cast<void*>(d_rows_token),
          static_cast<void*>(d_rows_slot)})
      (void)hipFree(p);
  }
  std::int32_t* Tiles(std::uint32_t tile_rows, std::uint32_t* n) const {
    std::vector<std::int32_t> tiles;
    for (std::size_t e = 0; e < counts.size(); ++e)
      for (std::uint32_t j = 0; j < (counts[e] + tile_rows - 1) / tile_rows;
           ++j)
        tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
    *n = static_cast<std::uint32_t>(tiles.size());
    return tiles.empty() ? nullptr : Upload(tiles);
  }
};

/// Paired 128-row gate/up launch (the wide prefill route): F16 SwiGLU rows.
std::vector<__half> PairedSwiglu(const Routing& r, const void* gate,
                                 const void* up, q::WeightType type,
                                 const __half* x, std::size_t m,
                                 std::size_t k) {
  std::uint32_t n = 0;
  auto* tiles = r.Tiles(128, &n);
  auto* out = Upload(std::vector<__half>(r.slots * m, __float2half(-7.0F)));
  if (!q::RoutedGatedF16Gemm(gate, up, type, x, tiles, n, r.d_bounds,
                             r.d_rows_token, r.d_rows_slot, out, m, k, nullptr))
    throw std::runtime_error("paired routed launch rejected");
  CheckHip(hipDeviceSynchronize(), "paired routed launch");
  auto host = Download(out, r.slots * m);
  (void)hipFree(tiles);
  (void)hipFree(out);
  return host;
}

/// Separate gate (F32) and up (SwiGLU, F16) launches at one tile height (the
/// short-pass and decode-batch route). `gate_out` receives the F32 gate.
std::vector<__half> SeparateSwiglu(const Routing& r, const void* gate,
                                   const void* up, q::WeightType type,
                                   const __half* x, std::size_t m,
                                   std::size_t k, std::uint32_t tile_rows,
                                   std::vector<float>* gate_out = nullptr) {
  std::uint32_t n = 0;
  auto* tiles = r.Tiles(tile_rows, &n);
  auto* g = Upload(std::vector<float>(r.slots * m, -7.0F));
  auto* out = Upload(std::vector<__half>(r.slots * m, __float2half(-7.0F)));
  if (!q::RoutedF16Gemm(gate, type, x, tiles, n, tile_rows, r.d_bounds,
                        r.d_rows_token, r.d_rows_slot, nullptr, g, nullptr, m,
                        k, nullptr) ||
      !q::RoutedF16Gemm(up, type, x, tiles, n, tile_rows, r.d_bounds,
                        r.d_rows_token, r.d_rows_slot, g, nullptr, out, m, k,
                        nullptr))
    throw std::runtime_error("separate routed launch rejected");
  CheckHip(hipDeviceSynchronize(), "separate routed launch");
  auto host = Download(out, r.slots * m);
  if (gate_out != nullptr)
    *gate_out = Download(g, r.slots * m);
  (void)hipFree(tiles);
  (void)hipFree(g);
  (void)hipFree(out);
  return host;
}

/// Packed random blocks without the dequantized copy (model-sized shapes):
/// every byte random, then sane F16 scales (Q4_K/Q5_K d and dmin; Q5_1 d and
/// m; Q8_0 d).
std::vector<std::uint8_t> MakePacked(q::WeightType type, std::size_t e,
                                     std::size_t m, std::size_t k,
                                     std::uint32_t seed) {
  const bool k_quant =
      type == q::WeightType::kQ4_K || type == q::WeightType::kQ5_K;
  const std::size_t block = k_quant ? 256 : 32;
  const std::size_t bytes = type == q::WeightType::kQ4_K   ? 144
                            : type == q::WeightType::kQ5_K ? 176
                            : type == q::WeightType::kQ5_1 ? 24
                                                           : 34;
  std::vector<std::uint8_t> packed(e * m * (k / block) * bytes);
  for (auto& b : packed)
    b = static_cast<std::uint8_t>(NextRandom(&seed) >> 24);
  for (std::size_t b = 0; b < packed.size(); b += bytes) {
    // Model-like magnitudes: weights near 0.02 against unit activations.
    const float d = k_quant ? 4e-4F * (1.0F + Uniform(&seed, 0.5F))
                            : 1.5e-3F * (1.0F + Uniform(&seed, 0.5F));
    const __half dh = __float2half(d);
    std::memcpy(packed.data() + b, &dh, 2);
    if (type != q::WeightType::kQ8_0) {
      const __half mh =
          __float2half(type == q::WeightType::kQ5_1 ? -16.0F * d : 0.5F * d);
      std::memcpy(packed.data() + b + 2, &mh, 2);
    }
  }
  return packed;
}

/// Routed F16 down projection (slot rows in and out) at one tile height.
std::vector<__half> RoutedDown(const Routing& r, const void* w,
                               q::WeightType type, const __half* x,
                               std::size_t m, std::size_t k,
                               std::uint32_t tile_rows) {
  std::uint32_t n = 0;
  auto* tiles = r.Tiles(tile_rows, &n);
  // A guard after the rows: no launch may write past its last slot row.
  constexpr std::size_t kGuard = 1 << 16;
  auto* out =
      Upload(std::vector<__half>(r.slots * m + kGuard, __float2half(-7.0F)));
  if (!q::RoutedF16Gemm(w, type, x, tiles, n, tile_rows, r.d_bounds,
                        r.d_rows_slot, r.d_rows_slot, nullptr, nullptr, out, m,
                        k, nullptr))
    throw std::runtime_error("routed down launch rejected");
  CheckHip(hipDeviceSynchronize(), "routed down launch");
  for (const __half h : Download(out + r.slots * m, kGuard))
    if (__half2float(h) != -7.0F)
      throw std::runtime_error("routed down wrote past its rows");
  auto host = Download(out, r.slots * m);
  (void)hipFree(tiles);
  (void)hipFree(out);
  return host;
}

/// A prompt row's expert outputs must not depend on the pass that computes
/// it: the wide prefill pass (paired gate/up and down, 128-row tiles over
/// every token) against short passes over some tokens alone (up to eight
/// rows: separate 16-row tiles; more: the wide routes again, and the 48-row
/// separate tiles). Each route is checked against decoded F32 products. Model
/// shapes (640 x 2560 gate/up, top-10, ragged buckets over many experts; 2560 x
/// 640 down). Model shapes of a routed expert layer.
struct ExpertShape {
  std::size_t m;     ///< expert ff (gate/up rows, down K)
  std::size_t k;     ///< hidden (gate/up K, down rows)
  std::size_t used;  ///< experts per token
};
constexpr ExpertShape kFlashNextExperts{640, 2560, 10};
constexpr ExpertShape kQwen4Experts{512, 2048, 8};

bool CheckPassRoutes(q::WeightType gate_type, q::WeightType down_type,
                     const std::vector<std::uint8_t>* gate_bytes = nullptr,
                     const std::vector<std::uint8_t>* up_bytes = nullptr,
                     std::size_t experts = 128,
                     ExpertShape shape = kFlashNextExperts,
                     std::size_t n_tokens = 1619) {
  const std::size_t m = shape.m, k = shape.k, used = shape.used;
  const auto gate =
      gate_bytes ? *gate_bytes : MakePacked(gate_type, experts, m, k, 0xA11CE);
  const auto up =
      up_bytes ? *up_bytes : MakePacked(gate_type, experts, m, k, 0xB0B0);
  const auto down = MakePacked(down_type, experts, k, m, 0xD0D0);
  auto* d_gate = Upload(gate);
  auto* d_up = Upload(up);
  auto* d_down = Upload(down);
  std::uint32_t state = 0xC2C0C2C0U ^ static_cast<std::uint32_t>(gate_type);
  std::vector<std::int32_t> ids(n_tokens * used);
  for (std::size_t t = 0; t < n_tokens; ++t) {
    std::vector<std::int32_t> chosen;
    while (chosen.size() < used) {
      const std::uint32_t r = NextRandom(&state);
      const auto e = static_cast<std::int32_t>(
          (r % 3 == 0 ? r / 3 % 16 : r / 3) % experts);
      if (std::find(chosen.begin(), chosen.end(), e) == chosen.end())
        chosen.push_back(e);
    }
    std::copy(chosen.begin(), chosen.end(), ids.begin() + t * used);
  }
  std::vector<__half> x(n_tokens * k);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = __float2half(Uniform(&state, (i / k) % 3 == 0 ? 0.05F : 3.0F));
  auto* d_x = Upload(x);
  const std::string name = std::string(TypeName(gate_type)) + "/" +
                           TypeName(down_type) + " " + std::to_string(m) + "x" +
                           std::to_string(k);
  bool ok = true;
  const Routing all(ids, 0, n_tokens, used, experts);
  const auto paired = PairedSwiglu(all, d_gate, d_up, gate_type, d_x, m, k);
  std::vector<float> decoded(k);
  const auto check_gate = [&](size_t first, const std::vector<__half>& part) {
    for (size_t i = 0; i < part.size(); ++i) {
      const auto slot = first + i / m, row = i % m;
      const auto full = paired[slot * m + row];
      if (__half2float(full) == __half2float(part[i]) &&
          std::isfinite(__half2float(full)) && row != 0 && row + 1 != m &&
          row != slot % m)
        continue;
      const auto input = std::span(x).subspan(slot / used * k, k);
      const auto wr = size_t(ids[slot]) * m + row;
      auto ref =
          gufo::test::Q8SwiGLU(HalfDot(gate_type, gate, wr, input, decoded),
                               HalfDot(gate_type, up, wr, input, decoded));
      if (!HalfCovers(ref, full) || !HalfCovers(ref, part[i])) {
        std::cerr << name << " gate CPU disagreement at slot " << slot
                  << " row " << row << ": paired " << __half2float(full)
                  << " part " << __half2float(part[i]) << '\n';
        return false;
      }
    }
    return true;
  };
  for (std::uint32_t tile : {16U, 48U})
    ok = check_gate(0, SeparateSwiglu(all, d_gate, d_up, gate_type, d_x, m, k,
                                      tile)) &&
         ok;
  auto* d_act = Upload(paired);
  const auto wide_down = RoutedDown(all, d_down, down_type, d_act, k, m, 128);
  const auto check_down = [&](std::size_t first_slot,
                              const std::vector<__half>& output,
                              const std::string& label) {
    std::vector<float> decoded(m);
    for (std::size_t i = 0; i < output.size(); ++i) {
      const auto slot = first_slot + i / k, row = i % k;
      const float actual = __half2float(output[i]),
                  wide = __half2float(wide_down[slot * k + row]);
      if (!std::isfinite(actual) || !std::isfinite(wide)) {
        // Random K-quant scales can push a dot past the FP16 range, where
        // IEEE rounding gives inf. Accept inf only when the reference band
        // reaches the FP16 overflow threshold (65520).
        const auto expected =
            HalfDot(down_type, down, std::size_t(ids[slot]) * k + row,
                    std::span(paired).subspan(slot * m, m), decoded);
        const auto overflow = [&](float value) {
          return std::isinf(value) &&
                 std::signbit(value) == std::signbit(expected.value) &&
                 std::abs(expected.value) + expected.error >= 65520.0F;
        };
        if (overflow(actual) && overflow(wide))
          continue;
        std::cerr << label << " non-finite row at slot " << slot << " row "
                  << row << ": " << actual << " wide " << wide << " CPU "
                  << expected.value << '\n';
        return false;
      }
      if (actual == wide && row != slot % k && row != 0 && row + 1 != k)
        continue;
      auto expected = HalfDot(down_type, down, std::size_t(ids[slot]) * k + row,
                              std::span(paired).subspan(slot * m, m), decoded);
      if (!HalfCovers(expected, output[i]) ||
          !HalfCovers(expected, wide_down[slot * k + row])) {
        std::cerr << label << " Q8 CPU disagreement at slot " << slot << " row "
                  << row << '\n';
        return false;
      }
    }
    return true;
  };
  for (std::uint32_t tile : {16U, 48U}) {
    ok = check_down(0, RoutedDown(all, d_down, down_type, d_act, k, m, tile),
                    name + " down 128 vs " + std::to_string(tile)) &&
         ok;
  }
  // Short passes: a restored prompt's tail, ragged middle chunks, and the
  // smallest wide passes.
  for (const auto [first, count] :
       {std::array<std::size_t, 2>{n_tokens - 7, 7},
        std::array<std::size_t, 2>{n_tokens - 1, 1},
        std::array<std::size_t, 2>{n_tokens - 9, 9},
        std::array<std::size_t, 2>{300, 33},
        std::array<std::size_t, 2>{701, 95},
        std::array<std::size_t, 2>{1000, 96}, std::array<std::size_t, 2>{8, 8},
        std::array<std::size_t, 2>{1, 1023},
        std::array<std::size_t, 2>{0, 1024},
        std::array<std::size_t, 2>{n_tokens - 1025, 1025}}) {
    const Routing part(ids, first, count, used, experts);
    const std::string what = name + " " + std::to_string(count) +
                             "-token pass at " + std::to_string(first);
    const std::uint32_t tile = count <= 8 ? 16 : 48;
    const auto gated = SeparateSwiglu(part, d_gate, d_up, gate_type,
                                      d_x + first * k, m, k, tile);
    ok = check_gate(first * used, gated) && ok;
    const auto short_down = RoutedDown(part, d_down, down_type,
                                       d_act + first * used * m, k, m, tile);
    ok = check_down(first * used, short_down, what + " down") && ok;
    if (count > 8) {
      ok = check_gate(first * used, PairedSwiglu(part, d_gate, d_up, gate_type,
                                                 d_x + first * k, m, k)) &&
           ok;
      ok = check_down(first * used,
                      RoutedDown(part, d_down, down_type,
                                 d_act + first * used * m, k, m, 128),
                      what + " wide down") &&
           ok;
    }
  }
  for (void* p : {static_cast<void*>(d_gate), static_cast<void*>(d_up),
                  static_cast<void*>(d_down), static_cast<void*>(d_x),
                  static_cast<void*>(d_act)})
    (void)hipFree(p);
  return ok;
}

}  // namespace

int main() {
  try {
    bool routes = true;
    for (const auto gate : {q::WeightType::kQ4_K, q::WeightType::kQ5_K})
      for (const auto down : {q::WeightType::kQ5_1, q::WeightType::kQ8_0})
        routes = CheckPassRoutes(gate, down) && routes;
    // Qwen4-35B-A3B: 256 experts, top 8, 512 x 2048, Q5_K down (its 128-row
    // tiles on the shared indexed projection) and the Q8_0 re-encoded down.
    for (const auto gate : {q::WeightType::kQ4_K, q::WeightType::kQ5_K})
      for (const auto down : {q::WeightType::kQ5_K, q::WeightType::kQ8_0})
        routes = CheckPassRoutes(gate, down, nullptr, nullptr, 256,
                                 kQwen4Experts, 2049) &&
                 routes;
    if (!routes)
      throw std::runtime_error("routed expert rows depend on the pass route");
    // Qwen4 Q5_K down view: single-expert slot rows, 2048 x 512.
    for (std::uint32_t tile : {16U, 48U})
      routes = Ok(Run(q::WeightType::kQ5_K, 3000, 1, 64, 2048, 512,
                      0x5A5A0D00U + tile, tile)) &&
               routes;
    if (!routes)
      throw std::runtime_error("Q5_K down view exceeds its tolerance");
    ReportVectorAccuracy();
    CheckVectorGrouping();
    CheckVectorGrouping(true);
    CheckPairedIndexed();
    bool ok = true;
    // Gate/up view: 64 experts, top-10, 640 x 2560 Q4_K.
    ok = Ok(Run(q::WeightType::kQ4_K, 300, 10, 64, 640, 2560, 0x1234ABCDU)) &&
         ok;
    // Down view: single-expert slot rows, 2560 x 640 Q5_1.
    ok = Ok(Run(q::WeightType::kQ5_1, 3000, 1, 64, 2560, 640, 0x0BADF00DU,
                128)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ5_1, 97, 1, 8, 129, 640, 0x51516464U, 128)) &&
         ok;
    // Q5_K gate/up view (one layer).
    ok = Ok(Run(q::WeightType::kQ5_K, 300, 10, 64, 640, 2560, 0x5A5A0001U)) &&
         ok;
    // Q8_0 down view (five layers keep Q8_0 down projections).
    ok = Ok(Run(q::WeightType::kQ8_0, 3000, 1, 64, 2560, 640, 0x0C0FFEE0U,
                128)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ8_0, 97, 1, 8, 129, 640, 0x0C0FFEE1U, 128)) &&
         ok;
    // Odd block count, partial output tile, token gather and masked padding.
    for (auto rows : {16u, 48u, 128u})
      ok = Ok(Run(q::WeightType::kQ8_0, 17, 3, 8, 65, 96, 0xC0FFEE2U, rows,
                  2.0F, true)) &&
           ok;
    // Ragged rows against the 128-row tile and a tiny batch.
    ok = Ok(Run(q::WeightType::kQ4_K, 40, 4, 8, 201, 512, 0xDEADBEEFU)) && ok;
    // Paired waves must retain unsaturated SiLU arithmetic and protect the
    // last odd output row in short and partial token groups.
    for (auto type : {q::WeightType::kQ4_K, q::WeightType::kQ5_K}) {
      for (std::size_t rows : {1U, 8U, 9U, 32U, 33U, 65U, 129U}) {
        ok = Ok(Run(type, rows, 1, 1, 65, 256, 0x5A1711U, 48, 0.002F)) && ok;
      }
    }
    // The 16-row tile (small buckets) on every type.
    ok = Ok(Run(q::WeightType::kQ4_K, 300, 10, 64, 640, 2560, 0x16161616U,
                16)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ5_K, 300, 10, 64, 640, 2560, 0x16160002U,
                16)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ5_1, 3000, 1, 64, 2560, 640, 0x16160003U,
                16)) &&
         ok;
    ok = Ok(Run(q::WeightType::kQ8_0, 3000, 1, 64, 2560, 640, 0x16160004U,
                16)) &&
         ok;
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
