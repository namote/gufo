#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/kernels/rocm/mmq/qfn_mmq.h"
#include "tests/models/qwen4exp/q8_projection_reference.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

constexpr std::uint32_t kTokens = 19;
constexpr std::uint32_t kHidden = 2560;
constexpr std::uint32_t kStreams = 4;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
  }
}

template<typename T>
class HipBuffer {
public:
  explicit HipBuffer(std::size_t count) : count_(count) {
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
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = scale *
            static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0F;
  }
  return values;
}

void Upload(HipBuffer<float>* destination, const std::vector<float>& source) {
  CheckHip(hipMemcpy(destination->get(), source.data(), destination->bytes(),
                     hipMemcpyHostToDevice),
           "upload");
}

std::vector<float> Download(HipBuffer<float>* source, std::size_t count) {
  std::vector<float> values(count);
  CheckHip(hipMemcpy(values.data(), source->get(), source->bytes(),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

// Fusing the projection must preserve every downstream representation,
// including the inject partials' reduction order and quantization ties.
void CheckFusedProjection(std::uint32_t tokens) {
  constexpr std::size_t kRank = 320;
  constexpr std::size_t kDim = kStreams * kHidden;
  const std::size_t mixed_count = static_cast<std::size_t>(tokens) * kHidden;
  const std::size_t inject_count = static_cast<std::size_t>(tokens) * kStreams *
                                   q::HcInjectPartsVec4(kHidden);
  const std::size_t q8_bytes = q::Q8TiledBytes(tokens, kHidden);
  const auto low =
      MakeValues(static_cast<std::size_t>(tokens) * kRank, 0x12345678U, 1.0F);
  const auto norm =
      MakeValues(static_cast<std::size_t>(tokens) * kDim, 0x87654321U, 0.5F);
  std::vector<__half> low_half(low.size()), norm_half(norm.size());
  std::transform(low.begin(), low.end(), low_half.begin(),
                 [](float v) { return __float2half_rn(v); });
  std::transform(norm.begin(), norm.end(), norm_half.begin(),
                 [](float v) { return __float2half_rn(v); });
  std::vector<std::uint8_t> weights(kDim * (kRank / 32) * 34);
  std::uint32_t seed = 0xABCD0123U;
  for (std::size_t block = 0; block < weights.size() / 34; ++block) {
    const __half scale = __float2half_rn(
        static_cast<float>(1 + NextRandom(&seed) % 13) / 2048.0F);
    std::memcpy(weights.data() + block * 34, &scale, sizeof(scale));
    for (std::size_t j = 0; j < 32; ++j) {
      weights[block * 34 + 2 + j] = static_cast<std::uint8_t>(
          static_cast<int>(NextRandom(&seed) % 255) - 127);
    }
  }
  HipBuffer<std::uint8_t> d_up(weights.size());
  HipBuffer<__half> d_low(low.size()), d_norm(norm.size());
  HipBuffer<float> d_inject_w(kStreams * kDim);
  HipBuffer<float> d_gate(norm.size()), d_ref(mixed_count), d_out(mixed_count);
  HipBuffer<__half> d_ref_half(mixed_count), d_out_half(mixed_count);
  constexpr std::size_t guard = 64;
  HipBuffer<std::uint8_t> d_ref_q8(q8_bytes + guard),
      d_out_q8(q8_bytes + guard);
  HipBuffer<float> d_ref_inject(inject_count), d_out_inject(inject_count);
  CheckHip(hipMemcpy(d_up.get(), weights.data(), d_up.bytes(),
                     hipMemcpyHostToDevice),
           "up weights");
  CheckHip(hipMemcpy(d_low.get(), low_half.data(), d_low.bytes(),
                     hipMemcpyHostToDevice),
           "low rank input");
  CheckHip(hipMemcpy(d_norm.get(), norm_half.data(), d_norm.bytes(),
                     hipMemcpyHostToDevice),
           "normalized streams");
  const auto inject_w = MakeValues(kStreams * kDim, 0xDEADBEEFU, 0.1F);
  Upload(&d_inject_w, inject_w);
  CheckHip(hipMemset(d_ref_q8.get(), 0, d_ref_q8.bytes()),
           "clear reference Q8");
  if (!q::DenseF16Gemm(d_up.get(), d_low.get(), d_gate.get(), tokens, kDim,
                       kRank, nullptr)) {
    throw std::runtime_error("HC reference projection rejected");
  }
  q::HcMixEpilogueVec4F16(d_norm.get(), d_gate.get(), d_inject_w.get(),
                          d_ref.get(), d_ref_half.get(), d_ref_q8.get(),
                          d_ref_inject.get(), tokens, kHidden, nullptr);
  const auto host = []<typename T>(HipBuffer<T>& buffer) {
    std::vector<T> values(buffer.bytes() / sizeof(T));
    CheckHip(hipMemcpy(values.data(), buffer.get(), buffer.bytes(),
                       hipMemcpyDeviceToHost),
             "HC download");
    return values;
  };
  const auto baseline = host(d_ref);
  const auto check = [&](unsigned outputs) {
    const auto mixed = host(d_out);
    const auto tiled =
        outputs & 2 ? host(d_out_q8) : std::vector<std::uint8_t>{};
    if (!tiled.empty() && std::any_of(tiled.begin() + q8_bytes, tiled.end(),
                                      [](auto b) { return b != 0xFF; }))
      throw std::runtime_error("HC mix wrote past its Q8 output");
    gufo::tests::q8_projection::CheckMix(
        weights, low_half, norm_half, inject_w, kHidden, kRank, baseline, mixed,
        outputs & 1 ? host(d_out_half) : std::vector<__half>{}, tiled,
        outputs & 4 ? host(d_out_inject) : std::vector<float>{});
  };
  // Small case covers all optional outputs; the large ragged case also
  // replays the full path to catch cross-block races and tail writes.
  const unsigned first = tokens == 96 ? 0 : 7;
  const unsigned end = tokens == 96 ? 8 : 9;
  for (unsigned iteration = first; iteration < end; ++iteration) {
    const unsigned outputs = std::min(iteration, 7U);
    CheckHip(hipMemset(d_out.get(), 0xFF, d_out.bytes()), "HC output poison");
    CheckHip(hipMemset(d_out_half.get(), 0xFF, d_out_half.bytes()),
             "HC half poison");
    CheckHip(hipMemset(d_out_q8.get(), 0xFF, d_out_q8.bytes()),
             "HC quantized poison");
    CheckHip(hipMemset(d_out_inject.get(), 0xFF, d_out_inject.bytes()),
             "HC inject poison");
    if (!q::HcMixF16Gemm(d_up.get(), d_low.get(), d_norm.get(),
                         outputs & 4 ? d_inject_w.get() : nullptr, d_out.get(),
                         outputs & 1 ? d_out_half.get() : nullptr,
                         outputs & 2 ? d_out_q8.get() : nullptr,
                         outputs & 4 ? d_out_inject.get() : nullptr, tokens,
                         kHidden, kRank, nullptr)) {
      throw std::runtime_error("HC fused projection rejected");
    }
    check(outputs);
  }
  gufo::tests::q8_projection::CheckMix(
      weights, low_half, norm_half, inject_w, kHidden, kRank, host(d_out),
      baseline, host(d_ref_half), host(d_ref_q8), host(d_ref_inject));
  CheckHip(hipMemset(d_out_half.get(), 0xFF, d_out_half.bytes()),
           "HC F16-only poison");
  CheckHip(hipMemset(d_out_inject.get(), 0xFF, d_out_inject.bytes()),
           "HC F16-only inject poison");
  if (!q::HcMixF16Gemm(d_up.get(), d_low.get(), d_norm.get(), d_inject_w.get(),
                       nullptr, d_out_half.get(), nullptr, d_out_inject.get(),
                       tokens, kHidden, kRank, nullptr))
    throw std::runtime_error("HC F16-only projection rejected");
  check(5);
}

// A wide prefill pass gets the FFN mixer's inject partials from the
// attention combine (HcCombineF16 with inject_w); a short pass over the same
// rows computes them in the mixer epilogue (HcMixEpilogueVec4F16, and
// HcMixF16Gemm from 96 rows). Each token's partials must not depend on which
// pass computes them, bit for bit: a 1-ulp difference changes the stream
// weights of the next combine and with them the greedy tokens.
void CheckFusedInjectPartials(std::uint32_t tokens) {
  constexpr std::size_t kRank = 320;
  constexpr std::size_t kDim = kStreams * kHidden;
  constexpr float kEps = 1e-6F;
  const std::uint32_t parts = q::HcInjectPartsVec4(kHidden);
  const std::size_t rows = std::size_t{tokens} * kDim;
  const std::size_t inject_count = std::size_t{tokens} * kStreams * parts;
  HipBuffer<float> d_res(rows), d_block(std::size_t{tokens} * kHidden);
  HipBuffer<float> d_inject(inject_count), d_gamma(kDim);
  HipBuffer<float> d_inject_w(kStreams * kDim), d_defer(tokens * kStreams);
  HipBuffer<float> d_fused(inject_count), d_epilogue(inject_count);
  HipBuffer<float> d_gemm(inject_count), d_gate(rows);
  HipBuffer<float> d_mixed(std::size_t{tokens} * kHidden);
  HipBuffer<__half> d_xn(rows);
  Upload(&d_res, MakeValues(rows, 0x51CE0001U + tokens, 0.8F));
  Upload(&d_block,
         MakeValues(std::size_t{tokens} * kHidden, 0x51CE0002U, 0.3F));
  Upload(&d_inject, MakeValues(inject_count, 0x51CE0003U, 2.0F));
  auto gamma = MakeValues(kDim, 0x51CE0004U, 0.5F);
  for (float& g : gamma)
    g += 1.0F;
  Upload(&d_gamma, gamma);
  Upload(&d_inject_w, MakeValues(kStreams * kDim, 0x51CE0005U, 0.05F));
  Upload(&d_gate, MakeValues(rows, 0x51CE0006U, 2.0F));
  if (!q::HcCombineF16(d_res.get(), d_block.get(), d_inject.get(), parts,
                       d_gamma.get(), d_xn.get(), nullptr, tokens, kHidden,
                       kStreams, kEps, nullptr, d_defer.get(), d_fused.get(),
                       d_inject_w.get()))
    throw std::runtime_error("deferring HC combine rejected");
  q::HcMixEpilogueVec4F16(d_xn.get(), d_gate.get(), d_inject_w.get(),
                          d_mixed.get(), nullptr, nullptr, d_epilogue.get(),
                          tokens, kHidden, nullptr);
  const auto fused = Download(&d_fused, inject_count);
  const auto epilogue = Download(&d_epilogue, inject_count);
  std::size_t diffs = 0;
  for (std::size_t i = 0; i < inject_count; ++i)
    diffs += std::memcmp(&fused[i], &epilogue[i], sizeof(float)) != 0;
  std::cout << "HC inject partials, fused combine vs mixer epilogue at "
            << tokens << " tokens: " << diffs << " of " << inject_count
            << " differ\n";
  if (diffs != 0)
    throw std::runtime_error("HC inject partials depend on the pass route");
  if (tokens >= 96) {
    // The fused projection's partials (HcMixF16Gemm) over the same norm.
    std::vector<std::uint8_t> weights(kDim * (kRank / 32) * 34, 0);
    HipBuffer<std::uint8_t> d_up(weights.size());
    HipBuffer<__half> d_low(std::size_t{tokens} * kRank);
    CheckHip(hipMemcpy(d_up.get(), weights.data(), d_up.bytes(),
                       hipMemcpyHostToDevice),
             "zero up weights");
    CheckHip(hipMemset(d_low.get(), 0, d_low.bytes()), "zero low rank");
    if (!q::HcMixF16Gemm(d_up.get(), d_low.get(), d_xn.get(), d_inject_w.get(),
                         d_mixed.get(), nullptr, nullptr, d_gemm.get(), tokens,
                         kHidden, kRank, nullptr))
      throw std::runtime_error("HC fused projection rejected");
    const auto gemm = Download(&d_gemm, inject_count);
    if (std::memcmp(gemm.data(), fused.data(), inject_count * sizeof(float)))
      throw std::runtime_error("HC projection inject partials differ");
    std::cout << "HC inject partials, fused projection equal at " << tokens
              << " tokens\n";
  }
}

}  // namespace

/// Random Q8_0 blocks (F16 scale, 32 codes) for `blocks` blocks: scales of
/// 1 to 64 `step`s, every 17th block with a zero scale.
std::vector<std::uint8_t> MakeQ8_0(std::size_t blocks, std::uint32_t seed,
                                   float step = 1.0e-3F) {
  std::vector<std::uint8_t> bytes(blocks * 34);
  for (std::size_t b = 0; b < blocks; ++b) {
    const float d = b % 17 == 3
                        ? 0.0F
                        : step * static_cast<float>(1 + NextRandom(&seed) % 64);
    const __half h = __float2half(d);
    std::memcpy(bytes.data() + b * 34, &h, 2);
    for (int i = 0; i < 32; ++i)
      bytes[b * 34 + 2 + i] = static_cast<std::uint8_t>(NextRandom(&seed));
  }
  return bytes;
}

template<typename T>
std::vector<T> DownloadRaw(const T* source, std::size_t count) {
  std::vector<T> values(count);
  CheckHip(hipMemcpy(values.data(), source, count * sizeof(T),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

// Check the active Q8_1 scale, sum and nearest code against the float row.
std::vector<float> CheckPacked(std::span<const float> values,
                               std::span<const std::uint8_t> packed,
                               std::size_t width, std::size_t stride,
                               std::uint8_t poison) {
  std::vector<float> decoded(values.size());
  for (std::size_t t = 0; t < values.size() / width; ++t) {
    for (std::size_t col = 0; col < width; col += 32) {
      const auto* b = packed.data() + t * stride + col / 32 * 36;
      __half header[2];
      std::memcpy(header, b, sizeof(header));
      float peak = 0;
      int sum = 0;
      for (std::size_t j = 0; j < 32; ++j) {
        const float v = values[t * width + col + j];
        if (!std::isfinite(v))
          throw std::runtime_error("nonfinite HC activation");
        peak = std::max(peak, std::abs(v));
        sum += static_cast<std::int8_t>(b[4 + j]);
      }
      const float step = peak / 127;
      if (__half2float(header[0]) != __half2float(__float2half(step)) ||
          __half2float(header[1]) != __half2float(__float2half(sum * step)))
        throw std::runtime_error("incorrect HC Q8_1 scale or sum");
      for (std::size_t j = 0; j < 32; ++j) {
        const auto code = static_cast<std::int8_t>(b[4 + j]);
        if (std::abs(values[t * width + col + j] - code * step) >
            step * 0.50002F)
          throw std::runtime_error("incorrect HC Q8_1 code");
        decoded[t * width + col + j] = __half2float(header[0]) * code;
      }
    }
    auto padding =
        packed.subspan(t * stride + width / 32 * 36, stride - width / 32 * 36);
    if (std::ranges::any_of(padding,
                            [poison](auto value) { return value != poison; }))
      throw std::runtime_error("HC overwrote Q8_1 padding");
  }
  return decoded;
}

void CheckDecodeMix(
    std::span<const float> xn, std::span<const float> gate,
    std::span<const float> mixed, std::size_t hidden,
    std::span<const float> weight, std::span<const float> inject,
    float mix_roundoff = 16 * std::numeric_limits<float>::epsilon()) {
  for (std::size_t t = 0; t < mixed.size() / hidden; ++t) {
    for (std::size_t h = 0; h < hidden; ++h) {
      float ref = 0, magnitude = 0;
      for (std::size_t stream = 0; stream < 4; ++stream) {
        const auto i = (t * 4 + stream) * hidden + h;
        ref += xn[i] / (1.0F + std::exp(-gate[i]));
        magnitude += std::abs(xn[i]);
      }
      const auto v = mixed[t * hidden + h];
      if (!std::isfinite(v) || std::abs(v - ref / 4) > mix_roundoff * magnitude)
        throw std::runtime_error("incorrect HC mixed activation");
    }
    const auto parts = (hidden + 255) / 256;
    for (std::size_t o = 0; o < 4 && !inject.empty(); ++o)
      for (std::size_t p = 0; p < parts; ++p) {
        double ref = 0, magnitude = 0;
        for (std::size_t s = 0; s < 4; ++s)
          for (std::size_t h = p * 256; h < std::min(hidden, (p + 1) * 256);
               ++h) {
            const double term = double(xn[(t * 4 + s) * hidden + h]) *
                                weight[(o * 4 + s) * hidden + h];
            ref += term;
            magnitude += std::abs(term);
          }
        const auto v = inject[(t * 4 + o) * parts + p];
        if (!std::isfinite(v) ||
            std::abs(v - ref) >
                32 * std::numeric_limits<float>::epsilon() * magnitude)
          throw std::runtime_error("incorrect HC decode inject partial");
      }
  }
}

void CheckDecodeHcSplitInvariance(bool with_inject, std::uint32_t slab_count) {
  constexpr std::uint32_t kRank = 320;
  constexpr std::uint32_t kHcDim = kHidden * kStreams;
  constexpr std::uint32_t kRows = 8;
  const std::uint32_t parts = q::HcInjectParts(kHidden);
  const auto down = MakeQ8_0(std::size_t{kRank} * kHcDim / 32, 0x51EDU);
  const auto up = MakeQ8_0(std::size_t{kHcDim} * kRank / 32, 0x7A11U);
  auto xn = MakeValues(std::size_t{kRows} * kHcDim, 0xC0DEU, 0.5F);
  // A zero block, a signed zero and subnormals in the norm rows.
  for (std::uint32_t i = 0; i < 32; ++i)
    xn[64 + i] = 0.0F;
  xn[200] = -0.0F;
  xn[201] = 1.0e-40F;
  xn[202] = -2.0e-39F;
  const auto inject_w =
      MakeValues(std::size_t{kStreams} * kHcDim, 0xFEEDU, 0.1F);
  std::vector<std::uint16_t> suh(kHidden);
  std::uint32_t seed = 0x5EEDU;
  for (auto& h : suh) {
    const __half v = __float2half(NextRandom(&seed) & 1U ? 1.0F : -1.0F);
    std::memcpy(&h, &v, 2);
  }
  const std::size_t xq_bytes = qfn_mmq_q8_1_bytes(kRows, kHcDim);
  const std::size_t lo_bytes = qfn_mmq_q8_1_bytes(kRows, kRank);
  const std::size_t mixed_bytes = qfn_mmq_q8_1_bytes(kRows, kHidden);
  const std::size_t lo_row_bytes = qfn_mmq_q8_1_bytes(1, kRank);
  const std::size_t mixed_row_bytes = std::size_t{kHidden} / 32 * 36;
  const std::uint32_t lo_cols =
      static_cast<std::uint32_t>(lo_row_bytes / 36 * 32);
  const std::size_t slab = std::size_t{3} * 8 * kHidden;  // three consumers
  void *d_down, *d_up, *d_xq, *d_suh;
  CheckHip(hipMalloc(&d_down, down.size()), "hipMalloc");
  CheckHip(hipMalloc(&d_up, up.size()), "hipMalloc");
  CheckHip(hipMalloc(&d_xq, xq_bytes), "hipMalloc");
  CheckHip(hipMalloc(&d_suh, suh.size() * 2), "hipMalloc");
  CheckHip(hipMemcpy(d_down, down.data(), down.size(), hipMemcpyHostToDevice),
           "upload");
  CheckHip(hipMemcpy(d_up, up.data(), up.size(), hipMemcpyHostToDevice),
           "upload");
  CheckHip(hipMemcpy(d_suh, suh.data(), suh.size() * 2, hipMemcpyHostToDevice),
           "upload");
  HipBuffer<float> d_xn(std::size_t{kRows} * kHcDim);
  HipBuffer<float> d_inject_w(std::size_t{kStreams} * kHcDim);
  Upload(&d_xn, xn);
  Upload(&d_inject_w, inject_w);
  HipBuffer<float> lo(std::size_t{kRows} * kRank);
  HipBuffer<float> gate(std::size_t{kRows} * kHcDim);
  HipBuffer<float> mixed(std::size_t{kRows} * kHidden);
  HipBuffer<float> inject(std::size_t{kRows} * kStreams * parts);
  HipBuffer<std::uint8_t> lo_q8(lo_bytes);
  HipBuffer<float> fused_lo(std::size_t{kRows} * kRank);
  HipBuffer<std::uint8_t> fused_lo_q8(lo_bytes);
  HipBuffer<std::uint8_t> mixed_q8(mixed_bytes);
  HipBuffer<std::uint16_t> slabs(slab);
  CheckHip(hipMemset(lo_q8.get(), 0, lo_bytes), "memset");
  CheckHip(hipMemset(mixed_q8.get(), 0, mixed_bytes), "memset");
  CheckHip(hipMemset(slabs.get(), 0, slab * 2), "memset");
  const float scale = 1.0F / kStreams;
  const float* inject_w_ptr = with_inject ? d_inject_w.get() : nullptr;
  for (std::uint32_t rows = 1; rows <= kRows; ++rows) {
    if (qfn_mmq_quantize_q8_1(d_xn.get(), d_xq, static_cast<int>(rows),
                              static_cast<int>(kHcDim), nullptr) != 0)
      throw std::runtime_error("quantize_q8_1 failed");
    // Poison every output so a launch that writes nothing cannot pass with
    // the previous width's row 0.
    CheckHip(hipMemset(lo.get(), 0xFF, lo.bytes()), "memset");
    CheckHip(hipMemset(gate.get(), 0xFF, gate.bytes()), "memset");
    CheckHip(hipMemset(mixed.get(), 0xFF, mixed.bytes()), "memset");
    CheckHip(hipMemset(inject.get(), 0xFF, inject.bytes()), "memset");
    CheckHip(hipMemset(lo_q8.get(), 0xFF, lo_bytes), "memset");
    CheckHip(hipMemset(fused_lo.get(), 0xFF, fused_lo.bytes()), "memset");
    CheckHip(hipMemset(fused_lo_q8.get(), 0xFF, lo_bytes), "memset");
    CheckHip(hipMemset(mixed_q8.get(), 0xFF, mixed_bytes), "memset");
    q::Exl3InputSlabs s{};
    s.suh[0] = static_cast<const std::uint16_t*>(d_suh);
    s.suh[1] = static_cast<const std::uint16_t*>(d_suh);
    s.suh[2] = static_cast<const std::uint16_t*>(d_suh);
    s.out = slabs.get();
    s.count = slab_count;
    s.pass_rows = rows;
    s.k = kHidden;
    if (qfn_mmq_q8_0_dense_vec_preq(
            d_down, nullptr, d_xq, lo.get(), static_cast<int>(kRank),
            static_cast<int>(rows), static_cast<int>(kHcDim), nullptr) != 0 ||
        !q::SiluScaleQ8_1(lo.get(), scale, rows, kRank, lo_cols, lo_q8.get(),
                          nullptr) ||
        qfn_mmq_q8_0_dense_vec_preq(
            d_up, nullptr, lo_q8.get(), gate.get(), static_cast<int>(kHcDim),
            static_cast<int>(rows), static_cast<int>(kRank), nullptr) != 0)
      throw std::runtime_error("decode HC projections failed");
    const bool rotated = q::HcMixEpilogue(
        d_xn.get(), gate.get(), inject_w_ptr, mixed.get(), inject.get(), rows,
        kHidden, kStreams, nullptr, mixed_q8.get(), s);
    if (!q::HcDownSiluQ8_1(d_down, d_xq, fused_lo.get(), scale, rows, lo_cols,
                           fused_lo_q8.get(), nullptr, kHcDim, kRank))
      throw std::runtime_error("fused HC down rejected");
    CheckHip(hipGetLastError(), "decode HC launch");
    CheckHip(hipDeviceSynchronize(), "decode HC");
    const auto lo_a = DownloadRaw(lo.get(), rows * kRank);
    const auto lo_b = DownloadRaw(fused_lo.get(), rows * kRank);
    const auto xn_live = std::span(xn).first(rows * kHcDim);
    gufo::tests::q8_projection::CheckRows<float>(
        down, xn_live, lo_a, lo_b, kRank, kHcDim, "HC split/fused down", true);
    const auto packed =
        CheckPacked(lo_a, DownloadRaw(lo_q8.get(), rows * lo_row_bytes), kRank,
                    lo_row_bytes, 0xFF);
    CheckPacked(lo_b, DownloadRaw(fused_lo_q8.get(), rows * lo_row_bytes),
                kRank, lo_row_bytes, 0xFF);
    const auto gates = DownloadRaw(gate.get(), rows * kHcDim);
    gufo::tests::q8_projection::CheckRows<float>(up, packed, gates, gates,
                                                 kHcDim, kRank, "HC decode up");
    const auto mix = DownloadRaw(mixed.get(), rows * kHidden);
    CheckDecodeMix(xn_live, gates, mix, kHidden, inject_w,
                   with_inject
                       ? DownloadRaw(inject.get(), rows * kStreams * parts)
                       : std::vector<float>{});
    CheckPacked(mix, DownloadRaw(mixed_q8.get(), rows * mixed_row_bytes),
                kHidden, mixed_row_bytes, 0xFF);
    if (rotated != (slab_count != 0))
      throw std::runtime_error("incorrect HC rotation status");
  }
  (void)hipFree(d_down);
  (void)hipFree(d_up);
  (void)hipFree(d_xq);
  (void)hipFree(d_suh);
}

template<typename T>
std::vector<std::uint8_t> Bytes(HipBuffer<T>* buffer) {
  std::vector<std::uint8_t> bytes(buffer->bytes());
  CheckHip(hipMemcpy(bytes.data(), buffer->get(), bytes.size(),
                     hipMemcpyDeviceToHost),
           "download bytes");
  return bytes;
}

/// The one-launch GGUF decode mixer (HcMixQ8Fused, upstream #894/#1459)
/// against the separate decode kernels it replaces, byte for byte:
/// MoeEpilogue (with `with_moe`), HcCombineQ8_1, the Q8_0 down GEMV,
/// SiluScaleQ8_1, the Q8_0 up GEMV and HcMixEpilogue with mixed's Q8_1 rows.
/// Three eager launches, an in-place inject launch and three graph replays
/// from poisoned outputs, all on one `state` shared with every other call
/// (the counters must be back at zero after each launch). `with_next` also
/// warms a weight buffer, which must stay unchanged and change nothing.
/// `qwen4` tests the 2048-wide geometry of the same kernel (hidden 2048,
/// rank 256) against the same separate kernels at that geometry.
void CheckFusedDecodeMixer(void* state, std::uint32_t tokens, bool with_inject,
                           float input_scale, bool with_moe, bool with_next,
                           bool one_part = false, bool qwen4 = false) {
  const std::uint32_t hidden = qwen4 ? 2048 : kHidden;
  const std::uint32_t kRank = qwen4 ? 256 : 320;
  const std::size_t kDim = std::size_t{kStreams} * hidden;
  constexpr float kEps = 1e-6F;
  // The combine reads `parts` partials per logit: the previous mixer's
  // HcInjectParts, or one (a mixer without F32 inject weights before it).
  const std::uint32_t parts = one_part ? 1 : q::HcInjectParts(hidden);
  const std::uint32_t lo_cols =
      static_cast<std::uint32_t>(qfn_mmq_q8_1_bytes(1, kRank) / 36 * 32);
  const std::size_t rows = std::size_t{tokens} * kDim;
  const std::size_t mixed_count = std::size_t{tokens} * hidden;
  const std::size_t inject_count = std::size_t{tokens} * kStreams * parts;
  // About upstream's weight scale. At 1e-3 steps a quarter of a down sum
  // falls below -88 for about one lo value in ten, where SiLU's __expf
  // overflows to an exact zero and the signal guard below fails.
  const auto down = MakeQ8_0(kRank * kDim / 32, 0x5EED0001U + tokens, 1.0e-4F);
  const auto up = MakeQ8_0(kDim * kRank / 32, 0x5EED0002U + tokens, 1.0e-4F);
  const auto res = MakeValues(rows, 0x0123ABCDU + tokens, input_scale);
  const auto block_out =
      MakeValues(mixed_count, 0x0BADF00DU + tokens, 0.25F * input_scale);
  const auto inject = MakeValues(inject_count, 0xC0FFEE00U + tokens, 0.05F);
  auto gamma = MakeValues(kDim, 0x6A6A6A6AU, 0.25F);
  for (float& g : gamma)
    g += 1.0F;
  const auto inject_w = MakeValues(kStreams * kDim, 0x1F1F1F1FU, 0.02F);

  HipBuffer<std::uint8_t> d_down(down.size()), d_up(up.size());
  CheckHip(
      hipMemcpy(d_down.get(), down.data(), down.size(), hipMemcpyHostToDevice),
      "down weights");
  CheckHip(hipMemcpy(d_up.get(), up.data(), up.size(), hipMemcpyHostToDevice),
           "up weights");
  HipBuffer<float> d_block_out(mixed_count), d_inject(inject_count);
  HipBuffer<float> d_gamma(kDim), d_inject_w(kStreams * kDim);
  Upload(&d_block_out, block_out);
  // The MoE epilogue's operands: ten (Qwen4: eight) slot rows per token,
  // their weights, the shared expert's rows and its gate logit, one of 513
  // (257) router columns.
  const std::uint32_t kSlots = qwen4 ? 8 : 10;
  const std::uint32_t kGateStride = qwen4 ? 257 : 513;
  const std::size_t slot_count = mixed_count * kSlots;
  HipBuffer<float> d_moe_rows(slot_count),
      d_moe_w(std::size_t{tokens} * kSlots);
  HipBuffer<float> d_moe_shared(mixed_count);
  HipBuffer<float> d_moe_gate(std::size_t{tokens} * kGateStride);
  HipBuffer<float> d_moe_out(mixed_count);
  if (with_moe) {
    Upload(&d_moe_rows,
           MakeValues(slot_count, 0x0E0E0000U + tokens, 0.5F * input_scale));
    auto w =
        MakeValues(std::size_t{tokens} * kSlots, 0x0E0E1000U + tokens, 0.05F);
    for (float& v : w)
      v += 0.1F;
    Upload(&d_moe_w, w);
    Upload(&d_moe_shared,
           MakeValues(mixed_count, 0x0E0E2000U + tokens, 0.25F * input_scale));
    Upload(&d_moe_gate, MakeValues(std::size_t{tokens} * kGateStride,
                                   0x0E0E3000U + tokens, 2.0F));
    // The reference's block_out is the separate epilogue's.
    q::MoeEpilogue(d_moe_rows.get(), d_moe_w.get(), d_moe_shared.get(),
                   d_moe_gate.get() + kGateStride - 1, kGateStride,
                   d_block_out.get(), tokens, kSlots, hidden, nullptr);
    CheckHip(hipDeviceSynchronize(), "MoE epilogue reference");
  }
  Upload(&d_inject, inject);
  Upload(&d_gamma, gamma);
  Upload(&d_inject_w, inject_w);
  HipBuffer<float> d_gate(rows);
  // A weight head the idle blocks read: 1 MiB plus a partial chunk.
  constexpr std::size_t kNextBytes = (std::size_t{1} << 20) + 48;
  const auto next = MakeQ8_0(kNextBytes / 34 + 1, 0x4E455854U);
  HipBuffer<std::uint8_t> d_next(next.size());
  CheckHip(
      hipMemcpy(d_next.get(), next.data(), next.size(), hipMemcpyHostToDevice),
      "next weights");

  struct Outputs {
    Outputs(std::uint32_t n, std::uint32_t lo_q8_cols, std::uint32_t width,
            std::uint32_t low_rank)
        : res(std::size_t{n} * kStreams * width),
          xn(std::size_t{n} * kStreams * width),
          xn_q8(qfn_mmq_q8_1_bytes(static_cast<int>(n),
                                   static_cast<int>(kStreams * width))),
          lo(std::size_t{n} * low_rank),
          lo_q8(qfn_mmq_q8_1_bytes(static_cast<int>(n), lo_q8_cols)),
          mixed(std::size_t{n} * width),
          mixed_q8(qfn_mmq_q8_1_bytes(static_cast<int>(n), width)),
          inject(std::size_t{n} * kStreams * q::HcInjectParts(width)) {}
    HipBuffer<float> res, xn;
    HipBuffer<std::uint8_t> xn_q8;
    HipBuffer<float> lo;
    HipBuffer<std::uint8_t> lo_q8;
    HipBuffer<float> mixed;
    HipBuffer<std::uint8_t> mixed_q8;
    HipBuffer<float> inject;
  };
  // Poisons every output (a skipped write cannot match) and reloads res.
  const auto reset = [&](Outputs* o, unsigned char poison) {
    CheckHip(hipMemset(o->xn.get(), poison, o->xn.bytes()), "poison");
    CheckHip(hipMemset(o->xn_q8.get(), poison, o->xn_q8.bytes()), "poison");
    CheckHip(hipMemset(o->lo.get(), poison, o->lo.bytes()), "poison");
    CheckHip(hipMemset(o->lo_q8.get(), poison, o->lo_q8.bytes()), "poison");
    CheckHip(hipMemset(o->mixed.get(), poison, o->mixed.bytes()), "poison");
    CheckHip(hipMemset(o->mixed_q8.get(), poison, o->mixed_q8.bytes()),
             "poison");
    CheckHip(hipMemset(o->inject.get(), poison, o->inject.bytes()), "poison");
    Upload(&o->res, res);
    if (with_moe)
      CheckHip(hipMemset(d_moe_out.get(), poison, d_moe_out.bytes()), "poison");
  };
  const float* w_inject = with_inject ? d_inject_w.get() : nullptr;
  // Exercise the unfused executor with the same packed HC inputs as the
  // fused path. Both outputs are checked against the CPU projection.
  Outputs ref(tokens, lo_cols, hidden, kRank),
      out(tokens, lo_cols, hidden, kRank);
  reset(&ref, 0x5A);
  if (!q::HcCombineQ8_1(ref.res.get(), d_block_out.get(), d_inject.get(), parts,
                        d_gamma.get(), ref.xn.get(), ref.xn_q8.get(), tokens,
                        hidden, kStreams, kEps, nullptr) ||
      qfn_mmq_q8_0_dense_vec_preq(d_down.get(), nullptr, ref.xn_q8.get(),
                                  ref.lo.get(), kRank, static_cast<int>(tokens),
                                  kDim, nullptr) != 0 ||
      !q::SiluScaleQ8_1(ref.lo.get(), 1.0F / kStreams, tokens, kRank, lo_cols,
                        ref.lo_q8.get(), nullptr) ||
      qfn_mmq_q8_0_dense_vec_preq(d_up.get(), nullptr, ref.lo_q8.get(),
                                  d_gate.get(), kDim, static_cast<int>(tokens),
                                  kRank, nullptr) != 0)
    throw std::runtime_error("decode mixer reference rejected");
  q::HcMixEpilogue(ref.xn.get(), d_gate.get(), w_inject, ref.mixed.get(),
                   with_inject ? ref.inject.get() : nullptr, tokens, hidden,
                   kStreams, nullptr, ref.mixed_q8.get());
  CheckHip(hipDeviceSynchronize(), "decode mixer reference");

  q::HcFusedMix mix{d_down.get(),
                    d_up.get(),
                    out.res.get(),
                    d_block_out.get(),
                    d_inject.get(),
                    parts,
                    d_gamma.get(),
                    out.xn.get(),
                    out.xn_q8.get(),
                    out.lo.get(),
                    out.lo_q8.get(),
                    lo_cols,
                    w_inject,
                    out.mixed.get(),
                    out.mixed_q8.get(),
                    with_inject ? out.inject.get() : nullptr,
                    hidden,
                    kStreams,
                    kRank,
                    kEps,
                    1.0F / kStreams};
  if (with_next) {
    mix.next = d_next.get();
    mix.next_bytes = kNextBytes / 16 * 16;
  }
  if (with_moe) {
    mix.block_out = d_moe_out.get();
    mix.moe_out = d_moe_rows.get();
    mix.moe_block_out = d_moe_out.get();
    mix.moe_weights = d_moe_w.get();
    mix.moe_shared = d_moe_shared.get();
    mix.moe_gate = d_moe_gate.get() + kGateStride - 1;
    mix.moe_gate_stride = kGateStride;
    mix.moe_k = kSlots;
  }
  const std::string what =
      std::to_string(tokens) + " tokens, inject " +
      std::to_string(with_inject) + ", MoE " + std::to_string(with_moe) +
      ", next " + std::to_string(with_next) + ", parts " +
      std::to_string(parts) + ", scale " + std::to_string(input_scale);
  const auto compare = [&](const char* when, std::uint8_t poison) {
    const auto check = [&](auto& a, auto& b, const char* name) {
      if (Bytes(&a) != Bytes(&b))
        throw std::runtime_error(std::string("fused decode mixer changed ") +
                                 name + " (" + when + ", " + what + ")");
    };
    check(ref.res, out.res, "res");
    check(ref.xn, out.xn, "xn");
    const auto norm = Download(&out.xn, rows);
    const auto low = Download(&out.lo, tokens * kRank);
    const auto split_low = Download(&ref.lo, tokens * kRank);
    const auto x_stride = kDim / 32 * 36;
    const auto lo_stride = lo_cols / 32 * 36;
    const auto mix_stride = hidden / 32 * 36;
    const auto packed_input =
        CheckPacked(norm, Bytes(&out.xn_q8), kDim, x_stride, poison);
    CheckPacked(Download(&ref.xn, rows), Bytes(&ref.xn_q8), kDim, x_stride,
                0x5A);
    gufo::tests::q8_projection::CheckRows<float>(
        down, packed_input, split_low, low, kRank, kDim, "HC mixer down", true);
    for (bool check_fused : {false, true}) {
      auto& route = check_fused ? out : ref;
      const auto marker = check_fused ? poison : 0x5A;
      const auto low_input =
          CheckPacked(check_fused ? low : split_low, Bytes(&route.lo_q8), kRank,
                      lo_stride, marker);
      const auto mixed = Download(&route.mixed, mixed_count);
      CheckPacked(mixed, Bytes(&route.mixed_q8), hidden, mix_stride, marker);
      std::vector<float> gates(rows);
      for (std::size_t t = 0; t < tokens; ++t)
        for (std::size_t r = 0; r < kDim; ++r)
          gates[t * kDim + r] = gufo::quant::DotProductQ8_0(
              up.data() + r * (kRank / 32) * 34,
              std::span(low_input).subspan(t * kRank, kRank), kRank);
      CheckDecodeMix(
          norm, gates, mixed, hidden, inject_w,
          with_inject
              ? Download(&route.inject, route.inject.bytes() / sizeof(float))
              : std::vector<float>{},
          0.01F);
    }
    if (with_moe)
      check(d_block_out, d_moe_out, "MoE epilogue block_out");
    // Every counter is zero again for the next launch or replay.
    std::vector<unsigned> counters(5 + 3 + 1 + hidden / 256);
    CheckHip(
        hipMemcpy(counters.data(), state, counters.size() * sizeof(unsigned),
                  hipMemcpyDeviceToHost),
        "fused state");
    if (std::ranges::any_of(counters, [](unsigned v) { return v != 0; }))
      throw std::runtime_error(std::string("fused decode mixer left a counter "
                                           "set (") +
                               when + ", " + what + ")");
  };
  for (int launch = 0; launch < 3; ++launch) {
    reset(&out, static_cast<unsigned char>(0xA5 + launch));
    if (!q::HcMixQ8Fused(state, mix, tokens, nullptr))
      throw std::runtime_error("fused decode mixer rejected");
    CheckHip(hipDeviceSynchronize(), "fused decode mixer");
    compare("eager", static_cast<std::uint8_t>(0xA5 + launch));
  }
  if (with_inject) {
    // Decode reads and rewrites one inject buffer (s_.inject).
    reset(&out, 0x77);
    Upload(&out.inject, inject);
    q::HcFusedMix aliased = mix;
    aliased.inject = out.inject.get();
    if (!q::HcMixQ8Fused(state, aliased, tokens, nullptr))
      throw std::runtime_error("fused decode mixer rejected");
    CheckHip(hipDeviceSynchronize(), "aliased fused decode mixer");
    compare("in-place inject", 0x77);
  }
  hipStream_t stream = nullptr;
  CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
           "capture");
  const bool captured = q::HcMixQ8Fused(state, mix, tokens, stream);
  CheckHip(hipStreamEndCapture(stream, &graph), "capture end");
  if (!captured)
    throw std::runtime_error("fused decode mixer capture rejected");
  CheckHip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
           "instantiate");
  for (int replay = 0; replay < 3; ++replay) {
    reset(&out, static_cast<unsigned char>(0x3C + replay));
    // The poison memsets run on the legacy NULL stream, which does not order
    // with this non-blocking stream: drain them before replaying.
    CheckHip(hipDeviceSynchronize(), "poison drain");
    CheckHip(hipGraphLaunch(exec, stream), "replay");
    CheckHip(hipStreamSynchronize(stream), "replay sync");
    compare("graph replay", static_cast<std::uint8_t>(0x3C + replay));
  }
  (void)hipGraphExecDestroy(exec);
  (void)hipGraphDestroy(graph);
  (void)hipStreamDestroy(stream);
  if (with_next && Bytes(&d_next) != next)
    throw std::runtime_error("fused decode mixer wrote the warmed weights");
  // Guards: the compared outputs are finite and carry real signal.
  for (auto* buffer : {&out.res, &out.xn, &out.lo, &out.mixed}) {
    const auto values = Download(buffer, buffer->bytes() / sizeof(float));
    std::size_t nonzero = 0;
    for (const float v : values) {
      if (!std::isfinite(v))
        throw std::runtime_error("fused decode mixer output not finite");
      nonzero += v != 0.0F;
    }
    if (nonzero * 10 < values.size() * 9)
      throw std::runtime_error("fused decode mixer output mostly zero");
  }
  // Out-of-range shapes launch nothing.
  q::HcFusedMix bad = mix;
  bad.rank = qwen4 ? 320 : 256;
  if (q::HcMixQ8Fused(state, bad, tokens, nullptr) ||
      q::HcMixQ8Fused(state, mix, 9, nullptr) ||
      q::HcMixQ8Fused(state, mix, 0, nullptr))
    throw std::runtime_error("fused decode mixer accepted a bad shape");
  std::cout << "HC fused decode mixer checked against CPU ("
            << (qwen4 ? "Qwen4, " : "") << what << ")\n";
}

int main() {
  try {
    {
      // One zeroed state for every launch, as the executor keeps it.
      HipBuffer<std::uint8_t> state(q::HcMixQ8FusedStateBytes());
      CheckHip(hipMemset(state.get(), 0, state.bytes()), "clear fused state");
      // Qwen4-35B-A3B's kernel first, on the same state the executor shares.
      for (std::uint32_t n = 1; n <= 8; ++n)
        CheckFusedDecodeMixer(state.get(), n, true, 1.0F, n % 2 == 1, n >= 4,
                              false, true);
      for (std::uint32_t n : {1U, 3U, 8U}) {
        CheckFusedDecodeMixer(state.get(), n, false, 1.0F, true, true, false,
                              true);
        CheckFusedDecodeMixer(state.get(), n, true, 0.0001F, false, true, false,
                              true);
        CheckFusedDecodeMixer(state.get(), n, true, 10000.0F, true, true, false,
                              true);
        CheckFusedDecodeMixer(state.get(), n, true, 1.0F, true, true, true,
                              true);
      }
      for (std::uint32_t n = 1; n <= 8; ++n)
        CheckFusedDecodeMixer(state.get(), n, true, 1.0F, n % 2 == 1, n >= 4);
      for (std::uint32_t n : {1U, 2U, 5U, 8U}) {
        CheckFusedDecodeMixer(state.get(), n, false, 1.0F, true, true);
        CheckFusedDecodeMixer(state.get(), n, true, 1.0F, true, false);
        CheckFusedDecodeMixer(state.get(), n, true, 0.0001F, false, true);
        CheckFusedDecodeMixer(state.get(), n, true, 10000.0F, true, true);
        CheckFusedDecodeMixer(state.get(), n, true, 1.0F, true, true, true);
        CheckFusedDecodeMixer(state.get(), n, false, 1.0F, false, false, true);
      }
    }
    CheckDecodeHcSplitInvariance(true, 2);
    CheckDecodeHcSplitInvariance(false, 0);
    CheckDecodeHcSplitInvariance(true, 3);
    CheckFusedProjection(96);
    CheckFusedProjection(2049);
    for (std::uint32_t n : {7U, 96U, 1619U})
      CheckFusedInjectPartials(n);
    constexpr std::size_t kHcDim = static_cast<std::size_t>(kHidden) * kStreams;
    constexpr std::size_t kRows = static_cast<std::size_t>(kTokens) * kHcDim;
    constexpr std::size_t kMixed = static_cast<std::size_t>(kTokens) * kHidden;
    const std::uint32_t scalar_parts = q::HcInjectParts(kHidden);
    const std::uint32_t vec_parts = q::HcInjectPartsVec4(kHidden);
    const std::size_t scalar_inject =
        static_cast<std::size_t>(kTokens) * kStreams * scalar_parts;
    const std::size_t vec_inject =
        static_cast<std::size_t>(kTokens) * kStreams * vec_parts;

    const auto xn = MakeValues(kRows, 0x1234ABCDU, 0.5F);
    const auto gate = MakeValues(kRows, 0xBADC0FFEU, 2.0F);
    const auto inject_w = MakeValues(kStreams * kHcDim, 0xDEADBEEFU, 0.1F);
    HipBuffer<float> d_xn(kRows);
    HipBuffer<float> d_gate(kRows);
    HipBuffer<float> d_weight(kStreams * kHcDim);
    HipBuffer<float> d_mixed_scalar(kMixed);
    HipBuffer<float> d_mixed_vec(kMixed);
    HipBuffer<float> d_inject_scalar(scalar_inject);
    HipBuffer<float> d_inject_vec(vec_inject);
    Upload(&d_xn, xn);
    Upload(&d_gate, gate);
    Upload(&d_weight, inject_w);

    q::HcMixEpilogue(d_xn.get(), d_gate.get(), d_weight.get(),
                     d_mixed_scalar.get(), d_inject_scalar.get(), kTokens,
                     kHidden, kStreams, nullptr);
    q::HcMixEpilogueVec4(d_xn.get(), d_gate.get(), d_weight.get(),
                         d_mixed_vec.get(), d_inject_vec.get(), kTokens,
                         kHidden, kStreams, nullptr);
    CheckHip(hipDeviceSynchronize(), "HC mix synchronization");

    const auto mixed_scalar = Download(&d_mixed_scalar, kMixed);
    const auto mixed_vec = Download(&d_mixed_vec, kMixed);
    const auto inject_scalar = Download(&d_inject_scalar, scalar_inject);
    const auto inject_vec = Download(&d_inject_vec, vec_inject);
    double worst_mixed = 0.0;
    for (std::size_t i = 0; i < kMixed; ++i) {
      worst_mixed = std::max(
          worst_mixed,
          std::abs(static_cast<double>(mixed_scalar[i] - mixed_vec[i])));
    }
    double worst_inject = 0.0;
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        double scalar = 0.0;
        double vectorized = 0.0;
        const std::size_t scalar_base =
            (static_cast<std::size_t>(t) * kStreams + s) * scalar_parts;
        const std::size_t vec_base =
            (static_cast<std::size_t>(t) * kStreams + s) * vec_parts;
        for (std::uint32_t p = 0; p < scalar_parts; ++p) {
          scalar += inject_scalar[scalar_base + p];
        }
        for (std::uint32_t p = 0; p < vec_parts; ++p) {
          vectorized += inject_vec[vec_base + p];
        }
        const double scale = std::max(1.0, std::abs(scalar));
        worst_inject =
            std::max(worst_inject, std::abs(scalar - vectorized) / scale);
      }
    }
    std::cerr << "HC mix vec4 worst mixed absolute error " << worst_mixed
              << ", inject relative error " << worst_inject << std::endl;
    if (worst_mixed > 1e-6 || worst_inject > 5e-5) {
      return 1;
    }

    // F16 mixer input route: the combine writes the next mixer's norm as
    // F16 and the epilogue reads it back. The residual update must stay
    // bit-identical; the norm and the mixed output carry F16 rounding.
    constexpr float kEps = 1e-6F;
    const auto res = MakeValues(kRows, 0x0F0F0F0FU, 1.0F);
    const auto block_out = MakeValues(kMixed, 0xF0F0F0F0U, 1.0F);
    const auto gamma = MakeValues(kHcDim, 0x600DCAFEU, 0.5F);
    HipBuffer<float> d_res_ref(kRows);
    HipBuffer<float> d_res_f16(kRows);
    HipBuffer<float> d_block_out(kMixed);
    HipBuffer<float> d_gamma(kHcDim);
    HipBuffer<float> d_xn_ref(kRows);
    HipBuffer<__half> d_xn_f16(kRows);
    HipBuffer<float> d_inject_ref(vec_inject);
    Upload(&d_res_ref, res);
    Upload(&d_res_f16, res);
    Upload(&d_block_out, block_out);
    Upload(&d_gamma, gamma);
    q::HcCombine(d_res_ref.get(), d_block_out.get(), d_inject_vec.get(),
                 vec_parts, d_gamma.get(), d_xn_ref.get(), kTokens, kHidden,
                 kStreams, kEps, nullptr);
    const std::size_t q8_bytes = q::Q8TiledBytes(kTokens, kHcDim);
    HipBuffer<std::uint8_t> d_xn_q8(q8_bytes);
    q::HcCombineF16(d_res_f16.get(), d_block_out.get(), d_inject_vec.get(),
                    vec_parts, d_gamma.get(), d_xn_f16.get(), d_xn_q8.get(),
                    kTokens, kHidden, kStreams, kEps, nullptr);
    q::HcMixEpilogueVec4(d_xn_ref.get(), d_gate.get(), d_weight.get(),
                         d_mixed_scalar.get(), d_inject_ref.get(), kTokens,
                         kHidden, kStreams, nullptr);
    q::HcMixEpilogueVec4F16(d_xn_f16.get(), d_gate.get(), d_weight.get(),
                            d_mixed_vec.get(), nullptr, nullptr,
                            d_inject_vec.get(), kTokens, kHidden, nullptr);
    CheckHip(hipDeviceSynchronize(), "HC F16 synchronization");
    const auto res_ref = Download(&d_res_ref, kRows);
    const auto res_f16 = Download(&d_res_f16, kRows);
    const auto xn_ref = Download(&d_xn_ref, kRows);
    // CPU reference of the combine (residual update and grouped norm) over
    // the same inject partials.
    {
      double worst_cpu_res = 0.0;
      double worst_cpu_xn = 0.0;
      for (std::uint32_t t = 0; t < kTokens; ++t) {
        for (std::uint32_t s = 0; s < kStreams; ++s) {
          double logit = 0.0;
          for (std::uint32_t p = 0; p < vec_parts; ++p) {
            logit += inject_vec[(static_cast<std::size_t>(t) * kStreams + s) *
                                    vec_parts +
                                p];
          }
          const double w =
              2.0 / (1.0 + std::exp(-logit / static_cast<double>(kStreams)));
          const std::size_t base =
              (static_cast<std::size_t>(t) * kStreams + s) * kHidden;
          std::vector<double> v(kHidden);
          double ss = 0.0;
          for (std::uint32_t i = 0; i < kHidden; ++i) {
            v[i] = res[base + i] +
                   block_out[static_cast<std::size_t>(t) * kHidden + i] * w;
            ss += v[i] * v[i];
          }
          const double scale = 1.0 / std::sqrt(ss / kHidden + kEps);
          for (std::uint32_t i = 0; i < kHidden; ++i) {
            worst_cpu_res =
                std::max(worst_cpu_res, std::abs(v[i] - res_ref[base + i]));
            const double n = v[i] * scale * gamma[s * kHidden + i];
            worst_cpu_xn =
                std::max(worst_cpu_xn, std::abs(n - xn_ref[base + i]) /
                                           std::max(1e-2, std::abs(n)));
          }
        }
      }
      std::cerr << "HC combine vs CPU: residual " << worst_cpu_res << ", norm "
                << worst_cpu_xn << std::endl;
      if (worst_cpu_res > 1e-4 || worst_cpu_xn > 1e-3) {
        return 1;
      }
    }
    std::vector<__half> xn_f16(kRows);
    CheckHip(hipMemcpy(xn_f16.data(), d_xn_f16.get(), kRows * sizeof(__half),
                       hipMemcpyDeviceToHost),
             "download");
    const auto mixed_ref = Download(&d_mixed_scalar, kMixed);
    const auto mixed_f16 = Download(&d_mixed_vec, kMixed);
    const auto inject_ref = Download(&d_inject_ref, vec_inject);
    const auto inject_f16 = Download(&d_inject_vec, vec_inject);
    double worst_res = 0.0;
    double worst_xn = 0.0;
    for (std::size_t i = 0; i < kRows; ++i) {
      worst_res = std::max(
          worst_res, std::abs(static_cast<double>(res_ref[i] - res_f16[i])));
      const double scale =
          std::max(1e-2, std::abs(static_cast<double>(xn_ref[i])));
      worst_xn = std::max(
          worst_xn,
          std::abs(static_cast<double>(xn_ref[i] - __half2float(xn_f16[i]))) /
              scale);
    }
    // The mix sums four streams of either sign, so it is scored absolutely
    // on values of order one.
    double worst_mixed_f16 = 0.0;
    for (std::size_t i = 0; i < kMixed; ++i) {
      worst_mixed_f16 =
          std::max(worst_mixed_f16,
                   std::abs(static_cast<double>(mixed_ref[i] - mixed_f16[i])));
    }
    double worst_inject_f16 = 0.0;
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        double reference = 0.0;
        double candidate = 0.0;
        const std::size_t base =
            (static_cast<std::size_t>(t) * kStreams + s) * vec_parts;
        for (std::uint32_t p = 0; p < vec_parts; ++p) {
          reference += inject_ref[base + p];
          candidate += inject_f16[base + p];
        }
        const double scale = std::max(1.0, std::abs(reference));
        worst_inject_f16 =
            std::max(worst_inject_f16, std::abs(reference - candidate) / scale);
      }
    }
    // The fused tiled-Q8 norm: dequantize each 32-block back and compare
    // with the F32 norm (8-bit rounding of the block's absmax).
    std::vector<std::uint8_t> xn_q8(q8_bytes);
    CheckHip(
        hipMemcpy(xn_q8.data(), d_xn_q8.get(), q8_bytes, hipMemcpyDeviceToHost),
        "download");
    double worst_q8 = 0.0;
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      for (std::size_t kb = 0; kb < kHcDim / 32; ++kb) {
        const std::uint8_t* tile =
            xn_q8.data() + (((t / 16) * (kHcDim / 32)) + kb) * 576;
        float d = 0.0F;
        std::memcpy(&d, tile + 512 + (t % 16) * 4, 4);
        for (std::size_t j = 0; j < 32; ++j) {
          const auto code = static_cast<std::int8_t>(
              tile[((j / 16) * 256) + ((t % 16) * 16) + (j % 16)]);
          const double ref =
              xn_ref[static_cast<std::size_t>(t) * kHcDim + kb * 32 + j];
          const double err = std::abs(ref - d * static_cast<double>(code));
          // One rounding step of the block's absmax / 127 grid.
          worst_q8 = std::max(
              worst_q8, err / std::max(1e-3, static_cast<double>(std::abs(d))));
        }
      }
    }
    std::cout << "HC F16 mixer input: residual absolute error " << worst_res
              << ", tiled Q8 norm worst error " << worst_q8
              << " quantization steps\n";
    std::cout << "HC F16 mixer input: residual absolute error " << worst_res
              << ", norm relative error " << worst_xn
              << ", mixed absolute error " << worst_mixed_f16
              << ", inject relative error " << worst_inject_f16 << '\n';
    if (worst_res != 0.0 || worst_xn > 2e-3 || worst_mixed_f16 > 1e-3 ||
        worst_inject_f16 > 4e-3 || worst_q8 > 0.51) {
      return 1;
    }

    // Side outputs are independent: Q8 must also work without an F16
    // output or inject weights, including a one-token batch.
    for (const auto count : {1U, kTokens}) {
      const std::size_t mixed_count = static_cast<std::size_t>(count) * kHidden;
      const auto bytes = q::Q8TiledBytes(count, kHidden);
      HipBuffer<__half> d_half(mixed_count);
      HipBuffer<std::uint8_t> d_q8(bytes);
      for (unsigned outputs = 0; outputs < 8; ++outputs) {
        const bool half_output = (outputs & 1U) != 0;
        const bool q8_output = (outputs & 2U) != 0;
        const bool inject_output = (outputs & 4U) != 0;
        CheckHip(hipMemset(d_q8.get(), 0xA5, bytes), "poison Q8 output");
        q::HcMixEpilogueVec4F16(d_xn_f16.get(), d_gate.get(),
                                inject_output ? d_weight.get() : nullptr,
                                d_mixed_vec.get(),
                                half_output ? d_half.get() : nullptr,
                                q8_output ? d_q8.get() : nullptr,
                                inject_output ? d_inject_vec.get() : nullptr,
                                count, kHidden, nullptr);
        const auto actual = Download(&d_mixed_vec, kMixed);
        if (std::memcmp(actual.data(), mixed_f16.data(),
                        mixed_count * sizeof(float)) != 0) {
          throw std::runtime_error("optional outputs changed the mixed row");
        }
        if (inject_output) {
          const auto actual_inject = Download(&d_inject_vec, vec_inject);
          if (std::memcmp(actual_inject.data(), inject_f16.data(),
                          static_cast<std::size_t>(count) * kStreams *
                              vec_parts * sizeof(float)) != 0) {
            throw std::runtime_error("mixer replay changed inject partials");
          }
        }
        if (half_output) {
          std::vector<__half> half(mixed_count);
          CheckHip(hipMemcpy(half.data(), d_half.get(), d_half.bytes(),
                             hipMemcpyDeviceToHost),
                   "download mixed F16");
          for (std::size_t i = 0; i < mixed_count; ++i) {
            if (__half2float(half[i]) !=
                __half2float(__float2half(mixed_f16[i]))) {
              throw std::runtime_error("mixed F16 rounding differs");
            }
          }
        }
        if (q8_output) {
          std::vector<std::uint8_t> packed(bytes);
          CheckHip(hipMemcpy(packed.data(), d_q8.get(), bytes,
                             hipMemcpyDeviceToHost),
                   "download mixed Q8");
          for (std::uint32_t t = 0; t < count; ++t) {
            for (std::uint32_t kb = 0; kb < kHidden / 32; ++kb) {
              const auto* tile =
                  packed.data() + ((t / 16) * (kHidden / 32) + kb) * 576;
              float scale;
              std::memcpy(&scale, tile + 512 + (t % 16) * 4, 4);
              if (!std::isfinite(scale) || scale < 0.0F) {
                throw std::runtime_error("invalid mixed Q8 scale");
              }
              for (std::uint32_t j = 0; j < 32; ++j) {
                const auto code = static_cast<std::int8_t>(
                    tile[(j / 16) * 256 + (t % 16) * 16 + j % 16]);
                const float expected =
                    mixed_f16[static_cast<std::size_t>(t) * kHidden + kb * 32 +
                              j];
                if (std::abs(expected - scale * code) >
                    0.501F * scale + 1e-7F) {
                  throw std::runtime_error("mixed Q8 rounding differs");
                }
              }
            }
          }
        }
      }
    }
    for (const std::uint32_t chunk : {1U, 8U, 9U, 16U}) {
      Upload(&d_res_f16, res);
      Upload(&d_inject_vec, inject_vec);
      for (std::uint32_t off = 0; off < kTokens; off += chunk) {
        q::HcCombineF16(
            d_res_f16.get() + std::size_t(off) * kHcDim,
            d_block_out.get() + std::size_t(off) * kHidden,
            d_inject_vec.get() + std::size_t(off) * kStreams * vec_parts,
            vec_parts, d_gamma.get(),
            d_xn_f16.get() + std::size_t(off) * kHcDim, nullptr,
            std::min(chunk, kTokens - off), kHidden, kStreams, kEps, nullptr);
      }
      CheckHip(hipDeviceSynchronize(), "short HC prefill");
      const auto actual_res = Download(&d_res_f16, kRows);
      std::vector<__half> actual_norm(kRows);
      CheckHip(hipMemcpy(actual_norm.data(), d_xn_f16.get(),
                         kRows * sizeof(__half), hipMemcpyDeviceToHost),
               "short HC norm");
      if (actual_res != res_f16 ||
          std::memcmp(actual_norm.data(), xn_f16.data(),
                      kRows * sizeof(__half)) != 0)
        throw std::runtime_error("HC prefill depends on chunk width");
    }
    // EXL3 prefill: the combine writes the F16 norm and its stream scales
    // instead of the F32 norm, and the mixer recomputes that norm from the
    // residual. Everything must match the F32 route byte for byte.
    {
      const auto bytes_equal = [](const void* x, const void* y, std::size_t n) {
        return std::memcmp(x, y, n) == 0;
      };
      Upload(&d_inject_vec, inject_vec);
      HipBuffer<float> d_res_a(kRows);
      HipBuffer<float> d_res_b(kRows);
      HipBuffer<float> d_xn_a(kRows);
      HipBuffer<float> d_xn_b(kRows);
      HipBuffer<__half> d_half_a(kRows);
      HipBuffer<__half> d_half_b(kRows);
      HipBuffer<float> d_scale(static_cast<std::size_t>(kTokens) * kStreams);
      HipBuffer<float> d_mixed_a(kMixed);
      HipBuffer<float> d_mixed_b(kMixed);
      HipBuffer<float> d_inj_a(vec_inject);
      HipBuffer<float> d_inj_b(vec_inject);
      Upload(&d_res_a, res);
      Upload(&d_res_b, res);
      q::HcCombine(d_res_a.get(), d_block_out.get(), d_inject_vec.get(),
                   vec_parts, d_gamma.get(), d_xn_a.get(), kTokens, kHidden,
                   kStreams, kEps, nullptr, false, true);
      q::NarrowActivations(d_xn_a.get(), d_half_a.get(), false, kRows, nullptr);
      if (!q::HcCombine(d_res_b.get(), d_block_out.get(), d_inject_vec.get(),
                        vec_parts, d_gamma.get(), d_xn_b.get(), kTokens,
                        kHidden, kStreams, kEps, nullptr, false, true,
                        d_half_b.get(), d_scale.get()))
        throw std::runtime_error("HC combine did not write the F16 norm");
      q::HcMixEpilogueVec4(d_xn_a.get(), d_gate.get(), d_weight.get(),
                           d_mixed_a.get(), d_inj_a.get(), kTokens, kHidden,
                           kStreams, nullptr);
      q::HcMixEpilogueVec4FromRes(d_res_b.get(), d_gamma.get(), d_scale.get(),
                                  d_gate.get(), d_weight.get(), d_mixed_b.get(),
                                  d_inj_b.get(), kTokens, kHidden, nullptr);
      q::HcNormFromRes(d_res_b.get(), d_gamma.get(), d_scale.get(),
                       d_xn_b.get(), kTokens, kHidden, nullptr);
      CheckHip(hipDeviceSynchronize(), "HC deferred norm");
      const auto res_a = Download(&d_res_a, kRows);
      const auto res_b = Download(&d_res_b, kRows);
      const auto xn_a = Download(&d_xn_a, kRows);
      const auto xn_b = Download(&d_xn_b, kRows);
      const auto mixed_a = Download(&d_mixed_a, kMixed);
      const auto mixed_b = Download(&d_mixed_b, kMixed);
      const auto inj_a = Download(&d_inj_a, vec_inject);
      const auto inj_b = Download(&d_inj_b, vec_inject);
      std::vector<__half> half_a(kRows);
      std::vector<__half> half_b(kRows);
      CheckHip(hipMemcpy(half_a.data(), d_half_a.get(), kRows * sizeof(__half),
                         hipMemcpyDeviceToHost),
               "F32-route half norm");
      CheckHip(hipMemcpy(half_b.data(), d_half_b.get(), kRows * sizeof(__half),
                         hipMemcpyDeviceToHost),
               "deferred half norm");
      const bool res_ok = bytes_equal(res_a.data(), res_b.data(), kRows * 4);
      const bool half_ok =
          bytes_equal(half_a.data(), half_b.data(), kRows * sizeof(__half));
      const bool xn_ok = bytes_equal(xn_a.data(), xn_b.data(), kRows * 4);
      const bool mix_ok =
          bytes_equal(mixed_a.data(), mixed_b.data(), kMixed * 4) &&
          bytes_equal(inj_a.data(), inj_b.data(), vec_inject * 4);
      std::cout << "HC deferred norm: residual " << res_ok << ", F16 norm "
                << half_ok << ", recomputed F32 norm " << xn_ok
                << ", mix epilogue " << mix_ok << '\n';
      if (!res_ok || !half_ok || !xn_ok || !mix_ok)
        throw std::runtime_error("HC deferred norm changed the F32 route");
      // Both epilogues' F16 copy of `mixed` equals narrowing the stored
      // FP32 rows, and writing it changes neither FP32 output.
      HipBuffer<__half> d_mixed_half(kMixed), d_narrowed(kMixed);
      HipBuffer<float> d_mixed_c(kMixed), d_inj_c(vec_inject);
      q::NarrowActivations(d_mixed_a.get(), d_narrowed.get(), false, kMixed,
                           nullptr);
      std::vector<__half> narrowed(kMixed), mixed_half(kMixed);
      CheckHip(hipDeviceSynchronize(), "narrowed mix");
      CheckHip(hipMemcpy(narrowed.data(), d_narrowed.get(),
                         kMixed * sizeof(__half), hipMemcpyDeviceToHost),
               "narrowed mix download");
      for (int route = 0; route < 2; ++route) {
        if (route == 0) {
          if (!q::HcMixEpilogueVec4(d_xn_a.get(), d_gate.get(), d_weight.get(),
                                    d_mixed_c.get(), d_inj_c.get(), kTokens,
                                    kHidden, kStreams, nullptr,
                                    d_mixed_half.get()))
            throw std::runtime_error("vec4 epilogue skipped its F16 mix");
        } else {
          q::HcMixEpilogueVec4FromRes(
              d_res_b.get(), d_gamma.get(), d_scale.get(), d_gate.get(),
              d_weight.get(), d_mixed_c.get(), d_inj_c.get(), kTokens, kHidden,
              nullptr, d_mixed_half.get());
        }
        CheckHip(hipMemcpy(mixed_half.data(), d_mixed_half.get(),
                           kMixed * sizeof(__half), hipMemcpyDeviceToHost),
                 "F16 mix download");
        if (!bytes_equal(mixed_half.data(), narrowed.data(),
                         kMixed * sizeof(__half)) ||
            !bytes_equal(Download(&d_mixed_c, kMixed).data(), mixed_a.data(),
                         kMixed * 4) ||
            !bytes_equal(Download(&d_inj_c, vec_inject).data(), inj_a.data(),
                         vec_inject * 4))
          throw std::runtime_error("HC epilogue F16 mix differs");
      }
      // Deferred residual: the attention combine leaves its update out of
      // res; the FFN mixer's recomputed norm, HcNormFromRes and the next
      // combine add it in the combine's FMA. Every output and the final
      // residual keep the writing route's bits.
      HipBuffer<float> d_res_c(kRows), d_res_d(kRows),
          d_defer_w(static_cast<std::size_t>(kTokens) * kStreams);
      HipBuffer<float> d_xn_c(kRows), d_xn_d(kRows), d_next_out(kMixed);
      HipBuffer<__half> d_half_c(kRows), d_half_d(kRows);
      HipBuffer<float> d_scale_c(static_cast<std::size_t>(kTokens) * kStreams);
      HipBuffer<float> d_mixed_d(kMixed), d_inj_d(vec_inject);
      Upload(&d_res_c, res);
      Upload(&d_res_d, res);
      Upload(&d_next_out, MakeValues(kMixed, 0x5EED1234U, 2.0F));
      q::HcCombine(d_res_c.get(), d_block_out.get(), d_inject_vec.get(),
                   vec_parts, d_gamma.get(), d_xn_c.get(), kTokens, kHidden,
                   kStreams, kEps, nullptr, false, true, d_half_c.get(),
                   d_scale_c.get());
      if (!q::HcCombine(d_res_d.get(), d_block_out.get(), d_inject_vec.get(),
                        vec_parts, d_gamma.get(), d_xn_d.get(), kTokens,
                        kHidden, kStreams, kEps, nullptr, false, true,
                        d_half_d.get(), d_scale.get(), nullptr, nullptr,
                        d_defer_w.get()))
        throw std::runtime_error("deferring HC combine skipped its norm");
      const q::DeferredResidual prior{d_block_out.get(), d_defer_w.get()};
      if (!bytes_equal(Download(&d_res_d, kRows).data(), res.data(), kRows * 4))
        throw std::runtime_error("deferring HC combine wrote the residual");
      q::HcMixEpilogueVec4FromRes(d_res_c.get(), d_gamma.get(), d_scale_c.get(),
                                  d_gate.get(), d_weight.get(), d_mixed_c.get(),
                                  d_inj_c.get(), kTokens, kHidden, nullptr);
      q::HcMixEpilogueVec4FromRes(d_res_d.get(), d_gamma.get(), d_scale.get(),
                                  d_gate.get(), d_weight.get(), d_mixed_d.get(),
                                  d_inj_d.get(), kTokens, kHidden, nullptr,
                                  nullptr, nullptr, prior);
      q::HcNormFromRes(d_res_c.get(), d_gamma.get(), d_scale_c.get(),
                       d_xn_c.get(), kTokens, kHidden, nullptr);
      q::HcNormFromRes(d_res_d.get(), d_gamma.get(), d_scale.get(),
                       d_xn_d.get(), kTokens, kHidden, nullptr, prior);
      CheckHip(hipDeviceSynchronize(), "HC deferred residual readers");
      std::vector<__half> half_c(kRows), half_d(kRows);
      CheckHip(hipMemcpy(half_c.data(), d_half_c.get(), kRows * sizeof(__half),
                         hipMemcpyDeviceToHost),
               "half norm c");
      CheckHip(hipMemcpy(half_d.data(), d_half_d.get(), kRows * sizeof(__half),
                         hipMemcpyDeviceToHost),
               "half norm d");
      const bool readers_ok =
          bytes_equal(half_c.data(), half_d.data(), kRows * sizeof(__half)) &&
          bytes_equal(Download(&d_scale_c, kTokens * kStreams).data(),
                      Download(&d_scale, kTokens * kStreams).data(),
                      kTokens * kStreams * 4) &&
          bytes_equal(Download(&d_mixed_c, kMixed).data(),
                      Download(&d_mixed_d, kMixed).data(), kMixed * 4) &&
          bytes_equal(Download(&d_inj_c, vec_inject).data(),
                      Download(&d_inj_d, vec_inject).data(), vec_inject * 4) &&
          bytes_equal(Download(&d_xn_c, kRows).data(),
                      Download(&d_xn_d, kRows).data(), kRows * 4);
      // The next combine (no norm), then the applied update alone.
      HipBuffer<float> d_res_e(kRows);
      Upload(&d_res_e, res);
      q::HcCombine(d_res_c.get(), d_next_out.get(), d_inject_vec.get(),
                   vec_parts, nullptr, d_xn_c.get(), kTokens, kHidden, kStreams,
                   kEps, nullptr, false, true);
      q::HcCombine(d_res_d.get(), d_next_out.get(), d_inject_vec.get(),
                   vec_parts, nullptr, d_xn_d.get(), kTokens, kHidden, kStreams,
                   kEps, nullptr, false, true, nullptr, nullptr, nullptr,
                   nullptr, nullptr, prior);
      q::HcApplyDeferred(d_res_e.get(), d_block_out.get(), d_defer_w.get(),
                         kTokens, kHidden, nullptr);
      HipBuffer<float> d_res_f(kRows);
      Upload(&d_res_f, res);
      q::HcCombine(d_res_f.get(), d_block_out.get(), d_inject_vec.get(),
                   vec_parts, nullptr, d_xn_c.get(), kTokens, kHidden, kStreams,
                   kEps, nullptr, false, true);
      CheckHip(hipDeviceSynchronize(), "HC deferred residual combine");
      const bool chain_ok =
          bytes_equal(Download(&d_res_c, kRows).data(),
                      Download(&d_res_d, kRows).data(), kRows * 4) &&
          bytes_equal(Download(&d_res_e, kRows).data(),
                      Download(&d_res_f, kRows).data(), kRows * 4);
      std::cout << "HC deferred residual: readers " << readers_ok
                << ", next combine and applied update " << chain_ok << '\n';
      if (!readers_ok || !chain_ok)
        throw std::runtime_error("HC deferred residual changed the F32 route");
    }
    std::cout << "HC mixed outputs and short prefill chunks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
