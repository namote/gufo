#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "tests/core/quant/q8_reference.hpp"
#include "tests/support/moe_reference.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

// Router rows contain a shared-expert logit followed by expert logits.
constexpr std::uint32_t kSlots = 10;
constexpr std::uint32_t kGateStride = 513;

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
                              float scale, float offset = 0.0F) {
  std::vector<float> values(count);
  for (float& value : values) {
    value = offset +
            scale *
                static_cast<float>(
                    static_cast<int>(NextRandom(&seed) & 0xFFFFU) - 32768) /
                32768.0F;
  }
  return values;
}

void Upload(HipBuffer<float>* destination, const std::vector<float>& source) {
  CheckHip(hipMemcpy(destination->get(), source.data(), destination->bytes(),
                     hipMemcpyHostToDevice),
           "upload");
}

template<typename T>
std::vector<T> Download(HipBuffer<T>* source, std::size_t count) {
  std::vector<T> values(count);
  CheckHip(hipMemcpy(values.data(), source->get(), source->bytes(),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

// Each injection partial contracts a 1024-channel slice across four streams.
std::vector<float> InjectReference(std::span<const float> norm,
                                   std::span<const float> weights,
                                   unsigned parts, unsigned hidden) {
  const unsigned width = 4 * hidden;
  const auto tokens = norm.size() / width;
  std::vector<float> out(tokens * 4 * parts);
  for (unsigned t = 0; t < tokens; ++t)
    for (unsigned stream = 0; stream < 4; ++stream)
      for (unsigned i = 0; i < width; ++i) {
        auto& part = out[(t * 4 + stream) * parts + (i % hidden) / 1024];
        part = std::fma(weights[stream * width + i],
                        __half2float(__float2half(norm[t * width + i])), part);
      }
  return out;
}

void CheckQ8(const std::vector<uint8_t>& tiles, std::span<const float> expected,
             unsigned hidden) {
  const auto tokens = expected.size() / (4 * hidden);
  for (unsigned t = 0; t < tokens; ++t)
    for (unsigned b = 0; b < 4 * hidden / 32; ++b)
      if (!gufo::test::Q8TileMatchesCpu(
              tiles, tokens, 4 * hidden, t, b,
              expected.subspan(t * 4 * hidden + b * 32, 32), false))
        throw std::runtime_error("tiled Q8 norm differs from F32");
}

using gufo::test::moe::Combine;
using gufo::test::moe::Near;

void CheckEpilogue(unsigned tokens, unsigned hidden, bool subnormal) {
  const std::size_t kExpert =
      static_cast<std::size_t>(tokens) * kSlots * hidden;
  const std::size_t kOut = static_cast<std::size_t>(tokens) * hidden;
  auto expert_out = MakeValues(kExpert, 0x1234ABCDU, 1.0F);
  auto weights = MakeValues(static_cast<std::size_t>(tokens) * kSlots,
                            0xBADC0FFEU, 0.5F, 0.5F);
  if (subnormal) {
    // Amplify exact FP16 subnormals so flushing them changes the residual.
    for (std::size_t i = 0; i < expert_out.size(); ++i)
      expert_out[i] = std::ldexp(float(int(i % 31) - 15), -24);
    for (std::size_t i = 0; i < weights.size(); ++i)
      weights[i] = std::ldexp(1.F + float(i % 4) / 4.F, 15);
  }
  const auto shared = MakeValues(kOut, 0xDEADBEEFU, 1.0F);
  const auto gate = MakeValues(static_cast<std::size_t>(tokens) * kGateStride,
                               0xC0FFEE11U, 3.0F);
  HipBuffer<float> d_expert(kExpert);
  HipBuffer<float> d_weights(weights.size());
  HipBuffer<float> d_shared(kOut);
  HipBuffer<float> d_gate(gate.size());
  HipBuffer<float> d_ref(kOut);
  HipBuffer<float> d_vec(kOut);
  Upload(&d_expert, expert_out);
  Upload(&d_weights, weights);
  Upload(&d_shared, shared);
  Upload(&d_gate, gate);
  q::MoeEpilogue(d_expert.get(), d_weights.get(), d_shared.get(), d_gate.get(),
                 kGateStride, d_ref.get(), tokens, kSlots, hidden, nullptr);
  q::MoeEpilogueVec4(d_expert.get(), d_weights.get(), d_shared.get(),
                     d_gate.get(), kGateStride, d_vec.get(), tokens, kSlots,
                     hidden, nullptr);
  CheckHip(hipDeviceSynchronize(), "MoE epilogue synchronization");
  const auto ref = Download(&d_ref, kOut);
  const auto vec = Download(&d_vec, kOut);
  const auto block =
      Combine(expert_out, weights, shared, gate, kGateStride, kSlots, hidden);
  Near(ref, block, "scalar MoE output");
  Near(vec, block, "vector MoE output");
  auto narrowed = expert_out;
  for (auto& v : narrowed)
    v = __half2float(__float2half(v));
  const auto half_block =
      Combine(narrowed, weights, shared, gate, kGateStride, kSlots, hidden);
  const std::size_t kResidual = kOut * 4;
  const auto residual = MakeValues(kResidual, 0x13579U, 1.0F);
  const auto parts = q::HcInjectPartsVec4(hidden);
  HipBuffer<float> d_res_norm(kResidual);
  HipBuffer<float> d_res_only(kResidual);
  HipBuffer<float> d_res_separate(kResidual);
  HipBuffer<float> d_inject(tokens * 4 * parts);
  HipBuffer<float> d_gamma(4 * hidden);
  HipBuffer<__half> d_half(kExpert);
  HipBuffer<__half> d_norm(kResidual);
  HipBuffer<std::uint8_t> d_q8(q::Q8TiledBytes(tokens, 4 * hidden));
  Upload(&d_res_norm, residual);
  Upload(&d_res_only, residual);
  Upload(&d_res_separate, residual);
  const auto inject = MakeValues(tokens * 4 * parts, 0x24680U, 0.5F);
  Upload(&d_inject, inject);
  auto gamma = MakeValues(4 * hidden, 0x98765U, 0.5F, 1.0F);
  if (subnormal) {
    // One Q8 block per row has a nonzero scale with overflowing reciprocal.
    std::fill_n(gamma.begin(), 32, 0x1p-123F);
  }
  Upload(&d_gamma, gamma);
  q::NarrowActivations(d_expert.get(), d_half.get(), false, kExpert, nullptr);
  for (bool normalize : {true, false}) {
    if (!q::HcCombineMoeF16(normalize ? d_res_norm.get() : d_res_only.get(),
                            d_half.get(), d_weights.get(), d_shared.get(),
                            d_gate.get(), kGateStride, kSlots, d_inject.get(),
                            parts, normalize ? d_gamma.get() : nullptr,
                            normalize ? d_norm.get() : nullptr,
                            normalize ? d_q8.get() : nullptr, tokens, hidden, 4,
                            1e-6F, nullptr)) {
      throw std::runtime_error("fused MoE residual rejected");
    }
  }
  auto expected =
      gufo::test::moe::Residual(residual, half_block, inject, parts, hidden, 4);
  Near(Download(&d_res_norm, kResidual), expected, "normalized MoE residual");
  Near(Download(&d_res_only, kResidual), expected, "residual-only MoE");
  q::MoeEpilogueVec4F16(d_half.get(), d_weights.get(), d_shared.get(),
                        d_gate.get(), kGateStride, d_vec.get(), tokens, kSlots,
                        hidden, nullptr);
  q::HcCombine(d_res_separate.get(), d_vec.get(), d_inject.get(), parts,
               nullptr, nullptr, tokens, hidden, 4, 1e-6F, nullptr);
  Near(Download(&d_vec, kOut), half_block, "half MoE combine");
  Near(Download(&d_res_separate, kResidual), expected, "separate MoE residual");
  HipBuffer<float> d_prior(kOut);
  HipBuffer<float> d_prior_w(tokens * 4);
  HipBuffer<__half> d_norm_separate(kResidual);
  HipBuffer<std::uint8_t> d_q8_separate(d_q8.bytes());
  const auto prior = MakeValues(kOut, 0xFEED123U, 0.23F);
  Upload(&d_prior, prior);
  const auto prior_w = MakeValues(tokens * 4, 0xABC789U, 0.75F, 1.0F);
  Upload(&d_prior_w, prior_w);
  expected = gufo::test::moe::Residual(residual, half_block, inject, parts,
                                       hidden, 4, prior, prior_w);
  const auto normalized = gufo::test::moe::Normalize(expected, gamma, hidden);
  HipBuffer<float> d_norm_f32(kResidual);
  Upload(&d_res_norm, residual);
  if (!q::HcCombineMoeF16(
          d_res_norm.get(), d_half.get(), d_weights.get(), d_shared.get(),
          d_gate.get(), kGateStride, kSlots, d_inject.get(), parts,
          d_gamma.get(), nullptr, nullptr, tokens, hidden, 4, 1e-6F, nullptr,
          d_prior.get(), d_prior_w.get(), nullptr, nullptr, d_norm_f32.get()))
    throw std::runtime_error("float MoE residual rejected");
  Near(Download(&d_res_norm, kResidual), expected, "float MoE residual");
  Near(Download(&d_norm_f32, kResidual), normalized, "float MoE norm");
  HipBuffer<float> d_next_inject(tokens * 4 * parts);
  HipBuffer<float> d_next_inject_w(hidden * 4 * 4);
  const auto next_inject_weights = MakeValues(hidden * 4 * 4, 0xDED123U, 0.1F);
  Upload(&d_next_inject_w, next_inject_weights);
  for (unsigned mode = 0; mode < 3; ++mode) {
    const bool normalize = mode != 0;
    const bool inject_next = mode == 2;
    Upload(&d_res_norm, residual);
    Upload(&d_res_separate, residual);
    CheckHip(hipMemset(d_q8.get(), 0, d_q8.bytes()), "clear fused Q8");
    CheckHip(hipMemset(d_q8_separate.get(), 0, d_q8_separate.bytes()),
             "clear reference Q8");
    q::HcApplyDeferred(d_res_separate.get(), d_prior.get(), d_prior_w.get(),
                       tokens, hidden, nullptr);
    for (bool deferred : {false, true}) {
      if (!q::HcCombineMoeF16(
              deferred ? d_res_norm.get() : d_res_separate.get(), d_half.get(),
              d_weights.get(), d_shared.get(), d_gate.get(), kGateStride,
              kSlots, d_inject.get(), parts,
              normalize ? d_gamma.get() : nullptr,
              normalize ? (deferred ? d_norm.get() : d_norm_separate.get())
                        : nullptr,
              normalize ? (deferred ? d_q8.get() : d_q8_separate.get())
                        : nullptr,
              tokens, hidden, 4, 1e-6F, nullptr,
              deferred ? d_prior.get() : nullptr,
              deferred ? d_prior_w.get() : nullptr,
              deferred && inject_next ? d_next_inject.get() : nullptr,
              deferred && inject_next ? d_next_inject_w.get() : nullptr)) {
        throw std::runtime_error("deferred fused combine rejected");
      }
    }
    Near(Download(&d_res_norm, kResidual), expected, "deferred MoE residual");
    Near(Download(&d_res_separate, kResidual), expected, "eager MoE residual");
    if (normalize) {
      for (auto* output : {&d_norm, &d_norm_separate}) {
        auto half = Download(output, kResidual);
        std::vector<float> fp32(half.size());
        std::transform(half.begin(), half.end(), fp32.begin(),
                       [](__half h) { return __half2float(h); });
        Near(fp32, normalized, "FP16 normalized residual", 0x1p-10);
      }
      CheckQ8(Download(&d_q8, d_q8.bytes()), normalized, hidden);
      CheckQ8(Download(&d_q8_separate, d_q8_separate.bytes()), normalized,
              hidden);
      if (inject_next)
        Near(Download(&d_next_inject, tokens * 4 * parts),
             InjectReference(normalized, next_inject_weights, parts, hidden),
             "next inject partial", 0x1p-10);
    }
  }
}
}  // namespace

int main() {
  try {
    CheckEpilogue(37, 2560, false);
    CheckEpilogue(2, 128, true);
    CheckEpilogue(2, 3072, true);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
