#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "tests/models/qwen4exp/gdn_reference.hpp"
#include "tests/support/recurrent_reference.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

using namespace gufo::tests::gdn;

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

struct TestRollbackRows : q::RollbackRows {
  explicit TestRollbackRows(unsigned capacity = 7) {
    count = std::max(1U, capacity);
    CheckHip(hipHostMalloc(reinterpret_cast<void**>(&rows),
                           count * sizeof(float*), hipHostMallocMapped),
             "rollback rows");
    CheckHip(
        hipHostGetDevicePointer(reinterpret_cast<void**>(&device), rows, 0),
        "mapped rollback rows");
    std::fill_n(rows, count, nullptr);
  }
  ~TestRollbackRows() { (void)hipHostFree(rows); }
  TestRollbackRows(const TestRollbackRows&) = delete;
  TestRollbackRows& operator=(const TestRollbackRows&) = delete;
};
template<class T>
struct DeviceTable : std::vector<T> {
  explicit DeviceTable(std::size_t n) : std::vector<T>(n), device(n) {}
  std::span<const T> Upload() {
    CheckHip(hipMemcpy(device.get(), this->data(), device.bytes(),
                       hipMemcpyHostToDevice),
             "layer table upload");
    return {device.get(), this->size()};
  }
  HipBuffer<T> device;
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

std::vector<float> Download(HipBuffer<float>* source, std::size_t count) {
  std::vector<float> values(count);
  if (count > source->bytes() / sizeof(float))
    throw std::runtime_error("download exceeds device buffer");
  CheckHip(hipMemcpy(values.data(), source->get(), count * sizeof(float),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

double WorstRelative(const std::vector<float>& reference,
                     const std::vector<float>& candidate) {
  double worst = 0.0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    const double scale =
        std::max(1e-3, std::abs(static_cast<double>(reference[i])));
    worst = std::max(
        worst,
        std::abs(static_cast<double>(reference[i] - candidate[i])) / scale);
  }
  return worst;
}

void CheckValues(std::span<const float> expected, std::span<const float> actual,
                 const char* label) {
  gufo::testing::recurrent::Error(expected, actual, 1e-3, label);
}

std::vector<float> Widen(std::span<const __half> halves) {
  std::vector<float> result(halves.size());
  std::ranges::transform(halves, result.begin(),
                         [](auto x) { return __half2float(x); });
  return result;
}

std::vector<float> DecodeState(std::span<const std::uint8_t> bytes, bool half) {
  if (half) {
    std::vector<__half> h(bytes.size() / 2);
    std::memcpy(h.data(), bytes.data(), bytes.size());
    return Widen(h);
  }
  std::vector<float> state(bytes.size() / 4);
  std::memcpy(state.data(), bytes.data(), bytes.size());
  return state;
}

std::vector<std::uint8_t> DownloadBytes(const void* device, std::size_t bytes) {
  std::vector<std::uint8_t> host(bytes);
  CheckHip(hipMemcpy(host.data(), device, bytes, hipMemcpyDeviceToHost),
           "download bytes");
  return host;
}

// A rollback record stores the normalized key, decay, beta and value error.
void ReplayRecord(std::span<float> state, const float* rec,
                  bool round_half = false) {
  for (unsigned h = 0; h < kVHeads; ++h) {
    const float decay = rec[kKHeads * kDim + h],
                beta = rec[kKHeads * kDim + kVHeads + h];
    for (unsigned j = 0; j < kDim; ++j) {
      const float correction =
          beta * rec[kKHeads * kDim + 2 * kVHeads + h * kDim + j];
      for (unsigned k = 0; k < kDim; ++k) {
        auto& value = state[(h * kDim + j) * kDim + k];
        value = decay * value + correction * rec[(h % kKHeads) * kDim + k];
        if (round_half)
          value = __half2float(__float2half_rn(value));
      }
    }
  }
}

std::vector<float> ProjectControls(std::span<const float> x,
                                   std::span<const __half> weights, unsigned k,
                                   unsigned rows) {
  std::vector<float> result(rows * 2 * kVHeads);
  for (unsigned t = 0; t < rows; ++t)
    for (unsigned h = 0; h < 2 * kVHeads; ++h) {
      float sum = 0;
      for (unsigned i = 0; i < k; ++i)
        sum += x[t * k + i] * __half2float(weights[h * k + i]);
      result[t * 2 * kVHeads + h] = sum;
    }
  return result;
}

void CheckQ8Rows(std::span<const float> ref,
                 std::span<const std::uint8_t> payload) {
  std::size_t offset = 0;
  for (std::size_t i = 0; i < ref.size(); i += 32, offset += 36) {
    __half ds[2];
    std::memcpy(ds, payload.data() + offset, sizeof(ds));
    const float scale = __half2float(ds[0]), sum = __half2float(ds[1]);
    float peak = 0;
    for (float v : ref.subspan(i, 32))
      peak = std::max(peak, std::abs(v));
    int codes = 0;
    const auto epsilon = std::ldexp(1.F, -24);
    if (!(std::abs(127 * scale - peak) <= .001F * peak + 127 * epsilon))
      throw std::runtime_error("GDN Q8 scale: block " + std::to_string(i / 32) +
                               " scale*127 " + std::to_string(127 * scale) +
                               " peak " + std::to_string(peak));
    for (unsigned j = 0; j < 32; ++j) {
      const int code = std::bit_cast<std::int8_t>(payload[offset + 4 + j]);
      codes += code;
      if (!(std::abs(code * scale - ref[i + j]) <=
            (.5F / 127 + .001F) * peak + 127 * epsilon))
        throw std::runtime_error("GDN Q8 value");
    }
    if (!(std::abs(scale * codes - sum) <=
          .001F * std::abs(scale * codes) + (1 + std::abs(codes)) * epsilon))
      throw std::runtime_error("GDN Q8 sum");
  }
  if (!std::ranges::all_of(payload.subspan(offset),
                           [](auto b) { return b == 0x3C; }))
    throw std::runtime_error("GDN Q8 output guard");
}

int RunCase(std::uint32_t kTokens, bool extreme_gates = false) {
  {
    const std::size_t kQkvCount = static_cast<std::size_t>(kTokens) * kChannels;
    const std::size_t kStateCount =
        static_cast<std::size_t>(kVHeads) * kDim * kDim;
    const std::size_t kConvState =
        static_cast<std::size_t>(kKernel - 1) * kChannels;
    const std::size_t kScratch =
        static_cast<std::size_t>(kTokens + kKernel) * kChannels;
    const std::size_t kQn = static_cast<std::size_t>(kTokens) * kKHeads * kDim;
    const std::size_t kRaw = static_cast<std::size_t>(kTokens) * kVHeads * kDim;
    const std::size_t kOut = static_cast<std::size_t>(kTokens) * kZ;

    const auto qkv = MakeValues(kQkvCount, 0x1234ABCDU, 1.0F);
    const auto z = MakeValues(kOut, 0x0BADF00DU, 2.0F);
    auto alpha_beta = MakeValues(
        static_cast<std::size_t>(kTokens) * 2 * kVHeads, 0xBADC0FFEU, 2.0F);
    const auto conv_w = MakeValues(
        static_cast<std::size_t>(kChannels) * kKernel, 0xDEADBEEFU, 0.5F);
    auto a = MakeValues(kVHeads, 0xC0FFEE11U, 1.0F, -1.5F);
    auto dt = MakeValues(kVHeads, 0xFEEDFACEU, 1.0F);
    if (extreme_gates) {
      // Finite gates on both sides of the softplus threshold and expf overflow.
      constexpr float gates[] = {-100.0F, 19.9F, 20.1F, 88.8F, 100.0F, 1000.0F};
      for (std::uint32_t h = 0; h < kVHeads; ++h) {
        a[h] = -0.01F;
        dt[h] = 0.0F;
        for (std::uint32_t t = 0; t < kTokens; ++t)
          alpha_beta[t * 2 * kVHeads + h] = gates[h % 6];
      }
    }
    const auto norm_w = MakeValues(kDim, 0x600DCAFEU, 0.5F, 1.0F);
    const auto conv_state = MakeValues(kConvState, 0x13579BDFU, 1.0F);
    const auto state = MakeValues(kStateCount, 0x2468ACE0U, 0.1F);

    HipBuffer<float> d_qkv(kQkvCount);
    HipBuffer<float> d_z(kOut);
    HipBuffer<float> d_alpha_beta(alpha_beta.size());
    HipBuffer<float> d_conv_w(conv_w.size());
    HipBuffer<float> d_a(kVHeads);
    HipBuffer<float> d_dt(kVHeads);
    HipBuffer<float> d_norm_w(kDim);
    HipBuffer<float> d_scratch(kScratch);
    HipBuffer<float> d_qn(kQn);
    HipBuffer<float> d_kn(kQn);
    HipBuffer<float> d_raw(kRaw);
    Upload(&d_qkv, qkv);
    Upload(&d_z, z);
    Upload(&d_alpha_beta, alpha_beta);
    Upload(&d_conv_w, conv_w);
    Upload(&d_a, a);
    Upload(&d_dt, dt);
    Upload(&d_norm_w, norm_w);

    const auto scalar = [&](unsigned rows, const std::vector<float>& seed) {
      return StableReference(
          std::span(qkv).first(std::size_t{rows} * kChannels),
          std::span(z).first(std::size_t{rows} * kZ),
          std::span(alpha_beta).first(std::size_t{rows} * 2 * kVHeads), conv_w,
          a, dt, norm_w, seed, conv_state);
    };
    const auto ref = scalar(kTokens, state);
    std::vector<float> outs[2];
    std::vector<float> states[2];
    std::vector<float> raws[2];
    std::vector<float> conv_out;
    for (int route = 0; route < 2; ++route) {
      HipBuffer<float> d_conv_state(kConvState);
      HipBuffer<float> d_state(kStateCount);
      HipBuffer<float> d_out(kOut);
      Upload(&d_conv_state, conv_state);
      Upload(&d_state, state);
      q::GatedDeltaNet(
          d_qkv.get(), kChannels, d_z.get(), kZ, d_alpha_beta.get(),
          d_conv_w.get(), d_a.get(), d_dt.get(), d_norm_w.get(),
          d_conv_state.get(), d_scratch.get(), d_qn.get(), d_kn.get(),
          d_raw.get(), d_state.get(), d_out.get(), nullptr, {}, {}, kTokens,
          kKHeads, kVHeads, kDim, kKernel, route == 1, false, kEps, nullptr);
      CheckHip(hipDeviceSynchronize(), "GDN synchronization");
      outs[route] = Download(&d_out, kOut);
      states[route] = Download(&d_state, kStateCount);
      raws[route] = Download(&d_raw, kRaw);
      {
        // FP16 state: widened on load, FP32 arithmetic, one rounding on
        // store. Both storage paths start at the representable seed.
        std::vector<__half> half_initial(kStateCount);
        std::vector<float> widened(kStateCount);
        for (std::size_t i = 0; i < kStateCount; ++i) {
          half_initial[i] = __float2half_rn(state[i]);
          widened[i] = __half2float(half_initial[i]);
        }
        const auto run = [&](void* device_state, q::GdnStateFormat format,
                             std::uint32_t count, q::GdnCheckpoint checkpoint) {
          Upload(&d_conv_state, conv_state);
          q::GatedDeltaNet(
              d_qkv.get(), kChannels, d_z.get(), kZ, d_alpha_beta.get(),
              d_conv_w.get(), d_a.get(), d_dt.get(), d_norm_w.get(),
              d_conv_state.get(), d_scratch.get(), d_qn.get(), d_kn.get(),
              d_raw.get(), device_state, d_out.get(), nullptr, {}, {}, count,
              kKHeads, kVHeads, kDim, kKernel, route == 1, false, kEps, nullptr,
              nullptr, checkpoint, 0, nullptr, false, nullptr, format);
          CheckHip(hipDeviceSynchronize(), "GDN FP16 state synchronization");
          return Download(&d_out, kOut);
        };
        Upload(&d_state, widened);
        const auto fp32_out =
            run(d_state.get(), q::GdnStateFormat::kFp32, kTokens, {});
        const auto fp32_state = Download(&d_state, kStateCount);
        HipBuffer<__half> d_half_state(kStateCount);
        CheckHip(hipMemcpy(d_half_state.get(), half_initial.data(),
                           d_half_state.bytes(), hipMemcpyHostToDevice),
                 "FP16 state upload");
        const auto fp16_out =
            run(d_half_state.get(), q::GdnStateFormat::kFp16, kTokens, {});
        std::vector<__half> fp16_state(kStateCount);
        CheckHip(hipMemcpy(fp16_state.data(), d_half_state.get(),
                           d_half_state.bytes(), hipMemcpyDeviceToHost),
                 "FP16 state download");
        const auto wide_ref = scalar(kTokens, widened);
        CheckValues(wide_ref.out, fp32_out, "F32 output from widened seed");
        CheckValues(wide_ref.out, fp16_out,
                    "FP16-state output from widened seed");
        CheckValues(wide_ref.state, fp32_state, "F32 state from widened seed");
        CheckValues(wide_ref.state, Widen(fp16_state), "narrowed state");
        // An FP16 in-pass checkpoint holds the state a prefix-only pass
        // stores, and does not change the full pass.
        const auto prefix = std::max(1U, kTokens / 2);
        const auto upload_half = [&] {
          CheckHip(hipMemcpy(d_half_state.get(), half_initial.data(),
                             d_half_state.bytes(), hipMemcpyHostToDevice),
                   "FP16 state upload");
        };
        const auto download_half = [](HipBuffer<__half>& buffer) {
          return DecodeState(DownloadBytes(buffer.get(), buffer.bytes()), true);
        };
        HipBuffer<__half> half_checkpoint(kStateCount);
        HipBuffer<float> conv_checkpoint(kConvState);
        upload_half();
        (void)run(d_half_state.get(), q::GdnStateFormat::kFp16, kTokens,
                  {half_checkpoint.get(), conv_checkpoint.get(), prefix});
        const auto full = download_half(d_half_state);
        const auto captured = download_half(half_checkpoint);
        upload_half();
        (void)run(d_half_state.get(), q::GdnStateFormat::kFp16, prefix, {});
        const auto prefix_ref = scalar(prefix, widened);
        CheckValues(prefix_ref.state, captured, "FP16 checkpoint");
        CheckValues(prefix_ref.state, download_half(d_half_state),
                    "FP16 prefix");
        CheckValues(wide_ref.state, full, "FP16 state with checkpoint");
      }
      constexpr std::size_t kCheckpointGuard = 16;
      constexpr float kCheckpointSentinel = 12345.0F;
      HipBuffer<float> checkpoint_state(kStateCount + kCheckpointGuard);
      HipBuffer<float> checkpoint_conv(kConvState + kCheckpointGuard);
      const auto forward = [&](std::uint32_t count,
                               q::GdnCheckpoint checkpoint) {
        Upload(&d_conv_state, conv_state);
        Upload(&d_state, state);
        q::GatedDeltaNet(d_qkv.get(), kChannels, d_z.get(), kZ,
                         d_alpha_beta.get(), d_conv_w.get(), d_a.get(),
                         d_dt.get(), d_norm_w.get(), d_conv_state.get(),
                         d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
                         d_state.get(), d_out.get(), nullptr, {}, {}, count,
                         kKHeads, kVHeads, kDim, kKernel, route == 1, false,
                         kEps, nullptr, nullptr, checkpoint);
      };
      for (const auto prefix : {1U, std::max(1U, kTokens / 2), kTokens}) {
        Upload(&checkpoint_state,
               std::vector<float>(kStateCount + kCheckpointGuard,
                                  kCheckpointSentinel));
        Upload(&checkpoint_conv,
               std::vector<float>(kConvState + kCheckpointGuard,
                                  kCheckpointSentinel));
        forward(kTokens,
                {checkpoint_state.get(), checkpoint_conv.get(), prefix});
        const auto final_state = Download(&d_state, kStateCount);
        const auto final_out = Download(&d_out, kOut);
        CheckValues(ref.state, final_state, "full state with checkpoint");
        CheckValues(ref.out, final_out, "full output with checkpoint");
        const auto captured =
            Download(&checkpoint_state, kStateCount + kCheckpointGuard);
        const auto history =
            Download(&checkpoint_conv, kConvState + kCheckpointGuard);
        forward(prefix, {});
        const auto expected_state = Download(&d_state, kStateCount);
        const auto expected_conv = Download(&d_conv_state, kConvState);
        const auto prefix_ref = scalar(prefix, state);
        CheckValues(prefix_ref.state, expected_state, "prefix state");
        CheckValues(prefix_ref.state, std::span(captured).first(kStateCount),
                    "checkpoint");
        if (!std::ranges::equal(prefix_ref.conv, expected_conv) ||
            !std::ranges::equal(prefix_ref.conv,
                                std::span(history).first(kConvState)))
          throw std::runtime_error("GDN checkpoint history");
        for (std::size_t i = 0; i < kCheckpointGuard; ++i)
          if (captured[kStateCount + i] != kCheckpointSentinel ||
              history[kConvState + i] != kCheckpointSentinel)
            throw std::runtime_error(
                "GDN checkpoint wrote beyond its boundary");
      }
      // Direct F16 output must equal narrowing the independently checked
      // F32 epilogue and must not change the recurrent state.
      constexpr std::size_t kHalfGuard = 16;
      HipBuffer<__half> d_half(kOut + kHalfGuard);
      CheckHip(hipMemset(d_half.get(), 0x7F, d_half.bytes()), "half guard");
      Upload(&d_conv_state, conv_state);
      Upload(&d_state, state);
      q::GatedDeltaNet(d_qkv.get(), kChannels, d_z.get(), kZ,
                       d_alpha_beta.get(), d_conv_w.get(), d_a.get(),
                       d_dt.get(), d_norm_w.get(), d_conv_state.get(),
                       d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
                       d_state.get(), nullptr, nullptr, {}, {}, kTokens,
                       kKHeads, kVHeads, kDim, kKernel, route == 1, false, kEps,
                       nullptr, d_half.get());
      std::vector<__half> half(kOut + kHalfGuard);
      CheckHip(hipMemcpy(half.data(), d_half.get(), d_half.bytes(),
                         hipMemcpyDeviceToHost),
               "half output");
      CheckValues(ref.out, Widen(std::span(half).first(kOut)), "F16 epilogue");
      for (std::size_t i = kOut; i < half.size(); ++i) {
        std::uint16_t bits;
        std::memcpy(&bits, &half[i], sizeof(bits));
        if (bits != 0x7F7F)
          throw std::runtime_error("GDN F16 epilogue wrote past its output");
      }
      const auto half_state = Download(&d_state, kStateCount);
      CheckValues(ref.state, half_state, "F16 epilogue state");
      constexpr std::size_t kHalfStride = kZ + 32;
      const auto padded_count = (kTokens - 1) * kHalfStride + kZ + kHalfGuard;
      HipBuffer<__half> padded(padded_count);
      CheckHip(hipMemset(padded.get(), 0x7F, padded.bytes()), "padded guard");
      Upload(&d_conv_state, conv_state);
      Upload(&d_state, state);
      q::GatedDeltaNet(d_qkv.get(), kChannels, d_z.get(), kZ,
                       d_alpha_beta.get(), d_conv_w.get(), d_a.get(),
                       d_dt.get(), d_norm_w.get(), d_conv_state.get(),
                       d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
                       d_state.get(), nullptr, nullptr, {}, {}, kTokens,
                       kKHeads, kVHeads, kDim, kKernel, route == 1, false, kEps,
                       nullptr, padded.get(), {}, kHalfStride);
      std::vector<__half> padded_host(padded_count);
      CheckHip(hipMemcpy(padded_host.data(), padded.get(), padded.bytes(),
                         hipMemcpyDeviceToHost),
               "padded half output");
      for (std::size_t i = 0; i < padded_count; ++i) {
        const auto token = i / kHalfStride;
        const auto channel = i % kHalfStride;
        if (token < kTokens && channel < kZ) {
          if (!channel)
            CheckValues(std::span(ref.out).subspan(token * kZ, kZ),
                        Widen(std::span(padded_host).subspan(i, kZ)),
                        "padded F16 output");
        } else {
          std::uint16_t bits;
          std::memcpy(&bits, &padded_host[i], sizeof(bits));
          if (bits != 0x7F7F)
            throw std::runtime_error("padded GDN output overwrote padding");
        }
      }
      // The causal conv's output (the scratch's first rows) against a CPU
      // reference over the same history.
      conv_out = Download(&d_scratch, kScratch);
      double worst_conv = 0.0;
      for (std::uint32_t t = 0; t < kTokens; ++t) {
        for (std::uint32_t c = 0; c < kChannels; ++c) {
          double acc = 0.0;
          for (std::uint32_t k = 0; k < kKernel; ++k) {
            const std::int32_t src = static_cast<std::int32_t>(t + k) -
                                     static_cast<std::int32_t>(kKernel - 1);
            const double v =
                src >= 0
                    ? qkv[static_cast<std::size_t>(src) * kChannels + c]
                    : conv_state[static_cast<std::size_t>(kKernel - 1 + src) *
                                     kChannels +
                                 c];
            acc += static_cast<double>(conv_w[c * kKernel + k]) * v;
          }
          const double ref = acc / (1.0 + std::exp(-acc));
          if (!std::isfinite(
                  conv_out[static_cast<std::size_t>(t) * kChannels + c]))
            return 1;
          worst_conv = std::max(
              worst_conv,
              std::abs(ref -
                       conv_out[static_cast<std::size_t>(t) * kChannels + c]) /
                  std::max(1e-3, std::abs(ref)));
        }
      }
      std::cout << "GDN conv vs CPU worst relative error " << worst_conv
                << '\n';
      if (worst_conv > 1e-4) {
        return 1;
      }
    }
    if (kTokens <= 8) {
      // Every committed prefix must match a fresh forward of that prefix.
      // The batch leaves the state it started from and writes compact
      // per-token records only.
      constexpr std::size_t kGuard = 32;
      constexpr float kSentinel = 12345.0F;
      const std::size_t saved = kTokens - 1;
      std::vector<std::size_t> state_offsets(saved);
      std::size_t state_storage = kGuard;
      for (std::size_t i = saved; i-- > 0;) {
        state_offsets[i] = state_storage;
        state_storage +=
            q::GdnRollbackRowFloats(i, kKHeads, kVHeads, kDim) + kGuard;
      }
      HipBuffer<float> state_snaps(state_storage);
      HipBuffer<float> conv_snaps(saved * kConvState + kGuard);
      Upload(&state_snaps, std::vector<float>(state_storage, kSentinel));
      Upload(&conv_snaps,
             std::vector<float>(saved * kConvState + kGuard, kSentinel));
      HipBuffer<float> current_state(kStateCount), current_conv(kConvState);
      HipBuffer<float> current_out(kOut);
      HipBuffer<q::GdnBatchItem> batch_items(3);
      const auto packed = [&](void* seed, q::GdnStateFormat format,
                              std::uint32_t n, q::RollbackRows states,
                              q::RollbackRows convs) {
        // Cancelled peers have no valid pointers. Every batch stage must
        // skip them before reading or mutating any request-local state.
        std::array<q::GdnBatchItem, 3> items{};
        items[1] = {d_qkv.get(),
                    d_z.get(),
                    d_alpha_beta.get(),
                    current_conv.get(),
                    d_scratch.get(),
                    d_qn.get(),
                    d_kn.get(),
                    d_raw.get(),
                    seed,
                    current_out.get(),
                    states,
                    convs,
                    n};
        CheckHip(hipMemcpy(batch_items.get(), items.data(), batch_items.bytes(),
                           hipMemcpyHostToDevice),
                 "batch descriptors");
        if (!q::GatedDeltaNetBatch(batch_items.get(), items.size(), kTokens, 2U,
                                   kChannels, kZ, d_conv_w.get(), d_a.get(),
                                   d_dt.get(), d_norm_w.get(), kKHeads, kVHeads,
                                   kDim, kEps, nullptr, false, format))
          throw std::runtime_error("GDN batch launch failed");
      };
      auto forward = [&](std::uint32_t n, float* ss, float* cs,
                         bool batch = false) {
        TestRollbackRows states, convs;
        // Reverse the physical rows to prove that the kernel honors independent
        // prefix addresses rather than relying on a contiguous allocation.
        for (std::size_t i = 0; i < saved; ++i) {
          states.rows[i] = ss ? ss + state_offsets[i] : nullptr;
          convs.rows[i] = cs ? cs + (saved - 1 - i) * kConvState : nullptr;
        }
        Upload(&current_state, state);
        Upload(&current_conv, conv_state);
        if (batch) {
          packed(current_state.get(), q::GdnStateFormat::kFp32, n, states,
                 convs);
          return;
        }
        q::GatedDeltaNet(d_qkv.get(), kChannels, d_z.get(), kZ,
                         d_alpha_beta.get(), d_conv_w.get(), d_a.get(),
                         d_dt.get(), d_norm_w.get(), current_conv.get(),
                         d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
                         current_state.get(), current_out.get(), nullptr,
                         states, convs, n, kKHeads, kVHeads, kDim, kKernel,
                         false, false, kEps, nullptr);
      };
      forward(kTokens, state_snaps.get(), conv_snaps.get());
      const auto saved_states = Download(&state_snaps, state_storage);
      const auto saved_convs =
          Download(&conv_snaps, saved * kConvState + kGuard);
      const auto final_state = Download(&current_state, kStateCount);
      const auto final_out = Download(&current_out, kOut);
      // Deferred (n > 1): the state the batch started from.
      const auto check_deferred = [&](const std::vector<float>& live) {
        if (kTokens > 1 && live != state)
          throw std::runtime_error("GDN modified deferred input");
        if (kTokens == 1)
          CheckValues(ref.state, live, "single-row verification state");
      };
      check_deferred(final_state);
      CheckValues(ref.out, final_out, "verification output");
      forward(kTokens, state_snaps.get(), conv_snaps.get(), true);
      const auto exact = [](const auto& a, const auto& b) {
        return a.size() == b.size() &&
               std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
      };
      check_deferred(Download(&current_state, kStateCount));
      CheckValues(ref.out, Download(&current_out, kOut),
                  "batched verification output");
      if (!exact(Download(&conv_snaps, saved * kConvState + kGuard),
                 saved_convs))
        throw std::runtime_error("GDN batch history");
      for (std::size_t i = 0; i < kGuard; ++i) {
        if (saved_states[i] != kSentinel ||
            saved_convs[saved * kConvState + i] != kSentinel) {
          throw std::runtime_error("GDN wrote before its last rollback row");
        }
      }
      for (std::size_t row = 0; row < saved; ++row) {
        const auto end = state_offsets[row] +
                         q::GdnRollbackRowFloats(row, kKHeads, kVHeads, kDim);
        for (std::size_t i = 0; i < kGuard; ++i)
          if (saved_states[end + i] != kSentinel)
            throw std::runtime_error("GDN overwrote a compact rollback row");
      }
      // A one-token batch updates in place and records nothing.
      for (std::uint32_t keep = 1; kTokens > 1 && keep <= kTokens; ++keep) {
        forward(keep, nullptr, nullptr, true);
        const auto expected_state = Download(&current_state, kStateCount);
        const auto expected_conv = Download(&current_conv, kConvState);
        const auto prefix = scalar(keep, state);
        CheckValues(prefix.state, expected_state, "fresh prefix");
        // Restore accepts independent state and a packed update log. Each
        // record contains the normalized key, decay, beta and prediction error.
        const auto replay_ref = [&](std::vector<float> result,
                                    const std::vector<float>& logs) {
          for (unsigned t = 0; t < keep; ++t) {
            const auto offset =
                t + 1 == kTokens && t
                    ? state_offsets[0] +
                          q::GdnRollbackRecordFloats(kKHeads, kVHeads, kDim)
                    : state_offsets[t];
            ReplayRecord(result, logs.data() + offset);
          }
          return result;
        };
        {
          // FP16 state: the commit widens the stored state, replays the FP32
          // records and rounds once (saturated, NaN kept).
          std::vector<__half> half(kStateCount);
          std::vector<float> widened(kStateCount);
          for (std::size_t i = 0; i < kStateCount; ++i) {
            half[i] = __float2half_rn(state[i]);
            widened[i] = __half2float(half[i]);
          }
          const auto rounded = replay_ref(widened, saved_states);
          TestRollbackRows rows;
          for (std::size_t i = 0; i < saved; ++i)
            rows.rows[i] = state_snaps.get() + state_offsets[i];
          HipBuffer<__half> d_half(kStateCount);
          CheckHip(hipMemcpy(d_half.get(), half.data(), d_half.bytes(),
                             hipMemcpyHostToDevice),
                   "FP16 restore upload");
          q::RestoreGdnState(d_half.get(), q::GdnStateFormat::kFp16, rows, keep,
                             kTokens, kKHeads, kVHeads, kDim, nullptr);
          CheckHip(hipMemcpy(half.data(), d_half.get(), d_half.bytes(),
                             hipMemcpyDeviceToHost),
                   "FP16 restore download");
          CheckValues(rounded, Widen(half), "FP16 replay");
        }
        TestRollbackRows replay;
        for (std::size_t i = 0; i < saved; ++i)
          replay.rows[i] = state_snaps.get() + state_offsets[i];
        Upload(&current_state, state);
        q::RestoreGdnState(current_state.get(), q::GdnStateFormat::kFp32,
                           replay, keep, kTokens, kKHeads, kVHeads, kDim,
                           nullptr);
        const auto restored_state = Download(&current_state, kStateCount);
        CheckValues(prefix.state, restored_state, "restored prefix");
        if ((keep < kTokens &&
             std::memcmp(expected_conv.data(),
                         saved_convs.data() + (saved - keep) * kConvState,
                         kConvState * sizeof(float)))) {
          throw std::runtime_error("GDN rollback prefix changed state");
        }
        {
          // One launch for several layers (RestoreGdnLayers) commits each
          // exactly as RestoreGdnState commits that layer alone, and copies
          // the kept prefix's convolution history only where a layer names
          // its source. Every layer has its own state, records and history,
          // so a layer read through another's inputs fails.
          constexpr std::size_t kLayers = 5;
          std::vector<std::unique_ptr<HipBuffer<float>>> states32, records,
              convs, sources;
          std::vector<std::unique_ptr<HipBuffer<__half>>> states16;
          std::vector<std::vector<__half>> halves(kLayers);
          std::vector<std::vector<float>> initials(kLayers), want32(kLayers),
              want16(kLayers);
          DeviceTable<q::GdnRestoreLayer> batch(kLayers), half_batch(kLayers);
          std::vector<TestRollbackRows> layer_rows(kLayers);
          for (std::size_t l = 0; l < kLayers; ++l) {
            const float scale = 1.0F + 0.03125F * static_cast<float>(l);
            std::vector<float> initial(state);
            for (std::size_t i = 0; i < initial.size(); ++i)
              initial[i] = initial[i] * scale + 0.001F * static_cast<float>(l);
            std::vector<float> layer_records(saved_states);
            for (float& value : layer_records)
              value *= scale;
            std::vector<float> source(kConvState);
            for (std::size_t i = 0; i < kConvState; ++i)
              source[i] = static_cast<float>(l * kConvState + i);
            states32.push_back(std::make_unique<HipBuffer<float>>(kStateCount));
            records.push_back(
                std::make_unique<HipBuffer<float>>(layer_records.size()));
            convs.push_back(std::make_unique<HipBuffer<float>>(kConvState));
            sources.push_back(std::make_unique<HipBuffer<float>>(kConvState));
            states16.push_back(
                std::make_unique<HipBuffer<__half>>(kStateCount));
            Upload(states32.back().get(), initial);
            Upload(records.back().get(), layer_records);
            Upload(convs.back().get(),
                   std::vector<float>(kConvState, kSentinel));
            Upload(sources.back().get(), source);
            for (const float value : initial)
              halves[l].push_back(__float2half_rn(value));
            initials[l] = initial;
            want32[l] = replay_ref(initial, layer_records);
            want16[l] = replay_ref(Widen(halves[l]), layer_records);
            CheckHip(hipMemcpy(states16.back()->get(), halves[l].data(),
                               states16.back()->bytes(), hipMemcpyHostToDevice),
                     "FP16 layer upload");
            for (std::size_t i = 0; i < saved; ++i)
              layer_rows[l].rows[i] = records.back()->get() + state_offsets[i];
            const bool copy = keep < kTokens && l % 2 == 0;
            batch[l].state = states32.back()->get();
            batch[l].rows = layer_rows[l];
            batch[l].conv = convs.back()->get();
            batch[l].conv_src = copy ? sources.back()->get() : nullptr;
            half_batch[l].state = states16.back()->get();
            half_batch[l].rows = layer_rows[l];
          }
          if (keep == 1) {
            DeviceTable<q::GdnRestoreLayer> histories(41);
            histories.back().conv = convs.front()->get();
            histories.back().conv_src = sources.front()->get();
            q::CopyGdnHistories(histories.Upload(), kConvState, nullptr);
            if (Download(convs.front().get(), kConvState) !=
                Download(sources.front().get(), kConvState))
              throw std::runtime_error("41st GDN layer history missed");
            Upload(convs.front().get(),
                   std::vector<float>(kConvState, kSentinel));
          }
          q::RestoreGdnLayers(batch.Upload(), q::GdnStateFormat::kFp32, keep,
                              kTokens, kKHeads, kVHeads, kDim,
                              static_cast<std::uint32_t>(kConvState), nullptr);
          q::RestoreGdnLayers(half_batch.Upload(), q::GdnStateFormat::kFp16,
                              keep, kTokens, kKHeads, kVHeads, kDim,
                              static_cast<std::uint32_t>(kConvState), nullptr);
          // Layer 0 has the shared fixture's state and records.
          CheckValues(prefix.state, want32[0], "replayed first layer");
          for (std::size_t l = 0; l < kLayers; ++l) {
            const bool copy = keep < kTokens && l % 2 == 0;
            const auto got32 = Download(states32[l].get(), kStateCount);
            const auto conv = Download(convs[l].get(), kConvState);
            std::vector<__half> got16(kStateCount);
            CheckHip(hipMemcpy(got16.data(), states16[l]->get(),
                               states16[l]->bytes(), hipMemcpyDeviceToHost),
                     "FP16 layer download");
            bool conv_ok = true;
            for (std::size_t i = 0; i < kConvState; ++i)
              conv_ok =
                  conv_ok &&
                  conv[i] == (copy ? static_cast<float>(l * kConvState + i)
                                   : kSentinel);
            CheckValues(want32[l], got32, "batched F32 restore");
            CheckValues(want16[l], Widen(got16), "batched FP16 restore");
            if (!conv_ok)
              throw std::runtime_error(
                  "GDN layer commit differs from RestoreGdnState");
          }
          // A separate source state (RollbackWide's commit from
          // wide_state_): the same bits as copying it to the destination
          // first and committing in place, the source untouched; with no
          // rows it is a plain copy. Single and batched launches, both
          // formats; the destinations start as sentinels.
          std::vector<std::unique_ptr<HipBuffer<float>>> src32, dst32;
          std::vector<std::unique_ptr<HipBuffer<__half>>> src16, dst16;
          const std::vector<__half> half_sentinel(kStateCount,
                                                  __float2half_rn(kSentinel));
          const auto reset = [&](std::size_t l) {
            Upload(src32[l].get(), initials[l]);
            Upload(dst32[l].get(), std::vector<float>(kStateCount, kSentinel));
            CheckHip(hipMemcpy(src16[l]->get(), halves[l].data(),
                               src16[l]->bytes(), hipMemcpyHostToDevice),
                     "FP16 source upload");
            CheckHip(hipMemcpy(dst16[l]->get(), half_sentinel.data(),
                               dst16[l]->bytes(), hipMemcpyHostToDevice),
                     "FP16 destination upload");
          };
          const auto check = [&](std::size_t l, std::uint32_t rows,
                                 const char* what) {
            const auto got32 = Download(dst32[l].get(), kStateCount);
            const auto kept32 = Download(src32[l].get(), kStateCount);
            std::vector<__half> got16(kStateCount), kept16(kStateCount);
            CheckHip(hipMemcpy(got16.data(), dst16[l]->get(), dst16[l]->bytes(),
                               hipMemcpyDeviceToHost),
                     "FP16 destination download");
            CheckHip(hipMemcpy(kept16.data(), src16[l]->get(),
                               src16[l]->bytes(), hipMemcpyDeviceToHost),
                     "FP16 source download");
            if (rows) {
              CheckValues(want32[l], got32, "diverging F32 restore");
              CheckValues(want16[l], Widen(got16), "diverging FP16 restore");
            } else if (got32 != initials[l] ||
                       std::memcmp(got16.data(), halves[l].data(),
                                   kStateCount * sizeof(__half))) {
              throw std::runtime_error(
                  "empty GDN restore changed copied state");
            }
            if (std::memcmp(kept32.data(), initials[l].data(),
                            kStateCount * sizeof(float)) ||
                std::memcmp(kept16.data(), halves[l].data(),
                            kStateCount * sizeof(__half)))
              throw std::runtime_error(
                  std::string("GDN commit from a source state differs: ") +
                  what + " keep=" + std::to_string(keep) +
                  " rows=" + std::to_string(rows));
          };
          for (std::size_t l = 0; l < kLayers; ++l) {
            src32.push_back(std::make_unique<HipBuffer<float>>(kStateCount));
            dst32.push_back(std::make_unique<HipBuffer<float>>(kStateCount));
            src16.push_back(std::make_unique<HipBuffer<__half>>(kStateCount));
            dst16.push_back(std::make_unique<HipBuffer<__half>>(kStateCount));
          }
          for (const std::uint32_t rows : {keep, 0U}) {
            for (std::size_t l = 0; l < kLayers; ++l) {
              reset(l);
              q::RestoreGdnState(dst32[l]->get(), q::GdnStateFormat::kFp32,
                                 layer_rows[l], rows, kTokens, kKHeads, kVHeads,
                                 kDim, nullptr, src32[l]->get());
              q::RestoreGdnState(dst16[l]->get(), q::GdnStateFormat::kFp16,
                                 layer_rows[l], rows, kTokens, kKHeads, kVHeads,
                                 kDim, nullptr, src16[l]->get());
              CheckHip(hipDeviceSynchronize(), "GDN source commit");
              check(l, rows, "single");
            }
            DeviceTable<q::GdnRestoreLayer> from32(kLayers), from16(kLayers);
            for (std::size_t l = 0; l < kLayers; ++l) {
              reset(l);
              from32[l].state = dst32[l]->get();
              from32[l].src = src32[l]->get();
              from32[l].rows = layer_rows[l];
              from16[l].state = dst16[l]->get();
              from16[l].src = src16[l]->get();
              from16[l].rows = layer_rows[l];
            }
            q::RestoreGdnLayers(from32.Upload(), q::GdnStateFormat::kFp32, rows,
                                kTokens, kKHeads, kVHeads, kDim,
                                static_cast<std::uint32_t>(kConvState),
                                nullptr);
            q::RestoreGdnLayers(from16.Upload(), q::GdnStateFormat::kFp16, rows,
                                kTokens, kKHeads, kVHeads, kDim,
                                static_cast<std::uint32_t>(kConvState),
                                nullptr);
            CheckHip(hipDeviceSynchronize(), "GDN source layer commit");
            for (std::size_t l = 0; l < kLayers; ++l)
              check(l, rows, "batched");
          }
        }
      }

      // Packed FP16 starts from a representable seed. Speculative rows
      // defer the only state rounding until the accepted prefix is known.
      {
        std::vector<__half> half(kStateCount);
        std::ranges::transform(state, half.begin(),
                               [](float x) { return __float2half_rn(x); });
        const auto seed = Widen(half);
        const auto expected = scalar(kTokens, seed);
        HipBuffer<__half> live(kStateCount);
        CheckHip(hipMemcpy(live.get(), half.data(), live.bytes(),
                           hipMemcpyHostToDevice),
                 "packed FP16 seed");
        Upload(&current_conv, conv_state);
        Upload(&current_out, std::vector<float>(kOut, kSentinel));
        Upload(&state_snaps, std::vector<float>(state_storage, kSentinel));
        TestRollbackRows rows, convs;
        for (std::size_t i = 0; i < saved; ++i) {
          rows.rows[i] = state_snaps.get() + state_offsets[i];
          convs.rows[i] = conv_snaps.get() + i * kConvState;
        }
        packed(live.get(), q::GdnStateFormat::kFp16, kTokens, rows, convs);
        CheckValues(expected.out, Download(&current_out, kOut),
                    "packed FP16 output");
        const auto read = [&] {
          return DecodeState(DownloadBytes(live.get(), live.bytes()), true);
        };
        if (saved) {
          if (read() != seed)
            throw std::runtime_error("packed FP16 modified deferred state");
          const auto keep = kTokens / 2;
          q::RestoreGdnState(live.get(), q::GdnStateFormat::kFp16, rows, keep,
                             kTokens, kKHeads, kVHeads, kDim, nullptr);
          CheckValues(scalar(keep, seed).state, read(), "packed FP16 prefix");
          CheckHip(hipMemcpy(live.get(), half.data(), live.bytes(),
                             hipMemcpyHostToDevice),
                   "packed FP16 reset");
          q::RestoreGdnState(live.get(), q::GdnStateFormat::kFp16, rows,
                             kTokens, kTokens, kKHeads, kVHeads, kDim, nullptr);
        }
        CheckValues(expected.state, read(), "packed FP16 state");
      }

      // The PLE convolution has a dilated history and the same prefix contract.
      constexpr std::uint32_t kDilation = 2;
      constexpr std::size_t kPleHistory = (kKernel - 1) * kDilation * kChannels;
      const auto ple_history = MakeValues(kPleHistory, 0x12873491U, 1.0F);
      HipBuffer<float> ple_current(kPleHistory);
      HipBuffer<float> ple_out(kQkvCount),
          ple_snaps(saved * kPleHistory + kGuard);
      Upload(&ple_snaps,
             std::vector<float>(saved * kPleHistory + kGuard, kSentinel));
      auto ple = [&](std::uint32_t n, float* snapshots) {
        TestRollbackRows rows;
        for (std::size_t i = 0; i < saved; ++i)
          rows.rows[i] =
              snapshots ? snapshots + (saved - 1 - i) * kPleHistory : nullptr;
        Upload(&ple_current, ple_history);
        q::PleConv(d_qkv.get(), d_conv_w.get(), ple_current.get(),
                   ple_out.get(), rows, n, kChannels, kKernel, kDilation,
                   nullptr);
      };
      ple(kTokens, ple_snaps.get());
      const auto saved_ple = Download(&ple_snaps, saved * kPleHistory + kGuard);
      const auto full_ple = Download(&ple_current, kPleHistory);
      const auto full_ple_out = Download(&ple_out, kQkvCount);
      for (std::size_t i = 0; i < kGuard; ++i) {
        if (saved_ple[saved * kPleHistory + i] != kSentinel)
          throw std::runtime_error("PLE wrote an unused final snapshot");
      }
      for (std::uint32_t keep = 1; keep <= kTokens; ++keep) {
        ple(keep, nullptr);
        const auto expected = Download(&ple_current, kPleHistory);
        const float* actual =
            keep == kTokens ? full_ple.data()
                            : saved_ple.data() + (saved - keep) * kPleHistory;
        if (std::memcmp(expected.data(), actual, kPleHistory * sizeof(float)))
          throw std::runtime_error("PLE rollback prefix changed history");
      }
      const auto plain_ple_out = Download(&ple_out, kQkvCount);
      std::vector<float> ple_expected(kQkvCount);
      std::vector<float> sequence(ple_history);
      sequence.insert(sequence.end(), qkv.begin(), qkv.end());
      for (unsigned t = 0; t < kTokens; ++t)
        for (unsigned c = 0; c < kChannels; ++c) {
          float v = 0;
          for (unsigned tap = 0; tap < kKernel; ++tap)
            v += conv_w[c * kKernel + tap] *
                 sequence[(t + tap * kDilation) * kChannels + c];
          ple_expected[t * kChannels + c] = v / (1.F + std::exp(-v));
        }
      gufo::testing::recurrent::Error(ple_expected, full_ple_out, 1e-4,
                                      "dilated convolution");
      gufo::testing::recurrent::Error(ple_expected, plain_ple_out, 1e-4,
                                      "dilated convolution with history");
    }
    for (float v : outs[1]) {
      if (!std::isfinite(v)) {
        std::cerr << "row-split output is not finite\n";
        return 1;
      }
    }
    {
      // Double-precision recurrence over the conv output: the final state and
      // the normalized, gated output rows of both routes against it, and the
      // raw rows of the decode route.
      std::vector<float> raw_ref(kRaw);
      std::vector<float> state_ref(kStateCount);
      std::vector<double> S(static_cast<std::size_t>(kDim) * kDim);
      for (std::uint32_t h = 0; h < kVHeads; ++h) {
        const std::uint32_t kh = h % kKHeads;
        for (std::size_t i = 0; i < S.size(); ++i) {
          S[i] = state[h * S.size() + i];
        }
        for (std::uint32_t t = 0; t < kTokens; ++t) {
          const float* row = conv_out.data() + t * kChannels;
          const float* q = row + kh * kDim;
          const float* k = row + (kKHeads + kh) * kDim;
          const float* v = row + 2 * kKHeads * kDim + h * kDim;
          double qs = 0.0;
          double ks = 0.0;
          for (std::uint32_t i = 0; i < kDim; ++i) {
            qs += static_cast<double>(q[i]) * q[i];
            ks += static_cast<double>(k[i]) * k[i];
          }
          const double q_scale = 1.0 / std::sqrt(qs + kEps) / std::sqrt(128.0);
          const double inv_k = 1.0 / std::sqrt(ks + kEps);
          const double alpha = alpha_beta[t * 2 * kVHeads + h];
          const double beta_raw = alpha_beta[t * 2 * kVHeads + kVHeads + h];
          const double x = alpha + dt[h];
          const double softplus =
              std::max(x, 0.0) + std::log1p(std::exp(-std::abs(x)));
          const double g = std::exp(a[h] * softplus);
          const double beta = 1.0 / (1.0 + std::exp(-beta_raw));
          for (std::uint32_t r = 0; r < kDim; ++r) {
            double u = 0.0;
            for (std::uint32_t c = 0; c < kDim; ++c) {
              S[r * kDim + c] *= g;
              u += S[r * kDim + c] * k[c] * inv_k;
            }
            const double delta = (v[r] - u) * beta;
            double o = 0.0;
            for (std::uint32_t c = 0; c < kDim; ++c) {
              S[r * kDim + c] += delta * k[c] * inv_k;
              o += S[r * kDim + c] * q[c] * q_scale;
            }
            raw_ref[(t * kVHeads + h) * kDim + r] = static_cast<float>(o);
          }
        }
        for (std::size_t i = 0; i < S.size(); ++i) {
          state_ref[h * S.size() + i] = static_cast<float>(S[i]);
        }
      }
      std::vector<double> out_ref(kOut);
      for (std::uint32_t tt = 0; tt < kTokens; ++tt) {
        for (std::uint32_t h = 0; h < kVHeads; ++h) {
          const std::size_t row = (tt * kVHeads + h) * kDim;
          double ss = 0.0;
          for (std::uint32_t v = 0; v < kDim; ++v)
            ss += static_cast<double>(raw_ref[row + v]) * raw_ref[row + v];
          const double scale = 1.0 / std::sqrt(ss / kDim + kEps);
          for (std::uint32_t v = 0; v < kDim; ++v) {
            const double gate = 1.0 / (1.0 + std::exp(-static_cast<double>(
                                                 z[tt * kZ + h * kDim + v])));
            out_ref[row + v] = raw_ref[row + v] * scale * norm_w[v] * gate;
          }
        }
      }
      // Per (token, head) row and per-head state: worst error over that
      // row's / head's own RMS (heads decay at very different rates).
      const auto worst_rows = [&](const auto& reference, const auto& actual) {
        double result = 0.0;
        for (std::uint32_t tt = 0; tt < kTokens; ++tt) {
          for (std::uint32_t h = 0; h < kVHeads; ++h) {
            double ss = 0.0;
            double worst = 0.0;
            for (std::uint32_t v = 0; v < kDim; ++v) {
              const std::size_t idx = (tt * kVHeads + h) * kDim + v;
              const auto expected = static_cast<double>(reference[idx]);
              if (!std::isfinite(actual[idx]))
                return std::numeric_limits<double>::infinity();
              ss += expected * expected;
              worst = std::max(worst, std::abs(expected - actual[idx]));
            }
            result = std::max(result, worst / std::sqrt(ss / kDim + 1e-30));
          }
        }
        return result;
      };
      const double worst_raw = worst_rows(raw_ref, raws[0]);
      double worst_row[2] = {0.0, 0.0};
      double worst_head[2] = {0.0, 0.0};
      for (int route = 0; route < 2; ++route) {
        worst_row[route] = worst_rows(out_ref, outs[route]);
        for (std::uint32_t h = 0; h < kVHeads; ++h) {
          double ss = 0.0;
          double worst = 0.0;
          for (std::uint32_t i = 0; i < kDim * kDim; ++i) {
            const std::size_t idx = h * kDim * kDim + i;
            if (!std::isfinite(states[route][idx]))
              return 1;
            ss += static_cast<double>(state_ref[idx]) * state_ref[idx];
            worst =
                std::max(worst, std::abs(static_cast<double>(state_ref[idx]) -
                                         states[route][idx]));
          }
          worst_head[route] = std::max(
              worst_head[route], worst / std::sqrt(ss / (kDim * kDim) + 1e-30));
        }
      }
      std::cout << "  per row / head over own RMS: raw route0 " << worst_raw
                << "; output route0 " << worst_row[0] << " route1 "
                << worst_row[1] << "; state route0 " << worst_head[0]
                << " route1 " << worst_head[1] << '\n';
      // Both routes accumulate in F32: F64 agreement to accumulation order.
      if (std::max({worst_raw, worst_row[0], worst_row[1], worst_head[0],
                    worst_head[1]}) > 1e-3) {
        return 1;
      }
    }
    const double worst_out = WorstRelative(outs[0], outs[1]);
    const double worst_state = WorstRelative(states[0], states[1]);
    std::cout << "GDN row-split worst relative error: output " << worst_out
              << ", state " << worst_state << "; over RMS: output "
              << WorstOverRms(outs[0], outs[1]) << ", state "
              << WorstOverRms(states[0], states[1]) << '\n';
    // Cross-route drift is diagnostic; the per-route CPU checks above decide
    // correctness.
    return 0;
  }
}

// Output layouts of a prefill pass: F32 rows, F16 rows with a padded stride
// (the ssm_out F16 GEMM's input) and the W8A8 GEMM's tiled Q8 activations.
enum class SplitOutput { kF32, kHalf, kQ8 };

// The W8A8 activation tiles (kernels_internal.hpp): 16 tokens x one 32-wide
// K block, two 256-byte halves of 16 tokens x 16 codes, then 16 F32 scales.
constexpr std::size_t kQ8TileTokens = 16;
constexpr std::size_t kQ8TileBytes = 576;
constexpr std::size_t kSplitHalfStride = kZ + 32;

// One token row of a pass's output, as bytes comparable across passes: the
// row itself, or for Q8 its codes followed by its block scales.
std::vector<std::uint8_t> OutputRow(const std::vector<std::uint8_t>& out,
                                    SplitOutput mode, std::uint32_t row) {
  switch (mode) {
    case SplitOutput::kF32: {
      const auto* first = out.data() + std::size_t{row} * kZ * sizeof(float);
      return {first, first + kZ * sizeof(float)};
    }
    case SplitOutput::kHalf: {
      const auto* first =
          out.data() + std::size_t{row} * kSplitHalfStride * sizeof(__half);
      return {first, first + kZ * sizeof(__half)};
    }
    case SplitOutput::kQ8: {
      constexpr std::size_t blocks = kZ / 32;
      std::vector<std::uint8_t> bytes(kZ + blocks * sizeof(float));
      const std::size_t tt = row / kQ8TileTokens;
      const std::size_t tl = row % kQ8TileTokens;
      for (std::size_t kb = 0; kb < blocks; ++kb) {
        const auto* tile = out.data() + ((tt * blocks) + kb) * kQ8TileBytes;
        for (std::size_t lane = 0; lane < 32; ++lane)
          bytes[kb * 32 + lane] =
              tile[((lane >> 4U) * 256) + (tl * 16) + (lane & 15U)];
        std::memcpy(bytes.data() + kZ + kb * sizeof(float),
                    tile + 512 + tl * sizeof(float), sizeof(float));
      }
      return bytes;
    }
  }
  return {};
}

// Score split passes and prefix checkpoints against the same logical CPU
// history. FP16 storage introduces a rounding boundary at the split.
void CheckSplitPasses(std::uint32_t tokens, SplitOutput mode,
                      std::initializer_list<std::uint32_t> tails,
                      bool stable = false,
                      q::GdnStateFormat format = q::GdnStateFormat::kFp32) {
  const std::size_t qkv_count = std::size_t{tokens} * kChannels;
  const std::size_t state_count = std::size_t{kVHeads} * kDim * kDim;
  const std::size_t conv_count = std::size_t{kKernel - 1} * kChannels;
  const std::size_t out_count = std::size_t{tokens} * kZ;
  const auto qkv = MakeValues(qkv_count, 0x5B117001U, 1.0F);
  const auto z = MakeValues(out_count, 0x5B117002U, 2.0F);
  const auto alpha_beta =
      MakeValues(std::size_t{tokens} * 2 * kVHeads, 0x5B117003U, 2.0F);
  const auto conv_w =
      MakeValues(std::size_t{kChannels} * kKernel, 0x5B117004U, 0.5F);
  const auto a = MakeValues(kVHeads, 0x5B117005U, 1.0F, -1.5F);
  const auto dt = MakeValues(kVHeads, 0x5B117006U, 1.0F);
  const auto norm_w = MakeValues(kDim, 0x5B117007U, 0.5F, 1.0F);
  const auto conv_state = MakeValues(conv_count, 0x5B117008U, 1.0F);
  auto state = MakeValues(state_count, 0x5B117009U, 0.1F);
  const bool half_state = format == q::GdnStateFormat::kFp16;
  // An FP16 state occupies half as many four-byte scratch elements.
  std::vector<float> initial_state = state;
  if (half_state) {
    std::vector<__half> half(state_count);
    for (std::size_t i = 0; i < state_count; ++i)
      half[i] = __float2half_rn(state[i]);
    for (std::size_t i = 0; i < state_count; ++i)
      state[i] = __half2float(half[i]);
    initial_state.assign(state_count / 2, 0.0F);
    std::memcpy(initial_state.data(), half.data(),
                state_count * sizeof(__half));
  }
  HipBuffer<float> d_qkv(qkv_count), d_z(out_count);
  HipBuffer<float> d_alpha_beta(alpha_beta.size()), d_conv_w(conv_w.size());
  HipBuffer<float> d_a(kVHeads), d_dt(kVHeads), d_norm_w(kDim);
  HipBuffer<float> d_scratch(std::size_t{tokens + kKernel} * kChannels);
  HipBuffer<float> d_qn(std::size_t{tokens} * kKHeads * kDim);
  HipBuffer<float> d_kn(std::size_t{tokens} * kKHeads * kDim);
  HipBuffer<float> d_raw(std::size_t{tokens} * kVHeads * kDim);
  HipBuffer<float> d_conv_state(conv_count), d_state(initial_state.size());
  // Each pass writes its rows from the start of its own output buffer.
  const std::size_t out_bytes =
      mode == SplitOutput::kQ8
          ? ((tokens + kQ8TileTokens - 1) / kQ8TileTokens) * (kZ / 32) *
                kQ8TileBytes
          : std::size_t{tokens} * kSplitHalfStride * sizeof(float);
  HipBuffer<std::uint8_t> d_out(out_bytes);
  Upload(&d_qkv, qkv);
  Upload(&d_z, z);
  Upload(&d_alpha_beta, alpha_beta);
  Upload(&d_conv_w, conv_w);
  Upload(&d_a, a);
  Upload(&d_dt, dt);
  Upload(&d_norm_w, norm_w);
  const auto pass = [&](std::uint32_t first, std::uint32_t count,
                        q::GdnCheckpoint checkpoint = {}) {
    CheckHip(hipMemset(d_out.get(), 0, out_bytes), "output reset");
    void* out = d_out.get();
    if (!q::GatedDeltaNet(
            d_qkv.get() + std::size_t{first} * kChannels, kChannels,
            d_z.get() + std::size_t{first} * kZ, kZ,
            d_alpha_beta.get() + std::size_t{first} * 2 * kVHeads,
            d_conv_w.get(), d_a.get(), d_dt.get(), d_norm_w.get(),
            d_conv_state.get(), d_scratch.get(), d_qn.get(), d_kn.get(),
            d_raw.get(), d_state.get(),
            mode == SplitOutput::kF32 ? static_cast<float*>(out) : nullptr,
            mode == SplitOutput::kQ8 ? out : nullptr, {}, {}, count, kKHeads,
            kVHeads, kDim, kKernel, true, false, kEps, nullptr,
            mode == SplitOutput::kHalf ? static_cast<__half*>(out) : nullptr,
            checkpoint, mode == SplitOutput::kHalf ? kSplitHalfStride : 0,
            nullptr, stable, nullptr, format))
      throw std::runtime_error("GDN split pass launch failed");
    std::vector<std::uint8_t> bytes(out_bytes);
    CheckHip(
        hipMemcpy(bytes.data(), d_out.get(), out_bytes, hipMemcpyDeviceToHost),
        "pass output");
    return bytes;
  };
  const auto segment = [&](unsigned first, unsigned count,
                           const std::vector<float>& from,
                           const std::vector<float>& history) {
    return StableReference(
        std::span(qkv).subspan(std::size_t{first} * kChannels,
                               std::size_t{count} * kChannels),
        std::span(z).subspan(std::size_t{first} * kZ, std::size_t{count} * kZ),
        std::span(alpha_beta)
            .subspan(std::size_t{first} * 2 * kVHeads,
                     std::size_t{count} * 2 * kVHeads),
        conv_w, a, dt, norm_w, from, history);
  };
  std::map<unsigned, StableResult> prefixes;
  for (unsigned at : {1U, 2U, 3U, 4U, 5U, tokens})
    if (at <= tokens)
      prefixes[at] = {};
  for (unsigned tail : tails)
    prefixes[tokens - tail] = {};
  std::vector<float> whole_out;
  unsigned first = 0;
  auto cpu_state = state, cpu_conv = conv_state;
  for (auto& [end, saved] : prefixes) {
    auto result = segment(first, end - first, cpu_state, cpu_conv);
    whole_out.insert(whole_out.end(), result.out.begin(), result.out.end());
    saved.state = cpu_state = std::move(result.state);
    saved.conv = cpu_conv = std::move(result.conv);
    first = end;
  }
  const auto check_state = [&](const std::vector<float>& stored,
                               const std::vector<float>& ref) {
    if (!half_state) {
      gufo::testing::recurrent::Error(ref, stored, 1e-3, "GDN FP32 state");
      return;
    }
    std::vector<__half> packed(state_count);
    std::memcpy(packed.data(), stored.data(), state_count * sizeof(__half));
    std::vector<float> unpacked(state_count);
    for (std::size_t i = 0; i < state_count; ++i)
      unpacked[i] = __half2float(packed[i]);
    gufo::testing::recurrent::Error(ref, unpacked, 1e-3, "GDN FP16 state");
  };
  const auto check_rows = [&](const auto& bytes,
                              std::span<const float> expected) {
    for (std::size_t t = 0; t < expected.size() / kZ; ++t) {
      const auto row = OutputRow(bytes, mode, t);
      for (std::size_t block = 0; block < kZ / 32; ++block) {
        const auto ref = expected.subspan(t * kZ + block * 32, 32);
        float peak = 0;
        for (float x : ref)
          peak = std::max(peak, std::abs(x));
        float step = 0;
        if (mode == SplitOutput::kQ8)
          std::memcpy(&step, row.data() + kZ + block * sizeof(float),
                      sizeof(float));
        for (std::size_t j = 0; j < 32; ++j) {
          const auto i = block * 32 + j;
          float x;
          if (mode == SplitOutput::kQ8)
            x = static_cast<std::int8_t>(row[i]) * step;
          else if (mode == SplitOutput::kHalf) {
            __half half;
            std::memcpy(&half, row.data() + 2 * i, sizeof(half));
            x = __half2float(half);
          } else
            std::memcpy(&x, row.data() + 4 * i, sizeof(x));
          const float allowed =
              peak * (.001F + (mode == SplitOutput::kQ8 ? .5F / 127.F : 0.F));
          if (!(std::abs(x - ref[j]) <= allowed))
            throw std::runtime_error("split GDN output differs from CPU");
        }
      }
    }
  };
  const auto reset = [&] {
    Upload(&d_conv_state, conv_state);
    Upload(&d_state, initial_state);
  };
  reset();
  check_rows(pass(0, tokens), whole_out);
  check_state(Download(&d_state, initial_state.size()), cpu_state);
  for (unsigned tail : tails) {
    const unsigned prefix = tokens - tail;
    reset();
    pass(0, prefix);
    const auto& saved = prefixes.at(prefix);
    check_state(Download(&d_state, initial_state.size()), saved.state);
    const auto output = pass(prefix, tail);
    if (half_state) {
      auto rounded = saved.state;
      for (auto& x : rounded)
        x = __half2float(__float2half_rn(x));
      const auto expected = segment(prefix, tail, rounded, saved.conv);
      check_rows(output, expected.out);
      check_state(Download(&d_state, initial_state.size()), expected.state);
    } else {
      check_rows(output,
                 std::span(whole_out).subspan(std::size_t{prefix} * kZ));
      check_state(Download(&d_state, initial_state.size()), cpu_state);
    }
    if (Download(&d_conv_state, conv_count) != cpu_conv)
      throw std::runtime_error("split GDN convolution history");
  }
  HipBuffer<float> cp_state(initial_state.size()), cp_history(conv_count);
  for (unsigned at : {1U, 2U, 3U, 4U, 5U, tokens}) {
    if (at > tokens)
      continue;
    reset();
    check_rows(pass(0, tokens, {cp_state.get(), cp_history.get(), at}),
               whole_out);
    check_state(Download(&d_state, initial_state.size()), cpu_state);
    check_state(Download(&cp_state, initial_state.size()),
                prefixes.at(at).state);
    if (Download(&cp_history, conv_count) != prefixes.at(at).conv)
      throw std::runtime_error("GDN checkpoint history");
  }
}

}  // namespace

// Compare stable routes to the scalar model. Check captured continuation state
// separately.
int RunStableCase(std::uint32_t kTokens, bool compare_routes = false) {
  const std::size_t kQkvCount = static_cast<std::size_t>(kTokens) * kChannels;
  const std::size_t kStateCount =
      static_cast<std::size_t>(kVHeads) * kDim * kDim;
  const std::size_t kConvState =
      static_cast<std::size_t>(kKernel - 1) * kChannels;
  const std::size_t kScratch =
      static_cast<std::size_t>(kTokens + kKernel) * kChannels;
  const std::size_t kQn =
      static_cast<std::size_t>(kTokens) * kKHeads * kDim * 3;
  const std::size_t kRaw = static_cast<std::size_t>(kTokens) * kVHeads * kDim;
  const std::size_t kOut = static_cast<std::size_t>(kTokens) * kZ;
  HipBuffer<float> d_qkv(kQkvCount);
  HipBuffer<float> d_z(kOut);
  HipBuffer<float> d_alpha_beta(static_cast<std::size_t>(kTokens) * 2 *
                                kVHeads);
  HipBuffer<float> d_conv_w(static_cast<std::size_t>(kChannels) * kKernel);
  HipBuffer<float> d_a(kVHeads);
  HipBuffer<float> d_dt(kVHeads);
  HipBuffer<float> d_norm_w(kDim);
  HipBuffer<float> d_scratch(kScratch);
  HipBuffer<float> d_qn(kQn);
  HipBuffer<float> d_kn(kQn);
  HipBuffer<float> d_raw(kRaw);
  HipBuffer<float> d_conv_state(kConvState);
  HipBuffer<float> d_state(kStateCount);
  HipBuffer<float> d_out(kOut);
  const auto qkv = MakeValues(kQkvCount, 0x5151ABCDU, 1.0F);
  Upload(&d_qkv, qkv);
  const auto z = MakeValues(kOut, 0x7E57F00DU, 2.0F);
  Upload(&d_z, z);
  const auto alpha_beta = MakeValues(
      static_cast<std::size_t>(kTokens) * 2 * kVHeads, 0xA1B2C3D4U, 2.0F);
  Upload(&d_alpha_beta, alpha_beta);
  const auto conv_w = MakeValues(static_cast<std::size_t>(kChannels) * kKernel,
                                 0x0DDBA11U, 0.5F);
  Upload(&d_conv_w, conv_w);
  const auto a = MakeValues(kVHeads, 0xC0FFEE22U, 1.0F, -1.5F);
  Upload(&d_a, a);
  const auto dt = MakeValues(kVHeads, 0xFEEDBEEFU, 1.0F);
  Upload(&d_dt, dt);
  const auto norm_w = MakeValues(kDim, 0x600DD00DU, 0.5F, 1.0F);
  Upload(&d_norm_w, norm_w);
  const auto conv_state = MakeValues(kConvState, 0x2468BDF1U, 1.0F);
  const auto state = MakeValues(kStateCount, 0x13572468U, 0.1F);

  // Tokens [first, first + count) of the batch, continuing the state.
  const auto call = [&](std::uint32_t first, std::uint32_t count,
                        q::RollbackRows conv_rows) {
    q::GatedDeltaNet(
        d_qkv.get() + static_cast<std::size_t>(first) * kChannels, kChannels,
        d_z.get() + static_cast<std::size_t>(first) * kZ, kZ,
        d_alpha_beta.get() + static_cast<std::size_t>(first) * 2 * kVHeads,
        d_conv_w.get(), d_a.get(), d_dt.get(), d_norm_w.get(),
        d_conv_state.get(), d_scratch.get(), d_qn.get(), d_kn.get(),
        d_raw.get(), d_state.get(),
        d_out.get() + static_cast<std::size_t>(first) * kZ, nullptr, {},
        conv_rows, count, kKHeads, kVHeads, kDim, kKernel, true, false, kEps,
        nullptr, nullptr, {}, 0, nullptr, true);
  };
  const auto run = [&](const std::vector<std::uint32_t>& chunks,
                       q::RollbackRows conv_rows) {
    Upload(&d_conv_state, conv_state);
    Upload(&d_state, state);
    std::uint32_t first = 0;
    for (const auto count : chunks) {
      call(first, count, conv_rows);
      first += count;
    }
    CheckHip(hipDeviceSynchronize(), "stable GDN synchronization");
    return StableResult{Download(&d_out, kOut), Download(&d_state, kStateCount),
                        Download(&d_conv_state, kConvState)};
  };
  const auto bytes_equal = [](const std::vector<float>& x,
                              const std::vector<float>& y) {
    return x.size() == y.size() &&
           std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
  };
  const StableResult fused = run({kTokens}, {});
  const auto ref = StableReference(qkv, z, alpha_beta, conv_w, a, dt, norm_w,
                                   state, conv_state);
  CheckStableReference(ref, fused);
  if (compare_routes) {
    std::vector<std::unique_ptr<HipBuffer<float>>> rows;
    TestRollbackRows conv_rows(kTokens - 1);
    for (auto& row : std::span(conv_rows.rows, conv_rows.count)) {
      rows.push_back(std::make_unique<HipBuffer<float>>(kConvState));
      row = rows.back()->get();
    }
    CheckStableReference(ref, run({kTokens}, conv_rows));
    return 0;
  }
  if (kTokens > 1) {
    const std::uint32_t head = kTokens / 3 + 1;
    CheckStableReference(ref, run({head, kTokens - head}, {}));
    CheckStableReference(ref, run({1, kTokens - 1}, {}));
    // A checkpoint captures the state and history a prefix call leaves.
    const std::uint32_t prefix = kTokens / 2;
    HipBuffer<float> cp_state(kStateCount);
    HipBuffer<float> cp_history(kConvState);
    Upload(&d_conv_state, conv_state);
    Upload(&d_state, state);
    q::GatedDeltaNet(
        d_qkv.get(), kChannels, d_z.get(), kZ, d_alpha_beta.get(),
        d_conv_w.get(), d_a.get(), d_dt.get(), d_norm_w.get(),
        d_conv_state.get(), d_scratch.get(), d_qn.get(), d_kn.get(),
        d_raw.get(), d_state.get(), d_out.get(), nullptr, {}, {}, kTokens,
        kKHeads, kVHeads, kDim, kKernel, true, false, kEps, nullptr, nullptr,
        {cp_state.get(), cp_history.get(), prefix}, 0, nullptr, true);
    CheckHip(hipDeviceSynchronize(), "stable GDN checkpoint");
    const auto captured_state = Download(&cp_state, kStateCount);
    const auto captured_history = Download(&cp_history, kConvState);
    const auto head_only = StableReference(
        std::span(qkv).first(std::size_t{prefix} * kChannels),
        std::span(z).first(std::size_t{prefix} * kZ),
        std::span(alpha_beta).first(std::size_t{prefix} * 2 * kVHeads), conv_w,
        a, dt, norm_w, state, conv_state);
    if (WorstOverRms(head_only.state, captured_state) > 1e-3 ||
        !bytes_equal(captured_history, head_only.conv))
      throw std::runtime_error("fused stable GDN checkpoint differs");
  }
  return 0;
}

/// EXL3 decode/verify (stable conv, no row split): a call of at most eight
/// tokens shifts history inside the convolution. Compare wider calls, split
/// calls and batched calls against the scalar gated delta rule.
int RunStableDecodeCase(std::uint32_t kTokens) {
  const std::size_t kQkvCount = static_cast<std::size_t>(kTokens) * kChannels;
  const std::size_t kStateCount =
      static_cast<std::size_t>(kVHeads) * kDim * kDim;
  const std::size_t kConvState =
      static_cast<std::size_t>(kKernel - 1) * kChannels;
  const std::size_t kScratch =
      static_cast<std::size_t>(kTokens + kKernel) * kChannels;
  const std::size_t kQn = static_cast<std::size_t>(kTokens) * kKHeads * kDim;
  const std::size_t kRaw = static_cast<std::size_t>(kTokens) * kVHeads * kDim;
  const std::size_t kOut = static_cast<std::size_t>(kTokens) * kZ;
  HipBuffer<float> d_qkv(kQkvCount);
  HipBuffer<float> d_z(kOut);
  HipBuffer<float> d_alpha_beta(static_cast<std::size_t>(kTokens) * 2 *
                                kVHeads);
  HipBuffer<float> d_conv_w(static_cast<std::size_t>(kChannels) * kKernel);
  HipBuffer<float> d_a(kVHeads);
  HipBuffer<float> d_dt(kVHeads);
  HipBuffer<float> d_norm_w(kDim);
  HipBuffer<float> d_scratch(kScratch);
  HipBuffer<float> d_qn(kQn);
  HipBuffer<float> d_kn(kQn);
  HipBuffer<float> d_raw(kRaw);
  HipBuffer<float> d_conv_state(kConvState);
  HipBuffer<float> d_state(kStateCount);
  HipBuffer<float> d_out(kOut);
  auto qkv = MakeValues(kQkvCount, 0x0DEC0DE5U, 1.0F);
  // Signed zeros, subnormals and an all-zero key head exercise the norm.
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    float* row = qkv.data() + static_cast<std::size_t>(t) * kChannels;
    row[t] = -0.0F;
    row[kKHeads * kDim + t] = 1e-40F;
    if (t % 3 == 1)
      std::fill(row + 2 * kDim, row + 3 * kDim, 0.0F);
  }
  Upload(&d_qkv, qkv);
  const auto z = MakeValues(kOut, 0x5EED5EEDU, 2.0F);
  Upload(&d_z, z);
  const auto alpha_beta = MakeValues(
      static_cast<std::size_t>(kTokens) * 2 * kVHeads, 0xB0B0CAFEU, 2.0F);
  Upload(&d_alpha_beta, alpha_beta);
  const auto conv_w = MakeValues(static_cast<std::size_t>(kChannels) * kKernel,
                                 0x00C0FFEEU, 0.5F);
  Upload(&d_conv_w, conv_w);
  const auto a = MakeValues(kVHeads, 0xA5A5A5A5U, 1.0F, -1.5F);
  Upload(&d_a, a);
  const auto dt = MakeValues(kVHeads, 0x5A5A5A5AU, 1.0F);
  Upload(&d_dt, dt);
  const auto norm_w = MakeValues(kDim, 0x12121212U, 0.5F, 1.0F);
  Upload(&d_norm_w, norm_w);
  const auto conv_state = MakeValues(kConvState, 0x34343434U, 1.0F);
  const auto state = MakeValues(kStateCount, 0x56565656U, 0.1F);
  const auto run = [&](const std::vector<std::uint32_t>& chunks, bool batch) {
    Upload(&d_conv_state, conv_state);
    Upload(&d_state, state);
    std::uint32_t first = 0;
    for (const auto count : chunks) {
      const auto t = static_cast<std::size_t>(first);
      float* qkv_at = d_qkv.get() + t * kChannels;
      float* z_at = d_z.get() + t * kZ;
      float* ab_at = d_alpha_beta.get() + t * 2 * kVHeads;
      float* out_at = d_out.get() + t * kZ;
      if (batch) {
        HipBuffer<q::GdnBatchItem> items(1);
        const q::GdnBatchItem item{qkv_at,
                                   z_at,
                                   ab_at,
                                   d_conv_state.get(),
                                   d_scratch.get(),
                                   d_qn.get(),
                                   d_kn.get(),
                                   d_raw.get(),
                                   d_state.get(),
                                   out_at,
                                   {},
                                   {},
                                   count};
        CheckHip(
            hipMemcpy(items.get(), &item, sizeof(item), hipMemcpyHostToDevice),
            "stable batch descriptor");
        if (!q::GatedDeltaNetBatch(items.get(), 1, count, 1U, kChannels, kZ,
                                   d_conv_w.get(), d_a.get(), d_dt.get(),
                                   d_norm_w.get(), kKHeads, kVHeads, kDim, kEps,
                                   nullptr, true))
          throw std::runtime_error("stable GDN batch launch failed");
        CheckHip(hipDeviceSynchronize(), "stable GDN batch");
      } else {
        q::GatedDeltaNet(
            qkv_at, kChannels, z_at, kZ, ab_at, d_conv_w.get(), d_a.get(),
            d_dt.get(), d_norm_w.get(), d_conv_state.get(), d_scratch.get(),
            d_qn.get(), d_kn.get(), d_raw.get(), d_state.get(), out_at, nullptr,
            {}, {}, count, kKHeads, kVHeads, kDim, kKernel, false, false, kEps,
            nullptr, nullptr, {}, 0, nullptr, true);
      }
      first += count;
    }
    CheckHip(hipDeviceSynchronize(), "stable decode GDN synchronization");
    return StableResult{Download(&d_out, kOut), Download(&d_state, kStateCount),
                        Download(&d_conv_state, kConvState)};
  };
  const auto bytes_equal = [](const std::vector<float>& x,
                              const std::vector<float>& y) {
    return x.size() == y.size() &&
           std::memcmp(x.data(), y.data(), x.size() * sizeof(float)) == 0;
  };
  const auto reference = [&](unsigned rows) {
    return StableReference(
        std::span(qkv).first(std::size_t{rows} * kChannels),
        std::span(z).first(std::size_t{rows} * kZ),
        std::span(alpha_beta).first(std::size_t{rows} * 2 * kVHeads), conv_w, a,
        dt, norm_w, state, conv_state);
  };
  const auto ref = reference(kTokens);
  CheckStableReference(ref, run({kTokens}, false));
  {
    // Verify: rollback rows and a checkpoint, written by the fused stages,
    // must leave the forward unchanged and match fresh prefix forwards.
    const std::size_t saved = kTokens - 1;
    std::vector<std::unique_ptr<HipBuffer<float>>> rows;
    TestRollbackRows states(saved), convs(saved);
    for (std::size_t i = 0; i < saved; ++i) {
      rows.push_back(std::make_unique<HipBuffer<float>>(kConvState));
      convs.rows[i] = rows.back()->get();
      rows.push_back(std::make_unique<HipBuffer<float>>(
          q::GdnRollbackRowFloats(i, kKHeads, kVHeads, kDim)));
      states.rows[i] = rows.back()->get();
    }
    HipBuffer<float> cp_state(kStateCount);
    HipBuffer<float> cp_history(kConvState);
    const std::uint32_t prefix = (kTokens + 1) / 2;
    Upload(&d_conv_state, conv_state);
    Upload(&d_state, state);
    q::GatedDeltaNet(
        d_qkv.get(), kChannels, d_z.get(), kZ, d_alpha_beta.get(),
        d_conv_w.get(), d_a.get(), d_dt.get(), d_norm_w.get(),
        d_conv_state.get(), d_scratch.get(), d_qn.get(), d_kn.get(),
        d_raw.get(), d_state.get(), d_out.get(), nullptr, states, convs,
        kTokens, kKHeads, kVHeads, kDim, kKernel, false, false, kEps, nullptr,
        nullptr, {cp_state.get(), cp_history.get(), prefix}, 0, nullptr, true);
    CheckHip(hipDeviceSynchronize(), "stable decode GDN verify");
    // Deferred verification keeps the starting state until commit.
    if (kTokens > 1) {
      if (!bytes_equal(Download(&d_state, kStateCount), state))
        throw std::runtime_error("stable decode verify wrote its state early");
      q::RestoreGdnState(d_state.get(), q::GdnStateFormat::kFp32, states,
                         kTokens, kTokens, kKHeads, kVHeads, kDim, nullptr);
    }
    CheckHip(hipDeviceSynchronize(), "stable decode GDN commit");
    const StableResult verified{Download(&d_out, kOut),
                                Download(&d_state, kStateCount),
                                Download(&d_conv_state, kConvState)};
    CheckStableReference(ref, verified);
    std::vector<std::vector<float>> history(saved);
    for (std::size_t i = 0; i < saved; ++i)
      history[i] = Download(rows[2 * i].get(), kConvState);
    const auto captured_state = Download(&cp_state, kStateCount);
    const auto captured_history = Download(&cp_history, kConvState);
    for (std::uint32_t keep = 1; keep < kTokens; ++keep)
      if (!bytes_equal(history[keep - 1], run({keep}, false).conv))
        throw std::runtime_error("stable decode conv rollback row differs");
    const StableResult head_only = reference(prefix);
    if (WorstOverRms(head_only.state, captured_state) > 1e-3 ||
        !bytes_equal(captured_history, head_only.conv))
      throw std::runtime_error("stable decode checkpoint differs");
  }
  for (std::uint32_t head = 1; head < kTokens; ++head) {
    CheckStableReference(ref, run({head, kTokens - head}, false));
    CheckStableReference(ref, run({head, kTokens - head}, true));
  }
  return 0;
}

/// Check the fused and separate launches against scalar projection,
/// convolution, recurrence and Q8 quantization. Repeated calls exercise
/// counter reuse. Deferred records must materialize the expected state.
void CheckFusedDecode(std::uint32_t n, q::GdnStateFormat format,
                      bool speculative, bool q8_1, bool project) {
  const bool half = format == q::GdnStateFormat::kFp16;
  const std::size_t kStateCount =
      static_cast<std::size_t>(kVHeads) * kDim * kDim;
  const std::size_t state_bytes = kStateCount * (half ? 2 : 4);
  const std::size_t kConvState =
      static_cast<std::size_t>(kKernel - 1) * kChannels;
  const std::size_t kOut = static_cast<std::size_t>(n) * kZ;
  const std::size_t kAb = static_cast<std::size_t>(n) * 2 * kVHeads;
  constexpr std::uint32_t kAbK = 2560;
  const auto qkv =
      MakeValues(std::size_t{n} * kChannels, 0x1234ABCDU + n, 1.0F);
  const auto z = MakeValues(kOut, 0x0BADF00DU, 2.0F);
  const auto alpha_beta = MakeValues(kAb, 0xBADC0FFEU, 2.0F);
  const auto conv_w =
      MakeValues(std::size_t{kChannels} * kKernel, 0xDEADBEEFU, 0.5F);
  const auto a = MakeValues(kVHeads, 0xC0FFEE11U, 1.0F, -1.5F);
  const auto dt = MakeValues(kVHeads, 0xFEEDFACEU, 1.0F);
  const auto norm_w = MakeValues(kDim, 0x600DCAFEU, 0.5F, 1.0F);
  const auto conv_state = MakeValues(kConvState, 0x13579BDFU, 1.0F);
  const auto state_f32 = MakeValues(kStateCount, 0x2468ACE0U, 0.1F);
  std::vector<std::uint8_t> state_init(state_bytes);
  if (half) {
    std::vector<__half> h(kStateCount);
    for (std::size_t i = 0; i < kStateCount; ++i)
      h[i] = __float2half_rn(state_f32[i]);
    std::memcpy(state_init.data(), h.data(), state_bytes);
  } else {
    std::memcpy(state_init.data(), state_f32.data(), state_bytes);
  }
  const auto ab_x = MakeValues(std::size_t{n} * kAbK, 0x31415926U, 1.0F);
  std::vector<__half> ab_w(std::size_t{2} * kVHeads * kAbK);
  {
    const auto values = MakeValues(ab_w.size(), 0x27182818U, 0.05F);
    for (std::size_t i = 0; i < ab_w.size(); ++i)
      ab_w[i] = __float2half_rn(values[i]);
  }
  HipBuffer<float> d_qkv(qkv.size()), d_z(kOut), d_conv_w(conv_w.size()),
      d_a(kVHeads), d_dt(kVHeads), d_norm_w(kDim), d_ab_x(ab_x.size());
  HipBuffer<__half> d_ab_w(ab_w.size());
  Upload(&d_qkv, qkv);
  Upload(&d_z, z);
  Upload(&d_conv_w, conv_w);
  Upload(&d_a, a);
  Upload(&d_dt, dt);
  Upload(&d_norm_w, norm_w);
  Upload(&d_ab_x, ab_x);
  CheckHip(hipMemcpy(d_ab_w.get(), ab_w.data(), d_ab_w.bytes(),
                     hipMemcpyHostToDevice),
           "alpha/beta weights");
  HipBuffer<std::uint8_t> fused_state(q::GdnFusedStateBytes());
  CheckHip(hipMemset(fused_state.get(), 0, fused_state.bytes()), "counters");
  const auto controls =
      project ? ProjectControls(ab_x, ab_w, kAbK, n) : alpha_beta;
  const auto ref = StableReference(qkv, z, controls, conv_w, a, dt, norm_w,
                                   DecodeState(state_init, half), conv_state);
  const auto run = [&](bool fused) {
    HipBuffer<float> d_conv_state(kConvState), d_ab(kAb),
        d_scratch(std::size_t{n + kKernel} * kChannels),
        d_qn(std::size_t{n} * kKHeads * kDim),
        d_kn(std::size_t{n} * kKHeads * kDim),
        d_raw(std::size_t{n} * kVHeads * kDim), d_out(kOut);
    HipBuffer<std::uint8_t> d_state(state_bytes);
    HipBuffer<std::uint8_t> d_q8(std::size_t{n} * kZ / 32 * 36 + 64);
    std::vector<std::unique_ptr<HipBuffer<float>>> state_rows, conv_rows;
    TestRollbackRows records{}, history{};
    if (speculative && n > 1) {
      for (std::uint32_t t = 0; t + 1 < n; ++t) {
        state_rows.push_back(std::make_unique<HipBuffer<float>>(
            q::GdnRollbackRowFloats(t, kKHeads, kVHeads, kDim)));
        conv_rows.push_back(std::make_unique<HipBuffer<float>>(kConvState));
        CheckHip(hipMemset(state_rows.back()->get(), 0xA5,
                           state_rows.back()->bytes()),
                 "record fill");
        CheckHip(
            hipMemset(conv_rows.back()->get(), 0x5A, conv_rows.back()->bytes()),
            "history fill");
        records.rows[t] = state_rows.back()->get();
        history.rows[t] = conv_rows.back()->get();
      }
    }

    bool route = false;
    for (int pass = 0; pass < 3; ++pass) {
      Upload(&d_conv_state, conv_state);
      CheckHip(hipMemcpy(d_state.get(), state_init.data(), state_bytes,
                         hipMemcpyHostToDevice),
               "state upload");
      CheckHip(hipMemset(d_q8.get(), 0x3C, d_q8.bytes()), "q8 fill");
      if (project)
        CheckHip(hipMemset(d_ab.get(), 0x7F, d_ab.bytes()), "ab fill");
      else
        Upload(&d_ab, alpha_beta);
      const q::GdnAlphaBeta projection =
          project ? q::GdnAlphaBeta{d_ab_w.get(), q::WeightType::kF16,
                                    d_ab_x.get(), kAbK, d_ab.get()}
                  : q::GdnAlphaBeta{};
      if (!q::GatedDeltaNet(
              d_qkv.get(), kChannels, d_z.get(), kZ, d_ab.get(), d_conv_w.get(),
              d_a.get(), d_dt.get(), d_norm_w.get(), d_conv_state.get(),
              d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
              d_state.get(), d_out.get(), nullptr, records, history, n, kKHeads,
              kVHeads, kDim, kKernel, false, false, kEps, nullptr, nullptr, {},
              0, q8_1 ? d_q8.get() : nullptr, false, nullptr, format,
              fused ? fused_state.get() : nullptr, projection, &route))
        throw std::runtime_error("fused decode GDN launch failed");
      // The comparison means nothing unless the fused launch ran.
      if (route != fused)
        throw std::runtime_error(fused ? "fused decode GDN route not taken"
                                       : "separate GDN route took the fused "
                                         "launch");
      CheckHip(hipDeviceSynchronize(), "fused decode GDN");
    }
    const auto rows_out = Download(&d_out, kOut);
    CheckValues(ref.out, rows_out, "decode rows");
    CheckValues(controls, Download(&d_ab, kAb), "projected controls");
    const auto bytes = DownloadBytes(d_q8.get(), d_q8.bytes());
    // The Q8 payload quantizes the rows just checked against the CPU.
    CheckQ8Rows(
        q8_1 ? std::span<const float>(rows_out) : std::span<const float>{},
        bytes);
    if (Download(&d_conv_state, kConvState) != ref.conv)
      throw std::runtime_error("decode history");
    if (!state_rows.empty()) {
      if (DownloadBytes(d_state.get(), state_bytes) != state_init)
        throw std::runtime_error("decode overwrote deferred state");
      for (unsigned t = 0; t + 1 < n; ++t) {
        std::vector<float> h = conv_state;
        for (unsigned row = 0; row <= t; ++row) {
          std::move(h.begin() + kChannels, h.end(), h.begin());
          std::copy_n(qkv.data() + row * kChannels, kChannels,
                      h.end() - kChannels);
        }
        if (Download(conv_rows[t].get(), kConvState) != h)
          throw std::runtime_error("decode rollback history");
      }
      q::RestoreGdnState(d_state.get(), format, records, n, n, kKHeads, kVHeads,
                         kDim, nullptr);
    }
    CheckValues(ref.state,
                DecodeState(DownloadBytes(d_state.get(), state_bytes), half),
                "decode committed state");
  };
  run(false);
  run(true);
  std::vector<std::uint8_t> counters(fused_state.bytes());
  CheckHip(hipMemcpy(counters.data(), fused_state.get(), counters.size(),
                     hipMemcpyDeviceToHost),
           "counters");
  for (const auto byte : counters)
    if (byte != 0)
      throw std::runtime_error("fused decode GDN left its counters set");
}

// Chained recurrent state (GdnChainWords).

std::size_t ChainRowFloats() {
  return q::GdnRollbackRecordFloats(kKHeads, kVHeads, kDim);
}

std::uint32_t ChainSlotMask(std::uint32_t first, std::uint32_t count) {
  std::uint32_t mask = 0;
  for (std::uint32_t t = 0; t < count; ++t)
    mask |= 1U << ((first + t) % q::kGdnChainSlots);
  return mask;
}

std::vector<std::uint8_t> InitialState(q::GdnStateFormat format,
                                       std::uint32_t seed) {
  const std::size_t count = static_cast<std::size_t>(kVHeads) * kDim * kDim;
  const auto values = MakeValues(count, seed, 0.1F);
  if (format == q::GdnStateFormat::kFp32) {
    std::vector<std::uint8_t> bytes(count * 4);
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
  }
  std::vector<__half> half(count);
  for (std::size_t i = 0; i < count; ++i)
    half[i] = __float2half_rn(values[i]);
  std::vector<std::uint8_t> bytes(count * 2);
  std::memcpy(bytes.data(), half.data(), bytes.size());
  return bytes;
}

/// ApplyGdnChains over five layers, chains of 0..16 rows from slots 0, 13
/// and 20 (wrapping). Replay the recorded math on the CPU and narrow to
/// FP16 at each selected commit boundary.
void CheckApplyGdnChains(q::GdnStateFormat format) {
  constexpr int kLayers = 5;
  const bool half = format == q::GdnStateFormat::kFp16;
  const std::size_t count = static_cast<std::size_t>(kVHeads) * kDim * kDim;
  const std::size_t state_bytes = count * (half ? 2 : 4);
  const std::size_t row_floats = ChainRowFloats();
  std::vector<std::unique_ptr<HipBuffer<std::uint8_t>>> chained;
  std::vector<std::vector<float>> cpu_rings;
  std::vector<std::unique_ptr<HipBuffer<float>>> rings;
  std::vector<std::vector<std::uint8_t>> initial;
  for (int l = 0; l < kLayers; ++l) {
    chained.push_back(std::make_unique<HipBuffer<std::uint8_t>>(state_bytes));
    rings.push_back(
        std::make_unique<HipBuffer<float>>(q::kGdnChainSlots * row_floats));
    initial.push_back(InitialState(format, 0x51A7E000U + l));
    // Keys are normalized and decays/betas lie in (0, 1) in the model; any
    // finite values exercise the arithmetic.
    auto ring =
        MakeValues(q::kGdnChainSlots * row_floats, 0x2B1D0000U + l, 0.5F);
    for (std::uint32_t s = 0; s < q::kGdnChainSlots; ++s)
      for (std::uint32_t h = 0; h < 2 * kVHeads; ++h) {
        float& g = ring[s * row_floats + kKHeads * kDim + h];
        g = 0.75F + 0.24F * g;
      }
    Upload(rings.back().get(), ring);
    cpu_rings.push_back(std::move(ring));
  }
  std::uint32_t seed = 0x0C4A1E5U;
  for (const std::uint32_t start : {0U, 13U, 20U}) {
    for (std::uint32_t rows = 0; rows <= q::kGdnChainRows; ++rows) {
      std::uint32_t round = NextRandom(&seed);
      if (rows)
        round |= 1U << ((start + rows - 1) % q::kGdnChainSlots);
      DeviceTable<q::GdnChainLayer> layers(kLayers);
      for (int l = 0; l < kLayers; ++l) {
        CheckHip(hipMemcpy(chained[l]->get(), initial[l].data(), state_bytes,
                           hipMemcpyHostToDevice),
                 "chain state upload");
        layers[l].state = chained[l]->get();
        layers[l].ring = rings[l]->get();
      }

      if (!q::ApplyGdnChains(layers.Upload(), format, start, rows, round,
                             kKHeads, kVHeads, kDim, nullptr))
        throw std::runtime_error("ApplyGdnChains refused five layers");
      CheckHip(hipGetLastError(), "ApplyGdnChains");
      for (int l = 0; l < kLayers; ++l) {
        auto state = DecodeState(initial[l], half);
        for (unsigned t = 0; t < rows; ++t) {
          const auto slot = (start + t) % q::kGdnChainSlots;
          ReplayRecord(state, cpu_rings[l].data() + slot * row_floats,
                       half && ((round >> slot) & 1));
        }
        CheckValues(
            state,
            DecodeState(DownloadBytes(chained[l]->get(), state_bytes), half),
            "materialized ring");
      }
    }
  }
}

enum class ChainRoute { kFused, kSeparate, kStable };

/// A sequence of decode passes (AR rows and verifications with rejected
/// suffixes) run once unchained (records, RestoreGdnState commit, history
/// copy) and once chained as Executor::Forward and Rollback chain them:
/// flushes before the chain would pass kGdnChainRows, rollbacks shortening
/// the chain, the FP16 rounding mask, CopyGdnHistories for the kept
/// history. Every pass's rows, Q8_1 rows and history must be equal, the
/// chained state materialized after every pass (chains of 0..16 rows) must
/// equal the unchained state, and a pass must write only its own ring slots.
/// With `project`, the fused route also projects alpha/beta in the launch
/// (F16, K 2560: the production GGUF decode instantiations).
void CheckChainedPasses(q::GdnStateFormat format, ChainRoute route,
                        bool project = false) {
  const bool half = format == q::GdnStateFormat::kFp16;
  const bool stable = route == ChainRoute::kStable;
  const bool fused = route == ChainRoute::kFused;
  struct Pass {
    std::uint32_t n, keep;
  };
  std::vector<Pass> passes(5, Pass{1, 1});
  for (const Pass p :
       {Pass{3, 2}, Pass{8, 8}, Pass{1, 1}, Pass{1, 1}, Pass{1, 1}, Pass{5, 1},
        Pass{2, 2}, Pass{8, 3}, Pass{6, 6}, Pass{8, 8}, Pass{2, 1}})
    passes.push_back(p);
  passes.insert(passes.end(), 20, Pass{1, 1});
  for (const Pass p : {Pass{7, 7}, Pass{4, 4}, Pass{8, 5}, Pass{8, 8}})
    passes.push_back(p);
  const std::size_t count = static_cast<std::size_t>(kVHeads) * kDim * kDim;
  const std::size_t state_bytes = count * (half ? 2 : 4);
  const std::size_t conv_floats =
      static_cast<std::size_t>(kKernel - 1) * kChannels;
  const std::size_t row_floats = ChainRowFloats();
  const auto conv_w =
      MakeValues(std::size_t{kChannels} * kKernel, 0xDEADBEEFU, 0.5F);
  const auto a = MakeValues(kVHeads, 0xC0FFEE11U, 1.0F, -1.5F);
  const auto dt = MakeValues(kVHeads, 0xFEEDFACEU, 1.0F);
  const auto norm_w = MakeValues(kDim, 0x600DCAFEU, 0.5F, 1.0F);
  const auto conv_init = MakeValues(conv_floats, 0x13579BDFU, 1.0F);
  const auto state_init = InitialState(format, 0x2468ACE0U);
  HipBuffer<float> d_conv_w(conv_w.size()), d_a(kVHeads), d_dt(kVHeads),
      d_norm_w(kDim), d_qkv(8 * std::size_t{kChannels}), d_z(8 * kZ),
      d_ab(8 * 2 * kVHeads), d_scratch((8 + kKernel) * std::size_t{kChannels}),
      d_qn(8 * kKHeads * kDim), d_kn(8 * kKHeads * kDim),
      d_raw(8 * kVHeads * kDim), d_out(8 * kZ);
  HipBuffer<std::uint8_t> d_q8(8 * kZ / 32 * 36 + 64);
  HipBuffer<std::uint8_t> fused_state(q::GdnFusedStateBytes());
  CheckHip(hipMemset(fused_state.get(), 0, fused_state.bytes()), "counters");
  Upload(&d_conv_w, conv_w);
  Upload(&d_a, a);
  Upload(&d_dt, dt);
  Upload(&d_norm_w, norm_w);
  constexpr std::uint32_t kAbK = 2560;
  HipBuffer<float> d_ab_x(8 * std::size_t{kAbK});
  HipBuffer<__half> d_ab_w(std::size_t{2} * kVHeads * kAbK);
  std::vector<__half> ab_w(d_ab_w.bytes() / 2);
  {
    const auto values = MakeValues(d_ab_w.bytes() / 2, 0x27182818U, 0.05F);
    for (std::size_t i = 0; i < values.size(); ++i)
      ab_w[i] = __float2half_rn(values[i]);
    CheckHip(hipMemcpy(d_ab_w.get(), ab_w.data(), d_ab_w.bytes(),
                       hipMemcpyHostToDevice),
             "alpha/beta weights");
  }
  const q::GdnAlphaBeta projection =
      project ? q::GdnAlphaBeta{d_ab_w.get(), q::WeightType::kF16, d_ab_x.get(),
                                kAbK, d_ab.get()}
              : q::GdnAlphaBeta{};
  struct Side {
    explicit Side(std::size_t state_bytes, std::size_t conv_floats)
        : state(state_bytes), conv(conv_floats) {}
    HipBuffer<std::uint8_t> state;
    HipBuffer<float> conv;
    std::vector<std::unique_ptr<HipBuffer<float>>> owned;
    TestRollbackRows records{}, history{};
  };
  Side plain(state_bytes, conv_floats), chained(state_bytes, conv_floats),
      stored(state_bytes, conv_floats);
  for (Side* side : {&plain, &chained, &stored}) {
    CheckHip(hipMemcpy(side->state.get(), state_init.data(), state_bytes,
                       hipMemcpyHostToDevice),
             "state upload");
    Upload(&side->conv, conv_init);
    for (std::uint32_t t = 0; t < 7; ++t) {
      side->owned.push_back(std::make_unique<HipBuffer<float>>(conv_floats));
      side->history.rows[t] = side->owned.back()->get();
      if (side != &chained) {
        side->owned.push_back(std::make_unique<HipBuffer<float>>(
            q::GdnRollbackRowFloats(t, kKHeads, kVHeads, kDim)));
        side->records.rows[t] = side->owned.back()->get();
      }
    }
  }
  HipBuffer<float> d_ring(q::kGdnChainSlots * row_floats);
  CheckHip(hipMemset(d_ring.get(), 0xA5, d_ring.bytes()), "ring fill");
  HipBuffer<q::GdnChainWords> d_words(1);
  HipBuffer<std::uint8_t> materialized(state_bytes);
  // A wide verification's segments (GdnChain::store, store_to).
  HipBuffer<std::uint8_t> stored_to(state_bytes), full_end(state_bytes);
  std::uint32_t start = 0, rows = 0, round = 0, flushes = 0, verify_flushes = 0;
  std::uint32_t longest = 0;
  const auto label = [&](std::size_t p) {
    return std::string(fused    ? " fused"
                       : stable ? " stable"
                                : " separate") +
           (project ? " projected" : "") + (half ? " fp16" : " fp32") +
           " pass " + std::to_string(p);
  };
  auto committed = DecodeState(state_init, half), committed_history = conv_init;
  for (std::size_t p = 0; p < passes.size(); ++p) {
    const std::uint32_t n = passes[p].n, keep = passes[p].keep;
    const bool speculative = n > 1;
    const auto qkv = MakeValues(8 * std::size_t{kChannels},
                                0x1234ABCDU + static_cast<unsigned>(p), 1.F);
    const auto z =
        MakeValues(8 * kZ, 0x0BADF00DU + static_cast<unsigned>(p), 2.F);
    Upload(&d_qkv, qkv);
    Upload(&d_z, z);
    const auto ab = MakeValues(
        8 * 2 * kVHeads, 0xBADC0FFEU + static_cast<std::uint32_t>(p), 2.0F);
    const auto x = MakeValues(8 * std::size_t{kAbK},
                              0x31415926U + static_cast<unsigned>(p), 1.F);
    Upload(&d_ab_x, x);
    const auto controls = project ? ProjectControls(x, ab_w, kAbK, n) : ab;
    const auto scalar = [&](unsigned t) {
      return StableReference(std::span(qkv).first(t * kChannels),
                             std::span(z).first(t * kZ),
                             std::span(controls).first(t * 2 * kVHeads), conv_w,
                             a, dt, norm_w, committed, committed_history);
    };
    const auto full = scalar(n);
    const auto run = [&](Side& side, q::GdnChain chain) {
      CheckHip(hipMemset(d_q8.get(), 0x3C, d_q8.bytes()), "q8 fill");
      if (project)
        CheckHip(hipMemset(d_ab.get(), 0x7F, d_ab.bytes()), "ab fill");
      else
        Upload(&d_ab, ab);
      bool took_fused = false;
      if (!q::GatedDeltaNet(
              d_qkv.get(), kChannels, d_z.get(), kZ, d_ab.get(), d_conv_w.get(),
              d_a.get(), d_dt.get(), d_norm_w.get(), side.conv.get(),
              d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
              side.state.get(), d_out.get(), nullptr,
              speculative && chain.ring == nullptr
                  ? static_cast<q::RollbackRows>(side.records)
                  : q::RollbackRows{},
              speculative ? static_cast<q::RollbackRows>(side.history)
                          : q::RollbackRows{},
              n, kKHeads, kVHeads, kDim, kKernel, false, false, kEps, nullptr,
              nullptr, {}, 0, d_q8.get(), stable, nullptr, format,
              fused ? fused_state.get() : nullptr, projection, &took_fused,
              chain))
        throw std::runtime_error("GDN launch failed:" + label(p));
      if (took_fused != fused)
        throw std::runtime_error("GDN route not as expected:" + label(p));
      CheckHip(hipDeviceSynchronize(), "chained GDN pass");
      // d_out is sized for the largest pass and only n rows are written.
      const auto output = DecodeState(
          DownloadBytes(d_out.get(), std::size_t{n} * kZ * 4), false);
      CheckValues(full.out, output, "chained rows");
      // Quantizer contract against the rows it quantized. The CPU bound of
      // those rows is relative to the output RMS; a block far below the RMS
      // (block 54: peak 0.0978) cannot hold the 1e-3 per-block scale bound
      // against the CPU values.
      CheckQ8Rows(output, DownloadBytes(d_q8.get(), d_q8.bytes()));
      if (project)
        CheckValues(
            std::span(controls).first(n * 2 * kVHeads),
            DecodeState(DownloadBytes(d_ab.get(), n * 2 * kVHeads * 4), false),
            "chain projected controls");
    };
    // Unchained: records, then the commit of the kept prefix.
    const auto start_state = DownloadBytes(plain.state.get(), state_bytes);
    const auto start_conv = DownloadBytes(plain.conv.get(), conv_floats * 4);
    run(plain, {});
    if (speculative) {
      // A wide verification segment (GdnChain::store) writes the same rows
      // and records and also stores the end state of all n rows: in place,
      // or to store_to with its own state left at the start. That end is
      // the commit of every record (RestoreGdnState, keep == n).
      CheckHip(hipMemcpy(full_end.get(), start_state.data(), state_bytes,
                         hipMemcpyHostToDevice),
               "full end start");
      q::RestoreGdnState(full_end.get(), format, plain.records, n, n, kKHeads,
                         kVHeads, kDim, nullptr);
      CheckHip(hipDeviceSynchronize(), "full end");
      CheckValues(full.state,
                  DecodeState(DownloadBytes(full_end.get(), state_bytes), half),
                  "full verification end");
      for (const bool elsewhere : {false, true}) {
        CheckHip(hipMemcpy(stored.state.get(), start_state.data(), state_bytes,
                           hipMemcpyHostToDevice),
                 "stored state upload");
        CheckHip(hipMemcpy(stored.conv.get(), start_conv.data(),
                           conv_floats * 4, hipMemcpyHostToDevice),
                 "stored history upload");
        CheckHip(hipMemset(stored_to.get(), 0x5A, state_bytes),
                 "store_to fill");
        q::GdnChain store;
        store.store = true;
        store.store_to = elsewhere ? stored_to.get() : nullptr;
        run(stored, store);
        const std::string what =
            std::string(elsewhere ? " store_to" : " in place") + label(p);
        // Materialize each route's log from an independent seed. This also
        // checks stored records assembled across launches.
        CheckHip(hipMemcpy(full_end.get(), start_state.data(), state_bytes,
                           hipMemcpyHostToDevice),
                 "restore seed");
        q::RestoreGdnState(full_end.get(), format, stored.records, n, n,
                           kKHeads, kVHeads, kDim, nullptr);
        CheckValues(
            full.state,
            DecodeState(DownloadBytes(full_end.get(), state_bytes), half),
            "stored records");
        if (DownloadBytes(stored.conv.get(), conv_floats * 4) !=
            DownloadBytes(plain.conv.get(), conv_floats * 4))
          throw std::runtime_error("stored GDN history differs:" + what);
        const auto own = DownloadBytes(stored.state.get(), state_bytes);
        if (elsewhere && own != start_state)
          throw std::runtime_error("store-to overwrote seed:" + what);
        CheckValues(
            full.state,
            DecodeState(
                elsewhere ? DownloadBytes(stored_to.get(), state_bytes) : own,
                half),
            "stored full state");
      }
    }
    if (speculative)
      q::RestoreGdnState(plain.state.get(), format, plain.records, keep, n,
                         kKHeads, kVHeads, kDim, nullptr);
    if (keep < n)
      CheckHip(hipMemcpy(plain.conv.get(), plain.history.rows[keep - 1],
                         conv_floats * 4, hipMemcpyDeviceToDevice),
               "history rollback");
    // Chained, as Executor::Forward words it.
    const bool flush = rows + n > q::kGdnChainRows;
    longest = std::max(longest, rows);
    const q::GdnChainWords words{start, rows, flush ? 1U : 0U, round};
    CheckHip(
        hipMemcpy(d_words.get(), &words, sizeof(words), hipMemcpyHostToDevice),
        "chain words");
    const auto ring_before = DownloadBytes(d_ring.get(), d_ring.bytes());
    run(chained, {d_words.get(), d_ring.get()});
    const auto ring_after = DownloadBytes(d_ring.get(), d_ring.bytes());
    const std::uint32_t slot0 = (start + rows) % q::kGdnChainSlots;
    const std::uint32_t own = ChainSlotMask(slot0, n);
    for (std::uint32_t s = 0; s < q::kGdnChainSlots; ++s) {
      if (((own >> s) & 1U) != 0)
        continue;
      const std::size_t at = s * row_floats * 4;
      if (!std::equal(ring_before.begin() + at,
                      ring_before.begin() + at + row_floats * 4,
                      ring_after.begin() + at))
        throw std::runtime_error("a chained pass wrote ring slot " +
                                 std::to_string(s) + ":" + label(p));
    }
    if (flush) {
      start = slot0;
      rows = 0;
      ++flushes;
      verify_flushes += speculative;
    }
    rows += n;
    round = (round & ~own) | 1U << ((slot0 + n - 1) % q::kGdnChainSlots);
    if (keep < n) {
      // Rollback: the chain drops the rejected rows; the kept history is
      // copied back in one launch.
      rows -= n - keep;
      round |= 1U << ((slot0 + keep - 1) % q::kGdnChainSlots);
      DeviceTable<q::GdnRestoreLayer> history(1);
      history[0].conv = chained.conv.get();
      history[0].conv_src = chained.history.rows[keep - 1];

      q::CopyGdnHistories(history.Upload(),
                          static_cast<std::uint32_t>(conv_floats), nullptr);
    }
    CheckHip(hipDeviceSynchronize(), "rollback");
    if (DownloadBytes(chained.conv.get(), conv_floats * 4) !=
        DownloadBytes(plain.conv.get(), conv_floats * 4))
      throw std::runtime_error("chained GDN history differs:" + label(p));
    // The state every other reader sees after ApplyGdnChains.
    CheckHip(hipMemcpy(materialized.get(), chained.state.get(), state_bytes,
                       hipMemcpyDeviceToDevice),
             "materialize copy");
    DeviceTable<q::GdnChainLayer> layers(1);
    layers[0].state = materialized.get();
    layers[0].ring = d_ring.get();

    if (!q::ApplyGdnChains(layers.Upload(), format, start, rows, round, kKHeads,
                           kVHeads, kDim, nullptr))
      throw std::runtime_error("ApplyGdnChains refused one layer");
    CheckHip(hipDeviceSynchronize(), "materialize");
    auto accepted = keep == n ? full : scalar(keep);
    CheckValues(
        accepted.state,
        DecodeState(DownloadBytes(materialized.get(), state_bytes), half),
        "materialized chained state");
    CheckValues(
        accepted.state,
        DecodeState(DownloadBytes(plain.state.get(), state_bytes), half),
        "unchained state");
    committed = std::move(accepted.state);
    if (half)
      for (float& value : committed)
        value = __half2float(__float2half_rn(value));
    committed_history = std::move(accepted.conv);
  }
  if (flushes < 2 || verify_flushes == 0 || longest != q::kGdnChainRows)
    throw std::runtime_error("chained GDN sequence missed a flush case:" +
                             label(passes.size()));
  for (const auto byte : DownloadBytes(fused_state.get(), fused_state.bytes()))
    if (byte != 0)
      throw std::runtime_error("chained GDN left the fused counters set");
  // A chain on a route that cannot take it is refused before any launch
  // (the projection, history prefix and convolution included): state,
  // history and alpha/beta rows must keep their bytes.
  CheckHip(hipMemset(d_ab.get(), 0x7F, d_ab.bytes()), "ab fill");
  const auto state_before = DownloadBytes(chained.state.get(), state_bytes);
  const auto conv_before = DownloadBytes(chained.conv.get(), conv_floats * 4);
  const auto ab_before = DownloadBytes(d_ab.get(), d_ab.bytes());
  HipBuffer<std::uint8_t> checkpoint_state(state_bytes);
  HipBuffer<float> checkpoint_history(conv_floats);
  const q::GdnAlphaBeta refused_projection{d_ab_w.get(), q::WeightType::kF16,
                                           d_ab_x.get(), kAbK, d_ab.get()};
  struct Refused {
    const char* what;
    std::uint32_t n;
    bool records, row_split, convolved, checkpoint;
  };
  for (const Refused r :
       {Refused{"state records", 2, true, false, false, false},
        Refused{"row split", 2, false, true, false, false},
        Refused{"convolved rows", 2, false, false, true, false},
        Refused{"checkpoint", 2, false, false, false, true}}) {
    const q::GdnCheckpoint checkpoint =
        r.checkpoint ? q::GdnCheckpoint{checkpoint_state.get(),
                                        checkpoint_history.get(), 1}
                     : q::GdnCheckpoint{};
    if (q::GatedDeltaNet(
            d_qkv.get(), kChannels, d_z.get(), kZ, d_ab.get(), d_conv_w.get(),
            d_a.get(), d_dt.get(), d_norm_w.get(), chained.conv.get(),
            d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(),
            chained.state.get(), d_out.get(), nullptr,
            r.records ? static_cast<q::RollbackRows>(chained.history)
                      : q::RollbackRows{},
            {}, r.n, kKHeads, kVHeads, kDim, kKernel, r.row_split, r.convolved,
            kEps, nullptr, nullptr, checkpoint, 0, nullptr, stable, nullptr,
            format, fused ? fused_state.get() : nullptr, refused_projection,
            nullptr, {d_words.get(), d_ring.get()}))
      throw std::runtime_error(std::string("a chain with ") + r.what +
                               " was accepted:" + label(passes.size()));
    CheckHip(hipDeviceSynchronize(), "refused chain");
    if (DownloadBytes(chained.state.get(), state_bytes) != state_before ||
        DownloadBytes(chained.conv.get(), conv_floats * 4) != conv_before ||
        DownloadBytes(d_ab.get(), d_ab.bytes()) != ab_before)
      throw std::runtime_error(std::string("a refused chain (") + r.what +
                               ") launched work:" + label(passes.size()));
  }
}

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--stable-route-quality") {
      for (std::uint32_t n : {1u, 2u, 3u, 5u, 8u}) {
        std::cout << "stable route quality n=" << n << '\n';
        if (RunStableCase(n, true) != 0)
          return 1;
      }
      return 0;
    }
    if (argc != 1) {
      std::cerr << "unknown GDN test arguments\n";
      return 1;
    }
    // Short batches cover every rollback prefix and the no-snapshot case.
    // Longer batches exercise full and ragged recurrence windows.
    for (std::uint32_t n : {1u, 8u, 37u, 99u}) {
      std::cout << "n=" << n << '\n';
      if (RunCase(n) != 0) {
        return 1;
      }
    }
    if (RunCase(1, true) != 0 || RunCase(8, true) != 0)
      return 1;
    for (const auto mode :
         {SplitOutput::kF32, SplitOutput::kHalf, SplitOutput::kQ8})
      CheckSplitPasses(99, mode, {1U, 7U, 8U, 9U, 40U});
    // Several hundred windows; prefixes end at every position of a window.
    CheckSplitPasses(1031, SplitOutput::kHalf, {1U, 2U, 3U, 4U, 5U, 515U});
    CheckSplitPasses(1031, SplitOutput::kQ8, {1U, 3U, 515U}, false,
                     q::GdnStateFormat::kFp16);
    // EXL3: the in-kernel convolution for F32 rows.
    CheckSplitPasses(1031, SplitOutput::kF32, {1U, 2U, 3U, 4U, 5U, 9U, 515U},
                     true);
    CheckSplitPasses(99, SplitOutput::kF32, {1U, 8U, 40U}, true,
                     q::GdnStateFormat::kFp16);
    for (std::uint32_t n : {1u, 2u, 3u, 5u, 8u, 37u, 99u}) {
      std::cout << "stable n=" << n << '\n';
      if (RunStableCase(n) != 0)
        return 1;
    }
    for (std::uint32_t n : {1u, 3u, 8u, 9u, 12u, 16u, 17u}) {
      std::cout << "stable decode n=" << n << '\n';
      if (RunStableDecodeCase(n) != 0)
        return 1;
    }
    for (std::uint32_t n = 1; n <= 8; ++n) {
      std::cout << "fused decode n=" << n << '\n';
      for (const auto format :
           {q::GdnStateFormat::kFp32, q::GdnStateFormat::kFp16})
        for (const bool speculative : {false, true})
          for (const bool q8_1 : {false, true})
            for (const bool project : {false, true})
              CheckFusedDecode(n, format, speculative, q8_1, project);
    }
    for (const auto format :
         {q::GdnStateFormat::kFp32, q::GdnStateFormat::kFp16}) {
      std::cout << "chained GDN state "
                << (format == q::GdnStateFormat::kFp16 ? "fp16" : "fp32")
                << '\n';
      CheckApplyGdnChains(format);
      for (const auto route :
           {ChainRoute::kFused, ChainRoute::kSeparate, ChainRoute::kStable})
        CheckChainedPasses(format, route);
      CheckChainedPasses(format, ChainRoute::kFused, true);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
