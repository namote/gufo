// Time the shared fused HC decode kernel and its unfused production operations.
// Validate every intermediate against the HC definition before graph replay.
// qwen4exp_hc_mix_fused_bench [mixers] [copies] [replays] [hidden] [rank]
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "tests/models/qwen4exp/q8_projection_reference.hpp"
#include "tests/support/moe_reference.hpp"

namespace {

namespace q = gufo::models::qwen4exp::rocm;
namespace cpu = gufo::tests::q8_projection;

// Flash-Next's mixer unless the command line names another shape.
std::uint32_t kHidden = 2560;
constexpr std::uint32_t kStreams = 4;
std::uint32_t kRank = 320;
std::uint32_t kDim = kHidden * kStreams;
constexpr std::uint32_t kMaxTokens = 8;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

void* Device(std::size_t bytes) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, bytes), "hipMalloc");
  CheckHip(hipMemset(p, 0, bytes), "hipMemset");
  return p;
}

void* Q8Weights(std::size_t blocks, std::uint32_t seed) {
  std::vector<std::uint8_t> host(blocks * 34);
  for (std::size_t b = 0; b < blocks; ++b) {
    const __half d =
        __float2half_rn(static_cast<float>(1 + Next(&seed) % 13) / 2048.0F);
    std::memcpy(host.data() + b * 34, &d, sizeof(d));
    for (std::size_t j = 0; j < 32; ++j)
      host[b * 34 + 2 + j] =
          static_cast<std::uint8_t>(static_cast<int>(Next(&seed) % 255) - 127);
  }
  void* p = Device(host.size());
  CheckHip(hipMemcpy(p, host.data(), host.size(), hipMemcpyHostToDevice),
           "weights");
  return p;
}

std::vector<float> Host(std::size_t count, std::uint32_t seed, float scale,
                        float offset = 0.0F) {
  std::vector<float> host(count);
  for (float& v : host)
    v = offset +
        scale *
            static_cast<float>(static_cast<int>(Next(&seed) & 0xFFFF) - 32768) /
            32768.0F;
  return host;
}

float* Upload(const std::vector<float>& host) {
  auto* p = static_cast<float*>(Device(host.size() * sizeof(float)));
  CheckHip(hipMemcpy(p, host.data(), host.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "values");
  return p;
}

template<class T>
std::vector<T> Read(const void* p, size_t n) {
  std::vector<T> host(n);
  CheckHip(hipMemcpy(host.data(), p, n * sizeof(T), hipMemcpyDeviceToHost),
           "read");
  return host;
}

double MedianMicros(hipGraphExec_t exec, hipStream_t stream, int replays,
                    int mixers) {
  hipEvent_t start, stop;
  CheckHip(hipEventCreate(&start), "event");
  CheckHip(hipEventCreate(&stop), "event");
  for (int i = 0; i < 3; ++i)
    CheckHip(hipGraphLaunch(exec, stream), "warm replay");
  std::vector<double> times;
  for (int i = 0; i < replays; ++i) {
    CheckHip(hipEventRecord(start, stream), "record");
    CheckHip(hipGraphLaunch(exec, stream), "replay");
    CheckHip(hipEventRecord(stop, stream), "record");
    CheckHip(hipEventSynchronize(stop), "sync");
    float ms = 0.0F;
    CheckHip(hipEventElapsedTime(&ms, start, stop), "elapsed");
    times.push_back(1000.0 * ms / mixers);
  }
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

hipGraphExec_t Capture(hipStream_t stream, const std::function<void()>& body) {
  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
           "capture");
  body();
  CheckHip(hipStreamEndCapture(stream, &graph), "capture end");
  CheckHip(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
           "instantiate");
  (void)hipGraphDestroy(graph);
  return exec;
}

/// One variant's buffers, so both start from the same inputs.
struct Buffers {
  float* res;
  float* block_out;
  float* inject;
  float* xn;
  void* xn_q8;
  float* lo;
  void* lo_q8;
  float* gate;
  float* mixed;
  void* mixed_q8;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const int mixers = std::max(1, argc > 1 ? std::atoi(argv[1]) : 48);
    const int copies = std::max(1, argc > 2 ? std::atoi(argv[2]) : 16);
    const int replays = std::max(1, argc > 3 ? std::atoi(argv[3]) : 21);
    if (argc > 4)
      kHidden = static_cast<std::uint32_t>(std::max(0, std::atoi(argv[4])));
    if (argc > 5)
      kRank = static_cast<std::uint32_t>(std::max(0, std::atoi(argv[5])));
    kDim = kHidden * kStreams;
    if (kHidden == 0 || kRank == 0)
      throw std::runtime_error("hidden and rank must be positive");
    std::printf("hidden %u rank %u\n", kHidden, kRank);
    hipStream_t stream = nullptr;
    CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
    CheckHip(q::PrepareHcDecodeKernels(), "prepare HC decode kernels");
    std::vector<void*> down(copies), up(copies);
    for (int i = 0; i < copies; ++i) {
      down[i] = Q8Weights(std::size_t{kRank} * kDim / 32, 0x1000U + i);
      up[i] = Q8Weights(std::size_t{kDim} * kRank / 32, 0x2000U + i);
    }
    const std::uint32_t parts = q::HcInjectParts(kHidden);
    const auto lo_cols = static_cast<std::uint32_t>(
        ::gufo::hip::ggml::PackedRowsBytes(1, kRank) / 36 * 32);
    const auto res0 = Host(std::size_t{kMaxTokens} * kDim, 1, 1.0F);
    const auto block0 = Host(std::size_t{kMaxTokens} * kHidden, 2, 0.01F);
    const auto inject0 =
        Host(std::size_t{kMaxTokens} * kStreams * parts, 3, 0.05F);
    float* gamma = Upload(Host(kDim, 4, 0.25F, 1.0F));
    float* inject_w = Upload(Host(std::size_t{kStreams} * kDim, 5, 0.02F));
    const auto make = [&] {
      return Buffers{
          Upload(res0),
          Upload(block0),
          Upload(inject0),
          static_cast<float*>(Device(sizeof(float) * kMaxTokens * kDim)),
          Device(::gufo::hip::ggml::PackedRowsBytes(kMaxTokens, kDim)),
          static_cast<float*>(Device(sizeof(float) * kMaxTokens * kRank)),
          Device(::gufo::hip::ggml::PackedRowsBytes(kMaxTokens, kRank)),
          static_cast<float*>(Device(sizeof(float) * kMaxTokens * kDim)),
          static_cast<float*>(Device(sizeof(float) * kMaxTokens * kHidden)),
          Device(::gufo::hip::ggml::PackedRowsBytes(kMaxTokens, kHidden))};
    };
    const auto reset = [&](const Buffers& b) {
      CheckHip(hipMemcpy(b.res, res0.data(), res0.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               "reset res");
      CheckHip(hipMemcpy(b.inject, inject0.data(),
                         inject0.size() * sizeof(float), hipMemcpyHostToDevice),
               "reset inject");
    };
    Buffers prod = make();
    Buffers fused = make();
    void* state = Device(q::HcMixQ8FusedStateBytes(kHidden, kRank));
    // Production's decode mixer (executor_hc.cpp, Q8_0 HC sidecar route).
    const auto production = [&](std::uint32_t n, int c) {
      if (!q::HcCombineQ8_1(prod.res, prod.block_out, prod.inject, parts, gamma,
                            prod.xn, prod.xn_q8, n, kHidden, kStreams, 1e-6F,
                            stream) ||
          !q::HcDownSiluQ8_1(down[c], prod.xn_q8, prod.lo, 1.0F / kStreams, n,
                             lo_cols, prod.lo_q8, stream, kDim, kRank) ||
          !::gufo::hip::ggml::ProjectPacked(
              ::gufo::core::GgmlType::kQ8_0, up[c], nullptr, prod.lo_q8,
              prod.gate, kDim, static_cast<int>(n), kRank, stream))
        throw std::runtime_error("production mixer rejected");
      // HcMixEpilogue always launches; its result only reports whether it
      // also rotated `mixed` into EXL3 input slabs, which this bench omits.
      q::HcMixEpilogue(prod.xn, prod.gate, inject_w, prod.mixed, prod.inject, n,
                       kHidden, kStreams, stream, prod.mixed_q8);
      CheckHip(hipGetLastError(), "production epilogue");
    };
    const auto candidate = [&](std::uint32_t n, int c) {
      const q::HcFusedMix mix{
          down[c],        up[c],   fused.res, fused.block_out, fused.inject,
          parts,          gamma,   fused.xn,  fused.xn_q8,     fused.lo,
          fused.lo_q8,    lo_cols, inject_w,  fused.mixed,     fused.mixed_q8,
          fused.inject,   kHidden, kStreams,  kRank,           1e-6F,
          1.0F / kStreams};
      if (!q::HcMixQ8Fused(state, mix, n, stream))
        throw std::runtime_error("fused mixer rejected");
      CheckHip(hipGetLastError(), "fused mixer");
    };
    std::printf("tokens  separate_us  fused_us  speedup\n");
    for (const std::uint32_t n : {1U, 2U, 4U, 8U}) {
      // Evaluate both schedules from the same operands.
      reset(prod);
      reset(fused);
      production(n, 0);
      candidate(n, 0);
      CheckHip(hipStreamSynchronize(stream), "eager mixers");
      auto cpu_res = gufo::test::moe::Residual(
          std::vector<float>(res0.begin(), res0.begin() + n * kDim), block0,
          inject0, parts, kHidden, kStreams);
      auto cpu_norm = gufo::test::moe::Normalize(
          cpu_res, Read<float>(gamma, kDim), kHidden);
      auto up_weights = Read<uint8_t>(up[0], kDim * (kRank / 32) * 34);
      auto down_weights = Read<uint8_t>(down[0], kRank * (kDim / 32) * 34);
      auto inject_weights = Read<float>(inject_w, kStreams * kDim);
      for (const auto* o : {&prod, &fused}) {
        auto res = Read<float>(o->res, n * kDim),
             norm = Read<float>(o->xn, n * kDim);
        gufo::test::moe::Near(res, cpu_res, "HC residual");
        gufo::test::moe::Near(norm, cpu_norm, "HC norm");
        const auto unpack = [&](const void* ptr, const std::vector<float>& v,
                                size_t width, size_t stride) {
          return cpu::CheckPacked(v, Read<uint8_t>(ptr, n * stride), width,
                                  stride, 0);
        };
        auto input = unpack(o->xn_q8, norm, kDim, kDim / 32 * 36);
        const auto low = Read<float>(o->lo, n * kRank);
        std::vector<float> expected(low.size());
        for (size_t i = 0; i < expected.size(); ++i)
          expected[i] = cpu::HcDown(gufo::quant::DotProductQ8_0(
              down_weights.data() + i % kRank * (kDim / 32) * 34,
              std::span(input).subspan(i / kRank * kDim, kDim), kDim));
        gufo::test::moe::Near(low, expected, "HC down SiLU", 0.01);
        auto low_values = unpack(o->lo_q8, low, kRank, lo_cols / 32 * 36);
        std::vector<float> gates(n * kDim);
        for (size_t i = 0; i < gates.size(); ++i)
          gates[i] = gufo::quant::DotProductQ8_0(
              up_weights.data() + i % kDim * (kRank / 32) * 34,
              std::span(low_values).subspan(i / kDim * kRank, kRank), kRank);
        auto mixed = Read<float>(o->mixed, n * kHidden);
        cpu::CheckDecodeMix(norm, gates, mixed, kHidden, inject_weights,
                            Read<float>(o->inject, n * kStreams * parts), .01F);
        unpack(o->mixed_q8, mixed, kHidden, kHidden / 32 * 36);
      }
      const auto prod_exec = Capture(stream, [&] {
        for (int m = 0; m < mixers; ++m)
          production(n, m % copies);
      });
      const auto fused_exec = Capture(stream, [&] {
        for (int m = 0; m < mixers; ++m)
          candidate(n, m % copies);
      });
      std::vector<double> prod_rounds, fused_rounds;
      for (int round = 0; round < 7; ++round) {
        prod_rounds.push_back(MedianMicros(prod_exec, stream, replays, mixers));
        fused_rounds.push_back(
            MedianMicros(fused_exec, stream, replays, mixers));
      }
      std::sort(prod_rounds.begin(), prod_rounds.end());
      std::sort(fused_rounds.begin(), fused_rounds.end());
      const double prod_us = prod_rounds[prod_rounds.size() / 2];
      const double fused_us = fused_rounds[fused_rounds.size() / 2];
      std::printf("%6u  %11.2f  %8.2f  %7.3f\n", n, prod_us, fused_us,
                  prod_us / fused_us);
      (void)hipGraphExecDestroy(prod_exec);
      (void)hipGraphExecDestroy(fused_exec);
    }
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
