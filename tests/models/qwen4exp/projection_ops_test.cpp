#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen/hip/ops/plain_prefill_stable.hpp"
#include "src/models/qwen/vision/device_input.hpp"
#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/kernels/rocm/mmq/qfn_mmq.h"
#include "src/models/qwen4exp/rope_scaling.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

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

/// Row-major Q8_0 weights [m][k] and their dequantized values.
struct Q8Weights {
  std::vector<std::uint8_t> blocks;
  std::vector<float> values;
};

Q8Weights MakeWeights(std::size_t m, std::size_t k, std::uint32_t seed,
                      bool reference_values = true) {
  Q8Weights w;
  w.blocks.resize(m * (k / 32) * 34);
  if (reference_values)
    w.values.resize(m * k);
  for (std::size_t r = 0; r < m; ++r) {
    for (std::size_t b = 0; b < k / 32; ++b) {
      float raw[32];
      float max_abs = 0.0F;
      for (float& v : raw) {
        v = Uniform(&seed, 1.0F);
        max_abs = std::max(max_abs, std::abs(v));
      }
      const __half d = __float2half(max_abs / 127.0F);
      const float df = __half2float(d);
      std::uint8_t* block = w.blocks.data() + (r * (k / 32) + b) * 34;
      std::memcpy(block, &d, 2);
      for (std::size_t i = 0; i < 32; ++i) {
        const auto qv = static_cast<std::int8_t>(
            std::lround(df != 0.0F ? raw[i] / df : 0.0F));
        block[2 + i] = static_cast<std::uint8_t>(qv);
        if (reference_values)
          w.values[r * k + b * 32 + i] = df * static_cast<float>(qv);
      }
    }
  }
  return w;
}

// Reuse the wide projection fixture to check the fused convolution through
// its actual consumer, including the state carried into the next chunk.
void CheckSsmProjection(const void* w, const __half* x, float* projected,
                        const std::vector<float>& reference,
                        std::uint32_t batch) {
  constexpr std::uint32_t m = 16384, k = 2560, channels = 10240;
  constexpr std::uint32_t kh = 16, vh = 48, d = 128, value_dim = vh * d;
  const std::size_t conv_count = std::size_t(batch) * channels;
  const std::size_t state_count = std::size_t(vh) * d * d;
  const std::size_t out_count = std::size_t(batch) * value_dim;
  struct Buffers {
    std::vector<float*> pointers;
    ~Buffers() {
      for (float* p : pointers) {
        (void)hipFree(p);
      }
    }
    float* Make(std::size_t count) {
      float* p = nullptr;
      CheckHip(hipMalloc(&p, count * sizeof(float)), "SSM allocation");
      pointers.push_back(p);
      return p;
    }
  } buffers;
  std::uint32_t seed = 0x349B71U;
  auto values = [&](std::size_t count, float scale, float offset = 0.0F) {
    std::vector<float> v(count);
    for (float& x : v) {
      x = offset + Uniform(&seed, scale);
    }
    return v;
  };
  auto upload = [](float* p, const std::vector<float>& v) {
    CheckHip(
        hipMemcpy(p, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice),
        "SSM upload");
  };
  auto input = [&](std::size_t count, float scale, float offset = 0.0F) {
    float* p = buffers.Make(count);
    upload(p, values(count, scale, offset));
    return p;
  };
  auto download = [](const float* p, std::size_t count) {
    std::vector<float> v(count);
    CheckHip(
        hipMemcpy(v.data(), p, count * sizeof(float), hipMemcpyDeviceToHost),
        "SSM download");
    return v;
  };
  auto exact = [&](const std::vector<float>& expected, const float* actual,
                   const char* name) {
    const auto result = download(actual, expected.size());
    if (std::memcmp(expected.data(), result.data(),
                    expected.size() * sizeof(float)) != 0) {
      throw std::runtime_error(std::string("fused SSM changed ") + name);
    }
    for (float value : result) {
      if (!std::isfinite(value)) {
        throw std::runtime_error(std::string("nonfinite SSM ") + name);
      }
    }
  };
  float* conv_w = input(channels * 4, 0.05F);
  float* ab = input(std::size_t(batch) * 2 * vh, 1.0F);
  float* a = input(vh, 0.5F, -1.5F);
  float* dt = input(vh, 1.0F);
  float* norm = input(d, 0.5F, 1.0F);
  const auto history = values(channels * 3, 0.5F);
  const auto initial_state = values(state_count, 0.05F);
  float* conv_state = buffers.Make(history.size());
  float* state = buffers.Make(state_count);
  float* scratch = buffers.Make(conv_count + channels * 4);
  float* qn = buffers.Make(std::size_t(batch) * kh * d);
  float* kn = buffers.Make(std::size_t(batch) * kh * d);
  float* raw = buffers.Make(out_count);
  float* out = buffers.Make(out_count);
  float* fused = buffers.Make(reference.size() + 8);
  auto consume = [&](float* qkvz, bool convolved) {
    q::GatedDeltaNet(qkvz, m, qkvz + channels, m, ab, conv_w, a, dt, norm,
                     conv_state, scratch, qn, kn, raw, state, out, nullptr, {},
                     {}, batch, kh, vh, d, 4, true, convolved, 1e-6F, nullptr);
  };
  upload(conv_state, history);
  upload(state, initial_state);
  consume(projected, false);
  const auto expected_conv = download(scratch, conv_count);
  const auto expected_history = download(conv_state, history.size());
  const auto expected_state = download(state, state_count);
  const auto expected_out = download(out, out_count);
  // Replay 2 queues the Z row tiles on a second stream, as the overlapped
  // prefill does: the same products, so every byte must match.
  // Both streams are non-blocking, so the Z tiles really run beside the QKV
  // tiles and the convolution boundary (the legacy default stream would
  // serialize them).
  hipStream_t main_stream = nullptr;
  hipStream_t z_stream = nullptr;
  hipEvent_t z_start = nullptr;
  CheckHip(hipStreamCreateWithFlags(&main_stream, hipStreamNonBlocking),
           "main stream");
  CheckHip(hipStreamCreateWithFlags(&z_stream, hipStreamNonBlocking),
           "Z stream");
  CheckHip(hipEventCreateWithFlags(&z_start, hipEventDisableTiming), "Z event");
  for (int replay = 0; replay < 3; ++replay) {
    upload(conv_state, history);
    upload(state, initial_state);
    CheckHip(hipMemset(fused, 0xFF, (reference.size() + 8) * sizeof(float)),
             "poison fused projection");
    CheckHip(hipMemset(scratch, 0xFF, conv_count * sizeof(float)),
             "poison fused convolution");
    // The poison and uploads ran on the legacy stream, which does not order
    // the non-blocking streams of replay 2.
    CheckHip(hipDeviceSynchronize(), "SSM inputs");
    if (!q::DenseF16SsmGemm(w, x, conv_w, conv_state, fused, scratch, batch, m,
                            k, channels, 4, replay == 2 ? main_stream : nullptr,
                            0, replay == 2 ? z_stream : nullptr, z_start)) {
      throw std::runtime_error("SSM projection rejected the shape");
    }
    CheckHip(hipDeviceSynchronize(), "SSM projection");
    exact(expected_conv, scratch, "convolution");
    const auto projected = download(fused, reference.size() + 8);
    for (std::size_t t = 0; t < batch; ++t) {
      const std::size_t first = t + 3 >= batch ? 0 : channels;
      if (std::memcmp(projected.data() + t * m + first,
                      reference.data() + t * m + first,
                      (m - first) * sizeof(float)) != 0) {
        throw std::runtime_error("SSM projection changed Z or final QKV");
      }
    }
    for (std::size_t i = reference.size(); i < projected.size(); ++i) {
      if (std::bit_cast<std::uint32_t>(projected[i]) != 0xFFFFFFFFU) {
        throw std::runtime_error("SSM projection overwrote its guard");
      }
    }
    consume(fused, true);
    exact(expected_history, conv_state, "history");
    exact(expected_state, state, "recurrent state");
    exact(expected_out, out, "output");
  }
  CheckHip(hipEventDestroy(z_start), "Z event");
  CheckHip(hipStreamDestroy(z_stream), "Z stream");
  CheckHip(hipStreamDestroy(main_stream), "main stream");
  // A rejected geometry must not touch any pointer.
  if (q::DenseF16SsmGemm(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                         0, m, k, channels, 4, nullptr) ||
      q::DenseF16SsmGemm(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                         batch, m, k, channels, 3, nullptr)) {
    throw std::runtime_error("SSM projection accepted an unsupported shape");
  }
  std::cout << "fused SSM convolution, output, state and replay are exact\n";
}

void CheckAttentionProjection(
    const void* weights, const __half* input, const float* projected,
    std::uint32_t batch, const gufo::models::qwen4exp::YarnRope& yarn = {}) {
  constexpr std::uint32_t start = 131069;
  const std::size_t query_bytes = (std::size_t(batch) * 6144 + 16) * 4;
  const std::size_t cache_bytes =
      (std::size_t(start + batch) * 512 + 16) * sizeof(__half);
  struct Buffers {
    std::vector<void*> pointers;
    ~Buffers() {
      for (void* p : pointers)
        (void)hipFree(p);
    }
    void* Make(std::size_t bytes) {
      void* p = nullptr;
      CheckHip(hipMalloc(&p, bytes), "attention allocation");
      pointers.push_back(p);
      CheckHip(hipMemset(p, 0xA5, bytes), "attention guards");
      return p;
    }
  } buffers;
  void* expected[4];
  void* actual[4];
  for (unsigned i = 0; i < 4; ++i) {
    const auto bytes = i < 2 ? query_bytes : cache_bytes;
    expected[i] = buffers.Make(bytes);
    actual[i] = buffers.Make(bytes);
  }
  auto* position = static_cast<std::uint32_t*>(buffers.Make(4));
  CheckHip(hipMemcpy(position, &start, 4, hipMemcpyHostToDevice),
           "attention position");
  std::vector<float> gamma(512);
  std::uint32_t seed = 0x34185A9U;
  for (float& value : gamma)
    value = 1.0F + Uniform(&seed, 0.5F);
  auto* device_gamma = static_cast<float*>(buffers.Make(gamma.size() * 4));
  CheckHip(hipMemcpy(device_gamma, gamma.data(), gamma.size() * 4,
                     hipMemcpyHostToDevice),
           "attention norm weights");
  if (!q::PrepareAttention(projected, 13312, device_gamma, device_gamma + 256,
                           static_cast<float*>(expected[0]) + 8,
                           static_cast<float*>(expected[1]) + 8,
                           static_cast<__half*>(expected[2]) + 8,
                           static_cast<__half*>(expected[3]) + 8, batch, 24, 2,
                           256, 64, position, 1e7F, 1e-6F, nullptr, nullptr,
                           false, yarn))
    throw std::runtime_error("attention preparation rejected the model shape");
  hipStream_t stream = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphExec_t replay = nullptr;
  CheckHip(hipStreamCreate(&stream), "attention stream");
  gufo::models::qwen::vision::DeviceInput vision;
  vision.PrepareRope(stream);
  const auto* descriptor = vision.rope();
  vision.PrepareRope(stream);
  if (descriptor == nullptr || vision.rope() != descriptor)
    throw std::runtime_error("prepared image descriptor is not stable");
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
           "attention capture");
  if (!q::AttentionF16Gemm(weights, input, device_gamma, device_gamma + 256,
                           static_cast<float*>(actual[0]) + 8,
                           static_cast<float*>(actual[1]) + 8,
                           static_cast<__half*>(actual[2]) + 8,
                           static_cast<__half*>(actual[3]) + 8, batch, position,
                           1e7F, 1e-6F, stream, vision.rope(), yarn, nullptr,
                           24, 2, 2560))
    throw std::runtime_error("attention fusion rejected the model shape");
  CheckHip(hipStreamEndCapture(stream, &graph), "attention capture end");
  CheckHip(hipGraphInstantiate(&replay, graph, nullptr, nullptr, 0),
           "attention graph");
  for (unsigned repetition = 0; repetition < 2; ++repetition) {
    vision.RestoreLayout({}, stream);
    if (vision.rope() != descriptor)
      throw std::runtime_error("text restore replaced the image descriptor");
    for (unsigned i = 0; i < 4; ++i)
      CheckHip(hipMemsetAsync(actual[i], 0xA5,
                              i < 2 ? query_bytes : cache_bytes, stream),
               "attention replay guards");
    CheckHip(hipGraphLaunch(replay, stream), "attention replay");
    CheckHip(hipStreamSynchronize(stream), "attention wait");
    for (unsigned i = 0; i < 4; ++i) {
      const auto bytes = i < 2 ? query_bytes : cache_bytes;
      std::vector<std::byte> a(bytes), b(bytes);
      CheckHip(hipMemcpy(a.data(), expected[i], bytes, hipMemcpyDeviceToHost),
               "attention reference download");
      CheckHip(hipMemcpy(b.data(), actual[i], bytes, hipMemcpyDeviceToHost),
               "attention output download");
      if (a != b)
        throw std::runtime_error(
            "attention fusion changed rounding, cache boundaries or replay");
    }
  }
  if (q::AttentionF16Gemm(weights, input, device_gamma, device_gamma + 256,
                          static_cast<float*>(actual[0]) + 8,
                          static_cast<float*>(actual[1]) + 8,
                          static_cast<__half*>(actual[2]) + 8,
                          static_cast<__half*>(actual[3]) + 8, 0, position,
                          1e7F, 1e-6F, nullptr, nullptr, yarn, nullptr, 24, 2,
                          2560))
    throw std::runtime_error("attention fusion accepted an empty batch");
  CheckHip(hipGraphExecDestroy(replay), "attention graph free");
  CheckHip(hipGraphDestroy(graph), "attention graph definition free");
  CheckHip(hipStreamDestroy(stream), "attention stream free");
  std::cout << "fused attention projection yarn=" << yarn.enabled
            << ": exact against PrepareAttention, including replay\n";
}

void CheckHcDownProjection(const void* w, const void* tiled,
                           const float* projected, std::uint32_t batch) {
  const std::size_t count = std::size_t(batch) * 320;
  float* activated = nullptr;
  __half* reference = nullptr;
  __half* output = nullptr;
  CheckHip(hipMalloc(&activated, count * sizeof(float)), "HC allocation");
  CheckHip(hipMalloc(&reference, (count + 16) * sizeof(__half)),
           "HC reference");
  CheckHip(hipMalloc(&output, (count + 16) * sizeof(__half)), "HC output");
  CheckHip(hipMemset(reference, 0xA5, (count + 16) * sizeof(__half)),
           "HC guards");
  CheckHip(hipMemcpy(activated, projected, count * sizeof(float),
                     hipMemcpyDeviceToDevice),
           "HC projection copy");
  q::SiluScale(activated, 0.25F, count, nullptr);
  q::NarrowActivations(activated, reference + 8, false, count, nullptr);
  std::vector<__half> expected(count + 16), actual(count + 16);
  CheckHip(hipMemcpy(expected.data(), reference,
                     expected.size() * sizeof(__half), hipMemcpyDeviceToHost),
           "HC reference download");
  hipStream_t stream = nullptr;
  hipGraph_t graph = nullptr;
  hipGraphExec_t replay = nullptr;
  CheckHip(hipStreamCreate(&stream), "HC stream");
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
           "HC capture");
  if (!q::HcDownF16Gemm(w, tiled, output + 8, batch, stream, 320, 10240))
    throw std::runtime_error("fused HC down rejected the model shape");
  CheckHip(hipStreamEndCapture(stream, &graph), "HC capture end");
  CheckHip(hipGraphInstantiate(&replay, graph, nullptr, nullptr, 0),
           "HC graph");
  for (unsigned repetition = 0; repetition < 2; ++repetition) {
    CheckHip(
        hipMemsetAsync(output, 0xA5, actual.size() * sizeof(__half), stream),
        "HC output guards");
    CheckHip(hipGraphLaunch(replay, stream), "HC replay");
    CheckHip(
        hipMemcpyAsync(actual.data(), output, actual.size() * sizeof(__half),
                       hipMemcpyDeviceToHost, stream),
        "HC download");
    CheckHip(hipStreamSynchronize(stream), "HC wait");
    if (std::memcmp(actual.data(), expected.data(),
                    actual.size() * sizeof(__half)) != 0)
      throw std::runtime_error(
          "fused HC down changed rounding, guards or replay");
  }
  if (q::HcDownF16Gemm(w, tiled, output + 8, 95, nullptr, 320, 10240))
    throw std::runtime_error("fused HC down accepted a short batch");
  CheckHip(hipGraphExecDestroy(replay), "HC graph free");
  CheckHip(hipGraphDestroy(graph), "HC graph definition free");
  CheckHip(hipStreamDestroy(stream), "HC stream free");
  CheckHip(hipFree(output), "HC output free");
  CheckHip(hipFree(reference), "HC reference free");
  CheckHip(hipFree(activated), "HC activation free");
}

/// A batch a few tokens past a full 128-token tile computes its tail with
/// W8A8TailKernel; every row must equal the tiled kernel's row from a batch
/// whose tail is too wide to split.
void CheckW8A8Tail(std::size_t m, std::size_t k, std::uint32_t seed) {
  constexpr std::size_t kShort = 2051;  // three tokens past 16 tiles
  constexpr std::size_t kLong = 2091;   // a 43-token tail stays tiled
  const Q8Weights w = MakeWeights(m, k, seed, false);
  std::vector<float> x(kLong * k);
  std::uint32_t state = seed ^ 0x7A11U;
  for (float& v : x) {
    v = Uniform(&state, 2.0F);
  }
  void* d_w = nullptr;
  float* d_x = nullptr;
  void* d_tiled = nullptr;
  float* d_long = nullptr;
  float* d_short = nullptr;
  CheckHip(hipMalloc(&d_w, w.blocks.size() + 4096), "tail weights");
  CheckHip(hipMalloc(&d_x, x.size() * 4), "tail input");
  CheckHip(hipMalloc(&d_tiled, q::Q8TiledBytes(kLong, k)), "tail tiles");
  CheckHip(hipMalloc(&d_long, kLong * m * 4), "tail long output");
  CheckHip(hipMalloc(&d_short, kLong * m * 4), "tail short output");
  CheckHip(
      hipMemcpy(d_w, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
      "tail weight upload");
  CheckHip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice),
           "tail input upload");
  CheckHip(hipMemset(d_short, 0x7F, kLong * m * 4), "tail guards");
  q::QuantizeQ8Tiled(d_x, d_tiled, kLong, k, nullptr);
  if (!q::W8A8Gemm(d_w, d_tiled, d_long, kLong, m, k, nullptr) ||
      !q::W8A8Gemm(d_w, d_tiled, d_short, kShort, m, k, nullptr))
    throw std::runtime_error("W8A8 tail shapes rejected");
  std::vector<float> a(kLong * m);
  std::vector<float> b(kLong * m);
  CheckHip(hipMemcpy(a.data(), d_long, a.size() * 4, hipMemcpyDeviceToHost),
           "tail long download");
  CheckHip(hipMemcpy(b.data(), d_short, b.size() * 4, hipMemcpyDeviceToHost),
           "tail short download");
  if (std::memcmp(a.data(), b.data(), kShort * m * 4) != 0)
    throw std::runtime_error("W8A8 tail rows differ from the tiled rows");
  for (std::size_t i = kShort * m; i < b.size(); ++i) {
    std::uint32_t bits;
    std::memcpy(&bits, &b[i], sizeof(bits));
    if (bits != 0x7F7F7F7FU)
      throw std::runtime_error("W8A8 tail wrote past its batch");
  }
  if (m == 320 && k == 10240) {
    __half* h_long = nullptr;
    __half* h_short = nullptr;
    CheckHip(hipMalloc(&h_long, kLong * m * 2), "HC tail long");
    CheckHip(hipMalloc(&h_short, kLong * m * 2), "HC tail short");
    if (!q::HcDownF16Gemm(d_w, d_tiled, h_long, kLong, nullptr, m, k) ||
        !q::HcDownF16Gemm(d_w, d_tiled, h_short, kShort, nullptr, m, k))
      throw std::runtime_error("HC down tail shapes rejected");
    std::vector<__half> ha(kShort * m);
    std::vector<__half> hb(kShort * m);
    CheckHip(hipMemcpy(ha.data(), h_long, ha.size() * 2, hipMemcpyDeviceToHost),
             "HC tail long download");
    CheckHip(
        hipMemcpy(hb.data(), h_short, hb.size() * 2, hipMemcpyDeviceToHost),
        "HC tail short download");
    if (std::memcmp(ha.data(), hb.data(), ha.size() * 2) != 0)
      throw std::runtime_error("HC down tail rows differ from the tiled rows");
    (void)hipFree(h_long);
    (void)hipFree(h_short);
  }
  std::cout << "W8A8 tail m=" << m << " k=" << k << ": exact\n";
  (void)hipFree(d_w);
  (void)hipFree(d_x);
  (void)hipFree(d_tiled);
  (void)hipFree(d_long);
  (void)hipFree(d_short);
}

void CheckRoutedQ8Placement() {
  constexpr int rows = 64, cols = 512, tokens = 65, experts = 2;
  const auto weights = MakeWeights(rows * experts, cols, 31415, false);
  std::vector<float> input(tokens * cols), output(tokens * experts * rows);
  std::vector<std::int32_t> ids(tokens * experts);
  std::uint32_t seed = 271828;
  // Isolate the dot product and row layout from quantizer tie semantics.
  // Non-power-of-two scales still exercise FP32 product contraction.
  for (int b = 0; b < cols / 32; ++b) {
    const float scale = 0.0012345F * (1 + b % 7);
    for (int j = 0; j < 32; ++j)
      input[b * 32 + j] =
          (j == 0 ? 127 : int(NextRandom(&seed) % 255) - 127) * scale;
  }
  for (int t = 0; t < tokens; ++t) {
    if (t)
      std::copy_n(input.data(), cols, input.data() + t * cols);
    for (int e = 0; e < experts; ++e)
      ids[t * experts + e] = (t + e) % experts;
  }
  void* dw = nullptr;
  float *dx = nullptr, *dy = nullptr;
  std::int32_t* di = nullptr;
  CheckHip(hipMalloc(&dw, weights.blocks.size()), "routed Q8 weights");
  CheckHip(hipMalloc(&dx, input.size() * sizeof(float)), "routed Q8 input");
  CheckHip(hipMalloc(&dy, output.size() * sizeof(float)), "routed Q8 output");
  CheckHip(hipMalloc(&di, ids.size() * sizeof(std::int32_t)), "routed Q8 IDs");
  CheckHip(hipMemcpy(dw, weights.blocks.data(), weights.blocks.size(),
                     hipMemcpyHostToDevice),
           "routed Q8 upload");
  CheckHip(hipMemcpy(dx, input.data(), input.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "routed Q8 upload");
  CheckHip(hipMemcpy(di, ids.data(), ids.size() * sizeof(std::int32_t),
                     hipMemcpyHostToDevice),
           "routed Q8 upload");
  qfn_mmq_set_routed_max_expert_rows(tokens);
  qfn_mmq_set_routed_tile_cols(32);
  if (qfn_mmq_q8_0_moe_raw(dw, dx, di, dy, rows, cols, tokens, experts, experts,
                           nullptr) != 0)
    throw std::runtime_error("routed Q8 placement projection failed");
  CheckHip(hipMemcpy(output.data(), dy, output.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "routed Q8 download");
  for (int row = 0; row < experts * rows; ++row) {
    double expected = 0;
    for (int b = 0; b < cols / 32; ++b) {
      float maximum = 0;
      for (int j = 0; j < 32; ++j)
        maximum = std::max(maximum, std::abs(input[b * 32 + j]));
      const float inverse = 127.0F / maximum;
      const float scale = 1.0F / inverse;
      const auto* block = weights.blocks.data() + (row * (cols / 32) + b) * 34;
      __half weight_scale;
      std::memcpy(&weight_scale, block, sizeof(weight_scale));
      int dot = 0;
      for (int j = 0; j < 32; ++j)
        dot += static_cast<std::int8_t>(block[2 + j]) *
               static_cast<int>(std::round(input[b * 32 + j] * inverse));
      expected += double(__half2float(weight_scale)) * scale * dot;
    }
    if (!std::isfinite(output[row]) ||
        std::abs(double(output[row]) - expected) > 1e-4)
      throw std::runtime_error(
          "routed Q8 differs from FP64 dot oracle at row " +
          std::to_string(row) + ": actual=" + std::to_string(output[row]) +
          " expected=" + std::to_string(expected));
  }
  // Identical activations must not depend on expert packing, column minitile
  // or the ragged final tile. Fast-math formerly contracted these differently.
  for (std::size_t slot = 0; slot < ids.size(); ++slot) {
    if (std::memcmp(output.data() + slot * rows,
                    output.data() + ids[slot] * rows,
                    rows * sizeof(float)) != 0)
      throw std::runtime_error("routed Q8 output depends on row placement");
  }
  qfn_mmq_set_routed_max_expert_rows(0);
  qfn_mmq_set_routed_tile_cols(0);
  for (void* p : {dw, static_cast<void*>(dx), static_cast<void*>(dy),
                  static_cast<void*>(di)})
    CheckHip(hipFree(p), "routed Q8 free");
}

// Two streams quantize their activations into qfn_mmq scratch at the same
// time. Each stream owns its scratch arena, so neither can overwrite the
// other's activations while a launch is in flight.
void CheckDenseAcrossStreams() {
  constexpr std::size_t batch = 200, m = 2560, k = 6144;
  const Q8Weights w = MakeWeights(m, k, 0x5713EA11U);
  std::vector<float> x(2 * batch * k);
  std::uint32_t state = 0x5713EA12U;
  for (float& v : x)
    v = Uniform(&state, 2.0F);
  void* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  CheckHip(hipMalloc(&d_w, w.blocks.size() + 4096), "hipMalloc");
  CheckHip(hipMalloc(&d_x, x.size() * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_y, 2 * batch * m * 4), "hipMalloc");
  CheckHip(
      hipMemcpy(d_w, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
      "upload");
  CheckHip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice),
           "upload");
  const auto dense = [&](int input, hipStream_t stream) {
    if (qfn_mmq_q8_0_dense(d_w, d_x + input * batch * k,
                           d_y + input * batch * m, static_cast<int>(m),
                           static_cast<int>(batch), static_cast<int>(k),
                           stream) != 0)
      throw std::runtime_error("MMQ dense failed");
  };
  dense(0, nullptr);
  dense(1, nullptr);
  CheckHip(hipDeviceSynchronize(), "serial dense");
  std::vector<float> expected(2 * batch * m);
  CheckHip(hipMemcpy(expected.data(), d_y, expected.size() * 4,
                     hipMemcpyDeviceToHost),
           "download");
  hipStream_t streams[2] = {};
  for (auto& stream : streams)
    CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
  std::vector<float> actual(expected.size());
  for (int round = 0; round < 20; ++round) {
    CheckHip(hipMemset(d_y, 0xff, actual.size() * 4), "clear");
    CheckHip(hipDeviceSynchronize(), "clear");
    dense(0, streams[0]);
    dense(1, streams[1]);
    CheckHip(hipDeviceSynchronize(), "concurrent dense");
    CheckHip(
        hipMemcpy(actual.data(), d_y, actual.size() * 4, hipMemcpyDeviceToHost),
        "download");
    if (actual != expected)
      throw std::runtime_error("MMQ dense output depends on another stream");
  }
  for (auto stream : streams) {
    qfn_mmq_release_stream(stream);
    CheckHip(hipStreamDestroy(stream), "stream destroy");
  }
  for (void* p : {d_w, static_cast<void*>(d_x), static_cast<void*>(d_y)})
    CheckHip(hipFree(p), "free");
}

// A new stream's arena starts small. A batch whose Q8 activations outgrow it
// adds a block, a small batch after that reuses the first one, and every
// output matches the same launch on the default stream.
void CheckArenaGrowth() {
  constexpr std::size_t m = 2560, k = 6144, small = 8, large = 4096;
  const Q8Weights w = MakeWeights(m, k, 0x6A0E1A11U);
  std::vector<float> x(large * k);
  std::uint32_t state = 0x6A0E1A12U;
  for (float& v : x)
    v = Uniform(&state, 2.0F);
  void* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  CheckHip(hipMalloc(&d_w, w.blocks.size() + 4096), "hipMalloc");
  CheckHip(hipMalloc(&d_x, x.size() * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_y, large * m * 4), "hipMalloc");
  CheckHip(
      hipMemcpy(d_w, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
      "upload");
  CheckHip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice),
           "upload");
  const auto dense = [&](std::size_t batch, hipStream_t stream) {
    if (qfn_mmq_q8_0_dense(d_w, d_x, d_y, static_cast<int>(m),
                           static_cast<int>(batch), static_cast<int>(k),
                           stream) != 0)
      throw std::runtime_error("MMQ dense failed");
    CheckHip(hipStreamSynchronize(stream), "dense");
    std::vector<float> y(batch * m);
    CheckHip(hipMemcpy(y.data(), d_y, y.size() * 4, hipMemcpyDeviceToHost),
             "download");
    return y;
  };
  const std::vector<float> want_small = dense(small, nullptr);
  const std::vector<float> want_large = dense(large, nullptr);
  hipStream_t stream = nullptr;
  CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
  for (int round = 0; round < 2; ++round) {
    if (dense(small, stream) != want_small)
      throw std::runtime_error("MMQ dense differs on a small arena");
    if (dense(large, stream) != want_large)
      throw std::runtime_error("MMQ dense differs after the arena grew");
  }
  qfn_mmq_release_stream(stream);
  CheckHip(hipStreamDestroy(stream), "stream destroy");
  for (void* p : {d_w, static_cast<void*>(d_x), static_cast<void*>(d_y)})
    CheckHip(hipFree(p), "free");
}

// A graph captured on a stream bakes in that stream's arena addresses. A later
// eager batch that outgrows the arena must not free or move them: replaying
// the graph must still match, and must not write memory the arena released.
void CheckArenaGraphReplay() {
  constexpr std::size_t m = 2560, k = 6144, small = 8, large = 4096;
  const Q8Weights w = MakeWeights(m, k, 0x6A0E1A21U);
  std::vector<float> x(large * k);
  std::uint32_t state = 0x6A0E1A22U;
  for (float& v : x)
    v = Uniform(&state, 2.0F);
  void* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  CheckHip(hipMalloc(&d_w, w.blocks.size() + 4096), "hipMalloc");
  CheckHip(hipMalloc(&d_x, x.size() * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_y, large * m * 4), "hipMalloc");
  CheckHip(
      hipMemcpy(d_w, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
      "upload");
  CheckHip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice),
           "upload");
  const auto launch = [&](std::size_t batch, hipStream_t stream) {
    if (qfn_mmq_q8_0_dense(d_w, d_x, d_y, static_cast<int>(m),
                           static_cast<int>(batch), static_cast<int>(k),
                           stream) != 0)
      throw std::runtime_error("MMQ dense failed");
  };
  const auto download = [&](std::size_t batch) {
    std::vector<float> y(batch * m);
    CheckHip(hipMemcpy(y.data(), d_y, y.size() * 4, hipMemcpyDeviceToHost),
             "download");
    return y;
  };
  launch(small, nullptr);
  CheckHip(hipDeviceSynchronize(), "reference");
  const std::vector<float> want_small = download(small);
  hipStream_t stream = nullptr;
  CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
  launch(small, stream);
  CheckHip(hipStreamSynchronize(stream), "warm");
  hipGraph_t graph = nullptr;
  hipGraphExec_t replay = nullptr;
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
           "capture");
  launch(small, stream);
  CheckHip(hipStreamEndCapture(stream, &graph), "capture end");
  CheckHip(hipGraphInstantiate(&replay, graph, nullptr, nullptr, 0),
           "instantiate");
  launch(large, stream);
  CheckHip(hipStreamSynchronize(stream), "grow");
  launch(small, stream);
  CheckHip(hipStreamSynchronize(stream), "after grow");
  // Take back whatever the arena released and fill it with a pattern.
  constexpr std::size_t decoy_bytes = std::size_t{16} << 20;
  std::vector<unsigned char*> decoys(8);
  for (auto& d : decoys) {
    CheckHip(hipMalloc(&d, decoy_bytes), "decoy");
    CheckHip(hipMemset(d, 0x5A, decoy_bytes), "decoy fill");
  }
  CheckHip(hipMemset(d_y, 0, small * m * 4), "clear");
  CheckHip(hipGraphLaunch(replay, stream), "replay");
  CheckHip(hipStreamSynchronize(stream), "replay wait");
  const bool output_ok = download(small) == want_small;
  std::size_t touched = 0;
  std::vector<unsigned char> host(decoy_bytes);
  for (auto* d : decoys) {
    CheckHip(hipMemcpy(host.data(), d, decoy_bytes, hipMemcpyDeviceToHost),
             "decoy read");
    for (unsigned char b : host)
      touched += b != 0x5A;
  }
  for (auto* d : decoys)
    CheckHip(hipFree(d), "decoy free");
  CheckHip(hipGraphExecDestroy(replay), "graph free");
  CheckHip(hipGraphDestroy(graph), "graph definition free");
  qfn_mmq_release_stream(stream);
  CheckHip(hipStreamDestroy(stream), "stream destroy");
  for (void* p : {d_w, static_cast<void*>(d_x), static_cast<void*>(d_y)})
    CheckHip(hipFree(p), "free");
  if (!output_ok)
    throw std::runtime_error("MMQ graph replay differs after the arena grew");
  if (touched != 0)
    throw std::runtime_error("MMQ graph replay wrote released arena memory");
}

double Run(std::size_t batch, std::size_t m, std::size_t k, std::uint32_t seed,
           std::size_t reference_tokens = 0) {
  const Q8Weights w = MakeWeights(m, k, seed);
  std::vector<float> x(batch * k);
  std::uint32_t state = seed ^ 0xABCDEF01U;
  for (float& v : x) {
    v = Uniform(&state, 2.0F);
  }
  void* d_w = nullptr;
  float* d_x = nullptr;
  float* d_mmq = nullptr;
  float* d_w8 = nullptr;
  float* d_f16 = nullptr;
  __half* d_x_half = nullptr;
  void* d_tiled = nullptr;
  CheckHip(hipMalloc(&d_w, w.blocks.size() + 4096), "hipMalloc");
  CheckHip(hipMalloc(&d_x, x.size() * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_mmq, batch * m * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_w8, batch * m * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_tiled, q::Q8TiledBytes(batch, k)), "hipMalloc");
  CheckHip(hipMalloc(&d_f16, batch * m * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_x_half, x.size() * 2), "hipMalloc");
  CheckHip(
      hipMemcpy(d_w, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
      "upload");
  CheckHip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice),
           "upload");
  CheckHip(hipMemset(d_w8, 0, batch * m * 4), "memset");
  CheckHip(hipMemset(d_f16, 0, batch * m * 4), "memset");
  if (qfn_mmq_q8_0_dense(d_w, d_x, d_mmq, static_cast<int>(m),
                         static_cast<int>(batch), static_cast<int>(k),
                         nullptr) != 0) {
    throw std::runtime_error("MMQ dense failed");
  }
  q::QuantizeQ8Tiled(d_x, d_tiled, batch, k, nullptr);
  if (!q::W8A8Gemm(d_w, d_tiled, d_w8, batch, m, k, nullptr)) {
    throw std::runtime_error("W8A8 GEMM rejected the shape");
  }
  q::NarrowActivations(d_x, d_x_half, false, x.size(), nullptr);
  if (!q::DenseF16Gemm(d_w, d_x_half, d_f16, batch, m, k, nullptr)) {
    throw std::runtime_error("dense F16 GEMM rejected the shape");
  }
  CheckHip(hipDeviceSynchronize(), "GEMMs");
  std::vector<float> mmq(batch * m);
  std::vector<float> w8(batch * m);
  std::vector<float> f16(batch * m);
  CheckHip(hipMemcpy(f16.data(), d_f16, f16.size() * 4, hipMemcpyDeviceToHost),
           "download");
  CheckHip(hipMemcpy(mmq.data(), d_mmq, mmq.size() * 4, hipMemcpyDeviceToHost),
           "download");
  CheckHip(hipMemcpy(w8.data(), d_w8, w8.size() * 4, hipMemcpyDeviceToHost),
           "download");
  // Both routes quantize the activations per 32-wide block, so they agree
  // to accumulation order; the F64 reference over the dequantized weights
  // bounds the activation quantization itself.
  double worst_vs_mmq = 0.0;
  double worst_f16_vs_mmq = 0.0;
  double worst_vs_ref = 0.0;
  double worst_f16 = 0.0;
  double ref_scale = 0.0;
  for (std::size_t i = 0; i < w8.size(); ++i) {
    if (!std::isfinite(w8[i]) || !std::isfinite(f16[i])) {
      throw std::runtime_error("projection output is not finite");
    }
    worst_vs_mmq =
        std::max(worst_vs_mmq, std::abs(static_cast<double>(mmq[i] - w8[i])));
    worst_f16_vs_mmq = std::max(worst_f16_vs_mmq,
                                std::abs(static_cast<double>(mmq[i] - f16[i])));
  }
  if (!q::W8A8Gemm(d_w, d_tiled, d_w8, batch, m, k, nullptr)) {
    throw std::runtime_error("W8A8 replay rejected the shape");
  }
  std::vector<float> replay(w8.size());
  CheckHip(hipMemcpy(replay.data(), d_w8, replay.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "replay download");
  if (replay != w8) {
    throw std::runtime_error("W8A8 replay changed the output");
  }
  if (!q::DenseF16Gemm(d_w, d_x_half, d_f16, batch, m, k, nullptr)) {
    throw std::runtime_error("F16 replay rejected the shape");
  }
  CheckHip(hipMemcpy(replay.data(), d_f16, replay.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "F16 replay download");
  if (std::memcmp(replay.data(), f16.data(), replay.size() * sizeof(float)) !=
      0) {
    throw std::runtime_error("F16 replay changed the output");
  }
  if (batch >= 1024 && m == 2560 && k == 6144) {
    const std::size_t stride = k + 32;
    __half* padded = nullptr;
    // The ragged final row ends at the allocation boundary. NaN padding
    // exposes accidental reads without masking them with extra valid rows.
    const auto elements = (batch - 1) * stride + k;
    CheckHip(hipMalloc(&padded, elements * sizeof(__half)), "padded input");
    CheckHip(hipMemset(padded, 0xFF, elements * sizeof(__half)), "padding");
    CheckHip(hipMemcpy2D(padded, stride * sizeof(__half), d_x_half,
                         k * sizeof(__half), k * sizeof(__half), batch,
                         hipMemcpyDeviceToDevice),
             "padded rows");
    if (!q::DenseF16Gemm(d_w, padded, d_f16, batch, m, k, nullptr, stride))
      throw std::runtime_error("strided F16 projection rejected the shape");
    CheckHip(hipMemcpy(replay.data(), d_f16, replay.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "strided output");
    CheckHip(hipFree(padded), "free padded input");
    if (std::memcmp(replay.data(), f16.data(), replay.size() * sizeof(float)))
      throw std::runtime_error("strided F16 projection changed the output");
  }

  // Large production shapes still compare every output against MMQ. Sample
  // evenly spaced tokens for the more expensive independent F64 reference.
  const std::size_t samples =
      reference_tokens == 0 ? batch : std::min(batch, reference_tokens);
  for (std::size_t sample = 0; sample < samples; ++sample) {
    const std::size_t t =
        samples > 1 ? sample * (batch - 1) / (samples - 1) : 0;
    for (std::size_t r = 0; r < m; ++r) {
      double ref = 0.0;
      for (std::size_t i = 0; i < k; ++i) {
        ref += static_cast<double>(w.values[r * k + i]) * x[t * k + i];
      }
      const std::size_t idx = t * m + r;
      worst_vs_ref = std::max(worst_vs_ref, std::abs(ref - w8[idx]));
      worst_f16 = std::max(worst_f16, std::abs(ref - f16[idx]));
      ref_scale = std::max(ref_scale, std::abs(ref));
    }
  }
  std::cout << "W8A8 batch=" << batch << " m=" << m << " k=" << k
            << ": worst |W8A8 - MMQ| " << worst_vs_mmq << ", worst |F16 - MMQ| "
            << worst_f16_vs_mmq << ", worst |W8A8 - F64| " << worst_vs_ref
            << ", worst |F16 - F64| " << worst_f16 << " (reference scale "
            << ref_scale << ")\n";
  if (m == 16384 && k == 2560 && batch > 8) {
    CheckSsmProjection(d_w, d_x_half, d_f16, f16,
                       static_cast<std::uint32_t>(batch));
  }
  if (m == 320 && k == 10240 && batch >= 96) {
    CheckHcDownProjection(d_w, d_tiled, d_w8,
                          static_cast<std::uint32_t>(batch));
  }
  if (m == 13312 && k == 2560 && batch > 8) {
    CheckAttentionProjection(d_w, d_x_half, d_f16,
                             static_cast<std::uint32_t>(batch));
    CheckAttentionProjection(
        d_w, d_x_half, d_f16, static_cast<std::uint32_t>(batch),
        gufo::models::qwen4exp::MakeYarnRope(
            {.factor = 2.5F, .original_context = 262144}, 64, 1e7F));
  }
  (void)hipFree(d_w);
  (void)hipFree(d_x);
  (void)hipFree(d_mmq);
  (void)hipFree(d_w8);
  (void)hipFree(d_tiled);
  (void)hipFree(d_f16);
  (void)hipFree(d_x_half);
  // The MMQ agreement is accumulation order; the F64 gap is the shared
  // 8-bit activation quantization, well under 1% of the output scale. The
  // F16 route's gap is its F16 activation rounding, a few ulps smaller.
  return worst_vs_mmq < 1e-3
             ? std::max({worst_vs_ref, worst_f16, worst_f16_vs_mmq}) / ref_scale
             : 1.0;
}

// Unquantized router, alpha/beta and indexer projections must keep the same
// result when a token moves between decode and any verification batch width.
void CheckSmallProjection(q::WeightType type, unsigned rows, unsigned cols,
                          bool stable = false, bool unaligned = false) {
  constexpr unsigned tokens = 64;
  const unsigned element_bytes = type == q::WeightType::kF32 ? 4 : 2;
  std::vector<std::uint8_t> weights(std::size_t(rows) * cols * element_bytes);
  std::vector<float> reference_weights(std::size_t(rows) * cols);
  std::vector<float> input(std::size_t(tokens) * cols);
  std::uint32_t seed = 0x319F42U;
  for (std::size_t i = 0; i < reference_weights.size(); ++i) {
    float value = Uniform(&seed, 0.125F);
    if (type == q::WeightType::kF32) {
      std::memcpy(weights.data() + i * 4, &value, 4);
    } else if (type == q::WeightType::kBF16) {
      const auto packed =
          static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
      std::memcpy(weights.data() + i * 2, &packed, 2);
      value = std::bit_cast<float>(std::uint32_t(packed) << 16);
    } else {
      const __half packed = __float2half(value);
      std::memcpy(weights.data() + i * 2, &packed, 2);
      value = __half2float(packed);
    }
    reference_weights[i] = value;
  }
  for (float& value : input)
    value = Uniform(&seed, 1.7F);
  void* dw = nullptr;
  float* dx = nullptr;
  float* input_allocation = nullptr;
  float* dy = nullptr;
  const std::size_t count = std::size_t(tokens) * rows;
  CheckHip(hipMalloc(&dw, weights.size()), "small weights allocation");
  CheckHip(hipMalloc(&input_allocation,
                     (input.size() + unsigned(unaligned)) * sizeof(float)),
           "small input allocation");
  dx = input_allocation + unsigned(unaligned);
  CheckHip(hipMalloc(&dy, (count + 8) * sizeof(float)),
           "small output allocation");
  CheckHip(hipMemcpy(dw, weights.data(), weights.size(), hipMemcpyHostToDevice),
           "small weights upload");
  CheckHip(hipMemcpy(dx, input.data(), input.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "small input upload");
  const auto project = [&](const float* x, float* y, unsigned count) {
    if (stable)
      q::SmallGemmStable(dw, type, x, y, count, rows, cols, nullptr);
    else
      q::SmallGemm(dw, type, x, y, count, rows, cols, nullptr);
  };
  for (unsigned token = 0; token < tokens; ++token)
    project(dx + token * cols, dy + token * rows, 1);
  std::vector<float> scalar(count), batch(count + 8), replay(count);
  CheckHip(hipMemcpy(scalar.data(), dy, count * sizeof(float),
                     hipMemcpyDeviceToHost),
           "small scalar output");
  std::vector<float> expected(count);
  for (unsigned token = 0; token < tokens; ++token) {
    for (unsigned row = 0; row < rows; ++row) {
      double dot = 0.0;
      for (unsigned col = 0; col < cols; ++col)
        dot += double(reference_weights[std::size_t(row) * cols + col]) *
               input[std::size_t(token) * cols + col];
      expected[std::size_t(token) * rows + row] = static_cast<float>(dot);
    }
  }
  const auto check = [&](std::span<const float> values) {
    double worst = 0.0;
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (!std::isfinite(values[i]))
        throw std::runtime_error("nonfinite small projection");
      worst = std::max(worst, std::abs(double(values[i]) - expected[i]) /
                                  (1.0 + std::abs(expected[i])));
    }
    std::cout << "small projection n=" << values.size() / rows
              << " max scaled CPU dot error " << worst << '\n';
    if (worst > 2e-5)
      throw std::runtime_error("small projection differs from CPU dot product");
  };
  check(scalar);
  for (const unsigned n : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 15U, 16U, 17U,
                           31U, 32U, 33U, tokens}) {
    CheckHip(hipMemset(dy, 0xA5, batch.size() * sizeof(float)),
             "small output poison");
    project(dx, dy, n);
    CheckHip(hipMemcpy(batch.data(), dy, batch.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "small batch output");
    check(std::span(batch).first(std::size_t(n) * rows));
    for (std::size_t i = std::size_t(n) * rows; i < batch.size(); ++i)
      if (std::bit_cast<std::uint32_t>(batch[i]) != 0xA5A5A5A5U)
        throw std::runtime_error("small projection overwrote its output guard");
  }
  project(dx, dy, tokens);
  CheckHip(hipMemcpy(replay.data(), dy, count * sizeof(float),
                     hipMemcpyDeviceToHost),
           "small replay output");
  check(replay);
  CheckHip(hipFree(dy), "small output free");
  CheckHip(hipFree(input_allocation), "small input free");
  CheckHip(hipFree(dw), "small weights free");
}

void CheckStableGroupedProjections() {
  for (auto type :
       {q::WeightType::kF16, q::WeightType::kBF16, q::WeightType::kF32})
    for (unsigned k : {131U, 320U, 512U, 2560U})
      for (bool unaligned : {false, true})
        CheckSmallProjection(type, 7, k, true, unaligned);
  std::cout << "Stable grouped projections: CPU dot products and guards "
               "passed\n";
}

void CheckDecodeGrouping(int rows, int cols, int grouped_tokens = 0) {
  const int tokens = grouped_tokens != 0 ? grouped_tokens
                     : rows == 320 && cols == 10240
                         ? 64
                         : (rows >= 8192 && cols == 2560 ? 48 : 32);
  const auto w = MakeWeights(rows, cols, 11, false);
  // The large fixtures exercise matrix dispatch. Gated vectors already have
  // independent-weight coverage in the small fixtures.
  const auto gate =
      rows <= 320 ? MakeWeights(rows, cols, 17, false) : Q8Weights{};
  std::vector<float> x(tokens * cols);
  std::uint32_t seed = 37;
  for (auto& v : x)
    v = Uniform(&seed, 2.0F);
  void* dw = nullptr;
  void* dg = nullptr;
  float* dx = nullptr;
  void* dq = nullptr;
  float* out = nullptr;
  CheckHip(hipMalloc(&dw, w.blocks.size() + 4096), "decode weights");
  if (!gate.blocks.empty())
    CheckHip(hipMalloc(&dg, gate.blocks.size() + 4096), "decode gate");
  CheckHip(hipMalloc(&dx, x.size() * sizeof(float)), "decode inputs");
  CheckHip(hipMalloc(&dq, qfn_mmq_q8_1_bytes(tokens, cols)),
           "decode quantized inputs");
  CheckHip(hipMalloc(&out, (rows * tokens + 4) * sizeof(float)),
           "decode output");
  CheckHip(
      hipMemcpy(dw, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
      "weights upload");
  if (dg != nullptr)
    CheckHip(hipMemcpy(dg, gate.blocks.data(), gate.blocks.size(),
                       hipMemcpyHostToDevice),
             "gate upload");
  CheckHip(
      hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice),
      "input upload");
  if (qfn_mmq_quantize_q8_1(dx, dq, tokens, cols, nullptr))
    throw std::runtime_error("decode input quantization failed");
  for (const bool gated : {false, true}) {
    if (gated && dg == nullptr)
      continue;
    for (int t = 0; t < tokens; ++t) {
      const auto* qrow = static_cast<const std::uint8_t*>(dq) +
                         t * qfn_mmq_q8_1_bytes(1, cols);
      if (qfn_mmq_q8_0_dense_vec_preq(dw, gated ? dg : nullptr, qrow,
                                      out + t * rows, rows, 1, cols, nullptr))
        throw std::runtime_error("scalar dense projection failed");
    }
    std::vector<float> scalar(tokens * rows), batch(tokens * rows + 4);
    CheckHip(hipMemcpy(scalar.data(), out, scalar.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "scalar output");
    for (int n = 2; n <= (gated ? 8 : tokens); ++n) {
      if (grouped_tokens != 0 && n > 32 && n % 32 != 0)
        continue;
      if (rows == 320 && cols == 10240 && n > 32 && n % 8 != 0)
        continue;
      CheckHip(hipMemset(out, 0xA5, batch.size() * sizeof(float)),
               "decode output guard");
      // End every shape at the allocation boundary. Using a full shared
      // input buffer can hide overreads by a partially populated final wave.
      const auto* input = static_cast<const std::uint8_t*>(dq) +
                          qfn_mmq_q8_1_bytes(tokens - n, cols);
      if (qfn_mmq_q8_0_dense_vec_preq(dw, gated ? dg : nullptr, input, out,
                                      rows, n, cols, nullptr))
        throw std::runtime_error("batched dense projection failed");
      CheckHip(hipMemcpy(batch.data(), out, batch.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "batch output");
      if (std::memcmp(scalar.data() + (tokens - n) * rows, batch.data(),
                      n * rows * sizeof(float)) != 0)
        throw std::runtime_error(
            "Q8 dense grouping differs: M=" + std::to_string(rows) +
            " K=" + std::to_string(cols) + " N=" + std::to_string(n) +
            " gated=" + std::to_string(gated));
      for (std::size_t i = std::size_t(n) * rows; i < batch.size(); ++i) {
        if (std::bit_cast<std::uint32_t>(batch[i]) != 0xA5A5A5A5U)
          throw std::runtime_error("Q8 batch projection overwrote its guard");
      }
    }
  }
  for (void* ptr :
       {dw, dg, static_cast<void*>(dx), dq, static_cast<void*>(out)})
    CheckHip(hipFree(ptr), "decode test free");
}

// One decode row through qfn_mmq_q8_0_dense_vec_preq takes the read-ahead
// routes (mul_mat_vec_q8_ahead<5> at K % 1280 == 0, <4> at K % 1024 == 0,
// <20> for <= 64 rows at K % 5120 == 0): byte-equal to the plain one-row
// kernel mul_mat_vec_q8<1, false>.
void CheckQ8AheadRoutes() {
  for (const int cols : {2560, 5120, 6144}) {
    for (const int rows : {1, 63, 2560}) {
      const auto weights = MakeWeights(rows, cols, 97 + cols + rows, false);
      std::vector<float> input(cols);
      std::uint32_t seed = 17 + cols;
      for (auto& value : input)
        value = Uniform(&seed, 2.0F);
      void *dw = nullptr, *dq = nullptr;
      float *dx = nullptr, *dy = nullptr, *dr = nullptr;
      CheckHip(hipMalloc(&dw, weights.blocks.size()), "ahead weights");
      CheckHip(hipMalloc(&dq, qfn_mmq_q8_1_bytes(1, cols)), "ahead input");
      CheckHip(hipMalloc(&dx, input.size() * 4), "ahead x");
      CheckHip(hipMalloc(&dy, rows * 4), "ahead out");
      CheckHip(hipMalloc(&dr, rows * 4), "ahead ref");
      CheckHip(hipMemcpy(dw, weights.blocks.data(), weights.blocks.size(),
                         hipMemcpyHostToDevice),
               "weights");
      CheckHip(
          hipMemcpy(dx, input.data(), input.size() * 4, hipMemcpyHostToDevice),
          "input");
      if (qfn_mmq_quantize_q8_1(dx, dq, 1, cols, nullptr) ||
          qfn_mmq_q8_0_dense_vec_preq(dw, nullptr, dq, dy, rows, 1, cols,
                                      nullptr) ||
          qfn_mmq_q8_0_vec1_plain_preq(dw, dq, dr, rows, cols, nullptr))
        throw std::runtime_error("read-ahead Q8 launch failed");
      CheckHip(hipDeviceSynchronize(), "read-ahead Q8");
      std::vector<float> got(rows), ref(rows);
      CheckHip(hipMemcpy(got.data(), dy, rows * 4, hipMemcpyDeviceToHost),
               "ahead out");
      CheckHip(hipMemcpy(ref.data(), dr, rows * 4, hipMemcpyDeviceToHost),
               "ahead ref");
      if (std::memcmp(got.data(), ref.data(), rows * 4) != 0)
        throw std::runtime_error(
            "read-ahead Q8 GEMV differs from the plain "
            "kernel: K=" +
            std::to_string(cols) + " rows=" + std::to_string(rows));
      for (void* p : {dw, dq, static_cast<void*>(dx), static_cast<void*>(dy),
                      static_cast<void*>(dr)})
        CheckHip(hipFree(p), "ahead free");
    }
  }
}

void CheckMtpOutputHead(float input_scale) {
  constexpr int rows = 65, cols = 2560, blocks = cols / 32;
  auto weights = MakeWeights(rows, cols, 73);
  std::vector<float> input(cols), output(rows + 8, -1234567.0F);
  std::uint32_t seed = 31;
  for (auto& value : input)
    value = Uniform(&seed, 2.0F * input_scale);
  std::vector<std::uint8_t> quantized(qfn_mmq_q8_1_bytes(1, cols));
  void *dw = nullptr, *dq = nullptr;
  float *dx = nullptr, *dy = nullptr;
  CheckHip(hipMalloc(&dw, weights.blocks.size()), "MTP Q8 weights");
  CheckHip(hipMalloc(&dq, quantized.size()), "MTP Q8 input");
  CheckHip(hipMalloc(&dx, input.size() * 4), "MTP input");
  CheckHip(hipMalloc(&dy, output.size() * 4), "MTP output");
  CheckHip(hipMemcpy(dw, weights.blocks.data(), weights.blocks.size(),
                     hipMemcpyHostToDevice),
           "weights");
  CheckHip(hipMemcpy(dx, input.data(), input.size() * 4, hipMemcpyHostToDevice),
           "input");
  CheckHip(
      hipMemcpy(dy, output.data(), output.size() * 4, hipMemcpyHostToDevice),
      "guards");
  if (qfn_mmq_quantize_q8_1(dx, dq, 1, cols, nullptr))
    throw std::runtime_error("MTP input quantization failed");
  hipStream_t stream;
  hipGraph_t graph;
  hipGraphExec_t replay;
  CheckHip(hipStreamCreate(&stream), "MTP stream");
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
           "MTP capture");
  if (qfn_mmq_q8_0_dense_vec_preq(dw, nullptr, dq, dy + 4, rows, 1, cols,
                                  stream))
    throw std::runtime_error("MTP Q8 head launch failed");
  CheckHip(hipStreamEndCapture(stream, &graph), "MTP capture end");
  CheckHip(hipGraphInstantiate(&replay, graph, nullptr, nullptr, 0),
           "MTP graph");
  std::vector<float> first;
  for (unsigned repetition = 0; repetition < 2; ++repetition) {
    CheckHip(hipGraphLaunch(replay, stream), "MTP replay");
    CheckHip(hipStreamSynchronize(stream), "MTP wait");
    CheckHip(
        hipMemcpy(output.data(), dy, output.size() * 4, hipMemcpyDeviceToHost),
        "MTP output");
    if (repetition == 0)
      first = output;
    else if (output != first)
      throw std::runtime_error("MTP Q8 replay changed");
  }
  CheckHip(
      hipMemcpy(quantized.data(), dq, quantized.size(), hipMemcpyDeviceToHost),
      "MTP quantized input");
  for (int i = 0; i < rows + 8; ++i)
    if ((i < 4 || i >= rows + 4) && output[i] != -1234567.0F)
      throw std::runtime_error("MTP Q8 output guard changed");
  for (int row = 0; row < rows; ++row) {
    double expected = 0;
    for (int b = 0; b < blocks; ++b) {
      const auto* w = weights.blocks.data() + (row * blocks + b) * 34;
      const auto* x = quantized.data() + b * 36;
      __half wd, xd;
      std::memcpy(&wd, w, 2);
      std::memcpy(&xd, x, 2);
      int dot = 0;
      for (int i = 0; i < 32; ++i)
        dot += static_cast<std::int8_t>(w[2 + i]) *
               static_cast<std::int8_t>(x[4 + i]);
      expected += double(__half2float(wd)) * __half2float(xd) * dot;
    }
    if (!std::isfinite(output[row + 4]) ||
        std::abs(output[row + 4] - expected) > 0.001 * input_scale)
      throw std::runtime_error("MTP Q8 projection differs from F64 dot oracle");
  }
  CheckHip(hipGraphExecDestroy(replay), "MTP graph free");
  CheckHip(hipGraphDestroy(graph), "MTP source graph free");
  CheckHip(hipStreamDestroy(stream), "MTP stream free");
  for (void* p : {dw, dq, static_cast<void*>(dx), static_cast<void*>(dy)})
    CheckHip(hipFree(p), "MTP free");
}

void CheckHcDownSilu() {
  constexpr unsigned m = 320, k = 10240, total_rows = 65;
  const auto same = [](const float* expected, const float* actual,
                       std::size_t count, const std::string& label) {
    const auto ordered = [](std::uint32_t bits) {
      return bits & 0x80000000U ? ~bits : bits | 0x80000000U;
    };
    for (std::size_t i = 0; i < count; ++i) {
      const auto a = std::bit_cast<std::uint32_t>(expected[i]);
      const auto b = std::bit_cast<std::uint32_t>(actual[i]);
      if (a == b)
        continue;
      const auto ao = ordered(a), bo = ordered(b);
      std::cerr << label << " first row=" << i / m << " col=" << i % m
                << " expected=" << expected[i] << " actual=" << actual[i]
                << " bits=0x" << std::hex << a << "/0x" << b << std::dec
                << " ulps=" << (ao > bo ? ao - bo : bo - ao) << '\n';
      throw std::runtime_error(label + " differs bitwise");
    }
  };
  std::uint32_t seed = 0xF316320U;
  std::vector<__half> weights(std::size_t{m} * k);
  for (auto& value : weights)
    value = __float2half(Uniform(&seed, 0.125F));
  // One fixed history is reused across every width, chunk and graph replay.
  std::vector<float> history(std::size_t{total_rows} * k);
  for (auto& value : history)
    value = Uniform(&seed, 1.0F);
  // Signed zeros and subnormals on both operands, spread over every step of
  // a lane's pass (the deep decode launch keeps more steps in flight).
  for (std::size_t i = 0; i < history.size(); i += 997)
    history[i] = i % 3 == 0 ? -0.0F : (i % 3 == 1 ? 1.0e-39F : -2.5e-41F);
  for (std::size_t i = 0; i < weights.size(); i += 1009)
    weights[i] = __float2half(i % 2 == 0 ? -0.0F : 3.0e-6F);
  void* dw = nullptr;
  CheckHip(hipMalloc(&dw, weights.size() * sizeof(__half)), "HC F16 weights");
  CheckHip(hipMemcpy(dw, weights.data(), weights.size() * sizeof(__half),
                     hipMemcpyHostToDevice),
           "HC F16 upload");
  for (const float scale : {1.7F, 0.0001F}) {
    auto input = history;
    for (auto& value : input)
      value *= scale;
    float *all_x = nullptr, *all_y = nullptr;
    CheckHip(hipMalloc(&all_x, input.size() * sizeof(float)), "HC history");
    CheckHip(hipMalloc(&all_y, total_rows * m * sizeof(float)), "HC scalar");
    CheckHip(hipMemcpy(all_x, input.data(), input.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "HC history upload");
    // 66b2d89c's fixed plain-operand arithmetic is the baseline, independently
    // of the fused entry point and of the requested batch width.
    for (unsigned row = 0; row < total_rows; ++row)
      q::SmallGemmStable(dw, q::WeightType::kF16, all_x + row * k,
                         all_y + row * m, 1, m, k, nullptr);
    q::SiluScale(all_y, 0.25F, total_rows * m, nullptr);
    std::vector<float> scalar(total_rows * m);
    CheckHip(hipMemcpy(scalar.data(), all_y, scalar.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "HC scalar download");
    for (const unsigned rows : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 16U, 31U,
                                32U, 33U, 63U, 64U, 65U}) {
      const std::size_t count = std::size_t{rows} * m;
      float *dx = nullptr, *reference = nullptr, *fused = nullptr;
      // Each input allocation ends exactly at this width's final row.
      CheckHip(hipMalloc(&dx, std::size_t{rows} * k * sizeof(float)),
               "HC input");
      CheckHip(hipMalloc(&reference, count * sizeof(float)), "HC reference");
      CheckHip(hipMalloc(&fused, (count + 8) * sizeof(float)), "HC fused");
      CheckHip(
          hipMemcpy(dx, input.data(), std::size_t{rows} * k * sizeof(float),
                    hipMemcpyHostToDevice),
          "HC input upload");
      q::SmallGemmStable(dw, q::WeightType::kF16, dx, reference, rows, m, k,
                         nullptr);
      q::SiluScale(reference, 0.25F, count, nullptr);
      std::vector<float> expected(count), actual(count + 8);
      CheckHip(hipMemcpy(expected.data(), reference, count * sizeof(float),
                         hipMemcpyDeviceToHost),
               "HC reference download");
      same(scalar.data(), expected.data(), count,
           "HC stable baseline width=" + std::to_string(rows));
      // Prefill uses the row-tiled stable GEMM followed by the existing
      // separate SiLU. Check the current fused decode epilogue's exact
      // store boundary below against this same scalar baseline.
      gufo::hip::LaunchPlainPrefillStable(gufo::core::GgmlType::kF16, dw, dx,
                                          reference, rows, m, k, nullptr);
      q::SiluScale(reference, 0.25F, count, nullptr);
      CheckHip(hipMemcpy(expected.data(), reference, count * sizeof(float),
                         hipMemcpyDeviceToHost),
               "HC tiled prefill download");
      same(scalar.data(), expected.data(), count,
           "HC tiled prefill/SiLU width=" + std::to_string(rows));
      hipStream_t stream = nullptr;
      hipGraph_t graph = nullptr;
      hipGraphExec_t replay = nullptr;
      CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
               "HC stream");
      CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal),
               "HC capture");
      q::HcDownSiluF16(dw, dx, fused, rows, stream, m, k);
      CheckHip(hipStreamEndCapture(stream, &graph), "HC capture end");
      CheckHip(hipGraphInstantiate(&replay, graph, nullptr, nullptr, 0),
               "HC instantiate");
      for (unsigned pass = 0; pass < 2; ++pass) {
        // The graph uses a nonblocking stream, so a default-stream memset
        // can race its GEMM and overwrite totals before the separate SiLU.
        CheckHip(
            hipMemsetAsync(fused, 0xA5, (count + 8) * sizeof(float), stream),
            "HC guard");
        CheckHip(hipGraphLaunch(replay, stream), "HC replay");
        CheckHip(hipStreamSynchronize(stream), "HC ready");
        CheckHip(hipMemcpy(actual.data(), fused, actual.size() * sizeof(float),
                           hipMemcpyDeviceToHost),
                 "HC fused download");
        same(scalar.data(), actual.data(), count,
             "HC entry point width=" + std::to_string(rows));
        for (std::size_t i = count; i < actual.size(); ++i)
          if (std::bit_cast<std::uint32_t>(actual[i]) != 0xA5A5A5A5U)
            throw std::runtime_error("HC F16 fusion overwrote guard");
      }
      CheckHip(hipGraphExecDestroy(replay), "HC replay free");
      CheckHip(hipGraphDestroy(graph), "HC graph free");
      CheckHip(hipStreamDestroy(stream), "HC stream free");
      for (auto* pointer : {dx, reference, fused})
        CheckHip(hipFree(pointer), "HC buffer free");
    }
    for (unsigned chunk : {1U, 3U, 8U, 9U, 32U, 33U, 64U}) {
      CheckHip(hipMemset(all_y, 0xA5, scalar.size() * sizeof(float)),
               "HC chunk poison");
      for (unsigned first = 0; first < total_rows; first += chunk)
        q::HcDownSiluF16(dw, all_x + first * k, all_y + first * m,
                         std::min(chunk, total_rows - first), nullptr, m, k);
      std::vector<float> actual(scalar.size());
      CheckHip(hipMemcpy(actual.data(), all_y, actual.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "HC chunk download");
      same(scalar.data(), actual.data(), scalar.size(),
           "HC entry point chunk=" + std::to_string(chunk));
    }
    // Retain the independent numerical oracle, including unsaturated inputs.
    for (unsigned token = 0; token < total_rows; ++token)
      for (const unsigned out : {0U, m - 1}) {
        double dot = 0;
        for (unsigned col = 0; col < k; ++col)
          dot += double(__half2float(weights[std::size_t{out} * k + col])) *
                 input[std::size_t{token} * k + col];
        const double x = dot * 0.25;
        const double oracle = x / (1.0 + std::exp(-x));
        if (!std::isfinite(scalar[token * m + out]) ||
            std::abs(scalar[token * m + out] - oracle) >
                2e-5 * (scale + std::abs(oracle)))
          throw std::runtime_error("HC F16 differs from F64 oracle");
      }
    CheckHip(hipFree(all_y), "HC scalar free");
    CheckHip(hipFree(all_x), "HC history free");
  }
  CheckHip(hipFree(dw), "HC weights free");
  std::cout << "HC F16 down/SiLU stable scalar/batch/chunk/graph bits, widths "
               "through 65\n";
}

/// QuantizeHalfQ8_0 (the resident HC Q8_0 weight copies) must produce the
/// host reference's IEEE codes: d = amax / 127, id = 1 / d, roundf(v * id).
/// One block per positive finite half amax, with -amax, amax / 2 (the
/// former build-dependent tie neighbourhood), subnormal and random values.
void CheckQuantizeHalfQ8_0() {
  std::vector<__half> x;
  std::uint32_t state = 0x51A7E0U;
  for (std::uint16_t bits = 1; bits < 0x7C00; ++bits) {
    const float amax = __half2float(std::bit_cast<__half>(bits));
    for (int j = 0; j < 32; ++j) {
      float v = amax * Uniform(&state, 1.0F);
      if (j == 0)
        v = amax;
      else if (j == 1)
        v = -amax;
      else if (j < 6)
        v = (j % 2 ? -0.5F : 0.5F) * amax;
      else if (j == 6)
        v = -0.0F;
      x.push_back(__float2half_rn(v));
    }
  }
  x.resize(x.size() + 32, __float2half_rn(0.0F));  // all-zero block
  const std::size_t blocks = x.size() / 32;
  void* d_x = nullptr;
  void* d_q = nullptr;
  CheckHip(hipMalloc(&d_x, x.size() * sizeof(__half)), "Q8_0 input");
  CheckHip(hipMalloc(&d_q, blocks * 34), "Q8_0 output");
  CheckHip(hipMemcpy(d_x, x.data(), x.size() * sizeof(__half),
                     hipMemcpyHostToDevice),
           "Q8_0 upload");
  q::QuantizeHalfQ8_0(d_x, d_q, x.size(), nullptr);
  std::vector<std::uint8_t> got(blocks * 34);
  CheckHip(hipMemcpy(got.data(), d_q, got.size(), hipMemcpyDeviceToHost),
           "Q8_0 download");
  (void)hipFree(d_x);
  (void)hipFree(d_q);
  std::size_t mismatches = 0;
  for (std::size_t b = 0; b < blocks; ++b) {
    float amax = 0.0F;
    for (int j = 0; j < 32; ++j)
      amax = std::max(amax, std::fabs(__half2float(x[b * 32 + j])));
    volatile float d = amax / 127.0F;
    volatile float id = d != 0.0F ? 1.0F / d : 0.0F;
    const __half dh = __float2half_rn(d);
    std::uint8_t expected[34];
    std::memcpy(expected, &dh, 2);
    for (int j = 0; j < 32; ++j) {
      volatile float product = __half2float(x[b * 32 + j]) * id;
      expected[2 + j] = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(std::round(product)));
    }
    mismatches += std::memcmp(expected, got.data() + b * 34, 34) != 0;
  }
  if (mismatches != 0)
    throw std::runtime_error(
        "Q8_0 quantizer differs from the IEEE host "
        "reference in " +
        std::to_string(mismatches) + " blocks");
  std::cout << "Q8_0 quantizer: IEEE host codes for " << blocks << " blocks\n";
}

/// HcUpF16Gemm stores exactly the F16 rounding of DenseF16Gemm's FP32
/// output (same tiles and K order) at every token tier of the HC up shape,
/// and the vec4 mix epilogue over those F16 gates equals the FP32-gate
/// epilogue fed the same widened values.
void CheckHcUpHalfGate() {
  constexpr std::size_t m = 10240, k = 320, hidden = 2560;
  const auto weights = MakeWeights(m, k, 0x4C0FFEEU, false);
  void* d_w = nullptr;
  CheckHip(hipMalloc(&d_w, weights.blocks.size() + 4096), "up weights");
  CheckHip(hipMemcpy(d_w, weights.blocks.data(), weights.blocks.size(),
                     hipMemcpyHostToDevice),
           "up weight upload");
  for (const std::size_t batch : {7U, 95U, 96U, 333U, 1025U}) {
    std::uint32_t seed = 0x600DU + static_cast<std::uint32_t>(batch);
    std::vector<__half> x(batch * k);
    for (auto& v : x)
      v = __float2half(Uniform(&seed, 0.5F));
    std::vector<float> xn(batch * m);
    for (auto& v : xn)
      v = Uniform(&seed, 2.0F);
    __half *d_x = nullptr, *d_gate_h = nullptr;
    float *d_gate = nullptr, *d_xn = nullptr, *d_widened = nullptr,
          *d_mixed_a = nullptr, *d_mixed_b = nullptr;
    CheckHip(hipMalloc(&d_x, x.size() * sizeof(__half)), "up input");
    CheckHip(hipMalloc(&d_gate_h, batch * m * sizeof(__half)), "F16 gate");
    CheckHip(hipMalloc(&d_gate, batch * m * sizeof(float)), "F32 gate");
    CheckHip(hipMalloc(&d_widened, batch * m * sizeof(float)), "widened");
    CheckHip(hipMalloc(&d_xn, batch * m * sizeof(float)), "norm rows");
    CheckHip(hipMalloc(&d_mixed_a, batch * hidden * sizeof(float)), "mix a");
    CheckHip(hipMalloc(&d_mixed_b, batch * hidden * sizeof(float)), "mix b");
    CheckHip(hipMemcpy(d_x, x.data(), x.size() * sizeof(__half),
                       hipMemcpyHostToDevice),
             "up input upload");
    CheckHip(hipMemcpy(d_xn, xn.data(), xn.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "norm upload");
    if (!q::DenseF16Gemm(d_w, d_x, d_gate, batch, m, k, nullptr) ||
        !q::HcUpF16Gemm(d_w, d_x, d_gate_h, batch, m, k, nullptr))
      throw std::runtime_error("HC up GEMM rejected the shape");
    std::vector<float> gate(batch * m);
    std::vector<__half> gate_h(batch * m);
    CheckHip(hipMemcpy(gate.data(), d_gate, gate.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "F32 gate download");
    CheckHip(hipMemcpy(gate_h.data(), d_gate_h, gate_h.size() * sizeof(__half),
                       hipMemcpyDeviceToHost),
             "F16 gate download");
    std::vector<float> widened(batch * m);
    for (std::size_t i = 0; i < gate.size(); ++i) {
      const __half expected = __float2half_rn(gate[i]);
      if (std::memcmp(&expected, &gate_h[i], sizeof(__half)) != 0)
        throw std::runtime_error("F16 HC gate differs from rounded FP32");
      widened[i] = __half2float(gate_h[i]);
    }
    CheckHip(hipMemcpy(d_widened, widened.data(), widened.size() * 4,
                       hipMemcpyHostToDevice),
             "widened upload");
    q::HcMixEpilogueVec4(d_xn, d_widened, nullptr, d_mixed_a, nullptr,
                         static_cast<std::uint32_t>(batch), hidden, 4, nullptr);
    q::HcMixEpilogueVec4(d_xn, nullptr, nullptr, d_mixed_b, nullptr,
                         static_cast<std::uint32_t>(batch), hidden, 4, nullptr,
                         nullptr, d_gate_h);
    std::vector<float> a(batch * hidden), b(batch * hidden);
    CheckHip(
        hipMemcpy(a.data(), d_mixed_a, a.size() * 4, hipMemcpyDeviceToHost),
        "mix a download");
    CheckHip(
        hipMemcpy(b.data(), d_mixed_b, b.size() * 4, hipMemcpyDeviceToHost),
        "mix b download");
    if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0)
      throw std::runtime_error("F16-gate mix epilogue differs");
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_gate_h),
                    static_cast<void*>(d_gate), static_cast<void*>(d_widened),
                    static_cast<void*>(d_xn), static_cast<void*>(d_mixed_a),
                    static_cast<void*>(d_mixed_b)})
      (void)hipFree(p);
  }
  (void)hipFree(d_w);
  std::cout << "HC up F16 gate: rounded FP32 rows and epilogue bits\n";
}

// The grouped raster order (GroupedRasterTile, upstream #933) of a pass over
// 4,096 rows changes only which block computes which tile: every row of a
// wide W8A8 or F16 projection must equal the same row of a 1,031- or
// 4,096-row pass (the narrow pass widths, which keep the wide pass's tile
// plan), including rows on either side of a launch-group edge.
void CheckRasterPassWidths(std::size_t m, std::size_t k, std::size_t wide,
                           std::uint32_t seed) {
  const Q8Weights w = MakeWeights(m, k, seed, false);
  std::vector<float> x(wide * k);
  std::uint32_t state = seed ^ 0x9A55U;
  for (float& v : x)
    v = Uniform(&state, 2.0F);
  void* d_w = nullptr;
  float* d_x = nullptr;
  void* d_tiled = nullptr;
  float* d_wide = nullptr;
  float* d_short = nullptr;
  __half* d_half = nullptr;
  CheckHip(hipMalloc(&d_w, w.blocks.size() + 4096), "width weights");
  CheckHip(hipMalloc(&d_x, x.size() * 4), "width input");
  CheckHip(hipMalloc(&d_tiled, q::Q8TiledBytes(wide, k)), "width tiles");
  CheckHip(hipMalloc(&d_wide, wide * m * 4), "width wide output");
  CheckHip(hipMalloc(&d_short, wide * m * 4), "width short output");
  CheckHip(hipMalloc(&d_half, wide * k * sizeof(__half)), "width F16 input");
  CheckHip(
      hipMemcpy(d_w, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
      "width weight upload");
  CheckHip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice),
           "width input upload");
  q::QuantizeQ8Tiled(d_x, d_tiled, wide, k, nullptr);
  if (!q::W8A8Gemm(d_w, d_tiled, d_wide, wide, m, k, nullptr))
    throw std::runtime_error("W8A8 wide pass rejected");
  std::vector<float> reference(wide * m);
  CheckHip(hipMemcpy(reference.data(), d_wide, reference.size() * 4,
                     hipMemcpyDeviceToHost),
           "width wide download");
  q::NarrowActivations(d_x, d_half, false, wide * k, nullptr);
  if (!q::DenseF16Gemm(d_w, d_half, d_wide, wide, m, k, nullptr))
    throw std::runtime_error("F16 wide pass rejected");
  std::vector<float> reference_f16(wide * m);
  CheckHip(hipMemcpy(reference_f16.data(), d_wide, reference_f16.size() * 4,
                     hipMemcpyDeviceToHost),
           "width F16 wide download");
  // Rows ending each 4,096-row launch group and starting the next, too.
  const std::size_t group = 4096;
  const std::size_t across = wide > group + 48 ? group - 48 : 0;
  std::size_t failures = 0;
  for (const bool f16 : {false, true}) {
    const auto& expected = f16 ? reference_f16 : reference;
    for (const std::size_t rows : {std::size_t{1031}, std::size_t{4096}}) {
      if (rows > wide)
        continue;
      for (const std::size_t first :
           {std::size_t{0}, (wide - rows) / 2, std::min(across, wide - rows),
            wide - rows}) {
        if (f16) {
          if (!q::DenseF16Gemm(d_w, d_half + first * k, d_short, rows, m, k,
                               nullptr))
            throw std::runtime_error("F16 short pass rejected");
        } else {
          q::QuantizeQ8Tiled(d_x + first * k, d_tiled, rows, k, nullptr);
          if (!q::W8A8Gemm(d_w, d_tiled, d_short, rows, m, k, nullptr))
            throw std::runtime_error("W8A8 short pass rejected");
        }
        std::vector<float> actual(rows * m);
        CheckHip(hipMemcpy(actual.data(), d_short, actual.size() * 4,
                           hipMemcpyDeviceToHost),
                 "width short download");
        std::size_t differ = 0;
        for (std::size_t r = 0; r < rows; ++r)
          differ += std::memcmp(actual.data() + r * m,
                                expected.data() + (first + r) * m, m * 4) != 0;
        if (differ != 0) {
          std::cout << (f16 ? "F16" : "W8A8") << " m=" << m << " k=" << k
                    << ": " << differ << " of " << rows << " rows from "
                    << first << " differ from the " << wide << "-row pass\n";
        }
        failures += differ;
      }
    }
  }
  (void)hipFree(d_w);
  (void)hipFree(d_x);
  (void)hipFree(d_half);
  (void)hipFree(d_tiled);
  (void)hipFree(d_wide);
  (void)hipFree(d_short);
  if (failures != 0)
    throw std::runtime_error("projection rows depend on the pass width");
  std::cout << "W8A8/F16 m=" << m << " k=" << k << " pass widths against "
            << wide << " rows: exact\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--stable-grouped") {
      CheckStableGroupedProjections();
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--hc-down-f16") {
      CheckHcDownSilu();
      return 0;
    }
    CheckHip(q::LoadCodeObjects({.exl3_weights = true,
                                 .wmma_prefill_heads16 = true,
                                 .dense_gemm_qwen4 = true,
                                 .routed_down_q5k = true,
                                 .hc_mixer_hidden2048 = true}),
             "load the kernel code objects");
    if (qfn_mmq_init(0) != 0)
      throw std::runtime_error("prepare quantized decode projections");
    CheckRoutedQ8Placement();
    CheckQuantizeHalfQ8_0();
    CheckHcUpHalfGate();
    CheckStableGroupedProjections();
    CheckDenseAcrossStreams();
    CheckArenaGrowth();
    CheckArenaGraphReplay();
    CheckSmallProjection(q::WeightType::kF32, 513, 2560);
    CheckSmallProjection(q::WeightType::kF32, 96, 2560);
    CheckSmallProjection(q::WeightType::kBF16, 129, 2560);
    CheckSmallProjection(q::WeightType::kF16, 513, 2560);
    CheckSmallProjection(q::WeightType::kF16, 96, 2560);
    CheckSmallProjection(q::WeightType::kBF16, 128, 2560);
    CheckSmallProjection(q::WeightType::kBF16, 512, 2560);
    CheckSmallProjection(q::WeightType::kF16, 7, 131);
    CheckDecodeGrouping(64, 2560);
    CheckDecodeGrouping(320, 10240);
    CheckDecodeGrouping(1024, 2560, 256);
    CheckDecodeGrouping(10240, 320, 256);
    CheckDecodeGrouping(2561, 2560, 64);
    CheckDecodeGrouping(12289, 2560);
    CheckDecodeGrouping(65537, 2560);
    CheckQ8AheadRoutes();
    CheckMtpOutputHead(1.0F);
    // Small activations must retain products below F16's normal range.
    CheckMtpOutputHead(0.0001F);
    CheckW8A8Tail(320, 10240, 0x7A1320U);
    CheckW8A8Tail(640, 2560, 0x7A1640U);
    // Wide lone-prompt passes span several 4,096-row launch groups.
    CheckRasterPassWidths(320, 10240, 9001, 0x5C0320U);
    CheckRasterPassWidths(640, 2560, 9001, 0x5C0640U);
    CheckRasterPassWidths(2560, 6144, 9001, 0x5C6144U);
    CheckRasterPassWidths(16384, 2560, 9001, 0x5C4000U);
    bool ok = true;
    // Ragged batch and rows against the 128-wide macro tiles, the 64-token
    // tile below 96, and the model's ssm_out / shexp_down widths.
    ok = Run(100, 320, 2560, 0x1234ABCDU) < 1e-2 && ok;
    ok = Run(37, 640, 2560, 0x0BADF00DU) < 1e-2 && ok;
    ok = Run(200, 200, 6144, 0xDEADBEEFU) < 1e-2 && ok;
    ok = Run(1025, 2560, 6144, 0x51A17U, 2) < 1e-2 && ok;
    ok = Run(2049, 2560, 6144, 0x25606144U, 2) < 1e-2 && ok;
    // Wide SSM projection: two K blocks per stage, with a partial token tile.
    ok = Run(2049, 16384, 2560, 0x16384256U, 2) < 1e-2 && ok;
    ok = Run(2049, 13312, 2560, 0x13312256U, 2) < 1e-2 && ok;
    // Every prefill pass wider than a vector batch fuses these projections:
    // one partial 32-token tile, a ragged 128-token tile and a mid-size pass.
    for (const std::size_t batch : {9U, 33U, 470U}) {
      const auto seed = static_cast<std::uint32_t>(batch);
      ok = Run(batch, 16384, 2560, 0x16384000U + seed, 2) < 1e-2 && ok;
      ok = Run(batch, 13312, 2560, 0x13312000U + seed, 2) < 1e-2 && ok;
    }
    // HC up: the grouped grid, including the last partial token tile.
    ok = Run(2049, 10240, 320, 0x8A8A320U, 2) < 1e-2 && ok;
    // HC down fusion: its first supported batch and a partial final tile.
    ok = Run(96, 320, 10240, 0x320A96U, 2) < 1e-2 && ok;
    ok = Run(2049, 320, 10240, 0x320A2049U, 2) < 1e-2 && ok;
    // The fused projections over three launch groups and a partial tile.
    ok = Run(9001, 16384, 2560, 0x16389001U, 2) < 1e-2 && ok;
    ok = Run(9001, 13312, 2560, 0x13319001U, 2) < 1e-2 && ok;
    ok = Run(9001, 10240, 320, 0x8A89001U, 2) < 1e-2 && ok;
    ok = Run(9001, 320, 10240, 0x3209001U, 2) < 1e-2 && ok;
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
