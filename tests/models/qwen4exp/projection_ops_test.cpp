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

#include "src/families/qwen/vision/device_input.hpp"
#include "src/kernels/rocm/gemm/fp32_projection.hpp"
#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/rope_scaling.hpp"
#include "tests/models/qwen4exp/dense_epilogue_reference.hpp"
#include "tests/models/qwen4exp/q8_projection_reference.hpp"

namespace ggml = gufo::hip::ggml;
namespace de = gufo::tests::dense_epilogue;
namespace q = gufo::models::qwen4exp::rocm;
namespace {
using gufo::tests::q8_projection::CheckRows;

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
  const de::Gdn cpu(
      kh, vh, d, reference, download(ab, std::size_t(batch) * 2 * vh),
      download(conv_w, channels * 4), download(a, vh), download(dt, vh),
      download(norm, d), history, initial_state);
  const auto check_consumer = [&] {
    de::Check<float>(cpu.history, download(conv_state, history.size()),
                     "SSM history");
    de::Check<float>(cpu.state, download(state, state_count),
                     "SSM recurrent state");
    de::Check<float>(cpu.out, download(out, out_count), "SSM output");
  };
  de::Check<float>(cpu.convolved, download(scratch, conv_count),
                   "standalone convolution");
  check_consumer();
  hipStream_t main_stream = nullptr;
  CheckHip(hipStreamCreateWithFlags(&main_stream, hipStreamNonBlocking),
           "main stream");
  for (int replay = 0; replay < 3; ++replay) {
    upload(conv_state, history);
    upload(state, initial_state);
    CheckHip(hipMemset(fused, 0xFF, (reference.size() + 8) * sizeof(float)),
             "poison fused projection");
    CheckHip(hipMemset(scratch, 0xFF, conv_count * sizeof(float)),
             "poison fused convolution");
    // The poison and uploads ran on the legacy stream, which does not order
    // the non-blocking stream of replay 2.
    CheckHip(hipDeviceSynchronize(), "SSM inputs");
    if (!q::DenseF16SsmGemm(w, x, conv_w, conv_state, fused, scratch, batch, m,
                            k, channels, 4,
                            replay == 2 ? main_stream : nullptr)) {
      throw std::runtime_error("SSM projection rejected the shape");
    }
    CheckHip(hipDeviceSynchronize(), "SSM projection");
    const auto projected = download(fused, reference.size() + 8);
    for (std::size_t t = 0; t < batch; ++t) {
      const std::size_t first = t + 3 >= batch ? 0 : channels;
      de::Check<float>(std::span(reference).subspan(t * m + first, m - first),
                       std::span(projected).subspan(t * m + first, m - first),
                       "SSM raw rows");
    }
    for (std::size_t i = reference.size(); i < projected.size(); ++i) {
      if (std::bit_cast<std::uint32_t>(projected[i]) != 0xFFFFFFFFU) {
        throw std::runtime_error("SSM projection overwrote its guard");
      }
    }
    consume(fused, true);
    de::Check<float>(cpu.convolved, download(scratch, conv_count),
                     "fused convolution");
    check_consumer();
  }
  CheckHip(hipStreamDestroy(main_stream), "main stream");
  // A rejected geometry must not touch any pointer.
  if (q::DenseF16SsmGemm(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                         0, m, k, channels, 4, nullptr) ||
      q::DenseF16SsmGemm(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                         batch, m, k, channels, 3, nullptr)) {
    throw std::runtime_error("SSM projection accepted an unsupported shape");
  }
  std::cout << "fused SSM convolution, output and state checked against CPU\n";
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
  std::vector<float> host_projection(std::size_t(batch) * 13312);
  CheckHip(hipMemcpy(host_projection.data(), projected,
                     host_projection.size() * 4, hipMemcpyDeviceToHost),
           "stacked QKV download");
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
      const auto check = [&]<class T>(const void* source) {
        const auto begin = 8 + (i < 2 ? 0 : std::size_t(start) * 512);
        const auto count = std::size_t(batch) * (i < 2 ? 6144 : 512);
        std::vector<T> data(bytes / sizeof(T));
        CheckHip(hipMemcpy(data.data(), source, bytes, hipMemcpyDeviceToHost),
                 "QKV download");
        auto guard = std::as_bytes(std::span(data));
        const auto poison = [](std::byte v) { return v == std::byte{0xA5}; };
        if (!std::ranges::all_of(guard.first(begin * sizeof(T)), poison) ||
            !std::ranges::all_of(guard.subspan((begin + count) * sizeof(T)),
                                 poison))
          throw std::runtime_error(
              "QKV epilogue changed cache or output guards");
        de::Attention<T>(host_projection, gamma,
                         std::span(data).subspan(begin, count), i, 24, 2, start,
                         yarn);
      };
      for (const auto* src : {expected[i], actual[i]}) {
        if (i < 2)
          check.template operator()<float>(src);
        else
          check.template operator()<__half>(src);
      }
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
            << " vs CPU head norm and RoPE, including replay\n";
}

void CheckHcDownProjection(const void* w, void* tiled,
                           std::span<const std::uint8_t> weights,
                           std::span<const float> input, float* device_input,
                           std::uint32_t batch) {
  const std::size_t count = std::size_t(batch) * 320;
  __half* output = nullptr;
  CheckHip(hipMalloc(&output, (count + 16) * sizeof(__half)), "HC output");
  std::vector<__half> actual(count + 16);
  std::vector<float> replay_input(input.begin(), input.end());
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
    if (repetition) {
      for (auto& v : replay_input)
        v = -v;
      CheckHip(
          hipMemcpyAsync(device_input, replay_input.data(), input.size_bytes(),
                         hipMemcpyHostToDevice, stream),
          "HC replay input");
      q::QuantizeQ8Tiled(device_input, tiled, batch, 10240, stream);
    }
    CheckHip(
        hipMemsetAsync(output, 0xA5, actual.size() * sizeof(__half), stream),
        "HC output guards");
    CheckHip(hipMemsetAsync(output + 8, 0xFF, count * sizeof(__half), stream),
             "HC output poison");
    CheckHip(hipGraphLaunch(replay, stream), "HC replay");
    CheckHip(
        hipMemcpyAsync(actual.data(), output, actual.size() * sizeof(__half),
                       hipMemcpyDeviceToHost, stream),
        "HC download");
    CheckHip(hipStreamSynchronize(stream), "HC wait");
    for (std::size_t i = 0; i < 8; ++i)
      for (auto offset : {i, count + 8 + i})
        if (std::bit_cast<std::uint16_t>(actual[offset]) != 0xA5A5U)
          throw std::runtime_error("fused HC down wrote a guard");
    auto live = std::span(actual).subspan(8, count);
    CheckRows<__half>(weights, replay_input, live, live, 320, 10240,
                      "HC down replay", true);
  }
  CheckHip(hipMemcpy(device_input, input.data(), input.size_bytes(),
                     hipMemcpyHostToDevice),
           "restore HC input");
  q::QuantizeQ8Tiled(device_input, tiled, batch, 10240, nullptr);
  if (q::HcDownF16Gemm(w, tiled, output + 8, 95, nullptr, 320, 10240))
    throw std::runtime_error("fused HC down accepted a short batch");
  CheckHip(hipGraphExecDestroy(replay), "HC graph free");
  CheckHip(hipGraphDestroy(graph), "HC graph definition free");
  CheckHip(hipStreamDestroy(stream), "HC stream free");
  CheckHip(hipFree(output), "HC output free");
}

/// A batch a few tokens past a full 128-token tile computes its tail with
/// the split kernel. Exercise it alongside a wider tail on identical inputs.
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
  CheckHip(hipMemset(d_long, 0xFF, kLong * m * 4), "tail output poison");
  CheckHip(hipMemset(d_short, 0xFF, kShort * m * 4), "tail active poison");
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
  CheckRows<float>(w.blocks, x, std::span(a).first(kShort * m),
                   std::span(b).first(kShort * m), m, k, "W8A8 tail");
  CheckRows<float>(w.blocks, std::span(x).subspan(kShort * k),
                   std::span(a).subspan(kShort * m),
                   std::span(a).subspan(kShort * m), m, k,
                   "W8A8 tiled remainder");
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
    CheckHip(hipMemset(h_long, 0xFF, kLong * m * 2), "HC long poison");
    CheckHip(hipMemset(h_short, 0xFF, kLong * m * 2), "HC short poison");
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
    CheckRows<__half>(w.blocks, x, ha, hb, m, k, "HC down tail", true);
    (void)hipFree(h_long);
    (void)hipFree(h_short);
  }

  (void)hipFree(d_w);
  (void)hipFree(d_x);
  (void)hipFree(d_tiled);
  (void)hipFree(d_long);
  (void)hipFree(d_short);
}

void CheckRoutedQ8Placement() {
  constexpr int rows = 64, cols = 512, tokens = 65, experts = 2;
  const auto weights = MakeWeights(rows * experts, cols, 31415);
  constexpr float poison = -1234567.F;
  std::vector<float> input(tokens * cols),
      output(2 * tokens * experts * rows, poison);
  constexpr int slots = tokens * experts;
  std::vector<std::int32_t> ids(2 * slots);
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
      for (int i = 0; i < cols; ++i)
        input[t * cols + i] =
            std::ldexp(input[i], t % 5 - 2) * (t % 2 ? -1.F : 1.F);
    for (int e = 0; e < experts; ++e)
      ids[t * experts + e] = (t + e) % experts;
  }
  ids[3] = -1;
  ids[10] = experts;
  for (int slot = 0; slot < slots; ++slot)
    ids[slot + slots] = (slot % 3 == 0 ? 1 : 0);
  ids[slots + 14] = -1;
  ids[slots + 3] = experts;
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
  CheckHip(hipMemcpy(dy, output.data(), output.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "poison inactive raw slots");

  hipStream_t streams[2]{};
  int* groups = nullptr;
  void* packed = nullptr;
  constexpr unsigned group_size = 2 * slots + experts + 1;
  const auto packed_bytes = q::Q8TiledBytes(tokens, cols);
  CheckHip(hipMalloc(&groups, 2 * group_size * sizeof(int)),
           "routed group metadata");
  CheckHip(hipMalloc(&packed, 2 * packed_bytes), "stream-private Q8 tiles");
  const auto launch = [&](int index) {
    auto* tiles = static_cast<char*>(packed) + index * packed_bytes;
    int *source = groups + index * group_size, *destination = source + slots,
        *offsets = destination + slots;
    const auto* active = di + index * slots;
    auto map = ggml::ExpertRows(tokens, experts, experts, active, false);
    map.source = source;
    map.destination = destination;
    map.offsets = offsets;
    CheckHip(ggml::GroupRows(active, source, destination, offsets, tokens,
                             experts, experts, experts, 1, 1, streams[index]),
             "group Q8 experts");
    CheckHip(ggml::PackTiles(dx, tiles, tokens, cols, streams[index]),
             "pack Q8 tiles");
    if (!ggml::ProjectIndexed(gufo::core::GgmlType::kQ8_0, dw, nullptr, tiles,
                              dy + index * slots * rows, nullptr, rows, cols,
                              map, ggml::Input::kTiledQ8, streams[index]))
      throw std::runtime_error("routed Q8 placement projection failed");
  };
  for (int i = 0; i < 2; ++i) {
    CheckHip(hipStreamCreateWithFlags(&streams[i], hipStreamNonBlocking),
             "routed streams");
    launch(i);
    CheckHip(hipStreamSynchronize(streams[i]), "warm routed stream");
  }
  for (int i = 0; i < 4; ++i) {
    launch(i % 2);
    launch(1 - i % 2);
  }
  for (auto stream : streams) {
    CheckHip(hipStreamSynchronize(stream), "routed Q8 stream completion");

    CheckHip(hipStreamDestroy(stream), "routed Q8 stream destroy");
  }
  CheckHip(hipMemcpy(output.data(), dy, output.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "routed Q8 download");
  for (std::size_t slot = 0; slot < ids.size(); ++slot) {
    const float* x = input.data() + ((slot % slots) / experts) * cols;
    for (int row = 0; row < rows; ++row) {
      const float actual = output[slot * rows + row];
      if (ids[slot] < 0 || ids[slot] >= experts) {
        if (actual != poison)
          throw std::runtime_error("inactive raw expert wrote a row");
        continue;
      }
      const float* w = weights.values.data() + (ids[slot] * rows + row) * cols;
      float reference = 0;
      double magnitude = 0;
      for (int col = 0; col < cols; ++col) {
        reference = std::fma(w[col], x[col], reference);
        magnitude += std::abs(double(w[col]) * x[col]);
      }
      const double roundoff =
          (cols / 32 + 8) * std::numeric_limits<float>::epsilon() * magnitude;
      if (!std::isfinite(actual) || std::abs(actual - reference) > roundoff)
        throw std::runtime_error("routed Q8 placement differs from CPU");
    }
  }

  for (void* p : {dw, static_cast<void*>(dx), static_cast<void*>(dy),
                  static_cast<void*>(di), static_cast<void*>(groups), packed})
    CheckHip(hipFree(p), "routed Q8 free");
}

bool DenseQ8(const void* weights, const float* input, void* tiles, float* out,
             unsigned rows, unsigned tokens, unsigned k, hipStream_t stream) {
  return ggml::PackTiles(input, tiles, tokens, k, stream) == hipSuccess &&
         ggml::ProjectIndexed(gufo::core::GgmlType::kQ8_0, weights, nullptr,
                              tiles, out, nullptr, rows, k,
                              {.pairs = tokens, .zero_invalid = true},
                              ggml::Input::kTiledQ8, stream);
}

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
  void* tiles = nullptr;
  CheckHip(hipMalloc(&d_w, w.blocks.size() + 4096), "hipMalloc");
  CheckHip(hipMalloc(&d_x, x.size() * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_y, 2 * batch * m * 4), "hipMalloc");
  CheckHip(
      hipMemcpy(d_w, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
      "upload");
  CheckHip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice),
           "upload");
  const auto bytes = q::Q8TiledBytes(batch, k);
  CheckHip(hipMalloc(&tiles, 2 * bytes), "stream-private tiles");
  const auto dense = [&](int input, hipStream_t stream) {
    if (!DenseQ8(d_w, d_x + input * batch * k,
                 static_cast<char*>(tiles) + input * bytes,
                 d_y + input * batch * m, static_cast<int>(m),
                 static_cast<int>(batch), static_cast<int>(k), stream))
      throw std::runtime_error("shared dense Q8 failed");
  };
  dense(0, nullptr);
  dense(1, nullptr);
  CheckHip(hipDeviceSynchronize(), "serial dense");
  std::vector<float> expected(2 * batch * m);
  CheckHip(hipMemcpy(expected.data(), d_y, expected.size() * 4,
                     hipMemcpyDeviceToHost),
           "download");
  for (std::size_t i = 0; i < 2; ++i) {
    const auto serial = std::span(expected).subspan(i * batch * m, batch * m);
    CheckRows<float>(w.blocks, std::span(x).subspan(i * batch * k), serial,
                     serial, m, k, "dense stream control");
  }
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
    for (unsigned i = 0; i < 2; ++i)
      CheckRows<float>(w.blocks, std::span(x).subspan(i * batch * k),
                       std::span(actual).subspan(i * batch * m, batch * m),
                       std::span(expected).subspan(i * batch * m, batch * m), m,
                       k, "concurrent stream results");
  }
  for (auto stream : streams) {
    CheckHip(hipStreamDestroy(stream), "stream destroy");
  }
  for (void* p : {d_w, static_cast<void*>(d_x), static_cast<void*>(d_y), tiles})
    CheckHip(hipFree(p), "free");
}

// Reuse the reserved tiles for alternating narrow and wide projections.
void CheckScratchReuse() {
  constexpr std::size_t m = 2560, k = 6144, small = 8, large = 4096;
  const Q8Weights w = MakeWeights(m, k, 0x6A0E1A11U);
  std::vector<float> x(large * k);
  std::uint32_t state = 0x6A0E1A12U;
  for (float& v : x)
    v = Uniform(&state, 2.0F);
  void* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  void* tiles = nullptr;
  CheckHip(hipMalloc(&d_w, w.blocks.size() + 4096), "hipMalloc");
  CheckHip(hipMalloc(&d_x, x.size() * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_y, large * m * 4), "hipMalloc");
  CheckHip(
      hipMemcpy(d_w, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
      "upload");
  CheckHip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice),
           "upload");
  CheckHip(hipMalloc(&tiles, q::Q8TiledBytes(large, k)), "tiles at capacity");
  const auto dense = [&](std::size_t batch, hipStream_t stream) {
    if (!DenseQ8(d_w, d_x, tiles, d_y, static_cast<int>(m),
                 static_cast<int>(batch), static_cast<int>(k), stream))
      throw std::runtime_error("shared dense Q8 failed");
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
    CheckRows<float>(w.blocks, x, want_small, dense(small, stream), m, k,
                     "small dense arena");
    CheckRows<float>(w.blocks, x, want_large, dense(large, stream), m, k,
                     "large dense arena");
  }

  CheckHip(hipStreamDestroy(stream), "stream destroy");
  for (void* p : {d_w, static_cast<void*>(d_x), static_cast<void*>(d_y), tiles})
    CheckHip(hipFree(p), "free");
}

// Captured scratch and output addresses survive a larger eager launch.
void CheckScratchGraphReplay() {
  constexpr std::size_t m = 2560, k = 6144, small = 8, large = 4096;
  const Q8Weights w = MakeWeights(m, k, 0x6A0E1A21U);
  std::vector<float> x(large * k);
  std::uint32_t state = 0x6A0E1A22U;
  for (float& v : x)
    v = Uniform(&state, 2.0F);
  void* d_w = nullptr;
  float* d_x = nullptr;
  float* d_y = nullptr;
  void* tiles = nullptr;
  CheckHip(hipMalloc(&d_w, w.blocks.size() + 4096), "hipMalloc");
  CheckHip(hipMalloc(&d_x, x.size() * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_y, large * m * 4), "hipMalloc");
  CheckHip(
      hipMemcpy(d_w, w.blocks.data(), w.blocks.size(), hipMemcpyHostToDevice),
      "upload");
  CheckHip(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice),
           "upload");
  CheckHip(hipMalloc(&tiles, q::Q8TiledBytes(large, k)), "tiles at capacity");
  const auto launch = [&](std::size_t batch, hipStream_t stream) {
    if (!DenseQ8(d_w, d_x, tiles, d_y, static_cast<int>(m),
                 static_cast<int>(batch), static_cast<int>(k), stream))
      throw std::runtime_error("shared dense Q8 failed");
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
  for (float& value : std::span(x).first(small * k))
    value = -value;
  CheckHip(hipMemcpyAsync(d_x, x.data(), small * k * sizeof(float),
                          hipMemcpyHostToDevice, stream),
           "change captured graph input");
  CheckHip(hipMemsetAsync(d_y, 0xFF, small * m * sizeof(float), stream),
           "poison graph output");
  CheckHip(hipGraphLaunch(replay, stream), "replay");
  CheckHip(hipStreamSynchronize(stream), "replay wait");
  auto control = want_small;
  for (float& value : control)
    value = -value;
  CheckRows<float>(w.blocks, x, download(small), control, m, k,
                   "dense arena graph replay");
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

  CheckHip(hipStreamDestroy(stream), "stream destroy");
  for (void* p : {d_w, static_cast<void*>(d_x), static_cast<void*>(d_y), tiles})
    CheckHip(hipFree(p), "free");
  if (touched != 0)
    throw std::runtime_error("GGML graph replay wrote released arena memory");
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
  float* d_shared = nullptr;
  float* d_w8 = nullptr;
  float* d_f16 = nullptr;
  __half* d_x_half = nullptr;
  void* d_tiled = nullptr;
  CheckHip(hipMalloc(&d_w, w.blocks.size() + 4096), "hipMalloc");
  CheckHip(hipMalloc(&d_x, x.size() * 4), "hipMalloc");
  CheckHip(hipMalloc(&d_shared, batch * m * 4), "hipMalloc");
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
  if (!DenseQ8(d_w, d_x, d_tiled, d_shared, static_cast<int>(m),
               static_cast<int>(batch), static_cast<int>(k), nullptr)) {
    throw std::runtime_error("GGML dense failed");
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
  std::vector<float> shared(batch * m);
  std::vector<float> w8(batch * m);
  std::vector<float> f16(batch * m);
  CheckHip(hipMemcpy(f16.data(), d_f16, f16.size() * 4, hipMemcpyDeviceToHost),
           "download");
  CheckHip(hipMemcpy(shared.data(), d_shared, shared.size() * 4,
                     hipMemcpyDeviceToHost),
           "download");
  CheckHip(hipMemcpy(w8.data(), d_w8, w8.size() * 4, hipMemcpyDeviceToHost),
           "download");
  // Both routes quantize the activations per 32-wide block, so they agree
  // to accumulation order; the F64 reference over the dequantized weights
  // bounds the activation quantization itself.
  double worst_vs_shared = 0.0;
  double worst_f16_vs_shared = 0.0;
  double worst_vs_ref = 0.0;
  double worst_packed = 0.0;
  double worst_f16 = 0.0;
  double ref_scale = 0.0;
  for (std::size_t i = 0; i < w8.size(); ++i) {
    if (!std::isfinite(w8[i]) || !std::isfinite(f16[i]) ||
        !std::isfinite(shared[i])) {
      throw std::runtime_error("projection output is not finite");
    }
    worst_vs_shared = std::max(
        worst_vs_shared, std::abs(static_cast<double>(shared[i] - w8[i])));
    worst_f16_vs_shared = std::max(
        worst_f16_vs_shared, std::abs(static_cast<double>(shared[i] - f16[i])));
  }
  CheckHip(hipMemset(d_w8, 0xFF, batch * m * 4), "W8A8 replay poison");
  if (!q::W8A8Gemm(d_w, d_tiled, d_w8, batch, m, k, nullptr)) {
    throw std::runtime_error("W8A8 replay rejected the shape");
  }
  std::vector<float> replay(w8.size());
  CheckHip(hipMemcpy(replay.data(), d_w8, replay.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "replay download");
  CheckRows<float>(w.blocks, x, w8, replay, m, k, "W8A8 replay");
  CheckHip(hipMemset(d_f16, 0xFF, batch * m * 4), "F16 replay poison");
  if (!q::DenseF16Gemm(d_w, d_x_half, d_f16, batch, m, k, nullptr)) {
    throw std::runtime_error("F16 replay rejected the shape");
  }
  CheckHip(hipMemcpy(replay.data(), d_f16, replay.size() * sizeof(float),
                     hipMemcpyDeviceToHost),
           "F16 replay download");
  CheckRows<float>(w.blocks, x, f16, replay, m, k, "F16 replay");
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
    CheckHip(hipMemset(d_f16, 0xFF, batch * m * 4), "strided output poison");
    if (!q::DenseF16Gemm(d_w, padded, d_f16, batch, m, k, nullptr, stride))
      throw std::runtime_error("strided F16 projection rejected the shape");
    CheckHip(hipMemcpy(replay.data(), d_f16, replay.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "strided output");
    CheckHip(hipFree(padded), "free padded input");
    CheckRows<float>(w.blocks, x, f16, replay, m, k, "F16 strided");
  }

  // Large production shapes still compare every output against GGML. Sample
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
      worst_packed = std::max(worst_packed, std::abs(ref - shared[idx]));
      worst_f16 = std::max(worst_f16, std::abs(ref - f16[idx]));
      ref_scale = std::max(ref_scale, std::abs(ref));
    }
  }
  std::cout << "W8A8 batch=" << batch << " m=" << m << " k=" << k
            << ": worst |W8A8 - GGML| " << worst_vs_shared
            << ", worst |F16 - GGML| " << worst_f16_vs_shared
            << ", worst |W8A8 - F64| " << worst_vs_ref
            << ", worst |packed Q8 - F64| " << worst_packed
            << ", worst |F16 - F64| " << worst_f16 << " (reference scale "
            << ref_scale << ")\n";
  if (m == 16384 && k == 2560 && batch > 8) {
    CheckSsmProjection(d_w, d_x_half, d_f16, f16,
                       static_cast<std::uint32_t>(batch));
  }
  if (m == 320 && k == 10240 && batch >= 96) {
    CheckHcDownProjection(d_w, d_tiled, w.blocks, x, d_x,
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
  (void)hipFree(d_shared);
  (void)hipFree(d_w8);
  (void)hipFree(d_tiled);
  (void)hipFree(d_f16);
  (void)hipFree(d_x_half);
  // Score each projection against the original activation and decoded weights.
  return std::max({worst_vs_ref, worst_f16, worst_packed}) / ref_scale;
}

// Unquantized router, alpha/beta and indexer projections must keep the same
// result when a token moves between decode and any verification batch width.
void CheckSmallProjection(q::WeightType type, unsigned rows, unsigned cols,
                          bool unaligned = false) {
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
    // The 16-bit vector-row Dense routes (kSmall and kStable both launch
    // this SmallGemm; decoder::DenseVectorRowsIndependent) compute every
    // row of a batch to the bits of its one-row launch, which a packed
    // pass's PLE runs rely on. F32 makes no such claim.
    if (type != q::WeightType::kF32 && n <= 8 &&
        std::memcmp(batch.data(), scalar.data(),
                    std::size_t(n) * rows * sizeof(float)) != 0)
      throw std::runtime_error(
          "small projection rows differ from one-row "
          "launches at n=" +
          std::to_string(n));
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
        CheckSmallProjection(type, 7, k, unaligned);
  // Wide output geometries (PLE key/value, indexer key) on the split and
  // full-tile row routes.
  for (const auto& [type, rows, k] :
       {std::tuple{q::WeightType::kF16, 2048U, 2048U},
        std::tuple{q::WeightType::kF16, 1024U, 1536U},
        std::tuple{q::WeightType::kBF16, 128U, 2048U}})
    CheckSmallProjection(type, rows, k);
  std::cout << "Stable grouped projections: CPU dot products and guards "
               "passed\n";
}

// Decode consumes row-major Q8_1 activations with a half scale. Sum each
// integer block dot on the CPU, then apply the optional SwiGLU gate.
void CheckPackedGemm(std::span<const std::uint8_t> weights,
                     std::span<const std::uint8_t> gates,
                     std::span<const std::uint8_t> input,
                     std::span<const float> scalar,
                     std::span<const float> actual, std::size_t rows,
                     std::size_t k) {
  const auto stride =
      ::gufo::hip::ggml::PackedRowsBytes(1, static_cast<int>(k));
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const auto t = i / rows, row = i % rows;
    if (!std::isfinite(actual[i]) || !std::isfinite(scalar[i]))
      throw std::runtime_error("nonfinite Q8 decode result");
    if (t && row != t % rows && scalar[i] == actual[i])
      continue;
    const auto dot = [&](std::span<const std::uint8_t> matrix) {
      double value = 0, magnitude = 0;
      for (std::size_t b = 0; b < k / 32; ++b) {
        const auto* w = matrix.data() + (row * (k / 32) + b) * 34;
        const auto* x = input.data() + t * stride + b * 36;
        __half dw, dx;
        std::memcpy(&dw, w, 2);
        std::memcpy(&dx, x, 2);
        int sum = 0, absolute = 0;
        for (int j = 0; j < 32; ++j) {
          const int term = static_cast<std::int8_t>(w[2 + j]) *
                           static_cast<std::int8_t>(x[4 + j]);
          sum += term;
          absolute += std::abs(term);
        }
        const double scale = double(__half2float(dw)) * __half2float(dx);
        value += scale * sum;
        magnitude += std::abs(scale) * absolute;
      }
      return std::pair{
          value,
          (k / 32 + 8) * std::numeric_limits<float>::epsilon() * magnitude};
    };
    auto [ref, error] = dot(weights);
    if (!gates.empty()) {
      auto [g, g_error] = dot(gates);
      const double silu = g / (1 + std::exp(-g));
      // |SiLU'| < 1.1. Propagate the two dot-product roundoff bounds.
      error = std::abs(silu) * error + (std::abs(ref) + error) * 1.1 * g_error +
              4 * std::numeric_limits<float>::epsilon() * std::abs(ref * silu);
      ref *= silu;
    }
    if (!(std::max(std::abs(ref - actual[i]), std::abs(ref - scalar[i])) <=
          error))
      throw std::runtime_error("Q8_0 by Q8_1 projection differs from CPU");
  }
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
  CheckHip(hipMalloc(&dq, ::gufo::hip::ggml::PackedRowsBytes(tokens, cols)),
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
  if (::gufo::hip::ggml::PackRows(dx, dq, tokens, cols, nullptr))
    throw std::runtime_error("decode input quantization failed");
  std::vector<std::uint8_t> packed(
      ::gufo::hip::ggml::PackedRowsBytes(tokens, cols));
  CheckHip(hipMemcpy(packed.data(), dq, packed.size(), hipMemcpyDeviceToHost),
           "decode Q8_1");
  for (const bool gated : {false, true}) {
    if (gated && dg == nullptr)
      continue;
    for (int t = 0; t < tokens; ++t) {
      const auto* qrow = static_cast<const std::uint8_t*>(dq) +
                         t * ::gufo::hip::ggml::PackedRowsBytes(1, cols);
      if (!::gufo::hip::ggml::ProjectPacked(
              ::gufo::core::GgmlType::kQ8_0, dw, gated ? dg : nullptr, qrow,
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
      CheckHip(hipMemset(out, 0xFF, n * rows * sizeof(float)),
               "decode active poison");
      // End every shape at the allocation boundary. Using a full shared
      // input buffer can hide overreads by a partially populated final wave.
      const auto* input = static_cast<const std::uint8_t*>(dq) +
                          ::gufo::hip::ggml::PackedRowsBytes(tokens - n, cols);
      if (!::gufo::hip::ggml::ProjectPacked(::gufo::core::GgmlType::kQ8_0, dw,
                                            gated ? dg : nullptr, input, out,
                                            rows, n, cols, nullptr))
        throw std::runtime_error("batched dense projection failed");
      CheckHip(hipMemcpy(batch.data(), out, batch.size() * sizeof(float),
                         hipMemcpyDeviceToHost),
               "batch output");
      CheckPackedGemm(
          w.blocks,
          gated ? std::span(gate.blocks) : std::span<const std::uint8_t>{},
          std::span(packed).subspan(
              ::gufo::hip::ggml::PackedRowsBytes(tokens - n, cols)),
          std::span(scalar).subspan((tokens - n) * rows),
          std::span(batch).first(n * rows), rows, cols);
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

// Exercise the single-row Q8 decode widths and output boundaries.
void CheckPackedDecodeShapes() {
  for (const int cols : {2560, 5120, 6144}) {
    for (const int rows : {1, 63, 2560}) {
      const auto weights = MakeWeights(rows, cols, 97 + cols + rows, false);
      std::vector<float> input(cols);
      std::uint32_t seed = 17 + cols;
      for (auto& value : input)
        value = Uniform(&seed, 2.0F);
      void *dw = nullptr, *dq = nullptr;
      float *dx = nullptr, *dy = nullptr;
      CheckHip(hipMalloc(&dw, weights.blocks.size()), "packed Q8 weights");
      CheckHip(hipMalloc(&dq, ::gufo::hip::ggml::PackedRowsBytes(1, cols)),
               "packed Q8 input");
      CheckHip(hipMalloc(&dx, input.size() * 4), "packed Q8 x");
      CheckHip(hipMalloc(&dy, rows * 4), "packed Q8 out");
      CheckHip(hipMemset(dy, 0xFF, rows * 4), "packed Q8 output poison");
      CheckHip(hipMemcpy(dw, weights.blocks.data(), weights.blocks.size(),
                         hipMemcpyHostToDevice),
               "weights");
      CheckHip(
          hipMemcpy(dx, input.data(), input.size() * 4, hipMemcpyHostToDevice),
          "input");
      if (::gufo::hip::ggml::PackRows(dx, dq, 1, cols, nullptr) ||
          !::gufo::hip::ggml::ProjectPacked(::gufo::core::GgmlType::kQ8_0, dw,
                                            nullptr, dq, dy, rows, 1, cols,
                                            nullptr))
        throw std::runtime_error("packed Q8 launch failed");
      CheckHip(hipDeviceSynchronize(), "read-ahead Q8");
      std::vector<float> got(rows);
      CheckHip(hipMemcpy(got.data(), dy, rows * 4, hipMemcpyDeviceToHost),
               "packed Q8 out");
      std::vector<std::uint8_t> packed(
          ::gufo::hip::ggml::PackedRowsBytes(1, cols));
      CheckHip(
          hipMemcpy(packed.data(), dq, packed.size(), hipMemcpyDeviceToHost),
          "packed Q8 input download");
      CheckPackedGemm(weights.blocks, {}, packed, got, got, rows, cols);
      for (void* p : {dw, dq, static_cast<void*>(dx), static_cast<void*>(dy)})
        CheckHip(hipFree(p), "packed Q8 free");
    }
  }
}

void CheckMtpOutputHead(float input_scale) {
  constexpr int rows = 65, cols = 2560;
  auto weights = MakeWeights(rows, cols, 73);
  std::vector<float> input(cols), output(rows + 8, -1234567.0F);
  std::uint32_t seed = 31;
  for (auto& value : input)
    value = Uniform(&seed, 2.0F * input_scale);
  std::vector<std::uint8_t> quantized(
      ::gufo::hip::ggml::PackedRowsBytes(1, cols));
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
  if (::gufo::hip::ggml::PackRows(dx, dq, 1, cols, nullptr))
    throw std::runtime_error("MTP input quantization failed");
  hipStream_t stream;
  hipGraph_t graph;
  hipGraphExec_t replay;
  CheckHip(hipStreamCreate(&stream), "MTP stream");
  CheckHip(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal),
           "MTP capture");
  if (!::gufo::hip::ggml::ProjectPacked(::gufo::core::GgmlType::kQ8_0, dw,
                                        nullptr, dq, dy + 4, rows, 1, cols,
                                        stream))
    throw std::runtime_error("MTP Q8 head launch failed");
  CheckHip(hipStreamEndCapture(stream, &graph), "MTP capture end");
  CheckHip(hipGraphInstantiate(&replay, graph, nullptr, nullptr, 0),
           "MTP graph");
  for (unsigned repetition = 0; repetition < 2; ++repetition) {
    if (repetition) {
      for (auto& v : input)
        v = -v;
      CheckHip(hipMemcpyAsync(dx, input.data(), input.size() * sizeof(float),
                              hipMemcpyHostToDevice, stream),
               "MTP replay input");
      if (::gufo::hip::ggml::PackRows(dx, dq, 1, cols, stream))
        throw std::runtime_error("MTP replay quantization failed");
    }
    CheckHip(hipMemsetAsync(dy + 4, 0xFF, rows * sizeof(float), stream),
             "MTP replay poison");
    CheckHip(hipGraphLaunch(replay, stream), "MTP replay");
    CheckHip(hipStreamSynchronize(stream), "MTP wait");
    CheckHip(
        hipMemcpy(output.data(), dy, output.size() * 4, hipMemcpyDeviceToHost),
        "MTP output");
    CheckHip(hipMemcpy(quantized.data(), dq, quantized.size(),
                       hipMemcpyDeviceToHost),
             "MTP quantized input");
    for (int i = 0; i < rows + 8; ++i)
      if ((i < 4 || i >= rows + 4) && output[i] != -1234567.0F)
        throw std::runtime_error("MTP Q8 output guard changed");
    const auto live = std::span(output).subspan(4, rows);
    CheckPackedGemm(weights.blocks, {}, quantized, live, live, rows, cols);
  }
  CheckHip(hipGraphExecDestroy(replay), "MTP graph free");
  CheckHip(hipGraphDestroy(graph), "MTP source graph free");
  CheckHip(hipStreamDestroy(stream), "MTP stream free");
  for (void* p : {dw, dq, static_cast<void*>(dx), static_cast<void*>(dy)})
    CheckHip(hipFree(p), "MTP free");
}

void CheckHcDownSilu() {
  constexpr unsigned m = 320, k = 10240, total_rows = 65;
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
    std::vector<float> cpu(std::size_t(total_rows) * m);
    for (unsigned t = 0; t < total_rows; ++t)
      for (unsigned r = 0; r < m; ++r) {
        float dot = 0;
        for (unsigned col = 0; col < k; ++col)
          dot = std::fma(__half2float(weights[std::size_t(r) * k + col]),
                         input[std::size_t(t) * k + col], dot);
        cpu[t * m + r] = gufo::tests::q8_projection::HcDown(dot);
      }
    const auto check = [&](const float* actual, std::size_t count,
                           const std::string& label) {
      for (std::size_t i = 0; i < count; ++i)
        if (!std::isfinite(actual[i]) ||
            std::abs(actual[i] - cpu[i]) > 2e-5F * (scale + std::abs(cpu[i])))
          throw std::runtime_error(label + " disagrees with F32 HC down at " +
                                   std::to_string(i));
    };
    float *all_x = nullptr, *all_y = nullptr;
    CheckHip(hipMalloc(&all_x, input.size() * sizeof(float)), "HC history");
    CheckHip(hipMalloc(&all_y, total_rows * m * sizeof(float)), "HC scalar");
    CheckHip(hipMemcpy(all_x, input.data(), input.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "HC history upload");
    // 66b2d89c's fixed plain-operand arithmetic is the baseline, independently
    // of the fused entry point and of the requested batch width.
    for (unsigned row = 0; row < total_rows; ++row)
      q::SmallGemm(dw, q::WeightType::kF16, all_x + row * k, all_y + row * m, 1,
                   m, k, nullptr);
    q::SiluScale(all_y, 0.25F, total_rows * m, nullptr);
    std::vector<float> scalar(total_rows * m);
    CheckHip(hipMemcpy(scalar.data(), all_y, scalar.size() * sizeof(float),
                       hipMemcpyDeviceToHost),
             "HC scalar download");
    check(scalar.data(), scalar.size(), "scalar HC down");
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
      q::SmallGemm(dw, q::WeightType::kF16, dx, reference, rows, m, k, nullptr);
      q::SiluScale(reference, 0.25F, count, nullptr);
      std::vector<float> expected(count), actual(count + 8);
      CheckHip(hipMemcpy(expected.data(), reference, count * sizeof(float),
                         hipMemcpyDeviceToHost),
               "HC reference download");
      check(expected.data(), count,
            "HC stable baseline width=" + std::to_string(rows));
      // Prefill uses the row-tiled stable GEMM followed by the existing
      // separate SiLU. Check the current fused decode epilogue's exact
      // store boundary below against this same scalar baseline.
      gufo::hip::gemm::ProjectFp32(gufo::core::GgmlType::kF16, dw, dx,
                                   reference, rows, m, k, nullptr);
      q::SiluScale(reference, 0.25F, count, nullptr);
      CheckHip(hipMemcpy(expected.data(), reference, count * sizeof(float),
                         hipMemcpyDeviceToHost),
               "HC tiled prefill download");
      check(expected.data(), count,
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
        check(actual.data(), count,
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
      check(actual.data(), scalar.size(),
            "HC entry point chunk=" + std::to_string(chunk));
    }
    CheckHip(hipFree(all_y), "HC scalar free");
    CheckHip(hipFree(all_x), "HC history free");
  }
  CheckHip(hipFree(dw), "HC weights free");
  std::cout << "HC F16 down/SiLU scalar/batch/chunk/graph vs F32, widths "
               "through 65\n";
}

/// QuantizeHalfQ8_0 (the resident HC Q8_0 weight copies) must store
/// the F16 scale and reconstruct each F32 input within its quantization step.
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
  double squared_error = 0, energy = 0;
  for (std::size_t b = 0; b < blocks; ++b) {
    float amax = 0.0F;
    for (int j = 0; j < 32; ++j)
      amax = std::max(amax, std::fabs(__half2float(x[b * 32 + j])));
    const float d = amax / 127.0F;
    __half stored;
    std::memcpy(&stored, got.data() + b * 34, sizeof(stored));
    if (__half2float(stored) != __half2float(__float2half_rn(d)))
      throw std::runtime_error("incorrect Q8_0 weight scale");
    for (int j = 0; j < 32; ++j) {
      const float v = __half2float(x[b * 32 + j]);
      const auto code = static_cast<std::int8_t>(got[b * 34 + 2 + j]);
      const double error = std::abs(double(v) - __half2float(stored) * code);
      const double scale_loss = std::abs(double(d) - __half2float(stored));
      if (code == -128 || error > d * 0.50002 + std::abs(code) * scale_loss)
        throw std::runtime_error(
            "Q8_0 weight reconstruction exceeds half a step");
      squared_error += error * error;
      energy += double(v) * v;
    }
  }
  std::cout << "Q8_0 weight reconstruction relative L2 "
            << std::sqrt(squared_error / energy) << '\n';
}

/// Score both HC up projections and their four-stream gate mix.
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
    std::vector<__half> rounded(gate.begin(), gate.end());
    const std::vector<float> input(x.begin(), x.end());
    CheckRows<__half>(weights.blocks, input, rounded, gate_h, m, k, "HC up");
    std::transform(gate_h.begin(), gate_h.end(), widened.begin(),
                   [](const __half v) { return __half2float(v); });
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
    for (std::size_t i = 0; i < a.size(); ++i) {
      float mixed = 0, magnitude = 0;
      for (std::size_t stream = 0; stream < 4; ++stream) {
        const auto j = ((i / hidden) * 4 + stream) * hidden + i % hidden;
        const float term = 0.25F * xn[j] / (1.0F + std::exp(-widened[j]));
        mixed += term;
        magnitude += std::abs(term);
      }
      const float bound = 1e-6F * magnitude;
      if (!std::isfinite(a[i]) || !std::isfinite(b[i]) ||
          std::abs(a[i] - mixed) > bound || std::abs(b[i] - mixed) > bound)
        throw std::runtime_error("F16-gate mix differs from F32 CPU");
    }
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_gate_h),
                    static_cast<void*>(d_gate), static_cast<void*>(d_widened),
                    static_cast<void*>(d_xn), static_cast<void*>(d_mixed_a),
                    static_cast<void*>(d_mixed_b)})
      (void)hipFree(p);
  }
  (void)hipFree(d_w);
  std::cout << "HC up F16 gate and mix against F32 CPU\n";
}

// Changing the launch raster only assigns blocks to tiles: every row of a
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
  for (const bool f16 : {false, true}) {
    const auto& expected = f16 ? reference_f16 : reference;
    for (const std::size_t rows : {std::size_t{1031}, std::size_t{4096}}) {
      if (rows > wide)
        continue;
      for (const std::size_t first :
           {std::size_t{0}, (wide - rows) / 2, std::min(across, wide - rows),
            wide - rows}) {
        CheckHip(hipMemset(d_short, 0xFF, rows * m * sizeof(float)),
                 "width output poison");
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
        CheckRows<float>(w.blocks, std::span(x).subspan(first * k), actual,
                         std::span(expected).subspan(first * m, rows * m), m, k,
                         f16 ? "F16 pass width" : "W8A8 pass width");
      }
    }
  }
  (void)hipFree(d_w);
  (void)hipFree(d_x);
  (void)hipFree(d_half);
  (void)hipFree(d_tiled);
  (void)hipFree(d_wide);
  (void)hipFree(d_short);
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
    CheckHip(q::LoadCodeObjects(), "load the kernel code objects");
    CheckHip(ggml::PrepareRows(), "prepare GGML row module");
    CheckRoutedQ8Placement();
    CheckQuantizeHalfQ8_0();
    CheckHcUpHalfGate();
    CheckStableGroupedProjections();
    CheckDenseAcrossStreams();
    CheckScratchReuse();
    CheckScratchGraphReplay();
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
    CheckPackedDecodeShapes();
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
