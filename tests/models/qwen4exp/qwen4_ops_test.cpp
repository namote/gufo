// Qwen4-35B-A3B profile kernels (src/models/qwen4exp/kernels/rocm/qwen4/)
// against the routes they replace, at the Qwen4 shapes and ragged pass
// widths. Q8 projections use F32 CPU dots, and the fused mixer also checks
// each emitted representation and its output bounds.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/kernels/rocm/qwen4/kernels.hpp"
#include "tests/models/qwen4exp/dense_epilogue_reference.hpp"
#include "tests/models/qwen4exp/q8_projection_reference.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace de = gufo::tests::dense_epilogue;
namespace q4 = gufo::models::qwen4exp::rocm::qwen4;

namespace {

constexpr std::uint32_t kHidden = 2048;
constexpr std::uint32_t kRank = 256;
constexpr std::uint32_t kStreams = 4;
constexpr std::uint32_t kHcDim = kStreams * kHidden;
constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kDim = 256;
constexpr std::uint32_t kRatio = 4;
constexpr std::uint32_t kQWidth = kHeads * kDim;
constexpr std::uint32_t kKvWidth = kKvHeads * kDim;
constexpr std::uint32_t kQkvRows = (2 * kHeads + 2 * kKvHeads) * kDim;
constexpr std::uint32_t kSsmKHeads = 16;
constexpr std::uint32_t kSsmVHeads = 32;
constexpr std::uint32_t kSsmDim = 128;
constexpr std::uint32_t kSsmValue = kSsmVHeads * kSsmDim;  // 4096
constexpr std::uint32_t kSsmChannels = 2 * kSsmKHeads * kSsmDim + kSsmValue;
constexpr std::uint32_t kSsmRows = kSsmChannels + kSsmValue;  // 12288

/// Ragged pass widths: one row, a vector batch, its first ragged tile, a
/// partial 32-row tile, and the edges of a 1024-token wide pass.
constexpr std::uint32_t kRagged[] = {1, 8, 9, 33, 1023, 1024, 1025};

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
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

std::vector<float> Values(std::size_t count, std::uint32_t seed, float scale,
                          float offset = 0.0F) {
  std::vector<float> v(count);
  for (float& x : v)
    x = offset + Uniform(&seed, scale);
  return v;
}

/// Device allocations freed together.
class Arena {
public:
  Arena() = default;
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  ~Arena() {
    for (void* p : pointers_)
      (void)hipFree(p);
  }
  template<typename T>
  T* Make(std::size_t count, int fill = 0) {
    void* p = nullptr;
    CheckHip(hipMalloc(&p, count * sizeof(T) + 64), "hipMalloc");
    pointers_.push_back(p);
    CheckHip(hipMemset(p, fill, count * sizeof(T) + 64), "hipMemset");
    return static_cast<T*>(p);
  }
  template<typename T>
  T* Upload(const std::vector<T>& host) {
    T* p = Make<T>(host.size());
    CheckHip(hipMemcpy(p, host.data(), host.size() * sizeof(T),
                       hipMemcpyHostToDevice),
             "upload");
    return p;
  }

private:
  std::vector<void*> pointers_;
};

template<typename T>
std::vector<T> Download(const T* device, std::size_t count) {
  std::vector<T> host(count);
  CheckHip(
      hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost),
      "download");
  return host;
}

template<class T>
void Guard(const T* ptr, std::size_t bytes) {
  auto guard = Download(reinterpret_cast<const std::uint8_t*>(ptr), bytes);
  if (std::ranges::any_of(guard, [](auto b) { return b != 0xA5; }))
    throw std::runtime_error("dense epilogue changed output bounds");
}

std::vector<std::uint8_t> Q8Weights(std::size_t m, std::size_t k,
                                    std::uint32_t seed) {
  std::vector<std::uint8_t> blocks(m * (k / 32) * 34);
  for (std::size_t b = 0; b < blocks.size(); b += 34) {
    const __half d =
        __float2half(static_cast<float>(1 + NextRandom(&seed) % 13) / 2048.0F);
    std::memcpy(blocks.data() + b, &d, 2);
    for (std::size_t j = 0; j < 32; ++j)
      blocks[b + 2 + j] = static_cast<std::uint8_t>(
          static_cast<int>(NextRandom(&seed) % 255) - 127);
  }
  return blocks;
}

std::vector<__half> Halves(const std::vector<float>& v) {
  std::vector<__half> h(v.size());
  std::transform(v.begin(), v.end(), h.begin(),
                 [](float x) { return __float2half_rn(x); });
  return h;
}

/// AttentionF16Gemm against DenseF16Gemm + PrepareAttention (16 heads).
void CheckAttentionProjection(std::uint32_t batch) {
  Arena arena;
  const std::uint32_t start = 4093;
  const auto weights = Q8Weights(kQkvRows, kHidden, 0xA77E0000U ^ batch);
  auto* w = arena.Upload(weights);
  auto* x = arena.Upload(
      Halves(Values(std::size_t(batch) * kHidden, 0x5EED0000U ^ batch, 2.0F)));
  auto* gamma = arena.Upload(Values(2 * kDim, 0x6A33A000U, 0.5F, 1.0F));
  auto* position = arena.Upload(std::vector<std::uint32_t>{start});
  auto* projected = arena.Make<float>(std::size_t(batch) * kQkvRows);
  if (!q::DenseF16Gemm(w, x, projected, batch, kQkvRows, kHidden, nullptr))
    throw std::runtime_error("QKV reference projection rejected");
  const std::size_t q_count = std::size_t(batch) * kQWidth;
  const std::size_t cache = std::size_t(start + batch) * kKvWidth;
  float* ref_q = arena.Make<float>(q_count, 0xA5);
  float* ref_g = arena.Make<float>(q_count, 0xA5);
  __half* ref_k = arena.Make<__half>(cache, 0xA5);
  __half* ref_v = arena.Make<__half>(cache, 0xA5);
  float* out_q = arena.Make<float>(q_count, 0xA5);
  float* out_g = arena.Make<float>(q_count, 0xA5);
  __half* out_k = arena.Make<__half>(cache, 0xA5);
  __half* out_v = arena.Make<__half>(cache, 0xA5);
  if (!q::PrepareAttention(projected, kQkvRows, gamma, gamma + kDim, ref_q,
                           ref_g, ref_k, ref_v, batch, kHeads, kKvHeads, kDim,
                           64, position, 1e7F, 1e-6F, nullptr))
    throw std::runtime_error("PrepareAttention rejected the Qwen4 shape");
  if (!q::AttentionF16Gemm(w, x, gamma, gamma + kDim, out_q, out_g, out_k,
                           out_v, batch, position, 1e7F, 1e-6F, nullptr,
                           nullptr, {}, nullptr, kHeads, kKvHeads, kHidden))
    throw std::runtime_error("AttentionF16Gemm rejected the Qwen4 shape");
  const std::string what = "QKV epilogue at " + std::to_string(batch);
  const auto p = Download(projected, std::size_t(batch) * kQkvRows);
  const auto input_half = Download(x, std::size_t(batch) * kHidden);
  const std::vector<float> input(input_half.begin(), input_half.end());
  gufo::tests::q8_projection::CheckRows<float>(weights, input, p, p, kQkvRows,
                                               kHidden, "QKV projection");
  const auto g = Download(gamma, 2 * kDim);
  for (unsigned part = 0; part < 4; ++part) {
    if (part < 2) {
      for (const auto* ptr : {part ? ref_g : ref_q, part ? out_g : out_q}) {
        de::Attention<float>(p, g, Download(ptr, q_count), part, kHeads,
                             kKvHeads, start, {});
        Guard(ptr + q_count, 64);
      }
    } else {
      for (const auto* ptr :
           {part == 2 ? ref_k : ref_v, part == 2 ? out_k : out_v}) {
        const auto prefix = std::size_t(start) * kKvWidth;
        Guard(ptr, prefix * sizeof(__half));
        Guard(ptr + cache, 64);
        de::Attention<__half>(p, g, Download(ptr + prefix, cache - prefix),
                              part, kHeads, kKvHeads, start, {});
      }
    }
  }
  if (q::AttentionF16Gemm(w, x, gamma, gamma + kDim, out_q, out_g, out_k, out_v,
                          batch, position, 1e7F, 1e-6F, nullptr, nullptr, {},
                          nullptr, kHeads, 0, kHidden))
    throw std::runtime_error("AttentionF16Gemm accepted zero KV heads");
}

/// HcDownF16Gemm at rank 256 against W8A8Gemm, SiLU(x / 4) and F16.
void CheckHcDown(std::uint32_t batch) {
  Arena arena;
  const auto weight = Q8Weights(kRank, kHcDim, 0x4CD0000U ^ batch);
  const auto input =
      Values(std::size_t(batch) * kHcDim, 0x4CD1000U ^ batch, 1.5F);
  auto* w = arena.Upload(weight);
  auto* x = arena.Upload(input);
  void* tiled = arena.Make<std::uint8_t>(q::Q8TiledBytes(batch, kHcDim));
  q::QuantizeQ8Tiled(x, tiled, batch, kHcDim, nullptr);
  const std::size_t count = std::size_t(batch) * kRank;
  float* projected = arena.Make<float>(count);
  if (!q::W8A8Gemm(w, tiled, projected, batch, kRank, kHcDim, nullptr))
    throw std::runtime_error("HC down reference rejected");
  q::SiluScale(projected, 0.25F, count, nullptr);
  __half* ref = arena.Make<__half>(count, 0xA5);
  __half* out = arena.Make<__half>(count, 0xA5);
  q::NarrowActivations(projected, ref, false, count, nullptr);
  CheckHip(hipMemset(out, 0xFF, count * sizeof(__half)), "HC down poison");
  if (!q::HcDownF16Gemm(w, tiled, out, batch, nullptr, kRank, kHcDim))
    throw std::runtime_error("HcDownF16Gemm rejected rank 256");
  auto a = Download(ref, count + 32), b = Download(out, count + 32);
  gufo::tests::q8_projection::CheckRows<__half>(
      weight, input, std::span(a).first(count), std::span(b).first(count),
      kRank, kHcDim, "HC down rank 256", true);
  for (std::size_t i = count; i < a.size(); ++i)
    if (std::bit_cast<std::uint16_t>(a[i]) != 0xA5A5 ||
        std::bit_cast<std::uint16_t>(b[i]) != 0xA5A5)
      throw std::runtime_error("HC down wrote past its output");
}

/// HcMixF16Gemm against DenseF16Gemm + HcMixEpilogueVec4F16, every output.
void CheckHcMix(std::uint32_t tokens) {
  Arena arena;
  const std::size_t mixed = std::size_t(tokens) * kHidden;
  const std::size_t inject =
      std::size_t(tokens) * kStreams * q::HcInjectPartsVec4(kHidden);
  const std::size_t q8 = q::Q8TiledBytes(tokens, kHidden);
  const auto weights = Q8Weights(kHcDim, kRank, 0x3A1C0000U ^ tokens);
  const auto low_host =
      Halves(Values(std::size_t(tokens) * kRank, 0x12345678U ^ tokens, 1.0F));
  const auto norm_host =
      Halves(Values(std::size_t(tokens) * kHcDim, 0x87654321U ^ tokens, 0.5F));
  const auto inject_host = Values(kStreams * kHcDim, 0xDEADBEEFU, 0.1F);
  auto* up = arena.Upload(weights);
  auto* low = arena.Upload(low_host);
  auto* norm = arena.Upload(norm_host);
  auto* inject_w = arena.Upload(inject_host);
  float* gate = arena.Make<float>(std::size_t(tokens) * kHcDim);
  float* ref = arena.Make<float>(mixed);
  __half* ref_half = arena.Make<__half>(mixed);
  auto* ref_q8 = arena.Make<std::uint8_t>(q8);
  float* ref_inject = arena.Make<float>(inject);
  float* out = arena.Make<float>(mixed, 0xFF);
  __half* out_half = arena.Make<__half>(mixed, 0xFF);
  auto* out_q8 = arena.Make<std::uint8_t>(q8, 0xFF);
  float* out_inject = arena.Make<float>(inject, 0xFF);
  if (!q::DenseF16Gemm(up, low, gate, tokens, kHcDim, kRank, nullptr))
    throw std::runtime_error("HC up reference rejected");
  q::HcMixEpilogueVec4F16(norm, gate, inject_w, ref, ref_half, ref_q8,
                          ref_inject, tokens, kHidden, nullptr);
  if (!q::HcMixF16Gemm(up, low, norm, inject_w, out, out_half, out_q8,
                       out_inject, tokens, kHidden, kRank, nullptr))
    throw std::runtime_error("HcMixF16Gemm rejected the Qwen4 shape");
  const auto split = Download(ref, mixed);
  const auto fused = Download(out, mixed);
  for (bool check_fused : {false, true}) {
    gufo::tests::q8_projection::CheckMix(
        weights, low_host, norm_host, inject_host, kHidden, kRank,
        check_fused ? split : fused, check_fused ? fused : split,
        Download(check_fused ? out_half : ref_half, mixed),
        Download(check_fused ? out_q8 : ref_q8, q8),
        Download(check_fused ? out_inject : ref_inject, inject));
  }
  const auto check_guard = []<typename T>(T* buffer, std::size_t count,
                                          std::uint8_t sentinel) {
    const auto guard =
        Download(reinterpret_cast<const std::uint8_t*>(buffer + count), 64);
    if (std::ranges::any_of(guard, [=](auto v) { return v != sentinel; }))
      throw std::runtime_error("HC mix wrote past its output");
  };
  check_guard(out, mixed, 0xFF);
  check_guard(out_half, mixed, 0xFF);
  check_guard(out_q8, q8, 0xFF);
  check_guard(out_inject, inject, 0xFF);
  check_guard(ref, mixed, 0);
  check_guard(ref_half, mixed, 0);
  check_guard(ref_q8, q8, 0);
  check_guard(ref_inject, inject, 0);
  if (q::HcMixF16Gemm(up, low, norm, nullptr, out, nullptr, nullptr, nullptr,
                      tokens, kHidden + 1, kRank, nullptr))
    throw std::runtime_error("HcMixF16Gemm accepted an incomplete Q8 block");
}

/// DenseF16Gemm on padded rows against DenseF16Gemm on packed rows.
void CheckSsmOut(std::uint32_t batch) {
  Arena arena;
  constexpr std::uint32_t kStride = kSsmValue + 32;
  auto weights = Q8Weights(kHidden, kSsmValue, 0x55AA0000U ^ batch);
  auto* w = arena.Upload(weights);
  const auto x =
      Halves(Values(std::size_t(batch) * kSsmValue, 0x0F0F0000U ^ batch, 2.0F));
  std::vector<__half> padded(std::size_t(batch) * kStride, __float2half(9.0F));
  for (std::size_t t = 0; t < batch; ++t)
    std::copy_n(x.begin() + t * kSsmValue, kSsmValue,
                padded.begin() + t * kStride);
  auto* d_x = arena.Upload(x);
  auto* d_padded = arena.Upload(padded);
  const std::size_t count = std::size_t(batch) * kHidden;
  float* ref = arena.Make<float>(count, 0xA5);
  float* out = arena.Make<float>(count, 0xA5);
  if (!q::DenseF16Gemm(w, d_x, ref, batch, kHidden, kSsmValue, nullptr))
    throw std::runtime_error("SSM out reference rejected");
  const bool accepted = q::DenseF16Gemm(w, d_padded, out, batch, kHidden,
                                        kSsmValue, nullptr, kStride);
  if (accepted != (batch >= 1024))
    throw std::runtime_error("DenseF16Gemm batch gate");
  if (accepted) {
    const std::vector<float> input(x.begin(), x.end());
    gufo::tests::q8_projection::CheckRows<float>(
        weights, input, Download(ref, count), Download(out, count), kHidden,
        kSsmValue, "padded SSM output");
    Guard(ref + count, 64);
    Guard(out + count, 64);
  }
}

/// DenseF16SsmGemm against DenseF16Gemm and GatedDeltaNet's own
/// convolution: projection, convolved rows, and the DeltaNet output.
void CheckSsmProjection(std::uint32_t batch) {
  Arena arena;
  auto weights = Q8Weights(kSsmRows, kHidden, 0x55120000U ^ batch);
  auto* w = arena.Upload(weights);
  auto* x = arena.Upload(
      Halves(Values(std::size_t(batch) * kHidden, 0x55130000U ^ batch, 2.0F)));
  float* projected = arena.Make<float>(std::size_t(batch) * kSsmRows);
  if (!q::DenseF16Gemm(w, x, projected, batch, kSsmRows, kHidden, nullptr))
    throw std::runtime_error("SSM reference projection rejected");
  const std::size_t conv_count = std::size_t(batch) * kSsmChannels;
  const std::size_t state_count = std::size_t(kSsmVHeads) * kSsmDim * kSsmDim;
  const std::size_t out_count = std::size_t(batch) * kSsmValue;
  auto* conv_w = arena.Upload(Values(kSsmChannels * 4, 0x349B71U, 0.05F));
  auto* ab = arena.Upload(
      Values(std::size_t(batch) * 2 * kSsmVHeads, 0x349B72U, 1.0F));
  auto* a = arena.Upload(Values(kSsmVHeads, 0x349B73U, 0.5F, -1.5F));
  auto* dt = arena.Upload(Values(kSsmVHeads, 0x349B74U, 1.0F));
  auto* norm = arena.Upload(Values(kSsmDim, 0x349B75U, 0.5F, 1.0F));
  const auto history = Values(kSsmChannels * 3, 0x349B76U, 0.5F);
  const auto initial = Values(state_count, 0x349B77U, 0.05F);
  float* conv_state = arena.Make<float>(history.size());
  float* state = arena.Make<float>(state_count);
  float* scratch = arena.Make<float>(conv_count + kSsmChannels * 4);
  float* qn = arena.Make<float>(std::size_t(batch) * kSsmKHeads * kSsmDim);
  float* kn = arena.Make<float>(std::size_t(batch) * kSsmKHeads * kSsmDim);
  float* raw = arena.Make<float>(out_count);
  float* out = arena.Make<float>(out_count);
  float* fused = arena.Make<float>(std::size_t(batch) * kSsmRows);
  const auto reset = [&] {
    CheckHip(hipMemcpy(conv_state, history.data(), history.size() * 4,
                       hipMemcpyHostToDevice),
             "history");
    CheckHip(hipMemcpy(state, initial.data(), state_count * 4,
                       hipMemcpyHostToDevice),
             "state");
  };
  const auto consume = [&](float* qkvz, bool convolved) {
    if (!q::GatedDeltaNet(qkvz, kSsmRows, qkvz + kSsmChannels, kSsmRows, ab,
                          conv_w, a, dt, norm, conv_state, scratch, qn, kn, raw,
                          state, out, nullptr, {}, {}, batch, kSsmKHeads,
                          kSsmVHeads, kSsmDim, 4, true, convolved, 1e-6F,
                          nullptr))
      throw std::runtime_error("GatedDeltaNet rejected the Qwen4 shape");
  };
  const auto p = Download(projected, std::size_t(batch) * kSsmRows);
  const auto x16 = Download(x, std::size_t(batch) * kHidden);
  const std::vector<float> x32(x16.begin(), x16.end());
  gufo::tests::q8_projection::CheckRows<float>(weights, x32, p, p, kSsmRows,
                                               kHidden, "SSM projection");
  const de::Gdn cpu(kSsmKHeads, kSsmVHeads, kSsmDim, p,
                    Download(ab, std::size_t(batch) * 2 * kSsmVHeads),
                    Download(conv_w, kSsmChannels * 4), Download(a, kSsmVHeads),
                    Download(dt, kSsmVHeads), Download(norm, kSsmDim), history,
                    initial);
  const auto check_consumer = [&] {
    de::Check<float>(cpu.out, Download(out, out_count), "DeltaNet output");
    de::Check<float>(cpu.state, Download(state, state_count),
                     "recurrent state");
    de::Check<float>(cpu.history, Download(conv_state, history.size()),
                     "conv history");
  };
  reset();
  consume(projected, false);
  de::Check<float>(cpu.convolved, Download(scratch, conv_count),
                   "standalone causal conv");
  check_consumer();
  hipStream_t z_stream = nullptr;
  hipEvent_t z_start = nullptr;
  CheckHip(hipStreamCreateWithFlags(&z_stream, hipStreamNonBlocking),
           "Z stream");
  CheckHip(hipEventCreateWithFlags(&z_start, hipEventDisableTiming), "event");
  const std::string what = "SSM projection at " + std::to_string(batch);
  for (int replay = 0; replay < 2; ++replay) {
    reset();
    CheckHip(hipMemset(scratch, 0xFF, conv_count * 4), "poison");
    CheckHip(hipMemset(fused, 0xFF, std::size_t(batch) * kSsmRows * 4),
             "poison");
    CheckHip(hipDeviceSynchronize(), "inputs");
    if (!q::DenseF16SsmGemm(w, x, conv_w, conv_state, fused, scratch, batch,
                            kSsmRows, kHidden, kSsmChannels, 4, nullptr, 0,
                            replay == 1 ? z_stream : nullptr, z_start))
      throw std::runtime_error("DenseF16SsmGemm rejected the Qwen4 shape");
    CheckHip(hipDeviceSynchronize(), "fused SSM");
    de::Check<float>(cpu.convolved, Download(scratch, conv_count),
                     what + " convolution");
    // Z rows and the raw rows the history update reads (the last three
    // tokens' QKV) are stored as projected.
    const auto f = Download(fused, std::size_t(batch) * kSsmRows);
    for (std::size_t t = 0; t < batch; ++t) {
      const std::size_t first = t + 3 >= batch ? 0 : kSsmChannels;
      de::Check<float>(
          std::span(p).subspan(t * kSsmRows + first, kSsmRows - first),
          std::span(f).subspan(t * kSsmRows + first, kSsmRows - first),
          "raw SSM rows");
    }
    consume(fused, true);
    check_consumer();
  }
  CheckHip(hipEventDestroy(z_start), "event");
  CheckHip(hipStreamDestroy(z_stream), "Z stream");
}

/// WmmaCausalAttention16 against the per-query kernel with the output gate.
double CheckWmmaAttention(std::uint32_t n_tokens, std::uint32_t start_pos,
                          bool masked, std::uint32_t seed) {
  Arena arena;
  const std::uint32_t n_kv = start_pos + n_tokens;
  const std::uint32_t mask_words = ((n_kv + kRatio - 1) / kRatio + 31) / 32;
  const std::size_t q_count = std::size_t(n_tokens) * kQWidth;
  const std::size_t kv_count = std::size_t(n_kv) * kKvWidth;
  auto* d_q = arena.Upload(Values(q_count, seed, 4.0F));
  auto* d_gate = arena.Upload(Values(q_count, seed ^ 0x5555U, 3.0F));
  auto* d_k = arena.Upload(Halves(Values(kv_count, seed ^ 0xAAAAU, 1.0F)));
  auto* d_v = arena.Upload(Halves(Values(kv_count, seed ^ 0x3333U, 1.0F)));
  std::vector<std::uint32_t> mask(std::size_t(n_tokens) * mask_words);
  std::uint32_t state = seed ^ 0x77777777U;
  for (auto& word : mask)
    word = NextRandom(&state) & NextRandom(&state);
  auto* d_mask = arena.Upload(mask);
  auto* d_pos = arena.Upload(std::vector<std::uint32_t>{start_pos});
  const std::uint32_t* mask_ptr = masked ? d_mask : nullptr;
  float* ref = arena.Make<float>(q_count);
  float* out = arena.Make<float>(q_count);
  q::Attention(d_q, d_k, d_v, mask_ptr, mask_words, ref, nullptr, 1, n_tokens,
               d_pos, kHeads, kKvHeads, kDim, kRatio, nullptr);
  q::SigmoidMul(ref, d_gate, q_count, nullptr);
  if (!q4::WmmaCausalAttention16(d_q, d_gate, d_k, d_v, mask_ptr, mask_words,
                                 out, n_tokens, start_pos, kHeads, kKvHeads,
                                 kDim, kRatio, nullptr))
    throw std::runtime_error("WmmaCausalAttention16 rejected 16 heads");
  CheckHip(hipDeviceSynchronize(), "attention");
  const auto r = Download(ref, q_count);
  const auto o = Download(out, q_count);
  double worst = 0.0;
  for (std::size_t i = 0; i < q_count; ++i) {
    if (!std::isfinite(o[i]))
      throw std::runtime_error("WMMA attention output is not finite");
    worst = std::max(worst, std::abs(static_cast<double>(r[i] - o[i])));
  }
  // last_only: only the final query tile is written, with the same bytes.
  constexpr float kPoison = -12345.0F;
  CheckHip(hipMemcpy(out, std::vector<float>(q_count, kPoison).data(),
                     q_count * 4, hipMemcpyHostToDevice),
           "poison");
  if (!q4::WmmaCausalAttention16(d_q, d_gate, d_k, d_v, mask_ptr, mask_words,
                                 out, n_tokens, start_pos, kHeads, kKvHeads,
                                 kDim, kRatio, nullptr, true))
    throw std::runtime_error("last-tile WMMA attention rejected");
  const auto tail = Download(out, q_count);
  const std::uint32_t tile_rows = masked ? 4 : 16;
  const std::size_t begin =
      std::size_t((n_tokens - 1) / tile_rows * tile_rows) * kQWidth;
  for (std::size_t i = 0; i < q_count; ++i)
    if (i < begin ? tail[i] != kPoison
                  : std::memcmp(&o[i], &tail[i], sizeof(float)) != 0)
      throw std::runtime_error("last-tile WMMA attention changed a row");
  std::cout << "WMMA attention 16 heads, " << n_tokens << " rows at "
            << start_pos << (masked ? " sparse" : " dense")
            << ": worst absolute error " << worst << '\n';
  if (worst > 1e-2)
    throw std::runtime_error("WMMA attention exceeds its tolerance");
  if (q4::WmmaCausalAttention16(d_q, d_gate, d_k, d_v, mask_ptr, mask_words,
                                out, n_tokens, start_pos, 24, kKvHeads, kDim,
                                kRatio, nullptr))
    throw std::runtime_error("WmmaCausalAttention16 accepted zero KV heads");
  return worst;
}

}  // namespace

int main() {
  try {
    for (const std::uint32_t n : kRagged) {
      CheckAttentionProjection(n);
      std::cout << "QKV epilogue 16 heads checked against CPU at " << n
                << " tokens\n";
      CheckSsmProjection(n);
      std::cout << "SSM projection 8192 channels checked against CPU at " << n
                << " tokens\n";
      CheckSsmOut(n);
      // The fused HC pair is a >= 96-token route.
      if (n >= 96) {
        CheckHcDown(n);
        CheckHcMix(n);
        std::cout << "HC down and mix checked against CPU at " << n
                  << " tokens\n";
      }
    }
    for (const std::uint32_t n : {96U, 2049U}) {
      CheckHcDown(n);
      CheckHcMix(n);
      CheckSsmOut(n);
    }
    std::cout << "SSM out four row tiles exact\n";
    std::uint32_t seed = 0x16A77E00U;
    for (const std::uint32_t n : kRagged)
      for (const std::uint32_t start : {0U, 2049U})
        for (const bool masked : {false, true})
          CheckWmmaAttention(n, start, masked, ++seed);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
