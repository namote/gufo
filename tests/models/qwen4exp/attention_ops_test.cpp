#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "src/models/qwen4exp/cpu_ops.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/rope_scaling.hpp"
#include "tests/models/qwen4exp/attention_reference.hpp"
#include "tests/support/kv_reference.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace qfn = gufo::models::qwen4exp;
namespace {

using namespace gufo::tests::attention;
// The per-token kernel accumulates in FP32 over FP16 keys/values; its gated
// output (order one) stays within this of an FP64 evaluation.
constexpr double kFp64Limit = 1e-6;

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
    CheckHip(hipMemset(allocation, 0, bytes()), "hipMemset");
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

template<typename T>
void Upload(HipBuffer<T>* destination, const std::vector<T>& source) {
  CheckHip(hipMemcpy(destination->get(), source.data(), destination->bytes(),
                     hipMemcpyHostToDevice),
           "upload");
}

std::vector<float> Download(HipBuffer<float>* source, std::size_t count) {
  if (count > source->bytes() / sizeof(float))
    throw std::runtime_error("download exceeds attention buffer");
  std::vector<float> values(count);
  CheckHip(hipMemcpy(values.data(), source->get(), count * sizeof(float),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

struct PreparedQueries {
  std::vector<float> queries, gates;
  std::vector<float> tolerance;

  PreparedQueries(std::span<const float> packed, std::span<const float> gamma,
                  unsigned rows, unsigned start, unsigned rotary,
                  const qfn::YarnRope& yarn = {})
      : queries(std::size_t{rows} * kQWidth),
        gates(queries.size()),
        tolerance(queries.size()) {
    const auto stride = packed.size() / rows;
    for (unsigned t = 0; t < rows; ++t) {
      for (unsigned h = 0; h < kHeads; ++h) {
        const auto offset = (std::size_t{t} * kHeads + h) * kDim;
        auto head = std::span(queries).subspan(offset, kDim);
        const float* pair = packed.data() + t * stride + h * 2 * kDim;
        std::copy_n(pair, kDim, head.begin());
        std::copy_n(pair + kDim, kDim, gates.begin() + offset);
        qfn::cpu::RmsNorm(head, gamma.data(), 1e-6F);
        // A rounded phase perturbs each rotary pair in proportion to its
        // norm and frequency. Channels outside the rotary prefix only incur
        // the normalization rounding.
        constexpr float eps = std::numeric_limits<float>::epsilon();
        for (unsigned d = 0; d < kDim; ++d)
          tolerance[offset + d] = 32 * eps * (1.F + std::abs(head[d]));
        for (unsigned j = 0; j < rotary / 2; ++j) {
          const auto half = rotary / 2;
          const float norm = std::hypot(head[j], head[j + half]) * yarn.mscale;
          const float frequency =
              std::pow(1e7F, -2.F * j / rotary) *
              (yarn.enabled ? qfn::YarnPairMultiplier(yarn, j) : 1.F);
          // Device powf is exp2 of an FP32 exponent y = -2j/rotary *
          // log2(theta). Rounding y and log2(theta) leaves up to about
          // 1.5 * ln2 * |y| eps of relative frequency error on top of the
          // 4 eps of exp2 and the YaRN multiply. The extra absolute phase it
          // allows, |y| * 2^-|y| * pos * eps, peaks at 0.53 * pos * eps: the
          // size of the reference's own FP32 angle rounding (0.5 ulp).
          const float exponent = 2.F * j / rotary * std::log2(1e7F);
          const float phase_error =
              j ? (4.F + exponent) * eps * (start + t) * frequency : 0.F;
          tolerance[offset + j] = tolerance[offset + j + half] =
              (1.F + norm) * 32.F * eps + norm * phase_error;
        }
        qfn::cpu::Rope(head.data(), 1, kDim, rotary, start + t, 1e7F, yarn);
      }
    }
  }
  void Check(HipBuffer<float>& q, HipBuffer<float>& g) const {
    const auto actual = Download(&q, queries.size());
    for (unsigned i = 0; i < queries.size(); ++i)
      if (!(std::abs(queries[i] - actual[i]) <= tolerance[i]))
        throw std::runtime_error("prepared query differs from CPU RoPE");
    if (CpuError(gates, Download(&g, gates.size())) != 0)
      throw std::runtime_error(
          "prepared query or unpacked gate differs from F32");
  }
};

void CheckPreparation(std::uint32_t n, std::uint32_t start,
                      std::uint32_t rotary, const qfn::YarnRope& yarn = {}) {
  constexpr std::uint32_t stride = 2 * (kQWidth + kKvWidth);
  const std::size_t count = static_cast<std::size_t>(n) * kQWidth;
  const std::size_t cache_rows = start + n + 2;
  HipBuffer<float> packed(static_cast<std::size_t>(n) * stride);
  HipBuffer<float> q_gamma(kDim), k_gamma(kDim);
  HipBuffer<float> q_out(count), gate_out(count);
  HipBuffer<__half> k_out(cache_rows * kKvWidth), v_out(cache_rows * kKvWidth);
  HipBuffer<__half> k_only(cache_rows * kKvWidth),
      v_only(cache_rows * kKvWidth);
  HipBuffer<float> separate_k(std::size_t{n} * kKvWidth),
      separate_v(std::size_t{n} * kKvWidth);
  HipBuffer<std::uint32_t> pos(1);
  const auto projection = MakeValues(std::size_t{n} * stride, 17, 4.0F);
  Upload(&packed, projection);
  std::vector<float> raw_k(std::size_t{n} * kKvWidth), raw_v(raw_k.size());
  for (std::uint32_t row = 0; row < n; ++row) {
    std::copy_n(projection.data() + std::size_t{row} * stride + 2 * kQWidth,
                kKvWidth, raw_k.data() + std::size_t{row} * kKvWidth);
    std::copy_n(
        projection.data() + std::size_t{row} * stride + 2 * kQWidth + kKvWidth,
        kKvWidth, raw_v.data() + std::size_t{row} * kKvWidth);
  }
  Upload(&separate_v, raw_v);
  auto qg = MakeValues(kDim, 37, 0.5F);
  auto kg = MakeValues(kDim, 91, 0.5F);
  for (auto& x : qg)
    x += 1.0F;
  for (auto& x : kg)
    x += 1.0F;
  Upload(&q_gamma, qg);
  Upload(&k_gamma, kg);

  struct Capture {
    hipStream_t stream{nullptr};
    hipGraph_t graph{nullptr};
    hipGraphExec_t exec{nullptr};
    Capture() {
      CheckHip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
               "preparation stream");
    }
    ~Capture() {
      if (exec)
        (void)hipGraphExecDestroy(exec);
      if (graph)
        (void)hipGraphDestroy(graph);
      (void)hipStreamDestroy(stream);
    }
  } capture;
  // Keep only the written interval on the host. Inspect every preceding and
  // following guard in bounded chunks, including holes left by graph replay.
  std::vector<float> expected_k((n + 1) * kKvWidth),
      expected_v(expected_k.size());
  const auto check_plane = [&](const __half* data, const auto& expected,
                               unsigned rows_written, bool key) {
    std::vector<__half> chunk(64 * kKvWidth);
    for (std::size_t offset = 0; offset < cache_rows * kKvWidth;
         offset += chunk.size()) {
      const auto elements =
          std::min(chunk.size(), cache_rows * kKvWidth - offset);
      CheckHip(hipMemcpy(chunk.data(), data + offset, elements * sizeof(__half),
                         hipMemcpyDeviceToHost),
               "prepared cache");
      for (unsigned j = 0; j < elements; ++j) {
        const auto i = offset + j, pos = i / kKvWidth;
        const float stored = __half2float(chunk[j]);
        if (pos < start || pos >= start + rows_written) {
          if (stored != 0)
            throw std::runtime_error("attention wrote outside its cache rows");
        } else {
          const float value = expected[i - std::size_t{start} * kKvWidth];
          const bool rotates = key && i % kDim < rotary;
          const float bound =
              key ? (1.F + std::abs(value)) * 0x1p-10F +
                        (rotates
                             ? 4.F * pos * std::numeric_limits<float>::epsilon()
                             : 0.F)
                  : 0.F;
          if (!(std::abs(stored - value) <= bound))
            throw std::runtime_error("prepared KV differs from CPU");
        }
      }
    }
  };
  for (std::uint32_t replay = 0; replay < 2; ++replay) {
    const std::vector<std::uint32_t> position{start + replay};
    Upload(&pos, position);
    Upload(&separate_k, raw_k);  // preparation normalizes K in place
    for (unsigned t = 0; t < n; ++t) {
      const auto offset = std::size_t{replay + t} * kKvWidth;
      for (unsigned d = 0; d < kKvWidth; ++d) {
        expected_k[offset + d] = raw_k[t * kKvWidth + d];
        expected_v[offset + d] =
            __half2float(__float2half_rn(raw_v[t * kKvWidth + d]));
      }
      for (unsigned h = 0; h < kKvHeads; ++h) {
        auto head = std::span(expected_k).subspan(offset + h * kDim, kDim);
        qfn::cpu::RmsNorm(head, kg.data(), 1e-6F);
        qfn::cpu::Rope(head.data(), 1, kDim, rotary, start + replay + t, 1e7F,
                       yarn);
      }
    }
    if (replay == 0) {
      CheckHip(
          hipStreamBeginCapture(capture.stream, hipStreamCaptureModeGlobal),
          "preparation capture");
      const bool supported = q::PrepareAttention(
          packed.get(), stride, q_gamma.get(), k_gamma.get(), q_out.get(),
          gate_out.get(), k_out.get(), v_out.get(), n, kHeads, kKvHeads, kDim,
          rotary, pos.get(), 1e7F, 1e-6F, capture.stream, nullptr, false, yarn);
      q::PrepareAttentionKv(separate_k.get(), separate_v.get(), k_gamma.get(),
                            k_only.get(), v_only.get(), n, kKvHeads, kDim,
                            rotary, pos.get(), 1e7F, 1e-6F, capture.stream,
                            nullptr, yarn);
      CheckHip(hipStreamEndCapture(capture.stream, &capture.graph),
               "preparation capture end");
      if (!supported)
        throw std::runtime_error("attention preparation rejected geometry");
      CheckHip(hipGraphInstantiate(&capture.exec, capture.graph, nullptr,
                                   nullptr, 0),
               "preparation instantiate");
    }
    CheckHip(hipGraphLaunch(capture.exec, capture.stream),
             "preparation replay");
    CheckHip(hipStreamSynchronize(capture.stream), "preparation ready");
    PreparedQueries(projection, qg, n, position[0], rotary, yarn)
        .Check(q_out, gate_out);
    for (auto* keys : {k_out.get(), k_only.get()})
      check_plane(keys, expected_k, n + replay, true);
    for (auto* values : {v_out.get(), v_only.get()})
      check_plane(values, expected_v, n + replay, false);
  }
  if (n >= 32) {
    // Each small prefill piece must match the full preparation, including
    // normalization rounding and absolute rotary positions.
    for (const std::uint32_t chunk : {1U, 8U, 9U, 16U, 32U}) {
      for (std::uint32_t off = 0; off < n; off += chunk) {
        Upload(&pos, std::vector<std::uint32_t>{start + 1 + off});
        if (!q::PrepareAttention(
                packed.get() + std::size_t(off) * stride, stride, q_gamma.get(),
                k_gamma.get(), q_out.get() + std::size_t(off) * kQWidth,
                gate_out.get() + std::size_t(off) * kQWidth, k_out.get(),
                v_out.get(), std::min(chunk, n - off), kHeads, kKvHeads, kDim,
                rotary, pos.get(), 1e7F, 1e-6F, nullptr, nullptr, true, yarn))
          throw std::runtime_error("prefill preparation rejected a short tail");
      }
      CheckHip(hipDeviceSynchronize(), "short prefill preparation");
      PreparedQueries(projection, qg, n, start + 1, rotary, yarn)
          .Check(q_out, gate_out);
      check_plane(k_out.get(), expected_k, n + 1, true);
      check_plane(v_out.get(), expected_v, n + 1, false);
    }
  }
  std::cout << "attention preparation n=" << n << " start=" << start
            << " rotary=" << rotary << " yarn=" << yarn.enabled
            << ": verified, including graph positions\n";
}

qfn::YarnRope Yarn(float factor) {
  return qfn::MakeYarnRope({.factor = factor, .original_context = 262144}, 64,
                           1e7F);
}

// HF frequency of pair i in double (same ramp, 1/factor blend).
double HfFrequency(float factor, std::uint32_t i) {
  const double extrapolation = std::pow(1e7, -2.0 * i / 64.0);
  if (factor == 1.0F)
    return extrapolation;
  const double ramp = std::clamp((double(i) - 14.0) / 8.0, 0.0, 1.0);
  return extrapolation * (1.0 - ramp + ramp / factor);
}

// Unit input per pair: the Rope kernel's output is mscale * (cos, sin) of
// the angle, so angle and scale are checked directly against HF.
void CheckPhase(const std::vector<float>& out, const std::vector<double>& pos,
                float factor, const char* label) {
  const double mscale = factor == 1.0F ? 1.0 : 0.1 * std::log(factor) + 1.0;
  for (std::uint32_t i = 0; i < 32; ++i) {
    const double angle = pos[i] * HfFrequency(factor, i);
    const double got = std::atan2(out[i + 32], out[i]);
    const double diff = std::remainder(got - angle, 2.0 * std::numbers::pi);
    const double magnitude = std::hypot(out[i], out[i + 32]);
    if (std::abs(diff) > 1e-6 * angle + 1e-4 ||
        std::abs(magnitude - mscale) > 1e-5 * mscale) {
      throw std::runtime_error(
          std::string(label) + ": pair " + std::to_string(i) + " angle error " +
          std::to_string(diff) + " magnitude " + std::to_string(magnitude));
    }
  }
  for (std::uint32_t i = 64; i < kDim; ++i)
    if (out[i] != 0.25F)
      throw std::runtime_error(std::string(label) + ": tail changed");
}

std::vector<float> UnitPairs() {
  std::vector<float> host(kDim, 0.0F);
  std::fill_n(host.begin(), 32, 1.0F);
  std::fill(host.begin() + 64, host.end(), 0.25F);
  return host;
}

void CheckYarnPhase(float factor, std::uint32_t position) {
  HipBuffer<float> x(kDim);
  HipBuffer<std::uint32_t> pos(1);
  Upload(&x, UnitPairs());
  Upload(&pos, std::vector<std::uint32_t>{position});
  q::Rope(x.get(), 1, 1, kDim, 64, pos.get(), 1e7F, nullptr, nullptr,
          factor == 1.0F ? qfn::YarnRope{} : Yarn(factor));
  CheckHip(hipDeviceSynchronize(), "phase rope");
  CheckPhase(Download(&x, kDim), std::vector<double>(32, position), factor,
             "rope phase");
  std::cout << "rope phase factor=" << factor << " pos=" << position
            << ": HF angle and mscale\n";
}

// mRoPE: pair i reads T, H or W exactly as qwen::vision::RopePosition does.
void CheckYarnVisionPhase(float factor) {
  const std::vector<std::int32_t> thw{300000, 200000, 250000};
  HipBuffer<std::int32_t> positions(3);
  CheckHip(hipMemcpy(positions.get(), thw.data(), 12, hipMemcpyHostToDevice),
           "vision positions");
  const gufo::models::qwen::vision::DeviceRope host_rope{positions.get(), 1, 0};
  HipBuffer<gufo::models::qwen::vision::DeviceRope> rope(1);
  CheckHip(hipMemcpy(rope.get(), &host_rope, sizeof(host_rope),
                     hipMemcpyHostToDevice),
           "vision rope");
  HipBuffer<float> x(kDim);
  HipBuffer<std::uint32_t> pos(1);
  Upload(&x, UnitPairs());
  Upload(&pos, std::vector<std::uint32_t>{0});
  q::Rope(x.get(), 1, 1, kDim, 64, pos.get(), 1e7F, nullptr, rope.get(),
          Yarn(factor));
  CheckHip(hipDeviceSynchronize(), "vision phase rope");
  std::vector<double> coordinate(32);
  for (std::uint32_t i = 0; i < 32; ++i) {
    const int axis = i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0;
    coordinate[i] = thw[axis];
  }
  CheckPhase(Download(&x, kDim), coordinate, factor, "vision rope phase");
  std::cout << "vision rope phase factor=" << factor << ": per-axis YaRN\n";
}

// Relative RMS of the rotated dims, GPU Rope kernel versus cpu::Rope.
double OracleRms(float factor, std::uint32_t position) {
  const auto yarn = factor == 1.0F ? qfn::YarnRope{} : Yarn(factor);
  const auto input = MakeValues(std::size_t(kHeads) * kDim, 0x5EED, 1.0F);
  HipBuffer<float> x(input.size());
  HipBuffer<std::uint32_t> pos(1);
  Upload(&x, input);
  Upload(&pos, std::vector<std::uint32_t>{position});
  q::Rope(x.get(), 1, kHeads, kDim, 64, pos.get(), 1e7F, nullptr, nullptr,
          yarn);
  const auto gpu = Download(&x, input.size());
  auto cpu = input;
  qfn::cpu::Rope(cpu.data(), kHeads, kDim, 64, position, 1e7F, yarn);
  double num = 0.0, den = 0.0;
  for (std::uint32_t h = 0; h < kHeads; ++h)
    for (std::uint32_t i = 0; i < 64; ++i) {
      const auto k = std::size_t(h) * kDim + i;
      num += (double(gpu[k]) - cpu[k]) * (double(gpu[k]) - cpu[k]);
      den += double(cpu[k]) * cpu[k];
    }
  return std::sqrt(num / den);
}

void CheckOracleRms() {
  for (const std::uint32_t position : {1000U, 300000U, 650000U}) {
    const double off = OracleRms(1.0F, position);
    const double on = OracleRms(2.5F, position);
    std::cout << "rope vs CPU oracle pos=" << position << ": relative RMS off "
              << off << " on " << on << '\n';
    if ((position == 1000 && on > 1e-4) || on > 2.0 * off + 1e-5)
      throw std::runtime_error("YaRN rope drifts from the CPU oracle");
  }
}

/// Runs the per-token reference and the fused WMMA route over the same
/// cache and reports the worst absolute error of the gated context.
double Compare(std::uint32_t n_tokens, std::uint32_t start_pos, bool masked,
               std::uint32_t seed, bool sparse = false, bool bounded = false,
               std::uint32_t mask_words_override = 0) {
  const std::uint32_t n_kv = start_pos + n_tokens;
  const std::uint32_t max_blocks = (n_kv + kRatio - 1) / kRatio;
  const std::uint32_t mask_words =
      mask_words_override != 0 ? mask_words_override : (max_blocks + 31) / 32;
  const std::size_t q_count = static_cast<std::size_t>(n_tokens) * kQWidth;
  const std::size_t kv_count = static_cast<std::size_t>(n_kv) * kKvWidth;

  const auto qv = MakeValues(q_count, seed, 4.0F);
  const auto gate = MakeValues(q_count, seed ^ 0x5555U, 3.0F);
  const auto kf = MakeValues(kv_count, seed ^ 0xAAAAU, 1.0F);
  const auto vf = MakeValues(kv_count, seed ^ 0x3333U, 1.0F);
  std::vector<__half> kh(kv_count);
  std::vector<__half> vh(kv_count);
  for (std::size_t i = 0; i < kv_count; ++i) {
    kh[i] = __float2half(kf[i]);
    vh[i] = __float2half(vf[i]);
  }
  std::vector<std::uint32_t> mask(static_cast<std::size_t>(n_tokens) *
                                  mask_words);
  std::uint32_t state = seed ^ 0x77777777U;
  for (std::uint32_t& word : mask) {
    word = NextRandom(&state) & NextRandom(&state);
    if (sparse) {
      // About one block in sixteen: most 16-key tiles are unselected for a
      // whole query block, which is what the tile skipping is for.
      word &= NextRandom(&state) & NextRandom(&state);
    }
  }
  if (bounded) {
    std::fill(mask.begin(), mask.end(), 0);
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      const auto complete = (start_pos + t + 1) / kRatio;
      std::uint32_t selected = 0;
      while (selected < std::min(512U, complete)) {
        const auto block = NextRandom(&state) % complete;
        auto& word =
            mask[static_cast<std::size_t>(t) * mask_words + block / 32];
        const auto bit = 1U << (block % 32);
        if ((word & bit) == 0) {
          word |= bit;
          ++selected;
        }
      }
    }
  }

  HipBuffer<float> d_q(q_count);
  HipBuffer<float> d_gate(q_count);
  HipBuffer<__half> d_k(kv_count);
  HipBuffer<__half> d_v(kv_count);
  HipBuffer<std::uint32_t> d_mask(mask.size());
  HipBuffer<std::uint32_t> d_pos(1);
  HipBuffer<float> d_ref(q_count);
  HipBuffer<float> d_wmma(q_count);
  Upload(&d_q, qv);
  Upload(&d_gate, gate);
  Upload(&d_k, kh);
  Upload(&d_v, vh);
  Upload(&d_mask, mask);
  Upload(&d_pos, std::vector<std::uint32_t>{start_pos});
  const std::uint32_t* mask_ptr = masked ? d_mask.get() : nullptr;

  q::Attention(d_q.get(), d_k.get(), d_v.get(), mask_ptr, mask_words,
               d_ref.get(), nullptr, 1, n_tokens, d_pos.get(), kHeads, kKvHeads,
               kDim, kRatio, nullptr);
  q::SigmoidMul(d_ref.get(), d_gate.get(), q_count, nullptr);
  const auto exact = ReferenceAttention<double>(
      qv, gate, kh, vh, masked ? mask.data() : nullptr, mask_words, n_tokens,
      start_pos);
  // The split-key form of the reference must match its single-block form
  // (log-sum-exp merge), the way decode runs it.
  {
    constexpr std::uint32_t kSplits = 8;
    HipBuffer<float> d_split(q_count);
    HipBuffer<float> d_partials(static_cast<std::size_t>(n_tokens) * kHeads *
                                kSplits * (kDim + 2));
    q::Attention(d_q.get(), d_k.get(), d_v.get(), mask_ptr, mask_words,
                 d_split.get(), d_partials.get(), kSplits, n_tokens,
                 d_pos.get(), kHeads, kKvHeads, kDim, kRatio, nullptr);
    q::SigmoidMul(d_split.get(), d_gate.get(), q_count, nullptr);
    CheckHip(hipDeviceSynchronize(), "split attention");
    const auto a = Download(&d_ref, q_count);
    const auto b = Download(&d_split, q_count);
    const auto single_error = CpuError(exact, a);
    const auto split_error = CpuError(exact, b);
    std::cout << "CPU max absolute error single " << single_error << " split "
              << split_error << '\n';
    if (std::max(single_error, split_error) > kFp64Limit)
      throw std::runtime_error("per-token attention exceeds its CPU limit");
  }
  if (!q::WmmaCausalAttention(d_q.get(), d_gate.get(), d_k.get(), d_v.get(),
                              mask_ptr, mask_words, d_wmma.get(), n_tokens,
                              start_pos, kHeads, kKvHeads, kDim, kRatio,
                              nullptr)) {
    throw std::runtime_error("WMMA attention rejected the model geometry");
  }
  CheckHip(hipDeviceSynchronize(), "attention synchronization");

  const auto out = Download(&d_wmma, q_count);
  if (!q::WmmaCausalAttention(d_q.get(), d_gate.get(), d_k.get(), d_v.get(),
                              mask_ptr, mask_words, d_wmma.get(), n_tokens,
                              start_pos, kHeads, kKvHeads, kDim, kRatio,
                              nullptr)) {
    throw std::runtime_error("WMMA attention replay rejected the geometry");
  }
  const auto replay = Download(&d_wmma, q_count);
  double worst = std::max(CpuError(exact, out), CpuError(exact, replay));
  {
    // The EXL3 prefill route reads the gate from the packed [q | gate]
    // projection rows (gate_stride): the same bytes as the unpacked copy.
    // Query halves hold poison; the kernel must read only the gate halves.
    const std::size_t pair_width = 2 * kQWidth;
    std::vector<float> packed(static_cast<std::size_t>(n_tokens) * pair_width,
                              -54321.0F);
    for (std::uint32_t t = 0; t < n_tokens; ++t)
      for (std::uint32_t h = 0; h < kHeads; ++h)
        std::memcpy(&packed[t * pair_width + (2 * h + 1) * kDim],
                    &gate[(static_cast<std::size_t>(t) * kHeads + h) * kDim],
                    kDim * sizeof(float));
    HipBuffer<float> d_packed(packed.size());
    Upload(&d_packed, packed);
    // Each packed call writes its own poisoned output, so a missing store
    // cannot leave the expected bytes behind.
    constexpr float kPackedPoison = -23456.0F;
    HipBuffer<float> d_packed_out(q_count);
    const auto packed_call = [&](std::uint32_t first, std::uint32_t rows,
                                 bool last, const float* gate_base,
                                 std::uint32_t stride, float* target) {
      const std::size_t q_offset = std::size_t{first} * kQWidth;
      const std::uint32_t* rows_mask =
          mask_ptr != nullptr ? mask_ptr + std::size_t{first} * mask_words
                              : nullptr;
      if (!q::WmmaCausalAttention(
              d_q.get() + q_offset, gate_base, d_k.get(), d_v.get(), rows_mask,
              mask_words, target + q_offset, rows, start_pos + first, kHeads,
              kKvHeads, kDim, kRatio, nullptr, last, nullptr, nullptr, stride))
        throw std::runtime_error("packed-gate attention rejected the geometry");
      CheckHip(hipDeviceSynchronize(), "packed-gate attention");
    };
    const auto pair = static_cast<std::uint32_t>(pair_width);
    const auto packed_gate = [&](std::uint32_t first) {
      return d_packed.get() + std::size_t{first} * pair_width + kDim;
    };
    // Whole batch.
    Upload(&d_packed_out, std::vector<float>(q_count, kPackedPoison));
    packed_call(0, n_tokens, false, packed_gate(0), pair, d_packed_out.get());
    const auto strided = Download(&d_packed_out, q_count);
    worst = std::max(worst, CpuError(exact, strided));
    // last_only: only the final query tile is written, as with the unpacked
    // gate; every earlier row keeps its poison.
    Upload(&d_packed_out, std::vector<float>(q_count, kPackedPoison));
    packed_call(0, n_tokens, true, packed_gate(0), pair, d_packed_out.get());
    {
      const auto tail = Download(&d_packed_out, q_count);
      const std::uint32_t tile_rows = mask_ptr ? 4 : 16;
      const std::size_t begin =
          static_cast<std::size_t>((n_tokens - 1) / tile_rows * tile_rows) *
          kQWidth;
      worst = std::max(worst, CpuError(exact, tail, begin, kPackedPoison));
    }
    // A later subspan (the checkpoint split's second launch): packed and
    // unpacked gates at the same offset give the same bytes, and rows
    // before the span stay untouched.
    if (n_tokens > 1) {
      const std::uint32_t first = n_tokens / 3 + 1;
      const std::uint32_t rows = n_tokens - first;
      HipBuffer<float> d_span_ref(q_count);
      Upload(&d_span_ref, std::vector<float>(q_count, kPackedPoison));
      Upload(&d_packed_out, std::vector<float>(q_count, kPackedPoison));
      packed_call(first, rows, false,
                  d_gate.get() + std::size_t{first} * kQWidth, 0,
                  d_span_ref.get());
      packed_call(first, rows, false, packed_gate(first), pair,
                  d_packed_out.get());
      const auto span_ref = Download(&d_span_ref, q_count);
      const auto span = Download(&d_packed_out, q_count);
      for (const auto* values : {&span_ref, &span})
        worst = std::max(worst,
                         CpuError(exact, *values, std::size_t{first} * kQWidth,
                                  kPackedPoison));
      // The same span with last_only (the sparse half of a dense/sparse
      // split): only its final tile, relative to `first`, is written.
      Upload(&d_span_ref, std::vector<float>(q_count, kPackedPoison));
      Upload(&d_packed_out, std::vector<float>(q_count, kPackedPoison));
      packed_call(first, rows, true,
                  d_gate.get() + std::size_t{first} * kQWidth, 0,
                  d_span_ref.get());
      packed_call(first, rows, true, packed_gate(first), pair,
                  d_packed_out.get());
      const auto last_ref = Download(&d_span_ref, q_count);
      const auto last = Download(&d_packed_out, q_count);
      const std::uint32_t tile_rows = mask_ptr ? 4 : 16;
      const std::size_t begin =
          (first +
           static_cast<std::size_t>((rows - 1) / tile_rows * tile_rows)) *
          kQWidth;
      for (const auto* values : {&last_ref, &last})
        worst = std::max(worst, CpuError(exact, *values, begin, kPackedPoison));
    }
  }
  {
    constexpr float poison = -12345.0F;
    Upload(&d_wmma, std::vector<float>(q_count, poison));
    if (!q::WmmaCausalAttention(d_q.get(), d_gate.get(), d_k.get(), d_v.get(),
                                mask_ptr, mask_words, d_wmma.get(), n_tokens,
                                start_pos, kHeads, kKvHeads, kDim, kRatio,
                                nullptr, true)) {
      throw std::runtime_error("last-tile attention rejected the geometry");
    }
    const auto tail = Download(&d_wmma, q_count);
    const std::uint32_t tile_rows = mask_ptr ? 4 : 16;
    const std::size_t begin =
        static_cast<std::size_t>((n_tokens - 1) / tile_rows * tile_rows) *
        kQWidth;
    worst = std::max(worst, CpuError(exact, tail, begin, poison));
  }
  return worst;
}

/// Selected blocks for one query row, given its complete-block count.
using BlockPattern =
    std::function<void(std::uint32_t, std::vector<std::uint32_t>*)>;

/// The per-token kernel against FP64 on a structured selection, in its
/// single-block form and split 1, 3 and 8 ways. The masks are built so the
/// sparse path's 1024-block compaction windows and 64-block key tiles meet
/// their edge cases: tiles that straddle windows, a carried partial tile of
/// every size, a single partial tile, and a ninth tile that wraps a split.
void CheckStructured(const char* name, std::uint32_t n_tokens,
                     std::uint32_t start_pos, const BlockPattern& pattern,
                     std::uint32_t seed, std::uint32_t ratio = kRatio) {
  const std::uint32_t n_kv = start_pos + n_tokens;
  const std::uint32_t max_blocks = (n_kv + ratio - 1) / ratio;
  const std::uint32_t mask_words = (max_blocks + 31) / 32;
  const std::size_t q_count = static_cast<std::size_t>(n_tokens) * kQWidth;
  const std::size_t kv_count = static_cast<std::size_t>(n_kv) * kKvWidth;
  const auto qv = MakeValues(q_count, seed, 4.0F);
  const auto gate = MakeValues(q_count, seed ^ 0x5555U, 3.0F);
  std::vector<__half> kh(kv_count);
  std::vector<__half> vh(kv_count);
  {
    const auto kf = MakeValues(kv_count, seed ^ 0xAAAAU, 1.0F);
    const auto vf = MakeValues(kv_count, seed ^ 0x3333U, 1.0F);
    for (std::size_t i = 0; i < kv_count; ++i) {
      kh[i] = __float2half(kf[i]);
      vh[i] = __float2half(vf[i]);
    }
  }
  std::vector<std::uint32_t> mask(static_cast<std::size_t>(n_tokens) *
                                  mask_words);
  std::vector<std::uint32_t> blocks;
  std::size_t selected = 0;
  std::size_t most = 1;
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const std::uint32_t complete = (start_pos + t + 1) / ratio;
    blocks.clear();
    pattern(complete, &blocks);
    for (const std::uint32_t b : blocks) {
      if (b >= complete) {
        throw std::runtime_error("structured mask selects past the context");
      }
      mask[static_cast<std::size_t>(t) * mask_words + b / 32] |= 1U << (b % 32);
    }
    selected += blocks.size();
    most = std::max(most, blocks.size());
  }
  const auto exact = ReferenceAttention<double>(
      qv, gate, kh, vh, mask.data(), mask_words, n_tokens, start_pos, ratio);
  // Both the list path (ratio 4 only) and the mask walk use the CPU oracle. The
  // adversarial patterns select more than the indexer's 512-block budget, so
  // the lists get room for the largest row: that keeps every carry and window
  // edge in play, and the capacity guard is not what is being tested here.
  const std::uint32_t list_capacity = static_cast<std::uint32_t>(most);
  HipBuffer<std::uint32_t> d_lists(static_cast<std::size_t>(n_tokens) *
                                   list_capacity);
  HipBuffer<std::uint32_t> d_counts(n_tokens);

  HipBuffer<float> d_q(q_count);
  HipBuffer<float> d_gate(q_count);
  HipBuffer<__half> d_k(kv_count);
  HipBuffer<__half> d_v(kv_count);
  HipBuffer<std::uint32_t> d_mask(mask.size());
  HipBuffer<std::uint32_t> d_pos(1);
  HipBuffer<float> d_out(q_count);
  Upload(&d_q, qv);
  Upload(&d_gate, gate);
  Upload(&d_k, kh);
  Upload(&d_v, vh);
  Upload(&d_mask, mask);
  Upload(&d_pos, std::vector<std::uint32_t>{start_pos});
  std::cout << "structured " << name << " ratio=" << ratio << " n=" << n_tokens
            << " start=" << start_pos << " blocks/row=" << selected / n_tokens
            << " FP64 worst absolute error";
  double worst = 0.0;
  for (const std::uint32_t splits : {0U, 1U, 3U, 8U}) {
    HipBuffer<float> d_partials(static_cast<std::size_t>(n_tokens) * kHeads *
                                std::max(splits, 1U) * (kDim + 2));
    q::Attention(d_q.get(), d_k.get(), d_v.get(), d_mask.get(), mask_words,
                 d_out.get(), splits == 0 ? nullptr : d_partials.get(), splits,
                 n_tokens, d_pos.get(), kHeads, kKvHeads, kDim, ratio, nullptr);
    q::SigmoidMul(d_out.get(), d_gate.get(), q_count, nullptr);
    CheckHip(hipDeviceSynchronize(), "structured attention");
    const auto out = Download(&d_out, q_count);
    if (ratio == kRatio) {
      HipBuffer<float> d_list(q_count);
      q::Attention(d_q.get(), d_k.get(), d_v.get(), d_mask.get(), mask_words,
                   d_list.get(), splits == 0 ? nullptr : d_partials.get(),
                   splits, n_tokens, d_pos.get(), kHeads, kKvHeads, kDim, ratio,
                   nullptr, d_lists.get(), d_counts.get(), list_capacity);
      q::SigmoidMul(d_list.get(), d_gate.get(), q_count, nullptr);
      CheckHip(hipDeviceSynchronize(), "structured list attention");
      const auto list = Download(&d_list, q_count);
      worst = std::max(worst, CpuError(exact, list));
    }
    const auto error = CpuError(exact, out);
    std::cout << (splits == 0 ? " single "
                              : " split" + std::to_string(splits) + " ")
              << error;
    worst = std::max(worst, error);
  }
  std::cout << '\n';
  if (worst > kFp64Limit) {
    throw std::runtime_error("structured attention exceeds its FP64 limit");
  }
}

/// The compacted-selection route against the mask walk. Random masks of at
/// most the 512-block budget per row (a short context selects every block):
/// each output must satisfy the CPU limit, single-block and split eight ways.
void CheckLists(std::uint32_t n_tokens, std::uint32_t start_pos,
                std::uint32_t seed) {
  constexpr std::uint32_t kBudget = 512;
  const std::uint32_t n_kv = start_pos + n_tokens;
  const std::uint32_t max_blocks = (n_kv + kRatio - 1) / kRatio;
  const std::uint32_t mask_words = (max_blocks + 31) / 32;
  const std::size_t q_count = static_cast<std::size_t>(n_tokens) * kQWidth;
  const std::size_t kv_count = static_cast<std::size_t>(n_kv) * kKvWidth;
  const auto qv = MakeValues(q_count, seed, 4.0F);
  const auto gate = MakeValues(q_count, seed ^ 0x5555U, 3.0F);
  std::vector<__half> kh(kv_count);
  std::vector<__half> vh(kv_count);
  {
    const auto kf = MakeValues(kv_count, seed ^ 0xAAAAU, 1.0F);
    const auto vf = MakeValues(kv_count, seed ^ 0x3333U, 1.0F);
    for (std::size_t i = 0; i < kv_count; ++i) {
      kh[i] = __float2half(kf[i]);
      vh[i] = __float2half(vf[i]);
    }
  }
  std::vector<std::uint32_t> mask(static_cast<std::size_t>(n_tokens) *
                                  mask_words);
  std::uint32_t state = seed ^ 0x77777777U;
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const std::uint32_t complete = (start_pos + t + 1) / kRatio;
    std::uint32_t* row = mask.data() + static_cast<std::size_t>(t) * mask_words;
    if (complete <= kBudget) {
      // The selector marks every word of a row that fits its budget.
      std::fill(row, row + mask_words, 0xFFFFFFFFU);
      continue;
    }
    // Rows alternate between the full budget and a random smaller count.
    const std::uint32_t want =
        t % 2 == 0 ? kBudget : 1 + NextRandom(&state) % kBudget;
    for (std::uint32_t selected = 0; selected < want;) {
      const auto block = NextRandom(&state) % complete;
      if ((row[block / 32] & (1U << (block % 32))) == 0) {
        row[block / 32] |= 1U << (block % 32);
        ++selected;
      }
    }
  }
  const auto exact = ReferenceAttention<double>(
      qv, gate, kh, vh, mask.data(), mask_words, n_tokens, start_pos);

  HipBuffer<float> d_q(q_count);
  HipBuffer<float> d_gate(q_count);
  HipBuffer<__half> d_k(kv_count);
  HipBuffer<__half> d_v(kv_count);
  HipBuffer<std::uint32_t> d_mask(mask.size());
  HipBuffer<std::uint32_t> d_pos(1);
  HipBuffer<std::uint32_t> d_lists(static_cast<std::size_t>(n_tokens) *
                                   kBudget);
  HipBuffer<std::uint32_t> d_counts(n_tokens);
  Upload(&d_q, qv);
  Upload(&d_gate, gate);
  Upload(&d_k, kh);
  Upload(&d_v, vh);
  Upload(&d_mask, mask);
  Upload(&d_pos, std::vector<std::uint32_t>{start_pos});
  std::cout << "lists n=" << n_tokens << " start=" << start_pos;
  for (const std::uint32_t splits : {0U, 8U}) {
    const std::uint32_t z = std::max(splits, 1U);
    HipBuffer<float> d_partials(static_cast<std::size_t>(n_tokens) * kHeads *
                                z * (kDim + 2));
    HipBuffer<float> d_walk(q_count);
    HipBuffer<float> d_list(q_count);
    float* partials = splits == 0 ? nullptr : d_partials.get();
    q::Attention(d_q.get(), d_k.get(), d_v.get(), d_mask.get(), mask_words,
                 d_walk.get(), partials, splits, n_tokens, d_pos.get(), kHeads,
                 kKvHeads, kDim, kRatio, nullptr);
    q::Attention(d_q.get(), d_k.get(), d_v.get(), d_mask.get(), mask_words,
                 d_list.get(), partials, splits, n_tokens, d_pos.get(), kHeads,
                 kKvHeads, kDim, kRatio, nullptr, d_lists.get(), d_counts.get(),
                 kBudget);
    q::SigmoidMul(d_walk.get(), d_gate.get(), q_count, nullptr);
    q::SigmoidMul(d_list.get(), d_gate.get(), q_count, nullptr);
    CheckHip(hipDeviceSynchronize(), "list attention");
    const auto walk = Download(&d_walk, q_count);
    const auto list = Download(&d_list, q_count);
    const auto error = std::max(CpuError(exact, walk), CpuError(exact, list));
    std::cout << (splits == 0 ? " single " : " split8 ") << error;
    if (error > kFp64Limit) {
      throw std::runtime_error("list attention exceeds its FP64 limit");
    }
  }
  std::cout << "\n";
}

// The position is a device value while the host sizes the mask rows. A
// position past a row must attend as if the blocks after it were not
// selected, without reading the words that follow the row.
void CheckPositionPastMask() {
  constexpr std::uint32_t kBudget = 512;
  constexpr std::uint32_t mask_words = 20, start_pos = 4 * 32 * 26 + 2;
  constexpr std::uint32_t wide_words = 32, guard = 64;
  constexpr std::uint32_t n_kv = start_pos + 1;
  const std::size_t kv_count = static_cast<std::size_t>(n_kv) * kKvWidth;
  const auto qv = MakeValues(kQWidth, 0x9A5C0DE5U, 4.0F);
  std::vector<__half> kh(kv_count);
  std::vector<__half> vh(kv_count);
  {
    const auto kf = MakeValues(kv_count, 0x6B1D7A11U, 1.0F);
    const auto vf = MakeValues(kv_count, 0x1F00D5EDU, 1.0F);
    for (std::size_t i = 0; i < kv_count; ++i) {
      kh[i] = __float2half(kf[i]);
      vh[i] = __float2half(vf[i]);
    }
  }
  // Every fourth block of the row is selected. Past the row, the narrow
  // mask is followed by guard words that would select every block; the
  // wide mask selects none of them.
  std::vector<std::uint32_t> narrow(mask_words + guard, 0xFFFFFFFFU);
  std::vector<std::uint32_t> wide(wide_words, 0U);
  for (std::uint32_t w = 0; w < mask_words; ++w)
    narrow[w] = wide[w] = 0x11111111U;
  HipBuffer<float> d_q(kQWidth);
  HipBuffer<__half> d_k(kv_count);
  HipBuffer<__half> d_v(kv_count);
  HipBuffer<std::uint32_t> d_narrow(narrow.size());
  HipBuffer<std::uint32_t> d_wide(wide.size());
  HipBuffer<std::uint32_t> d_pos(1);
  HipBuffer<std::uint32_t> d_lists(kBudget);
  HipBuffer<std::uint32_t> d_counts(1);
  Upload(&d_q, qv);
  Upload(&d_k, kh);
  Upload(&d_v, vh);
  Upload(&d_narrow, narrow);
  Upload(&d_wide, wide);
  Upload(&d_pos, std::vector<std::uint32_t>{start_pos});
  for (const std::uint32_t splits : {0U, 8U}) {
    HipBuffer<float> d_partials(static_cast<std::size_t>(kHeads) *
                                std::max(splits, 1U) * (kDim + 2));
    float* partials = splits == 0 ? nullptr : d_partials.get();
    const auto attend = [&](HipBuffer<std::uint32_t>& mask, std::uint32_t words,
                            bool lists) {
      HipBuffer<float> d_out(kQWidth);
      q::Attention(d_q.get(), d_k.get(), d_v.get(), mask.get(), words,
                   d_out.get(), partials, splits, 1, d_pos.get(), kHeads,
                   kKvHeads, kDim, kRatio, nullptr,
                   lists ? d_lists.get() : nullptr,
                   lists ? d_counts.get() : nullptr, lists ? kBudget : 0);
      CheckHip(hipDeviceSynchronize(), "attention past the mask row");
      return Download(&d_out, kQWidth);
    };
    const auto reference = ReferenceAttention<float>(
        qv, {}, kh, vh, narrow.data(), mask_words, 1, start_pos);
    for (const auto& out : {attend(d_wide, wide_words, false),
                            attend(d_narrow, mask_words, false),
                            attend(d_narrow, mask_words, true)}) {
      if (CpuError(reference, out) > 32 * std::numeric_limits<float>::epsilon())
        throw std::runtime_error("attention read past its mask row");
    }
  }
  std::cout << "attention past " << mask_words * 32
            << " mask bits: walk and lists ignore the following words\n";
}

// A packed pass's sessions attend in one gathered launch per per-query shape:
// each session's rows must equal its own Attention launch to the bit, across
// row counts (two- and four-head groups), positions, dense rows and compacted
// sparse lists, with several sessions of one shape in a launch.
void CheckGathered() {
  namespace attn = gufo::hip::attention;
  constexpr std::uint32_t kBudget = 512, kSplits = 8, mask_words = 96;
  struct Lane {
    std::uint32_t n, start;
    bool sparse;
    std::unique_ptr<HipBuffer<float>> q, own, gathered;
    std::unique_ptr<HipBuffer<__half>> k, v;
    std::unique_ptr<HipBuffer<std::uint32_t>> mask, pos;
  };
  // Launch order: two sessions of one shape share a launch; the others
  // each start one.
  std::vector<Lane> lanes;
  for (const auto& [n, start, sparse] :
       {std::tuple{3U, 9000U, false}, std::tuple{4U, 700U, false},
        std::tuple{1U, 5000U, false}, std::tuple{5U, 8190U, true},
        std::tuple{2U, 6001U, true}})
    lanes.push_back({n, start, sparse});
  std::uint32_t seed = 0x6A7E0001U, total = 0;
  for (auto& lane : lanes) {
    const std::uint32_t n_kv = lane.start + lane.n;
    const std::size_t q_count = std::size_t{lane.n} * kQWidth,
                      kv_count = std::size_t{n_kv} * kKvWidth;
    lane.q = std::make_unique<HipBuffer<float>>(q_count);
    lane.own = std::make_unique<HipBuffer<float>>(q_count);
    lane.gathered = std::make_unique<HipBuffer<float>>(q_count);
    lane.k = std::make_unique<HipBuffer<__half>>(kv_count);
    lane.v = std::make_unique<HipBuffer<__half>>(kv_count);
    lane.mask = std::make_unique<HipBuffer<std::uint32_t>>(std::size_t{lane.n} *
                                                           mask_words);
    lane.pos = std::make_unique<HipBuffer<std::uint32_t>>(1);
    Upload(lane.q.get(), MakeValues(q_count, seed++, 4.0F));
    for (auto* cache : {lane.k.get(), lane.v.get()}) {
      const auto values = MakeValues(kv_count, seed++, 1.0F);
      std::vector<__half> half(kv_count);
      for (std::size_t i = 0; i < kv_count; ++i)
        half[i] = __float2half(values[i]);
      Upload(cache, half);
    }
    // Sparse rows select a random budget of their complete blocks.
    std::vector<std::uint32_t> mask(std::size_t{lane.n} * mask_words);
    std::uint32_t state = seed++;
    for (std::uint32_t t = 0; lane.sparse && t < lane.n; ++t) {
      const std::uint32_t complete = (lane.start + t + 1) / kRatio;
      auto* row = mask.data() + std::size_t{t} * mask_words;
      for (std::uint32_t selected = 0; selected < kBudget;) {
        const auto block = NextRandom(&state) % complete;
        if ((row[block / 32] & (1U << (block % 32))) == 0) {
          row[block / 32] |= 1U << (block % 32);
          ++selected;
        }
      }
    }
    Upload(lane.mask.get(), mask);
    Upload(lane.pos.get(), std::vector<std::uint32_t>{lane.start});
    total += lane.n;
  }
  // Each session alone, as its own program launches it.
  HipBuffer<float> partials(std::size_t{total} * kHeads * kSplits * (kDim + 2));
  HipBuffer<std::uint32_t> lists(std::size_t{total} * kBudget);
  HipBuffer<std::uint32_t> counts(total);
  std::vector<q::GatheredQueries> items;
  for (auto& lane : lanes) {
    q::Attention(
        lane.q->get(), lane.k->get(), lane.v->get(),
        lane.sparse ? lane.mask->get() : nullptr, mask_words, lane.own->get(),
        partials.get(), kSplits, lane.n, lane.pos->get(), kHeads, kKvHeads,
        kDim, kRatio, nullptr, lane.sparse ? lists.get() : nullptr,
        lane.sparse ? counts.get() : nullptr, lane.sparse ? kBudget : 0);
    items.push_back(
        {.q = lane.q->get(),
         .out = lane.gathered->get(),
         .mask = lane.sparse ? lane.mask->get() : nullptr,
         .start_pos = lane.pos->get(),
         .k_cache = lane.k->get(),
         .v_cache = lane.v->get(),
         .rows = lane.n,
         .shape = attn::PerQueryClass(lane.n <= 2, lane.sparse, true)});
  }
  CheckHip(hipDeviceSynchronize(), "per-session attention");
  q::GatheredAttention(items, mask_words, partials.get(), kSplits, lists.get(),
                       counts.get(), kBudget, kHeads, kKvHeads, kDim, kRatio, 0,
                       0, nullptr);
  CheckHip(hipDeviceSynchronize(), "gathered attention");
  for (auto& lane : lanes) {
    const std::size_t count = std::size_t{lane.n} * kQWidth;
    const auto own = Download(lane.own.get(), count);
    const auto gathered = Download(lane.gathered.get(), count);
    if (std::memcmp(own.data(), gathered.data(), count * sizeof(float)) != 0)
      throw std::runtime_error("gathered attention differs from its session");
  }
  std::cout << "gathered attention: " << lanes.size()
            << " sessions equal their own launches\n";
}

void CheckChunks(std::uint32_t n, std::uint32_t split) {
  const std::size_t count = std::size_t(n) * kQWidth;
  HipBuffer<float> queries(count), gates(count), full(count), chunked(count);
  HipBuffer<__half> keys(std::size_t(n) * kKvWidth),
      values(std::size_t(n) * kKvWidth);
  const auto qv = MakeValues(count, 412, 4.0F),
             gv = MakeValues(count, 721, 3.0F);
  Upload(&queries, qv);
  Upload(&gates, gv);
  const auto make_half = [&](unsigned seed) {
    const auto f = MakeValues(std::size_t(n) * kKvWidth, seed, 1.0F);
    std::vector<__half> half(f.size());
    std::transform(f.begin(), f.end(), half.begin(),
                   [](float x) { return __float2half(x); });
    return half;
  };
  const auto kh = make_half(891), vh = make_half(347);
  Upload(&keys, kh);
  Upload(&values, vh);
  const auto run = [&](std::uint32_t start, std::uint32_t rows, float* out) {
    const auto offset = std::size_t(start) * kQWidth;
    if (!q::WmmaCausalAttention(queries.get() + offset, gates.get() + offset,
                                keys.get(), values.get(), nullptr, 0,
                                out + offset, rows, start, kHeads, kKvHeads,
                                kDim, kRatio, nullptr)) {
      throw std::runtime_error("chunk attention rejected geometry");
    }
  };
  run(0, n, full.get());
  run(0, split, chunked.get());
  run(split, n - split, chunked.get());
  const auto a = Download(&full, count);
  const auto b = Download(&chunked, count);
  double error = 0;
  for (unsigned r = 0; r < n; ++r) {
    const auto first = std::size_t{r} * kQWidth;
    const auto x = std::span(a).subspan(first, kQWidth),
               y = std::span(b).subspan(first, kQWidth);
    if (r && r + 1 != split && r != split && r + 1 != n &&
        std::equal(x.begin(), x.end(), y.begin(),
                   [](float u, float v) { return std::isfinite(u) && u == v; }))
      continue;
    const auto exact = ReferenceAttention<double>(
        std::span(qv).subspan(first, kQWidth),
        std::span(gv).subspan(first, kQWidth), kh, vh, nullptr, 0, 1, r);
    error = std::max({error, CpuError(exact, x), CpuError(exact, y)});
  }
  std::cout << "chunk attention n=" << n << " split=" << split
            << " CPU max error=" << error << '\n';
  if (!(error < 2e-2))
    throw std::runtime_error("chunked attention exceeds CPU limit");
}

// Ragged widths, several KV heads and more splits than some visible rows.
void CheckSelectedShape(unsigned heads, unsigned kv_heads, unsigned dim,
                        bool wmma) {
  constexpr unsigned rows = 5, start = 7, ratio = 4, splits = 3;
  const auto count = std::size_t{rows} * heads * dim;
  const auto cache_size = std::size_t{rows + start} * kv_heads * dim;
  auto qv = MakeValues(count, 419, .7F);
  const auto keys = MakeValues(cache_size, 107, .7F),
             values = MakeValues(cache_size, 17, .7F);
  std::vector<__half> kh(keys.begin(), keys.end()),
      vh(values.begin(), values.end());
  std::vector<unsigned> mask{0, 1, 2, 0, 5};
  HipBuffer<float> queries(count), result(count),
      partial(std::size_t{rows} * heads * splits * (dim + 2));
  HipBuffer<__half> k(cache_size), v(cache_size);
  HipBuffer<unsigned> selection(rows), pos(1);
  Upload(&queries, qv);
  Upload(&k, kh);
  Upload(&v, vh);
  Upload(&selection, mask);
  Upload(&pos, std::vector<unsigned>{start});
  const auto expected = ReferenceAttention<float>(
      qv, {}, kh, vh, mask.data(), 1, rows, start, ratio, heads, kv_heads, dim);
  Upload(&result, std::vector<float>(count, NAN));
  q::Attention(queries.get(), k.get(), v.get(), selection.get(), 1,
               result.get(), partial.get(), splits, rows, pos.get(), heads,
               kv_heads, dim, ratio, nullptr);
  if (!(CpuError(expected, Download(&result, count)) < kFp64Limit))
    throw std::runtime_error("selected per-query geometry differs from CPU");
  if (!wmma)
    return;
  Upload(&result, std::vector<float>(count, NAN));
  if (!q::WmmaCausalAttention(queries.get(), nullptr, k.get(), v.get(),
                              selection.get(), 1, result.get(), rows, start,
                              heads, kv_heads, dim, ratio, nullptr) ||
      !(CpuError(expected, Download(&result, count)) < 2e-2))
    throw std::runtime_error("packed grouped WMMA geometry differs from CPU");
}

void CheckWmmaLiveExtent() {
  HipBuffer<float> qv(kQWidth), gate(kQWidth), out(kQWidth);
  HipBuffer<__half> k(kKvWidth), v(kKvWidth);
  HipBuffer<std::uint32_t> mask(3200);
  const auto accepts = [&](std::uint32_t n, std::uint32_t start,
                           std::uint32_t words) {
    return q::WmmaCausalAttention(qv.get(), gate.get(), k.get(), v.get(),
                                  mask.get(), words, out.get(), n, start,
                                  kHeads, kKvHeads, kDim, kRatio, nullptr);
  };
  // 262,141 + 4 visible tokens need 65,537 blocks = 2,049 words.
  if (accepts(4, 262141, 3200))
    throw std::runtime_error("WMMA accepted a live extent past 2048 words");
  // A row stride narrower than the live extent is a caller error.
  if (accepts(4, 131069, 1024))
    throw std::runtime_error("WMMA accepted a stride below the live extent");
  std::cout << "WMMA live extent: rejects past 262,144 visible tokens\n";
}

/// A session's K/V and pooled indexer rows behind a scrambled block table
/// (kernels.hpp kKvPooledRatio): 256-token blocks of a pool larger than the
/// sequence, mapped in reverse odd-stride order, so neighbouring logical
/// blocks are never physical neighbours and block 0 is not the first row.
struct PagedLayout {
  static constexpr std::uint32_t kBlockTokens = 256;
  static constexpr std::uint32_t kPooledRows = kBlockTokens / q::kKvPooledRatio;
  std::uint32_t blocks{0};  ///< logical blocks of the sequence
  std::uint32_t pool{0};    ///< physical blocks of the pool
  std::vector<std::uint32_t> table;

  /// The smallest pool of at least `minimum` blocks that the stride-7 walk
  /// below visits without repeating: not a multiple of 7.
  static std::uint32_t CoprimePool(std::uint32_t minimum) {
    return minimum % 7 == 0 ? minimum + 1 : minimum;
  }

  explicit PagedLayout(std::uint32_t tokens)
      : blocks((tokens + kBlockTokens - 1) / kBlockTokens),
        pool(CoprimePool(2 * blocks + 3)),
        table(blocks) {
    for (std::uint32_t b = 0; b < blocks; ++b)
      table[b] = (pool - 1) - (b * 7) % pool;
    std::vector<std::uint32_t> sorted = table;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
      throw std::runtime_error("paged test table repeats a block");
  }
  [[nodiscard]] std::size_t Row(std::uint32_t pos) const {
    return std::size_t{table[pos / kBlockTokens]} * kBlockTokens +
           pos % kBlockTokens;
  }
  [[nodiscard]] std::size_t PooledRow(std::uint32_t b) const {
    return std::size_t{table[b / kPooledRows]} * kPooledRows + b % kPooledRows;
  }
  /// Contiguous rows [pos][width] scattered into the paged layout.
  template<typename T>
  [[nodiscard]] std::vector<T> Scatter(const std::vector<T>& rows,
                                       std::size_t width, bool pooled) const {
    std::vector<T> out(std::size_t{pool} *
                       (pooled ? kPooledRows : kBlockTokens) * width);
    for (std::size_t r = 0; r < rows.size() / width; ++r) {
      const auto at = pooled ? PooledRow(static_cast<std::uint32_t>(r))
                             : Row(static_cast<std::uint32_t>(r));
      std::copy_n(rows.begin() + r * width, width, out.begin() + at * width);
    }
    return out;
  }
  /// Paged rows gathered back in position order.
  template<typename T>
  [[nodiscard]] std::vector<T> Gather(const std::vector<T>& paged,
                                      std::size_t rows, std::size_t width,
                                      bool pooled) const {
    std::vector<T> out(rows * width);
    for (std::size_t r = 0; r < rows; ++r) {
      const auto at = pooled ? PooledRow(static_cast<std::uint32_t>(r))
                             : Row(static_cast<std::uint32_t>(r));
      std::copy_n(paged.begin() + at * width, width, out.begin() + r * width);
    }
    return out;
  }
};

template<typename T>
std::vector<T> DownloadAs(HipBuffer<T>* source, std::size_t count) {
  std::vector<T> values(count);
  CheckHip(hipMemcpy(values.data(), source->get(), count * sizeof(T),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

void RequireSame(const void* a, const void* b, std::size_t bytes,
                 const std::string& what) {
  if (std::memcmp(a, b, bytes) != 0)
    throw std::runtime_error("paged " + what + " differs from contiguous rows");
}

/// Check both a contiguous cache and a scrambled block table against the same
/// logical F32 rows. Selected block IDs and unwritten guards have exact values.
void CheckPagedRows(std::uint32_t n_tokens, std::uint32_t start_pos,
                    std::uint32_t seed) {
  const std::uint32_t n_kv = start_pos + n_tokens;
  const PagedLayout layout(n_kv);
  const std::size_t q_count = std::size_t{n_tokens} * kQWidth;
  const std::size_t kv_count = std::size_t{n_kv} * kKvWidth;
  const std::size_t paged_count =
      std::size_t{layout.pool} * PagedLayout::kBlockTokens * kKvWidth;
  std::vector<__half> kh(kv_count), vh(kv_count);
  {
    const auto kf = MakeValues(kv_count, seed ^ 0xAAAAU, 1.0F);
    const auto vf = MakeValues(kv_count, seed ^ 0x3333U, 1.0F);
    for (std::size_t i = 0; i < kv_count; ++i) {
      kh[i] = __float2half(kf[i]);
      vh[i] = __float2half(vf[i]);
    }
  }
  const std::uint32_t max_blocks = (n_kv + kRatio - 1) / kRatio;
  const std::uint32_t mask_words = (max_blocks + 31) / 32;
  std::vector<std::uint32_t> mask(std::size_t{n_tokens} * mask_words);
  std::uint32_t state = seed ^ 0x77777777U;
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const std::uint32_t complete = (start_pos + t + 1) / kRatio;
    std::uint32_t* row = mask.data() + std::size_t{t} * mask_words;
    for (std::uint32_t selected = 0; selected < std::min(512U, complete);) {
      const auto block = NextRandom(&state) % complete;
      if ((row[block / 32] & (1U << (block % 32))) == 0) {
        row[block / 32] |= 1U << (block % 32);
        ++selected;
      }
    }
  }
  HipBuffer<float> d_q(q_count), d_gate(q_count);
  HipBuffer<__half> d_k(kv_count), d_v(kv_count);
  HipBuffer<__half> p_k(paged_count), p_v(paged_count);
  HipBuffer<std::uint32_t> d_table(layout.blocks), d_mask(mask.size()),
      d_pos(1);
  const auto queries = MakeValues(q_count, seed, 4.F);
  const auto gates = MakeValues(q_count, seed ^ 0x5555U, 3.F);
  Upload(&d_q, queries);
  Upload(&d_gate, gates);
  Upload(&d_k, kh);
  Upload(&d_v, vh);
  Upload(&p_k, layout.Scatter(kh, kKvWidth, false));
  Upload(&p_v, layout.Scatter(vh, kKvWidth, false));
  Upload(&d_table, layout.table);
  Upload(&d_mask, mask);
  Upload(&d_pos, std::vector<std::uint32_t>{start_pos});
  const std::uint32_t* table = d_table.get();

  const auto per_query = ReferenceAttention<float>(
      queries, {}, kh, vh, mask.data(), mask_words, n_tokens, start_pos);
  // Per-token attention: mask walk and compacted lists, single and split.
  constexpr std::uint32_t kBudget = 512;
  HipBuffer<std::uint32_t> d_lists(std::size_t{n_tokens} * kBudget),
      d_counts(n_tokens);
  for (const std::uint32_t splits : {0U, 8U}) {
    HipBuffer<float> partials(std::size_t{n_tokens} * kHeads *
                              std::max(splits, 1U) * (kDim + 2));
    for (const bool lists : {false, true}) {
      HipBuffer<float> a(q_count), b(q_count);
      for (auto [out, k, v, blocks] :
           {std::tuple{&a, d_k.get(), d_v.get(),
                       static_cast<const std::uint32_t*>(nullptr)},
            std::tuple{&b, p_k.get(), p_v.get(), table}}) {
        q::Attention(d_q.get(), k, v, d_mask.get(), mask_words, out->get(),
                     splits == 0 ? nullptr : partials.get(), splits, n_tokens,
                     d_pos.get(), kHeads, kKvHeads, kDim, kRatio, nullptr,
                     lists ? d_lists.get() : nullptr,
                     lists ? d_counts.get() : nullptr, lists ? kBudget : 0,
                     blocks);
      }
      CheckHip(hipDeviceSynchronize(), "paged attention");
      for (auto* output : {&a, &b})
        if (CpuError(per_query, Download(output, q_count)) >
            64 * std::numeric_limits<float>::epsilon())
          throw std::runtime_error(
              "paged per-query attention differs from F32");
    }
  }

  // Fused WMMA attention: the dense window, then the sparse window.
  for (const bool sparse : {false, true}) {
    HipBuffer<float> a(q_count), b(q_count);
    bool accepted = true;
    for (auto [out, k, v, blocks] :
         {std::tuple{&a, d_k.get(), d_v.get(),
                     static_cast<const std::uint32_t*>(nullptr)},
          std::tuple{&b, p_k.get(), p_v.get(), table}}) {
      accepted = q::WmmaCausalAttention(d_q.get(), d_gate.get(), k, v,
                                        sparse ? d_mask.get() : nullptr,
                                        mask_words, out->get(), n_tokens,
                                        start_pos, kHeads, kKvHeads, kDim,
                                        kRatio, nullptr, false, blocks) &&
                 accepted;
    }
    if (!accepted)
      throw std::runtime_error("paged WMMA attention rejected its geometry");
    CheckHip(hipDeviceSynchronize(), "paged WMMA attention");
    const auto expected = ReferenceAttention<float>(
        queries, gates, kh, vh, sparse ? mask.data() : nullptr, mask_words,
        n_tokens, start_pos);
    for (auto* output : {&a, &b})
      if (CpuError(expected, Download(output, q_count)) > 1e-2)
        throw std::runtime_error("paged WMMA attention differs from F32");
  }

  // Writers: StoreKv and PrepareAttention land on the table's rows.
  {
    constexpr std::uint32_t stride = 2 * (kQWidth + kKvWidth);
    const auto packed =
        MakeValues(std::size_t{n_tokens} * stride, seed ^ 99U, 2.0F);
    const auto gamma = MakeValues(2 * kDim, seed ^ 7U, 1.0F);
    HipBuffer<float> d_packed(packed.size()), d_gamma(gamma.size()),
        d_src(std::size_t{n_tokens} * kKvWidth), qa(q_count), ga(q_count),
        qb(q_count), gb(q_count), separated_k(std::size_t{n_tokens} * kKvWidth),
        separated_v(std::size_t{n_tokens} * kKvWidth);
    Upload(&d_packed, packed);
    Upload(&d_gamma, gamma);
    const auto source =
        MakeValues(std::size_t{n_tokens} * kKvWidth, seed ^ 5U, 1.F);
    Upload(&d_src, source);
    std::vector<float> key_rows(source.size()), values(source.size());
    for (unsigned t = 0; t < n_tokens; ++t) {
      const auto* k = packed.data() + t * stride + 2 * kQWidth;
      std::copy_n(k, kKvWidth, key_rows.begin() + t * kKvWidth);
      std::copy_n(k + kKvWidth, kKvWidth, values.begin() + t * kKvWidth);
    }
    const gufo::testing::kv::NormRope key_ref(key_rows,
                                              std::span(gamma).subspan(kDim),
                                              kKvHeads, start_pos, 64, 1e7F);
    const auto check_rows = [&](HipBuffer<__half>& buffer, bool paged,
                                unsigned kind) {
      const auto got = DownloadAs(&buffer, paged ? paged_count : kv_count);
      std::vector<bool> written(got.size() / kKvWidth);
      for (unsigned t = 0; t < n_tokens; ++t)
        written[paged ? layout.Row(start_pos + t) : start_pos + t] = true;
      for (std::size_t r = 0; r < written.size(); ++r)
        if (!written[r] && !std::all_of(got.begin() + r * kKvWidth,
                                        got.begin() + (r + 1) * kKvWidth,
                                        [](auto h) { return float(h) == 0.F; }))
          throw std::runtime_error("KV writer touched an inactive row");
      for (unsigned t = 0; t < n_tokens; ++t)
        for (unsigned d = 0; d < kKvWidth; ++d) {
          const auto row = paged ? layout.Row(start_pos + t) : start_pos + t;
          const auto i = std::size_t{t} * kKvWidth + d;
          const float want = kind == 0 ? key_ref.value[i]
                                       : gufo::testing::kvarn::RoundHalf(
                                             kind == 1 ? values[i] : source[i]);
          const float bound =
              kind == 0 ? key_ref.bound[i] + gufo::testing::kv::HalfStep(want)
                        : 0.F;
          if (!gufo::testing::kv::Within(float(got[row * kKvWidth + d]), want,
                                         bound))
            throw std::runtime_error("prepared cache row differs from F32");
        }
    };
    HipBuffer<__half> ck(kv_count), cv(kv_count), pk(paged_count),
        pv(paged_count), cs(kv_count), ps(paged_count);
    HipBuffer<__half> kv_only_k(paged_count), kv_only_v(paged_count);
    for (const bool prefill : {false, true}) {
      if (!q::PrepareAttention(d_packed.get(), stride, d_gamma.get(),
                               d_gamma.get() + kDim, qa.get(), ga.get(),
                               ck.get(), cv.get(), n_tokens, kHeads, kKvHeads,
                               kDim, 64, d_pos.get(), 1e7F, 1e-6F, nullptr,
                               nullptr, prefill) ||
          !q::PrepareAttention(d_packed.get(), stride, d_gamma.get(),
                               d_gamma.get() + kDim, qb.get(), gb.get(),
                               pk.get(), pv.get(), n_tokens, kHeads, kKvHeads,
                               kDim, 64, d_pos.get(), 1e7F, 1e-6F, nullptr,
                               nullptr, prefill, {}, table))
        throw std::runtime_error("paged preparation rejected its geometry");
      q::StoreKv(d_src.get(), cs.get(), n_tokens, kKvWidth, d_pos.get(),
                 nullptr);
      q::StoreKv(d_src.get(), ps.get(), n_tokens, kKvWidth, d_pos.get(),
                 nullptr, table);
      CheckHip(hipDeviceSynchronize(), "paged prepared queries");
      const PreparedQueries expected(packed, std::span(gamma).first(kDim),
                                     n_tokens, start_pos, 64);
      expected.Check(qa, ga);
      expected.Check(qb, gb);
      q::UnpackQGate(d_packed.get(), stride, qa.get(), ga.get(),
                     separated_k.get(), separated_v.get(), n_tokens, kHeads,
                     kDim, kKvWidth, nullptr);
      // Split K/V sources (the EXL3 decode route): the packed row's
      // [q|gate] plus separate K/V rows give the packed call's bytes.
      if (!prefill) {
        HipBuffer<float> qs(q_count), gs(q_count);
        HipBuffer<__half> sk(paged_count), sv(paged_count);
        CheckHip(
            hipMemcpy(sk.get(), pk.get(), sk.bytes(), hipMemcpyDeviceToDevice),
            "copy paged K");
        CheckHip(
            hipMemcpy(sv.get(), pv.get(), sv.bytes(), hipMemcpyDeviceToDevice),
            "copy paged V");
        // [q|gate]-only rows at their own stride: K/V can only come from
        // the split sources.
        constexpr std::uint32_t qg_stride = 2 * kQWidth;
        HipBuffer<float> qg_only(std::size_t{n_tokens} * qg_stride);
        CheckHip(hipMemcpy2D(qg_only.get(), qg_stride * sizeof(float),
                             d_packed.get(), stride * sizeof(float),
                             qg_stride * sizeof(float), n_tokens,
                             hipMemcpyDeviceToDevice),
                 "copy query rows");
        if (!q::PrepareAttention(
                qg_only.get(), qg_stride, d_gamma.get(), d_gamma.get() + kDim,
                qs.get(), gs.get(), sk.get(), sv.get(), n_tokens, kHeads,
                kKvHeads, kDim, 64, d_pos.get(), 1e7F, 1e-6F, nullptr, nullptr,
                false, {}, table, separated_k.get(), separated_v.get()))
          throw std::runtime_error("split preparation rejected its geometry");
        CheckHip(hipDeviceSynchronize(), "split prepared queries");
        expected.Check(qs, gs);
        check_rows(sk, true, 0);
        check_rows(sv, true, 1);
      }
      // Only query/gate scratch was reused above; the cache-only writer
      // receives independent K/V allocations and a permuted page table.
      q::PrepareAttentionKv(
          separated_k.get(), separated_v.get(), d_gamma.get() + kDim,
          kv_only_k.get(), kv_only_v.get(), n_tokens, kKvHeads, kDim, 64,
          d_pos.get(), 1e7F, 1e-6F, nullptr, nullptr, {}, table);
      CheckHip(hipDeviceSynchronize(), "paged writers");
      check_rows(ck, false, 0);
      check_rows(pk, true, 0);
      check_rows(kv_only_k, true, 0);
      check_rows(cv, false, 1);
      check_rows(pv, true, 1);
      check_rows(kv_only_v, true, 1);
      check_rows(cs, false, 2);
      check_rows(ps, true, 2);
    }
  }

  // Pooled indexer keys: pool every complete block of the sequence, then
  // score and select through the same table.
  {
    constexpr std::uint32_t kIndexDim = 128, kIndexHeads = 4;
    const std::uint32_t capacity = std::bit_ceil(n_kv);
    const std::uint32_t pooled = n_kv / kRatio;
    const std::size_t paged_pooled =
        std::size_t{layout.pool} * PagedLayout::kPooledRows * kIndexDim;
    HipBuffer<float> raw(std::size_t{capacity} * kIndexDim), gamma(kIndexDim);
    const auto raw_rows =
        MakeValues(std::size_t{capacity} * kIndexDim, seed ^ 11U, 1.F);
    const auto gamma_values = MakeValues(kIndexDim, seed ^ 13U, 1.F);
    Upload(&raw, raw_rows);
    Upload(&gamma, gamma_values);
    HipBuffer<std::uint32_t> first(1), zero(1);
    Upload(&first, std::vector<std::uint32_t>{0});
    Upload(&zero, std::vector<std::uint32_t>{0});
    HipBuffer<__half> cb(std::size_t{max_blocks + 1} * kIndexDim),
        pb(paged_pooled);
    q::PoolIndexerBlocks(raw.get(), gamma.get(), cb.get(), first.get(),
                         zero.get(), n_kv, pooled, kRatio, kIndexDim, 64, 1e7F,
                         1e-6F, capacity, nullptr);
    q::PoolIndexerBlocks(raw.get(), gamma.get(), pb.get(), first.get(),
                         zero.get(), n_kv, pooled, kRatio, kIndexDim, 64, 1e7F,
                         1e-6F, capacity, nullptr, nullptr, {}, table);
    CheckHip(hipDeviceSynchronize(), "paged pooling");
    const auto contiguous = DownloadAs(&cb, std::size_t{pooled} * kIndexDim);
    const auto gathered =
        layout.Gather(DownloadAs(&pb, paged_pooled), pooled, kIndexDim, true);
    for (unsigned block = 0; block < pooled; ++block) {
      std::vector<float> expected(kIndexDim);
      for (unsigned i = 0; i < kRatio; ++i)
        for (unsigned d = 0; d < kIndexDim; ++d)
          expected[d] +=
              raw_rows[(std::size_t{block} * kRatio + i) * kIndexDim + d] /
              kRatio;
      qfn::cpu::RmsNorm(expected, gamma_values.data(), 1e-6F);
      qfn::cpu::Rope(expected.data(), 1, kIndexDim, 64, block * kRatio, 1e7F);
      for (unsigned d = 0; d < kIndexDim; ++d) {
        const auto offset = std::size_t{block} * kIndexDim + d;
        const float bound =
            0x1p-10F * (1.F + std::abs(expected[d])) +
            4.F * (block * kRatio) * std::numeric_limits<float>::epsilon();
        for (float actual :
             {float(contiguous[offset]), float(gathered[offset])})
          if (!(std::abs(actual - expected[d]) <= bound))
            throw std::runtime_error("pooled indexer key differs from F32");
      }
    }
    const std::uint32_t select_blocks = (max_blocks + 31) / 32 * 32;
    const std::size_t iq_count =
        std::size_t{n_tokens} * kIndexHeads * kIndexDim;
    HipBuffer<float> iq(iq_count),
        scores(std::size_t{n_tokens} * select_blocks);
    Upload(&iq, MakeValues(iq_count, seed ^ 17U, 2.0F));
    HipBuffer<std::uint32_t> ma(std::size_t{n_tokens} * mask_words),
        mb(std::size_t{n_tokens} * mask_words);
    q::SelectBlocks(iq.get(), cb.get(), ma.get(), scores.get(), n_tokens,
                    d_pos.get(), 0, kIndexHeads, kIndexDim, kRatio, kBudget,
                    mask_words, select_blocks, nullptr);
    CheckHip(hipDeviceSynchronize(), "contiguous selection");
    q::SelectBlocks(iq.get(), pb.get(), mb.get(), scores.get(), n_tokens,
                    d_pos.get(), 0, kIndexHeads, kIndexDim, kRatio, kBudget,
                    mask_words, select_blocks, nullptr, 0, table);
    CheckHip(hipDeviceSynchronize(), "paged selection");
    const auto sa = DownloadAs(&ma, std::size_t{n_tokens} * mask_words);
    const auto sb = DownloadAs(&mb, std::size_t{n_tokens} * mask_words);
    RequireSame(sa.data(), sb.data(), sa.size() * sizeof(std::uint32_t),
                "block selection");
  }
  std::cout << "paged rows n=" << n_tokens << " start=" << start_pos
            << " blocks=" << layout.blocks << "/" << layout.pool
            << " checked against CPU and cache addressing\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--mtp-kv") {
      for (const auto rows : {1U, 2U, 3U, 7U, 8U, 9U, 32U, 33U}) {
        CheckPreparation(rows, 63, 64);
        CheckPreparation(rows, 4093, 64, Yarn(1.5625F));
      }
      CheckPagedRows(3, 63, 0xF3B10C03U);
      CheckPagedRows(9, 4093, 0xF3B10C09U);
      return 0;
    }
    for (const auto& [n, start, seed] : {std::tuple{1U, 5000U, 0xB10C0001U},
                                         std::tuple{8U, 9000U, 0xB10C0002U},
                                         std::tuple{64U, 4093U, 0xB10C0003U},
                                         std::tuple{300U, 0U, 0xB10C0004U}})
      CheckPagedRows(n, start, seed);
    CheckChunks(136, 94);
    CheckChunks(2048, 1025);
    CheckSelectedShape(6, 2, 35, false);
    CheckSelectedShape(12, 3, 256, true);
    CheckWmmaLiveExtent();
    CheckPositionPastMask();
    CheckGathered();
    CheckPreparation(1, 0, 64);
    CheckPreparation(8, 4096, 64);
    CheckPreparation(65, 131069, 64);
    CheckPreparation(7, 131069, 256);
    CheckPreparation(8, 4096, 64, Yarn(1.5625F));
    CheckPreparation(65, 300000, 64, Yarn(2.5F));
    CheckYarnPhase(1.0F, 262143);  // off: sincosf accuracy at native depth
    for (const float factor : {1.5625F, 2.5F, 4.0F})
      for (const std::uint32_t position : {1000U, 300000U, 650000U})
        CheckYarnPhase(factor, position);
    CheckYarnVisionPhase(2.5F);
    CheckOracleRms();
    // Structured selections against the sparse path's 1024-block compaction
    // windows and 64-block key tiles. At 131069 the last 512 blocks sit in
    // the final window; 262141 spans all 64 windows of the native context,
    // so 63 blocks per window carry every partial-tile size once.
    constexpr std::uint32_t kWindow = 1024;
    const auto spread = [](std::uint32_t count) {
      return [count](std::uint32_t complete, std::vector<std::uint32_t>* out) {
        for (std::uint32_t j = 0; j < count && j < complete; ++j) {
          out->push_back(static_cast<std::uint32_t>(
              static_cast<std::uint64_t>(j) * complete / count));
        }
      };
    };
    const auto per_window = [](std::uint32_t count) {
      return [count](std::uint32_t complete, std::vector<std::uint32_t>* out) {
        for (std::uint32_t w0 = 0; w0 < complete; w0 += kWindow) {
          for (std::uint32_t j = 0; j < count; ++j) {
            const std::uint32_t b = w0 + j * 16 + (w0 / kWindow) % 16;
            if (b < complete) {
              out->push_back(b);
            }
          }
        }
      };
    };
    const BlockPattern last_budget = [](std::uint32_t complete,
                                        std::vector<std::uint32_t>* out) {
      for (std::uint32_t b = complete - std::min(512U, complete); b < complete;
           ++b) {
        out->push_back(b);
      }
    };
    const BlockPattern one_window = [](std::uint32_t complete,
                                       std::vector<std::uint32_t>* out) {
      for (std::uint32_t j = 0; j < 64 && 7 * kWindow + j * 16 < complete;
           ++j) {
        out->push_back(7 * kWindow + j * 16);
      }
    };
    struct Structured {
      const char* name;
      std::uint32_t start_pos;
      BlockPattern pattern;
    };
    const Structured structured[] = {
        {"last-512", 131069, last_budget},
        {"63-per-window", 262141, per_window(63)},
        {"1-per-window", 262141, per_window(1)},
        {"40-total", 131069, spread(40)},
        {"64-in-one-window", 131069, one_window},
        {"513-total", 131069, spread(513)},
        {"576-total", 131069, spread(576)},
        // A YaRN-scaled capacity (409600 at factor 1.5625, 3200 mask words):
        // chunks past the native 262144 tokens take this same kernel.
        {"63-per-window-past-native", 409597, per_window(63)},
    };
    // Compacted selections: a short context that selects every block, then
    // the budgeted rows at increasing depth, up to the 160K decode target.
    std::uint32_t list_seed = 0x115700U;
    for (const std::uint32_t depth : {1500U, 8192U, 32768U, 163840U}) {
      for (const std::uint32_t n : {1U, 3U, 8U}) {
        CheckLists(n, depth, list_seed++);
      }
    }
    std::uint32_t structured_seed = 0x5EED0000U;
    for (const Structured& c : structured) {
      for (const std::uint32_t n : {1U, 3U}) {
        CheckStructured(c.name, n, c.start_pos, c.pattern, structured_seed++);
      }
    }
    // At ratio 1 a tile is 256 blocks, so partial tiles reach 231 blocks,
    // more than the room kept for a ratio-4 carry. Alternating 999 and 100
    // selected blocks per window attends some partial tiles in their window
    // and carries others.
    const BlockPattern alternating = [](std::uint32_t complete,
                                        std::vector<std::uint32_t>* out) {
      for (std::uint32_t b = 0; b < complete; ++b) {
        if (b % kWindow < ((b / kWindow) % 2 == 0 ? 999U : 100U)) {
          out->push_back(b);
        }
      }
    };
    for (const std::uint32_t n : {1U, 3U}) {
      CheckStructured("ratio-1-alternating", n, 8189, alternating,
                      structured_seed++, 1);
    }
    struct Case {
      std::uint32_t n_tokens;
      std::uint32_t start_pos;
      bool masked;
      bool sparse;
      bool bounded{false};
    };
    const Case cases[] = {
        {4, 4096, false, false},      {3, 9000, true, true},
        {100, 0, false, false},       {64, 37, false, false},
        {100, 0, true, false},        {77, 51, true, false},
        {96, 4096, true, true},       {70, 8000, true, true},
        {5, 32765, true, true, true}, {7, 65533, true, true, true},
        {5, 131069, true, true},      {7, 131069, true, true, true},
        {17, 2047, true, true, true}};
    bool ok = true;
    std::uint32_t seed = 0x1234ABCDU;
    for (const Case& c : cases) {
      const double worst = Compare(c.n_tokens, c.start_pos, c.masked, seed++,
                                   c.sparse, c.bounded);
      std::cout << "WMMA attention n=" << c.n_tokens << " start=" << c.start_pos
                << (c.masked ? (c.sparse ? " sparse" : " masked") : " dense")
                << " worst absolute error " << worst << '\n';
      // The reference accumulates FP32 probabilities; the WMMA route rounds
      // Q and P to FP16, so the contract is a small absolute envelope on
      // values of order one.
      ok = ok && worst < 2e-2;
    }
    // A capacity wider than 262,144 (3,200 words at 409,600) keeps chunks
    // whose visible extent fits 2,048 words on the fused kernel.
    for (const auto& [n, start] :
         {std::pair{5U, 131069U}, std::pair{4U, 262140U}}) {
      const double worst = Compare(n, start, true, seed++, true, true, 3200);
      std::cout << "WMMA attention n=" << n << " start=" << start
                << " stride=3200 worst absolute error " << worst << '\n';
      ok = ok && worst < 2e-2;
    }
    return ok ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
