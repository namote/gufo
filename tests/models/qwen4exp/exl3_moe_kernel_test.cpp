#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/core/adapt/output_basis.hpp"
#include "src/core/quant/exl3/coverage.hpp"
#include "src/core/quant/exl3/trellis.hpp"
#include "src/kernels/rocm/adapt/lora.hpp"
#include "src/models/qwen4exp/kernels/rocm/exl3_moe.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "tests/core/quant/exl3_rotation.hpp"

namespace gpu = gufo::models::qwen4exp::rocm;
namespace ex = gufo::quant::exl3;
namespace ar = gufo::hip::exl3;
namespace {
void Require(bool value, const char* message) {
  if (!value)
    throw std::runtime_error(message);
}
void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}
struct Buffers {
  std::vector<void*> allocations;
  ~Buffers() {
    for (auto* p : allocations)
      (void)hipFree(p);
  }
  template<class T>
  T* Make(std::size_t count) {
    T* p = nullptr;
    Check(hipMalloc(&p, count * sizeof(T)));
    allocations.push_back(p);
    Check(hipMemset(p, 0, count * sizeof(T)));
    return p;
  }
  template<class T>
  T* Copy(const std::vector<T>& data) {
    auto* p = Make<T>(data.size());
    Check(hipMemcpy(p, data.data(), data.size() * sizeof(T),
                    hipMemcpyHostToDevice));
    return p;
  }
};
template<class T>
std::vector<T> Read(const T* pointer, std::size_t count) {
  std::vector<T> data(count);
  Check(hipMemcpy(data.data(), pointer, count * sizeof(T),
                  hipMemcpyDeviceToHost));
  return data;
}
void Near(std::span<const float> actual, std::span<const float> expected,
          const char* message, double limit = 1e-5) {
  Require(actual.size() == expected.size(), "comparison size mismatch");
  double error = 0, energy = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    Require(std::isfinite(actual[i]) && std::isfinite(expected[i]),
            "nonfinite stage");
    const double delta = double(actual[i]) - expected[i];
    error += delta * delta;
    energy += double(expected[i]) * expected[i];
  }
  const double relative =
      energy == 0 ? std::sqrt(error) : std::sqrt(error / energy);
  if (relative > limit)
    std::cerr << message << " relative L2=" << relative << '\n';
  Require(relative <= limit, message);
}

// The codebook of every Bank a test builds (--format-matrix sets it per
// format; mul1 otherwise).
ex::Codebook bank_codebook = ex::Codebook::kMul1;

struct Bank {
  unsigned k, n, experts;
  ex::BitRate rate;
  ex::Codebook codebook = bank_codebook;
  std::vector<ex::DeviceLinear> descriptors;
  std::vector<std::uint16_t> trellis, suh, svh, inner;
  gpu::DeviceTensor weight;
  Bank(Buffers& buffers, unsigned inputs, unsigned outputs, unsigned count,
       unsigned seed, bool decode = true, int bits = 5, bool half = false)
      : k(inputs), n(outputs), experts(count), rate{bits, half} {
    std::mt19937 rng(seed);
    const auto words = std::size_t{k / 16} * (n / 16) * rate.TileWords();
    trellis.resize(words * experts);
    suh.resize(k * experts);
    svh.resize(n * experts);
    if (decode)
      inner.resize(std::size_t{k} * n * experts);
    for (auto& v : trellis)
      v = rng();
    for (auto& v : suh)
      v = ex::HalfFromDouble((rng() & 1 ? 1 : -1) *
                             (0.03 + (rng() % 100) * 0.001));
    for (auto& v : svh)
      v = ex::HalfFromDouble((rng() & 1 ? 1 : -1) *
                             (0.03 + (rng() % 100) * 0.001));
    auto* dt = buffers.Copy(trellis);
    auto* ds = buffers.Copy(suh);
    auto* dv = buffers.Copy(svh);
    for (unsigned e = 0; e < experts; ++e) {
      descriptors.push_back(
          {dt + e * words, ds + e * k, dv + e * n, k, n, rate, codebook});
      if (decode)
        ex::DequantInner(trellis.data() + e * words, k, n, rate, codebook,
                         inner.data() + std::size_t{e} * k * n);
    }
    weight.cols = k;
    weight.rows = n;
    weight.experts = experts;
    for (auto& descriptor : descriptors)
      descriptor.BindFormat();
    weight.exl3 = descriptors.data();
    weight.exl3_format = gufo::quant::exl3::ResolveExpertFormat(*weight.exl3);
    weight.device_exl3 = buffers.Copy(descriptors);
  }
  std::vector<std::uint16_t> Rotate(unsigned expert, const float* input) const {
    std::vector<std::uint16_t> result(k);
    for (unsigned base = 0; base < k; base += 128) {
      float v[128];
      for (unsigned i = 0; i < 128; ++i) {
        volatile float product =
            input[base + i] *
            float(ex::HalfToDouble(suh[expert * k + base + i]));
        v[i] = product;
      }
      for (unsigned length = 1; length < 128; length *= 2)
        for (unsigned first = 0; first < 128; first += 2 * length)
          for (unsigned i = first; i < first + length; ++i) {
            const float a = v[i], b = v[i + length];
            v[i] = a + b;
            v[i + length] = a - b;
          }
      for (unsigned i = 0; i < 128; ++i) {
        volatile float scaled = v[i] * 0.0883883461356163F;
        result[base + i] = ex::HalfFromDouble(scaled);
      }
    }
    return result;
  }
  mutable unsigned cached_expert = std::numeric_limits<unsigned>::max();
  mutable std::vector<float> decoded;
  std::vector<float> Dot(unsigned expert, const std::uint16_t* input) const {
    if (cached_expert != expert) {
      const auto elements = std::size_t(k) * n;
      std::vector<std::uint16_t> codes;
      const std::uint16_t* data;
      if (inner.empty()) {
        codes.resize(elements);
        ex::DequantInner(trellis.data() + expert * (trellis.size() / experts),
                         k, n, rate, codebook, codes.data());
        data = codes.data();
      } else
        data = inner.data() + expert * elements;
      decoded.resize(elements);
      std::transform(data, data + elements, decoded.begin(), ex::HalfToDouble);
      cached_expert = expert;
    }
    std::vector<float> sums(n);
    for (unsigned i = 0; i < k; ++i) {
      const float xi = ex::HalfToDouble(input[i]);
      const auto* w = decoded.data() + std::size_t(i) * n;
      for (unsigned j = 0; j < n; ++j)
        sums[j] = std::fma(xi, w[j], sums[j]);
    }
    return sums;
  }
  std::vector<float> Restore(unsigned expert,
                             std::span<const float> raw) const {
    std::vector<float> values(raw.begin(), raw.end());
    ex::HadamardBlocks(std::span<float>(values));
    std::vector<float> result(n);
    for (unsigned j = 0; j < n; ++j)
      result[j] = values[j] * ex::HalfToDouble(svh[expert * n + j]);
    return result;
  }
};

void RouterWeights(std::span<const float> logits,
                   std::span<const std::int32_t> ids, unsigned experts,
                   unsigned used, std::span<const float> a,
                   std::span<const float> b) {
  for (unsigned r = 0; r < ids.size() / used; ++r) {
    auto src = logits.subspan(r * (experts + 1), experts);
    std::vector<float> expected(used);
    if (!std::ranges::all_of(src, [](auto v) { return std::isfinite(v); })) {
      Near(a.subspan(r * used, used), expected,
           "nonfinite router zero weights");
      Near(b.subspan(r * used, used), expected,
           "nonfinite tiled router zero weights");
      continue;
    }
    for (unsigned j = 0; j < used; ++j)
      expected[j] = src[ids[r * used + j]];
    const auto peak = *std::max_element(expected.begin(), expected.end());
    float sum = 0;
    for (auto& v : expected) {
      v = std::exp(v - peak);
      sum += v;
    }
    for (auto& v : expected)
      v /= sum;
    Near(a.subspan(r * used, used), expected, "router softmax CPU");
    Near(b.subspan(r * used, used), expected, "tiled router softmax CPU");
  }
}
std::vector<float> Activation(const Bank& gate, const Bank& up, unsigned e,
                              std::span<const float> gate_dot,
                              std::span<const float> up_dot) {
  auto g = gate.Restore(e, gate_dot);
  const auto u = up.Restore(e, up_dot);
  for (unsigned j = 0; j < g.size(); ++j)
    g[j] = (g[j] / (1.F + std::exp(-g[j]))) * u[j];
  return g;
}
std::vector<float> Combine(std::span<const float> outputs,
                           std::span<const float> weights,
                           std::span<const float> shared,
                           std::span<const float> logits, unsigned stride,
                           unsigned used, unsigned k) {
  auto result = std::vector<float>(shared.size());
  for (unsigned r = 0; r < result.size() / k; ++r) {
    for (unsigned j = 0; j < k; ++j) {
      float sum = 0;
      for (unsigned slot = 0; slot < used; ++slot)
        sum = std::fma(weights[r * used + slot],
                       outputs[(r * used + slot) * k + j], sum);
      result[r * k + j] =
          sum + shared[r * k + j] / (1.F + std::exp(-logits[r * stride]));
    }
  }
  return result;
}

// Mode2 is unchanged by the Mode3 staging optimization. Check its raw FP32
// dots against F32, then require one FP16 rounding of those same dots in
// Mode3. Exact-size input and inactive descriptors exercise the skipped tiles.
void HalfBucketStaging(int bits, bool half = false, unsigned k = 256) {
  constexpr unsigned n = 128;
  Buffers weights;
  Bank bank(weights, k, n, 1, 73, true, bits, half);
  for (unsigned rows :
       {1U, 15U, 16U, 17U, 31U, 32U, 33U, 63U, 64U, 65U, 127U, 128U}) {
    Buffers buffers;
    // Row zero is outside the active bucket; no allocation padding follows
    // its final input row. The extra descriptor is outside the device count.
    std::vector<std::uint16_t> input((rows + 1) * k);
    for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = ex::HalfFromDouble((int(i % 61) - 30) / 4096.0);
    auto* x = buffers.Copy(input);
    auto* buckets = buffers.Copy(
        std::vector<gpu::Exl3ExpertBucket>{{0, rows, 1}, {0xffffffffU, 1, 0}});
    auto* count = buffers.Copy(std::vector<std::uint32_t>{1});
    auto* control = buffers.Make<float>((rows + 1) * n);
    const unsigned tile_rows = rows <= 16 ? 16 : rows <= 32 ? 32 : 64;
    gufo::hip::LaunchExl3PrefillBucketInner(
        bank.weight.device_exl3, buckets, count, 2, tile_rows, x, control, k, n,
        bank.rate, bank.codebook, nullptr);
    const auto dots = Read(control, (rows + 1) * n);
    for (unsigned r = 1; r <= rows; ++r)
      Near(std::span(dots).subspan(r * n, n), bank.Dot(0, input.data() + r * k),
           "bucket FP32 vs independent F32");
    std::vector<std::int32_t> exponents(rows + 1);
    for (unsigned r = 0; r <= rows; ++r)
      exponents[r] = std::array{-1, 0, 1, 5}[r % 4];
    auto* e = buffers.Copy(exponents);
    constexpr std::uint16_t sentinel = 0x7e55;
    std::vector<std::uint16_t> poison((rows + 1) * n + 2, sentinel);
    auto* output = buffers.Copy(poison);
    for (bool scaled : {false, true}) {
      for (unsigned repeat = 0; repeat < 2; ++repeat) {
        Check(hipMemcpy(output, poison.data(), poison.size() * sizeof(sentinel),
                        hipMemcpyHostToDevice));
        gufo::hip::LaunchExl3PrefillBucketInnerHalf(
            bank.weight.device_exl3, buckets, count, 2, tile_rows, x,
            output + 1, k, n, bank.rate, bank.codebook, scaled ? e : nullptr,
            nullptr);
        const auto actual = Read(output, poison.size());
        for (unsigned i = 0; i <= n; ++i)
          Require(actual[i] == sentinel, "half bucket prefix guard");
        Require(actual.back() == sentinel, "half bucket suffix guard");
        for (unsigned r = 1; r <= rows; ++r) {
          const auto expected = bank.Dot(0, input.data() + r * k);
          std::vector<float> got(n), unscaled(n);
          for (unsigned j = 0; j < n; ++j) {
            got[j] = ex::HalfToDouble(actual[1 + std::size_t(r) * n + j]);
            unscaled[j] = std::ldexp(expected[j],
                                     scaled ? -std::max(exponents[r], 0) : 0);
          }
          Near(got, unscaled, "half bucket CPU F32", 1e-3);
        }
      }
    }
  }
}

// The separate producer stores the restored SwiGLU in F32 before the
// following input rotation rounds the result to binary16.
__global__ void UnfusedActivation(const ex::DeviceLinear* gate,
                                  const ex::DeviceLinear* up,
                                  const std::int32_t* ids, const float* gi,
                                  const float* ui, float* activation,
                                  unsigned width) {
  const unsigned row = blockIdx.y, lane = threadIdx.x;
  const unsigned first = blockIdx.x * 128 + lane * 4;
  const auto offset = std::size_t{row} * width + first;
  const auto* gs = reinterpret_cast<const _Float16*>(gate[ids[row]].svh);
  const auto* us = reinterpret_cast<const _Float16*>(up[ids[row]].svh);
  float g[4], u[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    g[j] = gi[offset + j];
    u[j] = ui[offset + j];
  }
  ar::Butterfly128(g, lane);
  ar::Butterfly128(u, lane);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const float value = (g[j] * ar::kHadamardScale) * float(gs[first + j]);
    const float other = (u[j] * ar::kHadamardScale) * float(us[first + j]);
    activation[offset + j] = (value / (1.0F + expf(-value))) * other;
  }
}

// `k` 2560 (the model's hidden width) stages the gate/up rows in several
// LDS chunks for R >= 2; 384 is three whole tile-group pairs.
void FusedProducer(unsigned rows, bool shared, int bits = 5, int up_bits = 0,
                   int down_bits = 0, bool half = false, unsigned k = 256) {
  constexpr unsigned ff = 640, used = 3, experts = 12;
  const unsigned assignments = rows * used;
  Buffers buffers;
  Bank gate(buffers, k, ff, experts, 1, true, bits, half),
      up(buffers, k, ff, experts, 2, true, up_bits == 0 ? bits : up_bits, half),
      down(buffers, ff, k, experts, 3, true, down_bits == 0 ? bits : down_bits,
           half);
  gpu::DeviceLayer layer;
  layer.ffn_gate_exps = gate.weight;
  layer.ffn_up_exps = up.weight;
  layer.ffn_down_exps = down.weight;
  std::vector<float> input(rows * k);
  std::mt19937 rng(4);
  for (auto& v : input)
    v = (int(rng() % 2000) - 1000) * 0.00003125F;
  // Include a genuinely zero token alongside small unsaturated activations.
  if (rows > 1)
    std::fill_n(input.end() - k, k, 0.0F);
  std::vector<std::int32_t> ids(assignments);
  for (unsigned i = 0; i < assignments; ++i)
    ids[i] = shared ? i % used : i % experts;
  auto* dx = buffers.Copy(input);
  auto* di = buffers.Copy(ids);
  auto* g = buffers.Make<float>(assignments * ff);
  auto* u = buffers.Make<float>(assignments * ff);
  auto* y = buffers.Make<float>(assignments * k);
  gpu::Exl3Scratch s;
  s.tiles = buffers.Make<gpu::Exl3RouteTile>(assignments);
  s.tile_count = buffers.Make<std::uint32_t>(1);
  s.down_exponents = buffers.Make<std::int32_t>(assignments);
  s.routed_input =
      buffers.Make<std::uint16_t>(assignments * std::max(2 * k, ff));
  gpu::Exl3RoutedTrace trace;
  trace.gate_up_input = buffers.Make<std::uint16_t>(2 * assignments * k);
  trace.gate_inner = buffers.Make<float>(assignments * ff);
  trace.up_inner = buffers.Make<float>(assignments * ff);
  trace.activation = buffers.Make<float>(assignments * ff);
  trace.down_input = buffers.Make<std::uint16_t>(assignments * ff);
  trace.down_inner = buffers.Make<float>(assignments * k);
  trace.down_widened_inner = buffers.Make<float>(assignments * k);
  gpu::Exl3RoutedMlp(layer, dx, di, g, u, y, rows, used, s, nullptr, &trace);
  const auto actual = Read(y, assignments * k);
  const auto frozen = Read(trace.down_input, assignments * ff);
  const auto down_inner = Read(trace.down_inner, assignments * k);
  Near(down_inner, Read(trace.down_widened_inner, assignments * k),
       "scaled down vs widened control");
  auto* unfused = buffers.Make<float>(assignments * ff);
  hipLaunchKernelGGL(UnfusedActivation, dim3(ff / 128, assignments), dim3(32),
                     0, nullptr, gate.weight.device_exl3, up.weight.device_exl3,
                     di, trace.gate_inner, trace.up_inner, unfused, ff);
  Check(hipGetLastError());
  const auto old_activation = Read(unfused, assignments * ff);
  const auto activation = Read(trace.activation, assignments * ff);
  std::vector<float> expected_rows(actual.size());
  const auto gu = Read(trace.gate_up_input, 2 * assignments * k);
  const auto gi = Read(trace.gate_inner, assignments * ff);
  const auto ui = Read(trace.up_inner, assignments * ff);
  for (unsigned slot = 0; slot < assignments; ++slot) {
    const unsigned expert = ids[slot];
    const auto gr = gate.Rotate(expert, input.data() + (slot / used) * k);
    const auto ur = up.Rotate(expert, input.data() + (slot / used) * k);
    gufo::test::CheckExl3Half(gr, std::span(gu).subspan(slot * k, k),
                              "gate rotation");
    gufo::test::CheckExl3Half(
        ur, std::span(gu).subspan((assignments + slot) * k, k), "up rotation");
    Near(std::span(gi).subspan(slot * ff, ff), gate.Dot(expert, gr.data()),
         "gate F32 stage");
    Near(std::span(ui).subspan(slot * ff, ff), up.Dot(expert, ur.data()),
         "up F32 stage");
    const auto expected_activation =
        Activation(gate, up, expert, std::span(gi).subspan(slot * ff, ff),
                   std::span(ui).subspan(slot * ff, ff));
    Near(std::span(activation).subspan(slot * ff, ff), expected_activation,
         "fused SwiGLU CPU");
    Near(std::span(old_activation).subspan(slot * ff, ff), expected_activation,
         "separate SwiGLU CPU");
    const auto rotated = down.Rotate(expert, old_activation.data() + slot * ff);
    gufo::test::CheckExl3Half(rotated, std::span(frozen).subspan(slot * ff, ff),
                              "down rotation");
    const auto reference = down.Dot(expert, frozen.data() + slot * ff);
    Near(std::span(down_inner).subspan(slot * k, k), reference,
         "down F32 frozen-input stage");
    std::vector<double> restored(reference.begin(), reference.end());
    ex::HadamardBlocks(std::span<double>(restored));
    std::vector<float> expected(k);
    for (unsigned j = 0; j < k; ++j)
      expected[j] = restored[j] * ex::HalfToDouble(down.svh[expert * k + j]);
    std::copy(expected.begin(), expected.end(),
              expected_rows.begin() + slot * k);
    Near(std::span(actual).subspan(slot * k, k), expected,
         "routed output F32 frozen-input contract");
  }
  // Decode glue: the untraced call (restore folded into the down-input
  // scaling) stores the traced call's bytes; raw down dots plus the fused
  // restore/combine equal the restored rows plus MoeEpilogue, byte for byte.
  {
    auto* untraced = buffers.Make<float>(assignments * k);
    gpu::Exl3RoutedMlp(layer, dx, di, g, u, untraced, rows, used, s, nullptr);
    Near(Read(untraced, assignments * k), expected_rows,
         "fused restore/scale changed routed rows");
    std::vector<float> weights(assignments), shared_rows(rows * k),
        gates(rows * 2);
    for (auto& v : weights)
      v = (int(rng() % 1000) + 1) * 0.001F;
    for (auto& v : shared_rows)
      v = (int(rng() % 2000) - 1000) * 0.001F;
    for (auto& v : gates)
      v = (int(rng() % 2000) - 1000) * 0.004F;
    auto* dw = buffers.Copy(weights);
    auto* dsh = buffers.Copy(shared_rows);
    auto* dg = buffers.Copy(gates);
    auto* reference = buffers.Make<float>(rows * k);
    gpu::MoeEpilogue(y, dw, dsh, dg + 1, 2, reference, rows, used, k, nullptr);
    auto* raw = buffers.Make<float>(assignments * k);
    gpu::Exl3RoutedMlp(layer, dx, di, g, u, raw, rows, used, s, nullptr,
                       nullptr, false, true);
    auto* combined = buffers.Make<float>(rows * k);
    gpu::Exl3RoutedCombine(layer, di, rows, used, raw, dw, dsh, dg + 1, 2,
                           combined, nullptr);
    const auto expected = Combine(expected_rows, weights, shared_rows,
                                  std::span(gates).subspan(1), 2, used, k);
    Near(Read(reference, rows * k), expected, "separate routed combine CPU");
    Near(Read(combined, rows * k), expected, "fused routed combine CPU");
    // Router top-k with the routed tiles: the same IDs/weights as RouterTopK
    // and, through tiles_ready, the same routed rows as BuildTiles' tiles.
    // Two launches check that the arrival counter returns to zero.
    std::vector<float> logits(rows * (experts + 1));
    for (auto& v : logits)
      v = (int(rng() % 4000) - 2000) * 0.002F;
    auto* dl = buffers.Copy(logits);
    auto* ref_ids = buffers.Make<std::int32_t>(assignments);
    auto* ref_w = buffers.Make<float>(assignments);
    gpu::RouterTopK(dl, experts + 1, ref_ids, ref_w, rows, experts, used,
                    nullptr);
    auto* arrivals = buffers.Make<std::uint32_t>(1);
    auto* tile_ids = buffers.Make<std::int32_t>(assignments);
    auto* tile_w = buffers.Make<float>(assignments);
    auto* built = buffers.Make<float>(assignments * k);
    auto* fused_rows = buffers.Make<float>(assignments * k);
    gpu::Exl3RoutedMlp(layer, dx, ref_ids, g, u, built, rows, used, s, nullptr,
                       nullptr, false, true);
    for (unsigned launch = 0; launch < 2; ++launch) {
      gpu::RouterTopKTiles(dl, experts + 1, tile_ids, tile_w, rows, experts,
                           used, s.tiles, s.tile_count, arrivals,
                           gpu::Exl3RouteTileRows(rows), nullptr);
      Require(Read(arrivals, 1)[0] == 0, "router tile arrivals not reset");
      const auto route = Read(ref_ids, assignments);
      Require(route == Read(tile_ids, assignments), "router tile IDs");
      RouterWeights(logits, route, experts, used, Read(ref_w, assignments),
                    Read(tile_w, assignments));
      gpu::Exl3RoutedMlp(layer, dx, tile_ids, g, u, fused_rows, rows, used, s,
                         nullptr, nullptr, true, true);
      const auto a = Read(built, assignments * k),
                 b = Read(fused_rows, assignments * k);
      for (unsigned slot = 0; slot < assignments; ++slot) {
        const auto e = route[slot];
        const auto* row = input.data() + (slot / used) * k;
        const auto active =
            Activation(gate, up, e, gate.Dot(e, gate.Rotate(e, row).data()),
                       up.Dot(e, up.Rotate(e, row).data()));
        const auto raw = down.Dot(e, down.Rotate(e, active.data()).data());
        Near(std::span(a).subspan(slot * k, k), raw, "routed CPU", 2e-3);
        Near(std::span(b).subspan(slot * k, k), raw, "fused routed CPU", 2e-3);
      }
    }
  }
  // Capture the complete producer + scale + dot path. Input is regenerated
  // on each replay; the scaled scratch must never be scaled twice.
  if (rows == 3) {
    hipStream_t stream;
    Check(hipStreamCreate(&stream));
    Check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    gpu::Exl3RoutedMlp(layer, dx, di, g, u, y, rows, used, s, stream);
    hipGraph_t graph;
    Check(hipStreamEndCapture(stream, &graph));
    hipGraphExec_t executable;
    Check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (unsigned replay = 0; replay < 2; ++replay) {
      Check(hipGraphLaunch(executable, stream));
      Check(hipStreamSynchronize(stream));
      Near(Read(y, assignments * k), expected_rows,
           "scaled routed graph replay changed output");
    }
    Check(hipGraphExecDestroy(executable));
    Check(hipGraphDestroy(graph));
    Check(hipStreamDestroy(stream));
  }
}

// k = 272 and 352 end the routed GEMV K loop partway through a pair's first
// or second group; n = 80 leaves waves past the last output tile.
void DownFixtures(int bits, bool half = false, unsigned k = 640,
                  unsigned n = 128) {
  constexpr unsigned rows = 8;
  Buffers buffers;
  Bank down(buffers, k, n, 1, 5, true, bits, half);
  std::vector<std::uint16_t> input(rows * k);
  for (unsigned j = 0; j < k; ++j) {
    input[j] = j & 1 ? 0x8000 : 0;            // signed zero
    input[k + j] = (j & 1 ? 0x8000 : 0) | 1;  // smallest subnormal
    input[2 * k + j] = (j & 1 ? 0x8000 : 0) | (1 + j % 1023);
    input[3 * k + j] = (j & 1 ? 0x8000 : 0) | 0x0400;  // smallest normal
    input[4 * k + j] = j == 0 ? 1 : 0x7bff;            // no overflow headroom
    input[5 * k + j] = j == 0 ? 1 : 0x53ff;            // exact headroom edge
    input[6 * k + j] = j == 0 ? 1 : 0x5400;            // one exponent too high
    input[7 * k + j] = j % 3 == 0 ? 0x8000 : 0x3c00;
  }
  input[3 * k - 1] = 0x83ff;  // largest negative subnormal
  gpu::Exl3RouteTile tile{};
  tile.count = rows;
  for (unsigned r = 0; r < rows; ++r)
    tile.slots[r] = r;
  gpu::Exl3Scratch s;
  s.tiles = buffers.Copy(std::vector{tile});
  s.tile_count = buffers.Copy(std::vector<std::uint32_t>{1});
  auto* original = buffers.Copy(input);
  auto* scaled = buffers.Copy(input);
  auto* control = buffers.Make<float>(rows * n);
  auto* output = buffers.Make<float>(rows * n);
  gpu::Exl3RoutedDown(down.weight, original, control, rows, 8, s, nullptr);
  s.down_exponents = buffers.Make<std::int32_t>(rows);
  gpu::Exl3RoutedDown(down.weight, scaled, output, rows, 8, s, nullptr);
  const auto exponents = Read(s.down_exponents, rows);
  Require(exponents == std::vector<std::int32_t>({0, 10, 10, 0, -1, 10, -1, 0}),
          "down exponent classification");
  const auto packed = Read(scaled, rows * k);
  const auto actual = Read(output, rows * n);
  const auto widened = Read(control, rows * n);
  for (unsigned r = 0; r < rows; ++r) {
    for (unsigned j = 0; j < k; ++j) {
      const auto index = r * k + j;
      if (exponents[r] <= 0)
        Require(packed[index] == input[index],
                "fallback or zero row was mutated");
      else {
        Require((packed[index] & 0x7fff) == 0 ||
                    ((packed[index] & 0x7fff) >= 0x400 &&
                     (packed[index] & 0x7fff) < 0x7c00),
                "scaled row retains a subnormal or overflows");
        const auto restored = ex::HalfFromDouble(
            std::ldexp(ex::HalfToDouble(packed[index]), -exponents[r]));
        Require(restored == input[index],
                "power-of-two scaling changed producer bits");
      }
    }
    const auto expected = down.Dot(0, input.data() + r * k);
    Near(std::span(actual).subspan(r * n, n), expected, "down CPU F32");
    Near(std::span(widened).subspan(r * n, n), expected,
         "widened down CPU F32");
  }
  // Exercise every live count in the specialized R3/R4/R8 bodies, including
  // negative-exponent FP32 fallback rows, against the eight-row tiles above
  // (themselves a live-row body since R5-R8 tiles specialize too); unused
  // slots are poisoned and output has guards.
  for (unsigned cap : {3U, 4U, 8U}) {
    for (unsigned live = 1; live <= cap; ++live) {
      std::vector<gpu::Exl3RouteTile> tiles;
      for (unsigned first = 0; first < rows; first += live) {
        gpu::Exl3RouteTile part{};
        std::fill(std::begin(part.slots), std::end(part.slots), -1);
        part.count = std::min(live, rows - first);
        for (unsigned r = 0; r < part.count; ++r)
          part.slots[r] = first + r;
        tiles.push_back(part);
      }
      s.tiles = buffers.Copy(tiles);
      s.tile_count = buffers.Copy(
          std::vector<std::uint32_t>{static_cast<std::uint32_t>(tiles.size())});
      Check(hipMemcpy(scaled, input.data(), input.size() * sizeof(input[0]),
                      hipMemcpyHostToDevice));
      auto* guarded = buffers.Copy(std::vector<float>(rows * n + 2, 12345.0F));
      gpu::Exl3RoutedDown(down.weight, scaled, guarded + 1, rows, cap, s,
                          nullptr);
      const auto result = Read(guarded, rows * n + 2);
      Require(result.front() == 12345.0F && result.back() == 12345.0F,
              "live-row down output guard");
      for (unsigned r = 0; r < rows; ++r)
        Near(std::span(result).subspan(1 + r * n, n),
             down.Dot(0, input.data() + r * k), "live-row down CPU F32");
    }
  }
}

// Deliberately simple raw-inner adapter to qualify our dispatch/producer/
// fallback/restore independently of X3. The oracle below is independent F32;
// this adapter is not a substitute for W3's actual WMMA unit qualification.
__global__ void ControlBucketDots(const std::uint16_t* weights,
                                  const gpu::Exl3ExpertBucket* buckets,
                                  const std::uint32_t* count,
                                  const std::uint16_t* input, float* output,
                                  unsigned k, unsigned n) {
  if (blockIdx.x >= *count)
    return;
  const auto bucket = buckets[blockIdx.x];
  for (unsigned i = threadIdx.x; i < bucket.count * n; i += blockDim.x) {
    const unsigned row = bucket.first + i / n, column = i % n;
    float sum = 0;
    for (unsigned j = 0; j < k; ++j) {
      float w = static_cast<float>(reinterpret_cast<const _Float16*>(
          weights)[(std::size_t{bucket.expert} * k + j) * n + column]);
      float x = static_cast<float>(
          reinterpret_cast<const _Float16*>(input)[std::size_t{row} * k + j]);
      asm volatile("" : "+v"(w), "+v"(x));
      sum = __builtin_fmaf(w, x, sum);
    }
    output[std::size_t{row} * n + column] = sum;
  }
}
__global__ void PoisonUnsafeDots(const std::int32_t* exponents, unsigned rows,
                                 unsigned n, float* output) {
  const unsigned row = blockIdx.x;
  if (row < rows && exponents[row] < 0)
    for (unsigned column = threadIdx.x; column < n; column += blockDim.x)
      output[std::size_t{row} * n + column] = __builtin_nanf("");
}
const std::int32_t* poison_exponents = nullptr;
unsigned poison_rows = 0;
const ex::DeviceLinear* control_banks[3];
const std::uint16_t* control_weights[3];
unsigned control_calls = 0;
void ControlGemm(const ex::DeviceLinear* bank,
                 const gpu::Exl3ExpertBucket* buckets,
                 const std::uint32_t* count, std::uint32_t capacity,
                 std::uint32_t tile_rows, const std::uint16_t* input,
                 float* output, std::uint32_t k, std::uint32_t n,
                 ex::BitRate rate, ex::Codebook codebook, hipStream_t stream) {
  // The control reads the CPU-decoded weights: any format.
  Require(ex::Supports(codebook, rate), "control bank format");
  Require(tile_rows == 16 || tile_rows == 32 || tile_rows == 64,
          "adapter tile row contract");
  unsigned index = 0;
  while (index < 3 && control_banks[index] != bank)
    ++index;
  Require(index < 3, "adapter expert bank contract");
  hipLaunchKernelGGL(ControlBucketDots, dim3(capacity), dim3(128), 0, stream,
                     control_weights[index], buckets, count, input, output, k,
                     n);
  Check(hipGetLastError());
}

gpu::Exl3BucketGemm candidate_gemm = nullptr;
void ObservedGemm(const ex::DeviceLinear* bank,
                  const gpu::Exl3ExpertBucket* buckets,
                  const std::uint32_t* count, std::uint32_t capacity,
                  std::uint32_t tile_rows, const std::uint16_t* input,
                  float* output, std::uint32_t k, std::uint32_t n,
                  ex::BitRate rate, ex::Codebook codebook, hipStream_t stream) {
  ++control_calls;
  candidate_gemm(bank, buckets, count, capacity, tile_rows, input, output, k, n,
                 rate, codebook, stream);
  if (poison_exponents != nullptr && bank == control_banks[2])
    hipLaunchKernelGGL(PoisonUnsafeDots, dim3(poison_rows), dim3(256), 0,
                       stream, poison_exponents, poison_rows, n, output);
  Check(hipGetLastError());
}

void PrefillDispatch(gpu::Exl3BucketGemm gemm, int bits, int up_bits = 0,
                     int down_bits = 0) {
  candidate_gemm = gemm;
  constexpr unsigned rows = 17, used = 2, experts = 4, k = 128, ff = 640;
  constexpr unsigned assignments = rows * used, tile_rows = 16;
  Buffers buffers;
  Bank gate(buffers, k, ff, experts, 9, true, bits),
      up(buffers, k, ff, experts, 10, true, up_bits == 0 ? bits : up_bits),
      down(buffers, ff, k, experts, 11, true,
           down_bits == 0 ? bits : down_bits);
  gpu::DeviceLayer layer;
  layer.ffn_gate_exps = gate.weight;
  layer.ffn_up_exps = up.weight;
  layer.ffn_down_exps = down.weight;
  control_banks[0] = gate.weight.device_exl3;
  control_banks[1] = up.weight.device_exl3;
  control_banks[2] = down.weight.device_exl3;
  control_weights[0] = buffers.Copy(gate.inner);
  control_weights[1] = buffers.Copy(up.inner);
  control_weights[2] = buffers.Copy(down.inner);
  control_calls = 0;
  std::vector<float> input(rows * k);
  std::vector<std::int32_t> ids(assignments);
  for (unsigned i = 0; i < input.size(); ++i)
    input[i] = (int(i % 97) - 48) * 0.00003125F;
  for (unsigned i = 0; i < assignments; ++i)
    ids[i] = i % experts;
  gpu::Exl3PrefillScratch s;
  s.max_assignments = assignments;
  s.max_buckets = experts + assignments / tile_rows;
  s.offsets = buffers.Make<std::uint32_t>(experts + 1);
  s.slots = buffers.Make<std::int32_t>(assignments);
  s.buckets = buffers.Make<gpu::Exl3ExpertBucket>(s.max_buckets);
  s.bucket_count = buffers.Make<std::uint32_t>(1);
  s.input = buffers.Make<std::uint16_t>(assignments * ff);
  s.gate = buffers.Make<float>(assignments * ff);
  s.up = buffers.Make<float>(assignments * ff);
  s.out = buffers.Make<float>(assignments * k);
  s.down_exponents = buffers.Make<std::int32_t>(assignments);
  gpu::Exl3PrefillTrace trace;
  trace.gate_up_input = buffers.Make<std::uint16_t>(2 * assignments * k);
  trace.gate_inner = buffers.Make<float>(assignments * ff);
  trace.up_inner = buffers.Make<float>(assignments * ff);
  trace.activation = buffers.Make<float>(assignments * ff);
  trace.down_input = buffers.Make<std::uint16_t>(assignments * ff);
  trace.fallback_counts = buffers.Make<std::uint32_t>(2);
  auto* dx = buffers.Copy(input);
  auto* di = buffers.Copy(ids);
  auto* y = buffers.Make<float>(assignments * k);
  gpu::Exl3PrefillExperts(layer, dx, di, y, rows, used, tile_rows, s,
                          ObservedGemm, nullptr, &trace);
  Require(control_calls == 3,
          "prefill must dispatch three bounded bank launches");
  const auto map = Read(s.slots, assignments);
  const auto gate_input = Read(trace.gate_up_input, 2 * assignments * k);
  const auto gate_inner = Read(trace.gate_inner, assignments * ff);
  const auto up_inner = Read(trace.up_inner, assignments * ff);
  const auto activation = Read(trace.activation, assignments * ff);
  const auto scaled = Read(s.input, assignments * ff);
  const auto exponents = Read(s.down_exponents, assignments);
  const auto actual = Read(y, assignments * k);
  auto* control_gate = buffers.Make<float>(assignments * ff);
  auto* control_up = buffers.Make<float>(assignments * ff);
  auto* control_down = buffers.Make<float>(assignments * k);
  ControlGemm(gate.weight.device_exl3, s.buckets, s.bucket_count, s.max_buckets,
              tile_rows, trace.gate_up_input, control_gate, k, ff,
              {bits, false}, gate.codebook, nullptr);
  ControlGemm(up.weight.device_exl3, s.buckets, s.bucket_count, s.max_buckets,
              tile_rows, trace.gate_up_input + assignments * k, control_up, k,
              ff, up.descriptors[0].rate, up.codebook, nullptr);
  ControlGemm(down.weight.device_exl3, s.buckets, s.bucket_count, s.max_buckets,
              tile_rows, s.input, control_down, ff, k, down.descriptors[0].rate,
              down.codebook, nullptr);
  const auto control_gate_inner = Read(control_gate, assignments * ff);
  const auto control_up_inner = Read(control_up, assignments * ff);
  const auto control_down_inner = Read(control_down, assignments * k);
  std::vector<float> expected_output(assignments * k);
  for (unsigned packed = 0; packed < assignments; ++packed) {
    const unsigned slot = map[packed], expert = ids[slot];
    const float* x = input.data() + (slot / used) * k;
    const auto gr = gate.Rotate(expert, x), ur = up.Rotate(expert, x);
    gufo::test::CheckExl3Half(gr, std::span(gate_input).subspan(packed * k, k),
                              "bucket gate rotation");
    gufo::test::CheckExl3Half(
        ur, std::span(gate_input).subspan((assignments + packed) * k, k),
        "bucket up rotation");
    const auto gd = gate.Dot(expert, gr.data()), ud = up.Dot(expert, ur.data());
    Near(std::span(gate_inner).subspan(packed * ff, ff), gd,
         "bucket gate F32 inner stage");
    Near(std::span(up_inner).subspan(packed * ff, ff), ud,
         "bucket up F32 inner stage");
    Near(std::span(control_gate_inner).subspan(packed * ff, ff), gd,
         "bucket gate vs FMA control on frozen input");
    Near(std::span(control_up_inner).subspan(packed * ff, ff), ud,
         "bucket up vs FMA control on frozen input");
    auto expected_activation = gate.Restore(expert, gd);
    const auto restored_up = up.Restore(expert, ud);
    for (unsigned j = 0; j < ff; ++j) {
      const float g = expected_activation[j];
      expected_activation[j] = (g / (1.0F + std::exp(-g))) * restored_up[j];
    }
    Require(std::any_of(expected_activation.begin(), expected_activation.end(),
                        [](float value) { return value != 0; }),
            "bucket fixture must exercise nonzero activation");
    Near(std::span(activation).subspan(packed * ff, ff), expected_activation,
         "bucket restored gate/up + activation F32 stage");
    // Only after independent validation may this FP16 boundary be frozen.
    const auto rotated = down.Rotate(expert, activation.data() + packed * ff);
    for (unsigned j = 0; j < ff; ++j) {
      const auto bits = scaled[packed * ff + j];
      const auto restored =
          exponents[packed] > 0
              ? ex::HalfFromDouble(
                    std::ldexp(ex::HalfToDouble(bits), -exponents[packed]))
              : bits;
      gufo::test::CheckExl3Half(ex::HalfToDouble(rotated[j]), restored,
                                "prefill down rotation");
    }
    const auto dot = down.Dot(expert, rotated.data());
    std::vector<double> restored(dot.begin(), dot.end());
    ex::HadamardBlocks(std::span<double>(restored));
    std::vector<float> expected(k);
    for (unsigned j = 0; j < k; ++j)
      expected[j] = restored[j] * ex::HalfToDouble(down.svh[expert * k + j]);
    std::copy(expected.begin(), expected.end(),
              expected_output.begin() + slot * k);
    Near(std::span(actual).subspan(slot * k, k), expected,
         "bucket prefill frozen-input F32 output");
    std::vector<float> unscaled_control(k);
    for (unsigned j = 0; j < k; ++j) {
      const float raw = control_down_inner[packed * k + j];
      unscaled_control[j] =
          exponents[packed] > 0 ? std::ldexp(raw, -exponents[packed]) : raw;
    }
    Near(down.Restore(expert, unscaled_control), expected,
         "bucket down vs widened FMA control on frozen input");
  }
  if (gemm == gpu::Exl3PrefillBucketInner) {
    Check(hipMemset(y, 0xff, assignments * k * sizeof(float)));
    gpu::Exl3PrefillExperts(layer, dx, di, y, rows, used, tile_rows, s,
                            nullptr);
    const auto production = Read(y, assignments * k);
    Near(production, expected_output, "default production adapter against CPU");
    // Raw dots + fused combine == restored rows + MoeEpilogue, bit for bit.
    std::vector<float> weights(assignments), shared(rows * k),
        gate_logits(rows * 3);
    for (unsigned i = 0; i < assignments; ++i)
      weights[i] = 0.05F + 0.01F * float(i % 13);
    for (unsigned i = 0; i < shared.size(); ++i)
      shared[i] = (int(i % 31) - 15) * 0.0125F;
    for (unsigned i = 0; i < gate_logits.size(); ++i)
      gate_logits[i] = (int(i % 7) - 3) * 0.5F;
    auto* dw = buffers.Copy(weights);
    auto* dsh = buffers.Copy(shared);
    auto* dg = buffers.Copy(gate_logits);
    auto* combined = buffers.Make<float>(rows * k);
    auto* reference = buffers.Make<float>(rows * k);
    gpu::MoeEpilogue(y, dw, dsh, dg + 1, 3, reference, rows, used, k, nullptr);
    auto raw_scratch = s;
    raw_scratch.inverse = buffers.Make<std::int32_t>(assignments);
    gpu::Exl3PrefillExpertsRaw(layer, dx, di, rows, used, tile_rows,
                               raw_scratch, nullptr);
    gpu::Exl3PrefillCombine(layer, raw_scratch, di, rows, used, dw, dsh, dg + 1,
                            3, combined, nullptr);
    Check(hipDeviceSynchronize());
    const auto want = Combine(expected_output, weights, shared,
                              std::span(gate_logits).subspan(1), 3, used, k);
    Near(Read(reference, rows * k), want, "FP32 combine CPU");
    Near(Read(combined, rows * k), want, "FP16 combine CPU", 2e-3);
    gpu::Exl3PrefillExpertsRaw(layer, dx, di, rows, used, tile_rows,
                               raw_scratch, nullptr);
    gpu::Exl3PrefillCombine(layer, raw_scratch, di, rows, used, dw, dsh, dg + 1,
                            3, combined, nullptr);
    Check(hipDeviceSynchronize());
    const auto again = Read(combined, rows * k);
    Near(again, want, "repeated FP16 combine CPU", 2e-3);
  }
  hipStream_t stream;
  Check(hipStreamCreate(&stream));
  Check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
  if (gemm == gpu::Exl3PrefillBucketInner)
    gpu::Exl3PrefillExperts(layer, dx, di, y, rows, used, tile_rows, s, stream);
  else
    gpu::Exl3PrefillExperts(layer, dx, di, y, rows, used, tile_rows, s,
                            ObservedGemm, stream, nullptr);
  hipGraph_t graph;
  Check(hipStreamEndCapture(stream, &graph));
  hipGraphExec_t executable;
  Check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  for (unsigned replay = 0; replay < 2; ++replay) {
    Check(hipGraphLaunch(executable, stream));
    Check(hipStreamSynchronize(stream));
    const auto repeated = Read(y, assignments * k);
    Near(repeated, expected_output, "graph replay expert CPU");
  }
  Check(hipGraphExecDestroy(executable));
  Check(hipGraphDestroy(graph));
  Check(hipStreamDestroy(stream));
}

// Independent dense Sylvester oracle on frozen FP16 raw dots. Integer sums
// and power-of-two weights isolate the restore products; irregular scales
// also exercise their FP32 rounding order without a second GPU reference.
void PrefillCombineFrozenRows(bool irregular_scales = false,
                              unsigned used = 3) {
  constexpr unsigned rows = 5, width = 256;
  const unsigned experts = used + 3, assignments = rows * used;
  Buffers buffers;
  std::vector<std::int32_t> ids(assignments), inverse(assignments);
  for (unsigned a = 0; a < assignments; ++a)
    ids[a] = (experts - 1 + a % used + a / used) % experts;
  unsigned packed = 0;
  for (unsigned e = 0; e < experts; ++e)
    for (unsigned a = 0; a < assignments; ++a)
      if (ids[a] == static_cast<std::int32_t>(e))
        inverse[a] = packed++;
  std::vector<std::uint16_t> raw(assignments * width);
  const auto dot = [](unsigned a, unsigned j) {
    return int((a * 13 + j * 7) % 17) - 8;
  };
  for (unsigned a = 0; a < assignments; ++a)
    for (unsigned j = 0; j < width; ++j)
      raw[inverse[a] * width + j] = ex::HalfFromDouble(dot(a, j) / 64.0);
  const auto scale = [irregular_scales](unsigned e, unsigned j) {
    const float mantissa =
        irregular_scales ? 1.0F + float((e * 13 + j) % 7) / 32.0F : 1.0F;
    return std::ldexp(((e + j) % 3) == 0 ? -mantissa : mantissa,
                      int((e + j / 128) % 3) - 1);
  };
  std::vector<ex::DeviceLinear> bank(experts);
  for (unsigned e = 0; e < experts; ++e) {
    std::vector<std::uint16_t> svh(width);
    for (unsigned j = 0; j < width; ++j)
      svh[j] = ex::HalfFromDouble(scale(e, j));
    bank[e].svh = buffers.Copy(svh);
  }
  std::vector<float> weights(assignments), shared(rows * width), gates(rows);
  for (unsigned a = 0; a < assignments; ++a)
    weights[a] = std::ldexp(1.0F, -int(1 + a % 4));
  for (unsigned i = 0; i < shared.size(); ++i)
    shared[i] = (int(i % 11) - 5) / 32.0F;
  std::vector<float> expected(rows * width);
  for (unsigned t = 0; t < rows; ++t)
    for (unsigned j = 0; j < width; ++j) {
      volatile float acc = 0.0F;
      for (unsigned slot = 0; slot < used; ++slot) {
        const unsigned a = t * used + slot;
        int sum = 0;
        for (unsigned col = 0; col < 128; ++col) {
          const int sign = (std::popcount((j % 128) & col) % 2) ? -1 : 1;
          sum += sign * dot(a, (j / 128) * 128 + col);
        }
        // Preserve the two FP32 products independently of compiler
        // reassociation; non-power-of-two scales exercise this boundary.
        volatile float scaled = (sum / 64.0F) * ar::kHadamardScale;
        const float restored = scaled * scale(ids[a], j);
        acc = acc + weights[a] * restored;
      }
      expected[t * width + j] = acc + 0.5F * shared[t * width + j];
    }
  gpu::DeviceLayer layer;
  layer.ffn_down_exps.device_exl3 = buffers.Copy(bank);
  layer.ffn_down_exps.rows = width;
  layer.ffn_down_exps.experts = experts;
  gpu::Exl3PrefillScratch scratch;
  scratch.inverse = buffers.Copy(inverse);
  scratch.out = reinterpret_cast<float*>(buffers.Copy(raw));
  auto* di = buffers.Copy(ids);
  auto* dw = buffers.Copy(weights);
  auto* ds = buffers.Copy(shared);
  auto* dg = buffers.Copy(gates);
  auto* output = buffers.Make<float>(rows * width);
  for (unsigned first : {0U, rows - 1}) {
    auto tail = scratch;
    tail.inverse += first * used;
    gpu::Exl3PrefillCombine(layer, tail, di + first * used, rows - first, used,
                            dw + first * used, ds + first * width, dg + first,
                            1, output, nullptr);
    Check(hipDeviceSynchronize());
    const auto actual = Read(output, (rows - first) * width);
    Near(actual, std::span(expected).subspan(first * width),
         "frozen CPU combine");
  }
}

void PrefillUnsafeRows(gpu::Exl3BucketGemm gemm, int bits) {
  candidate_gemm = gemm;
  // More rows than the worker grid, and more N tiles than eight waves.
  constexpr unsigned rows = 513, k = 128, n = 640, experts = 2, tile_rows = 32;
  Buffers buffers;
  Bank down(buffers, k, n, experts, 17, true, bits);
  control_banks[0] = control_banks[1] = nullptr;
  control_weights[0] = control_weights[1] = nullptr;
  control_banks[2] = down.weight.device_exl3;
  control_weights[2] = buffers.Copy(down.inner);
  gpu::Exl3PrefillScratch s;
  s.max_assignments = rows;
  s.max_buckets = experts + rows / tile_rows;
  s.offsets = buffers.Make<std::uint32_t>(experts + 1);
  s.slots = buffers.Make<std::int32_t>(rows);
  s.buckets = buffers.Make<gpu::Exl3ExpertBucket>(s.max_buckets);
  s.bucket_count = buffers.Make<std::uint32_t>(1);
  s.input = buffers.Make<std::uint16_t>(rows * k);
  s.out = buffers.Make<float>(rows * n);
  s.down_exponents = buffers.Make<std::int32_t>(rows);
  std::vector<std::int32_t> ids(rows);
  for (unsigned r = 0; r < rows; ++r)
    ids[r] = r % experts;
  gpu::Exl3BuildExpertBuckets(buffers.Copy(ids), rows, experts, tile_rows,
                              s.offsets, s.slots, s.buckets, s.bucket_count,
                              s.max_buckets, nullptr);
  const auto slots = Read(s.slots, rows);
  std::vector<std::uint16_t> input(rows * k);
  const std::vector<unsigned> unsafe{0, 255, 256, 512};
  for (unsigned r : unsafe) {
    std::fill_n(input.begin() + r * k, k, 0x7bff);
    input[r * k] = 1;
  }
  std::fill_n(input.begin() + k, k, 1);  // Safe, nonzero subnormal row.
  auto* original = buffers.Copy(input);
  gpu::Exl3PrefillTrace trace;
  trace.fallback_counts = buffers.Make<std::uint32_t>(2);
  poison_exponents = s.down_exponents;
  poison_rows = rows;
  const auto enqueue = [&](hipStream_t stream) {
    Check(hipMemcpyAsync(s.input, original,
                         input.size() * sizeof(std::uint16_t),
                         hipMemcpyDeviceToDevice, stream));
    gpu::Exl3PrefillDown(down.weight, rows, tile_rows, s, ObservedGemm, stream,
                         &trace);
  };
  enqueue(nullptr);
  const auto actual = Read(s.out, rows * n);
  const auto exponents = Read(s.down_exponents, rows);
  const auto counts = Read(trace.fallback_counts, 2);
  Require(counts[0] == 256 && counts[1] == unsafe.size(),
          "bounded fallback block/unsafe-row counts");
  for (unsigned r = 0; r < rows; ++r)
    Require((exponents[r] < 0) ==
                (std::find(unsafe.begin(), unsafe.end(), r) != unsafe.end()),
            "prefill unsafe-to-scale classification");
  Require(exponents[1] == 10, "prefill safe subnormal row was not scaled");

  // Widened GPU control uses the original, unscaled FP16 row and exactly
  // the decode FMA/reduction tree. Never allow the packed adapter's poisoned
  // unsafe results to act as the expected output.
  gpu::Exl3Scratch widened_scratch;
  std::vector<gpu::Exl3RouteTile> tiles;
  for (unsigned r : unsafe) {
    gpu::Exl3RouteTile tile{};
    tile.expert = ids[slots[r]];
    tile.count = 1;
    tile.slots[0] = r;
    tiles.push_back(tile);
  }
  widened_scratch.tiles = buffers.Copy(tiles);
  widened_scratch.tile_count =
      buffers.Copy(std::vector<std::uint32_t>{unsigned(tiles.size())});
  auto* widened = buffers.Make<float>(rows * n);
  gpu::Exl3RoutedDown(down.weight, original, widened, rows, 1, widened_scratch,
                      nullptr);
  const auto widened_inner = Read(widened, rows * n);
  for (unsigned r : unsafe) {
    const unsigned expert = ids[slots[r]];
    Near(std::span(widened_inner).subspan(r * n, n),
         down.Dot(expert, input.data() + r * k),
         "prefill widened control F32 inner");
    Near(std::span(actual).subspan(r * n, n),
         down.Restore(expert, std::span(widened_inner).subspan(r * n, n)),
         "prefill unsafe fallback vs widened control");
  }
  Near(std::span(actual).subspan(n, n),
       down.Restore(ids[slots[1]], down.Dot(ids[slots[1]], input.data() + k)),
       "prefill scaled subnormal row F32 output");
  // Put each same rounded row alone in a bucket, including an expert other
  // than zero, and require exact bytes against the larger worker grid.
  gpu::Exl3PrefillScratch single;
  single.max_assignments = single.max_buckets = 1;
  single.offsets = buffers.Make<std::uint32_t>(experts + 1);
  single.buckets = buffers.Make<gpu::Exl3ExpertBucket>(1);
  single.bucket_count = buffers.Copy(std::vector<std::uint32_t>{1});
  single.input = buffers.Make<std::uint16_t>(k);
  single.out = buffers.Make<float>(n);
  single.down_exponents = buffers.Make<std::int32_t>(1);
  for (unsigned row : {0U, 1U, 255U, 256U, 512U}) {
    const unsigned expert = ids[slots[row]];
    const std::vector<std::uint32_t> offsets{0, expert == 0 ? 1U : 0U, 1};
    const gpu::Exl3ExpertBucket descriptor{expert, 1, 0};
    Check(hipMemcpy(single.offsets, offsets.data(),
                    offsets.size() * sizeof(std::uint32_t),
                    hipMemcpyHostToDevice));
    Check(hipMemcpy(single.buckets, &descriptor, sizeof(descriptor),
                    hipMemcpyHostToDevice));
    Check(hipMemcpy(single.input, original + row * k, k * sizeof(std::uint16_t),
                    hipMemcpyDeviceToDevice));
    poison_exponents = single.down_exponents;
    poison_rows = 1;
    gpu::Exl3PrefillDown(down.weight, 1, tile_rows, single, ObservedGemm,
                         nullptr);
    const auto alone = Read(single.out, n);
    const auto expected =
        down.Restore(expert, down.Dot(expert, input.data() + row * k));
    Near(alone, expected, "scalar down CPU");
    Near(std::span(actual).subspan(row * n, n), expected,
         "worker-grid down CPU");
  }
  poison_exponents = s.down_exponents;
  poison_rows = rows;
  hipStream_t stream;
  Check(hipStreamCreate(&stream));
  Check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
  enqueue(stream);
  hipGraph_t graph;
  Check(hipStreamEndCapture(stream, &graph));
  hipGraphExec_t executable;
  Check(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
  for (unsigned replay = 0; replay < 2; ++replay) {
    Check(hipGraphLaunch(executable, stream));
    Check(hipStreamSynchronize(stream));
    const auto repeated = Read(s.out, rows * n);
    for (unsigned r = 0; r < rows; ++r) {
      const auto e = ids[slots[r]];
      Near(std::span(repeated).subspan(r * n, n),
           down.Restore(e, down.Dot(e, input.data() + r * k)),
           "graph fallback CPU");
    }
    Require(Read(trace.fallback_counts, 2) == counts,
            "fallback replay retained stale counts");
  }
  // The same graph must stop falling back when device row eligibility changes.
  std::fill(input.begin(), input.end(), 0);
  Check(hipMemcpy(original, input.data(), input.size() * sizeof(std::uint16_t),
                  hipMemcpyHostToDevice));
  Check(hipGraphLaunch(executable, stream));
  Check(hipStreamSynchronize(stream));
  const auto no_work = Read(trace.fallback_counts, 2);
  Require(no_work[0] == 256 && no_work[1] == 0,
          "all-safe replay fallback launch bound");
  for (float value : Read(s.out, rows * n))
    Require(value == 0, "all-safe zero replay retained stale output");
  Check(hipGraphExecDestroy(executable));
  Check(hipGraphDestroy(graph));
  Check(hipStreamDestroy(stream));
  poison_exponents = nullptr;
  poison_rows = 0;
}

struct ExpertRun {
  std::vector<std::uint16_t> gate_up, down;
  std::vector<float> gate, up, activation, inner, output;
};

ExpertRun CpuExperts(const Bank& gate, const Bank& up, const Bank& down,
                     std::span<const float> x,
                     std::span<const std::int32_t> ids, unsigned used,
                     bool prefill) {
  ExpertRun y;
  const unsigned k = gate.k, ff = gate.n, count = ids.size();
  y.gate_up.resize(2 * count * k);
  y.gate.resize(count * ff);
  y.up.resize(count * ff);
  y.activation.resize(count * ff);
  y.down.resize(count * ff);
  if (!prefill)
    y.inner.resize(count * k);
  y.output.resize(count * k);
  std::vector<unsigned> order(count);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](auto a, auto b) { return ids[a] < ids[b]; });
  for (unsigned slot : order) {
    const auto e = ids[slot];
    const auto* row = x.data() + (slot / used) * k;
    const auto g = gate.Rotate(e, row), u = up.Rotate(e, row);
    const auto gd = gate.Dot(e, g.data()), ud = up.Dot(e, u.data());
    const auto act = Activation(gate, up, e, gd, ud);
    const auto dr = down.Rotate(e, act.data());
    const auto dots = down.Dot(e, dr.data());
    const auto out = down.Restore(e, dots);
    const auto copy = [&](const auto& v, auto& dst, unsigned offset) {
      std::copy(v.begin(), v.end(), dst.begin() + offset);
    };
    copy(g, y.gate_up, slot * k);
    copy(u, y.gate_up, (count + slot) * k);
    copy(gd, y.gate, slot * ff);
    copy(ud, y.up, slot * ff);
    copy(act, y.activation, slot * ff);
    copy(dr, y.down, slot * ff);
    if (!prefill)
      copy(dots, y.inner, slot * k);
    copy(out, y.output, slot * k);
  }
  return y;
}
void CheckRun(const ExpertRun& cpu, const ExpertRun& got, unsigned k,
              unsigned ff, unsigned used, bool first_token_only = false) {
  const auto floats = [&](const auto& ref, const auto& output, unsigned width,
                          const char* label, double limit) {
    if (ref.empty() && output.empty())
      return;
    const auto n = first_token_only ? used * width : ref.size();
    Near(std::span(output).first(n), std::span(ref).first(n), label, limit);
  };
  const auto halves = [&](std::span<const std::uint16_t> ref,
                          std::span<const std::uint16_t> output,
                          const char* label) {
    std::vector<float> a(ref.size()), b(output.size());
    std::ranges::transform(ref, a.begin(), ex::HalfToDouble);
    std::ranges::transform(output, b.begin(), ex::HalfToDouble);
    Near(b, a, label, 2e-3);
  };
  const auto down_count = first_token_only ? used * ff : cpu.down.size();
  halves(std::span(cpu.down).first(down_count),
         std::span(got.down).first(down_count), "down rotation CPU");
  const auto plane = cpu.gate_up.size() / 2;
  const auto inputs = first_token_only ? used * k : plane;
  for (unsigned proj = 0; proj < 2; ++proj)
    halves(std::span(cpu.gate_up).subspan(proj * plane, inputs),
           std::span(got.gate_up).subspan(proj * plane, inputs),
           "gate/up rotation CPU");
  floats(cpu.gate, got.gate, ff, "gate dot CPU", 1e-5);
  floats(cpu.up, got.up, ff, "up dot CPU", 1e-5);
  floats(cpu.activation, got.activation, ff, "SwiGLU CPU", 1e-5);
  floats(cpu.inner, got.inner, k, "down dot CPU", 2e-3);
  floats(cpu.output, got.output, k, "expert output CPU", 2e-3);
}

// Reassemble every result by original token and expert slot. This observes
// actual production launches: width, tile position, route overlap and caller
// partition boundaries vary, while the compared row's input/expert stays fixed.
ExpertRun RunExperts(const gpu::DeviceLayer& layer,
                     const std::vector<float>& input,
                     const std::vector<std::int32_t>& ids,
                     const std::vector<unsigned>& order, unsigned cap,
                     bool scale, bool prefill, unsigned tile_rows,
                     gpu::Exl3BucketGemm gemm, bool reorder_slots) {
  const unsigned k = layer.ffn_gate_exps.cols, ff = layer.ffn_gate_exps.rows;
  const unsigned rows = order.size(), used = ids.size() / rows;
  const unsigned assignments = rows * used, capacity = cap * used;
  Buffers buffers;
  std::vector<float> reordered_input(input.size());
  std::vector<std::int32_t> reordered_ids(ids.size());
  for (unsigned r = 0; r < rows; ++r) {
    std::copy_n(input.data() + order[r] * k, k, reordered_input.data() + r * k);
    for (unsigned j = 0; j < used; ++j) {
      const unsigned original_slot = reorder_slots ? (j + order[r]) % used : j;
      reordered_ids[r * used + j] = ids[order[r] * used + original_slot];
    }
  }
  auto* dx = buffers.Copy(reordered_input);
  auto* di = buffers.Copy(reordered_ids);
  auto* g = buffers.Make<float>(capacity * ff);
  auto* u = buffers.Make<float>(capacity * ff);
  auto* y = buffers.Make<float>(capacity * k);
  gpu::Exl3Scratch routed;
  routed.tiles = buffers.Make<gpu::Exl3RouteTile>(capacity);
  routed.tile_count = buffers.Make<std::uint32_t>(1);
  routed.routed_input =
      buffers.Make<std::uint16_t>(capacity * std::max(2 * k, ff));
  if (scale)
    routed.down_exponents = buffers.Make<std::int32_t>(capacity);
  gpu::Exl3PrefillScratch bucket;
  if (prefill) {
    bucket.max_assignments = capacity;
    bucket.max_buckets =
        std::min(capacity, layer.ffn_gate_exps.experts + capacity / tile_rows);
    bucket.offsets =
        buffers.Make<std::uint32_t>(layer.ffn_gate_exps.experts + 1);
    bucket.slots = buffers.Make<std::int32_t>(capacity);
    bucket.buckets = buffers.Make<gpu::Exl3ExpertBucket>(bucket.max_buckets);
    bucket.bucket_count = buffers.Make<std::uint32_t>(1);
    bucket.input = routed.routed_input;
    bucket.gate = g;
    bucket.up = u;
    bucket.out = buffers.Make<float>(capacity * k);
    bucket.down_exponents = routed.down_exponents;
  }
  gpu::Exl3RoutedTrace trace;
  trace.gate_up_input = buffers.Make<std::uint16_t>(2 * capacity * k);
  trace.gate_inner = buffers.Make<float>(capacity * ff);
  trace.up_inner = buffers.Make<float>(capacity * ff);
  trace.activation = buffers.Make<float>(capacity * ff);
  trace.down_input = buffers.Make<std::uint16_t>(capacity * ff);
  trace.down_inner = buffers.Make<float>(capacity * k);
  const gpu::Exl3PrefillTrace bucket_trace{
      trace.gate_up_input, trace.gate_inner, trace.up_inner,
      trace.activation,    trace.down_input, nullptr};
  ExpertRun result;
  result.gate_up.resize(2 * assignments * k);
  result.down.resize(assignments * ff);
  result.gate.resize(assignments * ff);
  result.up.resize(assignments * ff);
  result.activation.resize(assignments * ff);
  if (!prefill)
    result.inner.resize(assignments * k);
  result.output.resize(assignments * k);
  for (unsigned first = 0; first < rows; first += cap) {
    const unsigned count = std::min(cap, rows - first), slots = count * used;
    if (prefill)
      gpu::Exl3PrefillExperts(layer, dx + first * k, di + first * used, y,
                              count, used, tile_rows, bucket, gemm, nullptr,
                              &bucket_trace);
    else
      gpu::Exl3RoutedMlp(layer, dx + first * k, di + first * used, g, u, y,
                         count, used, routed, nullptr, &trace);
    const auto gu = Read(trace.gate_up_input, 2 * slots * k);
    const auto gi = Read(trace.gate_inner, slots * ff);
    const auto ui = Read(trace.up_inner, slots * ff);
    const auto activation = Read(trace.activation, slots * ff);
    const auto down = Read(trace.down_input, slots * ff);
    const auto inner =
        prefill ? std::vector<float>{} : Read(trace.down_inner, slots * k);
    const auto output = Read(y, slots * k);
    std::vector<std::int32_t> map(slots);
    if (prefill)
      map = Read(bucket.slots, slots);
    else
      for (unsigned j = 0; j < slots; ++j)
        map[j] = j;
    for (unsigned packed = 0; packed < slots; ++packed) {
      const unsigned slot = map[packed], local_row = slot / used;
      const unsigned original_row = order[first + local_row];
      const unsigned original_slot =
          reorder_slots ? (slot % used + original_row) % used : slot % used;
      const unsigned destination = original_row * used + original_slot;
      for (unsigned projection = 0; projection < 2; ++projection)
        std::copy_n(gu.data() + (projection * slots + packed) * k, k,
                    result.gate_up.data() +
                        (projection * assignments + destination) * k);
      std::copy_n(gi.data() + packed * ff, ff,
                  result.gate.data() + destination * ff);
      std::copy_n(ui.data() + packed * ff, ff,
                  result.up.data() + destination * ff);
      std::copy_n(activation.data() + packed * ff, ff,
                  result.activation.data() + destination * ff);
      std::copy_n(down.data() + packed * ff, ff,
                  result.down.data() + destination * ff);
      if (!prefill)
        std::copy_n(inner.data() + slot * k, k,
                    result.inner.data() + destination * k);
      std::copy_n(output.data() + slot * k, k,
                  result.output.data() + destination * k);
    }
  }
  Require(std::any_of(
              result.output.begin(), result.output.end(),
              [](float value) { return value != 0 && std::isfinite(value); }),
          "invariance fixture must have nonzero finite output");
  return result;
}

void ExpertInvariance(bool prefill, gpu::Exl3BucketGemm gemm, int bits,
                      bool half = false) {
  if (prefill) {
    candidate_gemm = gemm;
    gemm = ObservedGemm;
  }
  constexpr unsigned k = 128, ff = 640, used = 3, experts = 12;
  const unsigned rows = prefill ? 65 : 17;
  Buffers buffers;
  Bank gate(buffers, k, ff, experts, 21, true, bits, half),
      up(buffers, k, ff, experts, 22, true, bits, half),
      down(buffers, ff, k, experts, 23, true, bits, half);
  gpu::DeviceLayer layer;
  layer.ffn_gate_exps = gate.weight;
  layer.ffn_up_exps = up.weight;
  layer.ffn_down_exps = down.weight;
  if (prefill) {
    control_banks[0] = gate.weight.device_exl3;
    control_banks[1] = up.weight.device_exl3;
    control_banks[2] = down.weight.device_exl3;
    control_weights[0] = buffers.Copy(gate.inner);
    control_weights[1] = buffers.Copy(up.inner);
    control_weights[2] = buffers.Copy(down.inner);
  }
  std::vector<float> input(rows * k);
  std::vector<std::int32_t> ids(rows * used);
  std::vector<unsigned> order(rows);
  std::mt19937 rng(24);
  for (auto& value : input)
    value = (int(rng() % 2000) - 1000) * 0.00003125F;
  for (unsigned r = 0; r < rows; ++r) {
    order[r] = r;
    for (unsigned j = 0; j < used; ++j)
      ids[r * used + j] = prefill ? j : (r * used + j) % experts;
  }
  for (bool scale : {false, true}) {
    if (prefill && !scale)
      continue;
    const auto serial = CpuExperts(gate, up, down, input, ids, used, prefill);
    CheckRun(serial,
             RunExperts(layer, input, ids, order, 1, scale, prefill, 16, gemm,
                        false),
             k, ff, used);
    const std::vector<unsigned> widths =
        prefill ? std::vector<unsigned>{1, 3, 17, 32, 33, 64, 65}
                : std::vector<unsigned>{1, 2, 3, 4, 5, 6, 7, 8, 9, 17};
    const std::vector<unsigned> tiles =
        prefill ? std::vector<unsigned>{16, 32, 64} : std::vector<unsigned>{16};
    for (unsigned tile : tiles)
      for (unsigned width : widths) {
        std::cout << "CASE " << (prefill ? "prefill" : "routed")
                  << " invariance scale=" << scale << " width=" << width
                  << " tile=" << tile << '\n';
        CheckRun(serial,
                 RunExperts(layer, input, ids, order, width, scale, prefill,
                            tile, gemm, false),
                 k, ff, used);
        std::reverse(order.begin(), order.end());
        CheckRun(serial,
                 RunExperts(layer, input, ids, order, width, scale, prefill,
                            tile, gemm, true),
                 k, ff, used);
        std::reverse(order.begin(), order.end());
      }
    // Every row on the same experts: tile counts equal the width, so each
    // live-row body (1..8) is compared on all tokens.
    if (!prefill) {
      std::vector<std::int32_t> same(ids.size());
      for (unsigned r = 0; r < rows; ++r)
        for (unsigned j = 0; j < used; ++j)
          same[r * used + j] = static_cast<std::int32_t>(j);
      const auto alone = CpuExperts(gate, up, down, input, same, used, prefill);
      CheckRun(alone,
               RunExperts(layer, input, same, order, 1, scale, prefill, 16,
                          gemm, false),
               k, ff, used);
      for (unsigned width = 2; width <= 9; ++width) {
        std::cout << "CASE routed shared-expert invariance scale=" << scale
                  << " width=" << width << '\n';
        CheckRun(alone,
                 RunExperts(layer, input, same, order, width, scale, prefill,
                            16, gemm, false),
                 k, ff, used);
      }
    }
    // Keep token zero's input and IDs fixed while changing its position and
    // the other tokens' route overlap, including single-expert row tiles.
    for (bool shared : {false, true}) {
      auto mixed = ids;
      for (unsigned r = 1; r < rows; ++r)
        for (unsigned j = 0; j < used; ++j)
          mixed[r * used + j] = shared ? j : 3 + (r * used + j) % (experts - 3);
      for (unsigned position : {0U, rows / 2, rows - 1}) {
        std::rotate(order.begin(), order.begin() + 1,
                    order.begin() + position + 1);
        CheckRun(serial,
                 RunExperts(layer, input, mixed, order, rows, scale, prefill,
                            32, gemm, true),
                 k, ff, used, true);
        for (unsigned r = 0; r < rows; ++r)
          order[r] = r;
      }
    }
  }
}

void SelectedHeadRate(int bits, bool half = false, unsigned k = 128) {
  constexpr unsigned n = 640;
  Buffers buffers;
  Bank bank(buffers, k, n, 1, 31, true, bits, half);
  std::vector<float> input(k);
  for (unsigned i = 0; i < k; ++i)
    input[i] = (int(i % 73) - 36) * 0.00003125F;
  // Duplicated IDs/segments, both prefix boundaries, and invalid upper IDs.
  const std::vector<std::int32_t> ids{0,  127, 128,   129, 257, 639,
                                      -1, 640, 99999, 257, 128};
  const auto rotated = bank.Rotate(0, input.data());
  const auto expected = bank.Restore(0, bank.Dot(0, rotated.data()));
  for (unsigned prefix : {0U, 128U, 256U, n}) {
    gpu::Exl3Scratch scratch;
    scratch.projection.fast_input = buffers.Make<std::uint16_t>(k);
    scratch.head_segments = buffers.Make<std::uint32_t>(ids.size() + 1);
    const unsigned values = (prefix / 128 + ids.size()) * 128;
    scratch.head_values = buffers.Make<float>(values + 16);
    constexpr float sentinel = 12345.0F;
    std::vector<float> initial(values + 16, sentinel);
    Check(hipMemcpy(scratch.head_values, initial.data(),
                    initial.size() * sizeof(float), hipMemcpyHostToDevice));
    auto* storage =
        buffers.Copy(std::vector<float>(prefix + ids.size() + 32, sentinel));
    auto* y = storage + 16;
    auto* dx = buffers.Copy(input);
    auto* di = buffers.Copy(ids);
    for (int repeat = 0; repeat < 2; ++repeat) {
      gpu::Exl3DraftHead(bank.weight, dx, y, prefix, di, ids.size(), scratch,
                         nullptr);
      const auto actual = Read(y, prefix + ids.size());
      Near(std::span(actual).first(prefix), std::span(expected).first(prefix),
           "selected-head prefix F32");
      std::vector<float> extras, reference;
      for (unsigned i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0 || ids[i] >= int(n)) {
          Require(actual[prefix + i] == -INFINITY, "invalid selected-head ID");
        } else {
          extras.push_back(actual[prefix + i]);
          reference.push_back(expected[ids[i]]);
        }
      }
      Near(extras, reference, "selected-head extras F32");
      for (float value : Read(storage, 16))
        Require(value == sentinel, "head prefix guard");
      for (float value : Read(y + prefix + ids.size(), 16))
        Require(value == sentinel, "head suffix guard");
      for (float value : Read(scratch.head_values + values, 16))
        Require(value == sentinel, "head scratch guard");
    }
  }
  // Prefix-only requests and completely empty requests must not launch a
  // zero-sized gather grid or touch absent ID/output storage.
  for (unsigned prefix : {0U, 128U, n}) {
    gpu::Exl3Scratch scratch;
    scratch.projection.fast_input = buffers.Make<std::uint16_t>(k);
    scratch.head_segments = buffers.Make<std::uint32_t>(1);
    scratch.head_values = buffers.Make<float>(n);
    auto* y = buffers.Make<float>(n);
    gpu::Exl3DraftHead(bank.weight, buffers.Copy(input), y, prefix, nullptr, 0,
                       scratch, nullptr);
    if (prefix != 0)
      Near(Read(y, prefix), std::span(expected).first(prefix),
           "prefix-only head F32");
    else
      Require(Read(y, n) == std::vector<float>(n), "empty head wrote output");
  }
  // Formats no kernel takes for this codebook (K2.5 is a mul1 format since
  // every EXL3 codebook and rate run on the fast kernels).
  for (ex::BitRate invalid :
       {ex::BitRate{2, true}, ex::BitRate{4, true}, ex::BitRate{9, false}}) {
    if (ex::Supports(bank.codebook, invalid))
      continue;
    auto descriptor = bank.descriptors[0];
    descriptor.rate = invalid;
    bool rejected = false;
    try {
      descriptor.BindFormat();
      (void)gufo::quant::exl3::ResolveExpertFormat(descriptor);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Require(rejected, "unsupported head format accepted");
  }
  std::cout << "selected head K=" << bits << (half ? ".5" : "") << " passed\n";
}

template<class F>
float DenseTime(F&& launch) {
  hipEvent_t start, end;
  Check(hipEventCreate(&start));
  Check(hipEventCreate(&end));
  for (int i = 0; i < 2; ++i)
    launch();
  std::vector<float> samples;
  for (int r = 0; r < 7; ++r) {
    Check(hipEventRecord(start));
    for (int i = 0; i < 5; ++i)
      launch();
    Check(hipEventRecord(end));
    Check(hipEventSynchronize(end));
    float ms = 0;
    Check(hipEventElapsedTime(&ms, start, end));
    samples.push_back(ms / 5);
  }
  Check(hipEventDestroy(start));
  Check(hipEventDestroy(end));
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

void DenseTraversalRates(const char* evidence) {
  constexpr unsigned k = 6144, n = 2560, rows = 2048;
  std::ofstream file(evidence, std::ios::binary);
  Require(bool(file), "open dense evidence");
  for (int bits = 1; bits <= 8; ++bits) {
    Buffers buffers;
    Bank bank(buffers, k, n, 1, 941, false, bits);
    std::vector<std::uint16_t> input(std::size_t(rows) * k);
    for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = ex::HalfFromDouble((int(i % 119) - 59) * 0.00003125);
    auto* dx = buffers.Copy(input);
    constexpr float sentinel = 23456.0F;
    auto* storage =
        buffers.Copy(std::vector<float>(std::size_t(rows) * n + 32, sentinel));
    auto* y = storage + 16;
    auto* direct = buffers.Make<float>(std::size_t(rows) * n);
    gufo::hip::LaunchExl3PrefillGemm(bank.descriptors[0], dx, direct, rows,
                                     false, nullptr);
    std::vector<float> expected(std::size_t(rows) * n);
    for (unsigned r = 0; r < rows; ++r) {
      if (r < 119) {
        auto row =
            bank.Restore(0, bank.Dot(0, input.data() + std::size_t(r) * k));
        std::copy(row.begin(), row.end(),
                  expected.begin() + std::size_t(r) * n);
      } else
        std::copy_n(expected.begin() + std::size_t(r % 119) * n, n,
                    expected.begin() + std::size_t(r) * n);
    }
    Near(Read(direct, std::size_t(rows) * n), expected, "dense direct CPU");
    const auto& l = bank.descriptors[0];
    gufo::hip::Exl3GemmProblem problem{l.trellis, l.svh, dx, y, rows, 0};
    auto* dp = buffers.Copy(std::vector{problem});
    const auto launch = [&] {
      gufo::hip::LaunchExl3PrefillGemmGrouped(
          dp, 1, rows, k, n, bank.rate, ex::Codebook::kMul1, false, nullptr);
    };
    for (int repeat = 0; repeat < 2; ++repeat) {
      launch();
      const auto actual = Read(y, std::size_t(rows) * n);
      Near(actual, expected, "dense grouped CPU");
      for (float v : Read(storage, 16))
        Require(v == sentinel, "dense prefix guard");
      for (float v : Read(y + std::size_t(rows) * n, 16))
        Require(v == sentinel, "dense suffix guard");
      if (repeat == 0)
        file.write(reinterpret_cast<const char*>(actual.data()),
                   actual.size() * sizeof(float));
    }
    std::cout << "DENSE K=" << bits
              << " cpu_checked=1 median_ms=" << DenseTime(launch) << '\n';
  }
}

void Buckets(unsigned rows, bool shared, unsigned tile_rows, int bits,
             unsigned used = 3) {
  constexpr unsigned width = 640;
  const unsigned experts = std::max(12U, used);
  const unsigned assignments = rows * used;
  const unsigned capacity =
      std::min(assignments, experts + assignments / tile_rows);
  Buffers buffers;
  Bank bank(buffers, width, 128, experts, 6, false, bits);
  std::vector<std::int32_t> ids(assignments);
  for (unsigned i = 0; i < assignments; ++i)
    ids[i] = shared ? i % used : (i * 5 + 3) % experts;
  auto* di = buffers.Copy(ids);
  auto* offsets = buffers.Make<std::uint32_t>(experts + 1);
  auto* slots = buffers.Make<std::int32_t>(assignments);
  auto* descriptors = buffers.Make<gpu::Exl3ExpertBucket>(capacity + 1);
  auto* count = buffers.Make<std::uint32_t>(1);
  const gpu::Exl3ExpertBucket canary{0xdeadbeefU, 0xdeadbeefU, 0xdeadbeefU};
  Check(hipMemcpy(descriptors + capacity, &canary, sizeof(canary),
                  hipMemcpyHostToDevice));
  const auto build = [&] {
    gpu::Exl3BuildExpertBuckets(di, assignments, experts, tile_rows, offsets,
                                slots, descriptors, count, capacity, nullptr);
  };
  build();
  const auto bounds = Read(offsets, experts + 1);
  const auto map = Read(slots, assignments);
  const auto buckets = Read(descriptors, capacity + 1);
  const unsigned active = Read(count, 1)[0];
  Require(bounds.front() == 0 && bounds.back() == assignments,
          "bucket prefix bounds");
  Require(buckets.back().expert == canary.expert &&
              buckets.back().count == canary.count &&
              buckets.back().first == canary.first,
          "descriptor capacity canary");
  unsigned next = 0;
  for (unsigned e = 0; e < experts; ++e) {
    unsigned cursor = bounds[e];
    for (unsigned slot = 0; slot < assignments; ++slot)
      if (ids[slot] == int(e)) {
        Require(map[cursor] == int(slot), "bucket assignment order");
        ++cursor;
      }
    Require(cursor == bounds[e + 1], "bucket expert count");
    // With 64-row tiles, a hot expert (more than 64 rows) is split evenly
    // into buckets of at most 128 rows.
    const unsigned rows = bounds[e + 1] - bounds[e];
    const bool hot = tile_rows == 64 && rows > 64;
    const unsigned tiles =
        hot ? (rows + 127) / 128 : (rows + tile_rows - 1) / tile_rows;
    for (unsigned t = 0, row = bounds[e]; t < tiles; ++t) {
      const unsigned want = hot ? (bounds[e + 1] - row) / (tiles - t)
                                : std::min(tile_rows, bounds[e + 1] - row);
      Require(next < active && buckets[next].expert == e &&
                  buckets[next].first == row && buckets[next].count == want,
              "bucket ragged tile");
      row += want;
      ++next;
    }
  }
  Require(next == active, "bucket descriptor count");
  for (unsigned i = active; i < capacity; ++i)
    Require(buckets[i].count == 0, "inactive bucket not cleared");
  std::vector<float> input(rows * width), down_input(assignments * width);
  for (unsigned i = 0; i < input.size(); ++i)
    input[i] = (int(i % 97) - 48) * 0.00003125F;
  for (unsigned i = 0; i < down_input.size(); ++i)
    down_input[i] = (int(i % 61) - 30) * 0.00000003125F;
  auto* dx = buffers.Copy(input);
  auto* dd = buffers.Copy(down_input);
  auto* rotated = buffers.Make<std::uint16_t>(assignments * width);
  for (bool down : {false, true}) {
    gpu::Exl3RotateExpertBuckets(bank.weight.device_exl3, down ? dd : dx,
                                 rotated, offsets, slots, experts, assignments,
                                 width, used, down, nullptr);
    const auto actual = Read(rotated, assignments * width);
    for (unsigned packed = 0; packed < assignments; ++packed) {
      const unsigned slot = map[packed];
      const auto expected =
          bank.Rotate(ids[slot], down ? down_input.data() + slot * width
                                      : input.data() + (slot / used) * width);
      gufo::test::CheckExl3Half(
          expected, std::span(actual).subspan(packed * width, width),
          "bucket gather/rotation vs CPU");
    }
  }
  if (used > 32) {
    Bank up(buffers, width, 128, experts, 7, false, bits);
    std::vector<std::int32_t> inverse(assignments);
    for (unsigned p = 0; p < assignments; ++p)
      inverse[map[p]] = p;
    auto* up_rows = buffers.Make<std::uint16_t>(assignments * width);
    gpu::Exl3RotateGateUpTokens(bank.weight.device_exl3, up.weight.device_exl3,
                                dx, rotated, up_rows, di, buffers.Copy(inverse),
                                rows, width, used, nullptr);
    const auto g = Read(rotated, assignments * width),
               u = Read(up_rows, assignments * width);
    for (unsigned p = 0; p < assignments; ++p) {
      const unsigned slot = map[p], expert = ids[slot];
      const auto* x = input.data() + (slot / used) * width;
      gufo::test::CheckExl3Half(bank.Rotate(expert, x),
                                std::span(g).subspan(p * width, width),
                                "wide gate slot");
      gufo::test::CheckExl3Half(up.Rotate(expert, x),
                                std::span(u).subspan(p * width, width),
                                "wide up slot");
    }
  }
  auto* scattered = buffers.Make<float>(assignments * width);
  gpu::Exl3ScatterExpertBuckets(dd, slots, scattered, assignments, width,
                                nullptr);
  const auto output = Read(scattered, assignments * width);
  for (unsigned packed = 0; packed < assignments; ++packed)
    Require(std::equal(down_input.begin() + packed * width,
                       down_input.begin() + (packed + 1) * width,
                       output.begin() + map[packed] * width),
            "bucket scatter slot identity");
  // Replay with fewer assignments: stale active descriptors must be cleared.
  gpu::Exl3BuildExpertBuckets(di, 0, experts, tile_rows, offsets, slots,
                              descriptors, count, capacity, nullptr);
  Require(Read(count, 1)[0] == 0, "zero-row bucket count");
  for (const auto& bucket : Read(descriptors, capacity))
    Require(bucket.count == 0, "zero-row stale descriptor");
}

// The chunked (counting sort) bucket build against the per-expert scan:
// offsets, descriptors, slots and inverse byte for byte, at the model's 512
// experts with skewed routing and at chunk boundaries (255/256/257 slots).
void ChunkedBuckets(unsigned assignments, unsigned experts, unsigned tile_rows,
                    bool invalid = false) {
  const unsigned capacity =
      std::min(assignments, experts + assignments / tile_rows);
  std::vector<std::int32_t> ids(assignments);
  std::uint32_t state = 0x9E3779B9U ^ assignments;
  for (auto& id : ids) {
    state = state * 1664525U + 1013904223U;
    // A quarter of the slots go to eight hot experts.
    id = static_cast<std::int32_t>(
        (state >> 8) % 4 == 0 ? (state >> 16) % 8 : (state >> 12) % experts);
    // Unrouted slots (-1, past the bank) are skipped by both routes.
    if (invalid && (state >> 20) % 7 == 0)
      id = (state >> 24) % 2 == 0 ? -1 : static_cast<std::int32_t>(experts);
  }
  Buffers buffers;
  auto* di = buffers.Copy(ids);
  const auto run = [&](bool chunked) {
    auto* offsets = buffers.Make<std::uint32_t>(experts + 1);
    auto* slots = buffers.Make<std::int32_t>(assignments);
    auto* inverse = buffers.Make<std::int32_t>(assignments);
    auto* descriptors = buffers.Make<gpu::Exl3ExpertBucket>(capacity);
    auto* count = buffers.Make<std::uint32_t>(1);
    const auto temp_bytes = gpu::Exl3BucketChunkBytes(assignments, experts);
    auto* temp = buffers.Make<std::uint8_t>(temp_bytes);
    gpu::Exl3BuildExpertBuckets(di, assignments, experts, tile_rows, offsets,
                                slots, descriptors, count, capacity, nullptr,
                                inverse, chunked ? temp : nullptr,
                                chunked ? temp_bytes : 0);
    struct Result {
      std::vector<std::uint32_t> offsets;
      std::vector<std::int32_t> slots, inverse;
      std::vector<gpu::Exl3ExpertBucket> buckets;
      std::uint32_t count;
    };
    return Result{Read(offsets, experts + 1), Read(slots, assignments),
                  Read(inverse, assignments), Read(descriptors, capacity),
                  Read(count, 1)[0]};
  };
  const auto reference = run(false);
  const auto chunked = run(true);
  Require(chunked.offsets == reference.offsets, "chunked bucket offsets");
  Require(chunked.slots == reference.slots, "chunked bucket slots");
  Require(chunked.inverse == reference.inverse, "chunked bucket inverse");
  Require(chunked.count == reference.count, "chunked bucket count");
  Require(std::memcmp(chunked.buckets.data(), reference.buckets.data(),
                      capacity * sizeof(gpu::Exl3ExpertBucket)) == 0,
          "chunked bucket descriptors");
}
}  // namespace

// Both adapters must pass the independent F32 stage/output bars, poisoned
// fallback fixtures and exact partition/reordering contract.
void QualifyFlashNextExl3PrefillAdapter(gpu::Exl3BucketGemm gemm, int bits) {
  Require(gemm != nullptr,
          "prefill adapter qualification needs the actual callback");
  PrefillDispatch(gemm, bits);
  PrefillUnsafeRows(gemm, bits);
  ExpertInvariance(true, gemm, bits);
}

using TileKey = std::vector<std::uint32_t>;

/// BuildTiles' grouping of `ids` as sorted keys {expert, count, slots...}:
/// per expert, consecutive runs of tile_rows assignments in assignment
/// order. `split` reports an expert spread over several tiles.
std::vector<TileKey> ExpectedTiles(std::span<const std::int32_t> ids,
                                   unsigned experts, unsigned tile_rows,
                                   bool* split = nullptr) {
  std::vector<TileKey> expected;
  for (unsigned e = 0; e < experts; ++e) {
    TileKey tile{e, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (unsigned i = 0; i < ids.size(); ++i) {
      if (ids[i] != static_cast<int>(e))
        continue;
      tile[2 + tile[1]++] = i;
      if (tile[1] == tile_rows) {
        expected.push_back(tile);
        tile = TileKey{e, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (split != nullptr)
          *split = true;
      }
    }
    if (tile[1] != 0)
      expected.push_back(tile);
  }
  std::sort(expected.begin(), expected.end());
  return expected;
}

/// The device tiles as sorted ExpectedTiles keys. RouterTopKTiles zeroes
/// slots past a tile's count; BuildTiles leaves them stale, so `live_only`
/// compares only the live slots.
std::vector<TileKey> ActualTiles(const gpu::Exl3RouteTile* tiles,
                                 const std::uint32_t* count,
                                 bool live_only = false) {
  std::vector<TileKey> actual;
  for (const auto& t : Read(tiles, Read(count, 1)[0])) {
    TileKey k{t.expert, t.count};
    k.insert(k.end(), std::begin(t.slots), std::end(t.slots));
    for (unsigned r = t.count; live_only && r < 8; ++r)
      k[2 + r] = 0;
    actual.push_back(k);
  }
  std::sort(actual.begin(), actual.end());
  return actual;
}

/// RouterTopKTiles at the production expert count with skewed routing: its
/// IDs equal RouterTopK's and its tiles equal BuildTiles' grouping (per
/// expert, consecutive runs of tile_rows assignments in assignment order)
/// as a set, including experts split over several tiles and every register
/// chunk of the 256-assignment bound.
void RouterTilesSet(unsigned rows, unsigned used) {
  constexpr unsigned experts = 512;
  const unsigned assignments = rows * used;
  const unsigned tile_rows = gpu::Exl3RouteTileRows(rows);
  Buffers buffers;
  std::vector<float> logits(rows * (experts + 1));
  std::mt19937 rng(rows * 131 + used);
  for (unsigned t = 0; t < rows; ++t)
    for (unsigned e = 0; e <= experts; ++e) {
      float v = (int(rng() % 4000) - 2000) * 0.001F;
      // A few hot experts take most tokens; the rest stay random.
      if (e < used + 2 && rng() % 4 != 0)
        v += 8.0F;
      logits[t * (experts + 1) + e] = v;
    }
  auto* dl = buffers.Copy(logits);
  auto* ref_ids = buffers.Make<std::int32_t>(assignments);
  auto* ref_w = buffers.Make<float>(assignments);
  gpu::RouterTopK(dl, experts + 1, ref_ids, ref_w, rows, experts, used,
                  nullptr);
  auto* ids = buffers.Make<std::int32_t>(assignments);
  auto* weights = buffers.Make<float>(assignments);
  auto* tiles = buffers.Make<gpu::Exl3RouteTile>(assignments);
  auto* count = buffers.Make<std::uint32_t>(1);
  auto* arrivals = buffers.Make<std::uint32_t>(1);
  gpu::RouterTopKTiles(dl, experts + 1, ids, weights, rows, experts, used,
                       tiles, count, arrivals, tile_rows, nullptr);
  const auto host_ids = Read(ref_ids, assignments);
  Require(host_ids == Read(ids, assignments), "router tiles changed IDs");
  const auto w0 = Read(ref_w, assignments), w1 = Read(weights, assignments);
  RouterWeights(logits, host_ids, experts, used, w0, w1);
  Require(Read(arrivals, 1)[0] == 0, "router tile arrivals not reset");
  bool split = false;
  const auto expected = ExpectedTiles(host_ids, experts, tile_rows, &split);
  const auto actual = ActualTiles(tiles, count);
  Require(actual.size() == expected.size(),
          "router tile count differs from BuildTiles");
  Require(actual == expected, "router tiles differ from BuildTiles grouping");
  Require(split || assignments < tile_rows * 2,
          "router tile fixture never split an expert");
}

// Check gate/up and both downward accumulators against host products at the
// model shape, for every tile cap and expert-sharing pattern.
/// A non-empty `routed` replaces the synthetic IDs (rows * used entries).
void RoutedReference(unsigned rows, bool shared, int bits, bool half,
                     std::span<const std::int32_t> routed = {}) {
  constexpr unsigned k = 2560, ff = 640, used = 10, experts = 24;
  const unsigned assignments = rows * used;
  Buffers buffers;
  Bank gate(buffers, k, ff, experts, 11, true, bits, half),
      up(buffers, k, ff, experts, 12, true, bits, half),
      down(buffers, ff, k, experts, 13, true, bits, half);
  gpu::DeviceLayer layer;
  layer.ffn_gate_exps = gate.weight;
  layer.ffn_up_exps = up.weight;
  layer.ffn_down_exps = down.weight;
  std::vector<float> input(rows * k);
  std::mt19937 rng(17 + rows);
  for (auto& v : input)
    v = (int(rng() % 2000) - 1000) * 0.0005F;
  if (rows > 1)
    std::fill_n(input.end() - k, k, 0.0F);
  std::vector<std::int32_t> ids(assignments);
  for (unsigned i = 0; i < assignments; ++i)
    ids[i] = shared ? i % used : (i * 7 + i / used) % experts;
  if (!routed.empty()) {
    Require(routed.size() == assignments, "routed reference ID count");
    ids.assign(routed.begin(), routed.end());
  }
  auto* dx = buffers.Copy(input);
  auto* di = buffers.Copy(ids);
  auto* g = buffers.Make<float>(assignments * ff);
  auto* u = buffers.Make<float>(assignments * ff);
  auto* y = buffers.Make<float>(assignments * k);
  gpu::Exl3Scratch s;
  s.tiles = buffers.Make<gpu::Exl3RouteTile>(assignments);
  s.tile_count = buffers.Make<std::uint32_t>(1);
  s.down_exponents = buffers.Make<std::int32_t>(assignments);
  s.routed_input = buffers.Make<std::uint16_t>(assignments * 2 * k);
  gpu::Exl3RoutedTrace trace;
  trace.gate_inner = buffers.Make<float>(assignments * ff);
  trace.up_inner = buffers.Make<float>(assignments * ff);
  trace.down_input = buffers.Make<std::uint16_t>(assignments * ff);
  trace.down_inner = buffers.Make<float>(assignments * k);
  trace.down_widened_inner = buffers.Make<float>(assignments * k);
  gpu::Exl3RoutedMlp(layer, dx, di, g, u, y, rows, used, s, nullptr, &trace);
  Check(hipDeviceSynchronize());
  const unsigned tile_rows = gpu::Exl3RouteTileRows(rows);
  // The production widened down (no exponents) on the same input.
  auto* widened_in = buffers.Make<std::uint16_t>(assignments * ff);
  Check(hipMemcpy(widened_in, trace.down_input,
                  std::size_t{assignments} * ff * sizeof(std::uint16_t),
                  hipMemcpyDeviceToDevice));
  auto* w_out = buffers.Make<float>(assignments * k);
  gpu::Exl3Scratch plain = s;
  plain.down_exponents = nullptr;
  // The tile-row cap, not the row count (equal up to eight rows).
  gpu::Exl3RoutedDown(down.weight, widened_in, w_out, assignments, tile_rows,
                      plain, nullptr);
  Check(hipDeviceSynchronize());
  const auto gs = Read(trace.gate_inner, assignments * ff),
             us = Read(trace.up_inner, assignments * ff);
  const auto frozen = Read(trace.down_input, assignments * ff);
  const auto scaled = Read(trace.down_inner, assignments * k),
             widened = Read(trace.down_widened_inner, assignments * k);
  const auto plain_down = Read(w_out, assignments * k);
  for (unsigned slot = 0; slot < assignments; ++slot) {
    const auto expert = ids[slot];
    const float* row = input.data() + (slot / used) * k;
    Near(std::span(gs).subspan(slot * ff, ff),
         gate.Dot(expert, gate.Rotate(expert, row).data()),
         "routed gate vs CPU");
    Near(std::span(us).subspan(slot * ff, ff),
         up.Dot(expert, up.Rotate(expert, row).data()), "routed up vs CPU");
    const auto ref = down.Dot(expert, frozen.data() + slot * ff);
    for (const auto* output : {&scaled, &widened, &plain_down})
      Near(std::span(*output).subspan(slot * k, k), ref, "routed down vs CPU");
  }
}

/// Routed rows of `logits` through the fused router tiles against the
/// unfused route, on the model's shapes (hidden 2560, expert width 640, ten
/// of 24 experts): RouterTopKTiles, launched twice on one zero-initialized
/// arrival counter, must keep RouterTopK's IDs and weights, build
/// BuildTiles' grouping, return the counter to zero and, through
/// tiles_ready, give Exl3RoutedMlp's BuildTiles rows bit for bit.
/// Returns the router IDs.
std::vector<std::int32_t> FusedRouterRows(const std::vector<float>& logits,
                                          unsigned rows, const char* what) {
  constexpr unsigned k = 2560, ff = 640, used = 10, experts = 24;
  const unsigned assignments = rows * used;
  const unsigned tile_rows = gpu::Exl3RouteTileRows(rows);
  const std::string name =
      std::string(what) + " rows=" + std::to_string(rows) + ": ";
  const auto require = [&](bool value, const char* message) {
    Require(value, (name + message).c_str());
  };
  Buffers buffers;
  Bank gate(buffers, k, ff, experts, 21, false, 4, false),
      up(buffers, k, ff, experts, 22, false, 4, false),
      down(buffers, ff, k, experts, 23, false, 4, false);
  gpu::DeviceLayer layer;
  layer.ffn_gate_exps = gate.weight;
  layer.ffn_up_exps = up.weight;
  layer.ffn_down_exps = down.weight;
  std::vector<float> input(rows * k);
  std::mt19937 rng(41 + rows);
  for (auto& v : input)
    v = (int(rng() % 2000) - 1000) * 0.0005F;
  auto* dx = buffers.Copy(input);
  auto* dl = buffers.Copy(logits);
  auto* ref_ids = buffers.Make<std::int32_t>(assignments);
  auto* ref_w = buffers.Make<float>(assignments);
  gpu::RouterTopK(dl, experts + 1, ref_ids, ref_w, rows, experts, used,
                  nullptr);
  gpu::Exl3Scratch s;
  s.tiles = buffers.Make<gpu::Exl3RouteTile>(assignments);
  s.tile_count = buffers.Make<std::uint32_t>(1);
  s.down_exponents = buffers.Make<std::int32_t>(assignments);
  s.routed_input =
      buffers.Make<std::uint16_t>(assignments * std::max(2 * k, ff));
  auto* g = buffers.Make<float>(assignments * ff);
  auto* u = buffers.Make<float>(assignments * ff);
  auto* built = buffers.Make<float>(assignments * k);
  gpu::Exl3RoutedMlp(layer, dx, ref_ids, g, u, built, rows, used, s, nullptr);
  const auto host_ids = Read(ref_ids, assignments);
  for (const auto id : host_ids)
    require(id >= 0 && id < static_cast<int>(experts),
            "router ID outside the experts");
  require(ActualTiles(s.tiles, s.tile_count, true) ==
              ExpectedTiles(host_ids, experts, tile_rows),
          "BuildTiles grouping");
  auto* arrivals = buffers.Make<std::uint32_t>(1);
  auto* ids = buffers.Make<std::int32_t>(assignments);
  auto* weights = buffers.Make<float>(assignments);
  auto* fused = buffers.Make<float>(assignments * k);
  const auto cpu = CpuExperts(gate, up, down, input, host_ids, used, false);
  const auto a = Read(built, assignments * k);
  for (unsigned launch = 0; launch < 2; ++launch) {
    // Stale tiles from BuildTiles (or the last launch) must be replaced,
    // not merged.
    gpu::RouterTopKTiles(dl, experts + 1, ids, weights, rows, experts, used,
                         s.tiles, s.tile_count, arrivals, tile_rows, nullptr);
    require(Read(arrivals, 1)[0] == 0, "arrivals did not return to zero");
    require(Read(ids, assignments) == host_ids, "fused router changed IDs");
    const auto w0 = Read(ref_w, assignments), w1 = Read(weights, assignments);
    RouterWeights(logits, host_ids, experts, used, w0, w1);
    require(ActualTiles(s.tiles, s.tile_count) ==
                ExpectedTiles(host_ids, experts, tile_rows),
            "fused router tiles differ from BuildTiles grouping");
    Check(hipMemset(fused, 0xFF, std::size_t{assignments} * k * sizeof(float)));
    gpu::Exl3RoutedMlp(layer, dx, ids, g, u, fused, rows, used, s, nullptr,
                       nullptr, true);
    Check(hipDeviceSynchronize());
    const auto b = Read(fused, assignments * k);
    Near(a, cpu.output, "routed CPU", 2e-3);
    Near(b, cpu.output, "fused routed CPU", 2e-3);
  }
  return host_ids;
}

/// Concentrated routing of a wide copy verification's 9..25-row segments:
/// identical router rows (every row picks the same ten experts, so each
/// fills consecutive eight-row tiles) and rows on a few overlapping hot
/// experts. Fused router tiles match BuildTiles, and the routed GEMV on
/// those IDs is checked against decoded CPU products.
void ConcentratedRouting(unsigned rows, bool identical) {
  std::cout << "CASE concentrated routing rows=" << rows
            << (identical ? " identical\n" : " hot\n");
  constexpr unsigned experts = 24, used = 10;
  std::vector<float> logits(rows * (experts + 1));
  std::mt19937 rng(rows * 7 + (identical ? 1 : 2));
  for (unsigned t = 0; t < rows; ++t)
    for (unsigned e = 0; e <= experts; ++e) {
      if (identical && t != 0) {
        logits[t * (experts + 1) + e] = logits[e];
        continue;
      }
      float v = (int(rng() % 2000) - 1000) * 0.001F;
      // Overlapping rows share a hot set of 13 experts, each row ranking
      // them differently.
      if (!identical && e < used + 3)
        v += 4.0F + static_cast<float>((e * 5 + t * 3) % 7) * 0.5F;
      logits[t * (experts + 1) + e] = v;
    }
  const auto ids = FusedRouterRows(
      logits, rows, identical ? "identical routing" : "hot routing");
  if (identical) {
    const auto tiles =
        ExpectedTiles(ids, experts, gpu::Exl3RouteTileRows(rows));
    Require(tiles.size() == used * ((rows + 7) / 8),
            "identical routing fixture is not concentrated");
  }
  RoutedReference(rows, false, 4, false, ids);
}

/// Router rows without a finite softmax (all NaN, a +Inf or a NaN logit,
/// all -Inf) take the lowest experts at weight 0 instead of ID -1; finite
/// rows keep their IDs and weights, and the fused tiles and routed rows
/// still match the unfused route.
void RouterNonFinite() {
  constexpr unsigned experts = 24, used = 10, rows = 6;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  std::vector<float> logits(rows * (experts + 1));
  std::mt19937 rng(5);
  for (auto& v : logits)
    v = (int(rng() % 2000) - 1000) * 0.003F;
  const auto row = [&](unsigned t) {
    return logits.begin() + t * (experts + 1);
  };
  std::fill_n(row(1), experts + 1, nan);
  row(2)[7] = inf;
  row(3)[11] = nan;
  std::fill_n(row(5), experts + 1, -inf);
  // Finite rows 0 and 4 alone.
  std::vector<float> finite(row(0), row(1));
  finite.insert(finite.end(), row(4), row(5));
  Buffers buffers;
  auto* dl = buffers.Copy(logits);
  auto* df = buffers.Copy(finite);
  auto* ids = buffers.Make<std::int32_t>(rows * used);
  auto* weights = buffers.Make<float>(rows * used);
  auto* fids = buffers.Make<std::int32_t>(2 * used);
  auto* fweights = buffers.Make<float>(2 * used);
  gpu::RouterTopK(dl, experts + 1, ids, weights, rows, experts, used, nullptr);
  gpu::RouterTopK(df, experts + 1, fids, fweights, 2, experts, used, nullptr);
  const auto i = Read(ids, rows * used), fi = Read(fids, 2 * used);
  const auto w = Read(weights, rows * used), fw = Read(fweights, 2 * used);
  for (unsigned t = 0; t < rows; ++t) {
    const bool bad = t == 1 || t == 2 || t == 3 || t == 5;
    const auto f = t == 0 ? 0U : 1U;
    for (unsigned slot = 0; slot < used; ++slot) {
      const auto id = i[t * used + slot];
      const auto weight = w[t * used + slot];
      Require(id >= 0 && id < static_cast<int>(experts),
              "non-finite router row emitted an invalid expert ID");
      if (bad) {
        Require(id == static_cast<int>(slot) && weight == 0.0F &&
                    !std::signbit(weight),
                "non-finite router row must take the lowest experts at 0");
      } else {
        Require(id == fi[f * used + slot] &&
                    std::bit_cast<std::uint32_t>(weight) ==
                        std::bit_cast<std::uint32_t>(fw[f * used + slot]),
                "finite router row changed beside non-finite rows");
      }
    }
  }
  const auto fused = FusedRouterRows(logits, rows, "non-finite routing");
  Require(fused == i, "fused non-finite routing differs from RouterTopK");
}

/// Waits at most one second for `stream`. A stalled launch ends the process
/// at once: a hung kernel would block every later HIP call, teardown too.
void Watchdog(hipStream_t stream, const std::string& what) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(1);
  for (;;) {
    const auto status = hipStreamQuery(stream);
    if (status == hipSuccess)
      return;
    if (status != hipErrorNotReady)
      Check(status);
    if (std::chrono::steady_clock::now() > deadline) {
      std::cerr << "watchdog: " << what << " did not finish within 1 s\n";
      std::_Exit(3);
    }
    std::this_thread::yield();
  }
}

/// A routed decode layer on the model's shapes (hidden 2560, expert width
/// 640, ten of `experts` experts per row) with router-built IDs on `hot`
/// overlapping experts, as copy verification produces them.
struct RoutedPass {
  static constexpr unsigned k = 2560, ff = 640, used = 10;
  unsigned rows, experts, assignments;
  Buffers buffers;
  Bank gate, up, down;
  gpu::DeviceLayer layer;
  float* x;
  std::int32_t* ids;
  float *g, *u, *out;
  gpu::Exl3Scratch s;
  RoutedPass(unsigned rows, unsigned experts, unsigned hot, unsigned seed)
      : rows(rows),
        experts(experts),
        assignments(rows * used),
        gate(buffers, k, ff, experts, seed, false, 4, false),
        up(buffers, k, ff, experts, seed + 1, false, 4, false),
        down(buffers, ff, k, experts, seed + 2, false, 4, false) {
    layer.ffn_gate_exps = gate.weight;
    layer.ffn_up_exps = up.weight;
    layer.ffn_down_exps = down.weight;
    std::mt19937 rng(seed);
    std::vector<float> input(rows * k);
    for (auto& v : input)
      v = (int(rng() % 2000) - 1000) * 0.0005F;
    std::vector<float> logits(rows * (experts + 1));
    for (unsigned t = 0; t < rows; ++t)
      for (unsigned e = 0; e <= experts; ++e) {
        float v = (int(rng() % 2000) - 1000) * 0.001F;
        if (e < hot)
          v += 4.0F + static_cast<float>((e * 5 + t * 3) % 7) * 0.5F;
        logits[t * (experts + 1) + e] = v;
      }
    x = buffers.Copy(input);
    ids = buffers.Make<std::int32_t>(assignments);
    gpu::RouterTopK(buffers.Copy(logits), experts + 1, ids,
                    buffers.Make<float>(assignments), rows, experts, used,
                    nullptr);
    g = buffers.Make<float>(assignments * ff);
    u = buffers.Make<float>(assignments * ff);
    out = buffers.Make<float>(assignments * k);
    s.tiles = buffers.Make<gpu::Exl3RouteTile>(assignments);
    s.tile_count = buffers.Make<std::uint32_t>(1);
    s.down_exponents = buffers.Make<std::int32_t>(assignments);
    s.routed_input =
        buffers.Make<std::uint16_t>(assignments * std::max(2 * k, ff));
  }
  ExpertRun Cpu() const {
    return CpuExperts(gate, up, down, Read(x, std::size_t(rows) * k),
                      Read(ids, assignments), used, false);
  }
  /// Exl3RoutedMlp's routed rows with `grid_rows` blocks in y (0: default).
  std::vector<float> Run(std::uint32_t grid_rows, bool scaled, bool raw_down,
                         bool tiles_ready = false, hipStream_t stream = nullptr,
                         const std::string& what = "routed pass") {
    auto scratch = s;
    scratch.routed_grid_rows = grid_rows;
    if (!scaled)
      scratch.down_exponents = nullptr;
    Check(hipMemsetAsync(out, 0xFF, std::size_t{assignments} * k * 4, stream));
    gpu::Exl3RoutedMlp(layer, x, ids, g, u, out, rows, used, scratch, stream,
                       nullptr, tiles_ready, raw_down);
    Watchdog(stream, what);
    Check(hipStreamSynchronize(stream));
    return Read(out, assignments * k);
  }
};

/// The persistent routed grid against one block per live route tile (the
/// old launch's blocks past the tile count exited at once; its full height
/// is the wide grid under suspicion, so it is not relaunched): one block,
/// odd strides and the default cap give the same bytes, for the scaled and
/// widened down routes, restored and raw.
void RoutedGridIdentity(unsigned rows) {
  RoutedPass pass(rows, 24, 20, 61 + rows);
  const auto prefix = "routed grid rows=" + std::to_string(rows);
  (void)pass.Run(0, true, false, false, nullptr, prefix + " tiles");
  const auto live = Read(pass.s.tile_count, 1)[0];
  const auto cpu = pass.Cpu();
  for (const bool scaled : {true, false})
    for (const bool raw : {false, true}) {
      const auto route = std::string(scaled ? " scaled" : " widened") +
                         (raw ? " raw" : " restored");
      const auto old_grid = pass.Run(live, scaled, raw, false, nullptr,
                                     prefix + route + " per-tile grid");
      const auto& expected = raw ? cpu.inner : cpu.output;
      Near(old_grid, expected, "per-tile CPU", 2e-3);
      for (const std::uint32_t grid : {0U, 1U, 7U, 33U}) {
        const auto name = prefix + route + " grid=" + std::to_string(grid);
        Near(pass.Run(grid, scaled, raw, false, nullptr, name), expected,
             name.c_str(), 2e-3);
      }
    }
}

/// Test A: a 64-row copy verification layer's route tiles (~100-200 tiles,
/// as in production), replayed through tiles_ready many times, alternately
/// on 80 strided rows and on the default grid; every launch finishes within
/// the watchdog and repeats the bytes of one block per tile.
void RoutedWideReplay() {
  // 64 hot experts: about ten assignments, two tiles, each.
  RoutedPass pass(64, 80, 64, 71);
  constexpr std::uint32_t kStrided = 80;
  (void)pass.Run(0, true, false);
  const auto n = Read(pass.s.tile_count, 1)[0];
  const auto tiles = Read(pass.s.tiles, n);
  std::cout << "CASE routed wide replay tiles=" << n << '\n';
  Require(n > kStrided && n <= pass.assignments,
          "wide replay fixture must exceed the strided grid");
  const auto cpu = pass.Cpu();
  const auto reference = pass.Run(n, true, false, true);
  Near(reference, cpu.output, "per-tile replay CPU", 2e-3);
  hipStream_t stream;
  Check(hipStreamCreate(&stream));
  for (unsigned launch = 0; launch < 200; ++launch) {
    Check(hipMemcpyAsync(pass.s.tiles, tiles.data(),
                         tiles.size() * sizeof(tiles[0]), hipMemcpyHostToDevice,
                         stream));
    Check(hipMemcpyAsync(pass.s.tile_count, &n, sizeof(n),
                         hipMemcpyHostToDevice, stream));
    const auto name = "routed wide replay launch " + std::to_string(launch);
    Near(pass.Run(launch % 2 == 0 ? kStrided : 0, true, false, true, stream,
                  name.c_str()),
         cpu.output, name.c_str(), 2e-3);
  }
  Check(hipStreamDestroy(stream));
}

/// Test B: adversarial route tiles for the routed down GEMV (production
/// expert width 640 -> 2560): an empty tile, a count of 9 (past any tile
/// row cap; read as 8), every assignment on one expert, a NaN input row,
/// and tile counts of 0 and of 640 one-row tiles. Every launch finishes in
/// the watchdog and the persistent grid repeats the bytes of one block per
/// tile up to 160 tiles (the old launch's live blocks), strided beyond.
void RoutedAdversarialTiles() {
  std::cout << "CASE routed adversarial tiles\n";
  constexpr unsigned k = 640, n = 2560, experts = 8, assignments = 640;
  Buffers buffers;
  Bank down(buffers, k, n, experts, 81, false, 4, false);
  std::vector<std::uint16_t> input(assignments * k);
  std::mt19937 rng(82);
  for (auto& v : input)
    v = ex::HalfFromDouble((int(rng() % 2000) - 1000) * 0.0005);
  std::fill_n(input.begin() + 5 * k, k, std::uint16_t{0x7e00});  // NaN row
  hipStream_t stream;
  Check(hipStreamCreate(&stream));
  const auto run = [&](const std::vector<gpu::Exl3RouteTile>& tiles,
                       std::uint32_t count, std::uint32_t grid, bool scaled,
                       const std::string& what) {
    gpu::Exl3Scratch s;
    s.tiles = buffers.Copy(tiles);
    s.tile_count = buffers.Copy(std::vector<std::uint32_t>{count});
    s.down_exponents =
        scaled ? buffers.Make<std::int32_t>(assignments) : nullptr;
    s.routed_grid_rows = grid;
    auto* in = buffers.Copy(input);  // the scaled route rescales in place
    auto* out = buffers.Make<float>(std::size_t{assignments} * n);
    Check(hipMemsetAsync(out, 0xFF, std::size_t{assignments} * n * 4, stream));
    gpu::Exl3RoutedDown(down.weight, in, out, assignments, 8, s, stream);
    Watchdog(stream, what);
    Check(hipStreamSynchronize(stream));
    return Read(out, std::size_t{assignments} * n);
  };
  const auto tile = [](unsigned expert, unsigned count, unsigned first) {
    gpu::Exl3RouteTile t{};
    t.expert = expert;
    t.count = count;
    for (unsigned r = 0; r < 8; ++r)
      t.slots[r] = first + r;
    return t;
  };
  std::vector<std::pair<std::string, std::vector<gpu::Exl3RouteTile>>> sets;
  // Empty and over-full tiles beside ordinary ones (and the NaN row 5).
  sets.push_back({"mixed",
                  {tile(0, 0, 0), tile(1, 9, 0), tile(2, 3, 8), tile(3, 8, 16),
                   tile(4, 1, 40)}});
  // Every assignment on one expert, eight per tile.
  std::vector<gpu::Exl3RouteTile> one;
  for (unsigned first = 0; first < assignments; first += 8)
    one.push_back(tile(6, 8, first));
  sets.push_back({"one expert", one});
  // 640 one-row tiles, the old grid's full height.
  std::vector<gpu::Exl3RouteTile> single;
  for (unsigned i = 0; i < assignments; ++i)
    single.push_back(tile(i % experts, 1, i));
  sets.push_back({"640 one-row tiles", single});
  for (auto& [name, tiles] : sets) {
    const auto check = [&](const std::vector<float>& y,
                           const std::vector<float>& cpu,
                           const std::vector<int>& owners) {
      for (unsigned r = 0; r < assignments; ++r) {
        auto row = std::span(y).subspan(r * n, n);
        if (owners[r] < 0) {
          for (float v : row)
            Require(std::bit_cast<unsigned>(v) == 0xffffffffU,
                    "unassigned row changed");
        } else if (r == 5) {
          for (float v : row)
            Require(std::isnan(v), "NaN row did not propagate");
        } else
          Near(row, std::span(cpu).subspan(r * n, n), "route tile CPU");
      }
    };
    std::vector<int> owners(assignments, -1);
    std::vector<float> cpu(std::size_t(assignments) * n);
    for (const auto& t : tiles)
      for (unsigned j = 0; j < std::min(8U, t.count); ++j)
        owners[t.slots[j]] = t.expert;
    for (unsigned e = 0; e < experts; ++e)
      for (unsigned r = 0; r < assignments; ++r) {
        if (owners[r] != int(e) || r == 5)
          continue;
        const auto dots = down.Dot(e, input.data() + std::size_t(r) * k);
        std::copy(dots.begin(), dots.end(), cpu.begin() + std::size_t(r) * n);
      }
    for (const bool scaled : {false, true}) {
      const unsigned count = tiles.size();
      for (unsigned grid : {std::min(count, 160U), 0U, 1U, 7U})
        check(run(tiles, count, grid, scaled, name + " grid"), cpu, owners);
      const auto none = run(tiles, 0, 0, scaled, name + " count 0");
      for (float v : none)
        Require(std::bit_cast<unsigned>(v) == 0xffffffffU,
                "zero tile count wrote output");
      if (name == "mixed") {
        auto fixed = tiles;
        fixed[1].count = 8;
        fixed.erase(fixed.begin());
        check(run(fixed, fixed.size(), 0, scaled, "corrected tiles"), cpu,
              owners);
      }
    }
  }
  Check(hipStreamDestroy(stream));
}

// The scaled down projection on DownFixtures' edge rows (signed zeros,
// subnormals, overflow headroom: exponents 0, 10 and -1, i.e. packed,
// scaled and widened-fallback rows) at the model's shape, against the
// decoded CPU dot, for every tile-row cap and live count.
void RoutedDownReference(int bits, bool half) {
  constexpr unsigned rows = 8, k = 640, n = 2560;
  Buffers buffers;
  Bank down(buffers, k, n, 1, 5, true, bits, half);
  std::vector<std::uint16_t> input(rows * k);
  for (unsigned j = 0; j < k; ++j) {
    input[j] = j & 1 ? 0x8000 : 0;
    input[k + j] = (j & 1 ? 0x8000 : 0) | 1;
    input[2 * k + j] = (j & 1 ? 0x8000 : 0) | (1 + j % 1023);
    input[3 * k + j] = (j & 1 ? 0x8000 : 0) | 0x0400;
    input[4 * k + j] = j == 0 ? 1 : 0x7bff;
    input[5 * k + j] = j == 0 ? 1 : 0x53ff;
    input[6 * k + j] = j == 0 ? 1 : 0x5400;
    input[7 * k + j] = j % 3 == 0 ? 0x8000 : 0x3c00;
  }
  std::vector<std::vector<float>> expected(rows);
  for (unsigned row = 0; row < rows; ++row)
    expected[row] = down.Dot(0, input.data() + row * k);
  for (unsigned cap : {1U, 2U, 3U, 4U, 8U}) {
    for (unsigned live = 1; live <= cap; ++live) {
      std::vector<gpu::Exl3RouteTile> tiles;
      for (unsigned first = 0; first < rows; first += live) {
        gpu::Exl3RouteTile part{};
        std::fill(std::begin(part.slots), std::end(part.slots), -1);
        part.count = std::min(live, rows - first);
        for (unsigned r = 0; r < part.count; ++r)
          part.slots[r] = first + r;
        tiles.push_back(part);
      }
      gpu::Exl3Scratch s;
      s.tiles = buffers.Copy(tiles);
      s.tile_count = buffers.Copy(
          std::vector<std::uint32_t>{static_cast<std::uint32_t>(tiles.size())});
      s.down_exponents = buffers.Make<std::int32_t>(rows);
      auto* scaled = buffers.Copy(input);
      auto* out = buffers.Make<float>(rows * n);
      gpu::Exl3RoutedDown(down.weight, scaled, out, rows, cap, s, nullptr);
      Check(hipGetLastError());
      const auto exponents = Read(s.down_exponents, rows);
      Require(
          exponents == std::vector<std::int32_t>({0, 10, 10, 0, -1, 10, -1, 0}),
          "down reference exponent classification");
      const auto a = Read(out, rows * n);
      for (unsigned row = 0; row < rows; ++row)
        Near(std::span(a).subspan(row * n, n), expected[row],
             "scaled down edge row vs CPU");
    }
  }
}

// Per-session LoRA on the EXL3 routed experts (Executor::Exl3AdaptedExperts):
// Exl3RoutedMlp's hooks add gate/up/down deltas to the raw dots with B
// folded into the output basis (adapt::FoldExl3OutputBasis), and the
// restored rows must match an F32 reference of the merged MLP,
// y = W_d(silu(W_g x + dg) (W_u x + du)) + dd, per assignment; without
// hooks the route's bytes are unchanged (the hooks force only the unfused
// restore, whose down input bytes equal the fused one's).
void RoutedLora(unsigned rows, int bits) {
  namespace ka = gufo::kernels::rocm::adapt;
  constexpr unsigned k = 256, ff = 256, used = 4, experts = 6, rank = 4;
  const unsigned assignments = rows * used;
  Buffers buffers;
  Bank gate(buffers, k, ff, experts, 31, true, bits),
      up(buffers, k, ff, experts, 32, true, bits),
      down(buffers, ff, k, experts, 33, true, bits);
  gpu::DeviceLayer layer;
  layer.ffn_gate_exps = gate.weight;
  layer.ffn_up_exps = up.weight;
  layer.ffn_down_exps = down.weight;
  std::mt19937 rng(41 + rows);
  std::vector<float> input(rows * k);
  for (auto& v : input)
    v = (int(rng() % 2000) - 1000) * 0.001F;
  std::vector<std::int32_t> ids(assignments);
  for (unsigned t = 0; t < rows; ++t)
    for (unsigned j = 0; j < used; ++j)
      ids[t * used + j] = static_cast<std::int32_t>((t + 2 * j) % experts);
  // F16-representable pairs (the device stores them as F16).
  const auto half_values = [&](std::size_t n, double scale) {
    std::vector<float> v(n);
    for (auto& x : v)
      x = static_cast<float>(ex::HalfToDouble(
          ex::HalfFromDouble(scale * (int(rng() % 2001) - 1000) / 1000.0)));
    return v;
  };
  struct Pair {
    unsigned in, out;
    std::vector<float> a, b, folded;
  };
  Pair pg{k,
          ff,
          half_values(std::size_t{experts} * rank * k, 0.05),
          half_values(std::size_t{experts} * ff * rank, 0.05),
          {}};
  Pair pu{k,
          ff,
          half_values(std::size_t{experts} * rank * k, 0.05),
          half_values(std::size_t{experts} * ff * rank, 0.05),
          {}};
  Pair pd{ff,
          k,
          half_values(std::size_t{experts} * rank * ff, 0.05),
          half_values(std::size_t{experts} * k * rank, 0.05),
          {}};
  const auto fold = [&](Pair& p, const Bank& bank) {
    p.folded = p.b;
    std::string error;
    Require(gufo::adapt::FoldExl3OutputBasis(p.folded, rank, p.out, experts,
                                             bank.svh, &error),
            "EXL3 output fold of a synthetic pair");
  };
  fold(pg, gate);
  fold(pu, up);
  fold(pd, down);
  const auto halves = [&](const std::vector<float>& v) {
    std::vector<__half> h(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
      h[i] = __float2half(v[i]);
    return buffers.Copy(h);
  };
  std::vector<ka::LoraSlot> slots;
  for (const Pair* p : {&pg, &pu, &pd})
    slots.push_back(
        {halves(p->a), halves(p->folded), rank, p->in, p->out, experts, 1.0F});
  auto* d_slots = buffers.Copy(slots);
  std::vector<ka::LoraWord> words(3 * ka::kDefaultStackStride,
                                  ka::LoraWord{-1, 0.0F});
  for (int m = 0; m < 3; ++m)
    words[m * ka::kDefaultStackStride] = {m, 1.0F};
  auto* d_words = buffers.Copy(words);
  auto* t = buffers.Make<float>(std::size_t{assignments} * ka::kTRowFloats);
  auto* dx = buffers.Copy(input);
  auto* di = buffers.Copy(ids);
  const auto run = [&](bool hooked) {
    auto* g = buffers.Make<float>(assignments * ff);
    auto* u = buffers.Make<float>(assignments * ff);
    auto* y = buffers.Make<float>(assignments * k);
    gpu::Exl3Scratch s;
    s.tiles = buffers.Make<gpu::Exl3RouteTile>(assignments);
    s.tile_count = buffers.Make<std::uint32_t>(1);
    s.down_exponents = buffers.Make<std::int32_t>(assignments);
    s.routed_input = buffers.Make<std::uint16_t>(assignments * 2 * k);
    const auto span = [&](int m) {
      return ka::LoraSpan{assignments, d_words + m * ka::kDefaultStackStride};
    };
    const auto gate_up_terms = [&](float* gate_y, float* up_y) {
      const ka::LoraRows map{di, used};
      for (int m = 0; m < 2; ++m) {
        const auto sp = span(m);
        ka::LoraShrink(dx, k, d_slots, ka::LoraSpans::Single(sp), t,
                       assignments, nullptr, map);
        ka::LoraExpand(m == 0 ? gate_y : up_y, ff, ff, nullptr, 0, d_slots,
                       ka::LoraSpans::Single(sp), t, assignments, nullptr, map);
      }
    };
    const auto down_terms = [&](const float* activation, float* out) {
      const ka::LoraRows map{di, 1};
      const auto sp = span(2);
      ka::LoraShrink(activation, ff, d_slots, ka::LoraSpans::Single(sp), t,
                     assignments, nullptr, map);
      ka::LoraExpand(out, k, k, nullptr, 0, d_slots, ka::LoraSpans::Single(sp),
                     t, assignments, nullptr, map);
    };
    gpu::Exl3RoutedGate(layer, dx, di, g, u, rows, used, s, nullptr, nullptr,
                        false);
    if (hooked)
      gate_up_terms(g, u);
    gpu::Exl3RoutedDown(layer, di, g, u, y, rows, used, s, nullptr, nullptr,
                        hooked);
    if (hooked)
      down_terms(g, y);
    gpu::Exl3RestoreRows(layer, di, y, rows * used, s, nullptr);
    Check(hipDeviceSynchronize());
    return Read(y, std::size_t{assignments} * k);
  };
  const auto base = run(false);
  const auto adapted = run(true);
  // F32 reference through the banks' own rotate/dot/restore.
  const auto delta = [&](const Pair& p, unsigned e, const float* x) {
    std::vector<double> d(p.out);
    for (unsigned r = 0; r < rank; ++r) {
      double ax = 0;
      for (unsigned i = 0; i < p.in; ++i)
        ax += double{p.a[(std::size_t{e} * rank + r) * p.in + i]} * x[i];
      for (unsigned o = 0; o < p.out; ++o)
        d[o] += double{p.b[(std::size_t{e} * p.out + o) * rank + r]} * ax;
    }
    return d;
  };
  const auto reference = [&](bool lora) {
    std::vector<float> y(std::size_t{assignments} * k);
    for (unsigned a = 0; a < assignments; ++a) {
      const unsigned e = static_cast<unsigned>(ids[a]);
      const float* x = input.data() + std::size_t{a / used} * k;
      auto g = gate.Restore(e, gate.Dot(e, gate.Rotate(e, x).data()));
      auto u = up.Restore(e, up.Dot(e, up.Rotate(e, x).data()));
      if (lora) {
        const auto dg = delta(pg, e, x), du = delta(pu, e, x);
        for (unsigned o = 0; o < ff; ++o) {
          g[o] = static_cast<float>(g[o] + dg[o]);
          u[o] = static_cast<float>(u[o] + du[o]);
        }
      }
      std::vector<float> h(ff);
      for (unsigned o = 0; o < ff; ++o)
        h[o] =
            static_cast<float>(g[o] / (1.0 + std::exp(-double{g[o]})) * u[o]);
      auto yd = down.Restore(e, down.Dot(e, down.Rotate(e, h.data()).data()));
      if (lora) {
        const auto dd = delta(pd, e, h.data());
        for (unsigned o = 0; o < k; ++o)
          yd[o] = static_cast<float>(yd[o] + dd[o]);
      }
      std::copy(yd.begin(), yd.end(), y.begin() + std::size_t{a} * k);
    }
    return y;
  };
  const auto ref_base = reference(false);
  const auto ref = reference(true);
  // The change against the reference's change: quantisation common to both
  // cancels.
  double dot = 0, gg = 0, rr = 0, err = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double dg = double{adapted[i]} - base[i];
    const double dr = double{ref[i]} - ref_base[i];
    dot += dg * dr;
    gg += dg * dg;
    rr += dr * dr;
    err += (dg - dr) * (dg - dr);
  }
  const double cosine = dot / std::sqrt(std::max(gg * rr, 1e-300));
  const double relative = std::sqrt(err / std::max(rr, 1e-300));
  std::cout << "CASE routed LoRA rows=" << rows << " K" << bits
            << " cos=" << cosine << " rel=" << relative << '\n';
  Require(rr > 0 && cosine >= 0.999 && relative <= 0.05,
          "EXL3 routed LoRA deltas differ from the merged reference");
}

// Every codebook x rate (synthetic banks) through the Flash-Next expert
// kernels against F32: the bucket WMMA (FP32 and FP16 outputs), the routed
// down decode (scaled and widened), the MTP draft head, the routed gate/up/
// down decode at 1, 2 and 8 rows (one and many experts), the prefill expert
// dispatch and the bucket partitions.
void FormatMatrix() {
  for (const auto cb :
       {ex::Codebook::kMcg, ex::Codebook::k3Inst, ex::Codebook::kMul1}) {
    bank_codebook = cb;
    for (int bits = 1; bits <= 8; ++bits) {
      for (const bool half : {false, true}) {
        if (!ex::Supports(cb, {bits, half}))
          continue;
        std::cout << "CASE format " << ex::CodebookName(cb) << ' '
                  << ex::RateName({bits, half}) << '\n';
        HalfBucketStaging(bits, half);
        DownFixtures(bits, half);
        SelectedHeadRate(bits, half);
        for (unsigned rows : {1U, 2U, 8U})
          for (bool shared : {false, true})
            FusedProducer(rows, shared, bits, 0, 0, half);
        ExpertInvariance(false, nullptr, bits, half);
        if (!half) {
          PrefillDispatch(gpu::Exl3PrefillBucketInner, bits);
          for (unsigned tile_rows : {16U, 64U})
            for (bool shared : {false, true})
              Buckets(17, shared, tile_rows, bits);
        }
      }
    }
  }
  bank_codebook = ex::Codebook::kMul1;
}

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--format-matrix") {
      FormatMatrix();
      std::cout << "Flash-Next EXL3 format matrix passed\n";
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--head-generalization") {
      for (int bits = 3; bits <= 8; ++bits)
        SelectedHeadRate(bits);
      SelectedHeadRate(3, true);
      SelectedHeadRate(3, true, 256);
      return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "--dense-generalization") {
      DenseTraversalRates(argv[2]);
      return 0;
    }
    const bool rates_only =
        argc == 2 && std::string(argv[1]) == "--rate-generalization";
    Require(argc == 1 || rates_only, "unknown EXL3 kernel test option");
    for (int bits : {1, 2, 3, 4, 5, 6, 7, 8})
      HalfBucketStaging(bits);
    HalfBucketStaging(3, true);
    HalfBucketStaging(4, false, 2560);
    for (int bits : {3, 4, 5, 6, 7, 8}) {
      std::cout << "CASE expert K=" << bits << '\n';
      bool rejected = false;
      try {
        gpu::Exl3PrefillBucketInner(nullptr, nullptr, nullptr, 1, 16, nullptr,
                                    nullptr, 128, 128, {bits, false},
                                    ex::Codebook::kMul1, nullptr);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      Require(rejected, "bucket adapter must reject null pointers for every K");
      DownFixtures(bits);
      if (!rates_only) {
        SelectedHeadRate(bits);
        QualifyFlashNextExl3PrefillAdapter(ControlGemm, bits);
        QualifyFlashNextExl3PrefillAdapter(gpu::Exl3PrefillBucketInner, bits);
      }
      ExpertInvariance(false, nullptr, bits);
      for (unsigned rows : {1U, 2U, 3U, 4U, 7U, 8U, 9U})
        for (bool shared : {false, true})
          FusedProducer(rows, shared, bits);
      if (!rates_only)
        for (unsigned tile_rows : {16U, 32U, 64U})
          for (unsigned rows : {1U, 3U, 17U, 33U, 65U})
            for (bool shared : {false, true})
              Buckets(rows, shared, tile_rows, bits);
      if (!rates_only && bits == 4)
        for (unsigned assignments : {1U, 255U, 256U, 257U, 16384U, 32768U})
          ChunkedBuckets(assignments, 512, 64);
      if (!rates_only && bits == 4) {
        ChunkedBuckets(4097, 512, 64, true);
        ChunkedBuckets(3000, 300, 16);
        ChunkedBuckets(777, 300, 32, true);
      }
    }
    // Fractional-rate decoding also uses the live-row routed path.
    DownFixtures(3, true);
    DownFixtures(4, false, 272, 80);
    DownFixtures(3, true, 352, 80);
    ExpertInvariance(false, nullptr, 3, true);
    for (unsigned rows : {3U, 4U})
      for (bool shared : {false, true})
        FusedProducer(rows, shared, 3, 0, 0, true);
    // Multi-chunk and partial-group activation staging, an integer rate and
    // K3.5, every tile row width.
    for (unsigned rows : {1U, 2U, 3U, 4U, 8U}) {
      for (bool shared : {false, true})
        FusedProducer(rows, shared, 4, 0, 0, false, 2560);
      FusedProducer(rows, true, 3, 0, 0, true, 2560);
      FusedProducer(rows, false, 5, 0, 0, false, 384);
    }
    for (unsigned rows = 1; rows <= 8; ++rows)
      for (bool shared : {false, true}) {
        RoutedReference(rows, shared, 4, false);
        RoutedReference(rows, shared, 3, true);
      }
    RoutedDownReference(4, false);
    RoutedDownReference(3, true);
    RoutedDownReference(5, false);
    for (unsigned rows : {1U, 3U, 8U})
      RoutedLora(rows, 4);
    if (rates_only) {
      std::cout << "EXL3 rate generalization contracts passed\n";
      return 0;
    }
    for (const auto [rows, used] :
         {std::pair{1U, 10U}, std::pair{3U, 10U}, std::pair{8U, 10U},
          std::pair{25U, 10U}, std::pair{64U, 4U}})
      RouterTilesSet(rows, used);
    RouterNonFinite();
    for (unsigned rows : {3U, 8U, 9U, 16U, 25U, 64U})
      RoutedGridIdentity(rows);
    RoutedWideReplay();
    RoutedAdversarialTiles();
    for (unsigned rows = 9; rows <= 25; ++rows)
      for (bool identical : {true, false})
        ConcentratedRouting(rows, identical);
    PrefillCombineFrozenRows();
    PrefillCombineFrozenRows(true);
    PrefillCombineFrozenRows(true, 33);
    Buckets(2, false, 16, 4, 33);
    FusedProducer(3, true, 4, 3, 7);  // Different rates in distinct banks.
    PrefillDispatch(ControlGemm, 4, 3, 7);
    PrefillDispatch(gpu::Exl3PrefillBucketInner, 4, 3, 7);
    // No zero-dimensional GPU launches, and no scratch accesses, for no work.
    gpu::Exl3RoutedDown({}, nullptr, nullptr, 0, 0, {}, nullptr);
    gpu::Exl3PrefillDown({}, 0, 0, {}, nullptr, nullptr);
    gpu::Exl3RoutedMlp({}, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 10,
                       {}, nullptr);
    gpu::Exl3PrefillExperts({}, nullptr, nullptr, nullptr, 0, 10, 16, {},
                            nullptr);
    gpu::Exl3PrefillExperts({}, nullptr, nullptr, nullptr, 0, 10, 16, {},
                            nullptr, nullptr);
    std::cout << "Flash-Next EXL3 expert kernel contracts passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
