#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <tuple>
#include <vector>

#include "src/kernels/rocm/vision/patch.hpp"
#include "src/models/qwen_image_21/hip/bf16.hpp"
#include "src/models/qwen_image_21/hip/runtime.hpp"

namespace {
namespace image = gufo::models::qwen_image_21::hip;

template<typename T>
struct Device {
  T* data{};
  explicit Device(std::size_t count) {
    image::Check(hipMalloc(&data, count * sizeof(T)));
  }
  ~Device() { (void)hipFree(data); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

std::uint16_t Bf16(float value) {
  auto bits = std::bit_cast<std::uint32_t>(value);
  if ((bits & 0x7f800000U) == 0x7f800000U)
    return (bits >> 16) | ((bits & 0xffffU) != 0);
  return (bits + 32767 + ((bits >> 16) & 1)) >> 16;
}

float Float(std::uint16_t value) {
  return std::bit_cast<float>(std::uint32_t(value) << 16);
}

__global__ void Convert(const std::uint32_t* input, std::uint16_t* actual,
                        std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const float value = __uint_as_float(input[i]);
    actual[i] = image::Bf16(value).data;
  }
}

__global__ void Activation(std::uint16_t* actual) {
  const unsigned bits = blockIdx.x * 256 + threadIdx.x;
  hip_bfloat16 input;
  input.data = bits;

  actual[bits] = image::SiluBf16(input).data;
}

void Conversion() {
  // Every BF16 exponent/sign/mantissa, at either side of ties and across
  // underflow/overflow. Include NaNs whose payload lies below the retained
  // bits.
  std::vector<std::uint32_t> input;
  for (unsigned upper = 0; upper < 65536; ++upper)
    for (unsigned lower : {0U, 1U, 0x7fffU, 0x8000U, 0x8001U, 0xffffU})
      input.push_back((upper << 16) | lower);
  std::mt19937 rng(79);
  for (int i = 0; i < 1000000; ++i)
    input.push_back(rng());
  Device<std::uint32_t> x(input.size());
  Device<std::uint16_t> y(input.size());
  image::Check(hipMemcpy(x.data, input.data(), input.size() * sizeof(input[0]),
                         hipMemcpyHostToDevice));
  Convert<<<(input.size() + 255) / 256, 256>>>(x.data, y.data, input.size());
  std::vector<std::uint16_t> actual(input.size());
  image::Check(hipMemcpy(actual.data(), y.data, actual.size() * 2,
                         hipMemcpyDeviceToHost));
  for (size_t i = 0; i < input.size(); ++i) {
    const float value = std::bit_cast<float>(input[i]);
    if (std::isnan(value))
      assert(std::isnan(Float(actual[i])));
    else
      assert(actual[i] == Bf16(value));
  }
  // Exhaust the activation's complete input domain, including subnormals,
  // infinities, signed zero and every NaN payload.
  Activation<<<256, 256>>>(y.data);
  actual.resize(65536);

  image::Check(hipMemcpy(actual.data(), y.data, actual.size() * 2,
                         hipMemcpyDeviceToHost));
  for (unsigned i = 0; i < actual.size(); ++i) {
    // FP64 reference: FP32 exp overflows past 88.7 and would give -0.
    const float v = Float(i),
                ref = float(double(v) / (1. + std::exp(-double(v))));
    const float got = Float(actual[i]);
    if (std::isnan(ref))
      assert(std::isnan(got));
    else if (std::isinf(ref))
      assert(got == ref);
    else if (!(std::abs(got - ref) <= 0x1p-133F + std::abs(ref) / 256.F)) {
      std::cerr << "silu bits=" << i << " x=" << v << " ref=" << ref
                << " got=" << got << '\n';
      assert(std::abs(got - ref) <= 0x1p-133F + std::abs(ref) / 256.F);
    }
  }
}

void Normalization() {
  constexpr int rows = 9;
  for (int cols :
       {3, 31, 96, 128, 144, 192, 288, 384, 576, 768, 1024, 1152, 4096}) {
    std::vector<std::uint16_t> input(rows * cols), weight(cols), bias(cols),
        actual(input.size());
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cols; ++c)
        input[r * cols + c] =
            Bf16(r == 0 ? 0.0F : float((c * 17 + r * 13) % 97 - 48) / 19);
    for (int c = 0; c < cols; ++c) {
      weight[c] = Bf16(float(c % 11 + 1) / 13);
      bias[c] = Bf16(float(c % 7 - 3) / 11);
    }
    Device<std::uint16_t> x(input.size()), y(input.size()), w(cols), b(cols);
    image::Check(hipMemcpy(x.data, input.data(), input.size() * 2,
                           hipMemcpyHostToDevice));
    image::Check(
        hipMemcpy(w.data, weight.data(), cols * 2, hipMemcpyHostToDevice));
    image::Check(
        hipMemcpy(b.data, bias.data(), cols * 2, hipMemcpyHostToDevice));
    for (auto kind : {image::Norm::kLayer, image::Norm::kRms,
                      image::Norm::kZeroRms, image::Norm::kVae}) {
      image::NormalizeRows(x.data, y.data, w.data, b.data, rows, cols, kind,
                           1e-6F, nullptr);
      image::Check(hipMemcpy(actual.data(), y.data, actual.size() * 2,
                             hipMemcpyDeviceToHost));
      std::vector<float> cpu_norm(input.size());
      double error = 0, magnitude = 0;
      for (int r = 0; r < rows; ++r) {
        float mean = 0;
        if (kind == image::Norm::kLayer) {
          for (int c = 0; c < cols; ++c)
            mean += Float(input[r * cols + c]);
          mean /= cols;
        }
        float square = 0;
        for (int c = 0; c < cols; ++c) {
          const float v = Float(input[r * cols + c]) - mean;
          square += v * v;
        }
        const float inv = kind == image::Norm::kVae
                              ? 1 / std::max(std::sqrt(square), 1e-12F)
                              : 1 / std::sqrt(square / cols + 1e-6F);
        for (int c = 0; c < cols; ++c) {
          float v = (Float(input[r * cols + c]) - mean) * inv;
          if (kind == image::Norm::kRms)
            v = Float(Bf16(v)) * Float(weight[c]);
          else if (kind == image::Norm::kZeroRms)
            v *= 1 + Float(weight[c]);
          else if (kind == image::Norm::kVae) {
            v = Float(Bf16(Float(Bf16(v)) * std::sqrt(float(cols))));
            v = Float(Bf16(v * Float(weight[c])));
          } else
            v = v * Float(weight[c]) + Float(bias[c]);
          cpu_norm[r * cols + c] = Float(Bf16(v));
          const double output = Float(actual[r * cols + c]);
          assert(std::isfinite(output));
          error += (output - v) * (output - v);
          magnitude += v * v;
        }
      }
      assert(std::sqrt(error / magnitude) < 0.005);
      if (cols == 128 && kind == image::Norm::kRms) {
        for (int heads : {1, 3}) {
          std::vector<float> frequencies(rows / heads * 128);
          for (std::size_t i = 0; i < frequencies.size(); i += 2) {
            frequencies[i] = std::cos(float(i) / 73);
            frequencies[i + 1] = std::sin(float(i) / 73);
          }
          Device<float> rotary(frequencies.size());
          image::Check(hipMemcpy(rotary.data, frequencies.data(),
                                 frequencies.size() * sizeof(float),
                                 hipMemcpyHostToDevice));
          image::NormalizeRotary128(x.data, y.data, w.data, rotary.data,
                                    rows / heads, heads, 1e-6F, nullptr);
          image::Check(hipMemcpy(actual.data(), y.data, actual.size() * 2,
                                 hipMemcpyDeviceToHost));
          for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
              const int pair = (r / heads) * cols + (c & ~1);

              const float a = cpu_norm[r * cols + c] * frequencies[pair];
              const float b =
                  cpu_norm[r * cols + (c ^ 1)] * frequencies[pair + 1];
              const float ref = c % 2 ? a + b : a - b;
              assert(std::abs(Float(actual[r * cols + c]) - ref) <=
                     .00391F * std::abs(ref) +
                         1.e-5F * (std::abs(a) + std::abs(b)));
            }
        }
      }
      if (kind == image::Norm::kVae) {
        image::NormalizeRows(x.data, y.data, w.data, b.data, rows, cols, kind,
                             1e-6F, nullptr, true);
        image::Check(hipMemcpy(actual.data(), y.data, actual.size() * 2,
                               hipMemcpyDeviceToHost));
        for (std::size_t i = 0; i < actual.size(); ++i) {
          const float v = cpu_norm[i];
          const double expected = v / (1 + std::exp(-v));
          assert(std::abs(Float(actual[i]) - expected) <=
                 0.00391 * std::abs(expected) + 1e-7);
        }
      }
    }
  }
}

void Layout() {
  for (auto [rows, heads, kv] :
       {std::tuple{129, 32, 32}, {1024, 32, 8}, {4132, 32, 32}}) {
    for (bool inverse : {false, true}) {
      if (inverse && kv != heads)
        continue;
      const auto count = static_cast<std::size_t>(rows) * heads * 128;
      std::vector<std::uint16_t> input(static_cast<std::size_t>(rows) *
                                       (inverse ? heads : kv) * 128);
      std::vector<std::uint16_t> expected(count), actual(count);
      for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = (i * 7) % 65535;
      for (int row = 0; row < rows; ++row)
        for (int head = 0; head < heads; ++head)
          for (int d = 0; d < 128; ++d) {
            const auto head_major =
                (static_cast<std::size_t>(head) * rows + row) * 128 + d;
            const auto row_major =
                (static_cast<std::size_t>(row) * heads + head) * 128 + d;
            if (inverse)
              expected[row_major] = input[head_major];
            else
              expected[head_major] = input[(static_cast<std::size_t>(row) * kv +
                                            head / (heads / kv)) *
                                               128 +
                                           d];
          }
      Device<std::uint16_t> x(input.size()), y(count);
      image::Check(hipMemcpy(x.data, input.data(), input.size() * 2,
                             hipMemcpyHostToDevice));
      image::ReorderHeads(x.data, y.data, rows, heads, kv, 128, inverse,
                          nullptr);
      image::Check(hipGetLastError());
      image::Check(
          hipMemcpy(actual.data(), y.data, count * 2, hipMemcpyDeviceToHost));
      assert(actual == expected);
    }
  }
}

void Fused(bool masked) {
  std::mt19937 rng(43);
  constexpr int heads = 2, dim = 128, start = 128;
  constexpr std::uint16_t sentinel = 0x7fc1;
  for (int keys : {512, 513, 4132, 8230}) {
    const int rows = keys == 513 ? 253 : 384;
    const int count = std::min(128, rows - start);
    std::vector<std::uint16_t> queries(heads * rows * dim),
        key_values(heads * keys * dim), values(key_values.size());
    for (auto* input : {&queries, &key_values, &values})
      for (auto& x : *input)
        x = Bf16(static_cast<float>(int(rng() % 20001) - 10000) / 10000);
    // Alternate ordinary and sharp attention; exercise moving online maxima.
    if (keys == 513)
      for (auto& x : queries)
        x = Bf16(Float(x) * 100);
    std::vector<std::uint16_t> output(queries.size(), sentinel),
        replay(output.size());
    std::vector<int> limits(rows);
    for (int q = 0; q < rows; ++q)
      limits[q] = q % 3 == 0 ? 1 : q % 3 == 1 ? keys / 2 : keys;
    Device<int> device_limits(limits.size());
    image::Check(hipMemcpy(device_limits.data, limits.data(), limits.size() * 4,
                           hipMemcpyHostToDevice));
    const int* mask = masked ? device_limits.data : nullptr;
    Device<std::uint16_t> q(queries.size()), k(key_values.size()),
        v(values.size()), o(output.size());
    image::Check(hipMemcpy(q.data, queries.data(), queries.size() * 2,
                           hipMemcpyHostToDevice));
    image::Check(hipMemcpy(k.data, key_values.data(), key_values.size() * 2,
                           hipMemcpyHostToDevice));
    image::Check(hipMemcpy(v.data, values.data(), values.size() * 2,
                           hipMemcpyHostToDevice));
    image::Check(hipMemcpy(o.data, output.data(), output.size() * 2,
                           hipMemcpyHostToDevice));
    const auto check = [&](const auto& result, int begin, int n) {
      for (int sample = 0; sample < std::min(32, n); ++sample) {
        const int head = sample % heads,
                  query = begin + (sample == 0   ? 0
                                   : sample == 1 ? n - 1
                                                 : sample * 17 % n);
        const int channel = sample * 23 % dim;
        std::vector<float> logits(keys);
        float maximum = -INFINITY;
        const int visible = masked ? limits[query] : keys;
        for (int key = 0; key < visible; ++key) {
          float dot = 0;
          for (int d = 0; d < dim; ++d)
            dot += Float(queries[(head * rows + query) * dim + d]) *
                   Float(key_values[(head * keys + key) * dim + d]);
          logits[key] = dot / std::sqrt(float(dim));
          maximum = std::max(maximum, logits[key]);
        }
        float sum = 0, expected = 0, magnitude = 0;
        for (int key = 0; key < visible; ++key) {
          const float p = std::exp(logits[key] - maximum);
          const float value =
              Float(values[(head * keys + key) * dim + channel]);
          sum += p;
          expected += p * value;
          magnitude += p * std::abs(value);
        }
        expected /= sum;
        magnitude /= sum;
        const float actual =
            Float(result[(query * heads + head) * dim + channel]);
        assert(std::abs(actual - expected) <=
               0.00391 * std::abs(expected) + 1e-5 * magnitude);
      }
    };
    const auto launch = [&] {
      image::FusedAttention128(q.data, k.data, v.data, o.data, heads, rows,
                               keys, start, nullptr, count, mask);
      image::Check(hipGetLastError());
    };
    launch();
    image::Check(hipMemcpy(output.data(), o.data, output.size() * 2,
                           hipMemcpyDeviceToHost));
    launch();
    image::Check(hipMemcpy(replay.data(), o.data, replay.size() * 2,
                           hipMemcpyDeviceToHost));
    check(output, start, count);
    check(replay, start, count);
    constexpr int tile = 128 * heads * dim;
    assert(std::all_of(output.begin(), output.begin() + tile,
                       [](auto x) { return x == sentinel; }));
    assert(std::all_of(output.begin() + (start + count) * heads * dim,
                       output.end(), [](auto x) { return x == sentinel; }));
    assert(std::all_of(output.begin() + tile,
                       output.begin() + (start + count) * heads * dim,
                       [](auto x) { return std::isfinite(Float(x)); }));
    image::FusedAttention128(q.data, k.data, v.data, o.data, heads, rows, keys,
                             0, nullptr, rows, mask);
    image::Check(hipMemcpy(output.data(), o.data, output.size() * 2,
                           hipMemcpyDeviceToHost));
    for (int begin = 0; begin < rows; begin += 128)
      image::FusedAttention128(q.data, k.data, v.data, o.data, heads, rows,
                               keys, begin, nullptr,
                               std::min(128, rows - begin), mask);
    image::Check(hipMemcpy(replay.data(), o.data, replay.size() * 2,
                           hipMemcpyDeviceToHost));
    check(output, 0, rows);
    check(replay, 0, rows);
    if (masked) {
      constexpr int prefix = 37;
      for (int i = 0; i < rows; ++i)
        limits[i] = i < prefix ? i + 1 : keys;
      image::Check(hipMemcpy(device_limits.data, limits.data(),
                             limits.size() * sizeof(int),
                             hipMemcpyHostToDevice));
      image::FusedAttention128(q.data, k.data, v.data, o.data, heads, rows,
                               keys, 0, nullptr, rows, mask);
      image::Check(hipMemcpy(output.data(), o.data, output.size() * 2,
                             hipMemcpyDeviceToHost));
      image::FusedAttention128(q.data, k.data, v.data, o.data, heads, rows,
                               keys, 0, nullptr, prefix, mask);
      image::FusedAttention128(q.data, k.data, v.data, o.data, heads, rows,
                               keys, prefix, nullptr, rows - prefix);
      image::Check(hipMemcpy(replay.data(), o.data, replay.size() * 2,
                             hipMemcpyDeviceToHost));
      check(output, 0, prefix);
      check(output, prefix, rows - prefix);
      check(replay, 0, prefix);
      check(replay, prefix, rows - prefix);
    }
  }
}

// Non-square input, partially padded final patch, temporal repeat, grouped
// patch order, and both coordinate conventions for learned positions.
void PatchGeometry() {
  constexpr int width = 5, height = 3, side = 2, gw = 4, gh = 2, frames = 2;
  constexpr int channels = 3, cols = channels * frames * side * side, begin = 1,
                rows = 7;
  std::vector<uint8_t> pixels(width * height * channels);
  for (unsigned i = 0; i < pixels.size(); ++i)
    pixels[i] = i;
  std::vector<float> patches(rows * cols);
  Device<uint8_t> device_pixels(pixels.size());
  Device<float> values(patches.size());
  image::Check(hipMemcpy(device_pixels.data, pixels.data(), pixels.size(),
                         hipMemcpyHostToDevice));
  gufo::hip::vision::Patchify(
      device_pixels.data, values.data, width, height, gw, side, frames, 2,
      begin, rows, -1.F, nullptr,
      [] __device__(float x, unsigned c) { return (x - c) * .25F; });
  image::Check(hipMemcpy(patches.data(), values.data,
                         patches.size() * sizeof(float),
                         hipMemcpyDeviceToHost));
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < channels; ++c)
      for (int frame = 0; frame < frames; ++frame)
        for (int y = 0; y < side; ++y)
          for (int x = 0; x < side; ++x) {
            int t = r + begin, ix = (t / 4 * 2 + t % 2) * side + x,
                iy = (t % 4 / 2) * side + y;
            float raw = (ix < width && iy < height)
                            ? pixels[(iy * width + ix) * channels + c]
                            : -1.F;
            assert(patches[((r * channels + c) * frames + frame) * side * side +
                           y * side + x] == (raw - c) * .25F);
          }
  const float table[] = {0, 1, 10, 11};
  Device<float> positions(4);
  image::Check(
      hipMemcpy(positions.data, table, sizeof(table), hipMemcpyHostToDevice));
  for (bool corners : {false, true}) {
    auto* pos = positions.data;
    auto* out = values.data;
    gufo::hip::elementwise::Transform(
        gw * gh, nullptr, [=] __device__(size_t i) {
          out[i] = gufo::hip::vision::Position(
              pos, 0, 1, uint2{unsigned(i % gw), unsigned(i / gw)}, gw, gh, 2,
              corners, [](float v) { return v; });
        });
    image::Check(hipMemcpy(patches.data(), out, gw * gh * sizeof(float),
                           hipMemcpyDeviceToHost));
    for (int y = 0; y < gh; ++y)
      for (int x = 0; x < gw; ++x) {
        const float xx =
            corners ? float(x) / (gw - 1)
                    : std::clamp((float(x) + .5F) * 2.F / gw - .5F, 0.F, 1.F);
        assert(std::abs(patches[y * gw + x] - (10 * y + xx)) < 2e-6F);
      }
  }
}
void PackedLayout() {
  for (int rows : {1, 15, 16, 17, 129})
    for (int cols : {16, 48, 64, 128, 1296, 4096}) {
      std::vector<std::uint16_t> input(std::size_t(rows) * cols),
          output(input.size());
      for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = (i * 17) % 65535;
      Device<std::uint16_t> x(input.size()), y(output.size());
      image::Check(hipMemcpy(x.data, input.data(), input.size() * 2,
                             hipMemcpyHostToDevice));
      image::PackDense16(x.data, y.data, rows, cols, nullptr);
      image::Check(hipMemcpy(output.data(), y.data, output.size() * 2,
                             hipMemcpyDeviceToHost));
      for (int row = 0; row < rows; ++row)
        for (int k = 0; k < cols; ++k)
          assert(output[std::size_t(k / 16) * rows * 16 + row * 16 + k % 16] ==
                 input[std::size_t(row) * cols + k]);
    }
}

void Dense() {
  // Empty inputs and unaligned K are rejected before any device launch.
  assert(image::DenseShape(1152, 4096));
  assert(!image::DenseShape(1152, 4095));
  assert(!image::DenseBf16(nullptr, nullptr, nullptr, 0, 4096, 4096, nullptr));
  assert(
      !image::DenseBf16(nullptr, nullptr, nullptr, 4096, 1152, 4096, nullptr));
  assert(
      !image::DenseBf16(nullptr, nullptr, nullptr, 4096, 4096, 4095, nullptr));
  assert(!image::DenseSwiGlu(nullptr, nullptr, nullptr, nullptr, 1, 4096, 4096,
                             nullptr));
  std::mt19937 rng(47);
  for (auto [rows, channels, inner] : {std::tuple{1, 4096, 4096},
                                       {36, 12288, 4096},
                                       {256, 4096, 12288},
                                       {4096, 4096, 4096},
                                       {4097, 12288, 4096},
                                       {4372, 4096, 12288},
                                       {1, 64, 4096},
                                       {31, 64, 4096},
                                       {32, 64, 4096},
                                       {33, 64, 4096},
                                       {256, 64, 4096},
                                       {4096, 64, 4096}}) {
    std::vector<std::uint16_t> weights(std::size_t(channels) * inner),
        input(std::size_t(rows) * inner), output(std::size_t(rows) * channels),
        replay(output.size());
    for (auto* values : {&weights, &input})
      for (auto& x : *values)
        x = Bf16(float(int(rng() % 20001) - 10000) /
                 (channels == 12288 ? 40000 : 10000));
    Device<std::uint16_t> w(weights.size()), x(input.size()),
        packed_w(weights.size()), packed_x(input.size()), y(output.size());
    image::Check(hipMemcpy(w.data, weights.data(), weights.size() * 2,
                           hipMemcpyHostToDevice));
    image::Check(hipMemcpy(x.data, input.data(), input.size() * 2,
                           hipMemcpyHostToDevice));
    image::PackDense16(w.data, packed_w.data, channels, inner, nullptr);
    image::PackDense16(x.data, packed_x.data, rows, inner, nullptr);
    assert(image::DenseBf16(packed_w.data, packed_x.data, y.data, rows,
                            channels, inner, nullptr));
    image::Check(hipGetLastError());
    image::Check(hipMemcpy(output.data(), y.data, output.size() * 2,
                           hipMemcpyDeviceToHost));
    assert(image::DenseBf16(packed_w.data, packed_x.data, y.data, rows,
                            channels, inner, nullptr));
    image::Check(hipMemcpy(replay.data(), y.data, replay.size() * 2,
                           hipMemcpyDeviceToHost));

    assert(std::all_of(output.begin(), output.end(),
                       [](auto value) { return std::isfinite(Float(value)); }));
    double error = 0, magnitude = 0;
    for (int sample = 0; sample < 64; ++sample) {
      const int row =
          sample % 2 ? rows - 1 - (sample / 2 % rows) : sample * 73 % rows;
      const int channel =
          sample % 2 ? channels - 1 - sample / 2 : sample * 199 % channels;
      float expected = 0, absolute_sum = 0;
      for (int k = 0; k < inner; ++k) {
        const float product = Float(weights[std::size_t(channel) * inner + k]) *
                              Float(input[std::size_t(row) * inner + k]);
        expected += product;
        absolute_sum += std::abs(product);
      }
      const auto index = std::size_t(row) * channels + channel;
      const double delta = Float(output[index]) - expected;
      assert(std::abs(Float(replay[index]) - expected) <=
             0.00391 * std::abs(expected) + 1e-5 * absolute_sum);
      assert(std::abs(delta) <=
             0.00391 * std::abs(expected) + 1e-5 * absolute_sum);
      error += delta * delta;
      magnitude += expected * expected;
    }
    assert(std::sqrt(error / magnitude) < 0.004);
    if (channels == 12288) {
      // Independent gate/up weights, including unsaturated SiLU values. Check
      // fusion and packed output against separately qualified projections.
      const auto dot = [&](int row, int channel) {
        float sum = 0.F;
        for (int k = 0; k < inner; ++k)
          sum = std::fma(Float(weights[size_t(channel) * inner + k]),
                         Float(input[size_t(row) * inner + k]), sum);
        return Float(Bf16(sum));
      };
      std::array<float, 64> gate_reference{};
      for (unsigned sample = 0; sample < gate_reference.size(); ++sample)
        gate_reference[sample] =
            dot((37 * sample) % rows, (211 * sample) % channels);
      for (auto& value : weights)
        value = Bf16(float(int(rng() % 20001) - 10000) / 40000);
      image::Check(hipMemcpy(w.data, weights.data(), weights.size() * 2,
                             hipMemcpyHostToDevice));
      Device<std::uint16_t> packed_up(weights.size());
      image::PackDense16(w.data, packed_up.data, channels, inner, nullptr);
      assert(image::DenseBf16(packed_up.data, packed_x.data, y.data, rows,
                              channels, inner, nullptr));
      image::Check(hipMemcpy(replay.data(), y.data, replay.size() * 2,
                             hipMemcpyDeviceToHost));
      assert(image::DenseSwiGlu(packed_w.data, packed_up.data, packed_x.data,
                                y.data, rows, channels, inner, nullptr));
      std::vector<std::uint16_t> fused(output.size());
      image::Check(hipMemcpy(fused.data(), y.data, fused.size() * 2,
                             hipMemcpyDeviceToHost));
      for (unsigned sample = 0; sample < gate_reference.size(); ++sample) {
        const unsigned row = (37 * sample) % rows,
                       channel = (211 * sample) % channels;
        const float g = gate_reference[sample], u = dot(row, channel);
        const float expected = Float(Bf16(g / (1.F + std::exp(-g)))) * u;
        const auto index =
            (size_t(channel / 16) * rows + row) * 16 + channel % 16;
        assert(std::abs(Float(fused[index]) - expected) <=
               .00782F * std::abs(expected) + 1e-7F);
      }
      for (int row = 0; row < rows; ++row)
        for (int channel = 0; channel < channels; ++channel) {
          const auto index = std::size_t(row) * channels + channel;
          const double gate = Float(output[index]);
          const float silu = Float(Bf16(gate / (1 + std::exp(-gate))));
          const float expected = Float(Bf16(silu * Float(replay[index])));
          const float actual =
              Float(fused[std::size_t(channel / 16) * rows * 16 + row * 16 +
                          channel % 16]);
          assert(std::isfinite(actual));
          assert(std::abs(actual - expected) <=
                 0.00782 * std::abs(expected) + 1e-7);
        }
    }
  }
}
void Convolution() {
  assert(!image::Convolve3(nullptr, nullptr, nullptr, nullptr, 5, 7, 4, 96,
                           nullptr));
  std::mt19937 rng(71);
  for (auto [channels, output_channels] : {std::pair{96, 96},
                                           {144, 144},
                                           {192, 96},
                                           {288, 288},
                                           {384, 192},
                                           {576, 576},
                                           {1152, 1152}}) {
    for (auto [stride, upscale, width] :
         {std::tuple{1, 1, 7}, {1, 2, 7}, {2, 1, 7}, {1, 1, 64}, {1, 2, 32}}) {
      constexpr int height = 5;
      const int padding = stride == 2 ? -1 : 1;
      const int out_height = height * upscale / stride;
      const int out_width = width * upscale / stride;
      const int rows = out_height * out_width;
      const int inner = channels * 9;
      std::vector<std::uint16_t> input(height * width * channels),
          weights(output_channels * inner), bias(output_channels),
          output(rows * output_channels), replay(output.size());
      for (auto* values : {&input, &weights, &bias})
        for (auto& value : *values)
          value = Bf16(float(int(rng() % 2001) - 1000) / 1000);
      Device<std::uint16_t> x(input.size()), w(weights.size()),
          packed_w(weights.size()), b(bias.size()), y(output.size());
      image::Check(hipMemcpy(x.data, input.data(), input.size() * 2,
                             hipMemcpyHostToDevice));
      image::Check(hipMemcpy(w.data, weights.data(), weights.size() * 2,
                             hipMemcpyHostToDevice));
      image::Check(hipMemcpy(b.data, bias.data(), bias.size() * 2,
                             hipMemcpyHostToDevice));
      image::PackDense16(w.data, packed_w.data, output_channels, inner,
                         nullptr);
      for (bool with_bias : {false, true}) {
        for (auto* result : {&output, &replay}) {
          assert(image::Convolve3(x.data, packed_w.data,
                                  with_bias ? b.data : nullptr, y.data, height,
                                  width, channels, output_channels, nullptr,
                                  stride, padding, upscale));
          image::Check(hipMemcpy(result->data(), y.data, result->size() * 2,
                                 hipMemcpyDeviceToHost));
        }

        double error = 0, magnitude = 0;
        for (int sample = 0; sample < 64; ++sample) {
          const int pixel = sample * 13 % rows;
          const int channel = sample * 23 % output_channels;
          float sum = 0, absolute_sum = 0;
          for (int c = 0; c < channels; ++c)
            for (int tap = 0; tap < 9; ++tap) {
              const int iy =
                  pixel / out_width * stride - std::max(0, padding) + tap / 3;
              const int ix =
                  pixel % out_width * stride - std::max(0, padding) + tap % 3;
              if (iy >= 0 && iy < height * upscale && ix >= 0 &&
                  ix < width * upscale) {
                const float product =
                    Float(input[((iy / upscale) * width + ix / upscale) *
                                    channels +
                                c]) *
                    Float(weights[channel * inner + c * 9 + tap]);
                sum += product;
                absolute_sum += std::abs(product);
              }
            }
          const double expected =
              Float(Bf16(float(sum))) + (with_bias ? Float(bias[channel]) : 0);
          const auto index = size_t(pixel) * output_channels + channel;
          const double delta = Float(output[index]) - expected;
          assert(std::abs(Float(replay[index]) - expected) <=
                 0.00782 * std::abs(expected) + 1e-5 * absolute_sum);
          assert(std::abs(delta) <=
                 0.00782 * std::abs(expected) + 1e-5 * absolute_sum);
          error += delta * delta;
          magnitude += expected * expected;
        }
        assert(std::sqrt(error / magnitude) < 0.004);
      }
    }
  }
}

void ConvolutionLayout() {
  assert(!image::ExpandConvolution3(nullptr, nullptr, 5, 7, 4, 1, 1, 1, 7, 0,
                                    35, nullptr));
  for (int channels : {8, 96, 144, 1152}) {
    for (auto [height, width, stride, upscale] :
         {std::tuple{5, 7, 1, 1}, {5, 7, 1, 2}, {5, 7, 2, 1}, {32, 64, 1, 1}}) {
      const int padding = stride == 2 ? 0 : 1;
      const int out_width = width * upscale / stride;
      const int out_height = height * upscale / stride;
      const int rows = out_width * out_height;
      std::vector<std::uint16_t> input(std::size_t(height) * width * channels);
      for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = (i * 17) % 65521;
      Device<std::uint16_t> x(input.size());
      image::Check(hipMemcpy(x.data, input.data(), input.size() * 2,
                             hipMemcpyHostToDevice));
      for (auto [start, count] : {std::pair{0, std::min(1024, rows)},
                                  {rows - 1, 1},
                                  {1, std::min(7, rows - 1)}}) {
        std::vector<std::uint16_t> output(std::size_t(count) * channels * 9);
        Device<std::uint16_t> y(output.size());
        assert(image::ExpandConvolution3(x.data, y.data, height, width,
                                         channels, stride, padding, upscale,
                                         out_width, start, count, nullptr));
        image::Check(hipGetLastError());
        image::Check(hipMemcpy(output.data(), y.data, output.size() * 2,
                               hipMemcpyDeviceToHost));
        for (int row = 0; row < count; ++row)
          for (int c = 0; c < channels; ++c)
            for (int k = 0; k < 9; ++k) {
              const int sy =
                  (start + row) / out_width * stride - padding + k / 3;
              const int sx =
                  (start + row) % out_width * stride - padding + k % 3;
              const std::uint16_t expected =
                  sy >= 0 && sx >= 0 && sy < height * upscale &&
                          sx < width * upscale
                      ? input[(std::size_t(sy / upscale) * width +
                               sx / upscale) *
                                  channels +
                              c]
                      : 0;
              assert(output[(std::size_t(row) * channels + c) * 9 + k] ==
                     expected);
            }
      }
    }
  }
}
}  // namespace

int main() {
  int devices = 0;
  image::Check(hipGetDeviceCount(&devices));
  if (!devices)
    return 77;
  Conversion();
  Normalization();
  Layout();
  Fused(false);
  Fused(true);
  PatchGeometry();
  PackedLayout();
  Dense();
  Convolution();
  ConvolutionLayout();
  std::cout << "Qwen-Image layouts and numerical references "
               "passed\n";
}
