// The wide residual kernels (src/kernels/rocm/residual/wide.hip) against the
// scalar definition oracle (wide_residual_reference.hpp): the fused read +
// RMSNorm into F32, FP16 (row-major and fragment-major) and tiled Q8_1 rows,
// and the stream write with one or two update rows, for 1, 8, 9, 33 and 4096
// rows, three and four streams, width 3072 and a ragged 1000, and BF16, FP16
// and F32 stream storage. Coefficient tables come from the load-time builder
// (families/decoder/residual.hpp), the oracle from the logits.
//
// Bounds, stated before measuring: the read may differ from the oracle by one
// BF16 unit of the mix (at most 2^-7 relative) plus F32 accumulation (1e-5
// absolute); FP16 output is within half an FP16 unit (2^-11 relative) of the
// F32 output; a Q8 value is within half its block step of it. A written
// stream is within one storage unit of the oracle (plus 1e-5 absolute).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/decoder/residual.hpp"
#include "src/kernels/rocm/gemm/half_fragments.hpp"
#include "src/kernels/rocm/residual/wide.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"
#include "tests/kernels/wide_residual_reference.hpp"

namespace {
namespace r = gufo::hip::residual;
namespace w = gufo::tests::wide;
using gufo::families::decoder::WideCoefficients;

void CheckHip(hipError_t error, const std::string& what) {
  if (error != hipSuccess)
    throw std::runtime_error(what + ": " + hipGetErrorString(error));
}

class Device {
public:
  explicit Device(std::size_t bytes) : bytes_(std::max<std::size_t>(bytes, 1)) {
    CheckHip(hipMalloc(&data_, bytes_), "hipMalloc");
    CheckHip(hipMemset(data_, 0, bytes_), "hipMemset");
  }
  ~Device() { (void)hipFree(data_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  template<class T>
  T* As() const {
    return static_cast<T*>(data_);
  }
  void Put(const void* host, std::size_t bytes) {
    CheckHip(hipMemcpy(data_, host, bytes, hipMemcpyHostToDevice), "upload");
  }
  template<class T>
  std::vector<T> Get(std::size_t count) const {
    std::vector<T> host(count);
    CheckHip(
        hipMemcpy(host.data(), data_, count * sizeof(T), hipMemcpyDeviceToHost),
        "download");
    return host;
  }

private:
  void* data_{};
  std::size_t bytes_;
};

std::size_t Bytes(w::Storage s) {
  return s == w::Storage::kF32 ? 4 : 2;
}
r::StreamType Type(w::Storage s) {
  return s == w::Storage::kBF16  ? r::StreamType::kBF16
         : s == w::Storage::kF16 ? r::StreamType::kF16
                                 : r::StreamType::kF32;
}
const char* Name(w::Storage s) {
  return s == w::Storage::kBF16  ? "bf16"
         : s == w::Storage::kF16 ? "f16"
                                 : "f32";
}

// Stream values (already representable in the storage) to and from bytes.
std::vector<std::uint8_t> Encode(std::span<const float> v, w::Storage s) {
  std::vector<std::uint8_t> out(v.size() * Bytes(s));
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (s == w::Storage::kF32) {
      std::memcpy(out.data() + 4 * i, &v[i], 4);
    } else {
      const std::uint16_t bits = s == w::Storage::kBF16
                                     ? gufo::quant::FloatToBf16Rne(v[i])
                                     : gufo::quant::FloatToHalfRne(v[i]);
      std::memcpy(out.data() + 2 * i, &bits, 2);
    }
  }
  return out;
}
std::vector<float> Decode(std::span<const std::uint8_t> bytes, w::Storage s) {
  std::vector<float> out(bytes.size() / Bytes(s));
  for (std::size_t i = 0; i < out.size(); ++i) {
    if (s == w::Storage::kF32) {
      std::memcpy(&out[i], bytes.data() + 4 * i, 4);
    } else {
      std::uint16_t bits;
      std::memcpy(&bits, bytes.data() + 2 * i, 2);
      out[i] = s == w::Storage::kBF16 ? gufo::quant::Bf16ToFloat(bits)
                                      : w::HalfToFloat(bits);
    }
  }
  return out;
}

struct Case {
  std::size_t rows, streams, width;
  w::Storage storage;
  std::string Label() const {
    return std::to_string(rows) + "x" + std::to_string(streams) + "x" +
           std::to_string(width) + " " + Name(storage);
  }
};

struct Logits {
  std::vector<float> read, write, retention;
};

Logits RandomLogits(std::size_t streams, std::mt19937& rng) {
  std::normal_distribution<float> d(0.F, 1.5F);
  Logits l;
  for (std::size_t s = 0; s < streams; ++s) {
    l.read.push_back(d(rng));
    l.write.push_back(d(rng));
    l.retention.push_back(d(rng));
  }
  return l;
}

std::vector<float> RandomStreams(const Case& c, std::mt19937& rng) {
  std::normal_distribution<float> d(0.F, 1.F);
  std::vector<float> v(c.rows * c.streams * c.width);
  for (auto& x : v)
    x = w::Round(c.storage, d(rng));
  return v;
}

w::Row RowOf(const Case& c, std::span<const float> all, std::size_t t) {
  const auto n = c.streams * c.width;
  return {c.streams, c.width,
          std::vector<float>(all.begin() + t * n, all.begin() + (t + 1) * n)};
}

std::size_t failures = 0;
void Expect(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    if (failures <= 20)
      std::cerr << "FAIL: " << what << "\n";
  }
}

void CheckRead(const Case& c, std::mt19937& rng) {
  const auto logits = RandomLogits(c.streams, rng);
  const auto coeff = WideCoefficients::Reader(logits.read);
  std::normal_distribution<float> d(1.F, 0.25F);
  std::vector<float> weight(c.width);
  for (auto& x : weight)
    x = d(rng);
  const auto host = RandomStreams(c, rng);
  const auto bytes = Encode(host, c.storage);
  Device streams(bytes.size()), read(c.streams * 4), norm(c.width * 4),
      f32(c.rows * c.width * 4),
      half(gufo::hip::HalfFragmentBytes(c.rows, c.width)),
      q8(gufo::hip::Q8ActTiledBytes(c.rows, c.width) +
         gufo::hip::Q8ActSumBytes(c.rows, c.width));
  streams.Put(bytes.data(), bytes.size());
  read.Put(coeff.Read().data(), c.streams * 4);
  norm.Put(weight.data(), c.width * 4);
  const auto view =
      r::WideStreams::Packed(streams.As<void>(), Type(c.storage),
                             static_cast<std::uint32_t>(c.streams),
                             static_cast<std::uint32_t>(c.width));
  constexpr float kEps = 1e-5F;

  std::vector<std::vector<double>> expected;
  for (std::size_t t = 0; t < c.rows; ++t)
    expected.push_back(w::Read(RowOf(c, host, t), logits.read, weight, kEps));

  const auto check_f32 = [&](const std::string& what) {
    const auto got = f32.Get<float>(c.rows * c.width);
    double worst = 0;
    for (std::size_t t = 0; t < c.rows; ++t)
      for (std::size_t i = 0; i < c.width; ++i) {
        const double ref = expected[t][i];
        const double err = std::abs(got[t * c.width + i] - ref);
        worst = std::max(worst, err / (std::abs(ref) * 0x1p-7 + 1e-5));
      }
    Expect(worst <= 1.01, c.Label() + " " + what + " F32 read, worst " +
                              std::to_string(worst) + " of its bound");
    return got;
  };

  // F32 with row-major FP16: the register-held and streaming norm forms.
  for (bool with_half : {false, true}) {
    r::WideReadOutput out{f32.As<float>(), 0,
                          with_half ? half.As<void>() : nullptr,
                          gufo::hip::HalfLayout::kRowMajor, nullptr};
    r::LaunchWideRead(view, read.As<float>(), norm.As<float>(), kEps, c.rows,
                      out, nullptr);
    CheckHip(hipDeviceSynchronize(), "wide read");
    const auto got = check_f32(with_half ? "with FP16" : "alone");
    if (!with_half)
      continue;
    const auto h = half.Get<std::uint16_t>(c.rows * c.width);
    bool ok = true;
    for (std::size_t i = 0; i < h.size(); ++i)
      ok &= std::abs(w::HalfToFloat(h[i]) - got[i]) <=
            std::abs(got[i]) * 0x1p-11 + 1e-7;
    Expect(ok, c.Label() + " row-major FP16 read");
  }

  // F32, fragment-major FP16 and tiled Q8_1 in one launch.
  if (!r::WideReadQ8(static_cast<unsigned>(c.width)))
    return;
  r::WideReadOutput out{f32.As<float>(), 0, half.As<void>(),
                        gufo::hip::HalfLayout::kFragments, q8.As<void>()};
  r::LaunchWideRead(view, read.As<float>(), norm.As<float>(), kEps, c.rows, out,
                    nullptr);
  CheckHip(hipDeviceSynchronize(), "wide read Q8");
  const auto got = check_f32("with Q8");
  const auto h = half.Get<std::uint16_t>(
      gufo::hip::HalfFragmentBytes(c.rows, c.width) / 2);
  bool half_ok = true;
  for (std::size_t t = 0; t < c.rows; ++t)
    for (std::size_t i = 0; i < c.width; ++i) {
      const float v = got[t * c.width + i];
      half_ok &= std::abs(w::HalfToFloat(
                              h[gufo::hip::HalfFragmentOffset(t, i, c.width)]) -
                          v) <= std::abs(v) * 0x1p-11 + 1e-7;
    }
  Expect(half_ok, c.Label() + " fragment-major FP16 read");
  const auto packed =
      q8.Get<std::uint8_t>(gufo::hip::Q8ActTiledBytes(c.rows, c.width) +
                           gufo::hip::Q8ActSumBytes(c.rows, c.width));
  const auto blocks = c.width / 32;
  const float* sums =
      gufo::hip::Q8ActSumSidecar(packed.data(), c.rows, c.width);
  bool q8_ok = true;
  for (std::size_t t = 0; t < c.rows; ++t)
    for (std::size_t b = 0; b < blocks; ++b) {
      const auto tt = t / gufo::hip::kQ8ActTileTokens;
      const auto tl = t % gufo::hip::kQ8ActTileTokens;
      const auto* tile = gufo::hip::Q8ActTile(packed.data(), blocks, tt, b);
      float scale;
      std::memcpy(&scale, tile + gufo::hip::kQ8ActScaleOffset + tl * 4, 4);
      int codes = 0;
      for (std::size_t lane = 0; lane < 32; ++lane) {
        const int q = tile[(lane >> 4) * 256 + tl * 16 + (lane & 15)];
        codes += q;
        const float v = got[t * c.width + b * 32 + lane];
        q8_ok &= std::abs(q * scale - v) <= 0.5F * scale * 1.001F + 1e-7F;
      }
      const float sum =
          sums[(tt * blocks + b) * gufo::hip::kQ8ActTileTokens + tl];
      q8_ok &= std::abs(sum - scale * static_cast<float>(codes)) <=
               1e-6F * std::max(1.F, std::abs(sum));
    }
  Expect(q8_ok, c.Label() + " Q8_1 read");
}

void CheckWrite(const Case& c, bool extra, std::mt19937& rng) {
  const auto logits = RandomLogits(c.streams, rng);
  constexpr float kMaxForget = 0.1F;
  const auto coeff = WideCoefficients::Connection(logits.read, logits.write,
                                                  logits.retention, kMaxForget);
  auto host = RandomStreams(c, rng);
  std::normal_distribution<float> d(0.F, 2.F);
  // Updates with a row stride wider than the row.
  const std::size_t stride = c.width + 7;
  std::vector<float> update(c.rows * stride), second(c.rows * stride);
  for (auto& x : update)
    x = d(rng);
  for (auto& x : second)
    x = d(rng);
  const auto bytes = Encode(host, c.storage);
  Device streams(bytes.size()), decay(c.streams * 4), gain(c.streams * 4),
      u(update.size() * 4), u2(second.size() * 4);
  streams.Put(bytes.data(), bytes.size());
  decay.Put(coeff.Decay().data(), c.streams * 4);
  gain.Put(coeff.Gain().data(), c.streams * 4);
  u.Put(update.data(), update.size() * 4);
  u2.Put(second.data(), second.size() * 4);
  r::LaunchWideWrite(
      r::WideStreams::Packed(streams.As<void>(), Type(c.storage),
                             static_cast<std::uint32_t>(c.streams),
                             static_cast<std::uint32_t>(c.width)),
      decay.As<float>(), gain.As<float>(), u.As<float>(), stride,
      extra ? u2.As<float>() : nullptr, stride, c.rows, nullptr);
  CheckHip(hipDeviceSynchronize(), "wide write");
  const auto got = Decode(streams.Get<std::uint8_t>(bytes.size()), c.storage);
  // One unit in the last place relative to the value: at most 2^-7 (BF16),
  // 2^-10 (FP16) and 2^-23 (F32).
  const double ulp = c.storage == w::Storage::kBF16  ? 0x1p-7
                     : c.storage == w::Storage::kF16 ? 0x1p-10
                                                     : 0x1p-23;
  double worst = 0;
  for (std::size_t t = 0; t < c.rows; ++t) {
    auto row = RowOf(c, host, t);
    std::vector<double> ut(c.width);
    for (std::size_t i = 0; i < c.width; ++i)
      ut[i] = double{update[t * stride + i]} +
              (extra ? double{second[t * stride + i]} : 0.0);
    w::Write(row, logits.retention, logits.write, kMaxForget, ut, c.storage);
    for (std::size_t i = 0; i < row.values.size(); ++i) {
      const double ref = row.values[i];
      const double err = std::abs(got[t * row.values.size() + i] - ref);
      worst = std::max(worst, err / (std::abs(ref) * ulp * 1.01 + 1e-5));
    }
  }
  Expect(worst <= 1.0, c.Label() + (extra ? " two-term" : " one-term") +
                           " write, worst " + std::to_string(worst) +
                           " of its bound");
}

void CheckShapes() {
  const auto view =
      r::WideStreams::Packed(nullptr, r::StreamType::kBF16, 3, 1000);
  bool refused = false;
  try {
    r::LaunchWideRead(view, nullptr, nullptr, 1e-5F, 1,
                      {nullptr, 0, nullptr, gufo::hip::HalfLayout::kRowMajor,
                       reinterpret_cast<void*>(16)},
                      nullptr);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Expect(refused, "Q8 read of a width without whole blocks");
}

void CheckStreamMean() {
  constexpr std::size_t rows = 9;
  for (unsigned streams : {3, 4})
    for (unsigned width : {63, 2560}) {
      const std::size_t stride = 5 * width;
      std::vector<float> input(rows * streams * width);
      std::vector<float> expected(rows * stride, -777.0F);
      Device in(input.size() * sizeof(float)),
          out(expected.size() * sizeof(float));
      out.Put(expected.data(), expected.size() * sizeof(float));
      for (std::size_t i = 0; i < input.size(); ++i)
        input[i] = static_cast<float>(static_cast<int>(i % 257) - 128);
      for (std::size_t row = 0; row < rows; ++row)
        for (unsigned col = 0; col < width; ++col) {
          float sum = 0;
          for (unsigned stream = 0; stream < streams; ++stream)
            sum += input[(row * streams + stream) * width + col];
          expected[row * stride + 2 * width + col] = sum / streams;
        }
      in.Put(input.data(), input.size() * sizeof(float));
      r::LaunchStreamMean(in.As<float>(), out.As<float>() + 2 * width, rows,
                          streams, width, stride, nullptr);
      const auto actual = out.Get<float>(expected.size());
      for (std::size_t i = 0; i < expected.size(); ++i)
        if (!(std::abs(actual[i] - expected[i]) < 1e-5F))
          throw std::runtime_error("stream mean or adjacent tap mismatch");
    }
}
}  // namespace

int main() {
  try {
    std::mt19937 rng(20261218);
    CheckShapes();
    CheckStreamMean();
    for (std::size_t rows : {1, 8, 9, 33, 4096})
      for (std::size_t streams : {3, 4})
        for (std::size_t width : {3072, 1000})
          for (auto storage :
               {w::Storage::kBF16, w::Storage::kF16, w::Storage::kF32}) {
            // The largest shape runs in the definition's BF16 storage only.
            if (rows == 4096 && storage != w::Storage::kBF16)
              continue;
            const Case c{rows, streams, width, storage};
            CheckRead(c, rng);
            for (bool extra : {false, true})
              CheckWrite(c, extra, rng);
          }
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
  if (failures) {
    std::cerr << failures << " failures\n";
    return 1;
  }
  std::cout << "wide residual ops: ok\n";
  return 0;
}
