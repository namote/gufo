// Latent shortcut MoE kernels against the definition oracles
// (latent_moe_reference.hpp): the router rule (sigmoid + score bias,
// renormalized and scaled, ties; the softmax default at a Qwen shape) in
// RouterTopK, RouterTopKTiles and RouterFused; the clamped squared ReLU;
// MXFP4 routed experts in both nibble orders through the decode tile GEMV
// (RoutedMxfp4Tiles) and the prefill F16 WMMA tiles (ProjectHalfTiles), at
// NemoChonk's expert shapes (768 -> 4096 -> 768) and a ragged one, with hit
// and empty experts over 1, 8, 9, 33 and 512 token rows; and the routed
// epilogue at the latent width without a shared term.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "src/core/quant/mxfp4.hpp"
#include "src/kernels/rocm/activation/squared_relu.hpp"
#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/kernels/rocm/moe/group.hpp"
#include "src/kernels/rocm/moe/half.hpp"
#include "src/kernels/rocm/moe/mxfp4.hpp"
#include "src/kernels/rocm/moe/route.hpp"
#include "tests/kernels/latent_moe_reference.hpp"

namespace {
namespace moe = gufo::hip::moe;
namespace quant = gufo::quant;
using namespace gufo::tests::latent_moe;

void CheckHip(hipError_t error, const std::string& what) {
  if (error != hipSuccess)
    throw std::runtime_error(what + ": " + hipGetErrorString(error));
}
void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

template<typename T>
class Buffer {
public:
  explicit Buffer(std::size_t count) : count_(std::max<std::size_t>(count, 1)) {
    CheckHip(hipMalloc(&data_, count_ * sizeof(T)), "hipMalloc");
    CheckHip(hipMemset(data_, 0, count_ * sizeof(T)), "hipMemset");
  }
  explicit Buffer(std::span<const T> host) : Buffer(host.size()) { Put(host); }
  ~Buffer() { (void)hipFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  T* get() const { return static_cast<T*>(data_); }
  void Put(std::span<const T> host) {
    if (host.size() > count_)
      throw std::runtime_error("upload exceeds buffer");
    CheckHip(
        hipMemcpy(data_, host.data(), host.size_bytes(), hipMemcpyHostToDevice),
        "upload");
  }
  std::vector<T> Get(std::size_t count) const {
    CheckHip(hipDeviceSynchronize(), "sync");
    std::vector<T> host(count);
    CheckHip(
        hipMemcpy(host.data(), data_, count * sizeof(T), hipMemcpyDeviceToHost),
        "download");
    return host;
  }

private:
  void* data_{};
  std::size_t count_;
};

// ---------------------------------------------------------------- router

void CompareRoute(const Route& want, std::span<const int> ids,
                  std::span<const float> weights, const std::string& what) {
  for (std::size_t i = 0; i < want.ids.size(); ++i) {
    if (ids[i] != want.ids[i])
      throw std::runtime_error(what + ": expert " + std::to_string(i) +
                               " got " + std::to_string(ids[i]) + " want " +
                               std::to_string(want.ids[i]));
    if (!(std::abs(weights[i] - want.weights[i]) <=
          2e-6F * std::max(1.F, std::abs(want.weights[i]))))
      throw std::runtime_error(what + ": weight " + std::to_string(i));
  }
}

// Distinct logits on a 1/64 grid (no near-tied keys) and a bias on a
// 1/1024 grid.
std::vector<float> GridLogits(unsigned rows, unsigned experts,
                              std::mt19937& rng) {
  std::vector<float> out(std::size_t(rows) * experts);
  std::vector<int> order(experts);
  for (unsigned r = 0; r < rows; ++r) {
    for (unsigned e = 0; e < experts; ++e)
      order[e] = int(e);
    std::shuffle(order.begin(), order.end(), rng);
    for (unsigned e = 0; e < experts; ++e)
      out[std::size_t(r) * experts + e] =
          float(order[e] - int(experts) / 2) / 64.F;
  }
  return out;
}

// GridLogits rows redrawn until the used + 1 largest keys (p + bias) are
// 1e-5 apart, so rounding cannot reorder the choices.
std::vector<float> SeparatedLogits(unsigned rows, unsigned experts,
                                   unsigned used, std::span<const float> bias,
                                   std::mt19937& rng) {
  std::vector<float> out;
  for (unsigned r = 0; r < rows; ++r) {
    for (;;) {
      auto row = GridLogits(1, experts, rng);
      std::vector<double> keys(experts);
      for (unsigned e = 0; e < experts; ++e)
        keys[e] = 1 / (1 + std::exp(-double(row[e]))) + bias[e];
      std::sort(keys.begin(), keys.end(), std::greater<>());
      bool separated = true;
      for (unsigned i = 0; i < used; ++i)
        separated &= keys[i] - keys[i + 1] > 1e-5;
      if (separated) {
        out.insert(out.end(), row.begin(), row.end());
        break;
      }
    }
  }
  return out;
}

void CheckRouter() {
  std::mt19937 rng(11);
  constexpr unsigned experts = 512, used = 10;
  std::vector<float> bias(experts);
  for (unsigned e = 0; e < experts; ++e)
    bias[e] = float(int(rng() % 65) - 32) / 1024.F;
  Buffer<float> d_bias{std::span<const float>(bias)};
  const moe::RouterRule rule{moe::RouterScore::kSigmoid, d_bias.get(), true,
                             3.16F};
  for (const unsigned rows : {1U, 8U, 9U, 33U, 512U}) {
    const auto logits = SeparatedLogits(rows, experts, used, bias, rng);
    Buffer<float> d_logits{std::span<const float>(logits)};
    Buffer<int> d_ids(rows * used);
    Buffer<float> d_w(rows * used);
    moe::RouterTopK(d_logits.get(), experts, d_ids.get(), d_w.get(), rows,
                    experts, used, nullptr, rule);
    const auto want = RouteTokens(logits, experts, rows, experts, used,
                                  Score::kSigmoid, bias, true, 3.16F);
    CompareRoute(want, d_ids.Get(rows * used), d_w.Get(rows * used),
                 "sigmoid router rows " + std::to_string(rows));
    if (rows * used <= moe::kWaveTileAssignments) {
      Buffer<moe::RouteTile> tiles(rows * used);
      Buffer<std::uint32_t> count(1), arrivals(1);
      moe::RouterTopKTiles(d_logits.get(), experts, d_ids.get(), d_w.get(),
                           rows, experts, used, tiles.get(), count.get(),
                           arrivals.get(), 8, nullptr, rule);
      CompareRoute(want, d_ids.Get(rows * used), d_w.Get(rows * used),
                   "sigmoid router tiles rows " + std::to_string(rows));
      std::uint32_t assigned = 0;
      for (const auto& t : tiles.Get(count.Get(1)[0]))
        assigned += t.count;
      Require(assigned == rows * used, "router tiles cover every assignment");
    }
  }
  // Ties: equal probabilities rank by the bias, then by the lower expert.
  {
    std::vector<float> logits(experts, 0.5F), tie_bias(experts, 0.F);
    tie_bias[7] = tie_bias[5] = tie_bias[3] = 0.25F;
    Buffer<float> d_logits{std::span<const float>(logits)};
    Buffer<float> d_tie{std::span<const float>(tie_bias)};
    Buffer<int> d_ids(used);
    Buffer<float> d_w(used);
    moe::RouterTopK(d_logits.get(), experts, d_ids.get(), d_w.get(), 1, experts,
                    used, nullptr,
                    {moe::RouterScore::kSigmoid, d_tie.get(), true, 3.16F});
    Require(d_ids.Get(used) == std::vector<int>{3, 5, 7, 0, 1, 2, 4, 6, 8, 9},
            "tied keys go to the lower expert");
    for (float w : d_w.Get(used))
      Require(std::abs(w - 0.316F) < 1e-6F, "tied weights");
    // Unnormalized and unscaled: the weights are the probabilities.
    moe::RouterTopK(d_logits.get(), experts, d_ids.get(), d_w.get(), 1, experts,
                    used, nullptr,
                    {moe::RouterScore::kSigmoid, nullptr, false, 1.F});
    const float p = 1.F / (1.F + std::exp(-0.5F));
    for (float w : d_w.Get(used))
      Require(std::abs(w - p) < 1e-6F, "unnormalized sigmoid weights");
    // Undefined keys select valid experts at weight 0.
    std::vector<float> nan(experts, std::nanf(""));
    d_logits.Put(nan);
    moe::RouterTopK(d_logits.get(), experts, d_ids.get(), d_w.get(), 1, experts,
                    used, nullptr, rule);
    Require(d_ids.Get(used) == std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
            "NaN router row takes the lowest experts");
    for (float w : d_w.Get(used))
      Require(w == 0.F, "NaN router row weights");
  }
  // The fused projection + selection, BF16 router rows.
  {
    constexpr unsigned k = 256;
    std::vector<std::uint16_t> w(std::size_t(experts) * k);
    for (auto& v : w) {
      const float f = float(int(rng() % 201) - 100) / 512.F;
      std::uint32_t bits;
      std::memcpy(&bits, &f, 4);
      v = std::uint16_t(bits >> 16);  // exact: few mantissa bits
    }
    Buffer<std::uint16_t> d_w16{std::span<const std::uint16_t>(w)};
    Buffer<float> d_zero(experts);  // the fused logits may tie: no bias
    const moe::RouterRule fused{moe::RouterScore::kSigmoid, d_zero.get(), true,
                                3.16F};
    Buffer<std::uint8_t> state(moe::RouterFusedStateBytes());
    for (const unsigned rows : {1U, 3U, 8U}) {
      std::vector<float> x(std::size_t(rows) * k);
      for (auto& v : x)
        v = float(int(rng() % 129) - 64) / 128.F;
      Buffer<float> d_x{std::span<const float>(x)};
      Buffer<float> d_logits(rows * experts);
      Buffer<int> d_ids(rows * used);
      Buffer<float> d_wt(rows * used);
      Require(moe::RouterFused(d_w16.get(), moe::WeightType::kBF16, d_x.get(),
                               d_logits.get(), d_ids.get(), d_wt.get(), rows,
                               experts, k, experts, used, state.get(), nullptr,
                               fused),
              "fused router accepts 512 experts top-10");
      const auto logits = d_logits.Get(rows * experts);
      const auto want =
          RouteTokens(logits, experts, rows, experts, used, Score::kSigmoid,
                      std::vector<float>(experts), true, 3.16F);
      CompareRoute(want, d_ids.Get(rows * used), d_wt.Get(rows * used),
                   "fused sigmoid router rows " + std::to_string(rows));
    }
  }
  // The default rule stays the softmax router (Qwen: 256 experts, top 8).
  for (const unsigned rows : {1U, 9U, 33U}) {
    constexpr unsigned n = 256, k = 8;
    const auto logits = GridLogits(rows, n, rng);
    Buffer<float> d_logits{std::span<const float>(logits)};
    Buffer<int> d_ids(rows * k);
    Buffer<float> d_w(rows * k);
    moe::RouterTopK(d_logits.get(), n, d_ids.get(), d_w.get(), rows, n, k,
                    nullptr);
    const auto want =
        RouteTokens(logits, n, rows, n, k, Score::kSoftmax, {}, true, 1.F);
    auto weights = d_w.Get(rows * k);
    const auto ids = d_ids.Get(rows * k);
    Require(ids == want.ids, "softmax router experts");
    RelativeL2<float, float>(weights, want.weights, "softmax router weights",
                             1e-5);
  }
}

// ------------------------------------------------------------ activation

void CheckActivation() {
  constexpr std::size_t rows = 3, width = 4096, stride = 4100;
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> u(-40.F, 40.F);
  std::vector<float> in(rows * stride);
  for (auto& v : in)
    v = u(rng);
  Buffer<float> d_in{std::span<const float>(in)};
  Buffer<float> d_out(rows * width);
  Buffer<__half> d_half(rows * width);
  gufo::hip::activation::ClampedSquaredReluRows(d_in.get(), d_out.get(),
                                                d_half.get(), rows, width,
                                                stride, 16.F, nullptr);
  const auto out = d_out.Get(rows * width);
  const auto half = d_half.Get(rows * width);
  std::vector<double> want(rows * width);
  std::vector<float> half_f(rows * width);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < width; ++c) {
      want[r * width + c] = ClampedReluSquared(in[r * stride + c], 16);
      half_f[r * width + c] = __half2float(half[r * width + c]);
    }
  RelativeL2<float, double>(out, want, "clamped relu^2 F32", 1e-6);
  RelativeL2<float, double>(half_f, want, "clamped relu^2 F16", 1e-3);
  // Packed Q8_1 rows in place of the F32 rows: byte-equal to packing them.
  const auto bytes = gufo::hip::ggml::PackedRowsBytes(rows, width);
  Buffer<std::uint8_t> packed(bytes), want_packed(bytes);
  gufo::hip::activation::ClampedSquaredReluRows(d_in.get(), nullptr, nullptr,
                                                rows, width, stride, 16.F,
                                                nullptr, packed.get());
  if (gufo::hip::ggml::PackRows(d_out.get(), want_packed.get(), rows, width,
                                nullptr) != hipSuccess)
    throw std::runtime_error("pack rows");
  if (packed.Get(bytes) != want_packed.Get(bytes))
    throw std::runtime_error("clamped relu^2 packed rows differ from PackRows");
  std::cout << "clamped relu^2 packed rows: equal to PackRows\n";
}

// ----------------------------------------------------------------- MXFP4

struct Bank {
  std::vector<std::uint8_t> codes, scales;  // stored form
  std::vector<std::uint8_t> resident;
  unsigned rows, cols;
  bool low_even;
  // Expert e's row r, decoded by the oracle from the stored form.
  std::vector<double> Row(int e, unsigned r) const {
    const std::size_t row = std::size_t(e) * rows + r;
    return DecodeMxfp4(std::span(codes).subspan(row * cols / 2, cols / 2),
                       std::span(scales).subspan(row * cols / 32, cols / 32), 1,
                       cols, low_even);
  }
};

Bank MakeBank(unsigned experts, unsigned rows, unsigned cols, bool low_even,
              std::mt19937& rng) {
  Bank b{{}, {}, {}, rows, cols, low_even};
  b.codes.resize(std::size_t(experts) * rows * cols / 2);
  b.scales.resize(std::size_t(experts) * rows * cols / 32);
  for (auto& c : b.codes)
    c = std::uint8_t(rng());
  for (auto& sc : b.scales)
    sc = std::uint8_t(64 + rng() % 63);  // 2^-63 .. 2^-1, as checkpoints
  b.resident.resize(std::size_t(experts) * rows * quant::Mxfp4RowBytes(cols));
  Require(quant::LayMxfp4Rows(b.codes.data(), b.scales.data(),
                              std::size_t(experts) * rows, cols,
                              low_even ? quant::Mxfp4Nibbles::kLowEven
                                       : quant::Mxfp4Nibbles::kHighEven,
                              b.resident.data()),
          "lay MXFP4 bank");
  return b;
}

// Routing with repeated (hit) experts among `live` of `experts`; the rest
// stay empty.
std::vector<int> MakeIds(unsigned tokens, unsigned used, unsigned live,
                         std::mt19937& rng) {
  // A token routes to `used` distinct experts among the `live` ones.
  Require(used <= live, "MakeIds needs at least `used` live experts");
  std::vector<int> ids(std::size_t(tokens) * used);
  for (unsigned t = 0; t < tokens; ++t) {
    std::vector<int> pick(live);
    for (unsigned e = 0; e < live; ++e)
      pick[e] = int(e);
    std::shuffle(pick.begin(), pick.end(), rng);
    for (unsigned s = 0; s < used; ++s)
      ids[t * used + s] = pick[s];
  }
  return ids;
}

std::vector<float> Random(std::size_t n, float scale, std::mt19937& rng) {
  std::uniform_real_distribution<float> u(-scale, scale);
  std::vector<float> v(n);
  for (auto& x : v)
    x = u(rng);
  return v;
}

// out[a] = f(W_ids[a] x[a / divisor]) for the assignments `check`.
std::vector<double> Expected(const Bank& bank, std::span<const int> ids,
                             std::span<const float> x, unsigned divisor,
                             double clamp, std::span<const std::size_t> check) {
  std::vector<double> out;
  const unsigned rows = bank.rows, cols = bank.cols;
  std::vector<double> in(cols);
  for (auto a : check) {
    for (unsigned i = 0; i < cols; ++i)
      in[i] = x[(a / divisor) * cols + i];
    for (unsigned r = 0; r < rows; ++r) {
      const double v = Project(bank.Row(ids[a], r), in, 1, cols)[0];
      out.push_back(clamp > 0 ? ClampedReluSquared(v, clamp) : v);
    }
  }
  return out;
}

template<class T>
std::vector<double> Pick(std::span<const T> all, unsigned rows,
                         std::span<const std::size_t> check) {
  std::vector<double> out;
  for (auto a : check)
    for (unsigned r = 0; r < rows; ++r) {
      if constexpr (std::is_same_v<T, __half>)
        out.push_back(__half2float(all[a * rows + r]));
      else
        out.push_back(all[a * rows + r]);
    }
  return out;
}

std::vector<std::size_t> Checked(std::size_t assignments) {
  std::vector<std::size_t> out;
  const std::size_t step = assignments > 90 ? 37 : 1;
  for (std::size_t a = 0; a < assignments; a += step)
    out.push_back(a);
  return out;
}

struct Shape {
  const char* name;
  unsigned latent, hidden, experts, live;
};

void CheckTiles(const Shape& s, bool low_even, std::mt19937& rng) {
  constexpr unsigned used = 10;
  const bool has_down = moe::Mxfp4RowShape(s.hidden);
  const auto up = MakeBank(s.experts, s.hidden, s.latent, low_even, rng);
  const auto down =
      MakeBank(s.experts, s.latent, has_down ? s.hidden : 256, low_even, rng);
  Buffer<std::uint8_t> d_up{std::span<const std::uint8_t>(up.resident)};
  Buffer<std::uint8_t> d_down{std::span<const std::uint8_t>(down.resident)};
  for (const unsigned tokens : {1U, 8U, 9U, 33U}) {
    const unsigned n = tokens * used;
    const auto ids = MakeIds(tokens, used, s.live, rng);
    const auto z = Random(std::size_t(tokens) * s.latent, 1.F, rng);
    Buffer<int> d_ids{std::span<const int>(ids)};
    Buffer<float> d_z{std::span<const float>(z)};
    Buffer<moe::RouteTile> d_tiles(n);
    Buffer<std::uint32_t> d_count(1);
    const auto check = Checked(n);
    for (const unsigned tile_rows : {1U, 3U, 8U}) {
      if (tokens > 9 && tile_rows != 8)
        continue;
      CheckHip(
          moe::BuildRouteTiles(d_ids.get(), n, d_tiles.get(), d_count.get(),
                               s.experts, tile_rows, nullptr),
          "route tiles");
      const moe::Mxfp4Tiles tiles{d_tiles.get(), d_count.get(), n, tile_rows};
      Buffer<float> d_act(std::size_t(n) * s.hidden);
      Require(moe::RoutedMxfp4Tiles(d_up.get(), d_z.get(), s.latent, used,
                                    tiles, d_act.get(), s.hidden, s.hidden,
                                    s.latent, s.experts, 16.F, nullptr),
              "MXFP4 up tiles");
      const auto act = d_act.Get(std::size_t(n) * s.hidden);
      const std::string what = std::string(s.name) +
                               (low_even ? " low-even" : " high-even") +
                               " rows " + std::to_string(tokens) + " tile " +
                               std::to_string(tile_rows);
      RelativeL2<double, double>(Pick<float>(act, s.hidden, check),
                                 Expected(up, ids, z, used, 16, check),
                                 what + " up", 1e-5);
      if (!has_down)
        continue;
      Buffer<float> d_out(std::size_t(n) * s.latent);
      Require(moe::RoutedMxfp4Tiles(d_down.get(), d_act.get(), s.hidden, 1,
                                    tiles, d_out.get(), s.latent, s.latent,
                                    s.hidden, s.experts, 0.F, nullptr),
              "MXFP4 down tiles");
      RelativeL2<double, double>(
          Pick<float>(d_out.Get(std::size_t(n) * s.latent), s.latent, check),
          Expected(down, ids, act, 1, 0, check), what + " down", 1e-5);
    }
  }
}

void CheckHalfTiles(const Shape& s, bool low_even, std::mt19937& rng) {
  constexpr unsigned used = 10;
  const auto up = MakeBank(s.experts, s.hidden, s.latent, low_even, rng);
  const auto down = MakeBank(s.experts, s.latent, s.hidden, low_even, rng);
  Buffer<std::uint8_t> d_up{std::span<const std::uint8_t>(up.resident)};
  Buffer<std::uint8_t> d_down{std::span<const std::uint8_t>(down.resident)};
  for (const unsigned tokens : {1U, 8U, 9U, 33U, 512U}) {
    const unsigned n = tokens * used;
    const auto ids = MakeIds(tokens, used, s.live, rng);
    auto z = Random(std::size_t(tokens) * s.latent, 1.F, rng);
    std::vector<__half> z_half(z.size());
    for (std::size_t i = 0; i < z.size(); ++i) {
      z_half[i] = __float2half(z[i]);
      z[i] = __half2float(z_half[i]);  // the oracle reads the F16 inputs
    }
    Buffer<int> d_ids{std::span<const int>(ids)};
    Buffer<__half> d_z{std::span<const __half>(z_half)};
    const auto compact = moe::RoutedCompactRows(n, s.experts);
    Buffer<int> bounds(s.experts + 1), rows_slot(compact), rows_token(compact);
    const auto check = Checked(n);
    std::vector<unsigned> heights{moe::HalfTileRows(n, s.experts, false)};
    for (const unsigned h : {16U, 48U, 128U})
      if (std::find(heights.begin(), heights.end(), h) == heights.end())
        heights.push_back(h);
    for (const unsigned height : heights) {
      const unsigned capacity =
          unsigned(moe::BucketCapacity(n, s.experts, height));
      Buffer<moe::Bucket> buckets(capacity);
      Buffer<unsigned> count(1);
      CheckHip(moe::BuildBuckets(
                   d_ids.get(), n, s.experts, height,
                   reinterpret_cast<unsigned*>(bounds.get()), rows_slot.get(),
                   {.tiles = buckets.get(),
                    .size = count.get(),
                    .capacity = capacity},
                   nullptr, nullptr, nullptr, 0, false, used, rows_token.get()),
               "expert buckets");
      const moe::HalfTiles map_up{
          nullptr,  bounds.get(), rows_token.get(), rows_slot.get(),
          capacity, height,       buckets.get(),    count.get()};
      Buffer<__half> d_act(std::size_t(n) * s.hidden);
      Require(moe::ProjectHalfTiles(
                  gufo::core::GgmlType::kMXFP4, d_up.get(), nullptr, d_z.get(),
                  map_up, moe::HalfActivation::SquaredRelu(16.F), nullptr,
                  d_act.get(), s.hidden, s.latent, nullptr),
              "MXFP4 F16 up tiles");
      const auto act = d_act.Get(std::size_t(n) * s.hidden);
      std::vector<float> act_f(act.size());
      for (std::size_t i = 0; i < act.size(); ++i)
        act_f[i] = __half2float(act[i]);
      const std::string what = std::string(s.name) +
                               (low_even ? " low-even" : " high-even") +
                               " F16 rows " + std::to_string(tokens) +
                               " height " + std::to_string(height);
      RelativeL2<double, double>(Pick<__half>(act, s.hidden, check),
                                 Expected(up, ids, z, used, 16, check),
                                 what + " up", 2e-3);
      const moe::HalfTiles map_down{
          nullptr,  bounds.get(), rows_slot.get(), rows_slot.get(),
          capacity, height,       buckets.get(),   count.get()};
      // The 128-row tile writes F16 rows (the wide down projection).
      const bool half_out = height == 128;
      Buffer<float> d_out(std::size_t(n) * s.latent);
      Buffer<__half> d_out_half(std::size_t(n) * s.latent);
      Require(moe::ProjectHalfTiles(gufo::core::GgmlType::kMXFP4, d_down.get(),
                                    nullptr, d_act.get(), map_down, {},
                                    half_out ? nullptr : d_out.get(),
                                    half_out ? d_out_half.get() : nullptr,
                                    s.latent, s.hidden, nullptr),
              "MXFP4 F16 down tiles");
      const auto got =
          half_out ? Pick<__half>(d_out_half.Get(std::size_t(n) * s.latent),
                                  s.latent, check)
                   : Pick<float>(d_out.Get(std::size_t(n) * s.latent), s.latent,
                                 check);
      RelativeL2<double, double>(got, Expected(down, ids, act_f, 1, 0, check),
                                 what + " down", half_out ? 2e-3 : 1e-4);
    }
  }
}

void CheckMxfp4Shapes() {
  std::mt19937 rng(3);
  // A ragged K (not a multiple of 256) and a paired product are refused.
  Buffer<std::uint8_t> any(64);
  Buffer<float> f(64);
  Buffer<moe::RouteTile> tiles(1);
  Buffer<std::uint32_t> count(1);
  Require(!moe::RoutedMxfp4Tiles(any.get(), f.get(), 96, 1,
                                 {tiles.get(), count.get(), 1, 1}, f.get(), 8,
                                 8, 96, 1, 0.F, nullptr),
          "MXFP4 tiles refuse K % 256 != 0");
  // NemoChonk's experts (768 -> 4096 -> 768), and ragged up rows (100
  // channels, a partial row group) whose down K is not a 256 run.
  const Shape shapes[]{{"nemochonk", 768, 4096, 32, 20},
                       {"ragged", 256, 100, 12, 10}};
  for (const auto& s : shapes)
    for (const bool low_even : {true, false}) {
      CheckTiles(s, low_even, rng);
      if (moe::Mxfp4RowShape(s.hidden))
        CheckHalfTiles(s, low_even, rng);
      std::cout << s.name << (low_even ? " low-even" : " high-even")
                << ": ok\n";
    }
}

// --------------------------------------------------------------- epilogue

void CheckLatentEpilogue() {
  constexpr unsigned rows = 9, used = 10, dim = 768;
  std::mt19937 rng(9);
  const auto experts = Random(std::size_t(rows) * used * dim, 2.F, rng);
  const auto weights = Random(std::size_t(rows) * used, 1.F, rng);
  Buffer<float> d_e{std::span<const float>(experts)};
  Buffer<float> d_w{std::span<const float>(weights)};
  Buffer<float> d_out(rows * dim);
  moe::MoeEpilogue(d_e.get(), d_w.get(), nullptr, nullptr, 0, d_out.get(), rows,
                   used, dim, nullptr);
  std::vector<double> want(rows * dim);
  for (unsigned t = 0; t < rows; ++t)
    for (unsigned s = 0; s < used; ++s)
      for (unsigned i = 0; i < dim; ++i)
        want[t * dim + i] += double(weights[t * used + s]) *
                             experts[(std::size_t(t) * used + s) * dim + i];
  RelativeL2<float, double>(d_out.Get(rows * dim), want, "latent routed sum",
                            1e-6);
  std::vector<__half> half(experts.size());
  for (std::size_t i = 0; i < half.size(); ++i)
    half[i] = __float2half(experts[i]);
  Buffer<__half> d_h{std::span<const __half>(half)};
  moe::MoeEpilogueVec4F16(d_h.get(), d_w.get(), nullptr, nullptr, 0,
                          d_out.get(), rows, used, dim, nullptr);
  RelativeL2<float, double>(d_out.Get(rows * dim), want,
                            "latent routed sum from F16 rows", 2e-3);
}

}  // namespace

int main() {
  try {
    CheckRouter();
    std::cout << "router: ok\n";
    CheckActivation();
    std::cout << "clamped relu^2: ok\n";
    CheckMxfp4Shapes();
    CheckLatentEpilogue();
    std::cout << "latent epilogue: ok\n";
  } catch (const std::exception& e) {
    std::cerr << "latent_moe_ops_test: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
