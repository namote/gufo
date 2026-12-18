// The chunked prefill of the gated delta recurrence
// (src/kernels/rocm/recurrent/delta_chunks.hip) against the double oracle
// of the definition (delta_product_reference.hpp), for Qwen's Gated
// DeltaNet head (128 keys, 128 values, one step) and NemoChonk's Gated
// DeltaProduct head (128 keys, 64 values, three steps):
// - LaunchGdnChunks on prepared rows: passes of 1, 7, 63, 64, 65, 2048 and
//   4099 tokens from a non-zero state, weak, mixed and strong decay,
//   checkpoints inside a chunk, at chunk ends and at the pass end, F32 and
//   FP16 state storage; raw rows S q / sqrt(keys) and states;
// - GatedDeltaNet's prefill route (row_split) end to end: convolution,
//   normalization, the recurrence (the chunks for NemoChonk's head,
//   ChunkedDeltaRoute; the row-split tile for Qwen's) and the gated
//   epilogue, with a checkpoint (state and convolution history), and
//   projection-tiled convolved rows whose tile boundaries the route
//   convolves itself.
// The bound is the chunked form's with F16 operands, established on the
// host by delta_chunk_math_test (kChunkBound there): states, worst absolute
// error over the row RMS; raw rows S q / sqrt(keys), worst absolute error
// over |S| |q| / sqrt(keys) (|S| the RMS state row norm after the token),
// because F16 keys and queries do not resolve a nearly cancelling S q.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/kernels/rocm/recurrent/delta_chunks.hpp"
#include "src/kernels/rocm/recurrent/gdn.hpp"
#include "src/kernels/rocm/recurrent/shape.hpp"
#include "tests/kernels/delta_product_reference.hpp"

namespace {
namespace r = gufo::hip::recurrent;
using namespace gufo::tests::delta;

// delta_chunk_math_test's kChunkBound. The gated epilogue is checked on the
// device's own raw rows with the operator tests' 1e-3 (delta_product_ops).
constexpr double kChunkBound = 4e-3;
constexpr double kEpilogueBound = 1e-3;

void CheckHip(hipError_t error, const std::string& what) {
  if (error != hipSuccess)
    throw std::runtime_error(what + ": " + hipGetErrorString(error));
}

template<typename T>
class Buffer {
public:
  explicit Buffer(std::size_t count) : count_(std::max<std::size_t>(count, 1)) {
    CheckHip(hipMalloc(&data_, count_ * sizeof(T)), "hipMalloc");
    CheckHip(hipMemset(data_, 0, count_ * sizeof(T)), "hipMemset");
  }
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

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}
float Uniform(std::uint32_t* state) {
  return static_cast<float>(Next(state) & 0xFFFFU) / 32768.0F - 1.0F;
}
std::vector<float> Values(std::size_t count, std::uint32_t seed, float scale) {
  std::vector<float> out(count);
  for (auto& v : out)
    v = scale * Uniform(&seed);
  return out;
}

double Worst(std::span<const double> want, std::span<const float> got,
             std::size_t width, const std::string& what) {
  if (want.size() != got.size())
    throw std::runtime_error(what + ": size");
  double worst = 0;
  for (std::size_t g = 0; g < want.size(); g += width) {
    double ss = 0, err = 0;
    for (std::size_t i = g; i < g + width; ++i) {
      if (!std::isfinite(got[i]))
        throw std::runtime_error(what + ": non-finite");
      ss += want[i] * want[i];
      err = std::max(err, std::abs(want[i] - got[i]));
    }
    const double rms = std::sqrt(ss / static_cast<double>(width));
    worst = std::max(worst, rms > 1e-30 ? err / rms : err);
  }
  return worst;
}
void Check(std::span<const double> want, std::span<const float> got,
           std::size_t width, double bound, const std::string& what) {
  const double worst = Worst(want, got, width, what);
  if (!(worst <= bound))
    throw std::runtime_error(what + ": worst error / RMS " +
                             std::to_string(worst) + " above " +
                             std::to_string(bound));
}
std::vector<double> Widen(std::span<const float> x) {
  return {x.begin(), x.end()};
}

enum class Decay { kWeak, kMixed, kStrong };
constexpr const char* kDecayNames[] = {"weak", "mixed", "strong"};

/// Prepared rows of one pass in GatedDeltaNet's scratch layouts: normalized
/// queries qn [t][k_heads][keys] and keys kn [t][k_heads][steps][keys], the
/// convolved rows (values at their channel offsets) and the alpha/beta rows.
struct Prepared {
  Heads h;
  std::uint32_t tokens;
  std::vector<float> qn, kn, conv, ab, a, dt;
};

Prepared Prepare(const Heads& h, std::uint32_t tokens, Decay decay,
                 std::uint32_t seed) {
  Prepared p{h, tokens, {}, {}, {}, {}, {}, {}};
  const auto normalized = [&](std::vector<float>& out) {
    std::vector<float> x(h.keys);
    double ss = 0;
    for (auto& e : x) {
      e = Uniform(&seed);
      ss += double(e) * e;
    }
    for (auto e : x)
      out.push_back(static_cast<float>(e / std::sqrt(ss + 1e-6)));
  };
  const std::size_t channels = h.Channels();
  const std::size_t v_base = std::size_t{1 + h.steps} * h.k_heads * h.keys;
  p.conv.assign(std::size_t{tokens} * channels, 0.0F);
  const float center = decay == Decay::kWeak     ? -10.0F
                       : decay == Decay::kStrong ? 10.0F
                                                 : 0.0F;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    for (std::uint32_t kh = 0; kh < h.k_heads; ++kh) {
      normalized(p.qn);
      for (std::uint32_t s = 0; s < h.steps; ++s)
        normalized(p.kn);
    }
    for (std::size_t c = v_base; c < channels; ++c)
      p.conv[t * channels + c] = 2.0F * Uniform(&seed);
    for (std::uint32_t v = 0; v < h.v_heads; ++v)
      p.ab.push_back(center + 2.0F * Uniform(&seed));
    for (std::uint32_t v = 0; v < h.v_heads * h.steps; ++v)
      p.ab.push_back(3.0F * Uniform(&seed));
  }
  for (std::uint32_t v = 0; v < h.v_heads; ++v) {
    p.a.push_back(-std::exp(Uniform(&seed)));
    p.dt.push_back(0.5F * Uniform(&seed));
  }
  return p;
}

struct Recurrence {
  std::vector<double> raw, state, checkpoint;
  std::vector<double> scale;  // [tokens][v_heads]: |S| |q| / sqrt(keys)
};

/// Worst absolute error of raw row (t, head) over scale[t * v_heads + head].
void CheckRows(const Recurrence& want, std::span<const float> got,
               std::size_t values, const std::string& what) {
  if (want.raw.size() != got.size())
    throw std::runtime_error(what + ": size");
  double worst = 0;
  for (std::size_t row = 0; row < want.scale.size(); ++row)
    for (std::size_t i = row * values; i < (row + 1) * values; ++i) {
      if (!std::isfinite(got[i]))
        throw std::runtime_error(what + ": non-finite");
      worst = std::max(worst, std::abs(want.raw[i] - got[i]) / want.scale[row]);
    }
  if (!(worst <= kChunkBound))
    throw std::runtime_error(what + ": worst error / scale " +
                             std::to_string(worst) + " above " +
                             std::to_string(kChunkBound));
}

/// The oracle's recurrence (HeadStep) over the prepared rows.
Recurrence Oracle(const Prepared& p, std::span<const float> start,
                  std::uint32_t checkpoint) {
  const Heads& h = p.h;
  const std::size_t channels = h.Channels();
  const std::size_t v_base = std::size_t{1 + h.steps} * h.k_heads * h.keys;
  const std::size_t head_floats = std::size_t{h.values} * h.keys;
  Recurrence out{std::vector<double>(std::size_t{p.tokens} * h.OutFloats()),
                 Widen(start),
                 {},
                 {}};
  for (std::uint32_t t = 0; t < p.tokens; ++t) {
    for (std::uint32_t head = 0; head < h.v_heads; ++head) {
      const std::uint32_t kh = head % h.k_heads;
      std::vector<std::vector<double>> k, v;
      std::vector<double> beta;
      for (std::uint32_t s = 0; s < h.steps; ++s) {
        const float* key =
            p.kn.data() +
            ((std::size_t{t} * h.k_heads + kh) * h.steps + s) * h.keys;
        k.emplace_back(key, key + h.keys);
        const float* value = p.conv.data() + t * channels + v_base +
                             (std::size_t{head} * h.steps + s) * h.values;
        v.emplace_back(value, value + h.values);
        const double x =
            p.ab[t * h.GateRows() + h.v_heads + head * h.steps + s];
        beta.push_back(1.0 / (1.0 + std::exp(-x)));
      }
      const float* q = p.qn.data() + (std::size_t{t} * h.k_heads + kh) * h.keys;
      const std::vector<double> query(q, q + h.keys);
      const double x =
          double(p.ab[t * h.GateRows() + head]) + double(p.dt[head]);
      const double decay = std::exp(double(p.a[head]) *
                                    (x > 20.0 ? x : std::log1p(std::exp(x))));
      const auto o = HeadStep(
          std::span(out.state).subspan(head * head_floats, head_floats), h.keys,
          h.values, decay, k, v, beta, query);
      std::copy(o.begin(), o.end(),
                out.raw.begin() + t * h.OutFloats() + head * h.values);
      double ss = 0;
      for (std::size_t i = head * head_floats; i < (head + 1) * head_floats;
           ++i)
        ss += out.state[i] * out.state[i];
      out.scale.push_back(std::sqrt(ss / static_cast<double>(head_floats)));
    }
    if (t + 1 == checkpoint)
      out.checkpoint = out.state;
  }
  return out;
}

/// LaunchGdnChunks on prepared rows against the oracle.
void CheckChunks(const char* name, const Heads& h, std::uint32_t tokens,
                 Decay decay, std::uint32_t checkpoint, bool half_state,
                 std::uint32_t seed) {
  const std::string what = std::string(name) + " T=" + std::to_string(tokens) +
                           " " + kDecayNames[static_cast<int>(decay)] +
                           " checkpoint " + std::to_string(checkpoint) +
                           (half_state ? " fp16 state" : "");
  const Prepared p = Prepare(h, tokens, decay, seed);
  auto start = Values(h.StateFloats(), seed ^ 0xABCDU, 0.5F);
  std::vector<__half> start_half;
  if (half_state) {
    // The oracle starts from the stored FP16 values.
    for (auto& s : start) {
      start_half.push_back(__float2half(s));
      s = __half2float(start_half.back());
    }
  }
  const auto want = Oracle(p, start, checkpoint);
  Buffer<float> d_qn(p.qn.size()), d_kn(p.kn.size()), d_conv(p.conv.size()),
      d_ab(p.ab.size()), d_a(p.a.size()), d_dt(p.dt.size()),
      d_raw(std::size_t{tokens} * h.OutFloats());
  Buffer<float> d_state(h.StateFloats()), d_point(h.StateFloats());
  Buffer<__half> h_state(h.StateFloats()), h_point(h.StateFloats());
  d_qn.Put(p.qn);
  d_kn.Put(p.kn);
  d_conv.Put(p.conv);
  d_ab.Put(p.ab);
  d_a.Put(p.a);
  d_dt.Put(p.dt);
  if (half_state)
    h_state.Put(start_half);
  else
    d_state.Put(start);
  void* state = half_state ? static_cast<void*>(h_state.get()) : d_state.get();
  void* point = half_state ? static_cast<void*>(h_point.get()) : d_point.get();
  const r::GdnHeads heads(h.keys, h.values, h.steps,
                          r::GateActivation::kSigmoid, r::GateOrder::kNormFirst,
                          false, {});
  if (!r::LaunchGdnChunks(
          d_conv.get(), d_qn.get(), d_kn.get(), d_ab.get(), d_a.get(),
          d_dt.get(), state,
          half_state ? r::GdnStateFormat::kFp16 : r::GdnStateFormat::kFp32,
          d_raw.get(), tokens, h.k_heads, h.v_heads, heads,
          r::GdnCheckpoint{point, nullptr, checkpoint}, nullptr))
    throw std::runtime_error(what + ": launch refused");
  CheckHip(hipDeviceSynchronize(), what);
  const auto states = [&](void* device) {
    if (!half_state)
      return static_cast<float*>(device) == d_state.get()
                 ? d_state.Get(h.StateFloats())
                 : d_point.Get(h.StateFloats());
    const auto bits = static_cast<__half*>(device) == h_state.get()
                          ? h_state.Get(h.StateFloats())
                          : h_point.Get(h.StateFloats());
    std::vector<float> out;
    for (const auto b : bits)
      out.push_back(__half2float(b));
    return out;
  };
  CheckRows(want, d_raw.Get(want.raw.size()), h.values, what + " rows");
  Check(want.state, states(state), h.keys, kChunkBound, what + " state");
  Check(want.checkpoint, states(point), h.keys, kChunkBound,
        what + " checkpoint");
}

/// GatedDeltaNet's prefill route over `tokens` raw rows against the
/// oracle's whole mixer (Tokens: states and histories; its convolution and
/// normalization feeding Oracle: raw rows; GateHead on the device's raw
/// rows: the gated rows), with a checkpoint after `checkpoint` tokens;
/// `convolved` hands it projection-tiled convolution rows whose
/// tile-boundary rows are wrong.
void CheckRoute(const char* name, const Heads& h, const Gate& gate,
                std::uint32_t tokens, std::uint32_t checkpoint, bool convolved,
                std::uint32_t seed) {
  const std::string what = std::string(name) +
                           " route T=" + std::to_string(tokens) +
                           (convolved ? " convolved" : "");
  const std::size_t channels = h.Channels(), out_floats = h.OutFloats();
  const auto qkv = Values(tokens * channels, seed + 1, 1.0F);
  const auto z = Values(tokens * out_floats, seed + 2, 2.0F);
  const auto ab = Values(tokens * h.GateRows(), seed + 3, 2.0F);
  Weights w;
  w.conv = Values(4 * channels, seed + 4, 0.5F);
  w.a = Values(h.v_heads, seed + 5, 1.0F);
  for (auto& a : w.a)
    a = -std::exp(a);
  w.dt = Values(h.v_heads, seed + 6, 1.0F);
  w.norm = Values(gate.head_weights ? out_floats : h.values, seed + 7, 0.5F);
  for (auto& x : w.norm)
    x += 1.0F;
  State start{Values(h.StateFloats(), seed + 8, 0.2F),
              Values(3 * channels, seed + 9, 1.0F)};
  State point = start;
  Tokens(h, w, gate, qkv, channels, z, out_floats, ab, checkpoint, point);
  State want = start;
  Tokens(h, w, gate, qkv, channels, z, out_floats, ab, tokens, want);
  // The convolved, normalized rows as Token computes them.
  Prepared p{h,  tokens, {},  {}, std::vector<float>(tokens * channels),
             ab, w.a,    w.dt};
  const std::size_t k_base = std::size_t{h.k_heads} * h.keys;
  for (std::uint32_t t = 0; t < tokens; ++t) {
    std::vector<double> y(channels);
    for (std::size_t c = 0; c < channels; ++c) {
      double acc = 0;
      for (std::uint32_t i = 0; i < 4; ++i) {
        const std::uint32_t age = 3 - i;
        acc += double(w.conv[c * 4 + i]) *
               (t >= age ? qkv[(t - age) * channels + c]
                         : start.history[(3 + t - age) * channels + c]);
      }
      y[c] = acc / (1.0 + std::exp(-acc));
      p.conv[t * channels + c] = static_cast<float>(y[c]);
    }
    for (std::uint32_t kh = 0; kh < h.k_heads; ++kh) {
      for (const double x :
           L2Normalized(std::span(y).subspan(kh * h.keys, h.keys), gate.eps))
        p.qn.push_back(static_cast<float>(x));
      for (std::uint32_t s = 0; s < h.steps; ++s)
        for (const double x :
             L2Normalized(std::span(y).subspan(
                              k_base + (kh * h.steps + s) * h.keys, h.keys),
                          gate.eps))
          p.kn.push_back(static_cast<float>(x));
    }
  }
  const auto recurrence = Oracle(p, start.s, 0);

  Buffer<float> d_qkv(qkv.size()), d_z(z.size()), d_ab(ab.size()),
      d_conv_w(w.conv.size()), d_a(w.a.size()), d_dt(w.dt.size()),
      d_norm(w.norm.size()), d_history(3 * channels),
      d_scratch((tokens + 4) * channels), d_qn(tokens * h.k_heads * h.keys),
      d_kn(tokens * h.k_heads * h.steps * h.keys), d_raw(tokens * out_floats),
      d_state(h.StateFloats()), d_out(tokens * out_floats),
      d_point(h.StateFloats()), d_point_history(3 * channels);
  d_qkv.Put(qkv);
  d_z.Put(z);
  d_ab.Put(ab);
  d_conv_w.Put(w.conv);
  d_a.Put(w.a);
  d_dt.Put(w.dt);
  d_norm.Put(w.norm);
  d_history.Put(start.history);
  d_state.Put(start.s);
  if (convolved) {
    // The projection epilogue's rows: each 32-row tile convolved on its
    // own (the first from the history); the rows whose window reaches into
    // the previous tile hold a wrong value for the route to replace.
    std::vector<float> tiled(tokens * channels);
    for (std::uint32_t t = 0; t < tokens; ++t)
      for (std::size_t c = 0; c < channels; ++c) {
        double acc = 0;
        for (std::uint32_t i = 0; i < 4; ++i) {
          const std::uint32_t age = 3 - i;
          const double x = t >= age
                               ? qkv[(t - age) * channels + c]
                               : start.history[(3 + t - age) * channels + c];
          acc += double(w.conv[c * 4 + i]) * x;
        }
        const bool boundary =
            t >= r::kSsmProjectionTileTokens &&
            t % r::kSsmProjectionTileTokens < r::kSsmConvTaps - 1;
        tiled[t * channels + c] =
            boundary ? 1e3F : static_cast<float>(acc / (1.0 + std::exp(-acc)));
      }
    d_scratch.Put(tiled);
  }
  const r::GdnHeads heads(
      h.keys, h.values, h.steps,
      gate.silu ? r::GateActivation::kSilu : r::GateActivation::kSigmoid,
      gate.gate_first ? r::GateOrder::kGateFirst : r::GateOrder::kNormFirst,
      gate.head_weights, static_cast<float>(gate.norm_eps));
  if (r::ChunkedDeltaRoute(h.keys, h.values, h.steps, tokens * h.steps) ==
      r::RowSplitDeltaShape(h.keys, h.values, h.steps))
    throw std::runtime_error(what + ": not the expected prefill route");
  if (!r::GatedDeltaNet(
          d_qkv.get(), channels, d_z.get(), out_floats, d_ab.get(),
          d_conv_w.get(), d_a.get(), d_dt.get(), d_norm.get(), d_history.get(),
          d_scratch.get(), d_qn.get(), d_kn.get(), d_raw.get(), d_state.get(),
          d_out.get(), nullptr, {}, {}, tokens, h.k_heads, h.v_heads, heads, 4,
          true, convolved, static_cast<float>(gate.eps), nullptr, nullptr,
          r::GdnCheckpoint{d_point.get(), d_point_history.get(), checkpoint}))
    throw std::runtime_error(what + ": launch refused");
  CheckHip(hipDeviceSynchronize(), what);
  const auto raw = d_raw.Get(recurrence.raw.size());
  CheckRows(recurrence, raw, h.values, what + " raw rows");
  std::vector<float> gated(raw.size());
  for (std::size_t row = 0; row < raw.size() / h.values; ++row) {
    const std::size_t head = row % h.v_heads, t = row / h.v_heads;
    const std::vector<double> o(raw.begin() + row * h.values,
                                raw.begin() + (row + 1) * h.values);
    GateHead(o,
             std::span(z).subspan(t * out_floats + head * h.values, h.values),
             std::span<const float>(w.norm).subspan(
                 gate.head_weights ? head * h.values : 0, h.values),
             gate, std::span(gated).subspan(row * h.values, h.values));
  }
  Check(Widen(gated), d_out.Get(gated.size()), h.values, kEpilogueBound,
        what + " gated rows");
  Check(Widen(want.s), d_state.Get(want.s.size()), h.keys, kChunkBound,
        what + " state");
  Check(Widen(point.s), d_point.Get(point.s.size()), h.keys, kChunkBound,
        what + " checkpoint state");
  if (d_history.Get(want.history.size()) != want.history)
    throw std::runtime_error(what + " history");
  if (d_point_history.Get(point.history.size()) != point.history)
    throw std::runtime_error(what + " checkpoint history");
}

}  // namespace

int main() {
  try {
    struct Shape {
      const char* name;
      Heads h;
      Gate gate;
    };
    const Shape shapes[] = {
        // Qwen's Gated DeltaNet head (two value heads per key head).
        {"gdn 128x128", {2, 4, 128, 128, 1}, {false, false, false, 1e-6, 1e-6}},
        // NemoChonk's Gated DeltaProduct head.
        {"gdp 128x64", {4, 4, 128, 64, 3}, {true, true, true, 1e-6, 1e-5}},
    };
    std::uint32_t seed = 0xC0DEU;
    for (const auto& shape : shapes) {
      const std::uint32_t n = shape.h.steps;
      for (const std::uint32_t tokens : {1U, 7U, 63U, 64U, 65U, 2048U, 4099U}) {
        // Checkpoints: inside the first chunk, at the end of the first and
        // second chunks' last whole token, the middle and the end.
        std::vector<std::uint32_t> points{tokens};
        for (const std::uint32_t c :
             {tokens / 2, (r::kDeltaChunk - 1) / n + 1, r::kDeltaChunk / n,
              2 * r::kDeltaChunk / n, 5U})
          if (c >= 1 && c < tokens &&
              std::find(points.begin(), points.end(), c) == points.end())
            points.push_back(c);
        for (const int d : {0, 1, 2}) {
          // The long passes run the mixed decay only.
          if (tokens > 65 && d != 1)
            continue;
          for (const auto point : points)
            CheckChunks(shape.name, shape.h, tokens, static_cast<Decay>(d),
                        point, false, ++seed);
        }
        CheckChunks(shape.name, shape.h, tokens, Decay::kMixed, points.back(),
                    true, ++seed);
      }
      for (const std::uint32_t tokens : {200U, 2048U})
        for (const bool convolved : {false, true})
          CheckRoute(shape.name, shape.h, shape.gate, tokens, tokens / 2 + 1,
                     convolved, ++seed);
      std::cout << shape.name << ": ok\n";
    }
    // Keys must fill one stripe and values whole 32-row blocks.
    float* p = nullptr;
    for (const auto& heads :
         {r::GdnHeads(64), r::GdnHeads(128, 48, 1, {}, {}, false, {})})
      if (r::LaunchGdnChunks(p, p, p, p, p, p, p, r::GdnStateFormat::kFp32, p,
                             1, 1, 1, heads, {}, nullptr))
        throw std::runtime_error(
            "LaunchGdnChunks accepted an unsupported head");
  } catch (const std::exception& e) {
    std::cerr << "delta_chunk_ops_test: " << e.what() << '\n';
    return 1;
  }
  std::cout << "delta_chunk_ops_test: ok\n";
  return 0;
}
