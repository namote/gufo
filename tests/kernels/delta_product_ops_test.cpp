// GatedDeltaNet's kernels (src/kernels/rocm/recurrent/gdn.hip) against the
// scalar definition oracle (delta_product_reference.hpp) for one and three
// delta steps per token, 128 keys with 64 or 128 values, both gate orders:
// token-serial, row-split prefill (square one-step heads; the others check
// its token-serial fallback), fused and separate decode passes, the fused
// alpha/beta projection,
// speculative records with RestoreGdnState / RestoreGdnLayers, chained
// passes with ApplyGdnChains, and the packed batch.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/kernels/rocm/recurrent/gdn.hpp"
#include "tests/kernels/delta_product_reference.hpp"

namespace {
namespace r = gufo::hip::recurrent;
using namespace gufo::tests::delta;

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

/// Mapped pointer table of RollbackRows, each row its own allocation.
struct Rows {
  explicit Rows(std::uint32_t capacity) {
    table.count = capacity;
    CheckHip(hipHostMalloc(reinterpret_cast<void**>(&table.rows),
                           capacity * sizeof(float*), hipHostMallocMapped),
             "rollback rows");
    CheckHip(hipHostGetDevicePointer(reinterpret_cast<void**>(&table.device),
                                     table.rows, 0),
             "mapped rollback rows");
    std::fill_n(table.rows, capacity, nullptr);
  }
  ~Rows() { (void)hipHostFree(table.rows); }
  Rows(const Rows&) = delete;
  Rows& operator=(const Rows&) = delete;
  void Add(std::uint32_t row, std::size_t floats) {
    owned.push_back(std::make_unique<Buffer<float>>(floats));
    table.rows[row] = owned.back()->get();
  }
  r::RollbackRows table{};
  std::vector<std::unique_ptr<Buffer<float>>> owned;
};

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}
std::vector<float> Values(std::size_t count, std::uint32_t seed, float scale) {
  std::vector<float> out(count);
  for (auto& v : out)
    v = scale * (static_cast<float>(Next(&seed) & 0xFFFFU) / 32768.0F - 1.0F);
  return out;
}

/// Worst absolute error over the reference RMS, per `width` group: the same
/// bound as the Qwen GDN checks (1e-3).
void CheckClose(std::span<const float> want, std::span<const float> got,
                std::size_t width, const std::string& what) {
  if (want.size() != got.size())
    throw std::runtime_error(what + ": size");
  double worst = 0;
  for (std::size_t g = 0; g < want.size(); g += width) {
    double ss = 0, err = 0;
    for (std::size_t i = g; i < g + width; ++i) {
      if (!std::isfinite(got[i]))
        throw std::runtime_error(what + ": non-finite");
      ss += double(want[i]) * want[i];
      err = std::max(err, std::abs(double(want[i]) - got[i]));
    }
    const double rms = std::sqrt(ss / static_cast<double>(width));
    worst = std::max(worst, rms > 0 ? err / rms : err);
  }
  if (!(worst <= 1e-3))
    throw std::runtime_error(what + ": worst error / RMS " +
                             std::to_string(worst));
}

struct Form {
  const char* name;
  Heads h;
  Gate gate;
  [[nodiscard]] r::GdnHeads Device() const {
    return {
        h.keys,
        h.values,
        h.steps,
        gate.silu ? r::GateActivation::kSilu : r::GateActivation::kSigmoid,
        gate.gate_first ? r::GateOrder::kGateFirst : r::GateOrder::kNormFirst,
        gate.head_weights,
        static_cast<float>(gate.norm_eps)};
  }
};

constexpr std::uint32_t kMaxTokens = 24;

/// One layer's inputs for kMaxTokens tokens, its weights, and the device
/// copies.
struct Fixture {
  explicit Fixture(const Form& f)
      : form(f),
        heads(f.Device()),
        channels(f.h.Channels()),
        out_floats(f.h.OutFloats()),
        gate_rows(f.h.GateRows()),
        qkv(Values(kMaxTokens * channels, 0x1111U + f.h.steps, 1.0F)),
        z(Values(kMaxTokens * out_floats, 0x2222U, 2.0F)),
        ab(Values(kMaxTokens * gate_rows, 0x3333U, 2.0F)),
        d_qkv(qkv.size()),
        d_z(z.size()),
        d_ab(ab.size()),
        d_conv_w(4 * channels),
        d_a(f.h.v_heads),
        d_dt(f.h.v_heads),
        d_norm(f.gate.head_weights ? out_floats : f.h.values),
        d_conv(3 * channels),
        d_scratch((kMaxTokens + 4) * channels),
        d_qn(kMaxTokens * f.h.k_heads * f.h.keys),
        d_kn(kMaxTokens * f.h.k_heads * f.h.steps * f.h.keys),
        d_raw(kMaxTokens * out_floats),
        d_state(f.h.StateFloats()),
        d_out(kMaxTokens * out_floats) {
    weights.conv = Values(4 * channels, 0x4444U, 0.5F);
    weights.a = Values(f.h.v_heads, 0x5555U, 1.0F);
    for (auto& a : weights.a)
      a = -std::exp(a);
    weights.dt = Values(f.h.v_heads, 0x6666U, 1.0F);
    weights.norm =
        Values(f.gate.head_weights ? out_floats : f.h.values, 0x7777U, 0.5F);
    for (auto& w : weights.norm)
      w += 1.0F;
    start.s = Values(f.h.StateFloats(), 0x8888U, 0.2F);
    start.history = Values(3 * channels, 0x9999U, 1.0F);
    d_qkv.Put(qkv);
    d_z.Put(z);
    d_ab.Put(ab);
    d_conv_w.Put(weights.conv);
    d_a.Put(weights.a);
    d_dt.Put(weights.dt);
    d_norm.Put(weights.norm);
  }
  /// Oracle rows of tokens [first, first + n) from `state`.
  std::vector<float> Reference(std::uint32_t first, std::uint32_t n,
                               State& state) const {
    return Tokens(form.h, weights, form.gate,
                  std::span(qkv).subspan(first * channels), channels,
                  std::span(z).subspan(first * out_floats), out_floats,
                  std::span(ab).subspan(first * gate_rows), n, state);
  }
  void Load(const State& state) {
    d_state.Put(state.s);
    d_conv.Put(state.history);
  }
  /// One GatedDeltaNet pass over tokens [first, first + n).
  bool Pass(std::uint32_t first, std::uint32_t n, bool row_split,
            void* fused_state, r::RollbackRows records = {},
            r::RollbackRows history = {}, r::GdnChain chain = {},
            r::GdnAlphaBeta projection = {}) {
    bool fused = false;
    if (!r::GatedDeltaNet(
            d_qkv.get() + first * channels, channels,
            d_z.get() + first * out_floats, out_floats,
            d_ab.get() + first * gate_rows, d_conv_w.get(), d_a.get(),
            d_dt.get(), d_norm.get(), d_conv.get(), d_scratch.get(), d_qn.get(),
            d_kn.get(), d_raw.get(), d_state.get(), d_out.get(), nullptr,
            records, history, n, form.h.k_heads, form.h.v_heads, heads, 4,
            row_split, false, static_cast<float>(form.gate.eps), nullptr,
            nullptr, {}, 0, nullptr, false, nullptr, r::GdnStateFormat::kFp32,
            fused_state, projection, &fused, chain))
      throw std::runtime_error(std::string(form.name) + ": launch refused");
    CheckHip(hipDeviceSynchronize(), "GatedDeltaNet");
    return fused;
  }
  void Expect(std::span<const float> want_out, const State& want,
              std::uint32_t n, const std::string& what) {
    CheckClose(want_out, d_out.Get(n * out_floats), form.h.values,
               what + " rows");
    CheckClose(want.s, d_state.Get(want.s.size()), form.h.keys,
               what + " state");
    if (d_conv.Get(want.history.size()) != want.history)
      throw std::runtime_error(what + " history");
  }

  Form form;
  r::GdnHeads heads;
  std::size_t channels, out_floats, gate_rows;
  std::vector<float> qkv, z, ab;
  Weights weights;
  State start;
  Buffer<float> d_qkv, d_z, d_ab, d_conv_w, d_a, d_dt, d_norm, d_conv,
      d_scratch, d_qn, d_kn, d_raw, d_state, d_out;
};

/// Whole sequences on the token-serial and row-split routes (only square
/// one-step heads take the row-split tile; the others fall back to the
/// token-serial route), then the same tokens as decode passes of 1..8 rows,
/// fused and separate, and a fused pass projecting its own alpha/beta rows.
void CheckSequences(Fixture& f, void* fused_state) {
  const std::string name = f.form.name;
  for (const bool row_split : {false, true}) {
    State want = f.start;
    const auto rows = f.Reference(0, 19, want);
    f.Load(f.start);
    f.Pass(0, 19, row_split, nullptr);
    f.Expect(rows, want, 19,
             name + (row_split ? " row-split request" : " serial"));
  }
  for (const bool fused : {false, true}) {
    State want = f.start;
    f.Load(f.start);
    std::uint32_t first = 0;
    for (const std::uint32_t n : {1U, 3U, 8U, 2U, 7U, 1U}) {
      const auto rows = f.Reference(first, n, want);
      const bool took = f.Pass(first, n, false, fused ? fused_state : nullptr);
      if (took != fused)
        throw std::runtime_error(name + ": fused decode route " +
                                 (fused ? "not taken" : "taken"));
      f.Expect(rows, want, n,
               name + (fused ? " fused" : " separate") + " decode pass " +
                   std::to_string(first));
      first += n;
    }
  }
  // The fused launch projects (1 + steps) * v_heads alpha/beta rows per
  // token itself; the oracle takes the rows it wrote.
  constexpr std::uint32_t kInputs = 512, n = 4;
  const auto weights = Values(f.gate_rows * kInputs, 0xABCDU, 0.05F);
  const auto x = Values(n * kInputs, 0xBCDEU, 1.0F);
  Buffer<float> d_w(weights.size()), d_x(x.size());
  d_w.Put(weights);
  d_x.Put(x);
  CheckHip(hipMemset(f.d_ab.get(), 0x7F, n * f.gate_rows * sizeof(float)),
           "alpha/beta fill");
  f.Load(f.start);
  if (!f.Pass(
          0, n, false, fused_state, {}, {}, {},
          {d_w.get(), r::WeightType::kF32, d_x.get(), kInputs, f.d_ab.get()}))
    throw std::runtime_error(name + ": projected fused route not taken");
  const auto projected = f.d_ab.Get(n * f.gate_rows);
  for (std::uint32_t t = 0; t < n; ++t)
    for (std::size_t row = 0; row < f.gate_rows; ++row) {
      double acc = 0;
      for (std::uint32_t i = 0; i < kInputs; ++i)
        acc += double(weights[row * kInputs + i]) * x[t * kInputs + i];
      if (std::abs(acc - projected[t * f.gate_rows + row]) > 1e-4)
        throw std::runtime_error(name + ": projected alpha/beta row");
    }
  const auto saved = f.ab;
  std::copy(projected.begin(), projected.end(), f.ab.begin());
  State want = f.start;
  const auto rows = f.Reference(0, n, want);
  f.Expect(rows, want, n, name + " projected fused pass");
  f.ab = saved;
  f.d_ab.Put(f.ab);
}

/// A speculative pass keeps the state and writes per-token records; every
/// kept prefix commits to the oracle's state after that prefix.
void CheckRollback(Fixture& f, void* fused_state) {
  const std::string name = f.form.name;
  constexpr std::uint32_t n = 5;
  for (const bool fused : {false, true}) {
    Rows records(n), history(n);
    for (std::uint32_t t = 0; t + 1 < n; ++t) {
      records.Add(t, r::GdnRollbackRowFloats(t, f.form.h.k_heads,
                                             f.form.h.v_heads, f.heads));
      history.Add(t, 3 * f.channels);
    }
    State base = f.start;
    f.Reference(0, 2, base);
    f.Load(base);
    State want = base;
    const auto rows = f.Reference(2, n, want);
    if (f.Pass(2, n, false, fused ? fused_state : nullptr, records.table,
               history.table) != fused)
      throw std::runtime_error(name + ": speculative fused route mismatch");
    const std::string what = name + (fused ? " fused" : " separate");
    CheckClose(rows, f.d_out.Get(n * f.out_floats), f.form.h.values,
               what + " speculative rows");
    if (f.d_state.Get(base.s.size()) != base.s)
      throw std::runtime_error(what + ": speculative pass stored its state");
    Buffer<float> pinned(base.s.size()), live(base.s.size());
    pinned.Put(base.s);
    for (std::uint32_t keep = 0; keep <= n; ++keep) {
      State prefix = base;
      f.Reference(2, keep, prefix);
      r::RestoreGdnState(live.get(), r::GdnStateFormat::kFp32, records.table,
                         keep, n, f.form.h.k_heads, f.form.h.v_heads, f.heads,
                         nullptr, pinned.get());
      CheckHip(hipDeviceSynchronize(), "RestoreGdnState");
      CheckClose(prefix.s, live.Get(prefix.s.size()), f.form.h.keys,
                 what + " commit of " + std::to_string(keep));
      if (keep > 0 && keep < n &&
          history.owned[keep - 1]->Get(3 * f.channels) != prefix.history)
        throw std::runtime_error(what + " history row " + std::to_string(keep));
    }
    // RestoreGdnLayers commits one layer the same way and copies its
    // history row.
    const std::uint32_t keep = 3;
    State prefix = base;
    f.Reference(2, keep, prefix);
    Buffer<float> conv(3 * f.channels);
    std::vector<r::GdnRestoreLayer> layer{{live.get(), pinned.get(),
                                           records.table, conv.get(),
                                           history.table.rows[keep - 1]}};
    Buffer<r::GdnRestoreLayer> table(1);
    table.Put(layer);
    r::RestoreGdnLayers({table.get(), 1}, r::GdnStateFormat::kFp32, keep, n,
                        f.form.h.k_heads, f.form.h.v_heads, f.heads,
                        3 * f.channels, nullptr);
    CheckHip(hipDeviceSynchronize(), "RestoreGdnLayers");
    CheckClose(prefix.s, live.Get(prefix.s.size()), f.form.h.keys,
               what + " layer commit");
    if (conv.Get(3 * f.channels) != prefix.history)
      throw std::runtime_error(what + " layer history");
  }
}

/// Chained passes leave their records in the ring; the next chained pass
/// replays them, and ApplyGdnChains stores them.
void CheckChain(Fixture& f, void* fused_state) {
  const std::string name = f.form.name;
  const auto record_floats =
      r::GdnRollbackRecordFloats(f.form.h.k_heads, f.form.h.v_heads, f.heads);
  for (const bool fused : {false, true}) {
    const std::string what = name + (fused ? " fused" : " separate");
    Buffer<float> ring(r::kGdnChainSlots * record_floats);
    Buffer<r::GdnChainWords> words(1);
    f.Load(f.start);
    State want = f.start;
    std::uint32_t first = 0, rows = 0;
    for (const std::uint32_t n : {2U, 1U, 3U}) {
      const r::GdnChainWords w{0, rows, 0, 0};
      words.Put(std::span(&w, 1));
      const auto out = f.Reference(first, n, want);
      if (f.Pass(first, n, false, fused ? fused_state : nullptr, {}, {},
                 r::GdnChain{words.get(), ring.get()}) != fused)
        throw std::runtime_error(name + ": chained fused route mismatch");
      CheckClose(out, f.d_out.Get(n * f.out_floats), f.form.h.values,
                 what + " chained rows " + std::to_string(first));
      if (f.d_state.Get(f.start.s.size()) != f.start.s)
        throw std::runtime_error(what + ": chained pass stored its state");
      first += n;
      rows += n;
    }
    const r::GdnChainLayer layer{f.d_state.get(), ring.get()};
    Buffer<r::GdnChainLayer> table(1);
    table.Put(std::span(&layer, 1));
    if (!r::ApplyGdnChains({table.get(), 1}, r::GdnStateFormat::kFp32, 0, rows,
                           0, f.form.h.k_heads, f.form.h.v_heads, f.heads,
                           nullptr))
      throw std::runtime_error(what + ": ApplyGdnChains refused");
    CheckHip(hipDeviceSynchronize(), "ApplyGdnChains");
    CheckClose(want.s, f.d_state.Get(want.s.size()), f.form.h.keys,
               what + " applied chain");
  }
}

/// Two requests of different lengths in one packed launch.
void CheckBatch(Fixture& f) {
  const std::string name = f.form.name;
  const std::uint32_t lengths[2] = {3, 5};
  const auto& h = f.form.h;
  std::vector<std::unique_ptr<Buffer<float>>> owned;
  const auto make = [&](std::size_t n) {
    owned.push_back(std::make_unique<Buffer<float>>(n));
    return owned.back()->get();
  };
  std::vector<r::GdnBatchItem> items;
  State starts[2] = {f.start, f.start};
  f.Reference(0, 4, starts[1]);
  for (int i = 0; i < 2; ++i) {
    const std::uint32_t first = 4 * i, n = lengths[i];
    r::GdnBatchItem item{};
    item.qkv = f.d_qkv.get() + first * f.channels;
    item.z = f.d_z.get() + first * f.out_floats;
    item.alpha_beta = f.d_ab.get() + first * f.gate_rows;
    item.conv_state = make(3 * f.channels);
    item.conv_scratch = make((n + 4) * f.channels);
    item.qn = make(n * h.k_heads * h.keys);
    item.kn = make(n * h.k_heads * h.steps * h.keys);
    item.raw = make(n * f.out_floats);
    item.state = make(h.StateFloats());
    item.out = make(n * f.out_floats);
    item.n_tokens = n;
    CheckHip(hipMemcpy(item.conv_state, starts[i].history.data(),
                       starts[i].history.size() * 4, hipMemcpyHostToDevice),
             "batch history");
    CheckHip(hipMemcpy(item.state, starts[i].s.data(), starts[i].s.size() * 4,
                       hipMemcpyHostToDevice),
             "batch state");
    items.push_back(item);
  }
  Buffer<r::GdnBatchItem> table(2);
  table.Put(items);
  if (!r::GatedDeltaNetBatch(table.get(), 2, 5, 3U, f.channels, f.out_floats,
                             f.d_conv_w.get(), f.d_a.get(), f.d_dt.get(),
                             f.d_norm.get(), h.k_heads, h.v_heads, f.heads,
                             static_cast<float>(f.form.gate.eps), nullptr))
    throw std::runtime_error(name + ": batch launch refused");
  CheckHip(hipDeviceSynchronize(), "GatedDeltaNetBatch");
  for (int i = 0; i < 2; ++i) {
    State want = starts[i];
    const auto rows = f.Reference(4 * i, lengths[i], want);
    std::vector<float> got(rows.size()), state(want.s.size());
    CheckHip(hipMemcpy(got.data(), items[i].out, got.size() * 4,
                       hipMemcpyDeviceToHost),
             "batch rows");
    CheckHip(hipMemcpy(state.data(), items[i].state, state.size() * 4,
                       hipMemcpyDeviceToHost),
             "batch state");
    CheckClose(rows, got, h.values, name + " batch rows");
    CheckClose(want.s, state, h.keys, name + " batch state");
  }
}

}  // namespace

int main() {
  try {
    const Form forms[] = {
        // Qwen's Gated DeltaNet head: sigmoid gate after the shared norm.
        {"gdn 128x128", {2, 4, 128, 128, 1}, {false, false, false, 1e-6, 1e-6}},
        {"gdn 128x64", {2, 4, 128, 64, 1}, {true, true, true, 1e-6, 1e-5}},
        // NemoChonk's Gated DeltaProduct head: three steps, SiLU gate before
        // per-head norm weights.
        {"gdp 128x64", {4, 4, 128, 64, 3}, {true, true, true, 1e-6, 1e-5}},
        {"gdp 128x128", {2, 4, 128, 128, 3}, {false, false, false, 1e-6, 1e-6}},
    };
    Buffer<std::uint8_t> fused_state(r::GdnFusedStateBytes());
    for (const auto& form : forms) {
      Fixture f(form);
      CheckSequences(f, fused_state.get());
      CheckRollback(f, fused_state.get());
      CheckChain(f, fused_state.get());
      CheckBatch(f);
      std::cout << form.name << ": ok\n";
    }
    if (fused_state.Get(r::GdnFusedStateBytes()) !=
        std::vector<std::uint8_t>(r::GdnFusedStateBytes()))
      throw std::runtime_error("fused decode left its counters set");
    // Keys must fill one stripe; values a multiple of 32 up to 128.
    const r::GdnHeads narrow(64), wide(128, 160, 1, r::GateActivation::kSilu,
                                       r::GateOrder::kGateFirst, false, {});
    for (const auto& heads : {narrow, wide}) {
      float* p = nullptr;
      if (r::GatedDeltaNet(p, 0, p, 0, p, p, p, p, p, p, p, p, p, p, p, p,
                           nullptr, {}, {}, 1, 2, 4, heads, 4, false, false,
                           1e-6F, nullptr))
        throw std::runtime_error("GatedDeltaNet accepted an unsupported head");
    }
  } catch (const std::exception& e) {
    std::cerr << "delta_product_ops_test: " << e.what() << '\n';
    return 1;
  }
  std::cout << "delta_product_ops_test: ok\n";
  return 0;
}
