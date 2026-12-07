// GPU checks of the multi-LoRA shrink/expand kernels (lora.hpp) and the
// masked additive-abliteration launch, against independent CPU references:
//   - one adapter per target kind's shape (head, square attention,
//     wide FFN) against the merged-weight F32 product W' x,
//   - mixed adapters in one batch (different adapters, scales and none),
//   - stacking two adapters on one session,
//   - the no-adapter path (no launch, bits unchanged),
//   - many rows (several 32-row expand blocks, sessions changing inside a
//     block) and routed experts (per-row expert pairs through LoraRows),
//   - the draft head's column map (prefix + table rows, -1 empty),
//   - AbliterationAddBatchRows bit-identical to one launch per block.
// Build: cmake --build --preset gpu-test --target qwen4exp_lora_ops_test
// Run:   ctest --preset gpu-full -R '^qwen4exp.lora_ops$' --output-on-failure

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/adapt/abliteration.hpp"
#include "src/core/adapt/lora_adapter.hpp"
#include "src/core/adapt/lora_reference.hpp"
#include "src/kernels/rocm/adapt/lora.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace {

namespace q = gufo::models::qwen4exp::rocm;
namespace ka = gufo::kernels::rocm::adapt;
using gufo::adapt::LoraTarget;

int failures = 0;

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
  }
}

template<typename T>
T* Upload(const std::vector<T>& values) {
  T* device = nullptr;
  Check(
      hipMalloc(&device, std::max<std::size_t>(values.size(), 1) * sizeof(T)));
  if (!values.empty())
    Check(hipMemcpy(device, values.data(), values.size() * sizeof(T),
                    hipMemcpyHostToDevice));
  return device;
}

template<typename T>
std::vector<T> Download(const T* device, std::size_t count) {
  std::vector<T> values(count);
  Check(hipMemcpy(values.data(), device, count * sizeof(T),
                  hipMemcpyDeviceToHost));
  return values;
}

// Values exactly representable in F16, so the device and the reference see
// the same adapter.
std::vector<float> HalfValues(std::size_t count, std::mt19937& rng,
                              float range) {
  std::uniform_real_distribution<float> uniform(-range, range);
  std::vector<float> values(count);
  for (auto& v : values)
    v = __half2float(__float2half(uniform(rng)));
  return values;
}

LoraTarget MakeTarget(std::uint32_t rank, std::uint32_t in, std::uint32_t out,
                      float scale, std::mt19937& rng) {
  LoraTarget target;
  target.tensor = "synthetic";
  target.rank = rank;
  target.in = in;
  target.out = out;
  target.scale = scale;
  target.a = HalfValues(std::size_t{rank} * in, rng, 0.25f);
  target.b = HalfValues(std::size_t{out} * rank, rng, 0.25f);
  return target;
}

struct DeviceSlot {
  ka::LoraSlot slot;
  __half* a;
  __half* b;
};

DeviceSlot UploadSlot(const LoraTarget& target) {
  std::vector<__half> a(target.a.size());
  std::vector<__half> b(target.b.size());
  for (std::size_t i = 0; i < a.size(); ++i)
    a[i] = __float2half(target.a[i]);
  for (std::size_t i = 0; i < b.size(); ++i)
    b[i] = __float2half(target.b[i]);
  DeviceSlot device{};
  device.a = Upload(a);
  device.b = Upload(b);
  device.slot = {device.a,   device.b,       target.rank, target.in,
                 target.out, target.experts, target.scale};
  return device;
}

using Words = std::vector<ka::LoraWord>;

Words MakeWords(std::initializer_list<ka::LoraWord> chosen) {
  Words words(std::max<std::size_t>(ka::kDefaultStackStride, chosen.size()),
              {-1, 0.0f});
  std::copy(chosen.begin(), chosen.end(), words.begin());
  return words;
}

// One pass of `rows` rows split into sessions (end rows + words, null words
// for none): y += the stacked deltas, on the device.
std::vector<float> RunPass(const std::vector<DeviceSlot>& slots,
                           const std::vector<std::uint32_t>& ends,
                           const std::vector<const Words*>& words,
                           const std::vector<float>& x, std::uint32_t in,
                           std::vector<float> y, std::uint32_t out,
                           const std::vector<std::int32_t>* map = nullptr,
                           std::uint32_t col_base = 0,
                           const std::vector<std::int32_t>* ids = nullptr,
                           std::uint32_t x_div = 1) {
  const std::uint32_t rows = ends.back();
  std::vector<ka::LoraSlot> table;
  for (const auto& slot : slots)
    table.push_back(slot.slot);
  auto* d_slots = Upload(table);
  unsigned stack = ka::kDefaultStackStride;
  for (const auto* w : words)
    if (w)
      stack = std::max<unsigned>(stack, w->size());
  std::vector<ka::LoraSpan> spans;
  std::vector<ka::LoraWord*> owned;
  for (std::size_t i = 0; i < ends.size(); ++i) {
    ka::LoraWord* device = nullptr;
    if (words[i]) {
      auto padded = *words[i];
      padded.resize(stack, {-1, 0.0f});
      device = Upload(padded);
      owned.push_back(device);
    }
    spans.push_back({ends[i], device});
  }
  auto* d_x = Upload(x);
  const std::uint32_t cols =
      map ? static_cast<std::uint32_t>(map->size()) : out;
  auto* d_y = Upload(y);
  float* d_t = nullptr;
  unsigned rank = 0;
  for (const auto& slot : table)
    rank = std::max(rank, slot.rank);
  const auto stride = ka::LoraTRank(rank);
  Check(hipMalloc(&d_t, std::size_t{rows} * stack * stride * sizeof(float)));
  std::int32_t* d_map = map ? Upload(*map) : nullptr;
  std::int32_t* d_ids = ids ? Upload(*ids) : nullptr;
  const ka::LoraRows row_map{d_ids, x_div, nullptr, nullptr, 0, stack};
  auto* table_spans = Upload(spans);
  const ka::LoraSpans device_spans{table_spans,
                                   static_cast<std::uint32_t>(spans.size())};
  ka::LoraShrink(d_x, in, d_slots, device_spans, d_t, rows, nullptr, row_map,
                 stride);
  ka::LoraExpand(d_y, cols, cols, d_map, col_base, d_slots, device_spans, d_t,
                 rows, nullptr, row_map, stride);
  Check(hipGetLastError());
  Check(hipDeviceSynchronize());
  y = Download(d_y, y.size());
  for (auto* p : owned)
    Check(hipFree(p));
  Check(hipFree(table_spans));
  Check(hipFree(d_slots));
  Check(hipFree(d_x));
  Check(hipFree(d_y));
  Check(hipFree(d_t));
  if (d_map)
    Check(hipFree(d_map));
  if (d_ids)
    Check(hipFree(d_ids));
  return y;
}

bool Close(const std::vector<float>& got, const std::vector<float>& want,
           float tolerance, const std::string& what) {
  double worst = 0;
  std::size_t at = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double error = std::abs(double{got[i]} - want[i]) /
                         std::max(1.0, std::abs(double{want[i]}));
    if (!(error <= worst)) {
      worst = error;
      at = i;
    }
  }
  const bool ok = worst <= tolerance;
  if (!ok)
    std::cerr << what << ": worst relative error " << worst << " at " << at
              << " (got " << got[at] << ", want " << want[at] << ")\n";
  return ok;
}

// A dense target kind: y = W x on the host, the device adds the delta, and
// the sum must match the merged weight W' = W + s B A applied to x.
void MergedKind(const char* kind, std::uint32_t rank, std::uint32_t in,
                std::uint32_t out, std::uint32_t rows, float run_scale,
                std::mt19937& rng) {
  const auto target = MakeTarget(rank, in, out, 24.0f / rank, rng);
  const auto w = HalfValues(std::size_t{out} * in, rng, 0.05f);
  const auto x = HalfValues(std::size_t{rows} * in, rng, 1.0f);
  std::vector<float> base(std::size_t{rows} * out);
  std::vector<float> merged_y(base.size());
  const auto merged = gufo::adapt::MergedWeight(target, run_scale, w);
  for (std::uint32_t r = 0; r < rows; ++r) {
    const std::span row(x.data() + std::size_t{r} * in, in);
    const auto plain = gufo::adapt::MatVec(w, row, out, in);
    const auto adapted = gufo::adapt::MatVec(merged, row, out, in);
    std::copy(plain.begin(), plain.end(), base.begin() + std::size_t{r} * out);
    std::copy(adapted.begin(), adapted.end(),
              merged_y.begin() + std::size_t{r} * out);
  }
  const std::vector<DeviceSlot> slots{UploadSlot(target)};
  const auto words = MakeWords({{0, run_scale}});
  const auto got = RunPass(slots, {rows}, {&words}, x, in, base, out);
  Expect(Close(got, merged_y, 2e-3f, kind),
         std::string("merged-weight match: ") + kind);
}

// Three sessions in one pass: adapter 0 at 1.0, none, adapters 1 and 0
// stacked at 0.5 and -2. Each session's rows match the per-row reference;
// the middle session's rows keep their bits.
void MixedAndStacked(std::mt19937& rng) {
  constexpr std::uint32_t in = 96;
  constexpr std::uint32_t out = 200;
  const auto first = MakeTarget(8, in, out, 1.0f, rng);
  const auto second = MakeTarget(24, in, out, 0.5f, rng);
  const std::vector<DeviceSlot> slots{UploadSlot(first), UploadSlot(second)};
  const std::vector<std::uint32_t> ends{3, 5, 9};
  const auto x = HalfValues(std::size_t{ends.back()} * in, rng, 1.0f);
  const auto y0 = HalfValues(std::size_t{ends.back()} * out, rng, 1.0f);
  const auto session0 = MakeWords({{0, 1.0f}});
  const auto session2 = MakeWords({{1, 0.5f}, {0, -2.0f}});
  const auto got =
      RunPass(slots, ends, {&session0, nullptr, &session2}, x, in, y0, out);
  auto want = y0;
  const auto rows = [&](std::uint32_t begin, std::uint32_t end) {
    return std::pair{std::span(x).subspan(std::size_t{begin} * in,
                                          std::size_t{end - begin} * in),
                     std::span(want).subspan(std::size_t{begin} * out,
                                             std::size_t{end - begin} * out)};
  };
  {
    auto [xs, ys] = rows(0, 3);
    gufo::adapt::LoraDeltaRows(first, 1.0f, xs, ys, 3);
  }
  {
    auto [xs, ys] = rows(5, 9);
    gufo::adapt::LoraDeltaRows(second, 0.5f, xs, ys, 4);
    gufo::adapt::LoraDeltaRows(first, -2.0f, xs, ys, 4);
  }
  Expect(Close(got, want, 2e-3f, "mixed batch"), "mixed adapters and stacking");
  const auto wide = RunPass(slots, {1, 2, 3, 4, 5, 6, 7, 8, 9},
                            {&session0, &session0, &session0, nullptr, nullptr,
                             &session2, &session2, &session2, &session2},
                            x, in, y0, out);
  Expect(Close(wide, want, 2e-3f, "nine spans"),
         "nine spans preserve row selection");
  const auto five = MakeWords({{0, 1}, {1, 0.5f}, {0, -1}, {1, -0.5f}, {0, 1}});
  const auto stack5 = RunPass(slots, {9}, {&five}, x, in, y0, out);
  auto expected = y0;
  gufo::adapt::LoraDeltaRows(first, 1.0f, x, expected, 9);
  Expect(Close(stack5, expected, 2e-3f, "five stacked adapters"),
         "fifth adapter contributes");
  bool untouched = true;
  for (std::size_t i = std::size_t{3} * out; i < std::size_t{5} * out; ++i)
    untouched = untouched && std::bit_cast<std::uint32_t>(got[i]) ==
                                 std::bit_cast<std::uint32_t>(y0[i]);
  Expect(untouched, "a session without adapters keeps its bits in a batch");
}

// No session carries words: nothing launches and y keeps every bit, even
// with the scratch left uninitialised.
void NoAdapter(std::mt19937& rng) {
  constexpr std::uint32_t in = 64;
  constexpr std::uint32_t out = 77;
  const auto target = MakeTarget(4, in, out, 1.0f, rng);
  const std::vector<DeviceSlot> slots{UploadSlot(target)};
  const auto x = HalfValues(std::size_t{4} * in, rng, 1.0f);
  const auto y0 = HalfValues(std::size_t{4} * out, rng, 1.0f);
  const auto none = MakeWords({});
  const auto got = RunPass(slots, {2, 4}, {nullptr, &none}, x, in, y0, out);
  Expect(std::memcmp(got.data(), y0.data(), y0.size() * sizeof(float)) == 0,
         "no-adapter pass leaves the output bit-identical");
}

// The draft head: the first `prefix` columns are token rows 0..prefix-1,
// the table columns map through draft_ids (-1 empty, skipped).
void DraftMap(std::mt19937& rng) {
  constexpr std::uint32_t in = 64;
  constexpr std::uint32_t vocab = 300;
  constexpr std::uint32_t prefix = 40;
  const auto target = MakeTarget(16, in, vocab, 1.5f, rng);
  const std::vector<DeviceSlot> slots{UploadSlot(target)};
  const std::vector<std::int32_t> ids{250, -1, 41, 299, -1, 100};
  const std::uint32_t cols = prefix + static_cast<std::uint32_t>(ids.size());
  const auto x = HalfValues(std::size_t{2} * in, rng, 1.0f);
  std::vector<float> full(std::size_t{2} * vocab, 0.0f);
  gufo::adapt::LoraDeltaRows(target, 0.75f, x, full, 2);
  const auto y0 = HalfValues(std::size_t{2} * cols, rng, 1.0f);
  // The prefix and the table are two expands over the same t, as
  // Executor::DraftHeadLora runs them: here one expand with an explicit map
  // covering both.
  std::vector<std::int32_t> map(cols);
  for (std::uint32_t c = 0; c < prefix; ++c)
    map[c] = static_cast<std::int32_t>(c);
  std::copy(ids.begin(), ids.end(), map.begin() + prefix);
  const auto words = MakeWords({{0, 0.75f}});
  const auto got = RunPass(slots, {2}, {&words}, x, in, y0, vocab, &map);
  auto want = y0;
  for (std::uint32_t r = 0; r < 2; ++r)
    for (std::uint32_t c = 0; c < cols; ++c)
      if (map[c] >= 0)
        want[std::size_t{r} * cols + c] +=
            full[std::size_t{r} * vocab + static_cast<std::uint32_t>(map[c])];
  Expect(Close(got, want, 2e-3f, "draft map"), "draft-head column map");
  bool empty_kept = true;
  for (std::uint32_t r = 0; r < 2; ++r)
    for (std::uint32_t c = 0; c < cols; ++c)
      if (map[c] < 0)
        empty_kept = empty_kept && got[std::size_t{r} * cols + c] ==
                                       y0[std::size_t{r} * cols + c];
  Expect(empty_kept, "empty draft rows stay unchanged");
}

// The masked additive launch matches one AbliterateBatchRows launch per
// block bit for bit, writer and residual sites, mixed masks across spans.
void MaskedAdds(std::mt19937& rng) {
  namespace adapt = gufo::adapt;
  constexpr std::uint32_t layers = 3;
  constexpr std::uint32_t hidden = 512;
  constexpr std::uint32_t streams = 4;
  constexpr std::uint32_t tokens = 6;
  const std::size_t block = adapt::AbliterationWeightedWords(layers);
  // Three additive blocks: direction rows 0.. stride 1, 3.. stride 2, 9..
  // stride 1 (layer L adds row first + L * stride).
  const std::array<std::uint32_t, 3> first{0, 3, 9};
  const std::array<std::uint32_t, 3> stride{1, 2, 1};
  std::vector<float> settings(3 * block, 0.0f);
  std::uniform_real_distribution<float> strength(-2.0f, 2.0f);
  for (std::size_t a = 0; a < 3; ++a) {
    settings[a * block] = std::bit_cast<float>(
        first[a] | (stride[a] - 1) << adapt::kAbliterationCountShift |
        adapt::kAbliterationAddBit);
    for (std::size_t w = 1; w < block; ++w)
      settings[a * block + w] = (w % 5 == 0) ? 0.0f : strength(rng);
  }
  const auto directions = HalfValues(std::size_t{12} * hidden, rng, 0.1f);
  auto* d_settings = Upload(settings);
  auto* d_directions = Upload(directions);
  const std::array<std::uint32_t, 3> ends{2, 3, 6};
  const std::array<std::uint32_t, 3> masks{0b101, 0, 0b111};
  for (const bool residual : {false, true})
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
      const std::uint32_t rows_per = residual ? streams : 1;
      const auto point = residual     ? adapt::AbliterationPoint::kResidual
                         : layer == 1 ? adapt::AbliterationPoint::kMlp
                                      : adapt::AbliterationPoint::kAttention;
      const auto y0 =
          HalfValues(std::size_t{tokens} * rows_per * hidden, rng, 1.0f);
      auto* d_masked = Upload(y0);
      auto* d_each = Upload(y0);
      std::vector<q::AbliterationAddSpan> add;
      for (std::size_t i = 0; i < ends.size(); ++i)
        add.push_back({ends[i], masks[i] ? d_settings : nullptr, masks[i]});
      q::AbliterationAddBatchRows(d_masked, d_directions, add, layer, point,
                                  layers, tokens, hidden, rows_per, nullptr);
      for (std::uint32_t a = 0; a < 3; ++a) {
        std::vector<q::AbliterationSpan> spans;
        for (std::size_t i = 0; i < ends.size(); ++i)
          spans.push_back(
              {ends[i], masks[i] >> a & 1U ? d_settings + a * block : nullptr});
        if (residual)
          q::AbliterateResidualBatchRows(d_each, d_directions, spans, layer,
                                         layers, tokens, hidden, streams,
                                         nullptr);
        else
          q::AbliterateBatchRows(d_each, d_directions, spans, layer,
                                 point == adapt::AbliterationPoint::kMlp,
                                 layers, tokens, hidden, nullptr);
      }
      Check(hipDeviceSynchronize());
      const auto masked = Download(d_masked, y0.size());
      const auto each = Download(d_each, y0.size());
      Expect(std::memcmp(masked.data(), each.data(),
                         masked.size() * sizeof(float)) == 0,
             std::string("masked adds bit-identical, ") +
                 (residual ? "residual" : "writer") + " layer " +
                 std::to_string(layer));
      Check(hipFree(d_masked));
      Check(hipFree(d_each));
    }
  Check(hipFree(d_settings));
  Check(hipFree(d_directions));
}

// Several 32-row expand blocks: one long uniform session (the register
// path), then sessions that change inside a block (the per-row path),
// including a session without adapters between them.
void ManyRows(std::mt19937& rng) {
  constexpr std::uint32_t in = 128;
  constexpr std::uint32_t out = 300;
  const auto first = MakeTarget(16, in, out, 1.0f, rng);
  const auto second = MakeTarget(40, in, out, 0.25f, rng);
  const std::vector<DeviceSlot> slots{UploadSlot(first), UploadSlot(second)};
  const std::vector<std::uint32_t> ends{96, 101, 107, 140, 203};
  const auto x = HalfValues(std::size_t{ends.back()} * in, rng, 1.0f);
  const auto y0 = HalfValues(std::size_t{ends.back()} * out, rng, 1.0f);
  const auto a = MakeWords({{0, 1.0f}});
  const auto b = MakeWords({{1, -1.5f}, {0, 0.5f}});
  const std::vector<const Words*> words{&a, &b, nullptr, &a, &b};
  const auto got = RunPass(slots, ends, words, x, in, y0, out);
  auto want = y0;
  std::uint32_t begin = 0;
  for (std::size_t s = 0; s < ends.size(); ++s) {
    const auto n = ends[s] - begin;
    const auto xs =
        std::span(x).subspan(std::size_t{begin} * in, std::size_t{n} * in);
    const auto ys =
        std::span(want).subspan(std::size_t{begin} * out, std::size_t{n} * out);
    if (words[s] == &a) {
      gufo::adapt::LoraDeltaRows(first, 1.0f, xs, ys, n);
    } else if (words[s] == &b) {
      gufo::adapt::LoraDeltaRows(second, -1.5f, xs, ys, n);
      gufo::adapt::LoraDeltaRows(first, 0.5f, xs, ys, n);
    }
    begin = ends[s];
  }
  Expect(Close(got, want, 2e-3f, "many rows"), "many rows across blocks");
  bool untouched = true;
  for (std::size_t i = std::size_t{101} * out; i < std::size_t{107} * out; ++i)
    untouched = untouched && std::bit_cast<std::uint32_t>(got[i]) ==
                                 std::bit_cast<std::uint32_t>(y0[i]);
  Expect(untouched, "an unadapted session between blocks keeps its bits");
}

LoraTarget ExpertTarget(std::uint32_t rank, std::uint32_t in, std::uint32_t out,
                        std::uint32_t experts, float scale, std::mt19937& rng) {
  auto t = MakeTarget(rank, in, out, scale, rng);
  t.experts = experts;
  t.a = HalfValues(std::size_t{experts} * rank * in, rng, 0.25f);
  t.b = HalfValues(std::size_t{experts} * out * rank, rng, 0.25f);
  return t;
}

// Two expert projections share a strided token row. Ragged K crosses a
// split, per-projection session words differ, and invalid ids skip both.
void GroupedDecode(std::mt19937& rng, std::uint32_t compute_units) {
  constexpr unsigned in = 1031, ldx = in + 11, out = 43, used = 2, rows = 4;
  const auto gate = ExpertTarget(7, in, out, 3, 0.75f, rng);
  const auto up = ExpertTarget(9, in, out, 3, 0.5f, rng);
  const auto g = UploadSlot(gate), u = UploadSlot(up);
  const auto first = MakeWords({{0, -0.5f}, {1, 0.75f}});
  const auto second = MakeWords({{1, 2.0f}});
  auto* w0 = Upload(std::vector<ka::LoraWord>(first.begin(), first.end()));
  auto* w1 = Upload(std::vector<ka::LoraWord>(second.begin(), second.end()));
  const auto x = HalfValues(ldx + in, rng, 1.0f);
  const auto base = HalfValues(rows * out, rng, 1.0f);
  const std::vector<std::int32_t> ids{1, 2, -1, 0};
  auto* dx = Upload(x);
  auto* di = Upload(ids);
  auto* dg = Upload(base);
  auto* du = Upload(std::vector<__half>(base.begin(), base.end()));
  std::vector<std::int32_t> map(out);
  for (unsigned c = 0; c < out; ++c)
    map[c] = c == 0 ? -1 : static_cast<std::int32_t>(out - c);
  auto* dm = Upload(map);
  auto* slots = Upload(std::vector<ka::LoraSlot>{g.slot, u.slot});
  auto* gate_table = Upload(std::vector<ka::LoraSpan>{{used, w0}, {rows, w1}});
  auto* up_table =
      Upload(std::vector<ka::LoraSpan>{{used, nullptr}, {rows, w0}});
  const ka::LoraSpans gate_spans{gate_table, 2}, up_spans{up_table, 2};
  const std::array<ka::LoraDecodeProjection, 2> views{{
      {gate_spans, dg, nullptr, out, out, nullptr, 0},
      {up_spans, nullptr, du, out, out, dm, 0},
  }};
  constexpr unsigned rank = ka::LoraTRank(9);
  // Force several waves of K into each of three splits.
  constexpr unsigned floats =
      3 * rows * views.size() * ka::kDefaultStackStride * rank;
  float* t = nullptr;
  Check(hipMalloc(&t, floats * sizeof(float)));
  const ka::LoraRows row_map{di, used, nullptr, nullptr, 0};
  auto* view_table =
      Upload(std::vector<ka::LoraDecodeProjection>(views.begin(), views.end()));
  Expect(ka::TryLoraDecode(dx, nullptr, ldx, slots, views,
                           {view_table, views.size()}, rows, row_map, rank,
                           compute_units, {t, floats}, nullptr),
         "grouped decode shape");
  Check(hipFree(view_table));
  Check(hipFree(up_table));
  Check(hipFree(gate_table));
  Check(hipGetLastError());
  const auto check = [&](bool gate_view, const std::vector<float>& got) {
    auto expected = base;
    for (unsigned row = 0; row < rows; ++row) {
      if (ids[row] < 0 || (!gate_view && row < used))
        continue;
      std::vector<float> delta(out);
      const auto token = std::span(x).subspan((row / used) * ldx, in);
      if (gate_view && row >= used) {
        gufo::adapt::LoraDeltaRows(up, 2.0f, token, delta, 1, ids[row]);
      } else {
        gufo::adapt::LoraDeltaRows(gate, -0.5f, token, delta, 1, ids[row]);
        gufo::adapt::LoraDeltaRows(up, 0.75f, token, delta, 1, ids[row]);
      }
      for (unsigned c = 0; c < out; ++c) {
        if (gate_view || map[c] >= 0)
          expected[row * out + c] += delta[gate_view ? c : map[c]];
      }
    }
    Expect(Close(got, expected, 2e-3f, "grouped decode"),
           "grouped split-K and session scales");
  };
  check(true, Download(dg, base.size()));
  const auto halves = Download(du, base.size());
  check(false, std::vector<float>(halves.begin(), halves.end()));
  for (void* p : std::initializer_list<void*>{g.a, g.b, u.a, u.b, w0, w1, dx,
                                              di, dg, du, dm, slots, t})
    Check(hipFree(p));
}

// Routed experts: rows are (token, slot) assignments, ids[r] the expert,
// x row r / x_div (gate/up read the token's row with x_div = used; down
// reads its own row). An id outside the bank skips the row. Two sessions:
// one adapter, then two stacked.
void Experts(std::mt19937& rng) {
  constexpr std::uint32_t in = 64;
  constexpr std::uint32_t out = 96;
  constexpr std::uint32_t experts = 5;
  const auto first = ExpertTarget(8, in, out, experts, 1.0f, rng);
  const auto second = ExpertTarget(4, in, out, experts, 2.0f, rng);
  const std::vector<DeviceSlot> slots{UploadSlot(first), UploadSlot(second)};
  for (const std::uint32_t used : {1U, 4U}) {
    constexpr std::uint32_t tokens = 19;
    const std::uint32_t rows = tokens * used;
    std::vector<std::int32_t> ids(rows);
    std::uniform_int_distribution<std::int32_t> pick(0, experts - 1);
    for (auto& id : ids)
      id = pick(rng);
    const std::uint32_t skipped_rows[] = {3, rows - 1};
    ids[skipped_rows[0]] = -1;
    ids[skipped_rows[1]] = static_cast<std::int32_t>(experts);
    const auto x = HalfValues(std::size_t{tokens} * in, rng, 1.0f);
    const auto y0 = HalfValues(std::size_t{rows} * out, rng, 1.0f);
    const std::uint32_t split = 7 * used;
    const auto s0 = MakeWords({{0, 1.0f}});
    const auto s1 = MakeWords({{1, 0.5f}, {0, -1.0f}});
    const auto got = RunPass(slots, {split, rows}, {&s0, &s1}, x, in, y0, out,
                             nullptr, 0, &ids, used);
    auto want = y0;
    for (std::uint32_t r = 0; r < rows; ++r) {
      if (ids[r] < 0 || ids[r] >= static_cast<std::int32_t>(experts))
        continue;
      const auto e = static_cast<std::uint32_t>(ids[r]);
      const auto xs = std::span(x).subspan(std::size_t{r / used} * in, in);
      const auto ys = std::span(want).subspan(std::size_t{r} * out, out);
      if (r < split) {
        gufo::adapt::LoraDeltaRows(first, 1.0f, xs, ys, 1, e);
      } else {
        gufo::adapt::LoraDeltaRows(second, 0.5f, xs, ys, 1, e);
        gufo::adapt::LoraDeltaRows(first, -1.0f, xs, ys, 1, e);
      }
    }
    const auto what = "routed experts, used " + std::to_string(used);
    Expect(Close(got, want, 2e-3f, what), what);
    bool kept = true;
    for (const std::uint32_t r : skipped_rows)
      for (std::uint32_t c = 0; c < out; ++c) {
        const auto i = std::size_t{r} * out + c;
        kept = kept && std::bit_cast<std::uint32_t>(got[i]) ==
                           std::bit_cast<std::uint32_t>(y0[i]);
      }
    Expect(kept, what + ": rows outside the bank keep their bits");
  }
}

// Routed experts through a row list sorted by expert, as the WMMA route's
// compacted rows (RoutedCompact): 16-row padded buckets (-1 padding), F16
// x and F16 y rows, a compact delta row (LoraTRank of the largest rank)
// and launches in chunks that move through the list. Entries at or past
// the device end count are stale and must be ignored. Two sessions by
// assignment: one adapter, then two stacked.
void SortedList(std::mt19937& rng) {
  constexpr std::uint32_t in = 64;
  constexpr std::uint32_t out = 96;
  constexpr std::uint32_t experts = 5;
  constexpr std::uint32_t used = 4;
  constexpr std::uint32_t tokens = 23;
  constexpr std::uint32_t rows = tokens * used;
  const auto first = ExpertTarget(8, in, out, experts, 1.0f, rng);
  const auto second = ExpertTarget(24, in, out, experts, 2.0f, rng);
  const std::vector<DeviceSlot> slots{UploadSlot(first), UploadSlot(second)};
  std::vector<std::int32_t> ids(rows);
  std::uniform_int_distribution<std::int32_t> pick(0, experts - 1);
  for (auto& id : ids)
    id = pick(rng);
  ids[5] = -1;  // a dropped assignment: in no bucket
  // Buckets by expert, padded to 16 rows; then stale entries past the end.
  std::vector<std::int32_t> list;
  for (std::uint32_t e = 0; e < experts; ++e) {
    for (std::uint32_t r = 0; r < rows; ++r)
      if (ids[r] == static_cast<std::int32_t>(e))
        list.push_back(static_cast<std::int32_t>(r));
    while (list.size() % 16 != 0)
      list.push_back(-1);
  }
  const auto end = static_cast<std::int32_t>(list.size());
  for (std::uint32_t r = 0; r < 40; ++r)
    list.push_back(static_cast<std::int32_t>(r % rows));
  const auto list_rows = static_cast<std::uint32_t>(list.size());
  const auto x = HalfValues(std::size_t{tokens} * in, rng, 1.0f);
  const auto y0 = HalfValues(std::size_t{rows} * out, rng, 1.0f);
  const std::uint32_t split = 9 * used;
  const auto s0 = MakeWords({{0, 1.0f}});
  const auto s1 = MakeWords({{1, 0.5f}, {0, -1.0f}});
  std::vector<__half> x_half(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    x_half[i] = __float2half(x[i]);
  std::vector<__half> y_half(y0.size());
  for (std::size_t i = 0; i < y0.size(); ++i)
    y_half[i] = __float2half(y0[i]);
  std::vector<ka::LoraSlot> table;
  for (const auto& slot : slots)
    table.push_back(slot.slot);
  auto* d_slots = Upload(table);
  auto* d_w0 = Upload(std::vector<ka::LoraWord>(s0.begin(), s0.end()));
  auto* d_w1 = Upload(std::vector<ka::LoraWord>(s1.begin(), s1.end()));
  const std::vector<ka::LoraSpan> spans{{split, d_w0}, {rows, d_w1}};
  auto* table_spans = Upload(spans);
  const ka::LoraSpans device_spans{table_spans,
                                   static_cast<std::uint32_t>(spans.size())};
  auto* d_x = Upload(x_half);
  auto* d_y = Upload(y_half);
  auto* d_ids = Upload(ids);
  auto* d_list = Upload(list);
  auto* d_end = Upload(std::vector<std::int32_t>{end});
  const std::uint32_t t_rank = ka::LoraTRank(24);
  constexpr std::uint32_t chunk = 40;  // not a multiple of the block rows
  float* d_t = nullptr;
  Check(hipMalloc(&d_t, std::size_t{chunk} * ka::kDefaultStackStride * t_rank *
                            sizeof(float)));
  for (std::uint32_t at = 0; at < list_rows; at += chunk) {
    const auto n = std::min(chunk, list_rows - at);
    const ka::LoraRows map{d_ids, used, d_list, d_end, at};
    ka::LoraShrink(d_x, in, d_slots, device_spans, d_t, n, nullptr, map,
                   t_rank);
    ka::LoraExpand(d_y, out, out, nullptr, 0, d_slots, device_spans, d_t, n,
                   nullptr, map, t_rank);
  }
  Check(hipGetLastError());
  Check(hipDeviceSynchronize());
  const auto got_half = Download(d_y, y_half.size());
  std::vector<float> got(got_half.size());
  for (std::size_t i = 0; i < got.size(); ++i)
    got[i] = __half2float(got_half[i]);
  for (void* p :
       std::initializer_list<void*>{d_slots, d_w0, d_w1, d_x, d_y, d_ids,
                                    d_list, d_end, d_t, table_spans})
    Check(hipFree(p));
  auto want = y0;
  for (std::uint32_t r = 0; r < rows; ++r) {
    if (ids[r] < 0)
      continue;
    const auto e = static_cast<std::uint32_t>(ids[r]);
    const auto xs = std::span(x).subspan(std::size_t{r / used} * in, in);
    const auto ys = std::span(want).subspan(std::size_t{r} * out, out);
    if (r < split) {
      gufo::adapt::LoraDeltaRows(first, 1.0f, xs, ys, 1, e);
    } else {
      gufo::adapt::LoraDeltaRows(second, 0.5f, xs, ys, 1, e);
      gufo::adapt::LoraDeltaRows(first, -1.0f, xs, ys, 1, e);
    }
  }
  // One F16 rounding of each sum.
  Expect(Close(got, want, 4e-3f, "sorted list"),
         "routed experts through a sorted row list (F16 x and y)");
  bool kept = true;
  for (std::uint32_t c = 0; c < out; ++c)
    kept = kept && got[std::size_t{5} * out + c] ==
                       __half2float(y_half[std::size_t{5} * out + c]);
  Expect(kept, "sorted list: a dropped assignment keeps its bits");
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::cout << "SKIP: no HIP device\n";
    return 77;
  }
  try {
    int ordinal = 0;
    hipDeviceProp_t properties{};
    Check(hipGetDevice(&ordinal));
    Check(hipGetDeviceProperties(&properties, ordinal));
    Check(ka::LoadLoraCodeObject());
    std::mt19937 rng(20261205);
    // Target kinds by shape: the output head (wide out, many rows across a
    // 64-row chunk boundary), an attention projection (square), an FFN
    // down projection (wide in), and the largest rank.
    MergedKind("output head", 24, 256, 4099, 70, 1.0f, rng);
    MergedKind("attention", 16, 384, 384, 5, 0.5f, rng);
    MergedKind("ffn down", 8, 1024, 256, 3, 2.0f, rng);
    MergedKind("rank 128", 128, 192, 160, 2, 1.0f, rng);
    MergedKind("rank 129", 129, 192, 160, 2, 1.0f, rng);
    MixedAndStacked(rng);
    NoAdapter(rng);
    ManyRows(rng);
    Experts(rng);
    SortedList(rng);
    DraftMap(rng);
    MaskedAdds(rng);
    GroupedDecode(rng, properties.multiProcessorCount);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
  if (failures) {
    std::cerr << failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "lora ops: all checks passed\n";
  return 0;
}
